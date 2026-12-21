// Copyright 2026 NVIDIA Corporation
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! b094 triage (SNB bi-14a/b): correlated columns of one name.
//!
//! DataFusion 52.5 decorrelates a subquery by pulling its correlated predicates up into the join
//! condition and aliasing the subquery (`decorrelate_predicate_subquery`, GQE's F25b marks in
//! [`crate::left_mark`] and GQE's scalar subqueries in [`crate::subqueries`] alike). It then
//! re-qualifies every inner column of the condition by the alias alone
//! (`Column::new(Some(alias), name)`, datafusion-optimizer `utils::replace_qualified_name`). Two
//! inner columns of one name from different relations, such as bi-14's `r.CreatorPersonId` and
//! `m.CreatorPersonId` of `Message m, Message r`, then both become
//! `__correlated_sq_1.creatorpersonid`: the subquery alias renames the second one, so both join
//! keys read the first column and the other correlation is lost (bi-14's reply scores were 0). An
//! IN loses a correlation the same way when a correlated inner column has the name of the
//! subquery's output column.
//!
//! [`DisambiguateCorrelatedColumns`] runs before those rules. In every subquery whose correlated
//! filter conjuncts read an inner column whose name another of these columns (or an output column
//! of the subquery) also has, it renames each such column below the filter: a projection over the
//! filter's input passes every column through and gives each colliding one a new name under its
//! own qualifier (`r.creatorpersonid__gqe_r`). The filter and every node above it in the subquery
//! read the new name, as do the outer references of subqueries nested in them (bi-14's
//! `EXISTS (SELECT 1 FROM PPC x WHERE x.Person1Id = r.CreatorPersonId)`). The rows are unchanged;
//! only the decorrelated join condition now names the columns it means. A subquery without such a
//! collision is not changed.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{Column, Result};
use datafusion::logical_expr::expr::{Exists, InSubquery};
use datafusion::logical_expr::expr_rewriter::replace_col;
use datafusion::logical_expr::utils::{expr_to_columns, split_conjunction};
use datafusion::logical_expr::{Expr, Filter, LogicalPlan, Projection, Subquery};
use datafusion::optimizer::optimizer::ApplyOrder;
use datafusion::optimizer::{OptimizerConfig, OptimizerRule};

/// The optimizer rule of this module (module documentation).
#[derive(Debug, Default)]
pub struct DisambiguateCorrelatedColumns;

impl DisambiguateCorrelatedColumns {
    pub fn new() -> Self {
        Self
    }
}

impl OptimizerRule for DisambiguateCorrelatedColumns {
    fn name(&self) -> &str {
        "gqe_disambiguate_correlated_columns"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        None
    }

    fn supports_rewrite(&self) -> bool {
        true
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        // Nested subqueries first (transform_up_with_subqueries visits them before their node).
        plan.transform_up_with_subqueries(|node| node.map_subqueries(disambiguate))
    }
}

/// Whether `e` reads an outer column (not inside a nested subquery's plan).
fn has_outer_reference(e: &Expr) -> bool {
    e.exists(|x| Ok(matches!(x, Expr::OuterReferenceColumn(..))))
        .unwrap_or(false)
}

/// The inner columns of the correlated conjuncts of `plan`'s filters (not in nested subqueries).
fn correlated_columns(plan: &LogicalPlan) -> Result<BTreeSet<Column>> {
    let mut columns = HashSet::new();
    plan.apply(|node| {
        if let LogicalPlan::Filter(filter) = node {
            for conjunct in split_conjunction(&filter.predicate) {
                if has_outer_reference(conjunct) {
                    expr_to_columns(conjunct, &mut columns)?;
                }
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(columns.into_iter().collect())
}

/// Every field name of every schema of `plan` (not in nested subqueries).
fn used_names(plan: &LogicalPlan) -> Result<HashSet<String>> {
    let mut names = HashSet::new();
    plan.apply(|node| {
        names.extend(node.schema().fields().iter().map(|f| f.name().clone()));
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(names)
}

/// The renaming of the colliding correlated columns of the subquery `plan` (module
/// documentation); empty if there is no collision.
fn renaming(plan: &LogicalPlan) -> Result<HashMap<Column, Column>> {
    let correlated = correlated_columns(plan)?;
    let outputs: Vec<Column> = plan
        .schema()
        .iter()
        .map(|(qualifier, field)| Column::new(qualifier.cloned(), field.name()))
        .collect();
    let colliding: Vec<&Column> = correlated
        .iter()
        .filter(|c| {
            correlated
                .iter()
                .chain(outputs.iter())
                .any(|d| d != *c && d.name == c.name)
        })
        .collect();
    let mut map = HashMap::new();
    if colliding.is_empty() {
        return Ok(map);
    }
    let mut taken = used_names(plan)?;
    for column in colliding {
        let qualifier: String = column
            .relation
            .as_ref()
            .map(|r| {
                r.table()
                    .chars()
                    .map(|c| if c.is_alphanumeric() { c } else { '_' })
                    .collect()
            })
            .unwrap_or_default();
        let base = format!("{}__gqe_{qualifier}", column.name);
        let name = (0..)
            .map(|i| {
                if i == 0 {
                    base.clone()
                } else {
                    format!("{base}_{i}")
                }
            })
            .find(|n| !taken.contains(n))
            .expect("a free name");
        taken.insert(name.clone());
        map.insert(column.clone(), Column::new(column.relation.clone(), name));
    }
    Ok(map)
}

/// Renames the colliding correlated columns of the subquery `plan` (module documentation).
fn disambiguate(plan: LogicalPlan) -> Result<Transformed<LogicalPlan>> {
    let map = renaming(&plan)?;
    if map.is_empty() {
        return Ok(Transformed::no(plan));
    }
    let new_names: HashSet<&Column> = map.values().collect();
    let replace: HashMap<&Column, &Column> = map.iter().collect();
    plan.transform_up(|node| {
        // A filter over an input that has a colliding column renames it in a projection below.
        let node = match node {
            LogicalPlan::Filter(filter)
                if map.keys().any(|c| filter.input.schema().has_column(c)) =>
            {
                let input = rename_below(Arc::unwrap_or_clone(filter.input), &map)?;
                LogicalPlan::Filter(Filter::try_new(filter.predicate, Arc::new(input))?)
            }
            node => node,
        };
        // A node over a renamed column reads the new name.
        let reads_renamed = node
            .inputs()
            .iter()
            .any(|input| new_names.iter().any(|c| input.schema().has_column(c)));
        if !reads_renamed {
            return Ok(Transformed::no(node));
        }
        let node = node
            .map_expressions(|e| {
                let e = replace_col(e, &replace)?;
                rename_outer_references(e, &map)
            })?
            .data
            .recompute_schema()?;
        Ok(Transformed::yes(node))
    })
}

/// A projection over `input` that passes every column through, the columns of `map` under their
/// new names (and their own qualifiers).
fn rename_below(input: LogicalPlan, map: &HashMap<Column, Column>) -> Result<LogicalPlan> {
    let exprs: Vec<Expr> = input
        .schema()
        .iter()
        .map(|(qualifier, field)| {
            let column = Column::new(qualifier.cloned(), field.name());
            match map.get(&column) {
                Some(renamed) => {
                    Expr::Column(column).alias_qualified(renamed.relation.clone(), &renamed.name)
                }
                None => Expr::Column(column),
            }
        })
        .collect();
    Ok(LogicalPlan::Projection(Projection::try_new(
        exprs,
        Arc::new(input),
    )?))
}

/// `e` with the outer references to the columns of `map` renamed in every subquery it holds, at
/// any depth, and in the subqueries' lists of outer columns.
fn rename_outer_references(e: Expr, map: &HashMap<Column, Column>) -> Result<Transformed<Expr>> {
    let rename_subquery = |subquery: Subquery| -> Result<Subquery> {
        let plan = Arc::unwrap_or_clone(subquery.subquery)
            .transform_up_with_subqueries(|node| {
                node.map_expressions(|x| x.transform(|y| Ok(rename_outer(y, map))))
            })?
            .data;
        let outer_ref_columns = subquery
            .outer_ref_columns
            .into_iter()
            .map(|x| rename_outer(x, map).data)
            .collect();
        Ok(Subquery {
            subquery: Arc::new(plan),
            outer_ref_columns,
            spans: subquery.spans,
        })
    };
    e.transform(|x| match x {
        Expr::Exists(Exists { subquery, negated }) => Ok(Transformed::yes(Expr::Exists(Exists {
            subquery: rename_subquery(subquery)?,
            negated,
        }))),
        Expr::InSubquery(InSubquery {
            expr,
            subquery,
            negated,
        }) => Ok(Transformed::yes(Expr::InSubquery(InSubquery {
            expr,
            subquery: rename_subquery(subquery)?,
            negated,
        }))),
        Expr::ScalarSubquery(subquery) => Ok(Transformed::yes(Expr::ScalarSubquery(
            rename_subquery(subquery)?,
        ))),
        x => Ok(Transformed::no(x)),
    })
}

/// `e` renamed if it is an outer reference to a column of `map`.
fn rename_outer(e: Expr, map: &HashMap<Column, Column>) -> Transformed<Expr> {
    match e {
        Expr::OuterReferenceColumn(field, column) => match map.get(&column) {
            Some(renamed) => Transformed::yes(Expr::OuterReferenceColumn(
                Arc::new(field.as_ref().clone().with_name(renamed.name.clone())),
                renamed.clone(),
            )),
            None => Transformed::no(Expr::OuterReferenceColumn(field, column)),
        },
        e => Transformed::no(e),
    }
}
