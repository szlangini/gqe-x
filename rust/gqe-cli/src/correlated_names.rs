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
//! keys read the first column and the other correlation is lost (bi-14's reply scores were 0). A
//! correlated inner column with the name of the subquery's output column collides the same way:
//! the pulled-up column and the output column share the subquery alias. For an IN the IN's own key
//! reads the output column; for an EXISTS the correlation key reads the output column instead of
//! the correlated one (b094 r2: `EXISTS (SELECT r.k FROM t m, t r WHERE m.k = a.k AND ...)`, 5 rows
//! instead of DuckDB's 25 on nation); a scalar subquery is refused ("scalar_subquery_to_join
//! failed").
//!
//! [`DisambiguateCorrelatedColumns`] runs before those rules. In every subquery whose correlated
//! filter conjuncts read inner columns of one name, or an inner column with the name of an output
//! column (any kind of subquery, above), it renames each such correlated column below the filter:
//! a projection over the filter's input passes every column through and gives each colliding one
//! a new name under its own qualifier (`r.creatorpersonid__gqe_r`). The filter and every node
//! above it read the new name, as do the outer references of subqueries nested in them (bi-14's
//! `EXISTS (SELECT 1 FROM PPC x WHERE x.Person1Id = r.CreatorPersonId)`), except within a nested
//! subquery that binds the same qualified column itself (it shadows the outer one). A derived
//! table within the nested subquery binds its relations for itself only (b094 r3:
//! `EXISTS (SELECT 1 FROM (SELECT r.k FROM t r) x WHERE x.k = r.k)` reads the outer r).
//!
//! Names are kept (b094 r2): a projection, aggregate or window expression whose name the renaming
//! changes is aliased to its original qualified name, and a subquery whose output names would still
//! differ gets a projection to them, so a scalar subquery's or an IN's output column keeps its
//! name. The renamed columns are visible between the filter and the first such node, which is where
//! the decorrelation pulls the predicates up from. A subquery in which another kind of node (a
//! subquery alias, a union, ...) would read a renamed column is refused (b094 r3): DataFusion
//! pulls correlated predicates up through filters, projections, aggregates and limits only, and
//! the unrenamed subquery would decorrelate into the colliding join condition. The rows are
//! unchanged; only the decorrelated join condition now names the columns it means. A subquery
//! without such a collision is not changed.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{Column, Result, plan_err};
use datafusion::logical_expr::expr::{Exists, InSubquery};
use datafusion::logical_expr::expr_rewriter::{NamePreserver, replace_col};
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
        plan.transform_up_with_subqueries(|node| {
            node.map_expressions(|e| {
                e.transform_up(|x| match x {
                    Expr::Exists(Exists { subquery, negated }) => Ok(disambiguate(subquery)?
                        .update_data(|subquery| Expr::Exists(Exists { subquery, negated }))),
                    Expr::InSubquery(InSubquery {
                        expr,
                        subquery,
                        negated,
                    }) => Ok(disambiguate(subquery)?.update_data(|subquery| {
                        Expr::InSubquery(InSubquery {
                            expr,
                            subquery,
                            negated,
                        })
                    })),
                    Expr::ScalarSubquery(subquery) => {
                        Ok(disambiguate(subquery)?.update_data(Expr::ScalarSubquery))
                    }
                    x => Ok(Transformed::no(x)),
                })
            })
        })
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

/// The qualified output columns of `plan`.
fn output_columns(plan: &LogicalPlan) -> Vec<Column> {
    plan.schema()
        .iter()
        .map(|(qualifier, field)| Column::new(qualifier.cloned(), field.name()))
        .collect()
}

/// The renaming of the colliding correlated columns of the subquery `plan` (module
/// documentation); empty if there is no collision.
fn renaming(plan: &LogicalPlan) -> Result<HashMap<Column, Column>> {
    let correlated = correlated_columns(plan)?;
    let outputs = output_columns(plan);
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

/// Renames the colliding correlated columns of `subquery` (module documentation).
fn disambiguate(subquery: Subquery) -> Result<Transformed<Subquery>> {
    let map = renaming(&subquery.subquery)?;
    if map.is_empty() {
        return Ok(Transformed::no(subquery));
    }
    let Subquery {
        subquery: original,
        outer_ref_columns,
        spans,
    } = subquery;
    let new_names: HashSet<&Column> = map.values().collect();
    let replace: HashMap<&Column, &Column> = map.iter().collect();
    let mut unsupported: Option<String> = None;
    let plan = original.as_ref().clone().transform_up(|node| {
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
        // Names are kept where the expressions make the node's schema.
        let keeps_names = matches!(
            node,
            LogicalPlan::Projection(_) | LogicalPlan::Aggregate(_) | LogicalPlan::Window(_)
        );
        if !keeps_names
            && !matches!(
                node,
                LogicalPlan::Filter(_)
                    | LogicalPlan::Sort(_)
                    | LogicalPlan::Limit(_)
                    | LogicalPlan::Join(_)
            )
        {
            unsupported.get_or_insert_with(|| node.display().to_string());
            return Ok(Transformed::no(node));
        }
        let preserver = NamePreserver::new(&node);
        let node = node
            .map_expressions(|e| {
                let saved = keeps_names.then(|| preserver.save(&e));
                let e = replace_col(e, &replace)?;
                let e = rename_outer_references(e, &map)?.data;
                Ok(Transformed::yes(match saved {
                    Some(saved) => saved.restore(e),
                    None => e,
                }))
            })?
            .data
            .recompute_schema()?;
        Ok(Transformed::yes(node))
    })?;
    if let Some(node) = unsupported {
        let mut columns: Vec<String> = map.keys().map(|c| c.flat_name()).collect();
        columns.sort();
        return plan_err!(
            "gqe_disambiguate_correlated_columns: the correlated columns {} of a subquery share a \
             name, and a renamed one reaches `{node}`, which cannot read it renamed; its \
             decorrelation would join on one column of that name only",
            columns.join(", ")
        );
    }
    let mut plan = plan.data;
    // The output names of the subquery are its own (an IN's or a scalar subquery's column).
    let before = output_columns(&original);
    if output_columns(&plan) != before {
        let exprs = plan
            .schema()
            .iter()
            .zip(before)
            .map(|((qualifier, field), column)| {
                Expr::Column(Column::new(qualifier.cloned(), field.name()))
                    .alias_qualified(column.relation, column.name)
            })
            .collect::<Vec<_>>();
        plan = LogicalPlan::Projection(Projection::try_new(exprs, Arc::new(plan))?);
    }
    Ok(Transformed::yes(Subquery {
        subquery: Arc::new(plan),
        outer_ref_columns,
        spans,
    }))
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
/// any depth, and in the subqueries' lists of outer columns. A nested subquery that binds a column
/// of `map` itself (`FROM nation r` again, outside a derived table) shadows it: its references to
/// that column, at any depth below it, are its own and stay.
fn rename_outer_references(e: Expr, map: &HashMap<Column, Column>) -> Result<Transformed<Expr>> {
    e.transform_up(|x| match x {
        Expr::OuterReferenceColumn(field, column) => Ok(rename_outer(field, column, map)),
        Expr::Exists(Exists { subquery, negated }) => Ok(rename_in_subquery(subquery, map)?
            .update_data(|subquery| Expr::Exists(Exists { subquery, negated }))),
        Expr::InSubquery(InSubquery {
            expr,
            subquery,
            negated,
        }) => Ok(rename_in_subquery(subquery, map)?.update_data(|subquery| {
            Expr::InSubquery(InSubquery {
                expr,
                subquery,
                negated,
            })
        })),
        Expr::ScalarSubquery(subquery) => {
            Ok(rename_in_subquery(subquery, map)?.update_data(Expr::ScalarSubquery))
        }
        x => Ok(Transformed::no(x)),
    })
}

/// The outer references to the columns of `map` renamed within `subquery` (and its list of outer
/// columns), except the columns that `subquery` binds itself (shadowing).
fn rename_in_subquery(
    subquery: Subquery,
    map: &HashMap<Column, Column>,
) -> Result<Transformed<Subquery>> {
    let mut local = map.clone();
    // A subquery alias (a derived table) binds the relations below it for itself only: its own
    // columns shadow, those below it do not (b094 r3).
    subquery.subquery.apply(|node| {
        local.retain(|column, _| !node.schema().has_column(column));
        Ok(match node {
            LogicalPlan::SubqueryAlias(_) => TreeNodeRecursion::Jump,
            _ => TreeNodeRecursion::Continue,
        })
    })?;
    if local.is_empty() {
        return Ok(Transformed::no(subquery));
    }
    let plan = Arc::unwrap_or_clone(subquery.subquery)
        .transform_up(|node| node.map_expressions(|e| rename_outer_references(e, &local)))?
        .data;
    let outer_ref_columns = subquery
        .outer_ref_columns
        .into_iter()
        .map(|x| match x {
            Expr::OuterReferenceColumn(field, column) => rename_outer(field, column, &local).data,
            x => x,
        })
        .collect();
    Ok(Transformed::yes(Subquery {
        subquery: Arc::new(plan),
        outer_ref_columns,
        spans: subquery.spans,
    }))
}

/// The outer reference to `column`, renamed if `map` has it.
fn rename_outer(
    field: datafusion::arrow::datatypes::FieldRef,
    column: Column,
    map: &HashMap<Column, Column>,
) -> Transformed<Expr> {
    match map.get(&column) {
        Some(renamed) => Transformed::yes(Expr::OuterReferenceColumn(
            Arc::new(field.as_ref().clone().with_name(renamed.name.clone())),
            renamed.clone(),
        )),
        None => Transformed::no(Expr::OuterReferenceColumn(field, column)),
    }
}
