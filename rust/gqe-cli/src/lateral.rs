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

//! F44b (design `F44-LATERAL-TOP1.md`): a correlated top-1 LATERAL subquery (TSBS lastpoint):
//!
//! ```sql
//! FROM t [INNER | LEFT] JOIN LATERAL (SELECT ... FROM c WHERE c.k = t.id [AND p]
//!                                     ORDER BY o LIMIT 1) AS b ON true
//! ```
//!
//! DataFusion 52.5 cannot decorrelate it (its `decorrelate_lateral_join` does not pull the
//! correlation through the LIMIT), and the Substrait producer fails ("Unsupported plan type:
//! <subquery>"). [`LateralTopOne`], an analyzer rule after type coercion and before the
//! coerced-plan checks, plans it as the top row per correlation key, joined on that key:
//!
//! ```text
//! Projection: <the join's columns>
//!   [Inner | Left] Join: t.id = b.__gqe_lateral_key_0
//!     t
//!     SubqueryAlias: b
//!       Projection: <the subquery's columns>, __gqe_lateral_key_0
//!         Filter: CAST(__gqe_lateral_rn AS Int64) = Int64(1)
//!           WindowAggr: ROW_NUMBER() PARTITION BY [key] ORDER BY [o] AS __gqe_lateral_rn
//!             <the subquery's projections and aliases, also passing the key>
//!               [Filter: p]
//!                 <the subquery's input>
//! ```
//!
//! For each outer row, the subquery returns the first row in the order `o` of the rows with
//! `c.k = t.id` and `p`; that is the row with ROW_NUMBER 1 of the partition `c.k = t.id`, whenever
//! (k, o) is unique. The window is an ordinary ordered ROW_NUMBER, so F19a's guard verifies its
//! keys (crate::guard, OrderedWindow), and the engine raises on duplicate (PARTITION BY, ORDER BY)
//! tuples and on a NULL in a DESC key: where DuckDB picks an undefined row among ties, GQE fails.
//! An outer row whose key is NULL or has no partition gets no row: dropped by the INNER join,
//! NULL-padded by the LEFT join, as the empty subquery does in SQL. Every other LATERAL keeps the
//! base plan and error.
//!
//! Admitted shape (else unchanged):
//! - a join of type INNER or LEFT without equi-keys, whose filter is absent or `true`, whose right
//!   input is the subquery under aliases;
//! - the subquery: projections (no outer reference, nothing volatile, no subquery expression)
//!   and aliases over `LIMIT 1` (no or a zero OFFSET) over a Sort, or over a Sort with fetch 1;
//! - between the Sort and the correlated Filter only projections (no outer reference, nothing
//!   volatile, no subquery expression) and aliases;
//! - the Filter's correlated conjuncts are each `inner column = outer column` of one data type
//!   (no cast), the outer column a column of the join's left input; its other conjuncts and its
//!   input hold no outer reference;
//! - the sort expressions hold no outer reference and nothing volatile.

use std::collections::HashSet;
use std::sync::Arc;

use datafusion::arrow::datatypes::DataType;
use datafusion::common::config::ConfigOptions;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{Column, Result, ScalarValue};
use datafusion::functions_window::expr_fn::row_number;
use datafusion::logical_expr::utils::{conjunction, split_conjunction};
use datafusion::logical_expr::{
    BinaryExpr, Cast, Expr, ExprFunctionExt, ExprSchemable, Filter, Join, JoinType, LogicalPlan,
    LogicalPlanBuilder, Operator, Projection, SubqueryAlias, Window, lit,
};
use datafusion::optimizer::AnalyzerRule;

/// The prefix of the key columns that the subquery passes to the join.
const KEY: &str = "__gqe_lateral_key";
/// The prefix of the row number column.
const ROW_NUMBER: &str = "__gqe_lateral_rn";

/// F44b: a correlated top-1 LATERAL subquery as a ROW_NUMBER = 1 per key (module documentation).
#[derive(Debug, Default)]
pub struct LateralTopOne;

impl AnalyzerRule for LateralTopOne {
    fn name(&self) -> &str {
        "gqe_lateral_top_one"
    }

    fn analyze(&self, plan: LogicalPlan, _config: &ConfigOptions) -> Result<LogicalPlan> {
        Ok(plan
            .transform_up_with_subqueries(|node| match node {
                LogicalPlan::Join(join) => match lower(&join)? {
                    Some(plan) => Ok(Transformed::yes(plan)),
                    None => Ok(Transformed::no(LogicalPlan::Join(join))),
                },
                node => Ok(Transformed::no(node)),
            })?
            .data)
    }
}

/// Whether `e` holds an outer reference, a volatile function or a subquery expression.
fn unsafe_expr(e: &Expr) -> bool {
    let mut found = false;
    let _ = e.apply(|x| {
        if matches!(
            x,
            Expr::OuterReferenceColumn(..)
                | Expr::ScalarSubquery(_)
                | Expr::InSubquery(_)
                | Expr::Exists(_)
        ) || x.is_volatile_node()
        {
            found = true;
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    });
    found
}

/// Whether `plan` (with nested subqueries) holds an outer reference.
fn has_outer_reference(plan: &LogicalPlan) -> bool {
    let mut found = false;
    let _ = plan.apply_with_subqueries(|node| {
        if node.contains_outer_reference() {
            found = true;
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    });
    found
}

/// `(inner column, outer column)` of a conjunct `inner = outer` of one data type over `schema`.
fn correlation(e: &Expr, filter: &Filter) -> Option<(Column, Column)> {
    let Expr::BinaryExpr(BinaryExpr {
        left,
        op: Operator::Eq,
        right,
    }) = e
    else {
        return None;
    };
    let (inner, field, outer) = match (left.as_ref(), right.as_ref()) {
        (Expr::Column(inner), Expr::OuterReferenceColumn(field, outer))
        | (Expr::OuterReferenceColumn(field, outer), Expr::Column(inner)) => (inner, field, outer),
        _ => return None,
    };
    let same_type = Expr::Column(inner.clone())
        .get_type(filter.input.schema())
        .is_ok_and(|t| &t == field.data_type());
    same_type.then(|| (inner.clone(), outer.clone()))
}

/// A free name with `prefix` among `names`.
fn free_name(prefix: &str, names: &HashSet<String>) -> String {
    (0..)
        .map(|i| format!("{prefix}_{i}"))
        .find(|n| !names.contains(n))
        .expect("a free name")
}

/// The lowering of `join` (module documentation), or `None` if it is not the admitted shape.
fn lower(join: &Join) -> Result<Option<LogicalPlan>> {
    if !matches!(join.join_type, JoinType::Inner | JoinType::Left)
        || !join.on.is_empty()
        || !matches!(&join.filter, None | Some(Expr::Literal(ScalarValue::Boolean(Some(true)), _)))
    {
        return Ok(None);
    }
    // The aliases above the subquery, outermost first.
    let mut aliases = vec![];
    let mut right = join.right.as_ref();
    while let LogicalPlan::SubqueryAlias(a) = right {
        aliases.push(a);
        right = a.input.as_ref();
    }
    let LogicalPlan::Subquery(subquery) = right else {
        return Ok(None);
    };
    // Projections and aliases above the Sort, top first, and at most one LIMIT 1 (no or a zero
    // OFFSET) among them; a deterministic projection commutes with the LIMIT.
    let mut top = vec![];
    let mut root = subquery.subquery.as_ref();
    let mut limited = false;
    let sort = loop {
        match root {
            LogicalPlan::Projection(p) if !p.expr.iter().any(unsafe_expr) => {
                top.push(root);
                root = p.input.as_ref();
            }
            LogicalPlan::SubqueryAlias(a) => {
                top.push(root);
                root = a.input.as_ref();
            }
            LogicalPlan::Limit(limit) if !limited => {
                let skip_zero = match limit.skip.as_deref() {
                    None => true,
                    Some(Expr::Literal(ScalarValue::Int64(Some(0)), _)) => true,
                    Some(_) => false,
                };
                let fetch_one = matches!(
                    limit.fetch.as_deref(),
                    Some(Expr::Literal(ScalarValue::Int64(Some(1)), _))
                );
                if !skip_zero || !fetch_one {
                    return Ok(None);
                }
                limited = true;
                root = limit.input.as_ref();
            }
            LogicalPlan::Sort(sort) => break sort,
            _ => return Ok(None),
        }
    };
    // The Sort returns one row: under the LIMIT 1 with any fetch, else with fetch 1.
    let one_row = match sort.fetch {
        None => limited,
        Some(f) => f == 1 || (limited && f >= 1),
    };
    if !one_row {
        return Ok(None);
    }
    let (sort_expr, below) = (&sort.expr, sort.input.as_ref());
    if sort_expr.is_empty() || sort_expr.iter().any(|s| unsafe_expr(&s.expr)) {
        return Ok(None);
    }
    // Projections and aliases down to the correlated filter, top first.
    let mut stack = vec![];
    let mut node = below;
    let filter = loop {
        match node {
            LogicalPlan::Projection(p) if !p.expr.iter().any(unsafe_expr) => {
                stack.push(node);
                node = p.input.as_ref();
            }
            LogicalPlan::SubqueryAlias(a) => {
                stack.push(node);
                node = a.input.as_ref();
            }
            LogicalPlan::Filter(f) => break f,
            _ => return Ok(None),
        }
    };
    if has_outer_reference(&filter.input) {
        return Ok(None);
    }
    let mut keys = vec![];
    let mut rest = vec![];
    for conjunct in split_conjunction(&filter.predicate) {
        if let Some(pair) = correlation(conjunct, filter) {
            keys.push(pair);
        } else if unsafe_expr(conjunct) {
            return Ok(None);
        } else {
            rest.push(conjunct.clone());
        }
    }
    let left_schema = join.left.schema();
    if keys.is_empty() || keys.iter().any(|(_, outer)| !left_schema.has_column(outer)) {
        return Ok(None);
    }
    // Every outer reference of the subquery is one of the correlation conjuncts.
    let outer: HashSet<&Column> = keys.iter().map(|(_, o)| o).collect();
    let all_listed = subquery.outer_ref_columns.iter().all(|e| match e {
        Expr::OuterReferenceColumn(_, c) => outer.contains(c),
        _ => false,
    });
    if !all_listed {
        return Ok(None);
    }

    // The input without the correlation.
    let plan = match conjunction(rest) {
        Some(predicate) => {
            LogicalPlan::Filter(Filter::try_new(predicate, Arc::clone(&filter.input))?)
        }
        None => filter.input.as_ref().clone(),
    };
    // The key names: free in every schema of the stack.
    let mut names: HashSet<String> = HashSet::new();
    for n in stack.iter().chain(top.iter()).copied().chain([below]) {
        names.extend(n.schema().fields().iter().map(|f| f.name().clone()));
    }
    names.extend(plan.schema().fields().iter().map(|f| f.name().clone()));
    let key_names: Vec<String> = (0..keys.len())
        .map(|_| {
            let name = free_name(KEY, &names);
            names.insert(name.clone());
            name
        })
        .collect();
    // The key expressions over the current plan, from the inner columns upwards.
    let current: Vec<Column> = keys.iter().map(|(inner, _)| inner.clone()).collect();
    let (plan, current) = rebuild(&stack, plan, current, &key_names)?;
    // The top row per key.
    let rn = free_name(ROW_NUMBER, &names);
    let window = row_number()
        .partition_by(current.iter().cloned().map(Expr::Column).collect())
        .order_by(sort_expr.clone())
        .build()?
        .alias(&rn);
    let window = LogicalPlan::Window(Window::try_new(vec![window], Arc::new(plan))?);
    let first = Expr::Cast(Cast::new(
        Box::new(Expr::Column(Column::from_name(&rn))),
        DataType::Int64,
    ))
    .eq(lit(ScalarValue::Int64(Some(1))));
    let first = LogicalPlan::Filter(Filter::try_new(first, Arc::new(window))?);
    // The subquery's columns, then the keys under their names.
    let mut output: Vec<Expr> = below.schema().columns().into_iter().map(Expr::Column).collect();
    for (key, name) in current.iter().zip(&key_names) {
        output.push(if &key.name == name {
            Expr::Column(key.clone())
        } else {
            Expr::Column(key.clone()).alias(name)
        });
    }
    let right = LogicalPlan::Projection(Projection::try_new(output, Arc::new(first))?);
    let keys_out: Vec<Column> = key_names.iter().map(Column::from_name).collect();
    let (mut right, mut right_keys) = rebuild(&top, right, keys_out, &key_names)?;
    for a in aliases.iter().rev() {
        right = LogicalPlan::SubqueryAlias(SubqueryAlias::try_new(
            Arc::new(right),
            a.alias.clone(),
        )?);
        right_keys = right_keys
            .iter()
            .map(|c| Column::new(Some(a.alias.clone()), c.name.clone()))
            .collect();
    }
    let outer_keys: Vec<Column> = keys.iter().map(|(_, outer)| outer.clone()).collect();
    let joined = LogicalPlanBuilder::from(join.left.as_ref().clone())
        .join(right, join.join_type, (outer_keys, right_keys), None)?
        .build()?;
    // The columns of the original join, by qualified name.
    let columns: Vec<Expr> = join.schema.columns().into_iter().map(Expr::Column).collect();
    Ok(Some(LogicalPlan::Projection(Projection::try_new(
        columns,
        Arc::new(joined),
    )?)))
}

/// `stack` (projections and aliases, top first) rebuilt over `plan`, each projection also passing
/// the keys `current` under `key_names`; returns the plan and the keys over it.
fn rebuild(
    stack: &[&LogicalPlan],
    mut plan: LogicalPlan,
    mut current: Vec<Column>,
    key_names: &[String],
) -> Result<(LogicalPlan, Vec<Column>)> {
    for n in stack.iter().rev() {
        match n {
            LogicalPlan::Projection(p) => {
                let mut expr = p.expr.clone();
                for (key, name) in current.iter().zip(key_names) {
                    expr.push(Expr::Column(key.clone()).alias(name));
                }
                plan = LogicalPlan::Projection(Projection::try_new(expr, Arc::new(plan))?);
                current = key_names.iter().map(Column::from_name).collect();
            }
            LogicalPlan::SubqueryAlias(a) => {
                plan = LogicalPlan::SubqueryAlias(SubqueryAlias::try_new(
                    Arc::new(plan),
                    a.alias.clone(),
                )?);
                current = current
                    .iter()
                    .map(|c| Column::new(Some(a.alias.clone()), c.name.clone()))
                    .collect();
            }
            _ => unreachable!("the stack holds projections and aliases"),
        }
    }
    Ok((plan, current))
}
