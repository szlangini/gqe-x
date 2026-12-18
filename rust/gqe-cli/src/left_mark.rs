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

//! F25a (design `F25-LEFT-MARK.md`): mark joins.
//!
//! DataFusion 52.5 plans an EXISTS or IN subquery inside an expression of a filter (`a OR EXISTS
//! (...)`, `NOT (... OR EXISTS (...))`, `CASE WHEN EXISTS (...) ...`; Prod-DS query_26,
//! query_47) as a LeftMark join: every left row, and a column `mark` that is true if some right
//! row matches its keys. That is Substrait join type 11, which GQE cannot read. [`lower_left_marks`]
//! lowers each LeftMark join of the optimized plan to operators GQE executes:
//!
//! ```text
//! Projection: <left columns>, __gqe_mark_<n> IS NOT NULL AS <qualifier>.mark
//!   Left Join: <left keys> = __gqe_mark_<n>_k<i>
//!     <left input>
//!     Projection: __gqe_mark_<n>_k<i>, Int32(1) AS __gqe_mark_<n>
//!       Aggregate: groupBy=[[<right keys> AS __gqe_mark_<n>_k<i>]], aggr=[[]]
//!         <right input>
//! ```
//!
//! The distinct right keys match each left row at most once, so the left join keeps exactly the
//! left rows. Keys that never match NULL (DataFusion's NullEqualsNothing) leave a left row with a
//! NULL key, or one without a matching right key, unmatched; its marker is NULL, and its mark is
//! false. The marker is a constant of the distinct keys, not a right key (which may be NULL in the
//! right input), and the mark is never NULL, as DataFusion's.
//!
//! DataFusion's mark is the SQL value of EXISTS. For `x [NOT] IN (subquery)` SQL is NULL where x
//! is NULL, or where no row matches and the subquery has a NULL, and DataFusion's mark is false
//! (DuckDB: `k < 0 OR k NOT IN (SELECT k FROM r)` with r = {1, NULL} returns no row, DataFusion
//! the rows with k = 2 or NULL). Its optimized plan is that of an EXISTS, so the IN subqueries are
//! checked on the analyzed plan ([`check_in_subqueries`]): every IN subquery that is not a
//! top-level conjunct of a filter (DataFusion's semi and anti joins) must have an operand and a
//! subquery column that cannot be NULL. Refused as well: a mark join with a further condition or
//! without an equality key, and one whose keys match NULL.

use std::sync::Arc;

use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{Column, DFSchema, NullEquality, Result, plan_err};
use datafusion::logical_expr::expr::InSubquery;
use datafusion::logical_expr::utils::split_conjunction;
use datafusion::logical_expr::{
    Aggregate, Expr, ExprSchemable, Join, JoinConstraint, JoinType, LogicalPlan, Projection, lit,
};

/// The prefix of the columns that [`lower_left_marks`] adds.
const MARK_PREFIX: &str = "__gqe_mark_";

/// Whether `plan` has a LeftMark join at any depth, subqueries included.
fn has_left_mark(plan: &LogicalPlan) -> bool {
    let mut found = false;
    let _ = plan.apply_with_subqueries(|node| {
        if matches!(node, LogicalPlan::Join(join) if join.join_type == JoinType::LeftMark) {
            found = true;
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    });
    found
}

/// Lowers every LeftMark join of the optimized `plan` (module documentation). `analyzed` returns
/// the statement's analyzed, not yet optimized plan; it is called only if `plan` has a LeftMark
/// join, so a plan without one is returned unchanged.
pub fn lower_left_marks(
    plan: LogicalPlan,
    analyzed: impl FnOnce() -> Result<LogicalPlan>,
) -> Result<LogicalPlan> {
    if !has_left_mark(&plan) {
        return Ok(plan);
    }
    check_in_subqueries(&analyzed()?)?;
    let mut next = 0usize;
    let lowered = plan
        .transform_up_with_subqueries(|node| match node {
            LogicalPlan::Join(join) if join.join_type == JoinType::LeftMark => {
                let n = next;
                next += 1;
                Ok(Transformed::yes(lower_join(join, n)?))
            }
            node => Ok(Transformed::no(node)),
        })?
        .data;
    Ok(lowered)
}

/// The lowering of the LeftMark join `join` (module documentation); `n` numbers its columns.
fn lower_join(join: Join, n: usize) -> Result<LogicalPlan> {
    if join.null_equality != NullEquality::NullEqualsNothing {
        return plan_err!(
            "GQE plans an EXISTS or IN subquery inside an expression (a mark join) only on keys \
             that never match NULL"
        );
    }
    if let Some(filter) = &join.filter {
        return plan_err!(
            "GQE plans an EXISTS or IN subquery inside an expression (a mark join) only on equality \
             keys, not with the further condition {filter}"
        );
    }
    if join.on.is_empty() {
        return plan_err!(
            "GQE plans an EXISTS or IN subquery inside an expression (a mark join) only on equality \
             keys, and this one has none"
        );
    }
    let keys: Vec<String> = (0..join.on.len())
        .map(|i| format!("{MARK_PREFIX}{n}_k{i}"))
        .collect();
    let marker = format!("{MARK_PREFIX}{n}");
    let key_column = |name: &str| Expr::Column(Column::new_unqualified(name));

    let (left_keys, right_keys): (Vec<Expr>, Vec<Expr>) = join.on.iter().cloned().unzip();
    let group = right_keys
        .into_iter()
        .zip(&keys)
        .map(|(key, name)| key.alias(name))
        .collect();
    let distinct = Aggregate::try_new(Arc::clone(&join.right), group, vec![])?;
    let mut marked: Vec<Expr> = keys.iter().map(|k| key_column(k)).collect();
    marked.push(lit(1i32).alias(&marker));
    let marked = Projection::try_new(marked, Arc::new(LogicalPlan::Aggregate(distinct)))?;

    let on = left_keys
        .into_iter()
        .zip(&keys)
        .map(|(left, name)| (left, key_column(name)))
        .collect();
    let left_join = Join::try_new(
        Arc::clone(&join.left),
        Arc::new(LogicalPlan::Projection(marked)),
        on,
        None,
        JoinType::Left,
        JoinConstraint::On,
        NullEquality::NullEqualsNothing,
    )?;

    let mark_index = join.schema.fields().len() - 1;
    let (mark_qualifier, mark_field) = join.schema.qualified_field(mark_index);
    let mut output: Vec<Expr> = join
        .left
        .schema()
        .iter()
        .map(|(qualifier, field)| Expr::Column(Column::new(qualifier.cloned(), field.name())))
        .collect();
    output.push(
        Expr::IsNotNull(Box::new(key_column(&marker)))
            .alias_qualified(mark_qualifier.cloned(), mark_field.name()),
    );
    let lowered = Projection::try_new(output, Arc::new(LogicalPlan::Join(left_join)))?;
    // The parents keep the LeftMark join's schema: the same names, types and nullability.
    let same = lowered.schema.fields().len() == join.schema.fields().len()
        && lowered
            .schema
            .iter()
            .zip(join.schema.iter())
            .all(|((q1, f1), (q2, f2))| {
                q1 == q2
                    && f1.name() == f2.name()
                    && f1.data_type() == f2.data_type()
                    && f1.is_nullable() == f2.is_nullable()
            });
    if !same {
        return plan_err!(
            "GQE's lowering of a mark join changed its schema from {} to {}",
            join.schema,
            lowered.schema
        );
    }
    Ok(LogicalPlan::Projection(lowered))
}

/// Refuses an IN subquery of the analyzed `plan` (any depth) that DataFusion may plan as a mark
/// join, i.e. that is not a top-level conjunct `[NOT] x [NOT] IN (...)` of a filter, unless its
/// operand and its subquery column cannot be NULL.
fn check_in_subqueries(plan: &LogicalPlan) -> Result<()> {
    let mut refused = None;
    plan.apply_with_subqueries(|node| {
        let schema: &DFSchema = match node.inputs().as_slice() {
            [input] => input.schema(),
            _ => node.schema(),
        };
        let mut check = |expr: &Expr| {
            expr.apply(|e| {
                if let Expr::InSubquery(in_subquery) = e {
                    if may_be_null(in_subquery, schema) {
                        refused = Some(e.to_string());
                        return Ok(TreeNodeRecursion::Stop);
                    }
                }
                Ok(TreeNodeRecursion::Continue)
            })
        };
        match node {
            LogicalPlan::Filter(filter) => {
                for conjunct in split_conjunction(&filter.predicate) {
                    let top = match conjunct {
                        Expr::Not(inner) => match inner.as_ref() {
                            Expr::InSubquery(in_subquery) => Some(in_subquery),
                            _ => None,
                        },
                        Expr::InSubquery(in_subquery) => Some(in_subquery),
                        _ => None,
                    };
                    match top {
                        // DataFusion's semi or anti join; only its operand is checked.
                        Some(in_subquery) => check(&in_subquery.expr)?,
                        None => check(conjunct)?,
                    };
                }
            }
            node => {
                node.apply_expressions(|e| check(e))?;
            }
        }
        Ok(if refused.is_some() {
            TreeNodeRecursion::Stop
        } else {
            TreeNodeRecursion::Continue
        })
    })?;
    match refused {
        Some(expr) => plan_err!(
            "GQE does not plan an IN subquery inside an expression whose operand or subquery \
             column may be NULL ({expr}): DataFusion's mark join makes it false where SQL makes it \
             NULL"
        ),
        None => Ok(()),
    }
}

/// Whether the operand or the subquery column of `in_subquery` may be NULL (also if that cannot
/// be decided). `schema` is the schema of the operand.
fn may_be_null(in_subquery: &InSubquery, schema: &DFSchema) -> bool {
    let operand = in_subquery.expr.nullable(schema).unwrap_or(true);
    let fields = in_subquery.subquery.subquery.schema().fields();
    let column = fields.first().is_none_or(|f| f.is_nullable());
    operand || column
}
