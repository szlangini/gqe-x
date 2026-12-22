// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! F48 piece 1 (Prod-DS query_19): a grouping key that gqe-cli proves functionally dependent on
//! the other keys of its aggregate is dropped and carried as `MIN(k)`.
//!
//! query_19 groups `BY ss_items.item_id, ss_item_rev`, where `ss_item_rev` is the SUM output of
//! the CTE `ss_items`, which is grouped by `i_item_id` (output `item_id`). The key `ss_item_rev`
//! is a computed DECIMAL, which `distinct::check_physical_domain` refuses as a key (GQE computes
//! it in FLOAT64), although it cannot split or merge a group: within one execution every row with
//! the same `item_id` carries a copy of the one `ss_item_rev` of that CTE row.
//!
//! The rule runs on the coerced plan, right before the coerced-plan check, and rewrites an
//! aggregate whose grouping keys are all bare columns:
//!
//! `Aggregate(keys K' ∪ {k}, aggs A)` becomes
//! `Projection(K', MIN(k) AS k, A in the original order and names) ← Aggregate(K', A ∪ {MIN(k)})`
//!
//! for a DECIMAL key k that the coerced check would refuse as a grouping key (nothing else changes) and
//! that the proof below shows dependent on K'. Then every group of K' holds one value of k (NULL
//! included: MIN of only NULLs is NULL), so the groups of K' are the groups of K' ∪ {k}, and
//! MIN(k) is that value. The output schema is the original aggregate's.
//!
//! **The proof (gqe-cli's own, not DataFusion's functional-dependency metadata).** The aggregate's
//! input is walked down through *row-mapping* nodes: projections, aliases, filters, sorts, limits
//! and INNER joins. Every row of the input comes from exactly one row of each node of that region
//! (an inner join row from one row of each side). A column is followed through bare column
//! references (a projection's `c` or `c AS x`, a join's side) to its *atom*: (the path of the node
//! where it stops, its output index). Two columns with one atom are equal on every row (NULL
//! included). Each conjunct `a = b` of a filter, an inner join condition or an inner join's `on`
//! (NULLs never equal) of bare columns of one type with byte equality (integers, strings, DATE,
//! BOOLEAN; no floating-point or DECIMAL value: `-0.0 = 0.0`) makes the atoms of a and b equal
//! on every row above it. k is dependent on K' if its atom is a column of an aggregate node G
//! without grouping sets and each grouping key of G (atom (G, j)) is equal by these facts to the
//! atom of a key in K'. G outputs one row per distinct key tuple, so the K' values of a row fix
//! G's row and hence k. Paths identify nodes, so the two sides of a self-join of one CTE (one
//! shared plan node) are distinct.

use std::collections::HashMap;
use std::sync::Arc;

use datafusion::arrow::datatypes::DataType;
use datafusion::common::config::ConfigOptions;
use datafusion::common::tree_node::Transformed;
use datafusion::common::{Column, NullEquality, Result};
use datafusion::logical_expr::utils::split_conjunction;
use datafusion::logical_expr::{
    Aggregate, BinaryExpr, Expr, ExprSchemable, JoinType, LogicalPlan, Operator, Projection,
};
use datafusion::optimizer::AnalyzerRule;

/// The name prefix of the MIN of a dropped key in the rewritten aggregate.
const MIN_PREFIX: &str = "__gqe_dependent_key_";

/// The deepest region that the proof follows.
const MAX_DEPTH: usize = 256;

/// The analyzer rule (module documentation).
#[derive(Debug, Default)]
pub struct DependentGroupingKeys;

impl AnalyzerRule for DependentGroupingKeys {
    fn analyze(&self, plan: LogicalPlan, _config: &ConfigOptions) -> Result<LogicalPlan> {
        plan.transform_up_with_subqueries(|node| match node {
            LogicalPlan::Aggregate(aggregate) => rewrite(aggregate),
            node => Ok(Transformed::no(node)),
        })
        .map(|t| t.data)
    }

    fn name(&self) -> &str {
        "gqe_dependent_grouping_keys"
    }
}

/// The aggregate with its dependent refused keys carried as MIN, or unchanged.
fn rewrite(aggregate: Aggregate) -> Result<Transformed<LogicalPlan>> {
    let unchanged = |a: Aggregate| Ok(Transformed::no(LogicalPlan::Aggregate(a)));
    let input = aggregate.input.as_ref();
    let Some(keys) = aggregate
        .group_expr
        .iter()
        .map(|k| match k {
            Expr::Column(c) => input.schema().index_of_column(c).ok(),
            _ => None,
        })
        .collect::<Option<Vec<usize>>>()
    else {
        return unchanged(aggregate);
    };
    let refused: Vec<bool> = aggregate
        .group_expr
        .iter()
        .map(|k| {
            // Review B1: only DECIMAL keys, the documented target (a FLOAT key would carry MIN
            // over NaN).
            k.get_type(input.schema()).is_ok_and(|t| {
                matches!(t, DataType::Decimal128(..) | DataType::Decimal256(..))
            }) && crate::distinct::check_physical_domain(k, input, "a grouping key").is_err()
        })
        .collect();
    if !refused.iter().any(|r| *r) {
        return unchanged(aggregate);
    }
    let facts = Facts::of(input);
    // Drop refused keys one at a time; each is proven on the keys that remain.
    let mut kept: Vec<bool> = vec![true; keys.len()];
    for i in 0..keys.len() {
        if !refused[i] {
            continue;
        }
        let others: Vec<usize> = (0..keys.len())
            .filter(|j| *j != i && kept[*j])
            .map(|j| keys[j])
            .collect();
        if facts.dependent(input, keys[i], &others) {
            kept[i] = false;
        }
    }
    if kept.iter().all(|k| *k) {
        return unchanged(aggregate);
    }
    let names: Vec<String> = (0..keys.len())
        .filter(|i| !kept[*i])
        .map(|i| format!("{MIN_PREFIX}{i}"))
        .collect();
    if names
        .iter()
        .any(|n| aggregate.schema.fields().iter().any(|f| f.name() == n))
    {
        return unchanged(aggregate);
    }
    let group_expr: Vec<Expr> = (0..keys.len())
        .filter(|i| kept[*i])
        .map(|i| aggregate.group_expr[i].clone())
        .collect();
    let mut aggr_expr = aggregate.aggr_expr.clone();
    let mut mins = HashMap::new();
    for i in (0..keys.len()).filter(|i| !kept[*i]) {
        mins.insert(i, group_expr.len() + aggr_expr.len());
        aggr_expr.push(
            datafusion::functions_aggregate::expr_fn::min(aggregate.group_expr[i].clone())
                .alias(format!("{MIN_PREFIX}{i}")),
        );
    }
    let original = aggregate.schema.clone();
    let inner = LogicalPlan::Aggregate(Aggregate::try_new(
        aggregate.input.clone(),
        group_expr,
        aggr_expr,
    )?);
    let inner_schema = inner.schema().clone();
    let at = |index: usize| Expr::Column(Column::from(inner_schema.qualified_field(index)));
    let mut exprs = vec![];
    let mut next_key = 0;
    for (i, (qualifier, field)) in original.iter().enumerate() {
        let value = if i < keys.len() {
            match kept[i] {
                true => {
                    next_key += 1;
                    at(next_key - 1)
                }
                false => at(mins[&i]),
            }
        } else {
            at(next_key + (i - keys.len()))
        };
        exprs.push(value.alias_qualified(qualifier.cloned(), field.name()));
    }
    Ok(Transformed::yes(LogicalPlan::Projection(
        Projection::try_new_with_schema(exprs, Arc::new(inner), original)?,
    )))
}

/// A column at a node of the region: (path of child indexes from the aggregate input, output
/// index).
type Atom = (Vec<usize>, usize);

/// The equalities of the row-mapping region below an aggregate (module documentation).
struct Facts {
    parent: HashMap<Atom, Atom>,
}

/// Whether `t` compares by byte equality, so that `a = b` makes a and b the same value.
fn byte_equality(t: &DataType) -> bool {
    t.is_integer()
        || matches!(
            t,
            DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View | DataType::Date32
                | DataType::Boolean
        )
}

/// Whether rows of `plan` map to exactly one row of each input (module documentation).
fn row_mapping(plan: &LogicalPlan) -> bool {
    match plan {
        LogicalPlan::Projection(_)
        | LogicalPlan::SubqueryAlias(_)
        | LogicalPlan::Filter(_)
        | LogicalPlan::Sort(_)
        | LogicalPlan::Limit(_) => true,
        LogicalPlan::Join(j) => {
            j.join_type == JoinType::Inner
                && j.schema.fields().len()
                    == j.left.schema().fields().len() + j.right.schema().fields().len()
        }
        _ => false,
    }
}

/// The atom of output column `index` of `plan` at `path`.
pub(crate) fn atom(plan: &LogicalPlan, path: &mut Vec<usize>, index: usize, depth: usize) -> Option<Atom> {
    if depth > MAX_DEPTH {
        return None;
    }
    let stop = |path: &Vec<usize>| Some((path.clone(), index));
    if !row_mapping(plan) {
        return stop(path);
    }
    let (child, child_index) = match plan {
        LogicalPlan::Projection(p) => match crate::decimal::strip_alias(p.expr.get(index)?) {
            Expr::Column(c) => (0, p.input.schema().index_of_column(c).ok()?),
            _ => return stop(path),
        },
        LogicalPlan::Join(j) => {
            let left = j.left.schema().fields().len();
            match index < left {
                true => (0, index),
                false => (1, index - left),
            }
        }
        _ => (0, index),
    };
    path.push(child);
    let found = atom(plan.inputs()[child], path, child_index, depth + 1);
    path.pop();
    found
}

impl Facts {
    /// The equalities of the region below `input`.
    fn of(input: &LogicalPlan) -> Facts {
        let mut facts = Facts {
            parent: HashMap::new(),
        };
        facts.collect(input, &mut vec![], 0);
        facts
    }

    fn find(&self, mut a: Atom) -> Atom {
        while let Some(p) = self.parent.get(&a) {
            if *p == a {
                break;
            }
            a = p.clone();
        }
        a
    }

    fn union(&mut self, a: Atom, b: Atom) {
        let (a, b) = (self.find(a), self.find(b));
        if a != b {
            self.parent.insert(a, b);
        }
    }

    /// Records the conjunct `a = b` of bare columns that `resolve` resolves to atoms.
    fn equality(
        &mut self,
        e: &Expr,
        resolve: &dyn Fn(&Column) -> Option<(Atom, DataType)>,
    ) {
        let Expr::BinaryExpr(BinaryExpr {
            left,
            op: Operator::Eq,
            right,
        }) = e
        else {
            return;
        };
        let (Expr::Column(l), Expr::Column(r)) = (left.as_ref(), right.as_ref()) else {
            return;
        };
        if let (Some((a, ta)), Some((b, tb))) = (resolve(l), resolve(r))
            && ta == tb
            && byte_equality(&ta)
        {
            self.union(a, b);
        }
    }

    fn collect(&mut self, plan: &LogicalPlan, path: &mut Vec<usize>, depth: usize) {
        if depth > MAX_DEPTH || !row_mapping(plan) {
            return;
        }
        match plan {
            LogicalPlan::Filter(f) => {
                let mut child = path.clone();
                child.push(0);
                let resolve = |c: &Column| resolve(&f.input, &child, c, depth);
                for conjunct in split_conjunction(&f.predicate) {
                    self.equality(conjunct, &resolve);
                }
            }
            LogicalPlan::Join(j) if j.null_equality == NullEquality::NullEqualsNothing => {
                let (mut left, mut right) = (path.clone(), path.clone());
                left.push(0);
                right.push(1);
                for (l, r) in &j.on {
                    if let (Expr::Column(l), Expr::Column(r)) = (l, r)
                        && let (Some((a, ta)), Some((b, tb))) = (
                            resolve(&j.left, &left, l, depth),
                            resolve(&j.right, &right, r, depth),
                        )
                        && ta == tb
                        && byte_equality(&ta)
                    {
                        self.union(a, b);
                    }
                }
                if let Some(filter) = &j.filter {
                    let here = path.clone();
                    let resolve = |c: &Column| resolve(plan, &here, c, depth);
                    for conjunct in split_conjunction(filter) {
                        self.equality(conjunct, &resolve);
                    }
                }
            }
            _ => {}
        }
        for (i, child) in plan.inputs().into_iter().enumerate() {
            path.push(i);
            self.collect(child, path, depth + 1);
            path.pop();
        }
    }

    /// Whether input column `key` of an aggregate over `input` is dependent on the input columns
    /// `others` (module documentation).
    fn dependent(&self, input: &LogicalPlan, key: usize, others: &[usize]) -> bool {
        let Some((path, _)) = atom(input, &mut vec![], key, 0) else {
            return false;
        };
        let Some(LogicalPlan::Aggregate(source)) = node_at(input, &path) else {
            return false;
        };
        if source
            .group_expr
            .iter()
            .any(|e| matches!(e, Expr::GroupingSet(_)))
        {
            return false;
        }
        let classes: Vec<Atom> = others
            .iter()
            .filter_map(|o| atom(input, &mut vec![], *o, 0))
            .map(|a| self.find(a))
            .collect();
        (0..source.group_expr.len())
            .all(|j| classes.contains(&self.find((path.clone(), j))))
    }
}

/// The atom and type of column `c` of `plan` at `path`.
fn resolve(plan: &LogicalPlan, path: &[usize], c: &Column, depth: usize) -> Option<(Atom, DataType)> {
    let i = plan.schema().index_of_column(c).ok()?;
    let t = plan.schema().field(i).data_type().clone();
    Some((atom(plan, &mut path.to_vec(), i, depth + 1)?, t))
}

/// The node at `path` below `plan`.
pub(crate) fn node_at<'a>(plan: &'a LogicalPlan, path: &[usize]) -> Option<&'a LogicalPlan> {
    match path.split_first() {
        None => Some(plan),
        Some((i, rest)) => node_at(plan.inputs().get(*i)?, rest),
    }
}
