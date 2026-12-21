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

//! F23b (design `F23-SEMI-FIRSTVALUE.md`, "(b) F23b implementation design"): `SELECT DISTINCT ON
//! (k) ... ORDER BY k, o` (SNB bi-14a/b).
//!
//! DataFusion's optimizer turns a DISTINCT ON into `first_value(x ORDER BY k, o)` aggregates
//! (`replace_distinct_aggregate`), which GQE refuses: it ignores the ordering of aggregate inputs.
//! [`DistinctOnAsRowNumber`], an analyzer rule after type coercion, plans it before then as the
//! ordered window of F19a:
//!
//! ```text
//! Projection: <select items> AS <the DISTINCT ON's output names>
//!   Sort: <the ORDER BY items of the ON keys>
//!     Filter: CAST(__gqe_distinct_on_rn AS Int64) = Int64(1)
//!       WindowAggr: ROW_NUMBER() PARTITION BY [k] ORDER BY [k, o] AS __gqe_distinct_on_rn
//!         <input>
//! ```
//!
//! The Sort mirrors DataFusion's replacement (its aggregate is sorted by the ON keys); the filter is
//! what type coercion makes of a written `rn = 1`. ROW_NUMBER 1 of a partition is the first row of
//! the group in the order, which is `first_value`'s row whenever (ON, ORDER BY) is unique. The
//! window is an ordinary ordered ROW_NUMBER of the analyzed plan, so F19a's guard verifies its
//! keys (crate::guard, OrderedWindow), and the engine raises on duplicate (PARTITION BY, ORDER BY)
//! tuples and on a NULL in a DESC key: where DuckDB picks an undefined row, GQE fails. A DISTINCT
//! ON without ORDER BY (DuckDB: any row of each group) is refused.
//!
//! F27-U (design `F27-RECURSIVE-CTE.md` §10; SNB bi-15a/b, bi-20b): when every select item is
//! one of the ON and ORDER BY expressions, rows that tie on all of them select the same values,
//! so DuckDB's result does not depend on which one it keeps. The window then reads the distinct
//! rows of those keys ([`deduplicated`]), which no longer tie:
//!
//! ```text
//! Projection: <select items as key columns> AS <output names>
//!   Sort / Filter / WindowAggr over the key columns, as above
//!     Distinct:
//!       Projection: <key_0> AS __gqe_distinct_on_key_0, ...
//!         <input>
//! ```

use std::sync::Arc;

use datafusion::common::config::ConfigOptions;
use datafusion::common::tree_node::Transformed;
use datafusion::common::{Column, Result, ScalarValue, plan_err};
use datafusion::functions_window::expr_fn::row_number;
use datafusion::logical_expr::{
    Cast, Distinct, DistinctOn, Expr, ExprFunctionExt, ExprSchemable, Filter, LogicalPlan,
    Projection, Sort, SortExpr, Window, lit,
};
use datafusion::arrow::datatypes::DataType;
use datafusion::optimizer::AnalyzerRule;

/// The prefix of the row number column of [`DistinctOnAsRowNumber`].
const ROW_NUMBER: &str = "__gqe_distinct_on_rn";

/// The prefix of the key columns of F27-U's deduplication ([`deduplicated`]).
const KEY: &str = "__gqe_distinct_on_key";

/// F23b: every DISTINCT ON as an ordered ROW_NUMBER window (module documentation).
#[derive(Debug, Default)]
pub struct DistinctOnAsRowNumber;

impl AnalyzerRule for DistinctOnAsRowNumber {
    fn name(&self) -> &str {
        "gqe_distinct_on_as_row_number"
    }

    fn analyze(&self, plan: LogicalPlan, _config: &ConfigOptions) -> Result<LogicalPlan> {
        Ok(plan
            .transform_up_with_subqueries(|node| match node {
                LogicalPlan::Distinct(Distinct::On(on)) => Ok(Transformed::yes(lower(on)?)),
                node => Ok(Transformed::no(node)),
            })?
            .data)
    }
}

/// The lowering of `distinct` (module documentation).
fn lower(distinct: DistinctOn) -> Result<LogicalPlan> {
    let DistinctOn {
        mut on_expr,
        mut select_expr,
        sort_expr,
        mut input,
        schema,
    } = distinct;
    let Some(mut sort_expr) = sort_expr else {
        return plan_err!(
            "GQE plans DISTINCT ON only with an ORDER BY: without one, DuckDB returns any row of \
             each group"
        );
    };
    // F27-U: the window over the distinct rows of the keys, which replace the expressions.
    if let Some(keys) = deduplicated(&on_expr, &select_expr, &sort_expr, &input) {
        let taken: std::collections::HashSet<&String> =
            input.schema().fields().iter().map(|f| f.name()).collect();
        let names: Vec<String> = (0..)
            .map(|i| format!("{KEY}_{i}"))
            .filter(|name| !taken.contains(name))
            .take(keys.len())
            .collect();
        let projection = keys.iter().zip(&names).map(|(k, n)| k.clone().alias(n)).collect();
        let projection = LogicalPlan::Projection(Projection::try_new(projection, input)?);
        input = Arc::new(LogicalPlan::Distinct(Distinct::All(Arc::new(projection))));
        let column = |e: &Expr| {
            let i = keys.iter().position(|k| k == strip(e)).expect("a key");
            Expr::Column(Column::new_unqualified(&names[i]))
        };
        on_expr = on_expr.iter().map(column).collect();
        select_expr = select_expr.iter().map(column).collect();
        for sort in &mut sort_expr {
            sort.expr = column(&sort.expr);
        }
    }
    // A name no column of the input has.
    let names: std::collections::HashSet<&String> =
        input.schema().fields().iter().map(|f| f.name()).collect();
    let rn = (0..)
        .map(|i| format!("{ROW_NUMBER}_{i}"))
        .find(|name| !names.contains(name))
        .expect("a free name");
    let window = row_number()
        .partition_by(on_expr.clone())
        .order_by(sort_expr.clone())
        .build()?
        .alias(&rn);
    let window = LogicalPlan::Window(Window::try_new(vec![window], input)?);
    let first = Expr::Cast(Cast::new(
        Box::new(Expr::Column(Column::new_unqualified(&rn))),
        DataType::Int64,
    ))
    .eq(lit(ScalarValue::Int64(Some(1))));
    let filtered = LogicalPlan::Filter(Filter::try_new(first, Arc::new(window))?);
    let mut on_sort = sort_expr;
    on_sort.truncate(on_expr.len());
    let sorted = LogicalPlan::Sort(Sort {
        expr: on_sort,
        input: Arc::new(filtered),
        fetch: None,
    });
    let output = select_expr
        .into_iter()
        .zip(schema.iter())
        .map(|(e, (qualifier, field))| e.alias_qualified(qualifier.cloned(), field.name()))
        .collect();
    Ok(LogicalPlan::Projection(Projection::try_new(output, Arc::new(sorted))?))
}

/// `e` without aliases.
fn strip(e: &Expr) -> &Expr {
    match e {
        Expr::Alias(alias) => strip(&alias.expr),
        e => e,
    }
}

/// F27-U: the keys (the ON and ORDER BY expressions, each once) of a DISTINCT ON whose select
/// items are all keys, or `None` (module documentation). The keys must be of types whose
/// equality in GQE is DuckDB's: integers, BOOLEAN, VARCHAR, DATE and TIMESTAMP, and DOUBLE in an
/// ORDER BY item, whose bit equality differs from DuckDB's only for NaN and -0.0. The ROW_NUMBER
/// over the distinct rows orders by every DOUBLE key, and the engine refuses a NaN, an infinity or
/// -0.0 in a FLOAT64 order key on the GPU (ordered_window.cpp), so GQE fails where the
/// equalities differ. crate::guard admits the DOUBLE columns of this DISTINCT only below such a
/// filtered ROW_NUMBER.
fn deduplicated(
    on_expr: &[Expr],
    select_expr: &[Expr],
    sort_expr: &[SortExpr],
    input: &LogicalPlan,
) -> Option<Vec<Expr>> {
    let mut keys: Vec<Expr> = vec![];
    for e in on_expr.iter().chain(sort_expr.iter().map(|s| &s.expr)) {
        let e = strip(e);
        if !keys.contains(e) {
            keys.push(e.clone());
        }
    }
    if !select_expr.iter().all(|e| keys.contains(strip(e))) {
        return None;
    }
    for key in &keys {
        let ordered = sort_expr.iter().any(|s| strip(&s.expr) == key);
        match key.get_type(input.schema()).ok()? {
            DataType::Float64 if ordered => {}
            DataType::Boolean
            | DataType::Int8
            | DataType::Int16
            | DataType::Int32
            | DataType::Int64
            | DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::UInt64
            | DataType::Utf8
            | DataType::Utf8View
            | DataType::LargeUtf8
            | DataType::Date32
            | DataType::Timestamp(..) => {}
            _ => return None,
        }
    }
    Some(keys)
}
