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

//! Prod-DS query_92: `upper(col)` and `lower(col)` of a column that the same WHERE fixes to an
//! ASCII string literal.
//!
//! GQE has no `upper`, its `lower` (F43d) fails on non-ASCII text at run time, and cuDF's case
//! mapping is not proven equal to DuckDB's (utf8proc) beyond ASCII; no load statistic proves a
//! column ASCII. In a Filter whose predicate
//! is a conjunction with `col = '<s>'` (either orientation, `s` ASCII), every row that the Filter
//! keeps has `col = s` (not NULL, bytewise equal in both systems), so `upper(col)` is
//! `s.to_ascii_uppercase()` there, which is DuckDB's upper of an ASCII string, and likewise
//! `lower`. Rows the Filter drops do not matter: neither function fails. [`StringCaseOfEquals`]
//! replaces such calls in the other conjuncts by that literal. Every other `upper` and `lower`
//! is left as written: `upper` fails in GQE, `lower` fails there on a non-ASCII string.

use datafusion::common::Result;
use datafusion::common::config::ConfigOptions;
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::{Column, ScalarValue};
use datafusion::logical_expr::utils::{conjunction, split_conjunction};
use datafusion::logical_expr::{BinaryExpr, Expr, Filter, LogicalPlan, Operator};
use datafusion::optimizer::AnalyzerRule;

/// The analyzer rule of this module, after type coercion.
#[derive(Debug, Default)]
pub struct StringCaseOfEquals;

impl AnalyzerRule for StringCaseOfEquals {
    fn name(&self) -> &str {
        "gqe_string_case_of_equals"
    }

    fn analyze(&self, plan: LogicalPlan, _config: &ConfigOptions) -> Result<LogicalPlan> {
        Ok(plan.transform_up_with_subqueries(rewrite_filter)?.data)
    }
}

/// The string of an ASCII string literal (`Utf8`, `LargeUtf8` or `Utf8View`).
fn ascii_literal(e: &Expr) -> Option<&str> {
    match e {
        Expr::Literal(
            ScalarValue::Utf8(Some(s)) | ScalarValue::LargeUtf8(Some(s)) | ScalarValue::Utf8View(Some(s)),
            _,
        ) if s.is_ascii() => Some(s),
        _ => None,
    }
}

/// `value` as a literal of the string type of `like`.
fn string_like(like: &ScalarValue, value: String) -> Option<ScalarValue> {
    match like {
        ScalarValue::Utf8(_) => Some(ScalarValue::Utf8(Some(value))),
        ScalarValue::LargeUtf8(_) => Some(ScalarValue::LargeUtf8(Some(value))),
        ScalarValue::Utf8View(_) => Some(ScalarValue::Utf8View(Some(value))),
        _ => None,
    }
}

fn rewrite_filter(plan: LogicalPlan) -> Result<Transformed<LogicalPlan>> {
    let LogicalPlan::Filter(filter) = plan else {
        return Ok(Transformed::no(plan));
    };
    let conjuncts: Vec<Expr> = split_conjunction(&filter.predicate).into_iter().cloned().collect();
    // col = 's' conjuncts: (column, literal).
    let mut fixed: Vec<(Column, ScalarValue)> = vec![];
    for c in &conjuncts {
        if let Expr::BinaryExpr(BinaryExpr { left, op: Operator::Eq, right }) = c {
            let pair = match (left.as_ref(), right.as_ref()) {
                (Expr::Column(col), lit) | (lit, Expr::Column(col)) if ascii_literal(lit).is_some() => {
                    match lit {
                        Expr::Literal(v, _) => Some((col.clone(), v.clone())),
                        _ => None,
                    }
                }
                _ => None,
            };
            fixed.extend(pair);
        }
    }
    if fixed.is_empty() {
        return Ok(Transformed::no(LogicalPlan::Filter(filter)));
    }
    let mut changed = false;
    let mut rewritten = Vec::with_capacity(conjuncts.len());
    for c in conjuncts {
        let t = c.transform_up(|e| {
            let Expr::ScalarFunction(f) = &e else {
                return Ok(Transformed::no(e));
            };
            let name = f.func.name();
            let [Expr::Column(col)] = f.args.as_slice() else {
                return Ok(Transformed::no(e));
            };
            if name != "upper" && name != "lower" {
                return Ok(Transformed::no(e));
            }
            let Some((_, value)) = fixed.iter().find(|(c, _)| c == col) else {
                return Ok(Transformed::no(e));
            };
            let Some(text) = ascii_literal(&Expr::Literal(value.clone(), None)).map(str::to_string)
            else {
                return Ok(Transformed::no(e));
            };
            let cased =
                if name == "upper" { text.to_ascii_uppercase() } else { text.to_ascii_lowercase() };
            match string_like(value, cased) {
                Some(v) => Ok(Transformed::yes(Expr::Literal(v, None))),
                None => Ok(Transformed::no(e)),
            }
        })?;
        changed |= t.transformed;
        rewritten.push(t.data);
    }
    if !changed {
        return Ok(Transformed::no(LogicalPlan::Filter(filter)));
    }
    let predicate = conjunction(rewritten).expect("a Filter has a predicate");
    Ok(Transformed::yes(LogicalPlan::Filter(Filter::try_new(predicate, filter.input)?)))
}
