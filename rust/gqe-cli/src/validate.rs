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

//! Rejection of plans that GQE would execute with different semantics.
//!
//! The `datafusion-substrait` producer drops some aggregate and window
//! modifiers without an error, and GQE lowers `ANY_VALUE` to `MIN`. A plan
//! with such a modifier would therefore run as a different query. This module
//! rejects those plans before they are serialized:
//!
//! - `ANY_VALUE` with an aggregate ordering. DuckDB returns the first non-NULL
//!   value in that order, which `MIN` does not compute.
//! - `ANY_VALUE` as a window function.
//! - Other aggregates with an ordering, except `MIN`, `MAX` and `COUNT`. GQE's
//!   consumer ignores the ordering, which changes for example a floating-point
//!   `SUM`.
//! - Window functions with DISTINCT or FILTER. The producer serializes them as
//!   plain window functions (`window_function.rs`, `invocation: 0`).
//! - Aggregate and window functions with `IGNORE NULLS`, which the producer
//!   drops.
//! - DISTINCT aggregates over a cast that can merge distinct values (for
//!   example the `BIGINT` to `DOUBLE` coercion of `AVG`). DataFusion's
//!   `single_distinct_to_groupby` would group on the cast values.
//!
//! The check runs twice: as an analyzer rule on the plan as written, and as
//! the last optimizer rule on the plan that is serialized.

use datafusion::common::config::ConfigOptions;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{DFSchema, Result, plan_err};
use datafusion::logical_expr::expr::{NullTreatment, WindowFunction};
use datafusion::logical_expr::{Expr, LogicalPlan};
use datafusion::optimizer::analyzer::AnalyzerRule;
use datafusion::optimizer::{OptimizerConfig, OptimizerRule};

use crate::distinct::{check_distinct_domain, needs_distinct};

/// Aggregates whose result does not depend on the order of their input, even in floating point.
const ORDER_INSENSITIVE: [&str; 3] = ["min", "max", "count"];

/// Returns an error for the first expression of `plan` (including subqueries) that GQE would
/// execute with different semantics.
pub fn check_plan(plan: &LogicalPlan) -> Result<()> {
    plan.apply_with_subqueries(|node| {
        // Aggregate arguments refer to the input schema.
        let inputs = node.inputs();
        let schema: &DFSchema = match inputs.as_slice() {
            [input] => input.schema(),
            _ => node.schema(),
        };
        node.apply_expressions(|expr| {
            expr.apply(|e| {
                check_expr(e, schema)?;
                Ok(TreeNodeRecursion::Continue)
            })
        })?;
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(())
}

fn check_expr(expr: &Expr, schema: &DFSchema) -> Result<()> {
    match expr {
        Expr::AggregateFunction(function) => {
            let name = function.func.name();
            if needs_distinct(function) {
                if let Some(argument) = function.params.args.first() {
                    check_distinct_domain(argument, schema)?;
                }
            }
            if name == "any_value" && !function.params.order_by.is_empty() {
                return plan_err!(
                    "GQE does not support ANY_VALUE with ORDER BY: it executes ANY_VALUE as MIN"
                );
            }
            if !function.params.order_by.is_empty() && !ORDER_INSENSITIVE.contains(&name) {
                return plan_err!(
                    "GQE does not support {name} with ORDER BY: GQE ignores the ordering of \
                     aggregate inputs"
                );
            }
            if function.params.null_treatment == Some(NullTreatment::IgnoreNulls) {
                return plan_err!("GQE does not support {name} with IGNORE NULLS");
            }
            Ok(())
        }
        Expr::WindowFunction(window) => check_window(window),
        _ => Ok(()),
    }
}

fn check_window(window: &WindowFunction) -> Result<()> {
    let name = window.fun.name();
    if name == "any_value" {
        return plan_err!("GQE does not support ANY_VALUE as a window function");
    }
    if window.params.distinct {
        return plan_err!(
            "GQE does not support DISTINCT in window function {name}: the Substrait producer \
             drops it"
        );
    }
    if window.params.filter.is_some() {
        return plan_err!(
            "GQE does not support FILTER in window function {name}: the Substrait producer \
             drops it"
        );
    }
    if window.params.null_treatment == Some(NullTreatment::IgnoreNulls) {
        return plan_err!("GQE does not support {name} with IGNORE NULLS");
    }
    Ok(())
}

/// The analyzer form of [`check_plan`].
#[derive(Debug, Default)]
pub struct RejectUnsupportedModifiers;

impl AnalyzerRule for RejectUnsupportedModifiers {
    fn analyze(&self, plan: LogicalPlan, _config: &ConfigOptions) -> Result<LogicalPlan> {
        check_plan(&plan)?;
        Ok(plan)
    }

    fn name(&self) -> &str {
        "gqe_reject_unsupported_modifiers"
    }
}

impl OptimizerRule for RejectUnsupportedModifiers {
    fn name(&self) -> &str {
        "gqe_reject_unsupported_modifiers"
    }

    fn supports_rewrite(&self) -> bool {
        true
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        check_plan(&plan)?;
        Ok(Transformed::no(plan))
    }
}
