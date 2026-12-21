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

//! F43e (experiment/design/F43-HARD-SINGLES.md, MLFE uc06): `MIN(x) FILTER (WHERE p) OVER (...)`
//! and `MAX(x) FILTER (WHERE p) OVER (...)`.
//!
//! The Substrait producer drops a window's FILTER, so GQE refused every FILTER window
//! (`validate::check_window`). For MIN and MAX the FILTER is exactly the argument
//! `CASE WHEN p THEN x END`: both skip a row where `p` is not TRUE (FALSE or NULL; the CASE makes
//! its argument NULL there, and MIN and MAX ignore NULLs), and both are NULL for a frame without a
//! remaining non-NULL value. [`lower_window_filters`] writes the written plan so, before the
//! analyzer, the guard and every check see it: the plan GQE receives has no FILTER. The window
//! keeps its output name, so nothing above it changes. Every other FILTER window (SUM, COUNT,
//! AVG, ... with DISTINCT or a null treatment) is left as written and refused as before.

use datafusion::common::Result;
use datafusion::common::tree_node::Transformed;
use datafusion::logical_expr::expr::{Case, WindowFunction, WindowFunctionParams};
use datafusion::logical_expr::{Expr, LogicalPlan, Window};

/// The plan with every MIN or MAX window FILTER written as a CASE argument.
pub fn lower_window_filters(plan: LogicalPlan) -> Result<LogicalPlan> {
    Ok(plan.transform_up_with_subqueries(lower_window)?.data)
}

fn lower_window(plan: LogicalPlan) -> Result<Transformed<LogicalPlan>> {
    let LogicalPlan::Window(window) = plan else {
        return Ok(Transformed::no(plan));
    };
    let offset = window.input.schema().fields().len();
    let mut changed = false;
    let mut exprs = Vec::with_capacity(window.window_expr.len());
    for (i, expr) in window.window_expr.iter().enumerate() {
        match lowered(expr) {
            Some(lowered) => {
                changed = true;
                let (qualifier, field) = window.schema.qualified_field(offset + i);
                exprs.push(lowered.alias_qualified(qualifier.cloned(), field.name()));
            }
            None => exprs.push(expr.clone()),
        }
    }
    if !changed {
        return Ok(Transformed::no(LogicalPlan::Window(window)));
    }
    Ok(Transformed::yes(LogicalPlan::Window(Window::try_new(
        exprs,
        window.input,
    )?)))
}

/// `MIN`/`MAX(CASE WHEN p THEN x END) OVER (...)` for `MIN`/`MAX(x) FILTER (WHERE p) OVER
/// (...)` without DISTINCT or a null treatment, or `None`.
fn lowered(expr: &Expr) -> Option<Expr> {
    let Expr::WindowFunction(function) = expr else {
        return None;
    };
    let WindowFunction { fun, params } = function.as_ref();
    let WindowFunctionParams {
        args,
        partition_by,
        order_by,
        window_frame,
        filter: Some(filter),
        null_treatment: None,
        distinct: false,
    } = params
    else {
        return None;
    };
    let [argument] = args.as_slice() else {
        return None;
    };
    if !matches!(fun.name(), "min" | "max") {
        return None;
    }
    let case = Expr::Case(Case::new(
        None,
        vec![(filter.clone(), Box::new(argument.clone()))],
        None,
    ));
    Some(Expr::WindowFunction(Box::new(WindowFunction {
        fun: fun.clone(),
        params: WindowFunctionParams {
            args: vec![case],
            partition_by: partition_by.clone(),
            order_by: order_by.clone(),
            window_frame: window_frame.clone(),
            filter: None,
            null_treatment: None,
            distinct: false,
        },
    })))
}
