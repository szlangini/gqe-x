// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! F27 (SNB bi-15a/b, `least(pp.person1id, pp.person2id)`, `greatest(...)`): `least` and
//! `greatest`, which GQE's Substrait consumer has no function for.
//!
//! DuckDB 1.5.6 returns the smallest (largest) non-NULL argument, NULL only if every argument is
//! NULL; DataFusion's functions do the same, over arguments that type coercion cast to one type.
//! [`lower_least_greatest`] writes each call of the optimized plan as nested two-argument CASEs,
//! which GQE evaluates row by row on the GPU:
//!
//! ```text
//! least(a, b)    = CASE WHEN a IS NULL OR (b IS NOT NULL AND b < a) THEN b ELSE a END
//! greatest(a, b) = CASE WHEN a IS NULL OR (b IS NOT NULL AND b > a) THEN b ELSE a END
//! least(a, b, c) = least(least(a, b), c)
//! ```
//!
//! The arguments must be of one type family as written (under the casts of type coercion): signed
//! integers, unsigned integers, strings, or one other type.
//!
//! Equal arguments are the same value for the types admitted: integers, BOOLEAN, DATE, TIMESTAMP
//! and VARCHAR (byte order in both engines). A floating-point or DECIMAL argument (NaN, -0.0, a
//! DECIMAL that GQE holds as FLOAT64) and a volatile argument (evaluated more than once) are
//! refused.

use datafusion::arrow::datatypes::DataType;
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::{DFSchema, Result, plan_err};
use datafusion::logical_expr::expr_rewriter::NamePreserver;
use datafusion::logical_expr::{Expr, ExprSchemable, LogicalPlan, when};

/// Every `least` and `greatest` call of `plan` (subqueries included) as CASEs (module
/// documentation).
pub fn lower_least_greatest(plan: LogicalPlan) -> Result<LogicalPlan> {
    Ok(plan
        .transform_up_with_subqueries(|node| {
            if matches!(
                node,
                LogicalPlan::TableScan(_) | LogicalPlan::EmptyRelation(_)
            ) {
                return Ok(Transformed::no(node));
            }
            let mut schema = DFSchema::empty();
            for input in node.inputs() {
                schema.merge(input.schema());
            }
            let preserver = NamePreserver::new(&node);
            node.map_expressions(|e| {
                let name = preserver.save(&e);
                let lowered = e.transform_up(|e| lower(e, &schema))?;
                Ok(match lowered.transformed {
                    true => Transformed::yes(name.restore(lowered.data)),
                    false => Transformed::no(lowered.data),
                })
            })
        })?
        .data)
}

fn lower(e: Expr, schema: &DFSchema) -> Result<Transformed<Expr>> {
    let Expr::ScalarFunction(function) = &e else {
        return Ok(Transformed::no(e));
    };
    let least = match function.name() {
        "least" => true,
        "greatest" => false,
        _ => return Ok(Transformed::no(e)),
    };
    for argument in &function.args {
        let admitted = matches!(
            argument.get_type(schema)?,
            DataType::Int8
                | DataType::Int16
                | DataType::Int32
                | DataType::Int64
                | DataType::UInt8
                | DataType::UInt16
                | DataType::UInt32
                | DataType::UInt64
                | DataType::Boolean
                | DataType::Date32
                | DataType::Timestamp(..)
                | DataType::Utf8
                | DataType::Utf8View
                | DataType::LargeUtf8
                | DataType::Null
        );
        if !admitted || argument.is_volatile() {
            return plan_err!(
                "GQE supports {} only of integer, BOOLEAN, DATE, TIMESTAMP or VARCHAR values \
                 without volatile functions, not {argument}",
                function.name()
            );
        }
    }
    // Codex/Claude F27e review: one type family. Type coercion may cast an argument to the
    // common type of the others (an integer to VARCHAR, a VARCHAR to DATE), where DuckDB's
    // comparison could differ; the written argument under its casts must be of the family of
    // every other argument.
    let mut first: Option<(String, &Expr)> = None;
    for argument in &function.args {
        let mut written = argument;
        while let Expr::Cast(cast) = written {
            written = &cast.expr;
        }
        while let Expr::TryCast(cast) = written {
            written = &cast.expr;
        }
        let written_type = written.get_type(schema)?;
        if written_type == DataType::Null {
            continue;
        }
        let kind = family(&written_type);
        if family(&argument.get_type(schema)?) != kind {
            return plan_err!(
                "GQE supports {} only of arguments of one type family, not {written} cast to \
                 another family",
                function.name()
            );
        }
        match &first {
            None => first = Some((kind, written)),
            Some((k, other)) if *k != kind => {
                return plan_err!(
                    "GQE supports {} only of arguments of one type family, not {other} and \
                     {written}",
                    function.name()
                );
            }
            Some(_) => {}
        }
    }
    let mut arguments = function.args.iter().cloned();
    let Some(mut result) = arguments.next() else {
        return Ok(Transformed::no(e));
    };
    for b in arguments {
        let a = result;
        let better = match least {
            true => b.clone().lt(a.clone()),
            false => b.clone().gt(a.clone()),
        };
        let takes_b = a.clone().is_null().or(b.clone().is_not_null().and(better));
        result = when(takes_b, b).otherwise(a)?;
    }
    Ok(Transformed::yes(result))
}

/// The type family of `t`: signed integers, unsigned integers and strings are one family each;
/// every other type is its own.
fn family(t: &DataType) -> String {
    match t {
        DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64 => "signed".into(),
        DataType::UInt8 | DataType::UInt16 | DataType::UInt32 | DataType::UInt64 => {
            "unsigned".into()
        }
        DataType::Utf8 | DataType::Utf8View | DataType::LargeUtf8 => "string".into(),
        other => other.to_string(),
    }
}
