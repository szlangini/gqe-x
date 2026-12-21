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

//! F27c: DuckDB's `/` of two integers.
//!
//! DuckDB binds `/` of two integer operands (any width, signed or unsigned) to its DOUBLE
//! division: both operands are cast to DOUBLE and divided in IEEE arithmetic (DuckDB 1.5.6:
//! `7 / 2` is 3.5, `1 / 0` is inf, `-1 / 0` is -inf, `0 / 0` is NaN, `NULL / 2` is NULL, and
//! `9007199254740993 / 1` is 9007199254740992.0, the operand rounded to DOUBLE first). DataFusion
//! plans the same `/` as an integer division that truncates (`7 / 2` is 3) and fails on a zero
//! divisor.
//!
//! [`duckdb_divisions`] gives the planned statement DuckDB's operator where its result is a finite
//! DOUBLE that GQE compares, orders and groups as DuckDB does: every `/` of an integer-typed
//! dividend by a positive integer literal (`w / 2`, `CAST(3 AS TINYINT)`) becomes
//! `CAST(l AS DOUBLE) / CAST(r AS DOUBLE)`, the operation that DuckDB performs, before the
//! analyzer, G-CF and the optimizer see the plan. Such a quotient is never NaN, infinite or -0.0.
//! Any other divisor may be 0 or negative: 0 / 0 is NaN, which DuckDB orders above every number
//! and equal to itself (the GPU's IEEE comparisons do not), x / 0 is infinite, and 0 / -k is -0.0,
//! which DuckDB orders and groups apart from 0.0; such a division stays refused (G-CF R1). The output names of
//! projections and aggregates are kept ([`NamePreserver`], as DataFusion's type coercion does).
//! GQE divides DOUBLEs in IEEE arithmetic (cuDF), and casts integers to DOUBLE with the same
//! rounding to nearest. Everything downstream checks the DOUBLE division as written with casts:
//! G-CF folds a constant one only in its grammar (value-preserving casts of integers, `/` of two
//! exact non-zero DOUBLEs), and the guard's grammar admits `/` of DOUBLE values.
//!
//! Not rewritten (R1 of G-CF still refuses them): a division by anything but a positive integer
//! literal, one with an operand of unknown type, one in a VALUES list (its schema is fixed when it
//! is planned), and every division that GQE's own lowerings add after planning (they divide
//! integers on purpose).

use datafusion::arrow::datatypes::DataType;
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::{DFSchema, Result};
use datafusion::logical_expr::expr_rewriter::NamePreserver;
use datafusion::logical_expr::{
    BinaryExpr, Cast, Expr, ExprSchemable, LogicalPlan, Operator, Union,
};
use std::sync::Arc;

/// `plan` with DuckDB's `/` of two integers (see the module documentation); the plan itself,
/// untouched, if it has no such division.
pub fn duckdb_divisions(plan: LogicalPlan) -> Result<LogicalPlan> {
    Ok(rewrite(plan)?.data)
}

fn rewrite(plan: LogicalPlan) -> Result<Transformed<LogicalPlan>> {
    if matches!(plan, LogicalPlan::Values(_)) {
        return Ok(Transformed::no(plan));
    }
    let node = plan
        .map_children(rewrite)?
        .transform_data(|node| node.map_subqueries(rewrite))?
        .transform_data(|node| {
            let schema = input_schema(&node);
            let preserver = NamePreserver::new(&node);
            node.map_expressions(|expr| {
                let saved = preserver.save(&expr);
                let rewritten = expr.transform_up(|e| divide(e, &schema))?;
                Ok(match rewritten.transformed {
                    true => rewritten.update_data(|e| saved.restore(e)),
                    false => rewritten,
                })
            })
        })?;
    // Only if this node or a node below it changed: the types may have changed.
    match node.transformed {
        true => node.map_data(recompute),
        false => Ok(node),
    }
}

/// The node's schema after a division below or in it became a DOUBLE one.
fn recompute(node: LogicalPlan) -> Result<LogicalPlan> {
    match node {
        // `recompute_schema` keeps a Union's schema at the same width; DuckDB unifies the types
        // of the inputs (an integer and a DOUBLE column give a DOUBLE one), as the analyzer's
        // union coercion does.
        LogicalPlan::Union(Union { inputs, .. }) => {
            let schema = datafusion::optimizer::analyzer::type_coercion::coerce_union_schema(
                &inputs,
            )?;
            Ok(LogicalPlan::Union(Union {
                inputs,
                schema: Arc::new(schema),
            }))
        }
        node => node.recompute_schema(),
    }
}

/// The schema in which the node's expressions are typed: its inputs' schemas merged (a leaf's own
/// schema).
fn input_schema(node: &LogicalPlan) -> DFSchema {
    let inputs = node.inputs();
    match inputs.as_slice() {
        [] => node.schema().as_ref().clone(),
        [first, rest @ ..] => {
            let mut schema = first.schema().as_ref().clone();
            for input in rest {
                schema.merge(input.schema());
            }
            schema
        }
    }
}

/// `e` as DuckDB's division if it is a `/` of two integer-typed operands.
fn divide(e: Expr, schema: &DFSchema) -> Result<Transformed<Expr>> {
    let Expr::BinaryExpr(BinaryExpr {
        left,
        op: Operator::Divide,
        right,
    }) = e
    else {
        return Ok(Transformed::no(e));
    };
    let integer = |x: &Expr| x.get_type(schema).is_ok_and(|t| t.is_integer());
    if !(integer(&left) && integer(&right) && positive_literal(&right)) {
        return Ok(Transformed::no(Expr::BinaryExpr(BinaryExpr {
            left,
            op: Operator::Divide,
            right,
        })));
    }
    let double = |x: Box<Expr>| Box::new(Expr::Cast(Cast::new(x, DataType::Float64)));
    Ok(Transformed::yes(Expr::BinaryExpr(BinaryExpr {
        left: double(left),
        op: Operator::Divide,
        right: double(right),
    })))
}

/// Whether `e` is a positive integer literal, or one cast to an integer type that holds it.
fn positive_literal(e: &Expr) -> bool {
    use datafusion::common::ScalarValue as S;
    let value = |e: &Expr| -> Option<i128> {
        match e {
            Expr::Literal(v, _) => match v {
                S::Int8(Some(v)) => Some(*v as i128),
                S::Int16(Some(v)) => Some(*v as i128),
                S::Int32(Some(v)) => Some(*v as i128),
                S::Int64(Some(v)) => Some(*v as i128),
                S::UInt8(Some(v)) => Some(*v as i128),
                S::UInt16(Some(v)) => Some(*v as i128),
                S::UInt32(Some(v)) => Some(*v as i128),
                S::UInt64(Some(v)) => Some(*v as i128),
                _ => None,
            },
            _ => None,
        }
    };
    match e {
        Expr::Literal(..) => value(e).is_some_and(|v| v > 0),
        Expr::Cast(Cast { expr, data_type }) if data_type.is_integer() => {
            // The cast must keep the value: DataFusion's cast of an out-of-range literal fails or
            // wraps.
            value(expr).is_some_and(|v| {
                v > 0
                    && i64::try_from(v)
                        .ok()
                        .and_then(|v| S::Int64(Some(v)).cast_to(data_type).ok())
                        .is_some_and(|c| !c.is_null() && c.to_string() == v.to_string())
            })
        }
        _ => false,
    }
}
