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

//! F43e (experiment/design/F43-HARD-SINGLES.md, MLFE uc06): `DATE - DATE`.
//!
//! DuckDB 1.5.6 subtracts two DATEs to a BIGINT number of days: the difference of their day
//! numbers, also for the infinities (`DATE 'infinity' - DATE '2020-01-01'` is 2147465385), NULL
//! if either is NULL. DataFusion types it as a Duration, so a comparison with an integer
//! (`ttf = 1`) fails type coercion, and gqe-cli refused it (`folding`, R5).
//! [`lower_date_differences`] writes every `a - b` of two DATE operands in the written plan as
//! [`DATE_DIFF_DAYS`]`(a, b)` (BIGINT), before the analyzer, the guard and every check see it;
//! the expression keeps its name, and the schemas above it (a union's too) are recomputed with
//! the BIGINT type.
//! GQE evaluates it as the INT64 difference of the INT32 day numbers (eval.cpp
//! `date_diff_days`), exact for every pair of DATEs. DATE minus anything else keeps its meaning
//! (`crate::date_days`) or its refusal.

use std::any::Any;
use std::sync::Arc;

use datafusion::arrow::array::{Array, Date32Array, Int64Builder};
use datafusion::arrow::datatypes::DataType;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::common::{DFSchema, Result, exec_err};
use datafusion::logical_expr::expr::ScalarFunction;
use datafusion::logical_expr::expr_rewriter::NamePreserver;
use datafusion::logical_expr::{
    BinaryExpr, ColumnarValue, Expr, ExprSchemable, LogicalPlan, Operator, ScalarFunctionArgs,
    ScalarUDF, ScalarUDFImpl, Signature, Union, Volatility,
};

/// The name of `DATE - DATE` in the plans for GQE (GQE's `date_diff_days`).
pub const DATE_DIFF_DAYS: &str = "gqe_date_diff_days";

/// The written plan with every `DATE - DATE` as [`DATE_DIFF_DAYS`]. A plan whose subqueries
/// reference an outer column of a changed type is returned unchanged (its outer references keep
/// their written types), and keeps the base refusal.
pub fn lower_date_differences(plan: LogicalPlan) -> Result<LogicalPlan> {
    let mut changed = false;
    let lowered = plan
        .clone()
        .transform_up_with_subqueries(|node| lower_node(node, &mut changed))?
        .data;
    if !changed {
        return Ok(plan);
    }
    let mut stale = false;
    lowered.apply_with_subqueries(|node| {
        node.apply_expressions(|e| {
            e.apply(|e| {
                if let Expr::OuterReferenceColumn(field, _) = e
                    && matches!(field.data_type(), DataType::Duration(_))
                {
                    stale = true;
                }
                Ok(TreeNodeRecursion::Continue)
            })
        })
    })?;
    if stale {
        return Ok(plan);
    }
    Ok(lowered)
}

/// One node with its `DATE - DATE` expressions lowered; once one is, every later node (all nodes
/// above it, in post-order) has its schema recomputed over its inputs, whose types changed.
fn lower_node(node: LogicalPlan, changed: &mut bool) -> Result<Transformed<LogicalPlan>> {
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
    let node = node.map_expressions(|e| {
        let name = preserver.save(&e);
        let lowered = e.transform_up(|e| lower_expr(e, &schema))?;
        Ok(match lowered.transformed {
            true => Transformed::yes(name.restore(lowered.data)),
            false => Transformed::no(lowered.data),
        })
    })?;
    *changed |= node.transformed;
    match changed {
        true => Ok(Transformed::yes(recompute_schema(node.data)?)),
        false => Ok(Transformed::no(node.data)),
    }
}

/// `node` with its schema derived from its (lowered) inputs. DataFusion's `recompute_schema`
/// keeps a `Union`'s schema while its width is unchanged, so a union of DATE differences would
/// keep the written Duration type (F43e r1); it is rebuilt as the SQL planner builds it (the
/// first input's types, which the analyzer coerces over all inputs). A `Values` node keeps its
/// schema too, but holds only constants, and the constant grammar refuses `DATE_DIFF_DAYS`.
fn recompute_schema(node: LogicalPlan) -> Result<LogicalPlan> {
    match node {
        LogicalPlan::Union(union) => Ok(LogicalPlan::Union(Union::try_new_with_loose_types(
            union.inputs,
        )?)),
        node => node.recompute_schema(),
    }
}

fn lower_expr(e: Expr, schema: &DFSchema) -> Result<Transformed<Expr>> {
    let Expr::BinaryExpr(BinaryExpr {
        left,
        op: Operator::Minus,
        right,
    }) = &e
    else {
        return Ok(Transformed::no(e));
    };
    let date = |x: &Expr| matches!(x.get_type(schema), Ok(DataType::Date32));
    if !date(left) || !date(right) {
        return Ok(Transformed::no(e));
    }
    Ok(Transformed::yes(Expr::ScalarFunction(
        ScalarFunction::new_udf(
            Arc::new(date_diff_days_udf()),
            vec![left.as_ref().clone(), right.as_ref().clone()],
        ),
    )))
}

/// [`DATE_DIFF_DAYS`] (DataFusion evaluation for gqe-cli's test server and tests, with GQE's and
/// DuckDB's semantics).
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct DateDiffDaysFunction {
    signature: Signature,
}

impl ScalarUDFImpl for DateDiffDaysFunction {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn name(&self) -> &str {
        DATE_DIFF_DAYS
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Int64)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        let [a, b] = args.args.as_slice() else {
            return exec_err!("{DATE_DIFF_DAYS} takes two DATEs");
        };
        let (a, b) = (a.to_array(args.number_rows)?, b.to_array(args.number_rows)?);
        let (Some(a), Some(b)) = (
            a.as_any().downcast_ref::<Date32Array>(),
            b.as_any().downcast_ref::<Date32Array>(),
        ) else {
            return exec_err!("{DATE_DIFF_DAYS} takes two DATEs");
        };
        let mut out = Int64Builder::with_capacity(a.len());
        for (a, b) in a.iter().zip(b.iter()) {
            match (a, b) {
                (Some(a), Some(b)) => out.append_value(i64::from(a) - i64::from(b)),
                _ => out.append_null(),
            }
        }
        Ok(ColumnarValue::Array(Arc::new(out.finish())))
    }
}

/// The function, for `functions::register_gqe_functions` and the lowering.
pub fn date_diff_days_udf() -> ScalarUDF {
    ScalarUDF::new_from_impl(DateDiffDaysFunction {
        signature: Signature::exact(
            vec![DataType::Date32, DataType::Date32],
            Volatility::Immutable,
        ),
    })
}
