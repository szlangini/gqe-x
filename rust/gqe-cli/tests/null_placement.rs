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

//! review-gcf-f32 r2 (Codex r1): the NULL placement of sort keys.
//!
//! DuckDB 1.5.6 sorts NULLs last in both directions unless the query writes NULLS FIRST/LAST;
//! DataFusion's default puts them first in descending order. GQE's Substrait parser passed the SQL
//! placement as cuDF's null order, which cuDF reverses under DESCENDING, so a plain DESC (planned
//! DESC NULLS FIRST) sorted NULLs last as DuckDB does and a written DESC NULLS LAST or FIRST was
//! inverted (F32's exact ties exposed it). gqe-cli now plans a plain DESC as DESC NULLS LAST, the
//! Substrait direction the engine translates into cuDF's order (the C++ parser test
//! SortRelationsTranslateNullPlacements and the Flight case KeepsWrittenNullPlacement). Every
//! written placement stays; window orders follow the same default.

use std::sync::Arc;

use datafusion::arrow::array::{Array, Int32Array, StringArray};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::datasource::MemTable;
use datafusion::logical_expr::{Expr, LogicalPlan};
use datafusion::prelude::SessionContext;
use datafusion_substrait::logical_plan::producer::to_substrait_plan;
use gqe_cli::functions::register_gqe_functions;
use gqe_cli::validate::{gqe_plan, plan_sql};

/// t(g INT, s VARCHAR): (1, NULL), (2, 'b'), (3, 'a'), (4, NULL), (5, 'c').
fn context() -> SessionContext {
    let schema = Arc::new(Schema::new(vec![
        Field::new("g", DataType::Int32, false),
        Field::new("s", DataType::Utf8, true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5])),
            Arc::new(StringArray::from(vec![None, Some("b"), Some("a"), None, Some("c")])),
        ],
    )
    .unwrap();
    let ctx = SessionContext::new();
    register_gqe_functions(&ctx);
    ctx.register_table("t", Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap()))
        .unwrap();
    ctx
}

/// (asc, nulls_first) of every sort expression of the plan's Sort nodes and window orders.
fn orders(plan: &LogicalPlan) -> Vec<(bool, bool)> {
    let mut found = vec![];
    plan.apply(|node| {
        match node {
            LogicalPlan::Sort(sort) => {
                found.extend(sort.expr.iter().map(|s| (s.asc, s.nulls_first)));
            }
            LogicalPlan::Window(window) => {
                for e in &window.window_expr {
                    e.apply(|x| {
                        if let Expr::WindowFunction(w) = x {
                            found.extend(
                                w.params.order_by.iter().map(|s| (s.asc, s.nulls_first)),
                            );
                        }
                        Ok(TreeNodeRecursion::Continue)
                    })
                    .unwrap();
                }
            }
            _ => {}
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .unwrap();
    found
}

#[test]
fn nulls_sort_last_unless_written() {
    let ctx = context();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    for (order, asc, nulls_first, first) in [
        ("s", true, false, Some("a")),
        ("s ASC", true, false, Some("a")),
        ("s DESC", false, false, Some("c")),
        ("s ASC NULLS FIRST", true, true, None),
        ("s ASC NULLS LAST", true, false, Some("a")),
        ("s DESC NULLS FIRST", false, true, None),
        ("s DESC NULLS LAST", false, false, Some("c")),
    ] {
        let sql = format!("SELECT g, s FROM t ORDER BY {order}, g");
        let plan = runtime.block_on(async { gqe_plan(plan_sql(&ctx, &sql).await.unwrap()) });
        let plan = plan.unwrap_or_else(|e| panic!("{sql}: {e}"));
        assert_eq!(orders(&plan)[0], (asc, nulls_first), "{sql}\n{}", plan.display_indent());
        to_substrait_plan(&plan, &ctx.state()).unwrap();
        // DataFusion's rows: NULLs where DuckDB puts them.
        let batches = runtime.block_on(async {
            ctx.execute_logical_plan(plan).await.unwrap().collect().await.unwrap()
        });
        let batch =
            datafusion::arrow::compute::concat_batches(&batches[0].schema(), &batches).unwrap();
        let s = batch.column(1).as_any().downcast_ref::<StringArray>().unwrap();
        let s0 = (!s.is_null(0)).then(|| s.value(0));
        assert_eq!(s0, first, "{sql}");
    }
}

/// A window's plain DESC order also places NULLs last (DuckDB's default); written placements stay.
#[test]
fn window_orders_place_nulls_as_duckdb() {
    let ctx = context();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    for (order, expected) in [
        ("s DESC", (false, false)),
        ("s DESC NULLS FIRST", (false, true)),
        ("s", (true, false)),
        ("s NULLS FIRST", (true, true)),
    ] {
        let sql = format!("SELECT g, rank() OVER (ORDER BY {order}) AS r FROM t");
        let plan = runtime
            .block_on(async { plan_sql(&ctx, &sql).await.unwrap().into_unoptimized_plan() });
        assert!(orders(&plan).contains(&expected), "{sql}\n{}", plan.display_indent());
    }
}
