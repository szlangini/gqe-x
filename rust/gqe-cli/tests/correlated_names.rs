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

//! b094 triage (SNB bi-14a/b): correlated subqueries whose correlation runs through two inner
//! columns of one name (bi-14's `Message m, Message r ... Person1Id = r.CreatorPersonId AND
//! Person2Id = m.CreatorPersonId`), or through an inner column with the name of the subquery's
//! output column (an IN). DataFusion 52.5's decorrelation, and GQE's F25b marks built the same
//! way, re-qualify the pulled-up columns by the subquery alias only, so both join keys named one
//! column and a correlation was lost (bi-14's reply scores were 0).
//!
//! The scalar case reaches GQE's scalar-subquery decorrelation (crate::subqueries). Every case
//! runs GQE's plan in DataFusion over nation (the 25 TPC-H nations) and compares the rows with
//! DuckDB 1.5.6's (`test/resource/gqex_tpch_sf0.01/b094_correlated_name_collisions_duckdb.py`).

use std::sync::Arc;

use datafusion::arrow::array::{Int64Array, RecordBatch};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::datasource::MemTable;
use datafusion::logical_expr::LogicalPlan;
use datafusion::prelude::SessionContext;
use datafusion_substrait::logical_plan::producer::to_substrait_plan;
use gqe_cli::validate::{gqe_plan, plan_sql};

/// The region of each TPC-H nation, by n_nationkey.
const REGIONS: [i64; 25] = [
    0, 1, 1, 1, 4, 0, 3, 3, 2, 2, 4, 4, 2, 4, 0, 0, 0, 1, 2, 3, 4, 2, 3, 3, 1,
];

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Runtime::new().unwrap()
}

fn context() -> SessionContext {
    let ctx = SessionContext::new();
    gqe_cli::functions::register_gqe_functions(&ctx);
    let schema = Arc::new(Schema::new(vec![
        Field::new("n_nationkey", DataType::Int64, false),
        Field::new("n_regionkey", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from((0..25).collect::<Vec<i64>>())),
            Arc::new(Int64Array::from(REGIONS.to_vec())),
        ],
    )
    .unwrap();
    ctx.register_table(
        "nation",
        Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap()),
    )
    .unwrap();
    ctx
}

/// GQE's plan of `sql`, its Substrait plan produced, executed by DataFusion: the rows, columns
/// joined by `|`.
fn run(ctx: &SessionContext, sql: &str) -> Vec<String> {
    let rt = runtime();
    let plan: LogicalPlan = gqe_plan(rt.block_on(plan_sql(ctx, sql)).unwrap()).unwrap();
    to_substrait_plan(&plan, &ctx.state()).unwrap();
    let batches = rt
        .block_on(async { ctx.execute_logical_plan(plan).await?.collect().await })
        .unwrap();
    let mut rows = vec![];
    for batch in batches {
        for i in 0..batch.num_rows() {
            let row: Vec<String> = batch
                .columns()
                .iter()
                .map(|c| array_value_to_string(c, i).unwrap())
                .collect();
            rows.push(row.join("|"));
        }
    }
    rows
}

/// A mark in an aggregate's CASE with a nested EXISTS on a correlated column (bi-14's shape),
/// EXISTS and NOT EXISTS in a WHERE (semi and anti joins), EXISTS under OR (a mark from a filter)
/// an IN whose output column has a correlated column's name, an EXISTS over a derived table and a
/// scalar subquery with an aggregate: DuckDB's rows. With a lost
/// correlation the subquery holds for the pairs a = b with a.n_nationkey < 5 instead.
#[test]
fn correlations_through_columns_of_one_name_keep_both_keys() {
    let ctx = context();
    let cases: [(&str, &str, &[&str]); 7] = [
        (
            "b094_mark_in_aggregate",
            "SELECT a.n_regionkey AS g, sum(CASE WHEN EXISTS (SELECT 1 FROM nation m, nation r \
             WHERE m.n_nationkey = r.n_regionkey AND a.n_nationkey = r.n_nationkey AND \
             b.n_nationkey = m.n_nationkey AND EXISTS (SELECT 1 FROM nation x WHERE \
             x.n_nationkey = r.n_nationkey AND x.n_regionkey < 5)) THEN 4 ELSE 0 END) AS score, \
             count(*) AS pairs FROM nation a JOIN nation b ON a.n_regionkey = b.n_regionkey \
             GROUP BY a.n_regionkey ORDER BY g",
            &["0|20|25", "1|20|25", "2|0|25", "3|0|25", "4|20|25"],
        ),
        (
            "b094_semi",
            "SELECT a.n_regionkey AS g, count(*) AS hits FROM nation a JOIN nation b ON \
             a.n_regionkey = b.n_regionkey WHERE EXISTS (SELECT 1 FROM nation m, nation r WHERE \
             m.n_nationkey = r.n_regionkey AND a.n_nationkey = r.n_nationkey AND b.n_nationkey = \
             m.n_nationkey) GROUP BY a.n_regionkey ORDER BY g",
            &["0|5", "1|5", "4|5"],
        ),
        (
            "b094_anti",
            "SELECT a.n_regionkey AS g, count(*) AS misses FROM nation a JOIN nation b ON \
             a.n_regionkey = b.n_regionkey WHERE NOT EXISTS (SELECT 1 FROM nation m, nation r \
             WHERE m.n_nationkey = r.n_regionkey AND a.n_nationkey = r.n_nationkey AND \
             b.n_nationkey = m.n_nationkey) GROUP BY a.n_regionkey ORDER BY g",
            &["0|20", "1|20", "2|25", "3|25", "4|20"],
        ),
        (
            "b094_mark_in_filter",
            "SELECT a.n_regionkey AS g, count(*) AS hits FROM nation a JOIN nation b ON \
             a.n_regionkey = b.n_regionkey WHERE a.n_nationkey < 0 OR EXISTS (SELECT 1 FROM \
             nation m, nation r WHERE m.n_nationkey = r.n_regionkey AND a.n_nationkey = \
             r.n_nationkey AND b.n_nationkey = m.n_nationkey) GROUP BY a.n_regionkey ORDER BY g",
            &["0|5", "1|5", "4|5"],
        ),
        (
            "b094_in_output_name",
            "SELECT a.n_regionkey AS g, count(*) AS hits FROM nation a JOIN nation b ON \
             a.n_regionkey = b.n_regionkey WHERE a.n_nationkey IN (SELECT r.n_nationkey FROM \
             nation m, nation r WHERE m.n_nationkey = r.n_regionkey AND b.n_nationkey = \
             m.n_nationkey) GROUP BY a.n_regionkey ORDER BY g",
            &["0|5", "1|5", "4|5"],
        ),
        (
            "b094_derived_table",
            "SELECT a.n_regionkey AS g, count(*) AS hits FROM nation a JOIN nation b ON \
             a.n_regionkey = b.n_regionkey WHERE EXISTS (SELECT 1 FROM (SELECT n_nationkey FROM \
             nation) m, nation r WHERE m.n_nationkey = r.n_regionkey AND a.n_nationkey = \
             r.n_nationkey AND b.n_nationkey = m.n_nationkey) GROUP BY a.n_regionkey ORDER BY g",
            &["0|5", "1|5", "4|5"],
        ),
        (
            "b094_scalar",
            "SELECT a.n_nationkey AS k, (SELECT max(r.n_regionkey) FROM nation m, nation r WHERE \
             m.n_nationkey = r.n_regionkey AND a.n_regionkey = m.n_nationkey AND a.n_nationkey = \
             r.n_nationkey) AS v FROM nation a WHERE a.n_nationkey < 8 ORDER BY k",
            &["0|0", "1|1", "2|1", "3|1", "4|4", "5|0", "6|3", "7|3"],
        ),
    ];
    let mut failures = vec![];
    for (name, sql, expected) in cases {
        let got = run(&ctx, sql);
        if got != expected {
            failures.push(format!("{name}: got {got:?}, DuckDB {expected:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
