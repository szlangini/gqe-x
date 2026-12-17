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

//! F18: several correlated scalar subqueries in one SELECT (Prod-DS query_29, query_96) and an
//! uncorrelated one-row scalar subquery inside an aggregate argument (query_29, query_72, query_96).
//! DataFusion 52.5 fails on the first ("Ambiguous reference to unqualified field
//! __always_true") and cannot produce Substrait for the second. Shapes outside the admitted
//! grammar (Codex F18 design review #5-#8) keep the base error.

use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, Date32Array, Int32Array, Int64Array, RecordBatch};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::datasource::MemTable;
use datafusion::logical_expr::LogicalPlan;
use datafusion::prelude::SessionContext;
use datafusion_substrait::logical_plan::producer::to_substrait_plan;
use gqe_cli::validate::{gqe_plan, plan_sql};

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Runtime::new().unwrap()
}

fn table(ctx: &SessionContext, name: &str, columns: Vec<(&str, DataType, ArrayRef)>) {
    let schema = Arc::new(Schema::new(
        columns
            .iter()
            .map(|(n, t, _)| Field::new(*n, t.clone(), true))
            .collect::<Vec<_>>(),
    ));
    let batch =
        RecordBatch::try_new(schema.clone(), columns.into_iter().map(|c| c.2).collect()).unwrap();
    ctx.register_table(
        name,
        Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap()),
    )
    .unwrap();
}

/// a(k BIGINT, k32 INT): (1, 1), (2, 2). b(k BIGINT, v BIGINT): (1, 5), (1, NULL).
/// dd(d DATE, y INT): 2001-01-01, 2001-12-31 in 2001 and 2002-06-01 in 2002.
fn context() -> SessionContext {
    let ctx = SessionContext::new();
    gqe_cli::functions::register_gqe_functions(&ctx);
    table(
        &ctx,
        "a",
        vec![
            ("k", DataType::Int64, Arc::new(Int64Array::from(vec![1, 2]))),
            (
                "k32",
                DataType::Int32,
                Arc::new(Int32Array::from(vec![1, 2])),
            ),
        ],
    );
    table(
        &ctx,
        "b",
        vec![
            ("k", DataType::Int64, Arc::new(Int64Array::from(vec![1, 1]))),
            (
                "v",
                DataType::Int64,
                Arc::new(Int64Array::from(vec![Some(5), None])),
            ),
        ],
    );
    table(
        &ctx,
        "dd",
        vec![
            (
                "d",
                DataType::Date32,
                Arc::new(Date32Array::from(vec![11323, 11687, 11839])),
            ),
            (
                "y",
                DataType::Int32,
                Arc::new(Int32Array::from(vec![2001, 2001, 2002])),
            ),
        ],
    );
    ctx
}

/// The plan GQE would receive (also serialized to Substrait).
fn plan(ctx: &SessionContext, sql: &str) -> datafusion::common::Result<LogicalPlan> {
    runtime().block_on(plan_async(ctx, sql))
}

async fn plan_async(ctx: &SessionContext, sql: &str) -> datafusion::common::Result<LogicalPlan> {
    let plan = gqe_plan(plan_sql(ctx, sql).await?)?;
    to_substrait_plan(&plan, &ctx.state())?;
    Ok(plan)
}

/// The sorted rows of the GQE plan of `sql`, executed by DataFusion.
fn execute(ctx: &SessionContext, sql: &str) -> Vec<String> {
    runtime().block_on(async {
        let plan = plan_async(ctx, sql)
            .await
            .unwrap_or_else(|e| panic!("{sql}: {e}"));
        let batches = ctx
            .execute_logical_plan(plan)
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let mut rows = vec![];
        for batch in &batches {
            for row in 0..batch.num_rows() {
                let values: Vec<String> = batch
                    .columns()
                    .iter()
                    .map(|c| match c.is_null(row) {
                        true => "NULL".to_string(),
                        false => array_value_to_string(c, row).unwrap(),
                    })
                    .collect();
                rows.push(values.join("|"));
            }
        }
        rows.sort();
        rows
    })
}

/// Several correlated scalar subqueries in one SELECT, with DuckDB 1.5.6's rows: a COUNT over no
/// rows is 0, another aggregate NULL. x and y are identical subqueries (Codex F18 #5).
#[test]
fn correlated_scalar_subqueries_compute_duckdb_rows() {
    let ctx = context();
    let cases: [(&str, &[&str]); 3] = [
        (
            "SELECT a.k, (SELECT count(*) FROM b WHERE b.k = a.k) AS x, (SELECT count(*) FROM b \
             WHERE b.k = a.k) AS y FROM a",
            &["1|2|2", "2|0|0"],
        ),
        (
            "SELECT a.k, (SELECT max(b.v) FROM b WHERE b.k = a.k) AS m, (SELECT count(DISTINCT \
             b.v) FROM b WHERE b.k = a.k) AS c, (SELECT count(*) FROM b WHERE b.k = a.k) AS n \
             FROM a",
            &["1|5|1|2", "2|NULL|0|0"],
        ),
        (
            "SELECT a.k FROM a WHERE (SELECT count(*) FROM b WHERE b.k = a.k) = 0 AND (SELECT \
             count(b.v) FROM b WHERE b.k = a.k) = 0",
            &["2"],
        ),
    ];
    for (sql, rows) in cases {
        assert_eq!(execute(&ctx, sql), rows, "{sql}");
    }
}

/// An uncorrelated one-row scalar subquery inside an aggregate argument (query_72's
/// `max(cast((select max(d_date) ...) as timestamp))`), also over an empty input.
#[test]
fn aggregate_argument_subqueries_compute_duckdb_rows() {
    let ctx = context();
    let cases: [(&str, &[&str]); 3] = [
        (
            "SELECT a.k, max(CAST((SELECT max(d) FROM dd WHERE y = 2001) AS TIMESTAMP)) AS m, \
             min((SELECT min(d) FROM dd WHERE y = 2001)) AS n FROM a GROUP BY a.k",
            &[
                "1|2001-12-31T00:00:00|2001-01-01",
                "2|2001-12-31T00:00:00|2001-01-01",
            ],
        ),
        (
            "SELECT max((SELECT max(d) FROM dd)) AS m FROM a WHERE a.k > 9",
            &["NULL"],
        ),
        (
            "SELECT a.k, max((SELECT max(d) FROM dd)) AS m FROM a WHERE a.k > 9 GROUP BY a.k",
            &[],
        ),
    ];
    for (sql, rows) in cases {
        assert_eq!(execute(&ctx, sql), rows, "{sql}");
    }
}

/// Shapes outside the admitted grammar keep the base error, byte for byte (Codex F18 #6-#8):
/// a cast correlation key, a type-changing key, a correlated HAVING, a nested scalar subquery, a
/// LIMIT and an already joined-in scalar subquery in a hoisted subquery.
#[test]
fn other_shapes_keep_the_base_error() {
    let ctx = context();
    let ambiguous = "Optimizer rule 'scalar_subquery_to_join' failed\ncaused by\nSchema error: \
                     Ambiguous reference to unqualified field __always_true";
    let substrait = "This feature is not implemented: Cannot convert <subquery> to Substrait";
    let cases: [(&str, &str); 6] = [
        (
            "SELECT a.k, (SELECT count(*) FROM b WHERE CAST(b.k AS DOUBLE) = CAST(a.k AS \
             DOUBLE)) AS x, (SELECT max(v) FROM b WHERE b.k = a.k) AS y FROM a",
            ambiguous,
        ),
        (
            "SELECT a.k, (SELECT count(*) FROM b WHERE b.k = a.k32) AS x, (SELECT max(v) FROM b \
             WHERE b.k = a.k) AS y FROM a",
            ambiguous,
        ),
        (
            "SELECT a.k, (SELECT count(*) FROM b WHERE b.k = a.k HAVING count(*) = 0 OR max(v) \
             > 0) AS x, (SELECT max(v) FROM b WHERE b.k = a.k) AS y FROM a",
            ambiguous,
        ),
        (
            "SELECT max((SELECT max(k) + (SELECT v FROM b WHERE v IS NOT NULL) FROM b)) AS m \
             FROM a",
            substrait,
        ),
        (
            "SELECT max((SELECT max(d) FROM (SELECT d FROM dd LIMIT 1) t)) AS m FROM a",
            substrait,
        ),
        // query_19's shape: the nested scalar subquery (not provably one row) is already joined
        // in when the aggregate is seen.
        (
            "SELECT max((SELECT max(d) FROM dd WHERE y = (SELECT y FROM dd WHERE d = DATE \
             '2001-01-01'))) AS m FROM a",
            substrait,
        ),
    ];
    for (sql, error) in cases {
        let got = plan(&ctx, sql).map(|_| ()).unwrap_err().to_string();
        assert_eq!(got, error, "{sql}");
    }
}
