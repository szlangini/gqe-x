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

//! F45: `TABLESAMPLE` is refused in every statement. sqlparser parses it, but DataFusion 52 drops
//! the sample while planning, so the statement would read every row (DuckDB returns a sample).
//! The refusal reads the AST, so the word in a string literal, a comment or a quoted identifier
//! changes nothing; those statements return DuckDB 1.5.6's rows.

use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray};
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::datasource::MemTable;
use datafusion::logical_expr::LogicalPlan;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_substrait::logical_plan::consumer::from_substrait_plan;
use datafusion_substrait::logical_plan::producer::to_substrait_plan;
use gqe_cli::validate::{gqe_plan, plan_sql};

/// l(k BIGINT, v BIGINT, s VARCHAR, x DOUBLE) and r(k BIGINT, s VARCHAR, w BIGINT), plain
/// load-manifest columns (the guard verifies new shapes only over manifest tables).
const MANIFEST: &str = r#"{"format": "gqe-x/load_manifest/3", "tables": [
  {"gqe_name": "l", "columns": [
    {"name": "k", "duckdb_type": "BIGINT", "gqe_type": "BIGINT", "export_expr": "\"k\"", "rule": null},
    {"name": "v", "duckdb_type": "BIGINT", "gqe_type": "BIGINT", "export_expr": "\"v\"", "rule": null},
    {"name": "s", "duckdb_type": "VARCHAR", "gqe_type": "VARCHAR", "export_expr": "\"s\"", "rule": null},
    {"name": "x", "duckdb_type": "DOUBLE", "gqe_type": "DOUBLE", "export_expr": "\"x\"", "rule": null}]},
  {"gqe_name": "r", "columns": [
    {"name": "k", "duckdb_type": "BIGINT", "gqe_type": "BIGINT", "export_expr": "\"k\"", "rule": null},
    {"name": "s", "duckdb_type": "VARCHAR", "gqe_type": "VARCHAR", "export_expr": "\"s\"", "rule": null},
    {"name": "w", "duckdb_type": "BIGINT", "gqe_type": "BIGINT", "export_expr": "\"w\"", "rule": null}]}]}"#;

/// The planning schema of `table`, as the batch client registers it.
fn planning_schema(table: &str, fields: Vec<Field>) -> SchemaRef {
    let server = Schema::new(fields);
    let schema = gqe_cli::l2::L2Types::from_manifest(MANIFEST)
        .unwrap()
        .server_table(table, &server)
        .unwrap()
        .unwrap();
    Arc::new(gqe_cli::client::all_nullable(&schema))
}

fn table(ctx: &SessionContext, name: &str, columns: Vec<(&str, DataType, ArrayRef)>) {
    let schema = planning_schema(
        name,
        columns.iter().map(|(n, t, _)| Field::new(*n, t.clone(), true)).collect(),
    );
    let batch =
        RecordBatch::try_new(schema.clone(), columns.into_iter().map(|c| c.2).collect()).unwrap();
    ctx.register_table(name, Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap()))
        .unwrap();
}

/// l: (1, 10, a), (2, 20, b), (NULL, 30, c), (3, 40, NULL), (1, 50, a), (4, -1, d), (0, 60, e),
/// x = 1.5 v. r: (1, a, 1), (1, a, 2), (NULL, b, 3), (3, NULL, 4), (5, x, 5), (2, NULL, 6).
fn context() -> SessionContext {
    let ctx = SessionContext::new_with_config(SessionConfig::new());
    gqe_cli::functions::register_gqe_functions(&ctx);
    let v = vec![10i64, 20, 30, 40, 50, -1, 60];
    table(
        &ctx,
        "l",
        vec![
            (
                "k",
                DataType::Int64,
                Arc::new(Int64Array::from(vec![
                    Some(1),
                    Some(2),
                    None,
                    Some(3),
                    Some(1),
                    Some(4),
                    Some(0),
                ])),
            ),
            ("v", DataType::Int64, Arc::new(Int64Array::from(v.clone()))),
            (
                "s",
                DataType::Utf8,
                Arc::new(StringArray::from(vec![
                    Some("a"),
                    Some("b"),
                    Some("c"),
                    None,
                    Some("a"),
                    Some("d"),
                    Some("e"),
                ])),
            ),
            (
                "x",
                DataType::Float64,
                Arc::new(Float64Array::from(v.iter().map(|v| *v as f64 * 1.5).collect::<Vec<_>>())),
            ),
        ],
    );
    table(
        &ctx,
        "r",
        vec![
            (
                "k",
                DataType::Int64,
                Arc::new(Int64Array::from(vec![Some(1), Some(1), None, Some(3), Some(5), Some(2)])),
            ),
            (
                "s",
                DataType::Utf8,
                Arc::new(StringArray::from(vec![
                    Some("a"),
                    Some("a"),
                    Some("b"),
                    None,
                    Some("x"),
                    None,
                ])),
            ),
            ("w", DataType::Int64, Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5, 6]))),
        ],
    );
    ctx
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Runtime::new().unwrap()
}

/// The plan GQE would receive, also serialized to Substrait.
fn plan(ctx: &SessionContext, sql: &str) -> datafusion::common::Result<LogicalPlan> {
    runtime().block_on(async {
        let plan = gqe_plan(plan_sql(ctx, sql).await?)?;
        to_substrait_plan(&plan, &ctx.state())?;
        Ok(plan)
    })
}

/// The rows of GQE's plan of `sql`, through Substrait and DataFusion, columns joined by `|`.
fn execute(ctx: &SessionContext, sql: &str) -> datafusion::common::Result<Vec<String>> {
    runtime().block_on(async {
        let plan = gqe_plan(plan_sql(ctx, sql).await?)?;
        let substrait = to_substrait_plan(&plan, &ctx.state())?;
        let plan = from_substrait_plan(&ctx.state(), &substrait).await?;
        let batches = ctx.execute_logical_plan(plan).await?.collect().await?;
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
        Ok(rows)
    })
}



/// A sample anywhere in a statement is refused: every method and placement, in a derived table,
/// a CTE, an EXISTS subquery, a join input, a UNION branch.
#[test]
fn tablesample_is_refused_everywhere() {
    let ctx = context();
    let reason = "GQE does not support TABLESAMPLE";
    let cases = [
        ("rows", "SELECT count(*) AS c FROM l TABLESAMPLE (2 ROWS)"),
        ("system", "SELECT count(*) AS c FROM l TABLESAMPLE SYSTEM (50 PERCENT)"),
        ("bernoulli", "SELECT count(*) AS c FROM l TABLESAMPLE BERNOULLI (10)"),
        ("after_alias", "SELECT count(*) AS c FROM l AS x TABLESAMPLE (1 ROWS)"),
        ("lower_case", "select count(*) as c from l tablesample (2 rows)"),
        ("derived", "SELECT count(*) AS c FROM (SELECT k FROM l TABLESAMPLE (2 ROWS)) AS s"),
        ("cte", "WITH t AS (SELECT k FROM l TABLESAMPLE (2 ROWS)) SELECT count(*) AS c FROM t"),
        (
            "exists",
            "SELECT count(*) AS c FROM l WHERE EXISTS (SELECT 1 FROM r TABLESAMPLE (1 ROWS) WHERE \
             r.k = l.k)",
        ),
        ("join", "SELECT count(*) AS c FROM l JOIN r TABLESAMPLE (3 ROWS) ON l.k = r.k"),
        (
            "union",
            "SELECT k FROM l UNION ALL SELECT k FROM r TABLESAMPLE SYSTEM (10 PERCENT)",
        ),
    ];
    let mut wrong = vec![];
    for (name, sql) in cases {
        match plan(&ctx, sql) {
            Ok(p) => wrong.push(format!("{name}: planned:\n{}", p.display_indent())),
            Err(e) if !e.to_string().contains(reason) => wrong.push(format!("{name}: {e}")),
            Err(_) => {}
        }
    }
    // DuckDB's USING SAMPLE: not even parsed (any error, never an unsampled plan).
    if let Ok(p) = plan(&ctx, "SELECT count(*) AS c FROM l USING SAMPLE 2") {
        wrong.push(format!("using_sample: planned:\n{}", p.display_indent()));
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The word TABLESAMPLE in a string literal, a comment or a quoted identifier is no sample: the
/// statements plan and return DuckDB's rows.
#[test]
fn tablesample_in_text_is_not_a_sample() {
    let ctx = context();
    let cases: [(&str, &str, &[&str]); 4] = [
        ("literal", "SELECT count(*) AS c FROM l WHERE s <> 'TABLESAMPLE (2 ROWS)'", &["6"]),
        ("line_comment", "SELECT count(*) AS c FROM l -- TABLESAMPLE (2 ROWS)\n", &["7"]),
        ("block_comment", "SELECT count(*) AS c FROM l /* TABLESAMPLE (2 ROWS) */", &["7"]),
        (
            "quoted_identifier",
            "SELECT count(*) AS \"TABLESAMPLE\" FROM l WHERE k > 1",
            &["3"],
        ),
    ];
    let mut wrong = vec![];
    for (name, sql, expected) in cases {
        match execute(&ctx, sql) {
            Ok(rows) if rows == expected => {}
            Ok(rows) => wrong.push(format!("{name}: {rows:?} != {expected:?}")),
            Err(e) => wrong.push(format!("{name}: {e}")),
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
