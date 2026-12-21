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

//! F30 (Prod-DS query_76, design `F29-MATERIALIZED.md` §6): `CAST(NULLIF(x, 0) AS DOUBLE)` of an
//! exact DECIMAL x (a stored DECIMAL or its MIN/MAX). DuckDB compares the DECIMAL with zero
//! exactly; GQE holds it as FLOAT64, which is 0 exactly when the DECIMAL is. The rows come from
//! DuckDB 1.5.6 (oracle/nullif_decimal_duckdb.py) over t(g BIGINT, kind VARCHAR, p DECIMAL(7,2)),
//! p loaded by rule L1 as DOUBLE.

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

const MANIFEST: &str = r#"{"format": "gqe-x/load_manifest/3", "tables": [
  {"gqe_name": "t", "columns": [
    {"name": "g", "duckdb_type": "BIGINT", "gqe_type": "BIGINT", "export_expr": "\"g\"", "rule": null},
    {"name": "kind", "duckdb_type": "VARCHAR", "gqe_type": "VARCHAR", "export_expr": "\"kind\"", "rule": null},
    {"name": "p", "duckdb_type": "DECIMAL(7,2)", "gqe_type": "DOUBLE", "export_expr": "CAST(\"p\" AS DOUBLE)", "rule": "L1"}]}]}"#;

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
/// t: (1, s, 10.00), (1, w, 0.00), (2, s, 5.00), (2, w, 2.50), (3, s, 0.00), (3, w, 3.00),
/// (4, w, NULL), (5, s, 7.25), (5, w, -1.25).
fn context() -> SessionContext {
    let ctx = SessionContext::new_with_config(SessionConfig::new());
    gqe_cli::functions::register_gqe_functions(&ctx);
    table(
        &ctx,
        "t",
        vec![
            ("g", DataType::Int64, Arc::new(Int64Array::from(vec![1, 1, 2, 2, 3, 3, 4, 5, 5]))),
            (
                "kind",
                DataType::Utf8,
                Arc::new(StringArray::from(vec!["s", "w", "s", "w", "s", "w", "w", "s", "w"])),
            ),
            (
                "p",
                DataType::Float64,
                Arc::new(Float64Array::from(vec![
                    Some(10.0),
                    Some(0.0),
                    Some(5.0),
                    Some(2.5),
                    Some(0.0),
                    Some(3.0),
                    None,
                    Some(7.25),
                    Some(-1.25),
                ])),
            ),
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


/// query_76's shapes return DuckDB's rows: a ratio whose divisor is NULLIF of a DECIMAL MAX (a
/// zero divisor, a NULL MAX), the HAVING comparison of query_76, NULLIF of a MIN with a written
/// 0.0, CASE predicates with AND and an integer key, a text constant column through UNION ALL,
/// and NULLIF of a stored column.
#[test]
fn nullif_of_exact_decimals_returns_duckdb_rows() {
    let ctx = context();
    let cases: [(&str, &str, &[&str]); 6] = [
        (
            "ratio",
            "SELECT g, CAST(max(CASE WHEN kind = 's' THEN p END) AS DOUBLE) / CAST(NULLIF(max(CASE \
             WHEN kind = 'w' THEN p END), 0) AS DOUBLE) AS r FROM t GROUP BY g ORDER BY g",
            &["1|NULL", "2|2.0", "3|0.0", "4|NULL", "5|-5.8"],
        ),
        (
            "having",
            "SELECT g FROM t GROUP BY g HAVING max(CASE WHEN kind = 's' THEN p END) > 0 AND \
             CAST(max(CASE WHEN kind = 's' THEN p END) AS DOUBLE) / CAST(NULLIF(max(CASE WHEN kind \
             = 'w' THEN p END), 0) AS DOUBLE) > 1 ORDER BY g",
            &["2"],
        ),
        (
            "min_decimal_zero",
            "SELECT g, CAST(NULLIF(min(p), 0.0) AS DOUBLE) AS m FROM t GROUP BY g ORDER BY g",
            &["1|NULL", "2|2.5", "3|NULL", "4|NULL", "5|-1.25"],
        ),
        (
            "and_integer",
            "SELECT g, CAST(NULLIF(max(CASE WHEN kind = 'w' AND g = 2 THEN p END), 0) AS DOUBLE) \
             AS m FROM t GROUP BY g ORDER BY g",
            &["1|NULL", "2|2.5", "3|NULL", "4|NULL", "5|NULL"],
        ),
        (
            "union_constant",
            "SELECT c, CAST(NULLIF(max(CASE WHEN c = 'a' AND g = 1 THEN m END), 0) AS DOUBLE) AS \
             r FROM (SELECT g, max(p) AS m, 'a' AS c FROM t WHERE kind = 's' GROUP BY g UNION ALL \
             SELECT g, max(p) AS m, 'b' AS c FROM t WHERE kind = 'w' GROUP BY g) AS u GROUP BY c \
             ORDER BY c",
            &["a|10.0", "b|NULL"],
        ),
        (
            "column",
            "SELECT g, kind, CAST(NULLIF(p, 0) AS DOUBLE) AS v FROM t ORDER BY g, kind",
            &[
                "1|s|10.0", "1|w|NULL", "2|s|5.0", "2|w|2.5", "3|s|NULL", "3|w|3.0", "4|w|NULL",
                "5|s|7.25", "5|w|-1.25",
            ],
        ),
    ];
    let mut wrong = vec![];
    for (name, sql, expected) in cases {
        if let Err(e) = plan(&ctx, sql) {
            wrong.push(format!("{name}: {e}"));
            continue;
        }
        match execute(&ctx, sql) {
            Ok(rows) if rows == expected => {}
            Ok(rows) => wrong.push(format!("{name}: {rows:?} != {expected:?}")),
            Err(e) => wrong.push(format!("{name}: {e}")),
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
