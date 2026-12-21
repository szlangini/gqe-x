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

//! F43e (experiment/design/F43-HARD-SINGLES.md, MLFE uc06): `DATE - DATE`, DuckDB's BIGINT
//! number of days, which gqe-cli plans as `gqe_date_diff_days(a, b)` (DataFusion's Duration made
//! a comparison with an integer fail, and gqe-cli refused it). Rows from DuckDB 1.5.6 at 1 and 4
//! threads (`$SP/f43/uc06/oracle_e3.py`): NULLs, negative differences, DuckDB's first and last
//! finite DATEs (a difference beyond INT32), in WHERE and SUM, and uc06's shape (a MAX window with
//! a FILTER minus a DATE, compared with an integer in a CASE).

use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, Date32Array, Int32Array, RecordBatch, StringArray};
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::common::TableReference;
use datafusion::logical_expr::LogicalPlan;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_substrait::logical_plan::consumer::from_substrait_plan;
use datafusion_substrait::logical_plan::producer::to_substrait_plan;
use gqe_cli::validate::{gqe_plan, plan_sql};

/// `t(a DATE, b DATE, m VARCHAR, k INTEGER)`, every column in the manifest.
const COLUMNS: [(&str, &str); 4] = [
    ("a", "DATE"),
    ("b", "DATE"),
    ("m", "VARCHAR"),
    ("k", "INTEGER"),
];

/// DuckDB's last finite DATE, 5881580-07-10, in days since 1970-01-01 (the first is its negation).
const LAST: i32 = 2_147_483_646;

/// The rows: a and b as days since 1970-01-01, m, k.
const ROWS: [(Option<i32>, Option<i32>, &str, i32); 8] = [
    (Some(8), Some(4), "x", 1),
    (Some(5), Some(4), "x", 2),
    (Some(4), Some(8), "x", 3),
    (None, Some(4), "y", 4),
    (Some(4), None, "y", 5),
    (Some(LAST), Some(-LAST), "z", 6),
    (Some(-LAST), Some(LAST), "z", 7),
    (Some(0), Some(0), "y", 1),
];

fn manifest() -> String {
    let columns: Vec<String> = COLUMNS
        .iter()
        .map(|(name, t)| {
            format!(
                "{{\"name\": \"{name}\", \"duckdb_type\": \"{t}\", \"gqe_type\": \"{t}\", \
                 \"export_expr\": \"\\\"{name}\\\"\", \"rule\": null}}"
            )
        })
        .collect();
    format!(
        "{{\"format\": \"gqe-x/load_manifest/3\", \"tables\": [{{\"gqe_name\": \"t\", \
         \"columns\": [{}]}}]}}",
        columns.join(", ")
    )
}

fn schema() -> SchemaRef {
    let fields: Vec<Field> = COLUMNS
        .iter()
        .map(|(name, t)| {
            let t = match *t {
                "INTEGER" => DataType::Int32,
                "DATE" => DataType::Date32,
                _ => DataType::Utf8,
            };
            Field::new(*name, t, true)
        })
        .collect();
    let server = Schema::new(fields);
    let schema = gqe_cli::l2::L2Types::from_manifest(&manifest())
        .unwrap()
        .server_table("t", &server)
        .unwrap()
        .unwrap();
    Arc::new(gqe_cli::client::all_nullable(&schema))
}

/// The batch client's planning context (schema only).
fn context() -> SessionContext {
    let ctx = SessionContext::new_with_config(SessionConfig::new());
    gqe_cli::functions::register_gqe_functions(&ctx);
    gqe_cli::client::register_planning_table(&ctx, TableReference::bare("t"), &schema(), None)
        .unwrap();
    ctx
}

/// The table with its rows.
fn data_context() -> SessionContext {
    let ctx = SessionContext::new_with_config(SessionConfig::new());
    gqe_cli::functions::register_gqe_functions(&ctx);
    let columns: Vec<ArrayRef> = vec![
        Arc::new(Date32Array::from_iter(ROWS.iter().map(|r| r.0))),
        Arc::new(Date32Array::from_iter(ROWS.iter().map(|r| r.1))),
        Arc::new(StringArray::from_iter_values(ROWS.iter().map(|r| r.2))),
        Arc::new(Int32Array::from_iter_values(ROWS.iter().map(|r| r.3))),
    ];
    let schema = schema();
    let batch = RecordBatch::try_new(schema.clone(), columns).unwrap();
    ctx.register_table(
        "t",
        Arc::new(datafusion::datasource::MemTable::try_new(schema, vec![vec![batch]]).unwrap()),
    )
    .unwrap();
    ctx
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Runtime::new().unwrap()
}

/// The plan GQE would receive (also serialized to Substrait).
fn plan(ctx: &SessionContext, sql: &str) -> datafusion::common::Result<LogicalPlan> {
    runtime().block_on(async {
        let plan = gqe_plan(plan_sql(ctx, sql).await?)?;
        to_substrait_plan(&plan, &ctx.state())?;
        Ok(plan)
    })
}

/// The rows of the plan GQE would receive for `sql`, serialized to Substrait and read back,
/// executed by DataFusion: `|`-joined, NULL for SQL NULL, in the returned order.
fn execute(sql: &str) -> datafusion::common::Result<Vec<String>> {
    let ctx = data_context();
    runtime().block_on(async {
        let plan = gqe_plan(plan_sql(&ctx, sql).await?)?;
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

fn expect_rows(sql: &str, expected: &[&str]) {
    let got = execute(sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
    assert_eq!(got, expected, "{sql}\nexpected: DuckDB 1.5.6");
}

/// The difference is BIGINT in the plan GQE receives, computed by gqe_date_diff_days.
#[test]
fn date_differences_are_bigint_days() {
    let sql = "SELECT k, a - b AS d FROM t ORDER BY k, d NULLS LAST";
    let planned = plan(&context(), sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
    let text = planned.display_indent().to_string();
    assert!(text.contains("gqe_date_diff_days(t.a, t.b)"), "{text}");
    assert_eq!(
        planned.schema().field(1).data_type(),
        &DataType::Int64,
        "{text}"
    );
    expect_rows(
        sql,
        &[
            "1|0",
            "1|4",
            "2|1",
            "3|-4",
            "4|NULL",
            "5|NULL",
            "6|4294967292",
            "7|-4294967292",
        ],
    );
}

/// In WHERE (with a DATE literal) and in SUM.
#[test]
fn date_differences_filter_and_sum() {
    expect_rows(
        "SELECT count(*) AS n, sum(a - b) AS s FROM t WHERE a - b > 0 AND a - DATE '1970-01-01' < \
         100",
        &["2|5"],
    );
}

/// uc06's shape: a MAX window with a FILTER minus a DATE, compared with an integer above it.
#[test]
fn uc06_shape_runs_as_in_duckdb() {
    expect_rows(
        "WITH w AS (SELECT k, m, MAX(a) FILTER (WHERE k = 1) OVER (PARTITION BY m) - b AS ttf FROM \
         t) SELECT k, m, CASE WHEN ttf = 4 THEN 1 ELSE 0 END AS f, ttf FROM w ORDER BY k, m",
        &[
            "1|x|1|4",
            "1|y|0|0",
            "2|x|1|4",
            "3|x|0|0",
            "4|y|0|-4",
            "5|y|0|NULL",
            "6|z|0|NULL",
            "7|z|0|NULL",
        ],
    );
}

/// DATE - INTEGER stays F33's DATE result (gqe_date_add_days), not a difference.
#[test]
fn date_minus_days_stays_a_date() {
    let sql = "SELECT a - 1 AS d FROM t";
    let planned = plan(&context(), sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
    let text = planned.display_indent().to_string();
    assert!(text.contains("gqe_date_add_days"), "{text}");
    assert!(!text.contains("gqe_date_diff_days"), "{text}");
    assert_eq!(planned.schema().field(0).data_type(), &DataType::Date32);
}

/// F43e r1: a UNION ALL of DATE differences, also filtered above the union (the union's schema
/// is rebuilt after its inputs are lowered; rows from DuckDB 1.5.6 at 1 and 4 threads,
/// `$SP/f43/r1/oracle_r1.py`).
#[test]
fn union_all_of_date_differences_runs_as_in_duckdb() {
    expect_rows(
        "SELECT k, a - b AS d FROM t UNION ALL SELECT k, b - a FROM t ORDER BY k, d NULLS LAST",
        &[
            "1|-4",
            "1|0",
            "1|0",
            "1|4",
            "2|-1",
            "2|1",
            "3|-4",
            "3|4",
            "4|NULL",
            "4|NULL",
            "5|NULL",
            "5|NULL",
            "6|-4294967292",
            "6|4294967292",
            "7|-4294967292",
            "7|4294967292",
        ],
    );
    expect_rows(
        "SELECT x FROM (SELECT a - b AS x FROM t UNION ALL SELECT b - a FROM t) AS u WHERE x > 1 \
         ORDER BY x",
        &["4", "4", "4294967292", "4294967292"],
    );
}

/// F43e r1: a subquery whose outer reference is a DATE difference would keep its written Duration
/// type; the lowering leaves such a plan as written, and it keeps the base refusal (R5).
#[test]
fn stale_outer_references_keep_the_base_refusal() {
    let sql = "SELECT k FROM (SELECT k, a - b AS d FROM t) AS w WHERE EXISTS (SELECT 1 FROM t AS u \
               WHERE u.k = w.k AND u.a - u.b = w.d)";
    let error = match plan(&context(), sql) {
        Ok(plan) => panic!("planned: {sql}\n{}", plan.display_indent()),
        Err(error) => error.to_string(),
    };
    assert!(
        error.contains("GQE does not support DATE - DATE"),
        "{sql}\n{error}"
    );
}

/// F43e r1: a DATE difference in VALUES is a constant expression outside the reviewed constant
/// grammar, refused; a VALUES row compared with a DATE difference runs as in DuckDB ("2|1").
#[test]
fn date_differences_and_values() {
    let sql = "SELECT x FROM (VALUES (DATE '1970-01-09' - DATE '1970-01-05')) AS v(x)";
    let error = match plan(&context(), sql) {
        Ok(plan) => panic!("planned: {sql}\n{}", plan.display_indent()),
        Err(error) => error.to_string(),
    };
    assert!(error.contains("constant expression"), "{sql}\n{error}");
    expect_rows(
        "SELECT k, x FROM t, (VALUES (1)) AS v(x) WHERE a - b = x",
        &["2|1"],
    );
}
