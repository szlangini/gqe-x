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

//! F43e (experiment/design/F43-HARD-SINGLES.md, MLFE uc06): `MIN`/`MAX(x) FILTER (WHERE p) OVER
//! (PARTITION BY ...)`, which GQE computes as `MIN`/`MAX(CASE WHEN p THEN x END)`, and MIN/MAX
//! windows of a DATE. The CASE predicate of a MIN or MAX window argument may be an integer key
//! column `=` or `<>` an integer literal, or an AND of predicates (F30's grammar, traced on its
//! own); everywhere else the base predicates stay.
//!
//! The table has manifest types, planned as the batch client plans them. DataFusion executes the
//! serialized plans that GQE would receive, and the rows must be DuckDB 1.5.6's, equal at 1 and 4
//! threads (`$SP/f43/uc06/oracle_e2.py`): a FILTER that skips NULL flags and a NULL date, a
//! partition without a passing row (NULL), NULL partition keys.

use std::sync::Arc;

use datafusion::arrow::array::{
    ArrayRef, Date32Array, Int16Array, Int32Array, RecordBatch, StringArray,
};
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::common::TableReference;
use datafusion::logical_expr::LogicalPlan;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_substrait::logical_plan::consumer::from_substrait_plan;
use datafusion_substrait::logical_plan::producer::to_substrait_plan;
use gqe_cli::validate::{gqe_plan, plan_sql};

/// `f(d DATE, sn VARCHAR, m VARCHAR, flag INTEGER, v INTEGER, s SMALLINT)`, every column in the
/// manifest.
const COLUMNS: [(&str, &str); 6] = [
    ("d", "DATE"),
    ("sn", "VARCHAR"),
    ("m", "VARCHAR"),
    ("flag", "INTEGER"),
    ("v", "INTEGER"),
    ("s", "SMALLINT"),
];

/// The rows: the DATE as days since 1970-01-01, sn, m, flag, v.
type Row = (
    Option<i32>,
    Option<&'static str>,
    Option<&'static str>,
    Option<i32>,
    Option<i32>,
);
/// F43e r1: the SMALLINT column s, row by row.
const S: [Option<i16>; 11] = [
    Some(1),
    Some(1),
    Some(0),
    Some(1),
    None,
    Some(0),
    Some(1),
    Some(1),
    Some(0),
    Some(1),
    Some(1),
];

const ROWS: [Row; 11] = [
    (Some(4), Some("A"), Some("x"), Some(0), Some(1)), // 1970-01-05
    (Some(8), Some("A"), Some("x"), Some(1), Some(2)), // 1970-01-09
    (Some(2), Some("A"), Some("x"), Some(1), Some(3)), // 1970-01-03
    (Some(19), Some("A"), Some("x"), None, Some(4)),   // 1970-01-20
    (None, Some("A"), Some("x"), Some(1), Some(5)),
    (Some(31), Some("A"), Some("y"), Some(0), Some(6)), // 1970-02-01
    (Some(33), Some("A"), Some("y"), None, Some(7)),    // 1970-02-03
    (Some(59), Some("B"), Some("x"), Some(1), Some(8)), // 1970-03-01
    (Some(60), None, Some("x"), Some(1), Some(9)),      // 1970-03-02
    (Some(62), None, Some("x"), Some(0), Some(10)),     // 1970-03-04
    (Some(65), Some("B"), None, Some(2), None),         // 1970-03-07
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
        "{{\"format\": \"gqe-x/load_manifest/3\", \"tables\": [{{\"gqe_name\": \"f\", \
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
                "SMALLINT" => DataType::Int16,
                "DATE" => DataType::Date32,
                _ => DataType::Utf8,
            };
            Field::new(*name, t, true)
        })
        .collect();
    let server = Schema::new(fields);
    let schema = gqe_cli::l2::L2Types::from_manifest(&manifest())
        .unwrap()
        .server_table("f", &server)
        .unwrap()
        .unwrap();
    Arc::new(gqe_cli::client::all_nullable(&schema))
}

/// The batch client's planning context (schema only).
fn context() -> SessionContext {
    let ctx = SessionContext::new_with_config(SessionConfig::new());
    gqe_cli::functions::register_gqe_functions(&ctx);
    gqe_cli::client::register_planning_table(&ctx, TableReference::bare("f"), &schema(), None)
        .unwrap();
    ctx
}

/// The table with its rows.
fn data_context() -> SessionContext {
    let ctx = SessionContext::new_with_config(SessionConfig::new());
    gqe_cli::functions::register_gqe_functions(&ctx);
    let columns: Vec<ArrayRef> = vec![
        Arc::new(Date32Array::from_iter(ROWS.iter().map(|r| r.0))),
        Arc::new(StringArray::from_iter(ROWS.iter().map(|r| r.1))),
        Arc::new(StringArray::from_iter(ROWS.iter().map(|r| r.2))),
        Arc::new(Int32Array::from_iter(ROWS.iter().map(|r| r.3))),
        Arc::new(Int32Array::from_iter(ROWS.iter().map(|r| r.4))),
        Arc::new(Int16Array::from_iter(S)),
    ];
    let schema = schema();
    let batch = RecordBatch::try_new(schema.clone(), columns).unwrap();
    ctx.register_table(
        "f",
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

fn refusal(sql: &str) -> String {
    match plan(&context(), sql) {
        Ok(plan) => panic!("planned: {sql}\n{}", plan.display_indent()),
        Err(error) => error.to_string(),
    }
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

/// The plans GQE receives have no FILTER: the window argument is the CASE.
#[test]
fn max_filter_runs_as_in_duckdb() {
    let sql = "SELECT v, sn, m, d, MAX(d) FILTER (WHERE flag = 1) OVER (PARTITION BY sn, m) AS \
               last_flag FROM f ORDER BY v NULLS LAST";
    let planned = plan(&context(), sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
    let text = planned.display_indent().to_string();
    assert!(text.contains("windowExpr=[[max(CASE WHEN"), "{text}");
    expect_rows(
        sql,
        &[
            "1|A|x|1970-01-05|1970-01-09",
            "2|A|x|1970-01-09|1970-01-09",
            "3|A|x|1970-01-03|1970-01-09",
            "4|A|x|1970-01-20|1970-01-09",
            "5|A|x|NULL|1970-01-09",
            "6|A|y|1970-02-01|NULL",
            "7|A|y|1970-02-03|NULL",
            "8|B|x|1970-03-01|1970-03-01",
            "9|NULL|x|1970-03-02|1970-03-02",
            "10|NULL|x|1970-03-04|1970-03-02",
            "NULL|B|NULL|1970-03-07|NULL",
        ],
    );
}

/// MIN with `<>` (a NULL flag fails it) over a DATE, and MIN of an INTEGER, side by side.
#[test]
fn min_filters_run_as_in_duckdb() {
    expect_rows(
        "SELECT v, MIN(d) FILTER (WHERE flag <> 1) OVER (PARTITION BY sn) AS first_other, MIN(v) \
         FILTER (WHERE flag = 1) OVER (PARTITION BY m) AS min_v FROM f ORDER BY v NULLS LAST",
        &[
            "1|1970-01-05|2",
            "2|1970-01-05|2",
            "3|1970-01-05|2",
            "4|1970-01-05|2",
            "5|1970-01-05|2",
            "6|1970-01-05|NULL",
            "7|1970-01-05|NULL",
            "8|1970-03-07|2",
            "9|1970-03-04|2",
            "10|1970-03-04|2",
            "NULL|1970-03-07|NULL",
        ],
    );
}

/// The written CASE argument and a plain MAX of a DATE.
#[test]
fn case_arguments_and_dates_run_as_in_duckdb() {
    expect_rows(
        "SELECT v, MAX(CASE WHEN flag = 1 THEN d END) OVER (PARTITION BY sn, m) AS c, MAX(d) OVER \
         (PARTITION BY sn, m) AS p FROM f ORDER BY v NULLS LAST",
        &[
            "1|1970-01-09|1970-01-20",
            "2|1970-01-09|1970-01-20",
            "3|1970-01-09|1970-01-20",
            "4|1970-01-09|1970-01-20",
            "5|1970-01-09|1970-01-20",
            "6|NULL|1970-02-03",
            "7|NULL|1970-02-03",
            "8|1970-03-01|1970-03-01",
            "9|1970-03-02|1970-03-04",
            "10|1970-03-02|1970-03-04",
            "NULL|NULL|1970-03-07",
        ],
    );
}

/// Other FILTER windows keep the base refusal; a CASE predicate outside the wider grammar (an
/// integer range, a computed operand), a DATE window other than MIN/MAX, and integer CASE
/// predicates outside MIN/MAX arguments stay refused.
#[test]
fn other_filters_and_predicates_are_refused() {
    for (sql, why) in [
        (
            "SELECT SUM(v) FILTER (WHERE flag = 1) OVER (PARTITION BY sn) AS s FROM f",
            "FILTER in window function sum",
        ),
        (
            "SELECT COUNT(v) FILTER (WHERE flag = 1) OVER (PARTITION BY sn) AS s FROM f",
            "FILTER in window function count",
        ),
        (
            "SELECT MAX(d) FILTER (WHERE v > 1) OVER (PARTITION BY sn) AS s FROM f",
            "the predicate",
        ),
        (
            "SELECT MAX(d) FILTER (WHERE flag + 1 = 2) OVER (PARTITION BY sn) AS s FROM f",
            "the predicate",
        ),
        (
            "SELECT MAX(CASE WHEN flag = 1 THEN d END) OVER (PARTITION BY CASE WHEN flag = 1 THEN \
             sn END) AS s FROM f",
            "window partition key outside the verified grammar",
        ),
        (
            "SELECT v FROM f ORDER BY CASE WHEN flag = 1 THEN v END, v",
            "computed sort key",
        ),
    ] {
        let error = refusal(sql);
        assert!(error.contains(why), "{sql}\n{error}");
    }
}

/// F43e r1: the wider predicates of a MIN/MAX window argument, positive: a SMALLINT key that the
/// analyzer widens to the literal's BIGINT (the cast branch), and an AND of two integer key
/// comparisons (rows from DuckDB 1.5.6 at 1 and 4 threads, `$SP/f43/r1/oracle_r1.py`).
#[test]
fn smallint_and_conjunction_predicates_run_as_in_duckdb() {
    expect_rows(
        "SELECT v, MAX(d) FILTER (WHERE s = 1) OVER (PARTITION BY sn, m) AS a, MIN(d) FILTER \
         (WHERE flag = 1 AND s = 1) OVER (PARTITION BY m) AS b FROM f ORDER BY v NULLS LAST",
        &[
            "1|1970-01-20|1970-01-09",
            "2|1970-01-20|1970-01-09",
            "3|1970-01-20|1970-01-09",
            "4|1970-01-20|1970-01-09",
            "5|1970-01-20|1970-01-09",
            "6|1970-02-03|NULL",
            "7|1970-02-03|NULL",
            "8|1970-03-01|1970-01-09",
            "9|1970-03-04|1970-01-09",
            "10|1970-03-04|1970-01-09",
            "NULL|1970-03-07|NULL",
        ],
    );
}

/// F43e r1: the FILTER rewrite also reaches F34's running windows (an ORDER BY, the default frame
/// UNBOUNDED PRECEDING to CURRENT ROW). F34 traces their argument with the query's own tracer,
/// so the CASE takes only the base predicates there: a text equality runs as in DuckDB.
#[test]
fn running_windows_with_a_filter_run_as_in_duckdb() {
    expect_rows(
        "SELECT v, MAX(d) FILTER (WHERE sn = 'A') OVER (PARTITION BY m ORDER BY v) AS r FROM f \
         WHERE v IS NOT NULL ORDER BY v",
        &[
            "1|1970-01-05",
            "2|1970-01-09",
            "3|1970-01-09",
            "4|1970-01-20",
            "5|1970-01-20",
            "6|1970-02-01",
            "7|1970-02-03",
            "8|1970-01-20",
            "9|1970-01-20",
            "10|1970-01-20",
        ],
    );
}

/// F43e r1: refused: an OR predicate, a bounded ROWS frame, DISTINCT with a FILTER, and an
/// integer comparison in a running window (outside the partition-only MIN/MAX tracer).
#[test]
fn or_rows_frames_and_distinct_filters_are_refused() {
    for (sql, why) in [
        (
            "SELECT MAX(d) FILTER (WHERE flag = 1 OR s = 1) OVER (PARTITION BY sn) AS r FROM f",
            "whose predicate holds the predicate ((f.flag = 1) OR (f.s = 1))",
        ),
        (
            "SELECT MAX(d) FILTER (WHERE sn = 'A') OVER (PARTITION BY m ORDER BY v ROWS BETWEEN \
             1 PRECEDING AND CURRENT ROW) AS r FROM f",
            "the frame ROWS BETWEEN 1 PRECEDING AND CURRENT ROW",
        ),
        (
            "SELECT MAX(DISTINCT d) FILTER (WHERE flag = 1) OVER (PARTITION BY sn) AS r FROM f",
            "GQE does not support DISTINCT in window function max",
        ),
        (
            "SELECT v, MAX(d) FILTER (WHERE flag = 1) OVER (PARTITION BY m ORDER BY v) AS r \
             FROM f",
            "whose predicate holds the predicate (f.flag = 1)",
        ),
    ] {
        let error = refusal(sql);
        assert!(error.contains(why), "{sql}\n{error}");
    }
}
