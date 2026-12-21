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

//! F43d (experiment/design/F43-HARD-SINGLES.md): MLFE uc03's shape. Department keys
//! `regexp_replace(lower(department), '[^a-z0-9_]+', '_', 'g')`, a year
//! `CASE WHEN EXTRACT(WEEK FROM d) > 51 AND EXTRACT(MONTH FROM d) = 1 THEN EXTRACT(YEAR FROM d) - 1
//! ELSE EXTRACT(YEAR FROM d) END` and the ISO week as grouping keys, and a ROW_NUMBER partitioned
//! and ordered by them. The guard verifies the keys as exact: `lower` of text (GQE computes it
//! over ASCII text only and fails on any other), F21a's `regexp_replace`, YEAR, MONTH and DAY of a
//! DATE and the ISO WEEK of a DATE (BIGINT), an integer literal added or subtracted, and a
//! conjunction of integer comparisons.
//!
//! The table has manifest types, planned as the batch client plans them. DataFusion executes the
//! serialized plans that GQE would receive, and the rows must be DuckDB 1.5.6's, equal at 1 and 4
//! threads (`$SP/f43/uc03/oracle.py`). The dates sit at ISO year boundaries: 2008-12-29 is week 1
//! of 2009, 2009-12-31 and 2010-01-03 are week 53 of 2009, 2011-01-02 is week 52 of 2010,
//! 2012-12-31 is week 1 of 2013.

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

/// The ordered-window policy's refusal (the CASE key is outside the verified grammar).
const WINDOWS: &str = "GQE supports ordered windows only";

/// `sale(store INTEGER, dept VARCHAR, d DATE, amount INTEGER)`, every column in the manifest.
const COLUMNS: [(&str, &str); 4] = [
    ("store", "INTEGER"),
    ("dept", "VARCHAR"),
    ("d", "DATE"),
    ("amount", "INTEGER"),
];

/// The rows: store, department, the DATE as days since 1970-01-01, amount.
const ROWS: [(i32, Option<&str>, Option<i32>, i32); 13] = [
    (1, Some("Home & Garden"), Some(14242), 3),  // 2008-12-29
    (1, Some("Home & Garden"), Some(14609), 5),  // 2009-12-31
    (1, Some("Home & Garden"), Some(14612), 7),  // 2010-01-03
    (1, Some("Home & Garden"), Some(14613), 11), // 2010-01-04
    (1, Some("TOYS"), Some(14775), 13),          // 2010-06-15
    (1, Some("TOYS"), Some(14976), 17),          // 2011-01-02
    (2, Some("TOYS"), Some(14977), 19),          // 2011-01-03
    (2, Some("Baby-Care 2"), Some(15340), 23),   // 2012-01-01
    (2, Some("Baby-Care 2"), Some(15704), 29),   // 2012-12-30
    (2, Some("Baby-Care 2"), Some(15705), 31),   // 2012-12-31
    (2, Some("baby care 2"), Some(15705), 37),   // 2012-12-31
    (2, None, Some(15705), 41),                  // 2012-12-31
    (2, Some("TOYS"), None, 43),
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
        "{{\"format\": \"gqe-x/load_manifest/3\", \"tables\": [{{\"gqe_name\": \"sale\", \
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
        .server_table("sale", &server)
        .unwrap()
        .unwrap();
    Arc::new(gqe_cli::client::all_nullable(&schema))
}

/// The batch client's planning context (schema only).
fn context() -> SessionContext {
    let ctx = SessionContext::new_with_config(SessionConfig::new());
    gqe_cli::functions::register_gqe_functions(&ctx);
    gqe_cli::client::register_planning_table(&ctx, TableReference::bare("sale"), &schema(), None)
        .unwrap();
    ctx
}

/// The table with its rows.
fn data_context() -> SessionContext {
    let ctx = SessionContext::new_with_config(SessionConfig::new());
    gqe_cli::functions::register_gqe_functions(&ctx);
    let columns: Vec<ArrayRef> = vec![
        Arc::new(Int32Array::from_iter_values(ROWS.iter().map(|r| r.0))),
        Arc::new(StringArray::from_iter(ROWS.iter().map(|r| r.1))),
        Arc::new(Date32Array::from_iter(ROWS.iter().map(|r| r.2))),
        Arc::new(Int32Array::from_iter_values(ROWS.iter().map(|r| r.3))),
    ];
    let schema = schema();
    let batch = RecordBatch::try_new(schema.clone(), columns).unwrap();
    ctx.register_table(
        "sale",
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

/// uc03's shape, ordered for comparison (uc03 itself returns the rows unordered).
fn shape(week: &str) -> String {
    format!(
        "WITH c AS (SELECT store, regexp_replace(lower(dept), '[^a-z0-9_]+', '_', 'g') AS \
         dept_id, d, amount FROM sale), g AS (SELECT store, dept_id, CASE WHEN {week} > 51 AND \
         EXTRACT(MONTH FROM d) = 1 THEN EXTRACT(YEAR FROM d) - 1 ELSE EXTRACT(YEAR FROM d) END \
         AS year, {week} AS week, SUM(amount) AS total FROM c GROUP BY store, dept_id, year, \
         week) SELECT ROW_NUMBER() OVER (PARTITION BY store, dept_id ORDER BY year, week) AS idx, \
         store, dept_id, year, week, total FROM g ORDER BY store, dept_id, idx"
    )
}

#[test]
fn uc03_shape_runs_as_in_duckdb() {
    let sql = shape("EXTRACT(WEEK FROM d)");
    let planned = plan(&context(), &sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
    let text = planned.display_indent().to_string();
    assert!(text.contains("lower("), "{text}");
    assert!(text.contains("date_part(Utf8(\"WEEK\")"), "{text}");
    expect_rows(
        &sql,
        &[
            "1|1|home_garden|2008|1|3",
            "2|1|home_garden|2009|53|12",
            "3|1|home_garden|2010|1|11",
            "1|1|toys|2010|24|13",
            "2|1|toys|2010|52|17",
            "1|2|baby_care_2|2011|52|23",
            "2|2|baby_care_2|2012|1|68",
            "3|2|baby_care_2|2012|52|29",
            "1|2|toys|2011|1|19",
            "2|2|toys|NULL|NULL|43",
            "1|2|NULL|2012|1|41",
        ],
    );
}

/// The ISO weeks and YEAR - 1 at the year boundaries, and the normalized department keys.
#[test]
fn iso_weeks_and_keys_are_duckdbs() {
    expect_rows(
        "SELECT d, EXTRACT(WEEK FROM d) AS w, EXTRACT(YEAR FROM d) - 1 AS py FROM sale WHERE \
         store = 1 ORDER BY d",
        &[
            "2008-12-29|1|2007",
            "2009-12-31|53|2008",
            "2010-01-03|53|2009",
            "2010-01-04|1|2009",
            "2010-06-15|24|2009",
            "2011-01-02|52|2010",
        ],
    );
    expect_rows(
        "SELECT DISTINCT regexp_replace(lower(dept), '[^a-z0-9_]+', '_', 'g') AS k FROM sale \
         ORDER BY k",
        &["baby_care_2", "home_garden", "toys", "NULL"],
    );
}

/// Keys outside the verified grammar stay refused: the week of a TIMESTAMP, a date part beyond
/// YEAR, MONTH, DAY and WEEK, `upper`, and a computed operand of + other than an integer literal.
#[test]
fn other_keys_are_refused() {
    for (week, why) in [
        ("EXTRACT(WEEK FROM CAST(d AS TIMESTAMP))", WINDOWS),
        ("EXTRACT(DOY FROM d)", WINDOWS),
        ("EXTRACT(WEEK FROM d) + CAST(amount AS BIGINT)", WINDOWS),
    ] {
        let sql = shape(week);
        let error = refusal(&sql);
        assert!(error.contains(why), "{sql}\n{error}");
    }
    let sql = shape("EXTRACT(WEEK FROM d)").replace("lower(dept)", "upper(dept)");
    let error = refusal(&sql);
    assert!(error.contains("upper"), "{sql}\n{error}");
}

/// The verified arithmetic and comparisons are only those of a date part of a DATE (at most 32767
/// in magnitude in GQE): an integer column plus a literal may overflow (DuckDB fails, GQE wraps),
/// a literal beyond 2^31 is refused, a column compared with a literal is not a date part, and the
/// YEAR of a TIMESTAMP is not range-checked in GQE.
#[test]
fn only_date_parts_of_dates_take_literals() {
    let base = shape("EXTRACT(WEEK FROM d)");
    for (from, to) in [
        ("EXTRACT(YEAR FROM d) - 1", "store - 1"),
        (
            "EXTRACT(YEAR FROM d) - 1",
            "EXTRACT(YEAR FROM d) - 4294967296",
        ),
        ("EXTRACT(MONTH FROM d) = 1", "amount = 1"),
        (
            "EXTRACT(YEAR FROM d) - 1",
            "EXTRACT(YEAR FROM CAST(d AS TIMESTAMP)) - 1",
        ),
    ] {
        assert!(base.contains(from), "{from}");
        let sql = base.replacen(from, to, 1);
        let error = refusal(&sql);
        assert!(error.contains(WINDOWS), "{sql}\n{error}");
    }
}
