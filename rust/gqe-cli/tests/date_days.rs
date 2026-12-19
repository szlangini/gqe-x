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

//! F33 (experiment/design/F33-Q87-DATE-DAYS.md): DATE ± INTEGER days, Prod-DS query_87's
//! `d3.d_date > d1.d_date + 5`.
//!
//! DuckDB 1.5.6 adds an INTEGER (or SMALLINT, TINYINT) number of days to a DATE with a DATE result
//! (no DATE + BIGINT; "Date out of range" beyond the days ±2147483646). DataFusion coerces the day
//! count to `CAST(CAST(n * 86400 AS Duration(s)) AS Interval)` and folds it to an interval
//! literal, which GQE's Substrait parser cannot read ("literal type 36"). gqe-cli now plans a DATE
//! column ± a constant INTEGER day count n, |n| <= 106751 (DataFusion's nanoseconds of n days fit
//! 64 bits), as `gqe_date_add_days(d, n)`, which GQE evaluates with DuckDB's range check; no
//! interval reaches GQE. Everything else with a DATE column is refused: an INTERVAL (DuckDB's
//! result is a TIMESTAMP), a day count from a column, a BIGINT count, a larger count. Constant
//! DATE arithmetic stays G-CF's (folded).
//!
//! The rows are DataFusion's execution of the plan GQE receives, serialized to Substrait and read
//! back (the test server registers `gqe_date_add_days` with GQE's semantics); the expected values
//! are DuckDB 1.5.6's over the same data.

use std::sync::Arc;

use datafusion::arrow::array::{Array, Date32Array, Int32Array, RecordBatch};
use datafusion::arrow::datatypes::{DataType, Field, Schema, TimeUnit};
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::datasource::MemTable;
use datafusion::prelude::SessionContext;
use datafusion_substrait::logical_plan::consumer::from_substrait_plan;
use datafusion_substrait::logical_plan::producer::to_substrait_plan;
use gqe_cli::functions::register_gqe_functions;
use gqe_cli::validate::{gqe_plan, plan_sql};

const ADD_DAYS: &str = "gqe_date_add_days";

/// The days since 1970-01-01 of DuckDB's last and first finite DATE (5881580-07-10 and
/// 5877642-06-25 BC).
const LAST_DAY: i32 = 2_147_483_646;

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Runtime::new().unwrap()
}

/// `t(k INT, g INT, d DATE)`: (1, 1, 1995-01-31), (2, 1, 1996-02-27), (3, 1, NULL),
/// (4, 1, 1969-12-28), (5, 1, 2000-02-28); `e(k INT, d DATE)` at DuckDB's range ends:
/// (1, LAST_DAY - 5), (2, -LAST_DAY + 5), (3, i32::MAX: DuckDB's infinity), (4, NULL);
/// `u(k INT, ts TIMESTAMP)`, empty.
fn context() -> SessionContext {
    let ctx = SessionContext::new();
    register_gqe_functions(&ctx);
    let t = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("g", DataType::Int32, false),
        Field::new("d", DataType::Date32, true),
    ]));
    let batch = RecordBatch::try_new(
        t.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5])),
            Arc::new(Int32Array::from(vec![1, 1, 1, 1, 1])),
            Arc::new(Date32Array::from(vec![
                Some(9161),  // 1995-01-31
                Some(9553),  // 1996-02-27
                None,
                Some(-4),    // 1969-12-28
                Some(11015), // 2000-02-28
            ])),
        ],
    )
    .unwrap();
    ctx.register_table("t", Arc::new(MemTable::try_new(t, vec![vec![batch]]).unwrap()))
        .unwrap();
    let e = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("d", DataType::Date32, true),
    ]));
    let batch = RecordBatch::try_new(
        e.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4])),
            Arc::new(Date32Array::from(vec![
                Some(LAST_DAY - 5),
                Some(-LAST_DAY + 5),
                Some(i32::MAX),
                None,
            ])),
        ],
    )
    .unwrap();
    ctx.register_table("e", Arc::new(MemTable::try_new(e, vec![vec![batch]]).unwrap()))
        .unwrap();
    let u = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("ts", DataType::Timestamp(TimeUnit::Microsecond, None), true),
    ]));
    ctx.register_table("u", Arc::new(MemTable::try_new(u, vec![vec![]]).unwrap()))
        .unwrap();
    ctx
}

/// The plan GQE receives for `sql`, which must call [`ADD_DAYS`] and hold no interval, serialized
/// to Substrait, read back and executed by DataFusion.
fn batches(ctx: &SessionContext, sql: &str) -> datafusion::common::Result<Vec<RecordBatch>> {
    runtime().block_on(async {
        let plan = gqe_plan(plan_sql(ctx, sql).await?)?;
        let text = plan.display_indent().to_string();
        assert!(text.contains(ADD_DAYS), "{sql}\ndoes not call {ADD_DAYS}:\n{text}");
        assert!(!text.contains("Interval"), "{sql}\nkeeps an interval:\n{text}");
        let substrait = to_substrait_plan(&plan, &ctx.state())?;
        let json = serde_json::to_string(&substrait).unwrap();
        assert!(!json.contains("interval"), "{sql}\nsends an interval literal:\n{json}");
        let plan = from_substrait_plan(&ctx.state(), &substrait).await?;
        ctx.execute_logical_plan(plan).await?.collect().await
    })
}

/// [`batches`] as `|`-joined rows (NULL for SQL NULL) in the returned order.
fn rows(ctx: &SessionContext, sql: &str) -> Vec<String> {
    let batches = batches(ctx, sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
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
    rows
}

/// The refusal of `sql` at planning, or a panic if it plans.
fn refusal(ctx: &SessionContext, sql: &str) -> String {
    runtime().block_on(async {
        match plan_sql(ctx, sql).await.and_then(gqe_plan) {
            Ok(plan) => panic!("planned: {sql}\n{}", plan.display_indent()),
            Err(error) => error.to_string(),
        }
    })
}

#[test]
fn date_plus_integer_runs_as_in_duckdb() {
    let ctx = context();
    let cases: [(&str, &[&str]); 15] = [
        (
            "SELECT k, d + 5 AS p, 5 + d AS q, d - 5 AS m, d + (-5) AS n FROM t ORDER BY k",
            &[
                "1|1995-02-05|1995-02-05|1995-01-26|1995-01-26",
                "2|1996-03-03|1996-03-03|1996-02-22|1996-02-22",
                "3|NULL|NULL|NULL|NULL",
                "4|1970-01-02|1970-01-02|1969-12-23|1969-12-23",
                "5|2000-03-04|2000-03-04|2000-02-23|2000-02-23",
            ],
        ),
        ("SELECT k FROM t WHERE d + 30 > DATE '1996-03-01' ORDER BY k", &["2", "5"]),
        (
            "SELECT k, CASE WHEN d - 1 < DATE '1996-01-01' THEN 'old' ELSE 'new' END AS c FROM t \
             ORDER BY k",
            &["1|old", "2|new", "3|new", "4|old", "5|new"],
        ),
        // The upper bound is reached exactly (1996-02-27 + 3 days is 1996-03-01).
        ("SELECT k FROM t WHERE DATE '1996-03-01' BETWEEN d AND d + 3 ORDER BY k", &["2"]),
        // query_87's form: an inner-join residual.
        (
            "SELECT a.k AS ak, b.k AS bk FROM t a JOIN t b ON a.g = b.g AND b.d > a.d + 360 \
             ORDER BY ak, bk",
            &["1|2", "1|5", "2|5", "4|1", "4|2", "4|5"],
        ),
        // NULL dates from a LEFT join.
        (
            "SELECT a.k, b.d + 1 AS p FROM t a LEFT JOIN t b ON a.k = b.k + 1 ORDER BY a.k",
            &["1|NULL", "2|1995-02-01", "3|1996-02-28", "4|NULL", "5|1969-12-29"],
        ),
        // The largest day count; 24856 days were refused before F33 (32-bit seconds).
        (
            "SELECT k, d + 106751 AS far, d - 106751 AS near, d + 24856 AS mid FROM t WHERE k = 1",
            &["1|2287-05-11|1702-10-23|2063-02-19"],
        ),
        (
            "SELECT min(d + 1) AS lo, max(d - 1) AS hi FROM t",
            &["1969-12-29|2000-02-27"],
        ),
        (
            "SELECT d + 7 AS w, count(*) AS c FROM t GROUP BY d + 7 ORDER BY w",
            &["1970-01-04|1", "1995-02-07|1", "1996-03-05|1", "2000-03-06|1", "NULL|1"],
        ),
        // SMALLINT and TINYINT counts (DuckDB's other overloads), and a shift of a shift.
        (
            "SELECT k, d + 5::SMALLINT AS s, d + CAST(2 AS TINYINT) AS ti, (d + 5) + 5 AS twice \
             FROM t WHERE k = 2",
            &["2|1996-03-03|1996-02-29|1996-03-08"],
        ),
        // DISTINCT over a shift (a constant shift merges no DATEs; fixed with F33's DISTINCT rule).
        ("SELECT count(DISTINCT d + 1) AS n FROM t", &["4"]),
        (
            "SELECT DISTINCT d - 3 AS p FROM t ORDER BY p NULLS LAST",
            &["1969-12-25", "1995-01-28", "1996-02-24", "2000-02-25", "NULL"],
        ),
        (
            "SELECT g, count(DISTINCT 2 + d) AS n FROM t GROUP BY g ORDER BY g",
            &["1|4"],
        ),
        // A constant integer expression as the count.
        ("SELECT k, d + (2 + 3) AS p FROM t WHERE k = 1", &["1|1995-02-05"]),
        // The output type is DATE, DuckDB's.
        (
            "SELECT arrow_typeof(d + 5) AS ty FROM t WHERE k = 1",
            &["Date32"],
        ),
    ];
    for (sql, expected) in cases {
        assert_eq!(rows(&ctx, sql), expected, "{sql}");
    }
}

/// DuckDB's finite DATE range is the days ±2147483646: `DATE '5881580-07-05' + 5` is
/// 5881580-07-10, `+ 6` fails with "Date out of range", as does a shift of DuckDB's infinity
/// (DuckDB keeps it; GQE fails loudly, KNOWN-GQE-LIMITS). NULLs pass.
#[test]
fn date_plus_integer_checks_duckdbs_range() {
    let ctx = context();
    let day = |sql: &str| {
        let batches = batches(&ctx, sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
        let column = batches[0].column(0);
        let dates = column.as_any().downcast_ref::<Date32Array>().unwrap();
        (!dates.is_null(0)).then(|| dates.value(0))
    };
    assert_eq!(day("SELECT d + 5 AS p FROM e WHERE k = 1"), Some(LAST_DAY));
    assert_eq!(day("SELECT d - 5 AS p FROM e WHERE k = 2"), Some(-LAST_DAY));
    assert_eq!(day("SELECT d + 106751 AS p FROM e WHERE k = 4"), None);
    for sql in [
        "SELECT d + 6 AS p FROM e WHERE k = 1",
        "SELECT d - 6 AS p FROM e WHERE k = 2",
        "SELECT d + 0 AS p FROM e WHERE k = 3",
        "SELECT d - 1 AS p FROM e WHERE k = 3",
    ] {
        match batches(&ctx, sql) {
            Ok(batches) => panic!("{sql} ran: {batches:?}"),
            Err(error) => assert!(error.to_string().contains("Date out of range"), "{sql}: {error}"),
        }
    }
}

#[test]
fn other_date_arithmetic_over_a_column_is_refused() {
    let ctx = context();
    let interval = "DuckDB's DATE ± INTERVAL is a TIMESTAMP";
    let column = "a day count that is not a constant";
    let bigint = "DuckDB adds only an INTEGER number of days to a DATE";
    let range = "at most 106751 days";
    let written = "it accepts only a written integer count of each unit";
    let sub_day = "unless the interval is a whole number of days or months";
    let internal = "GQE plans gqe_date_add_days only for DATE ± INTEGER";
    for (sql, reason) in [
        ("SELECT k, d + INTERVAL '5 days' AS p FROM t", interval),
        ("SELECT k FROM t WHERE d + INTERVAL '5 days' > DATE '1996-03-01'", interval),
        ("SELECT k FROM t WHERE INTERVAL '5' DAY + d > DATE '1996-03-01'", interval),
        ("SELECT k, d - INTERVAL '1' MONTH AS p FROM t", interval),
        ("SELECT k, d + INTERVAL '1 month' AS p FROM t", interval),
        (
            "SELECT a.k FROM t a JOIN t b ON a.g = b.g AND b.d > a.d + INTERVAL '360 days'",
            interval,
        ),
        ("SELECT k, d + g AS p FROM t", column),
        ("SELECT k FROM t WHERE d - (g + 1) > DATE '1996-03-01'", column),
        ("SELECT k, d + CAST(5 AS BIGINT) AS p FROM t", bigint),
        ("SELECT k, d + 5::BIGINT AS p FROM t", bigint),
        ("SELECT k, d + 106752 AS p FROM t", range),
        ("SELECT k, d - 106752 AS p FROM t", range),
        ("SELECT k FROM t WHERE d + (-106752) > DATE '1996-03-01'", range),
        ("SELECT k, d + 2147483647 AS p FROM t", range),
        ("SELECT k, d + INTERVAL '0.5' MONTH AS p FROM t", written),
        ("SELECT k, d + INTERVAL '36 hours' AS p FROM t", sub_day),
        ("SELECT k, gqe_date_add_days(d, 5) AS p FROM t", internal),
        ("SELECT k, \"gqe_date_add_days\"(d, 5) AS p FROM t", internal),
    ] {
        let error = refusal(&ctx, sql);
        assert!(error.contains(reason), "{sql}: refused for another reason:\n{error}");
    }
}

/// Constant DATE arithmetic is folded as before (G-CF), and a TIMESTAMP ± INTERVAL is not lowered.
#[test]
fn constants_and_timestamps_keep_their_plans() {
    let ctx = context();
    for sql in [
        "SELECT k FROM t WHERE d = DATE '1900-01-01' + 36525",
        "SELECT k FROM t WHERE d BETWEEN CAST('2001-03-14' AS DATE) - INTERVAL '30' DAYS AND \
         CAST('2001-03-14' AS DATE) + INTERVAL '30' DAYS",
        "SELECT k FROM t WHERE d < '2010-06-08 00:00:00'::DATE + INTERVAL '200 days'",
        "SELECT k FROM t WHERE d > DATE '2000-01-31' + 5",
    ] {
        let plan = runtime()
            .block_on(async { plan_sql(&ctx, sql).await.and_then(gqe_plan) })
            .unwrap_or_else(|e| panic!("{sql}: {e}"));
        let text = plan.display_indent().to_string();
        assert!(!text.contains(ADD_DAYS) && !text.contains("Interval"), "{sql}\n{text}");
    }
    // A TIMESTAMP ± INTERVAL keeps F26's plan: it needs the loaded data's bounds of an L2 column,
    // which `timestamps::tests::date_plus_integer_plans_beside_timestamp_columns` provides (Codex
    // review-f33-r1: this table has none, so its planning must fail for that reason, not pass).
    let sql = "SELECT k FROM u WHERE ts + INTERVAL '1 day' > TIMESTAMP '2000-01-01 00:00:00'";
    let error = refusal(&ctx, sql);
    assert!(error.contains("stays in range"), "{sql}: refused for another reason:\n{error}");
}

/// Codex review-f33-r1: DuckDB has no DATE + BIGINT ("Binder Error: No function matches ...
/// '+(DATE, BIGINT)'"), also for a BIGINT cast of an INTEGER or SMALLINT. DataFusion's coercion
/// widens every count to BIGINT, so the written type decides. INTEGER, SMALLINT and TINYINT counts
/// and a BIGINT elsewhere in the statement keep their plans (DuckDB 1.5.6's rows).
#[test]
fn bigint_counts_are_refused_behind_narrower_casts() {
    let ctx = context();
    let bigint = "DuckDB adds only an INTEGER number of days to a DATE";
    for sql in [
        "SELECT k, d + 5::INTEGER::BIGINT AS p FROM t",
        "SELECT k, d + 5::SMALLINT::BIGINT AS p FROM t",
        "SELECT k, d + CAST(CAST(5 AS INTEGER) AS BIGINT) AS p FROM t",
        "SELECT k, 5::INTEGER::BIGINT + d AS p FROM t",
        "SELECT k, d - 5::SMALLINT::BIGINT AS p FROM t",
        "SELECT k, d + (5::INTEGER::BIGINT + 1) AS p FROM t",
        "SELECT k, d + (5::INTEGER + 1::BIGINT) AS p FROM t",
        "SELECT k, d + 5::INTEGER::INT8 AS p FROM t",
        "SELECT a.k AS ak, b.k AS bk FROM t a JOIN t b ON a.g = b.g \
         AND b.d > a.d + 360::INTEGER::BIGINT",
        "SELECT k FROM t WHERE d > DATE '1999-01-01' + 5::INTEGER::BIGINT",
    ] {
        let error = refusal(&ctx, sql);
        assert!(error.contains(bigint), "{sql}: refused for another reason:\n{error}");
    }
    let cases: [(&str, &[&str]); 3] = [
        (
            "SELECT k, d + 5::INTEGER AS p, d + 5::SMALLINT AS q, d + 5::TINYINT AS r, \
             d - (5::INTEGER + 1) AS s, 5::SMALLINT + d AS u FROM t WHERE k = 1",
            &["1|1995-02-05|1995-02-05|1995-02-05|1995-01-25|1995-02-05"],
        ),
        (
            "SELECT a.k AS ak, b.k AS bk FROM t a JOIN t b ON a.g = b.g \
             AND b.d > a.d + 360::INTEGER ORDER BY ak, bk",
            &["1|2", "1|5", "2|5", "4|1", "4|2", "4|5"],
        ),
        ("SELECT k, CAST(5 AS BIGINT) AS big, d + 5 AS p FROM t WHERE k = 1", &["1|5|1995-02-05"]),
    ];
    for (sql, expected) in cases {
        assert_eq!(rows(&ctx, sql), expected, "{sql}");
    }
}

/// Codex review-f33-r1: DuckDB's DATE ± INTERVAL is a TIMESTAMP, so a CASE, COALESCE, GREATEST,
/// LEAST or UNION that merges a DATE ± INTEGER days with it is a TIMESTAMP in DuckDB; DataFusion
/// folds the constant to a DATE and the merged value stays a DATE. Such merges are refused before
/// the folding. Comparisons with DATE ± INTERVAL (DuckDB compares the TIMESTAMP at midnight), a
/// merge with DATE ± INTEGER (a DATE in DuckDB too) keep their plans (DuckDB 1.5.6's rows). NULLIF
/// (DuckDB's type is its first argument's) is no merge; its plans need the load manifest (guard).
#[test]
fn merges_with_a_timestamp_in_duckdb_are_refused() {
    let ctx = context();
    // F33 r2 (Codex review-f33-r2): refused by the local rule on constant DATE ± INTERVAL.
    let merged = "DuckDB 1.5.6 types DATE ± INTERVAL as TIMESTAMP";
    for sql in [
        "SELECT k, CASE WHEN k = 1 THEN d + 5 ELSE DATE '1999-01-01' + INTERVAL '1 day' END AS x \
         FROM t",
        "SELECT k, CASE WHEN k = 1 THEN DATE '1999-01-01' - INTERVAL '1' DAY ELSE d - 5 END AS x \
         FROM t",
        "SELECT k, COALESCE(d + 5, DATE '1999-01-01' + INTERVAL '1 day') AS x FROM t",
        "SELECT k, COALESCE(CASE WHEN k = 1 THEN d + 5 END, DATE '1999-01-01' - INTERVAL '1 day') \
         AS x FROM t",
        "SELECT k, GREATEST(d + 5, DATE '1999-01-01' + INTERVAL '1 day') AS x FROM t",
        "SELECT k, LEAST(d + 5, CASE WHEN k = 1 THEN DATE '1999-01-01' + INTERVAL '1 day' END) AS x \
         FROM t",
        "SELECT d + 5 AS x FROM t UNION ALL SELECT DATE '1999-01-01' + INTERVAL '1 day' AS x",
        "SELECT DATE '1999-01-01' + INTERVAL '1 day' AS x UNION ALL SELECT d + 5 AS x FROM t",
        "SELECT k FROM t WHERE CASE WHEN k = 1 THEN d + 5 ELSE DATE '1999-01-01' + INTERVAL '1 day' \
         END > DATE '1996-01-01'",
    ] {
        let error = refusal(&ctx, sql);
        assert!(error.contains(merged), "{sql}: refused for another reason:\n{error}");
    }
    let cases: [(&str, &[&str]); 5] = [
        ("SELECT k FROM t WHERE d + 5 > DATE '1996-01-01' + INTERVAL '1 day' ORDER BY k", &["2", "5"]),
        (
            "SELECT k FROM t WHERE d + 5 IN (DATE '1995-02-04' + INTERVAL '1 day', \
             DATE '1970-01-02') ORDER BY k",
            &["1", "4"],
        ),
        (
            "SELECT k FROM t WHERE d + 5 BETWEEN DATE '1995-01-01' + INTERVAL '1 day' AND \
             DATE '1997-01-01' - INTERVAL '1 day' ORDER BY k",
            &["1", "2"],
        ),
        (
            "SELECT k FROM t WHERE CASE WHEN k = 1 THEN d + 5 ELSE d END > \
             DATE '1996-01-01' + INTERVAL '1 day' ORDER BY k",
            &["2", "5"],
        ),
        (
            "SELECT k, CASE WHEN k = 1 THEN d + 5 ELSE DATE '1999-01-01' + 1 END AS x FROM t \
             ORDER BY k",
            &["1|1995-02-05", "2|1999-01-02", "3|1999-01-02", "4|1999-01-02", "5|1999-01-02"],
        ),
    ];
    for (sql, expected) in cases {
        assert_eq!(rows(&ctx, sql), expected, "{sql}");
    }
}

/// F33 r2 (Codex review-f33-r2, both majors): a merge's type is lost through casts, aggregates,
/// GROUP BY, CTE projections and UNION, so a constant DATE ± INTERVAL (DuckDB 1.5.6: a TIMESTAMP;
/// DataFusion folds it to a DATE) is admitted only as a direct operand (under a cast) of a
/// comparison, BETWEEN or IN list, where DuckDB compares the TIMESTAMP at midnight alike.
/// Everywhere else it is refused on the analyzed plan, before the folding: in particular beneath
/// the DATE operand of a day shift (`COALESCE(d, DATE + INTERVAL) + 5`, which DuckDB rejects as
/// +(TIMESTAMP, INTEGER_LITERAL)). An explicit CAST to DATE is refused too (fail closed).
#[test]
fn date_interval_constants_only_in_comparisons() {
    let ctx = context();
    let typed = "DuckDB 1.5.6 types DATE ± INTERVAL as TIMESTAMP";
    for sql in [
        // Major 1: through MAX, a CAST to DATE in a CASE, GROUP BY, a CTE and UNION ALL.
        "SELECT COALESCE(MAX(d + 5), DATE '1999-01-01' + INTERVAL '1 day') AS p FROM t",
        "SELECT CASE WHEN k = 1 THEN CAST(d + 5 AS DATE) ELSE DATE '1999-01-01' + INTERVAL '1 day' \
         END AS p FROM t",
        "SELECT COALESCE(m, DATE '1999-01-01' + INTERVAL '1 day') AS p FROM (SELECT g, MAX(d + 5) \
         AS m FROM t GROUP BY g) AS s",
        "SELECT x, count(*) AS c FROM (SELECT DATE '1999-01-01' + INTERVAL '1 day' AS x FROM t) AS s \
         GROUP BY x",
        "WITH c AS (SELECT DATE '1999-01-01' + INTERVAL '1 day' AS x) SELECT d + 5 AS x FROM t \
         UNION ALL SELECT x FROM c",
        "WITH c AS (SELECT CAST(d + 5 AS DATE) AS x FROM t) SELECT x FROM c UNION ALL \
         SELECT DATE '1999-01-01' - INTERVAL '1 day' AS x",
        // Major 2: beneath the DATE operand of the shift (query_87's residual too).
        "SELECT k, COALESCE(d, DATE '1999-01-01' + INTERVAL '1 day') + 5 AS p FROM t",
        "SELECT a.k AS ak FROM t a JOIN t b ON a.g = b.g AND \
         b.d > COALESCE(a.d, DATE '1999-01-01' + INTERVAL '1 day') + 5",
        "SELECT k, CASE WHEN k = 1 THEN d ELSE DATE '1999-01-01' + INTERVAL '1 day' END - 5 AS p \
         FROM t",
        // Plain outputs, inside other expressions, and an explicit CAST to DATE (fail closed).
        "SELECT DATE '1999-01-01' + INTERVAL '1 day' AS x",
        "SELECT k, DATE '1999-01-01' + INTERVAL '1 day' AS x FROM t",
        "SELECT k FROM t ORDER BY DATE '1999-01-01' + INTERVAL '1 day', k",
        "SELECT k FROM t WHERE COALESCE(d, DATE '1999-01-01' + INTERVAL '1 day') > DATE '1996-01-01'",
        "SELECT k, CAST(DATE '1999-01-01' + INTERVAL '1 day' AS DATE) AS x FROM t",
    ] {
        let error = refusal(&ctx, sql);
        assert!(error.contains(typed), "{sql}: refused for another reason:\n{error}");
    }
    // Direct comparison operands (=, <>, <, <=, >, >=, BETWEEN, IN, NOT), also of a shift and
    // through a coercion cast, keep their plans; DuckDB 1.5.6's rows.
    let cases: [(&str, &[&str]); 5] = [
        (
            "SELECT k FROM t WHERE d + 5 >= DATE '1996-03-02' - INTERVAL '1 day' ORDER BY k",
            &["2", "5"],
        ),
        (
            "SELECT k FROM t WHERE d + 5 <> DATE '1995-02-04' + INTERVAL '1 day' AND \
             d + 5 <= DATE '1996-03-02' + INTERVAL '1 day' ORDER BY k",
            &["2", "4"],
        ),
        (
            "SELECT k FROM t WHERE d + 5 NOT BETWEEN DATE '1995-01-01' + INTERVAL '1 day' AND \
             DATE '1997-01-01' - INTERVAL '1 day' ORDER BY k",
            &["4", "5"],
        ),
        (
            "SELECT k FROM t WHERE d + 5 NOT IN (DATE '1995-02-04' + INTERVAL '1 day') ORDER BY k",
            &["2", "4", "5"],
        ),
        (
            "SELECT k FROM t WHERE d + 5 = DATE '1995-02-04' + INTERVAL '1 day' ORDER BY k",
            &["1"],
        ),
    ];
    for (sql, expected) in cases {
        assert_eq!(rows(&ctx, sql), expected, "{sql}");
    }
}

/// F33 r3b (Codex review-f33-r3, decided by the coordinator): a constant DATE ± INTERVAL is
/// admitted only in its narrowest form, a DATE literal (or a string literal cast to DATE) ± one
/// interval literal of whole units, with nothing around or inside it but a comparison; every other
/// operand of that comparison (BETWEEN bound, IN probe and item) must be a DATE or TIMESTAMP value
/// that is no string (DuckDB compares a string with the TIMESTAMP as a TIMESTAMP, DataFusion with
/// the folded DATE as a DATE), or a string literal of a plain date. Codex's reproducers: query_32's
/// bound with `- 1 + INTERVAL '7' DAYS` (DuckDB rejects -(TIMESTAMP, INTEGER_LITERAL)) and
/// query_87's `d + 5 IN (cutoff, DATE - INTERVAL)` with a projected string at noon (DuckDB: no
/// match; DataFusion: the DATE matches) and at midnight. One positive control per corpus
/// spelling (Prod-DS BETWEEN with two constants, with a string bound and with a CAST bound, SNB's
/// TIMESTAMP column against `'...'::DATE + INTERVAL`), DuckDB 1.5.6's rows.
#[test]
fn date_interval_constants_need_the_narrow_form_and_date_operands() {
    let ctx = context();
    let typed = "DuckDB 1.5.6 types DATE ± INTERVAL as TIMESTAMP";
    for sql in [
        // Codex r3 major 2 (query_32's upper bound) and other non-narrow forms.
        "SELECT k FROM t WHERE d BETWEEN CAST('2000-04-01' AS DATE) AND CAST('2000-04-01' AS DATE) \
         + INTERVAL '30' DAYS - 1 + INTERVAL '7' DAYS",
        "SELECT k FROM t WHERE d < DATE '1999-01-01' + INTERVAL '1 day' + INTERVAL '2 days'",
        "SELECT k FROM t WHERE d < (DATE '1999-01-01' + 1) + INTERVAL '1 day'",
        "SELECT k FROM t WHERE d < INTERVAL '1 day' + DATE '1999-01-01'",
        // Codex r3 major 1 (query_87's IN list): a projected string at noon and at midnight, a
        // string literal with a time, a NULL item.
        "SELECT k FROM (SELECT *, '1995-02-05 12:00:00' AS cutoff FROM t) s WHERE d + 5 IN \
         (cutoff, DATE '1995-02-07' - INTERVAL '1 day')",
        "SELECT k FROM (SELECT *, '1995-02-05 00:00:00' AS cutoff FROM t) s WHERE d + 5 IN \
         (cutoff, DATE '1995-02-07' - INTERVAL '1 day')",
        "SELECT k FROM t WHERE d + 5 IN (NULL, DATE '1995-02-07' - INTERVAL '1 day')",
        "SELECT k FROM (SELECT *, '1995-02-05 12:00:00' AS cutoff FROM t) s WHERE cutoff < \
         DATE '1995-02-07' - INTERVAL '1 day'",
        "SELECT k FROM (SELECT *, '1995-02-05' AS lo FROM t) s WHERE d BETWEEN lo AND \
         DATE '1995-02-07' - INTERVAL '1 day'",
    ] {
        let error = refusal(&ctx, sql);
        assert!(error.contains(typed), "{sql}: refused for another reason:\n{error}");
    }
    // A string literal with a time of day: G-CF's constant grammar refuses its cast to DATE first.
    let sql = "SELECT k FROM t WHERE d + 5 IN ('1995-02-05 12:00:00', DATE '1995-02-07' - \
               INTERVAL '1 day')";
    let error = refusal(&ctx, sql);
    assert!(
        error.contains(typed) || error.contains("outside the reviewed grammar of constant"),
        "{sql}: planned or refused for another reason:\n{error}"
    );
    // The corpus spellings (Prod-DS query_14/86, query_17/25/43/44, query_6/31/32/64/65/67/78/98).
    let cases: [(&str, &[&str]); 2] = [
        (
            "SELECT k FROM t WHERE d + 5 BETWEEN (CAST('1995-03-01' AS DATE) - INTERVAL '30' DAYS) \
             AND (CAST('1996-03-01' AS DATE) + INTERVAL '30' DAYS) ORDER BY k",
            &["1", "2"],
        ),
        (
            "SELECT k FROM t WHERE d + 5 BETWEEN '1995-2-05' AND (CAST('1995-2-05' AS DATE) + \
             INTERVAL '60 days') ORDER BY k",
            &["1"],
        ),
    ];
    for (sql, expected) in cases {
        assert_eq!(rows(&ctx, sql), expected, "{sql}");
    }
    // SNB bi-2a/bi-2b: a TIMESTAMP column against '...'::DATE + INTERVAL (DuckDB and DataFusion
    // both compare in TIMESTAMP at midnight), also in a CASE condition; Prod-DS query_6's CAST
    // bound with d.
    for sql in [
        "SELECT k FROM u WHERE ts >= '2010-06-08 00:00:00'::DATE AND ts < '2010-06-08 00:00:00'::DATE \
         + INTERVAL '200 days'",
        "SELECT count(CASE WHEN ts < '2010-06-08 00:00:00'::DATE + INTERVAL '100 days' THEN k ELSE \
         NULL END) AS c FROM u",
        "SELECT k FROM t WHERE d BETWEEN CAST('2001-08-03' AS DATE) AND (CAST('2001-08-03' AS DATE) \
         + INTERVAL '30 days')",
    ] {
        // They plan (the constant folded; an output name may keep the written text).
        runtime()
            .block_on(async { plan_sql(&ctx, sql).await.and_then(gqe_plan) })
            .unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
}
