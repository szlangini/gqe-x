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

//! G-CF (experiment/design/G-CF-CONSTANT-FOLDING.md): DataFusion's optimizer folds column-free
//! expressions with DataFusion's semantics before GQE sees the plan. Before G-CF, gqe-cli sent
//! GQE `x > 0` for `x > 1/10` (DuckDB 1.5.6: 0.1), `x > -11` for `x > 10 ^ (-1)` (0.1),
//! `i > 0` for `i > CAST(150/100.0 AS INTEGER) - 1` (1), `d < 2000-01-02` for
//! `d < DATE '2000-01-01' + INTERVAL '36 hours'` (a TIMESTAMP 2000-01-02 12:00) and
//! `i > -9223372036854775808` for `i > 9223372036854775807 + 1` (an overflow error). Each such
//! form is refused, in the batch client's session (`0.1` a DOUBLE) and in gqe-cli's own client
//! session (`0.1` a DECIMAL); the constants that both engines evaluate alike (the forms of the
//! campaign's queries) still plan.

use std::sync::Arc;

use datafusion::arrow::datatypes::{DataType, Field, Schema, TimeUnit};
use datafusion::datasource::MemTable;
use datafusion::prelude::{SessionConfig, SessionContext};
use gqe_cli::functions::register_gqe_functions;
use gqe_cli::validate::{gqe_plan, plan_sql};

/// An empty table `u(i INT, b BIGINT, x DOUBLE, m DECIMAL(7,2), dt DATE, ts TIMESTAMP, s VARCHAR)`,
/// in the batch client's session or (`decimal`) gqe-cli's client session.
fn context(decimal: bool) -> SessionContext {
    let schema = Arc::new(Schema::new(vec![
        Field::new("i", DataType::Int32, true),
        Field::new("b", DataType::Int64, true),
        Field::new("x", DataType::Float64, true),
        Field::new("m", DataType::Decimal128(7, 2), true),
        Field::new("dt", DataType::Date32, true),
        Field::new("ts", DataType::Timestamp(TimeUnit::Microsecond, None), true),
        Field::new("s", DataType::Utf8, true),
    ]));
    let ctx = match decimal {
        false => SessionContext::new(),
        true => SessionContext::new_with_config(
            SessionConfig::new().set_bool("datafusion.sql_parser.parse_float_as_decimal", true),
        ),
    };
    register_gqe_functions(&ctx);
    ctx.register_table(
        "u",
        Arc::new(MemTable::try_new(schema, vec![vec![]]).unwrap()),
    )
    .unwrap();
    ctx
}

async fn outcome(sql: &str, decimal: bool) -> Result<String, String> {
    let ctx = context(decimal);
    plan_sql(&ctx, sql)
        .await
        .and_then(gqe_plan)
        .map(|plan| plan.display_indent().to_string())
        .map_err(|error| error.to_string())
}

/// Each statement must fail at planning with `reason` in its message, in the listed sessions.
async fn assert_refused(cases: &[(&str, &str)], sessions: &[bool]) {
    for &decimal in sessions {
        for (sql, reason) in cases {
            match outcome(sql, decimal).await {
                Ok(plan) => panic!("planned (decimal literals: {decimal}): {sql}\n{plan}"),
                Err(error) => assert!(
                    error.contains(reason),
                    "refused for another reason (decimal literals: {decimal}): {sql}\n{error}"
                ),
            }
        }
    }
}

const BOTH: &[bool] = &[false, true];
const BATCH: &[bool] = &[false];

/// F27c (crate::division): DuckDB's `/` of two integers is a DOUBLE division, planned as
/// `CAST(l AS DOUBLE) / CAST(r AS DOUBLE)`; a constant one folds to DuckDB's DOUBLE (1/10 is 0.1,
/// 2 * 3 / 4 is 1.5, 7/2 is 3.5). Each `expected` text is in the plan.
#[tokio::test]
async fn integer_divisions_are_double_divisions() {
    let cases = [
        ("SELECT i FROM u WHERE x > 1/10", "u.x > Float64(0.1)"),
        ("SELECT i, 1/10 AS r FROM u", "Float64(0.1) AS r"),
        ("SELECT i, 2 * 3 / 4 AS r FROM u", "Float64(1.5) AS r"),
        ("SELECT i / 2 AS h FROM u", "CAST(u.i AS Float64) / Float64(2) AS h"),
        (
            "WITH c AS (SELECT i / 2 AS h FROM u) SELECT h FROM c",
            "CAST(u.i AS Float64) / Float64(2) AS h",
        ),
        (
            "SELECT i FROM u WHERE x > (SELECT max(x) FROM u WHERE i > 7/2)",
            "CAST(u.i AS Float64) > Float64(3.5)",
        ),
        (
            "SELECT a.i FROM u a JOIN u b ON a.i = b.i AND a.x > b.i / 2",
            "a.x > CAST(b.i AS Float64) / Float64(2)",
        ),
        (
            "SELECT i, sum(x) FROM u GROUP BY i HAVING sum(x) > 1/10",
            "sum(u.x) > Float64(0.1)",
        ),
        (
            "SELECT i, sum(x) OVER (PARTITION BY i / 2) AS w FROM u",
            "PARTITION BY [CAST(u.i AS Float64) / Float64(2)]",
        ),
    ];
    for &decimal in BOTH {
        for (sql, expected) in cases {
            match outcome(sql, decimal).await {
                Ok(plan) => assert!(
                    plan.contains(expected),
                    "(decimal literals: {decimal}) {sql}: no {expected} in\n{plan}"
                ),
                Err(error) => panic!("refused (decimal literals: {decimal}): {sql}\n{error}"),
            }
        }
    }
}

/// F27c: a division by anything but a positive integer literal stays refused (G-CF R1): it may
/// give NaN, an infinity or -0.0, which DuckDB compares and orders unlike the GPU. Constant
/// quotients outside the reviewed constant shapes stay refused for their own reasons.
#[tokio::test]
async fn other_integer_divisions_are_refused() {
    let reason = "integer division";
    assert_refused(
        &[
            ("SELECT b / i AS h FROM u", reason),
            ("SELECT i FROM u WHERE x > 1/0", reason),
            ("SELECT i, 0/0 AS r FROM u", reason),
            ("SELECT i / -2 AS h FROM u", reason),
            // The quotient is DuckDB's, but a comparison with a computed DOUBLE constant stays
            // refused (gqe_reject_unsupported_modifiers).
            // A cast of the DOUBLE quotient is outside G-CF's grammar of constants.
            (
                "SELECT CAST(1/2 AS DOUBLE) AS h FROM u",
                "outside the reviewed grammar of constant expressions",
            ),
            (
                "SELECT i FROM u WHERE x < 2 * 3 / 4",
                "a comparison with the constant Float64 expression",
            ),
        ],
        BOTH,
    )
    .await;
}

#[tokio::test]
async fn bitwise_xor_and_shifts_are_refused() {
    let reason = "bitwise operator";
    assert_refused(
        &[
            ("SELECT i FROM u WHERE x > 10 ^ (-1)", reason),
            ("SELECT 2 ^ 3 AS p FROM u", reason),
            ("SELECT i ^ 2 AS p FROM u", reason),
            ("SELECT i << 2 AS p FROM u", reason),
            ("SELECT i >> 1 AS p FROM u", reason),
        ],
        BOTH,
    )
    .await;
}

#[tokio::test]
async fn rounding_casts_to_integers_are_refused() {
    let reason = "DuckDB rounds to an integer";
    // 100.0 is a DOUBLE in the batch session; in the DECIMAL session the written-cast rule
    // refuses the same statement first.
    assert_refused(
        &[(
            "SELECT i FROM u WHERE i > CAST(150/100.0 AS INTEGER) - 1",
            reason,
        )],
        BATCH,
    )
    .await;
    assert_refused(
        &[
            ("SELECT CAST(x AS INTEGER) AS k FROM u", reason),
            ("SELECT TRY_CAST(x AS BIGINT) AS k FROM u", reason),
            ("SELECT CAST(x / 50.0 AS INT) AS segment FROM u", reason),
            (
                "SELECT CAST(CAST(x AS DOUBLE) / CAST(50 AS DOUBLE) AS INT) AS segment FROM u",
                reason,
            ),
        ],
        BOTH,
    )
    .await;
}

#[tokio::test]
async fn overflowing_constant_integers_are_refused() {
    let reason = "overflows";
    assert_refused(
        &[
            ("SELECT i FROM u WHERE b > 9223372036854775807 + 1", reason),
            ("SELECT i FROM u WHERE b > 2147483647 + 1", reason),
            ("SELECT 100000 * 100000 AS p FROM u", reason),
            (
                "SELECT i FROM u WHERE b > CAST(2147483647 AS INTEGER) + 1",
                reason,
            ),
            ("SELECT i FROM u WHERE b < -2147483647 - 2", reason),
        ],
        BOTH,
    )
    .await;
}

#[tokio::test]
async fn sub_day_date_arithmetic_is_refused() {
    assert_refused(
        &[
            (
                "SELECT i FROM u WHERE dt < DATE '2000-01-01' + INTERVAL '36 hours'",
                "time of day",
            ),
            (
                "SELECT i FROM u WHERE dt < dt + INTERVAL '36 hours'",
                "time of day",
            ),
            (
                "SELECT i FROM u WHERE dt > DATE '2000-01-01' - INTERVAL '1 second'",
                "time of day",
            ),
            (
                "SELECT i FROM u WHERE dt < CAST('2000-01-01' AS DATE) + '15 hour'::INTERVAL",
                "time of day",
            ),
            // F43e: DATE - DATE is DuckDB's BIGINT number of days now (gqe_date_diff_days,
            // tests/date_diff.rs), no longer refused.
        ],
        BOTH,
    )
    .await;
}

#[tokio::test]
async fn unaligned_string_literal_casts_are_refused() {
    let reason = "spellings that DuckDB and DataFusion read alike";
    assert_refused(
        &[
            (
                "SELECT i FROM u WHERE dt = CAST('2000-01-01 12:00:00' AS DATE)",
                reason,
            ),
            (
                "SELECT i FROM u WHERE dt = CAST('20000101' AS DATE)",
                reason,
            ),
            (
                "SELECT CAST('2000-01-01 00:00:00.1234567' AS TIMESTAMP) AS t FROM u",
                reason,
            ),
            ("SELECT i FROM u WHERE i = CAST('+0x1F' AS INTEGER)", reason),
            ("SELECT i FROM u WHERE x = CAST('1e3' AS DOUBLE)", reason),
            ("SELECT CAST(' 12' AS BIGINT) AS k FROM u", reason),
        ],
        BOTH,
    )
    .await;
}

#[tokio::test]
async fn fractional_double_constant_arithmetic_is_refused() {
    let reason = "fractional DOUBLE literal";
    assert_refused(
        &[
            ("SELECT 0.1 + 0.2 AS t FROM u", reason),
            ("SELECT x * (0.1 * 3) AS t FROM u", reason),
            ("SELECT 1 - 0.9 AS d FROM u", reason),
        ],
        BATCH,
    )
    .await;
}

/// The constants of the campaign's queries (G-CF §3), which DuckDB 1.5.6 and DataFusion evaluate
/// alike, and controls next to each refused form.
#[tokio::test]
async fn aligned_constants_still_plan() {
    // A DOUBLE threshold (the batch session; gqe-cli's own session reads 0.1 as a DECIMAL,
    // which an existing rule refuses to compare with a DOUBLE).
    if let Err(error) = outcome("SELECT i FROM u WHERE x > 0.1", false).await {
        panic!("refused: SELECT i FROM u WHERE x > 0.1\n{error}");
    }
    let both = [
        "SELECT i FROM u WHERE i > 1200 + 11",
        "SELECT i FROM u WHERE b < 31428 + 50000",
        "SELECT i FROM u WHERE b > 3000000000 * 4",
        "SELECT i FROM u WHERE x > CAST(7 AS DOUBLE) / 2",
        "SELECT i FROM u WHERE x > CAST(2.0 AS DOUBLE) / CAST(3.0 AS DOUBLE)",
        "SELECT CAST(x AS DOUBLE) / CAST(i AS DOUBLE) AS r FROM u",
        "SELECT i % 3 AS r, i & 3 AS a, i | 4 AS o FROM u",
        "SELECT CAST(i AS BIGINT) AS k FROM u",
        "SELECT i FROM u WHERE dt BETWEEN CAST('1999-5-01' AS DATE) AND \
         (CAST('1999-5-01' AS DATE) + INTERVAL '60 days')",
        "SELECT i FROM u WHERE dt BETWEEN '2002-2-01' AND (CAST('2002-2-01' AS DATE) + \
         INTERVAL '60 days')",
        "SELECT i FROM u WHERE dt < '2010-06-08 00:00:00'::date + INTERVAL '100 days'",
        "SELECT i FROM u WHERE dt >= CAST('2013-07-01' AS DATE) AND dt <= CAST('2013-07-31' AS DATE)",
        "SELECT a.i FROM u a JOIN u b ON a.i = b.i AND b.dt > a.dt + 5",
        "SELECT i FROM u WHERE ts >= TIMESTAMP '2022-06-18 00:00:00'",
        "SELECT i FROM u WHERE ts < TIMESTAMP '2022-07-01 12:00:00'",
        "SELECT i FROM u WHERE b = CAST('-12' AS BIGINT)",
    ];
    for &decimal in BOTH {
        for sql in both {
            if let Err(error) = outcome(sql, decimal).await {
                panic!("refused (decimal literals: {decimal}): {sql}\n{error}");
            }
        }
    }
}

/// G-CF r2 (Codex G-CF r1): a column-free expression reaches the plan only as a plain literal or
/// in the reviewed grammar of constants that DuckDB 1.5.6 and DataFusion evaluate alike. Codex's
/// counterexamples: integer arithmetic that overflows or narrows (DuckDB fits an integer literal
/// to the other operand's type), unpadded dates with a time of day and computed strings under
/// TRY_CAST, constant DECIMAL division, ROUND, ABS and `%` of fractional literals.
#[tokio::test]
async fn constants_outside_the_reviewed_grammar_are_refused() {
    let reason = "outside the reviewed grammar";
    assert_refused(
        &[
            (
                "SELECT i FROM u WHERE b > CAST('9223372036854775807' AS BIGINT) + 1",
                reason,
            ),
            ("SELECT i FROM u WHERE b > 2147483647 + ABS(-1)", reason),
            ("SELECT i FROM u WHERE b > -(-2147483647 - 1)", reason),
            ("SELECT CAST(32767 AS SMALLINT) + 1 AS k FROM u", reason),
            (
                "SELECT i FROM u WHERE dt = TRY_CAST('2000-1-2 00:00:00' AS DATE)",
                reason,
            ),
            (
                "SELECT i FROM u WHERE dt = COALESCE(TRY_CAST('2000-1-2 00:00:00' AS DATE), \
                 DATE '2000-01-01')",
                reason,
            ),
            (
                "SELECT i FROM u WHERE dt = CAST('2000-01-02T00:00:00' AS DATE)",
                reason,
            ),
            ("SELECT i FROM u WHERE i = TRY_CAST(TRIM('1999.5') AS INTEGER)", reason),
            (
                "SELECT CAST(CAST(1 AS DECIMAL(7,2)) / 6 AS DOUBLE) AS ratio FROM u",
                reason,
            ),
            ("SELECT ROUND(1.005, 2) AS r FROM u", reason),
            ("SELECT ROUND(ABS(1.15) - ABS(1.00), 1) AS r FROM u", reason),
            ("SELECT 0.3 % 0.1 AS r FROM u", reason),
            ("SELECT i FROM u WHERE b > 7 % 2", reason),
        ],
        BOTH,
    )
    .await;
    // gqe-cli's own session reads 1.0 and 7.0 as DECIMALs, which DataFusion divides at a fixed
    // scale (0.14285).
    assert_refused(&[("SELECT 1.0 / 7.0 AS r FROM u", reason)], &[true]).await;
}

/// F38b r2 (Codex review-f38b-r1): EXTRACT is BIGINT as in DuckDB 1.5.6, so Codex's G-CF r2
/// counterexample `2147483647::INTEGER + EXTRACT(MONTH FROM DATE '2000-01-01')` no longer overflows
/// DataFusion's Int32: it folds to DuckDB's BIGINT 2147483648 (it was refused before F38b r2).
#[tokio::test]
async fn bigint_extract_folds_to_duckdb_sum() {
    let sql =
        "SELECT i FROM u WHERE b < 2147483647::INTEGER + EXTRACT(MONTH FROM DATE '2000-01-01')";
    for &decimal in BOTH {
        let plan = outcome(sql, decimal).await.unwrap_or_else(|e| panic!("{sql}: {e}"));
        assert!(plan.contains("u.b < Int64(2147483648)"), "{sql}\n{plan}");
    }
}

/// G-CF r3 (Codex review-gcf-f32 r2): the reviewed grammar holds only the forms of the campaign's
/// constants. Codex's counterexamples: integer arithmetic that overflows DataFusion's Int32
/// although DuckDB computes it in BIGINT (2147483648 for DuckDB, Int32(-2147483648) folded; since
/// F38b r2 EXTRACT is BIGINT and the sum DuckDB's, `bigint_extract_folds_to_duckdb_sum`), a
/// character class that the two regex engines read differently ('[^0-9--0-]' keeps 30 in
/// DuckDB, DataFusion folds 3), a fractional timestamp cast to TIMESTAMP(3) or TIMESTAMP(0)
/// (DuckDB rounds to midnight, DataFusion truncates), integral DOUBLE literals in exact DECIMAL
/// arithmetic (DuckDB 1.0, DataFusion 0.0), signed zeros (`-0.0 < 0.0` is false in DuckDB), and a
/// DECIMAL addition that overflows DuckDB's DECIMAL(18). Month arithmetic and comparisons of
/// non-integers are outside too (no campaign constant has them).
#[tokio::test]
async fn codex_review_gcf_f32_r2_counterexamples_are_refused() {
    let reason = "outside the reviewed grammar";
    assert_refused(
        &[
            (
                "SELECT i FROM u WHERE b > CAST(regexp_replace(CAST(30 AS TEXT), '[^0-9--0-]', '', \
                 'g') AS BIGINT)",
                reason,
            ),
            (
                "SELECT i FROM u WHERE b > CAST(regexp_replace(CAST(30 AS TEXT), '[^0-9a-]', '', \
                 'g') AS BIGINT)",
                reason,
            ),
            (
                "SELECT i, CAST('1999-12-31 23:59:59.999999' AS TIMESTAMP(3)) AS t FROM u",
                reason,
            ),
            (
                "WITH x AS (SELECT i, CAST('1999-12-31 23:59:59.999999' AS TIMESTAMP(3)) AS cutoff \
                 FROM u) SELECT i FROM x WHERE cutoff < TIMESTAMP '2000-01-01'",
                reason,
            ),
            (
                "SELECT i, CAST('1999-12-31 23:59:59.5' AS TIMESTAMP(0)) AS t FROM u",
                reason,
            ),
            ("SELECT i FROM u WHERE -0.0::DOUBLE < 0.0::DOUBLE", reason),
            ("SELECT i FROM u WHERE -0.0::DOUBLE = 0.0::DOUBLE", reason),
            ("SELECT i FROM u WHERE CAST(1 AS DOUBLE) < CAST(2 AS DOUBLE)", reason),
            (
                "SELECT i, CAST(0.9 AS DECIMAL(18,18)) + CAST(0.9 AS DECIMAL(18,18)) AS v FROM u",
                reason,
            ),
            (
                "SELECT i, CAST(1 AS DECIMAL(7,2)) - CAST(2 AS DECIMAL(7,2)) AS v FROM u",
                reason,
            ),
            ("SELECT i FROM u WHERE dt > DATE '2000-01-31' + INTERVAL '1 month'", reason),
            ("SELECT i FROM u WHERE dt > DATE '2000-01-31' + INTERVAL 1 MONTH", reason),
        ],
        BOTH,
    )
    .await;
    // The batch session's DOUBLE literals: DuckDB's exact DECIMAL arithmetic.
    assert_refused(
        &[
            (
                "SELECT i, 100000001.0*100000001 - 100000000.0*100000002 AS v FROM u",
                reason,
            ),
            ("SELECT i, 2.0 + 1.0 AS v FROM u", reason),
        ],
        BATCH,
    )
    .await;
}

/// G-CF r2 (Codex G-CF r1): an interval count must be a written integer. DataFusion reads
/// `INTERVAL '1.5' MONTH` as one month and 15 days, DuckDB 1.5.6 as one month.
#[tokio::test]
async fn fractional_interval_counts_are_refused() {
    let reason = "written integer count";
    assert_refused(
        &[
            (
                "SELECT i FROM u WHERE dt >= DATE '2000-01-01' AND dt < DATE '2000-01-01' + \
                 INTERVAL '1.5' MONTH",
                reason,
            ),
            (
                "SELECT i FROM u WHERE dt < DATE '2000-01-01' + INTERVAL '1.5' YEAR",
                reason,
            ),
            (
                "SELECT i FROM u WHERE dt < DATE '1995-01-01' + INTERVAL '0.5' MONTH",
                reason,
            ),
            ("SELECT i FROM u WHERE dt < dt + INTERVAL '1.5 months'", reason),
            ("SELECT i FROM u WHERE dt < dt + INTERVAL '1.5' DAY", reason),
            (
                "SELECT i FROM u WHERE dt < CAST('2000-01-01' AS DATE) + '0.5 month'::INTERVAL",
                reason,
            ),
        ],
        BOTH,
    )
    .await;
}

/// DATE + INTEGER over a column: DataFusion converts n days to n * 86400 seconds and then to
/// nanoseconds, which fit 64 bits up to 106751 days; F33 (crate::date_days) sends GQE the day
/// count itself, so no 32-bit interval literal bounds it (before F33: 24855 days). The reason
/// says so (G-CF r1's R4 reason claimed a DuckDB overflow).
#[tokio::test]
async fn date_plus_integer_beyond_the_interval_literal_is_refused() {
    assert_refused(
        &[
            (
                "SELECT a.i FROM u a JOIN u b ON a.i = b.i AND b.dt > a.dt + 106752",
                "at most 106751 days",
            ),
            ("SELECT i FROM u WHERE dt - 106752 > DATE '2000-01-01'", "at most 106751 days"),
        ],
        BOTH,
    )
    .await;
}

/// The column-free expressions of the campaign's queries (G-CF §3, the minimum set of the
/// reviewed grammar) and Codex G-CF r1's false refusals plan in both sessions.
#[tokio::test]
async fn reviewed_constants_plan() {
    let both = [
        "SELECT CAST(2147483647 AS BIGINT) + 1 AS k FROM u",
        "SELECT i FROM u WHERE dt = DATE '1900-01-01' + 36525",
        "SELECT a.i FROM u a JOIN u b ON a.i = b.i AND b.dt > a.dt + 24855",
        "SELECT a.i FROM u a JOIN u b ON a.i = b.i AND b.dt > a.dt + 24856",
        "SELECT a.i FROM u a JOIN u b ON a.i = b.i AND b.dt > a.dt + 106751",
        "SELECT i FROM u WHERE dt BETWEEN CAST('2001-03-14' AS DATE) - INTERVAL '30' DAYS AND \
         CAST('2001-03-14' AS DATE) + INTERVAL '30' DAYS",
        "SELECT i FROM u WHERE dt BETWEEN '2002-02-16' AND (CAST('2002-02-16' AS DATE) + \
         INTERVAL '30 days')",
        "SELECT i FROM u WHERE dt = '2010-01-07 00:00:00'::DATE",
        "SELECT i FROM u WHERE dt < '2010-06-08 00:00:00'::DATE + INTERVAL '200 days'",
        "SELECT i FROM u WHERE b = CAST(regexp_replace(CAST(30 AS TEXT), '[^0-9-]', '', 'g') \
         AS BIGINT)",
        "SELECT i FROM u WHERE s = 'FEDEX' || ',' || 'AIRBORNE'",
        "SELECT i FROM u WHERE b < 12 * EXTRACT(YEAR FROM '2012-11-09 00:00:00'::DATE) + \
         EXTRACT(MONTH FROM '2012-11-09 00:00:00'::DATE)",
        "SELECT i FROM u WHERE b IN (2199023302404::BIGINT, 129::BIGINT)",
        "SELECT i FROM u WHERE x > 0::DOUBLE PRECISION AND x < 10::DOUBLE PRECISION",
        "SELECT i FROM u WHERE i > -1 + 2 AND b < 31428 + 50000 AND b > 1195 + 11",
        "SELECT i FROM u WHERE m > CAST(0 AS DECIMAL(7,2))",
        "SELECT i FROM u WHERE x > CAST(3.0 AS DOUBLE) / CAST(2.0 AS DOUBLE)",
        "SELECT i FROM u WHERE x > CAST(50 AS DOUBLE)",
        "SELECT i FROM u WHERE ts >= TIMESTAMP '2010-08-01 12:12:48'",
        "SELECT CAST(2147483647 AS INTEGER) + CAST(1 AS BIGINT) AS k FROM u",
    ];
    for &decimal in BOTH {
        for sql in both {
            if let Err(error) = outcome(sql, decimal).await {
                panic!("refused (decimal literals: {decimal}): {sql}\n{error}");
            }
        }
    }
    // The batch session's DOUBLE literals compared with a DECIMAL column (Prod-DS query_74,
    // query_91, TSBS high-cpu-1 with server types): DataFusion casts them to DECIMAL(30, 15), the
    // value of DuckDB's DECIMAL literal.
    for sql in [
        "SELECT i FROM u WHERE m > 100.0",
        "SELECT i FROM u WHERE m > 90.0 AND m < 0.1",
    ] {
        if let Err(error) = outcome(sql, false).await {
            panic!("refused: {sql}\n{error}");
        }
    }
}
