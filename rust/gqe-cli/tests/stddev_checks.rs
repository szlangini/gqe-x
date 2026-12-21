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

//! F43c (experiment/design/F43-HARD-SINGLES.md): STDDEV results in comparisons and sort keys,
//! Prod-DS query_5's shape (`gqe_cli::stddev_checks`).
//!
//! query_5 groups an INTEGER quantity by (warehouse, item, month), filters on the coefficient of
//! variation `CASE mean WHEN 0 THEN 0 ELSE stdev / mean END > 1`, joins two months and sorts by
//! keys that end in the coefficients. GQE's STDDEV may differ from DuckDB's in the last bits, so
//! gqe-cli checks at run time that no compared value lies within 1e-9 relative of the literal and
//! that the analytic bound on the two engines' difference, from the group's row count, mean and
//! standard deviation, stays below half that margin (`gqe_margin_check`), and that the exact sort
//! keys before a STDDEV-derived key are unique (`gqe_tie_check`); either check fails the query
//! instead of answering. A derived value may be divided only by a COUNT, or a SUM or AVG of an
//! INTEGER column, or an INTEGER group key, of the same aggregate. Every other use of a STDDEV
//! result beyond an output is refused when planning.
//!
//! The table has manifest types, planned as the batch client plans them; DataFusion executes the
//! serialized plans that GQE would receive (the checks with GQE's semantics), and the rows must be
//! DuckDB 1.5.6's at 1 and 4 threads (`$SP/f43/q5oracle/oracle.py`; equal at both).

use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, Float64Array, Int32Array, RecordBatch, StringArray};
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::common::TableReference;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::logical_expr::{Expr, ExprSchemable, LogicalPlan};
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_substrait::logical_plan::consumer::from_substrait_plan;
use datafusion_substrait::logical_plan::producer::to_substrait_plan;
use gqe_cli::validate::{gqe_plan, plan_sql};

const MARGIN_CHECK: &str = "gqe_margin_check";
const TIE_CHECK: &str = "gqe_tie_check";
const REFUSED: &str = "GQE supports STDDEV only";

/// `inv(wh, item, moy, q INTEGER, name VARCHAR, p DOUBLE, big INTEGER)`, every column in the
/// load manifest; p is q / 4 and big is 10^9 + q.
const COLUMNS: [(&str, &str); 7] = [
    ("wh", "INTEGER"),
    ("item", "INTEGER"),
    ("moy", "INTEGER"),
    ("q", "INTEGER"),
    ("name", "VARCHAR"),
    ("p", "DOUBLE"),
    ("big", "INTEGER"),
];

/// The groups (wh, item, moy) and their quantities; name is `w<wh>`. The coefficients of
/// variation (STDDEV_SAMP / AVG): (1,1,1) exactly 2, (1,1,2) 1.131, (1,2,1) 0.471, (1,2,2) 2.449,
/// (2,1,1) 1.732, (2,1,2) 3.0, (2,2,1) a zero mean, (2,2,2) NULL (one row), (3,1,1) 2.828,
/// (3,1,2) negative.
const GROUPS: [(i32, i32, i32, &[Option<i32>]); 10] = [
    (1, 1, 1, &[Some(0), Some(0), Some(0), Some(8), None]),
    (1, 1, 2, &[Some(1), Some(9)]),
    (1, 2, 1, &[Some(2), Some(4)]),
    (
        1,
        2,
        2,
        &[Some(0), Some(0), Some(0), Some(0), Some(0), Some(5)],
    ),
    (2, 1, 1, &[Some(0), Some(0), Some(10)]),
    (
        2,
        1,
        2,
        &[
            Some(0),
            Some(0),
            Some(0),
            Some(0),
            Some(0),
            Some(0),
            Some(0),
            Some(0),
            Some(7),
        ],
    ),
    (2, 2, 1, &[Some(0), Some(0)]),
    (2, 2, 2, &[Some(3)]),
    (3, 1, 1, &[Some(-2), Some(6)]),
    (3, 1, 2, &[Some(-4), Some(0), Some(1)]),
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
        "{{\"format\": \"gqe-x/load_manifest/3\", \"tables\": [{{\"gqe_name\": \"inv\", \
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
                "DOUBLE" => DataType::Float64,
                _ => DataType::Utf8,
            };
            Field::new(*name, t, true)
        })
        .collect();
    let server = Schema::new(fields);
    let schema = gqe_cli::l2::L2Types::from_manifest(&manifest())
        .unwrap()
        .server_table("inv", &server)
        .unwrap()
        .unwrap();
    Arc::new(gqe_cli::client::all_nullable(&schema))
}

thread_local! {
    /// F43c r2: plan as gqe-cli's Flight client does, which parses `0.4` as a DECIMAL literal
    /// (`datafusion.sql_parser.parse_float_as_decimal`), in this test's thread.
    static DECIMAL_LITERALS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The session configuration of this test's thread.
fn config() -> SessionConfig {
    let decimal = DECIMAL_LITERALS.with(|d| d.get()).to_string();
    SessionConfig::new().set_str("datafusion.sql_parser.parse_float_as_decimal", &decimal)
}

/// The batch client's planning context (schema only).
fn context() -> SessionContext {
    let ctx = SessionContext::new_with_config(config());
    gqe_cli::functions::register_gqe_functions(&ctx);
    gqe_cli::client::register_planning_table(&ctx, TableReference::bare("inv"), &schema(), None)
        .unwrap();
    ctx
}

/// The table with its rows.
fn data_context() -> SessionContext {
    let ctx = SessionContext::new_with_config(config());
    gqe_cli::functions::register_gqe_functions(&ctx);
    let (mut wh, mut item, mut moy, mut q, mut name) = (vec![], vec![], vec![], vec![], vec![]);
    let (mut p, mut big) = (vec![], vec![]);
    for (w, i, m, quantities) in GROUPS {
        for value in quantities {
            wh.push(Some(w));
            item.push(Some(i));
            moy.push(Some(m));
            q.push(*value);
            name.push(Some(format!("w{w}")));
            p.push(value.map(|v| f64::from(v) / 4.0));
            big.push(value.map(|v| 1_000_000_000 + v));
        }
    }
    let columns: Vec<ArrayRef> = vec![
        Arc::new(Int32Array::from(wh)),
        Arc::new(Int32Array::from(item)),
        Arc::new(Int32Array::from(moy)),
        Arc::new(Int32Array::from(q)),
        Arc::new(StringArray::from(name)),
        Arc::new(Float64Array::from(p)),
        Arc::new(Int32Array::from(big)),
    ];
    let schema = schema();
    let batch = RecordBatch::try_new(schema.clone(), columns).unwrap();
    ctx.register_table(
        "inv",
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

/// Whether two rows are equal, DOUBLE fields within the strict-pass tolerance (rel 1e-6).
fn same_row(got: &str, expected: &str) -> bool {
    let (got, expected): (Vec<&str>, Vec<&str>) =
        (got.split('|').collect(), expected.split('|').collect());
    got.len() == expected.len()
        && got
            .iter()
            .zip(&expected)
            .all(|(g, e)| match (g.parse::<f64>(), e.parse::<f64>()) {
                (Ok(g), Ok(e)) => (g - e).abs() <= 1e-9 + 1e-6 * e.abs(),
                _ => g == e,
            })
}

fn expect_rows(sql: &str, expected: &[&str]) {
    let got = execute(sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
    assert!(
        got.len() == expected.len() && got.iter().zip(expected).all(|(g, e)| same_row(g, e)),
        "{sql}\ngot:\n{}\nexpected (DuckDB 1.5.6):\n{}",
        got.join("\n"),
        expected.join("\n")
    );
}

fn expect_failure(sql: &str, text: &str) {
    match execute(sql) {
        Ok(rows) => panic!(
            "{sql}\nanswered:\n{}\nexpected a failure: {text}",
            rows.join("\n")
        ),
        Err(e) => assert!(
            e.to_string().contains(text),
            "{sql}\nfails with: {e}\nexpected: {text}"
        ),
    }
}

/// The groups whose coefficient of variation exceeds `literal`, query_5's CTEs.
fn coefficients(literal: &str) -> String {
    format!(
        "WITH s AS (SELECT wh, item, moy, stddev_samp(q) AS sd, avg(q) AS mean FROM inv GROUP BY \
         name, wh, item, moy), c AS (SELECT wh, item, moy, mean, CASE mean WHEN 0 THEN NULL ELSE \
         sd / mean END AS cov FROM s WHERE CASE mean WHEN 0 THEN 0 ELSE sd / mean END > \
         {literal}) "
    )
}

/// query_5's shape: two months joined, sorted by keys that end in the coefficients.
fn query_5_shape(literal: &str) -> String {
    coefficients(literal)
        + "SELECT a.wh, a.item, a.moy, a.mean, a.cov, b.moy AS moy2, b.mean AS mean2, b.cov AS \
           cov2 FROM c a JOIN c b ON a.item = b.item AND a.wh = b.wh WHERE a.moy = 1 AND b.moy = \
           2 ORDER BY a.wh, a.item, a.moy, a.mean, a.cov, b.moy, b.mean, b.cov"
}

#[test]
fn query_5_shape_runs_as_in_duckdb() {
    let sql = query_5_shape("1");
    let planned = plan(&context(), &sql).unwrap_or_else(|e| panic!("{e}"));
    let text = planned.display_indent().to_string();
    assert_eq!(text.matches(MARGIN_CHECK).count(), 2, "{text}");
    assert_eq!(text.matches(TIE_CHECK).count(), 1, "{text}");
    assert!(
        text.contains("PARTITION BY [a.wh, a.item, a.moy]"),
        "{text}"
    );
    expect_rows(
        &sql,
        &[
            "1|1|1|2.0|2.0|2|5.0|1.131370849898476",
            "2|1|1|3.3333333333333335|1.7320508075688772|2|0.7777777777777778|3.0",
        ],
    );
    expect_rows(
        &query_5_shape("1.5"),
        &["2|1|1|3.3333333333333335|1.7320508075688772|2|0.7777777777777778|3.0"],
    );
}

/// Group (1,1,1)'s coefficient is exactly 2: `> 2` could decide either way under a last-bit
/// difference, so the query fails (DuckDB: no rows) instead of answering. `< 2.5` and `> 1`
/// together check both literals.
#[test]
fn a_value_within_the_margin_fails_the_query() {
    expect_failure(
        &query_5_shape("2"),
        "a STDDEV-derived value is NaN or within the comparison margin of 2",
    );
    expect_failure(
        &query_5_shape("2.000000001"),
        "within the comparison margin of 2.000000001",
    );
    // Outside the margin: 2 * (1 + 2e-9) and 2 * (1 - 2e-9).
    expect_rows(&query_5_shape("2.000000004"), &[]);
    expect_rows(
        &(coefficients("1.999999996")
            + "SELECT wh, item, moy, cov FROM c WHERE moy = 1 ORDER BY wh, item, moy"),
        &["1|1|1|2.0", "3|1|1|2.8284271247461903"],
    );
    expect_rows(
        &(coefficients("1")
            + "SELECT wh, item, moy, cov FROM c WHERE cov < 2.5 AND moy = 1 ORDER BY wh, item, moy"),
        &["1|1|1|2.0", "2|1|1|1.7320508075688772"],
    );
}

/// The exact keys before a STDDEV-derived sort key must be unique in the sorted rows.
#[test]
fn ties_before_a_stddev_sort_key_fail_the_query() {
    expect_rows(
        &(coefficients("1") + "SELECT wh, item, moy, cov FROM c ORDER BY wh, item, moy, cov DESC"),
        &[
            "1|1|1|2.0",
            "1|1|2|1.131370849898476",
            "1|2|2|2.4494897427831783",
            "2|1|1|1.7320508075688772",
            "2|1|2|3.0",
            "3|1|1|2.8284271247461903",
        ],
    );
    expect_failure(
        &(coefficients("1") + "SELECT wh, item, moy, cov FROM c ORDER BY wh, cov"),
        "rows share the sort keys before a STDDEV-derived sort key",
    );
}

#[test]
fn other_uses_of_stddev_results_are_refused() {
    let c = coefficients("1");
    for sql in [
        // A sort key without exact keys before it, or after a DOUBLE key.
        c.clone() + "SELECT wh, cov FROM c ORDER BY cov, wh",
        c.clone() + "SELECT wh, mean, cov FROM c ORDER BY mean, cov",
        c.clone() + "SELECT wh, cov FROM c ORDER BY wh, cov * 2",
        // Equality, a zero literal, a column, a disjunction.
        c.clone() + "SELECT wh, cov FROM c WHERE cov = 2",
        c.clone() + "SELECT wh, cov FROM c WHERE cov > 0",
        c.clone() + "SELECT wh, cov FROM c WHERE cov > mean",
        c.clone() + "SELECT wh, cov FROM c WHERE cov > 2 OR wh = 1",
        // Computations other than CAST, a division by a value and CASE.
        c.clone() + "SELECT wh, cov * 2 AS d FROM c",
        c.clone() + "SELECT wh, cov - 1 AS d FROM c",
        c.clone() + "SELECT wh, mean / cov AS d FROM c",
        c.clone() + "SELECT wh, CASE WHEN cov > 2 THEN 1 ELSE 0 END AS d FROM c",
        // Joins, groupings, windows and set operations over a STDDEV result.
        c.clone() + "SELECT a.wh FROM c a JOIN c b ON a.cov = b.cov",
        c.clone() + "SELECT a.wh, b.cov FROM c a LEFT JOIN c b ON a.wh = b.wh AND a.moy = b.moy",
        c.clone() + "SELECT cov, count(*) AS n FROM c GROUP BY cov",
        c.clone() + "SELECT DISTINCT cov FROM c",
        c.clone() + "SELECT wh, sum(cov) OVER (PARTITION BY wh) AS s FROM c",
        c.clone() + "SELECT cov FROM c UNION SELECT cov FROM c",
    ] {
        let why = refusal(&sql);
        assert!(why.contains(REFUSED), "{sql}\n{why}");
    }
    // SQL cannot call the checks.
    let why = refusal(
        "SELECT gqe_margin_check(CAST(q AS DOUBLE), CAST(q AS BIGINT), 1.0, 1.0, 1.0, 0.5) AS x \
         FROM inv",
    );
    assert!(why.contains("only for STDDEV results"), "{why}");
    let why = refusal("SELECT gqe_tie_check(CAST(q AS BIGINT)) AS x FROM inv");
    assert!(why.contains("only for STDDEV results"), "{why}");
}

/// A STDDEV result as a plain output, also through an inner join, gets no check.
#[test]
fn outputs_get_no_checks() {
    for sql in [
        "SELECT wh, item, stddev_samp(q) AS sd FROM inv GROUP BY wh, item".to_string(),
        coefficients("1") + "SELECT c.wh, c.cov, i.q FROM c JOIN inv i ON c.wh = i.wh",
    ] {
        let planned = plan(&context(), &sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
        let text = planned.display_indent().to_string();
        assert!(!text.contains(TIE_CHECK), "{text}");
        assert_eq!(
            text.matches(MARGIN_CHECK).count(),
            usize::from(sql.contains("WITH")),
            "{text}"
        );
    }
}

/// The STDDEV source of the coefficients with its divisors: a COUNT, an INTEGER SUM and AVG, an
/// INTEGER group key, a DOUBLE SUM and a BIGINT key; `{tail}` selects from it. Group (2,2,1) is
/// left out: its zero sum and mean make NaN quotients, which fail every margin check.
fn divisors(tail: &str) -> String {
    format!(
        "WITH s AS (SELECT wh, item, moy, stddev_samp(q) AS sd, count(q) AS n, sum(q) AS t, \
         avg(q) AS mean, avg(wh) AS mean_wh, sum(p) AS tp, CAST(moy AS BIGINT) AS m FROM inv \
         WHERE item = 1 OR wh = 1 GROUP BY wh, item, moy) {tail}"
    )
}

/// A derived value may be divided by a COUNT, an INTEGER SUM or AVG or an INTEGER group key of its
/// own aggregate (exact or correctly rounded in both engines); each comparison of one is checked.
#[test]
fn admitted_divisors_are_checked() {
    let sql = divisors(
        "SELECT wh, item, moy, sd / CAST(n AS DOUBLE) AS r FROM s WHERE sd / CAST(n AS DOUBLE) > \
         0.5 AND sd / CAST(moy AS DOUBLE) > 1 AND sd / CAST(t AS DOUBLE) > 0.2 AND sd / mean < \
         2.9 ORDER BY wh, item, moy",
    );
    let planned = plan(&context(), &sql).unwrap_or_else(|e| panic!("{e}"));
    let text = planned.display_indent().to_string();
    assert_eq!(text.matches(MARGIN_CHECK).count(), 4, "{text}");
    expect_rows(
        &sql,
        &[
            "1|1|1|1.0",
            "1|1|2|2.8284271247461903",
            "1|2|1|0.7071067811865476",
            "2|1|1|1.9245008972987525",
            "3|1|1|2.8284271247461903",
        ],
    );
}

/// Any other divisor could carry its own rounding (a DOUBLE SUM, a difference of averages, an
/// aggregate of the other join side, a BIGINT key) or cancel: refused when planning.
#[test]
fn other_divisors_are_refused() {
    for sql in [
        divisors("SELECT wh, sd / tp AS r FROM s WHERE sd / tp > 1"),
        divisors("SELECT wh, sd / (mean - mean_wh) AS r FROM s WHERE sd / (mean - mean_wh) > 1"),
        divisors("SELECT wh, sd / (mean * 2) AS r FROM s WHERE sd / (mean * 2) > 1"),
        divisors("SELECT wh, sd / CAST(m AS DOUBLE) AS r FROM s WHERE sd / CAST(m AS DOUBLE) > 1"),
        divisors(
            "SELECT a.wh, a.sd / b.mean AS r FROM s a JOIN s b ON a.wh = b.wh AND a.item = b.item \
             AND a.moy = b.moy WHERE a.sd / b.mean > 1",
        ),
        divisors(
            "SELECT a.wh, a.sd / CAST(b.n AS DOUBLE) AS r FROM s a JOIN s b ON a.wh = b.wh AND \
             a.item = b.item AND a.moy = b.moy WHERE a.sd / CAST(b.n AS DOUBLE) > 1",
        ),
        divisors("SELECT wh, sd / sd AS r FROM s WHERE sd / sd > 0.5"),
    ] {
        let why = refusal(&sql);
        assert!(why.contains(REFUSED), "{sql}\n{why}");
    }
}

/// A subquery whose outer reference reads a derived value: its comparison would escape the
/// checks. The unoptimized plan keeps the subquery (the optimizer decorrelates it into a join,
/// which the check refuses as well).
#[test]
fn subqueries_reading_a_stddev_result_are_refused() {
    let sql = coefficients("1")
        + "SELECT wh, cov FROM c WHERE EXISTS (SELECT 1 FROM inv WHERE CAST(inv.q AS DOUBLE) > \
           c.cov)";
    let ctx = context();
    let unoptimized = runtime()
        .block_on(ctx.state().create_logical_plan(&sql))
        .unwrap_or_else(|e| panic!("{e}"));
    let why = gqe_cli::stddev_checks::check(&unoptimized)
        .unwrap()
        .unwrap_or_else(|| panic!("admitted: {}", unoptimized.display_indent()));
    assert!(why.contains("subquery"), "{why}");
    let why = refusal(&sql);
    assert!(why.contains(REFUSED), "{why}");
}

/// The relative error bound of [`MARGIN_CHECK`] (design note F43c r1): `(8 n kappa + 16) u +
/// 2 n^2 kappa^2 u^2`, kappa^2 = 1 + n mean^2 / ((n - 1) sd^2), u = 2^-53.
fn error_bound(n: f64, mean: f64, sd: f64) -> f64 {
    let u = f64::EPSILON / 2.0;
    let kappa2 = 1.0 + n * mean * mean / ((n - 1.0) * sd * sd);
    (8.0 * n * kappa2.sqrt() + 16.0) * u + 2.0 * n * n * kappa2 * u * u
}

/// The rows of `sql` in a plain context with the check functions (no gqe-cli planning).
fn run_functions(sql: &str) -> datafusion::common::Result<usize> {
    let ctx = SessionContext::new();
    gqe_cli::functions::register_gqe_functions(&ctx);
    runtime().block_on(async {
        let batches = ctx.sql(sql).await?.collect().await?;
        Ok(batches.iter().map(|b| b.num_rows()).sum())
    })
}

/// The margin and the error bound, each exactly at its bound: |x - c| = m |c| fails (2 + 2^-29
/// against c = 2, m = 2^-30, all exact) and 2 + 2^-28 passes; an error bound of exactly m / 2
/// passes and the next smaller m fails; a group of 2^22 rows fails, 2^22 - 1 rows pass (at a
/// margin that the bound admits).
#[test]
fn checks_at_their_bounds() {
    let check = |x: f64, n: i64, mean: f64, sd: f64, c: f64, m: f64| {
        run_functions(&format!(
            "SELECT {MARGIN_CHECK}(x, n, mean, sd, {c:?}, {m:?}) FROM (VALUES ({x:?}, \
             CAST({n} AS BIGINT), {mean:?}, {sd:?}), (NULL, CAST(NULL AS BIGINT), NULL, NULL)) \
             t(x, n, mean, sd)"
        ))
    };
    let m = 2f64.powi(-30);
    let at = 2.0 + 2f64.powi(-29);
    assert_eq!(at - 2.0, m * 2.0);
    let error = check(at, 5, 3.0, 2.0, 2.0, m).unwrap_err().to_string();
    assert!(
        error.contains("within the comparison margin of 2"),
        "{error}"
    );
    assert_eq!(check(2.0 + 2f64.powi(-28), 5, 3.0, 2.0, 2.0, m).unwrap(), 2);
    assert_eq!(check(2.0 - 2f64.powi(-28), 5, 3.0, 2.0, 2.0, m).unwrap(), 2);

    let (n, mean, sd) = (5, 1000.0, 0.5);
    let bound = error_bound(n as f64, mean, sd);
    assert!(bound > 1e-12 && bound < 1e-9, "{bound}");
    let m = 2.0 * bound;
    assert_eq!(check(10.0, n, mean, sd, 2.0, m).unwrap(), 2, "m = {m:?}");
    let below = f64::from_bits(m.to_bits() - 1);
    let error = check(10.0, n, mean, sd, 2.0, below)
        .unwrap_err()
        .to_string();
    assert!(error.contains("error bound"), "{error}");
    assert!(error.contains("group of 5 rows"), "{error}");

    let rows = 1i64 << 22;
    let error = check(10.0, rows, 0.0, 1.0, 2.0, 0.5)
        .unwrap_err()
        .to_string();
    assert!(error.contains(&format!("group of {rows} rows")), "{error}");
    assert_eq!(check(10.0, rows - 1, 0.0, 1.0, 2.0, 0.5).unwrap(), 2);
    // At the margin 1e-9 the bound itself admits at most about 5.6e5 rows (kappa = 1).
    let error = check(10.0, 600_000, 0.0, 1.0, 2.0, 1e-9)
        .unwrap_err()
        .to_string();
    assert!(error.contains("group of 600000 rows"), "{error}");
    assert_eq!(check(10.0, 500_000, 0.0, 1.0, 2.0, 1e-9).unwrap(), 2);
}

/// big = 10^9 + q: a STDDEV of about 4 over a mean of 10^9 (kappa ~ 3e8): the bound exceeds half
/// the margin, and the query fails although its value is far from the literal; q's own groups
/// (kappa ~ 2) pass.
#[test]
fn ill_conditioned_groups_fail_the_query() {
    let sql = |column: &str| {
        format!(
            "SELECT wh, item, moy FROM (SELECT wh, item, moy, stddev_samp({column}) AS sd FROM inv \
             GROUP BY wh, item, moy) WHERE sd > 1 ORDER BY wh, item, moy"
        )
    };
    let planned = plan(&context(), &sql("big")).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        planned
            .display_indent()
            .to_string()
            .matches(MARGIN_CHECK)
            .count(),
        1
    );
    expect_failure(&sql("big"), "error bound");
    expect_rows(
        &sql("q"),
        &[
            "1|1|1", "1|1|2", "1|2|1", "1|2|2", "2|1|1", "2|1|2", "3|1|1", "3|1|2",
        ],
    );
}

/// The refusal of a DOUBLE cast to DECIMAL(30, 15) that reads no STDDEV result, or that the SQL
/// writes.
const DECIMAL_CAST: &str = "a cast from Float64 to Decimal128(30, 15)";

/// F43c r2 (build-092, Flight ExecutesStddevComparisons): gqe-cli's Flight client parses `0.4` as
/// a DECIMAL literal, and DataFusion compares a DOUBLE with it by casting the DOUBLE to
/// DECIMAL(30, 15). DuckDB 1.5.6 compares both as DOUBLE (`0.1::DOUBLE * 3 > 0.3` is true), as GQE
/// does, which holds DECIMAL as FLOAT64: the comparisons of STDDEV-derived values with DECIMAL
/// literals run with their checks and answer as with DOUBLE literals (the rows above, DuckDB's);
/// a value within the margin still fails the query, and other DOUBLE comparisons with a DECIMAL
/// literal keep their refusal.
#[test]
fn decimal_literals_as_the_flight_client_parses_them() {
    DECIMAL_LITERALS.with(|d| d.set(true));
    let sql = query_5_shape("1.5");
    let planned = plan(&context(), &sql).unwrap_or_else(|e| panic!("{e}"));
    let text = planned.display_indent().to_string();
    assert_eq!(text.matches(MARGIN_CHECK).count(), 2, "{text}");
    expect_rows(
        &sql,
        &["2|1|1|3.3333333333333335|1.7320508075688772|2|0.7777777777777778|3.0"],
    );
    expect_failure(
        &query_5_shape("2.000000001"),
        "within the comparison margin of 2.000000001",
    );
    expect_failure(&query_5_shape("2.0"), "within the comparison margin of 2");
    expect_rows(&query_5_shape("2.000000004"), &[]);
    expect_rows(
        &(coefficients("1.999999996")
            + "SELECT wh, item, moy, cov FROM c WHERE moy = 1 ORDER BY wh, item, moy"),
        &["1|1|1|2.0", "3|1|1|2.8284271247461903"],
    );
    expect_rows(
        &(coefficients("1")
            + "SELECT wh, item, moy, cov FROM c WHERE cov < 2.5 AND moy = 1 ORDER BY wh, item, moy"),
        &["1|1|1|2.0", "2|1|1|1.7320508075688772"],
    );
    let sql = divisors(
        "SELECT wh, item, moy, sd / CAST(n AS DOUBLE) AS r FROM s WHERE sd / CAST(n AS DOUBLE) > \
         0.5 AND sd / CAST(moy AS DOUBLE) > 1 AND sd / CAST(t AS DOUBLE) > 0.2 AND sd / mean < \
         2.9 ORDER BY wh, item, moy",
    );
    let planned = plan(&context(), &sql).unwrap_or_else(|e| panic!("{e}"));
    let text = planned.display_indent().to_string();
    assert_eq!(text.matches(MARGIN_CHECK).count(), 4, "{text}");
    expect_rows(
        &sql,
        &[
            "1|1|1|1.0",
            "1|1|2|2.8284271247461903",
            "1|2|1|0.7071067811865476",
            "2|1|1|1.9245008972987525",
            "3|1|1|2.8284271247461903",
        ],
    );
    for (sql, why) in [
        (
            coefficients("1") + "SELECT wh FROM c WHERE cov = 2.5",
            "GQE supports STDDEV only",
        ),
        (
            coefficients("1") + "SELECT wh FROM c WHERE cov > 0.0",
            "GQE supports STDDEV only",
        ),
        // A cast that the SQL writes rounds in DuckDB.
        (
            coefficients("1") + "SELECT wh FROM c WHERE CAST(cov AS DECIMAL(30, 15)) > 2.5",
            DECIMAL_CAST,
        ),
        ("SELECT wh FROM inv WHERE p > 0.4".to_string(), DECIMAL_CAST),
        (
            "SELECT wh FROM inv GROUP BY wh HAVING sum(p) > 0.4".to_string(),
            DECIMAL_CAST,
        ),
    ] {
        let error = refusal(&sql);
        assert!(error.contains(why), "{sql}\n{error}");
    }
}

/// The STDDEV aggregates of `plan` (at any depth) with the types of their arguments.
fn stddev_argument_types(plan: &LogicalPlan) -> Vec<DataType> {
    let mut types = vec![];
    plan.apply_with_subqueries(|node| {
        if let LogicalPlan::Aggregate(a) = node {
            for e in &a.aggr_expr {
                let mut e = e;
                while let Expr::Alias(alias) = e {
                    e = &alias.expr;
                }
                if let Expr::AggregateFunction(f) = e
                    && f.func.name() == "stddev"
                {
                    types.push(f.params.args[0].get_type(a.input.schema()).unwrap());
                }
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .unwrap();
    types
}

/// F43c r2 (build-092: "stddev_decomposition: STDDEV is supported only of a FLOAT64 value"): GQE
/// computes STDDEV of FLOAT64 values only, and DataFusion's coercion of an INTEGER argument to
/// DOUBLE stays implicit in the plan. The plan for GQE casts the argument as DuckDB's STDDEV_SAMP
/// does (exact for INTEGER) and keeps the output columns: outputs only (the Flight test's join of
/// two STDDEV outputs), checked comparisons, and a log return (already DOUBLE).
#[test]
fn integer_stddev_arguments_reach_gqe_as_double() {
    for (sql, count) in [
        (
            "SELECT a.wh, a.sd, b.sd AS sd2 FROM (SELECT wh, stddev_samp(q) AS sd FROM inv WHERE \
             moy = 1 GROUP BY wh) AS a JOIN (SELECT wh, stddev_samp(q) AS sd FROM inv WHERE moy = \
             2 GROUP BY wh) AS b ON a.wh = b.wh ORDER BY a.wh"
                .to_string(),
            2,
        ),
        (query_5_shape("1"), 2),
        // F43c r2 review: a SMALLINT column.
        (SMALLINT_STDDEV.to_string(), 1),
    ] {
        for decimal in [false, true] {
            DECIMAL_LITERALS.with(|d| d.set(decimal));
            let written = runtime()
                .block_on(plan_sql(&context(), &sql))
                .unwrap_or_else(|e| panic!("{e}"));
            let names: Vec<String> = written
                .schema()
                .fields()
                .iter()
                .map(|f| f.name().clone())
                .collect();
            let planned = plan(&context(), &sql).unwrap_or_else(|e| panic!("{e}"));
            let types = stddev_argument_types(&planned);
            assert_eq!(
                types,
                vec![DataType::Float64; count],
                "{sql}\n{}",
                planned.display_indent_schema()
            );
            let planned_names: Vec<String> = planned
                .schema()
                .fields()
                .iter()
                .map(|f| f.name().clone())
                .collect();
            assert_eq!(planned_names, names, "{sql}");
        }
    }
    DECIMAL_LITERALS.with(|d| d.set(false));
    // DuckDB 1.5.6 (test/resource/gqex_tpch_sf0.01/f43c_stddev_join_duckdb.py, also below)
    expect_rows(
        "SELECT a.wh, a.sd, b.sd AS sd2 FROM (SELECT wh, stddev_samp(q) AS sd FROM inv WHERE moy \
         = 1 GROUP BY wh) AS a JOIN (SELECT wh, stddev_samp(q) AS sd FROM inv WHERE moy = 2 GROUP \
         BY wh) AS b ON a.wh = b.wh ORDER BY a.wh",
        &[
            "1|3.2041639575194445|3.3567628964311944",
            "2|4.472135954999579|2.309401076758503",
            "3|5.656854249492381|2.6457513110645907",
        ],
    );
    expect_rows(
        SMALLINT_STDDEV,
        &[
            "1|3.173551413074723",
            "2|3.062834043978286",
            "3|3.7682887362833544",
        ],
    );
    // STDDEV_POP stays refused (the guard admits STDDEV_SAMP of an INTEGER column only).
    for sql in [
        "SELECT wh, stddev_pop(q) AS sd FROM inv GROUP BY wh",
        "SELECT wh, stddev_pop(q16) AS sd FROM (SELECT wh, CAST(q AS SMALLINT) AS q16 FROM inv) \
         AS d GROUP BY wh",
    ] {
        let error = refusal(sql);
        assert!(error.contains("only STDDEV_SAMP"), "{sql}\n{error}");
    }
}

/// STDDEV_SAMP of a SMALLINT column (a derived table's cast; the fixture has no SMALLINT).
const SMALLINT_STDDEV: &str = "SELECT wh, stddev_samp(q16) AS sd FROM (SELECT wh, CAST(q AS \
                               SMALLINT) AS q16 FROM inv) AS d GROUP BY wh ORDER BY wh";

/// The window functions of `value` (a Substrait plan as JSON) with their extension names.
fn window_functions(
    value: &serde_json::Value,
    names: &[(u64, String)],
    out: &mut Vec<(String, serde_json::Value)>,
) {
    match value {
        serde_json::Value::Object(map) => {
            for (key, child) in map {
                if key == "windowFunction" {
                    let reference = child
                        .get("functionReference")
                        .and_then(|r| r.as_u64())
                        .unwrap_or(0);
                    let name = names
                        .iter()
                        .find(|(anchor, _)| *anchor == reference)
                        .map(|(_, name)| name.clone())
                        .unwrap_or_default();
                    out.push((name, child.clone()));
                }
                window_functions(child, names, out);
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                window_functions(item, names, out);
            }
        }
        _ => {}
    }
}

/// b093: the tie check's `count(*) OVER (PARTITION BY run)` reaches GQE as the `count` window
/// that GQE's Substrait parser takes (`SubstraitAggregateTest.TieCheckCountWindowLowersToQep` in
/// test/logical/substrait_aggregate_test.cpp parses this exact expression): one non-null integer
/// literal argument (COUNT_ALL), a PARTITION BY of the run's keys, no ORDER BY, no DISTINCT and
/// the whole partition as its frame. build-093 failed every tie-checked query with "SubstraitParser
/// cannot parse aggr/window function \"count\"": the window was only ever executed by DataFusion
/// after a Substrait round trip here.
#[test]
fn the_tie_check_is_a_partitioned_count_window() {
    let ctx = context();
    let sql =
        coefficients("1") + "SELECT wh, item, moy, cov FROM c ORDER BY wh, item, moy, cov DESC";
    let planned = plan(&ctx, &sql).unwrap_or_else(|e| panic!("{e}"));
    let substrait = runtime()
        .block_on(async { to_substrait_plan(&planned, &ctx.state()) })
        .unwrap();
    let json = serde_json::to_value(&substrait).unwrap();
    let names: Vec<(u64, String)> = json["extensions"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| {
            let f = &e["extensionFunction"];
            (
                f.get("functionAnchor")
                    .and_then(|a| a.as_u64())
                    .unwrap_or(0),
                f["name"].as_str().unwrap().to_string(),
            )
        })
        .collect();
    let mut windows = vec![];
    window_functions(&json, &names, &mut windows);
    assert_eq!(windows.len(), 1, "{json}");
    let (name, window) = &windows[0];
    assert_eq!(name, "count", "{window}");
    assert_eq!(
        window["arguments"],
        serde_json::json!([{"value": {"literal": {"i64": "1"}}}]),
        "{window}"
    );
    assert_eq!(
        window["partitions"].as_array().map(Vec::len),
        Some(3),
        "{window}"
    );
    assert!(
        window
            .get("sorts")
            .is_none_or(|s| s.as_array().is_some_and(Vec::is_empty)),
        "{window}"
    );
    assert!(
        window
            .get("invocation")
            .is_none_or(|i| i != "AGGREGATION_INVOCATION_DISTINCT"),
        "{window}"
    );
    assert_eq!(
        window["lowerBound"],
        serde_json::json!({"unbounded": {}}),
        "{window}"
    );
    assert_eq!(
        window["upperBound"],
        serde_json::json!({"unbounded": {}}),
        "{window}"
    );
}
