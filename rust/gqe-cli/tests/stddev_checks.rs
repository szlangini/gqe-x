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
//! gqe-cli checks at run time that no compared value lies within 1e-9 relative of the literal
//! (`gqe_margin_check`) and that the exact sort keys before a STDDEV-derived key are unique
//! (`gqe_tie_check`); either check fails the query instead of answering. Every other use of a
//! STDDEV result beyond an output is refused when planning.
//!
//! The table has manifest types, planned as the batch client plans them; DataFusion executes the
//! serialized plans that GQE would receive (the checks with GQE's semantics), and the rows must be
//! DuckDB 1.5.6's at 1 and 4 threads (`$SP/f43/q5oracle/oracle.py`; equal at both).

use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, Int32Array, RecordBatch, StringArray};
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::common::TableReference;
use datafusion::logical_expr::LogicalPlan;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_substrait::logical_plan::consumer::from_substrait_plan;
use datafusion_substrait::logical_plan::producer::to_substrait_plan;
use gqe_cli::validate::{gqe_plan, plan_sql};

const MARGIN_CHECK: &str = "gqe_margin_check";
const TIE_CHECK: &str = "gqe_tie_check";
const REFUSED: &str = "GQE supports STDDEV only";

/// `inv(wh, item, moy, q INTEGER, name VARCHAR)`, every column in the load manifest.
const COLUMNS: [(&str, &str); 5] = [
    ("wh", "INTEGER"),
    ("item", "INTEGER"),
    ("moy", "INTEGER"),
    ("q", "INTEGER"),
    ("name", "VARCHAR"),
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

/// The batch client's planning context (schema only).
fn context() -> SessionContext {
    let ctx = SessionContext::new_with_config(SessionConfig::new());
    gqe_cli::functions::register_gqe_functions(&ctx);
    gqe_cli::client::register_planning_table(&ctx, TableReference::bare("inv"), &schema(), None)
        .unwrap();
    ctx
}

/// The table with its rows.
fn data_context() -> SessionContext {
    let ctx = SessionContext::new_with_config(SessionConfig::new());
    gqe_cli::functions::register_gqe_functions(&ctx);
    let (mut wh, mut item, mut moy, mut q, mut name) = (vec![], vec![], vec![], vec![], vec![]);
    for (w, i, m, quantities) in GROUPS {
        for value in quantities {
            wh.push(Some(w));
            item.push(Some(i));
            moy.push(Some(m));
            q.push(*value);
            name.push(Some(format!("w{w}")));
        }
    }
    let columns: Vec<ArrayRef> = vec![
        Arc::new(Int32Array::from(wh)),
        Arc::new(Int32Array::from(item)),
        Arc::new(Int32Array::from(moy)),
        Arc::new(Int32Array::from(q)),
        Arc::new(StringArray::from(name)),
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
    let why = refusal("SELECT gqe_margin_check(CAST(q AS DOUBLE), 1.0, 0.5) AS x FROM inv");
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
