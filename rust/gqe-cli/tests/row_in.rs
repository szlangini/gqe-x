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

//! F43e e1 (experiment/design/F43-HARD-SINGLES.md, MLFE uc06): a row-value `(a, b) IN (SELECT x,
//! y ...)` as a top-level, non-negated WHERE conjunct with an uncorrelated subquery, which
//! DataFusion's SQL planner refuses ("Too many columns!") and gqe-cli plans as an EXISTS with
//! fresh column names (Jan 2026-12-21: allowed, planner-internal, SQL text unchanged). Exact: in
//! a WHERE conjunct a NULL and a FALSE IN both drop the row, as a failed EXISTS does.
//!
//! Rows from DuckDB 1.5.6 at 1 and 4 threads (`$SP/f43/e1/oracle_e1.py`): NULL keys on both
//! sides, duplicates in the subquery, a three-column row, an empty subquery, two INs, a CTE with a
//! grouped subquery (uc06's shape). Every other row-value IN keeps DataFusion's refusal.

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

/// `t(a INTEGER, b VARCHAR, v INTEGER)` and `s(x INTEGER, y VARCHAR, w INTEGER)`.
const TABLES: [(&str, [(&str, &str); 3]); 2] = [
    ("t", [("a", "INTEGER"), ("b", "VARCHAR"), ("v", "INTEGER")]),
    ("s", [("x", "INTEGER"), ("y", "VARCHAR"), ("w", "INTEGER")]),
];

type Row = (Option<i32>, Option<&'static str>, i32);

const T: [Row; 9] = [
    (Some(1), Some("x"), 1),
    (Some(1), Some("y"), 2),
    (Some(2), Some("x"), 3),
    (None, Some("x"), 4),
    (Some(2), None, 5),
    (Some(3), Some("z"), 6),
    (Some(1), Some("x"), 7),
    (Some(4), Some("w"), 8),
    (None, None, 9),
];

const S: [Row; 9] = [
    (Some(1), Some("x"), 1),
    (Some(1), Some("x"), 2),
    (Some(2), Some("x"), 3),
    (Some(2), None, 4),
    (None, Some("x"), 5),
    (Some(3), Some("z"), -1),
    (Some(4), None, 6),
    (None, None, 7),
    (Some(1), Some("y"), 8),
];

fn manifest() -> String {
    let tables: Vec<String> = TABLES
        .iter()
        .map(|(table, columns)| {
            let columns: Vec<String> = columns
                .iter()
                .map(|(name, t)| {
                    format!(
                        "{{\"name\": \"{name}\", \"duckdb_type\": \"{t}\", \"gqe_type\": \
                         \"{t}\", \"export_expr\": \"\\\"{name}\\\"\", \"rule\": null}}"
                    )
                })
                .collect();
            format!(
                "{{\"gqe_name\": \"{table}\", \"columns\": [{}]}}",
                columns.join(", ")
            )
        })
        .collect();
    format!(
        "{{\"format\": \"gqe-x/load_manifest/3\", \"tables\": [{}]}}",
        tables.join(", ")
    )
}

fn schema(table: &str) -> SchemaRef {
    let (_, columns) = TABLES.iter().find(|(name, _)| *name == table).unwrap();
    let fields: Vec<Field> = columns
        .iter()
        .map(|(name, t)| {
            let t = match *t {
                "INTEGER" => DataType::Int32,
                _ => DataType::Utf8,
            };
            Field::new(*name, t, true)
        })
        .collect();
    let schema = gqe_cli::l2::L2Types::from_manifest(&manifest())
        .unwrap()
        .server_table(table, &Schema::new(fields))
        .unwrap()
        .unwrap();
    Arc::new(gqe_cli::client::all_nullable(&schema))
}

/// The batch client's planning context (schemas only).
fn context() -> SessionContext {
    let ctx = SessionContext::new_with_config(SessionConfig::new());
    gqe_cli::functions::register_gqe_functions(&ctx);
    for (table, _) in TABLES {
        let reference = TableReference::bare(table);
        gqe_cli::client::register_planning_table(&ctx, reference, &schema(table), None).unwrap();
    }
    ctx
}

/// The tables with their rows.
fn data_context() -> SessionContext {
    let ctx = SessionContext::new_with_config(SessionConfig::new());
    gqe_cli::functions::register_gqe_functions(&ctx);
    for (table, rows) in [("t", T), ("s", S)] {
        let columns: Vec<ArrayRef> = vec![
            Arc::new(Int32Array::from_iter(rows.iter().map(|r| r.0))),
            Arc::new(StringArray::from_iter(rows.iter().map(|r| r.1))),
            Arc::new(Int32Array::from_iter_values(rows.iter().map(|r| r.2))),
        ];
        let schema = schema(table);
        let batch = RecordBatch::try_new(schema.clone(), columns).unwrap();
        let provider = datafusion::datasource::MemTable::try_new(schema, vec![vec![batch]]);
        ctx.register_table(table, Arc::new(provider.unwrap()))
            .unwrap();
    }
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

/// NULL keys on either side match nothing; duplicates in the subquery do not duplicate rows.
#[test]
fn row_value_in_runs_as_in_duckdb() {
    let sql = "SELECT v, a, b FROM t WHERE (a, b) IN (SELECT x, y FROM s) ORDER BY v";
    let planned = plan(&context(), sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
    let text = planned.display_indent().to_string();
    assert!(text.contains("LeftSemi Join"), "{text}");
    expect_rows(sql, &["1|1|x", "2|1|y", "3|2|x", "6|3|z", "7|1|x"]);
}

/// Next to other conjuncts (also in parentheses), three columns, an empty subquery, qualified
/// columns of a join, and two INs in one WHERE.
#[test]
fn row_value_in_shapes_run_as_in_duckdb() {
    for (sql, expected) in [
        (
            "SELECT v FROM t WHERE v > 1 AND ((a, b) IN (SELECT x, y FROM s WHERE w > 0)) AND v \
             < 9 ORDER BY v",
            &["2", "3", "7"][..],
        ),
        (
            "SELECT v FROM t WHERE (a, b, v) IN (SELECT x, y, w FROM s) ORDER BY v",
            &["1", "3"][..],
        ),
        (
            "SELECT v FROM t WHERE (a, b) IN (SELECT x, y FROM s WHERE w > 100) ORDER BY v",
            &[][..],
        ),
        (
            "SELECT t.v FROM t JOIN s ON t.v = s.w WHERE (t.a, s.y) IN (SELECT x, y FROM s AS u \
             WHERE u.w < 5) ORDER BY t.v",
            &["1", "2", "3", "5"][..],
        ),
        (
            "SELECT v FROM t WHERE (a, b) IN (SELECT x, y FROM s) AND (b, a) IN (SELECT y, x \
             FROM s WHERE w <> 2) ORDER BY v",
            &["1", "2", "3", "6", "7"][..],
        ),
    ] {
        expect_rows(sql, expected);
    }
}

/// uc06's shape: the IN in a CTE, its subquery grouped.
#[test]
fn row_value_in_of_a_cte_runs_as_in_duckdb() {
    expect_rows(
        "WITH f AS (SELECT a, b, v FROM t WHERE (a, b) IN (SELECT x, y FROM s WHERE w > 0 GROUP \
         BY x, y)) SELECT b, COUNT(*) AS n, SUM(v) AS sv FROM f GROUP BY b ORDER BY b",
        &["x|3|11", "y|1|2"],
    );
}

/// Outside the admitted shape a row-value IN keeps DataFusion's refusal: under OR or NOT, NOT
/// IN, a correlated subquery, outside WHERE, a computed left side, a subquery of another width,
/// a subquery that reads a CTE.
#[test]
fn other_row_value_ins_keep_the_refusal() {
    for sql in [
        "SELECT v FROM t WHERE (a, b) IN (SELECT x, y FROM s) OR v = 1",
        "SELECT v FROM t WHERE NOT (a, b) IN (SELECT x, y FROM s)",
        "SELECT v FROM t WHERE (a, b) NOT IN (SELECT x, y FROM s)",
        "SELECT v FROM t WHERE (a, b) IN (SELECT x, y FROM s WHERE s.w = t.v)",
        "SELECT v FROM t WHERE (a, b) IN (SELECT x, y FROM s WHERE w = v)",
        "SELECT v, (a, b) IN (SELECT x, y FROM s) AS i FROM t",
        "SELECT v FROM t WHERE CASE WHEN (a, b) IN (SELECT x, y FROM s) THEN true END",
        "SELECT v FROM t WHERE (a + 1, b) IN (SELECT x, y FROM s)",
        "SELECT v FROM t WHERE (a, b) IN (SELECT x, y, w FROM s)",
        "WITH c AS (SELECT x, y FROM s) SELECT v FROM t WHERE (a, b) IN (SELECT x, y FROM c)",
        "SELECT v FROM t GROUP BY v, a, b HAVING (a, b) IN (SELECT x, y FROM s)",
    ] {
        let error = match plan(&context(), sql) {
            Ok(plan) => panic!("planned: {sql}\n{}", plan.display_indent()),
            Err(error) => error.to_string(),
        };
        assert!(error.contains("Too many columns"), "{sql}\n{error}");
    }
}

/// The lowered statement: the IN's subquery as a derived table with fresh names, in an EXISTS
/// that compares its columns with the row's (the form `$SP/f43/e1/uc06_lowered.py` runs on
/// uc06 in DuckDB: equal rows). A statement without an admitted IN is not lowered.
#[test]
fn the_lowered_statement() {
    let ctx = context();
    let lower = |sql: &str| {
        let statements = gqe_cli::validate::parse_sql(ctx.state().config().options(), sql).unwrap();
        runtime()
            .block_on(gqe_cli::row_in::lower_row_values_in(&ctx, &statements[0]))
            .unwrap()
            .map(|s| s.to_string())
    };
    assert_eq!(
        lower("SELECT v FROM t WHERE v > 1 AND (a, b) IN (SELECT x, y FROM s GROUP BY x, y)")
            .as_deref(),
        Some(
            "SELECT v FROM t WHERE v > 1 AND EXISTS (SELECT 1 FROM (SELECT x, y FROM s GROUP BY \
             x, y) AS __gqe_in1 (__gqe_in1_c0, __gqe_in1_c1) WHERE __gqe_in1_c0 = a AND \
             __gqe_in1_c1 = b)"
        )
    );
    for sql in [
        "SELECT v FROM t WHERE (a, b) IN (SELECT x, y FROM s) OR v = 1",
        "SELECT v AS __gqe_in1 FROM t WHERE (a, b) IN (SELECT x, y FROM s)",
        "SELECT v FROM t WHERE a IN (SELECT x FROM s)",
    ] {
        assert_eq!(lower(sql), None, "{sql}");
    }
}

// F43e e1 review (Claude fallback, review-f43e/claude-fallback-review.md): the suggested tests.
// Rows and errors from DuckDB 1.5.6 (test/resource/gqex_tpch_sf0.01/f43e_row_in_rust_duckdb.py).

/// The refusal of `sql`'s planning (panics if it plans).
fn refusal(sql: &str) -> String {
    match plan(&context(), sql) {
        Ok(plan) => panic!("planned: {sql}\n{}", plan.display_indent()),
        Err(error) => error.to_string(),
    }
}

/// `sql` as [`gqe_cli::row_in::lower_row_values_in`] writes it (None: not lowered).
fn lowered(sql: &str) -> Option<String> {
    let ctx = context();
    let statements = gqe_cli::validate::parse_sql(ctx.state().config().options(), sql).unwrap();
    runtime()
        .block_on(gqe_cli::row_in::lower_row_values_in(&ctx, &statements[0]))
        .unwrap()
        .map(|s| s.to_string())
}

/// A row-value IN in each branch of a UNION ALL (a WHERE conjunct of each SELECT), an IN of
/// VALUES rows (one with a NULL, which matches nothing), and INTEGER against BIGINT (widened in
/// both engines).
#[test]
fn row_value_in_of_union_branches_and_values_runs_as_in_duckdb() {
    let union = "SELECT v FROM t WHERE (a, b) IN (SELECT x, y FROM s) UNION ALL SELECT w FROM s \
                 WHERE (x, y) IN (SELECT a, b FROM t WHERE v > 2) ORDER BY 1";
    assert_eq!(lowered(union).map(|s| s.matches("EXISTS").count()), Some(2));
    expect_rows(union, &["-1", "1", "1", "2", "2", "3", "3", "6", "7"]);
    expect_rows(
        "SELECT v FROM t WHERE (a, b) IN (VALUES (1, 'x'), (2, NULL), (NULL, 'x'), (3, 'z')) \
         ORDER BY v",
        &["1", "6", "7"],
    );
    expect_rows(
        "SELECT v FROM t WHERE (a, v) IN (SELECT x, CAST(w AS BIGINT) AS w2 FROM s) ORDER BY v",
        &["1", "2", "3"],
    );
    // An unaliased CAST column: DataFusion cannot rename it in a derived table's column list
    // ("No field named s.w", also without gqe-cli), so the lowered statement does not plan and
    // the IN keeps DataFusion's refusal (DuckDB: the rows above). Fails closed.
    let sql = "SELECT v FROM t WHERE (a, v) IN (SELECT x, CAST(w AS BIGINT) FROM s) ORDER BY v";
    assert!(refusal(sql).contains("Too many columns"), "{sql}");
}

/// DuckDB refuses to compare INTEGER with VARCHAR in an IN ("Cannot compare values of type
/// INTEGER and VARCHAR in IN/ANY/ALL clause - an explicit cast is required"); gqe-cli lowers the
/// IN, and the EXISTS's equality is refused by the comparison check instead of DataFusion's
/// coercion to text.
#[test]
fn mixed_type_row_value_ins_are_refused_as_in_duckdb() {
    for sql in [
        "SELECT v FROM t WHERE (v, b) IN (SELECT y, y AS y2 FROM s)",
        "SELECT v FROM t WHERE (a, b) IN (SELECT y, x FROM s)",
    ] {
        let error = refusal(sql);
        assert!(
            error.contains("GQE does not support comparing Int32 with a string"),
            "{sql}\n{error}"
        );
    }
}

/// Correlations that standalone planning of the subquery does not see are not lowered and fail:
/// a CTE that shadows the catalog table `s` without its column `y` (standalone, `s` is the
/// catalog table and the subquery plans; in the statement `y` is unknown, DuckDB "Referenced
/// column "y" not found", or the outer `t2.y`, DuckDB "Correlated IN/ANY/ALL with multiple
/// columns not yet supported"), a column of the grand-outer query (DuckDB: not supported), and an
/// IN in a JOIN's ON (NULL and FALSE differ there; DuckDB answers, gqe-cli keeps DataFusion's
/// refusal). Without the CTE check the first two would be lowered.
#[test]
fn hidden_correlations_and_join_conditions_keep_the_refusal() {
    for (sql, why) in [
        (
            "WITH s AS (SELECT a AS x FROM t) SELECT v FROM t WHERE (a, b) IN (SELECT x, y FROM s)",
            "No field named y",
        ),
        (
            "WITH s AS (SELECT a AS x FROM t) SELECT v FROM (SELECT v, a, b, b AS y FROM t) AS t2 \
             WHERE (a, b) IN (SELECT x, y FROM s)",
            "Too many columns",
        ),
        (
            "SELECT w FROM s WHERE EXISTS (SELECT 1 FROM t WHERE (a, b) IN (SELECT a, b FROM t \
             AS t3 WHERE t3.v = w))",
            "No field named w",
        ),
        (
            "SELECT w FROM s WHERE EXISTS (SELECT 1 FROM t WHERE (a, b) IN (SELECT a, b FROM t \
             AS t3 WHERE t3.v = s.w))",
            "No field named s.w",
        ),
        (
            "SELECT t.v FROM t JOIN s ON (t.a, t.b) IN (SELECT x, y FROM s AS u) AND t.v = s.w",
            "Too many columns",
        ),
    ] {
        assert_eq!(lowered(sql), None, "{sql}");
        let error = refusal(sql);
        assert!(error.contains(why), "{sql}\n{error}");
    }
}
