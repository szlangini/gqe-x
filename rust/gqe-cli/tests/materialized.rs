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

//! F29r (design `F29R-MATERIALIZED.md`): `WITH t AS MATERIALIZED (...)` (Prod-DS q51, q93, q12,
//! q76). DuckDB evaluates the body once; GQE plans it as any CTE, one inlined copy per reference.
//! The two agree when every evaluation of the body gives the same rows, so GQE admits the keyword
//! only for a deterministic body (no volatile function, LIMIT, window, order-dependent aggregate,
//! DISTINCT ON or sampling, also in the earlier CTEs it reads) and refuses it otherwise.
//!
//! The expected rows come from DuckDB 1.5.6 over the same tables and SQL
//! (oracle/materialized_duckdb.py, which also checks that DuckDB returns the same rows without
//! the keyword).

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


/// Deterministic MATERIALIZED bodies return DuckDB's rows: two references to an aggregating body,
/// a UNION ALL body with one reference, a lower-case keyword after a plain CTE that the body
/// reads, an empty body (COUNT 0, LEFT JOIN padding), an IN subquery in the body.
#[test]
fn deterministic_materialized_ctes_return_duckdb_rows() {
    let ctx = context();
    let cases: [(&str, &str, &[&str]); 6] = [
        (
            "two_refs",
            "WITH t AS MATERIALIZED (SELECT k, sum(v) AS sv, count(*) AS n FROM l GROUP BY k) \
             SELECT a.k, a.sv, b.n FROM t AS a JOIN t AS b ON a.k = b.k ORDER BY a.k",
            &["0|60|1", "1|60|2", "2|20|1", "3|40|1", "4|-1|1"],
        ),
        (
            "union_one_ref",
            "WITH t AS MATERIALIZED (SELECT k, max(v) AS m, 'l' AS src FROM l GROUP BY k UNION ALL \
             SELECT k, max(w) AS m, 'r' AS src FROM r GROUP BY k) SELECT src, k, m FROM t WHERE m \
             > 1 ORDER BY src, k",
            &[
                "l|0|60", "l|1|50", "l|2|20", "l|3|40", "l|NULL|30", "r|1|2", "r|2|6", "r|3|4",
                "r|5|5", "r|NULL|3",
            ],
        ),
        (
            "chain_lower",
            "with a as (select k, v from l where v > 0), b as materialized (select k, count(*) as \
             n, min(v) as lo from a group by k) select k, n, lo from b order by k",
            &["0|1|60", "1|2|10", "2|1|20", "3|1|40", "NULL|1|30"],
        ),
        (
            "empty_count",
            "WITH t AS MATERIALIZED (SELECT k, sum(v) AS sv FROM l WHERE v > 1000 GROUP BY k) \
             SELECT count(*) AS c FROM t",
            &["0"],
        ),
        (
            "empty_left",
            "WITH t AS MATERIALIZED (SELECT k, sum(v) AS sv FROM l WHERE v > 1000 GROUP BY k) \
             SELECT r.w, t.sv FROM r LEFT JOIN t ON t.k = r.k ORDER BY r.w",
            &["1|NULL", "2|NULL", "3|NULL", "4|NULL", "5|NULL", "6|NULL"],
        ),
        (
            "subquery_body",
            "WITH t AS MATERIALIZED (SELECT k, v FROM l WHERE k IN (SELECT k FROM r WHERE w > 1)) \
             SELECT a.k, a.v, b.v FROM t AS a JOIN t AS b ON a.k = b.k AND a.v <= b.v ORDER BY \
             a.v, b.v",
            &["1|10|10", "1|10|50", "2|20|20", "3|40|40", "1|50|50"],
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

/// A MATERIALIZED body that is not deterministic is refused, with the reason: a LIMIT (also
/// with ORDER BY), random(), a window, order-dependent aggregates, an ordered aggregate,
/// TABLESAMPLE in the body or in an earlier CTE it reads, an earlier CTE with a LIMIT. Also
/// refused: NOT MATERIALIZED, WITH RECURSIVE with MATERIALIZED, a column list.
#[test]
fn materialized_ctes_outside_determinism_are_refused() {
    let ctx = context();
    let body = |b: &str| format!("WITH t AS MATERIALIZED ({b}) SELECT count(*) AS c FROM t");
    let deterministic = "MATERIALIZED CTE only if its body is deterministic";
    let cases = [
        ("limit", body("SELECT k FROM l LIMIT 2"), deterministic),
        ("order_limit", body("SELECT k FROM l ORDER BY v LIMIT 2"), deterministic),
        ("random", body("SELECT k, random() AS r FROM l"), deterministic),
        ("window", body("SELECT k, row_number() OVER (ORDER BY v) AS n FROM l"), deterministic),
        ("any_value", body("SELECT k, any_value(v) AS a FROM l GROUP BY k"), deterministic),
        ("first_value", body("SELECT k, first_value(v) AS a FROM l GROUP BY k"), deterministic),
        ("string_agg", body("SELECT k, string_agg(s, ',') AS a FROM l GROUP BY k"), deterministic),
        ("array_agg", body("SELECT k, array_agg(v) AS a FROM l GROUP BY k"), deterministic),
        ("ordered_sum", body("SELECT k, sum(v ORDER BY x) AS a FROM l GROUP BY k"), deterministic),
        ("sample", body("SELECT k FROM l TABLESAMPLE (2 ROWS)"), "TABLESAMPLE"),
        (
            "sample_earlier",
            "WITH a AS (SELECT k FROM l TABLESAMPLE SYSTEM (50 PERCENT)), t AS MATERIALIZED \
             (SELECT k FROM a) SELECT count(*) AS c FROM t"
                .to_string(),
            "TABLESAMPLE",
        ),
        (
            "limit_earlier",
            "WITH a AS (SELECT k FROM l LIMIT 3), t AS MATERIALIZED (SELECT k, count(*) AS n FROM \
             a GROUP BY k) SELECT count(*) AS c FROM t"
                .to_string(),
            deterministic,
        ),
        (
            "not_materialized",
            "WITH t AS NOT MATERIALIZED (SELECT k FROM l) SELECT count(*) AS c FROM t".to_string(),
            "NOT MATERIALIZED",
        ),
        (
            "recursive",
            "WITH RECURSIVE t AS MATERIALIZED (SELECT 1 AS n) SELECT n FROM t".to_string(),
            "WITH RECURSIVE",
        ),
        (
            "column_list",
            "WITH t (a) AS MATERIALIZED (SELECT k FROM l) SELECT count(*) AS c FROM t".to_string(),
            "column list",
        ),
    ];
    let mut wrong = vec![];
    for (name, sql, reason) in cases {
        match plan(&ctx, &sql) {
            Ok(p) => wrong.push(format!("{name}: planned:\n{}", p.display_indent())),
            Err(e) if !e.to_string().contains(reason) => wrong.push(format!("{name}: {e}")),
            Err(_) => {}
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The parse hook is transparent: a statement without a MATERIALIZED CTE has the Generic
/// dialect's AST or error, and a MATERIALIZED CTE has the PostgreSQL dialect's AST (which records
/// the keyword); a MATERIALIZED CTE in a nested WITH stays the Generic parse error.
#[test]
fn materialized_parse_matches_the_reference_dialects() {
    use datafusion::sql::sqlparser::dialect::{GenericDialect, PostgreSqlDialect};
    use datafusion::sql::sqlparser::parser::Parser;
    let gqe = |sql: &str| {
        Parser::parse_sql(&gqe_cli::sql_dialect::GqeDialect, sql).map_err(|e| e.to_string())
    };
    let generic = |sql: &str| Parser::parse_sql(&GenericDialect, sql).map_err(|e| e.to_string());
    let postgres = |sql: &str| Parser::parse_sql(&PostgreSqlDialect {}, sql).map_err(|e| e.to_string());
    let mut wrong = vec![];
    for sql in [
        "SELECT 1",
        "WITH t AS (SELECT 1 AS a) SELECT a FROM t",
        "WITH t AS (SELECT 1 AS a), u AS (SELECT a FROM t) SELECT * FROM u ORDER BY a LIMIT 1",
        "WITH RECURSIVE t AS (SELECT 1 AS n UNION ALL SELECT n + 1 FROM t WHERE n < 3) SELECT n FROM t",
        "WITH t AS (SELECT 1 AS a SELECT a FROM t",
        "WITH t AS (WITH u AS MATERIALIZED (SELECT 1 AS a) SELECT a FROM u) SELECT a FROM t",
        "SELECT * FROM (WITH u AS MATERIALIZED (SELECT 1 AS a) SELECT a FROM u) AS x",
        "WITH t AS (SELECT 1 AS a) SELECT a FROM t; SELECT 2",
    ] {
        if gqe(sql) != generic(sql) {
            wrong.push(format!("generic: {sql}: {:?} != {:?}", gqe(sql), generic(sql)));
        }
    }
    for sql in [
        "WITH t AS MATERIALIZED (SELECT 1 AS a) SELECT a FROM t",
        "with a as (select 1 as x), b as materialized (select x from a) select x from b order by x",
        "WITH t AS MATERIALIZED (SELECT 1 AS a), u AS MATERIALIZED (SELECT a FROM t) SELECT * FROM u",
        "WITH t AS MATERIALIZED (SELECT 1 AS a) SELECT a FROM t; SELECT 2",
    ] {
        if gqe(sql) != postgres(sql) || gqe(sql).is_err() {
            wrong.push(format!("postgres: {sql}: {:?} != {:?}", gqe(sql), postgres(sql)));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
