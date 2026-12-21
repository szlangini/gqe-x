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

//! F27b (design `F27-RECURSIVE-CTE.md` §10, rules 1 and 2): the guard of the new shapes over
//! recursive CTEs (SNB bi-19a/b, bi-20a/b).
//!
//! - Rule 1, the manifest walk: a work table scan reads the rows of its recursive query's terms,
//!   which the walk visits; a FROM-less SELECT and a VALUES list of literals are literal sources.
//!   A query still needs a load-manifest table.
//! - Rule 2, key lineage: the tracer follows a work table column to both terms of its recursive
//!   query (coinductively). A literal column has the literal's class. The DISTINCT ON keys of the
//!   SNB shortest-path searches are: `dir`, `dead` (truth values: boolean literals, `dead OR
//!   EXISTS (...)`, `dead OR coalesce(w > (SELECT ...), false)`), `gsrc`, `dst` (BIGINT) and the
//!   path weight `w` (a DOUBLE sum in bi-19, an integer sum with the analyzer's widening of an
//!   INTEGER weight in bi-20), a ROW_NUMBER order key that the engine checks on the GPU for NaN,
//!   infinities and -0.0.
//!
//! The plan of a recursive CTE holds GQE's extension relations, which DataFusion cannot execute:
//! the searches are planned here and executed by `ExecutesRecursiveSearches`
//! (flight_sql_tpch_test.cpp) against DuckDB 1.5.6. The other cases execute through Substrait and
//! DataFusion; their expected rows come from DuckDB 1.5.6 over the same tables and SQL.

use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, Float64Array, Int32Array, Int64Array, RecordBatch};
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::datasource::MemTable;
use datafusion::logical_expr::{Expr, LogicalPlan};
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_substrait::logical_plan::consumer::from_substrait_plan;
use datafusion_substrait::logical_plan::producer::to_substrait_plan;
use gqe_cli::validate::{gqe_plan, plan_sql};

/// g(src BIGINT, dst BIGINT, w DOUBLE, iw INTEGER): the edges of SNB's PathQ19 (w) and PathQ20
/// (iw), plain load-manifest columns.
const MANIFEST: &str = r#"{"format": "gqe-x/load_manifest/3", "tables": [
  {"gqe_name": "g", "columns": [
    {"name": "src", "duckdb_type": "BIGINT", "gqe_type": "BIGINT", "export_expr": "\"src\"", "rule": null},
    {"name": "dst", "duckdb_type": "BIGINT", "gqe_type": "BIGINT", "export_expr": "\"dst\"", "rule": null},
    {"name": "w", "duckdb_type": "DOUBLE", "gqe_type": "DOUBLE", "export_expr": "\"w\"", "rule": null},
    {"name": "iw", "duckdb_type": "INTEGER", "gqe_type": "INTEGER", "export_expr": "\"iw\"", "rule": null}]}]}"#;

fn planning_schema(table: &str, fields: Vec<Field>) -> SchemaRef {
    let server = Schema::new(fields);
    let schema = gqe_cli::l2::L2Types::from_manifest(MANIFEST)
        .unwrap()
        .server_table(table, &server)
        .unwrap()
        .unwrap();
    Arc::new(gqe_cli::client::all_nullable(&schema))
}

/// g: (1, 2, 1.5, 4), (1, 3, 0.25, 1), (3, 2, 0.5, 2), (2, 4, 2.0, 5), (3, 4, 4.0, 4),
/// (4, 5, 1.0, 2), (2, 5, 3.5, 9), (5, 6, 0.75, 1), (3, 6, 7.0, 6).
fn context() -> SessionContext {
    let ctx = SessionContext::new_with_config(SessionConfig::new());
    gqe_cli::functions::register_gqe_functions(&ctx);
    let columns: Vec<(&str, DataType, ArrayRef)> = vec![
        (
            "src",
            DataType::Int64,
            Arc::new(Int64Array::from(vec![1, 1, 3, 2, 3, 4, 2, 5, 3])),
        ),
        (
            "dst",
            DataType::Int64,
            Arc::new(Int64Array::from(vec![2, 3, 2, 4, 4, 5, 5, 6, 6])),
        ),
        (
            "w",
            DataType::Float64,
            Arc::new(Float64Array::from(vec![
                1.5, 0.25, 0.5, 2.0, 4.0, 1.0, 3.5, 0.75, 7.0,
            ])),
        ),
        (
            "iw",
            DataType::Int32,
            Arc::new(Int32Array::from(vec![4, 1, 2, 5, 4, 2, 9, 1, 6])),
        ),
    ];
    let schema = planning_schema(
        "g",
        columns
            .iter()
            .map(|(n, t, _)| Field::new(*n, t.clone(), true))
            .collect(),
    );
    let batch =
        RecordBatch::try_new(schema.clone(), columns.into_iter().map(|c| c.2).collect()).unwrap();
    ctx.register_table(
        "g",
        Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap()),
    )
    .unwrap();
    ctx
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Runtime::new().unwrap()
}

/// The plan GQE would receive.
fn plan(ctx: &SessionContext, sql: &str) -> datafusion::common::Result<LogicalPlan> {
    runtime().block_on(async { gqe_plan(plan_sql(ctx, sql).await?) })
}

/// The rows of GQE's plan of `sql`, through Substrait and DataFusion, columns joined by `|`, NULL
/// as `NULL`.
fn execute(ctx: &SessionContext, sql: &str) -> Vec<String> {
    let batches = runtime()
        .block_on(async {
            let plan = gqe_plan(plan_sql(ctx, sql).await?)?;
            let substrait = to_substrait_plan(&plan, &ctx.state())?;
            let plan = from_substrait_plan(&ctx.state(), &substrait).await?;
            ctx.execute_logical_plan(plan).await?.collect().await
        })
        .unwrap();
    let mut rows = vec![];
    for batch in batches {
        for i in 0..batch.num_rows() {
            let row: Vec<String> = batch
                .columns()
                .iter()
                .map(|c| match c.is_null(i) {
                    true => "NULL".to_string(),
                    false => array_value_to_string(c, i).unwrap(),
                })
                .collect();
            rows.push(row.join("|"));
        }
    }
    rows
}

/// Whether `plan` (any depth) has an aggregate or window function named `name`.
fn has_function(plan: &LogicalPlan, name: &str) -> bool {
    let mut found = false;
    plan.apply_with_subqueries(|node| {
        node.apply_expressions(|e| {
            e.apply(|x| {
                let hit = match x {
                    Expr::AggregateFunction(f) => f.func.name() == name,
                    Expr::WindowFunction(f) => f.fun.name() == name,
                    _ => false,
                };
                if hit {
                    found = true;
                    return Ok(TreeNodeRecursion::Stop);
                }
                Ok(TreeNodeRecursion::Continue)
            })
        })
    })
    .unwrap();
    found
}

/// The recursive bidirectional search of SNB bi-19 (`shorts`), `w` its weight column and
/// `static_term_guard` the condition of its static rows (bi-20: a path exists).
fn shorts(zero: &str, weight: &str, static_term_guard: &str) -> String {
    format!(
        "shorts (dir, gsrc, dst, w, dead, iter) AS ((SELECT false, f, f, {zero}, false, 0 FROM srcs \
         {static_term_guard} UNION ALL SELECT true, t, t, {zero}, false, 0 FROM dsts \
         {static_term_guard}) UNION ALL (WITH ss AS (SELECT * FROM shorts), toExplore AS (SELECT * \
         FROM ss WHERE dead = false ORDER BY w LIMIT 2), newPoints (dir, gsrc, dst, w, dead) AS \
         (SELECT e.dir, e.gsrc AS gsrc, p.dst AS dst, e.w + p.{weight} AS w, false AS dead FROM g AS \
         p JOIN toExplore AS e ON (e.dst = p.src) UNION ALL SELECT dir, gsrc, dst, w, dead OR EXISTS \
         (SELECT * FROM toExplore AS e WHERE e.dir = o.dir AND e.gsrc = o.gsrc AND e.dst = o.dst) \
         FROM ss AS o), fullTable AS (SELECT DISTINCT ON (dir, gsrc, dst) dir, gsrc, dst, w, dead \
         FROM newPoints ORDER BY dir, gsrc, dst, w, dead DESC), found AS (SELECT min(l.w + r.w) AS \
         w FROM fullTable AS l, fullTable AS r WHERE l.dir = false AND r.dir = true AND l.dst = \
         r.dst) SELECT dir, gsrc, dst, w, dead OR (coalesce(t.w > (SELECT f.w / 2 FROM found AS f), \
         false)), e.iter + 1 AS iter FROM fullTable AS t, (SELECT iter FROM toExplore LIMIT 1) AS \
         e))"
    )
}

/// The results of a search: the shortest paths found in the last iteration.
const RESULTS: &str =
    "ss (dir, gsrc, dst, w, iter) AS (SELECT dir, gsrc, dst, w, iter FROM shorts \
                       WHERE iter = (SELECT max(iter) FROM shorts)), results (f, t, w) AS (SELECT \
                       l.gsrc, r.gsrc, min(l.w + r.w) FROM ss AS l, ss AS r WHERE l.dir = false \
                       AND r.dir = true AND l.dst = r.dst GROUP BY l.gsrc, r.gsrc)";

/// SNB bi-19's shape: DOUBLE weights, sources and destinations from the table.
fn bi19() -> String {
    format!(
        "WITH RECURSIVE srcs (f) AS (SELECT DISTINCT src FROM g WHERE src = 1), dsts (t) AS \
         (SELECT DISTINCT dst FROM g WHERE dst = 6), {}, {RESULTS} SELECT * FROM results WHERE w = \
         (SELECT min(w) FROM results) ORDER BY f, t",
        shorts("0::DOUBLE PRECISION", "w", "")
    )
}

/// SNB bi-20's shape: INTEGER weights added to the BIGINT `0` of the static term, a FROM-less
/// source, and a FROM-less `SELECT 1 WHERE EXISTS (...)` over a recursive UNION (distinct)
/// reachability CTE.
fn bi20(destinations: &str) -> String {
    format!(
        "WITH RECURSIVE srcs (f) AS (SELECT 1::BIGINT), dsts (t) AS (SELECT DISTINCT dst FROM g \
         WHERE {destinations}), anyPath (pos) AS (SELECT f FROM srcs UNION (WITH ss AS (SELECT pos \
         FROM anyPath) SELECT dst FROM ss, g WHERE pos = src AND NOT EXISTS (SELECT 1 FROM ss, dsts \
         WHERE ss.pos = dsts.t))), pathExists AS (SELECT 1 WHERE EXISTS (SELECT 1 FROM anyPath AS \
         ss, dsts WHERE ss.pos = dsts.t)), {}, {RESULTS} SELECT t, w FROM results WHERE w = (SELECT \
         min(w) FROM results) ORDER BY t LIMIT 20",
        shorts("0", "iw", "WHERE EXISTS (SELECT 1 FROM pathExists)")
    )
}

/// The searches plan with F23b's ROW_NUMBER for the DISTINCT ON (DuckDB 1.5.6: `1|6|7.25`,
/// `6|7` and no row); so do a DISTINCT ON ordered by a DOUBLE column and one over a VALUES list of
/// literals, which return DuckDB's rows.
#[test]
fn recursive_searches_plan_through_the_guard() {
    let ctx = context();
    let cases: Vec<(&str, String, Option<&[&str]>)> = vec![
        ("bi19_shape", bi19(), None),
        ("bi20_shape", bi20("dst IN (5, 6)"), None),
        ("bi20_no_path", bi20("dst = 7"), None),
        (
            "double_order_key",
            "SELECT DISTINCT ON (src) src, dst, w FROM g ORDER BY src, w".to_string(),
            Some(&["1|3|0.25", "2|4|2.0", "3|2|0.5", "4|5|1.0", "5|6|0.75"]),
        ),
        (
            "values_source",
            "WITH v (k) AS (VALUES (1), (3)) SELECT DISTINCT ON (g.src) g.src, g.w FROM g JOIN v ON \
             v.k = g.src ORDER BY g.src, g.w DESC"
                .to_string(),
            Some(&["1|1.5", "3|7.0"]),
        ),
    ];
    let mut wrong = vec![];
    for (name, sql, expected) in cases {
        let planned = match plan(&ctx, &sql) {
            Ok(p) => p,
            Err(e) => {
                wrong.push(format!("{name}: {e}"));
                continue;
            }
        };
        if has_function(&planned, "first_value") || !has_function(&planned, "row_number") {
            wrong.push(format!(
                "{name}: not a ROW_NUMBER:\n{}",
                planned.display_indent()
            ));
            continue;
        }
        let Some(expected) = expected else { continue };
        let rows = execute(&ctx, &sql);
        if rows != expected {
            wrong.push(format!("{name}: {rows:?} != {expected:?}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Still refused: a query over work tables and literals only (no load-manifest table), a truth
/// key with a comparison that may be NULL (no `coalesce(..., false)`), a DOUBLE order key from a
/// DOUBLE aggregate, and a VALUES list with a value that is not an integer or boolean literal.
#[test]
fn recursive_searches_outside_the_guard_are_refused() {
    let ctx = context();
    let nullable = bi19().replace(
        "dead OR (coalesce(t.w > (SELECT f.w / 2 FROM found AS f), false))",
        "dead OR t.w > (SELECT f.w / 2 FROM found AS f)",
    );
    assert_ne!(nullable, bi19());
    let cases: Vec<(&str, String, &str)> = vec![
        (
            "no_table",
            "WITH RECURSIVE t (n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM t WHERE n < 3) SELECT \
             DISTINCT ON (n) n FROM t ORDER BY n"
                .to_string(),
            "a query without a table",
        ),
        ("nullable_truth", nullable, "the predicate"),
        (
            "aggregate_order_key",
            "WITH s AS (SELECT src, max(w) AS m FROM g GROUP BY src) SELECT DISTINCT ON (src) src, \
             m FROM s ORDER BY src, m"
                .to_string(),
            "ordered windows only as RANK or ROW_NUMBER",
        ),
        (
            "values_expression",
            "WITH v (k, d) AS (VALUES (1, DATE '2020-01-01'), (3, DATE '2020-01-02')) SELECT \
             DISTINCT ON (g.src) g.src, g.w FROM g JOIN v ON v.k = g.src ORDER BY g.src, g.w DESC"
                .to_string(),
            "without a load-manifest table",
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
