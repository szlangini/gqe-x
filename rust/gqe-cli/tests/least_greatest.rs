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

//! F27e (design `F27-RECURSIVE-CTE.md` §12, SNB bi-15a/b): `least` and `greatest`, joins on
//! computed keys and an INT64 plus an integer literal.
//!
//! - `least(a, b, ...)` and `greatest(...)` of keys of one class (signed integers of any width,
//!   DATE, TIMESTAMP, VARCHAR): the smallest (largest) non-NULL argument, NULL if all are NULL, as
//!   in DuckDB. GQE has no such function; gqe-cli writes nested CASEs. A DOUBLE argument is refused.
//! - An outer, semi or anti join on computed keys (bi-15's `LEFT JOIN mm ON least(...) = mm.src
//!   AND greatest(...) = mm.dst`): GQE hashes only bare-column keys, and its keyless join takes
//!   INNER joins only. gqe-cli computes the keys in projections below the join.
//! - `coalesce(w, 0) + 10` of a SUM of integers `w` (HUGEINT in DuckDB): plus or minus an integer
//!   literal of at most 2^31. Other integers plus a literal stay refused (framework r4: DuckDB
//!   raises on an overflow where GQE wraps).
//!
//! The cases execute through Substrait and DataFusion; their expected rows come from DuckDB 1.5.6
//! over the same tables and SQL (test/resource/gqex_tpch_sf0.01/f27e_least_greatest_duckdb.py).
//! bi-15's recursive search is planned here and executed by ExecutesWeightedSearches
//! (flight_sql_tpch_test.cpp).

use std::sync::Arc;

use datafusion::arrow::array::StringArray;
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

const MANIFEST: &str = r#"{"format": "gqe-x/load_manifest/3", "tables": [
  {"gqe_name": "k", "columns": [
    {"name": "i", "duckdb_type": "INTEGER", "gqe_type": "INTEGER", "export_expr": "\"i\"", "rule": null},
    {"name": "a", "duckdb_type": "BIGINT", "gqe_type": "BIGINT", "export_expr": "\"a\"", "rule": null},
    {"name": "b", "duckdb_type": "BIGINT", "gqe_type": "BIGINT", "export_expr": "\"b\"", "rule": null},
    {"name": "s", "duckdb_type": "VARCHAR", "gqe_type": "VARCHAR", "export_expr": "\"s\"", "rule": null},
    {"name": "t", "duckdb_type": "VARCHAR", "gqe_type": "VARCHAR", "export_expr": "\"t\"", "rule": null},
    {"name": "d", "duckdb_type": "DOUBLE", "gqe_type": "DOUBLE", "export_expr": "\"d\"", "rule": null}]},
  {"gqe_name": "m", "columns": [
    {"name": "src", "duckdb_type": "BIGINT", "gqe_type": "BIGINT", "export_expr": "\"src\"", "rule": null},
    {"name": "dst", "duckdb_type": "BIGINT", "gqe_type": "BIGINT", "export_expr": "\"dst\"", "rule": null},
    {"name": "n", "duckdb_type": "BIGINT", "gqe_type": "BIGINT", "export_expr": "\"n\"", "rule": null}]}]}"#;

fn register(ctx: &SessionContext, table: &str, columns: Vec<(&str, DataType, ArrayRef)>) {
    let server = Schema::new(
        columns
            .iter()
            .map(|(n, t, _)| Field::new(*n, t.clone(), true))
            .collect::<Vec<_>>(),
    );
    let schema = gqe_cli::l2::L2Types::from_manifest(MANIFEST)
        .unwrap()
        .server_table(table, &server)
        .unwrap()
        .unwrap();
    let schema: SchemaRef = Arc::new(gqe_cli::client::all_nullable(&schema));
    let batch =
        RecordBatch::try_new(schema.clone(), columns.into_iter().map(|c| c.2).collect()).unwrap();
    ctx.register_table(
        table,
        Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap()),
    )
    .unwrap();
}

/// k: (1, 1, 2, 'x', 'y', 1.5), (2, 5, 3, 'b', 'a', 2.5), (3, 4, 4, 'm', 'm', 0.5),
/// (4, NULL, 7, NULL, 'q', NULL), (5, 8, NULL, 'r', NULL, 1.0), (6, NULL, NULL, NULL, NULL, 3.0),
/// (7, 6, 2, 'zz', 'z', 0.0); m: (1, 2, 10), (3, 5, 20), (4, 4, 30), (2, 6, 40), (7, 7, 50),
/// (9, 1, 60).
fn context() -> SessionContext {
    let ctx = SessionContext::new_with_config(SessionConfig::new());
    gqe_cli::functions::register_gqe_functions(&ctx);
    let text = |v: Vec<Option<&str>>| -> ArrayRef { Arc::new(StringArray::from(v)) };
    register(
        &ctx,
        "k",
        vec![
            (
                "i",
                DataType::Int32,
                Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5, 6, 7])),
            ),
            (
                "a",
                DataType::Int64,
                Arc::new(Int64Array::from(vec![
                    Some(1),
                    Some(5),
                    Some(4),
                    None,
                    Some(8),
                    None,
                    Some(6),
                ])),
            ),
            (
                "b",
                DataType::Int64,
                Arc::new(Int64Array::from(vec![
                    Some(2),
                    Some(3),
                    Some(4),
                    Some(7),
                    None,
                    None,
                    Some(2),
                ])),
            ),
            (
                "s",
                DataType::Utf8,
                text(vec![
                    Some("x"),
                    Some("b"),
                    Some("m"),
                    None,
                    Some("r"),
                    None,
                    Some("zz"),
                ]),
            ),
            (
                "t",
                DataType::Utf8,
                text(vec![
                    Some("y"),
                    Some("a"),
                    Some("m"),
                    Some("q"),
                    None,
                    None,
                    Some("z"),
                ]),
            ),
            (
                "d",
                DataType::Float64,
                Arc::new(Float64Array::from(vec![
                    Some(1.5),
                    Some(2.5),
                    Some(0.5),
                    None,
                    Some(1.0),
                    Some(3.0),
                    Some(0.0),
                ])),
            ),
        ],
    );
    register(
        &ctx,
        "m",
        vec![
            (
                "src",
                DataType::Int64,
                Arc::new(Int64Array::from(vec![1, 3, 4, 2, 7, 9])),
            ),
            (
                "dst",
                DataType::Int64,
                Arc::new(Int64Array::from(vec![2, 5, 4, 6, 7, 1])),
            ),
            (
                "n",
                DataType::Int64,
                Arc::new(Int64Array::from(vec![10, 20, 30, 40, 50, 60])),
            ),
        ],
    );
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
        .unwrap_or_else(|e| panic!("{sql}: {e}"));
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

/// Whether `plan` (any depth) calls `least` or `greatest`.
fn calls_least_or_greatest(plan: &LogicalPlan) -> bool {
    let mut found = false;
    plan.apply_with_subqueries(|node| {
        node.apply_expressions(|e| {
            e.apply(|x| {
                if let Expr::ScalarFunction(f) = x
                    && matches!(f.name(), "least" | "greatest")
                {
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

/// The number of joins of `plan` (any depth) with a key that is not a bare column, and of joins
/// on computed key columns.
fn join_keys(plan: &LogicalPlan) -> (usize, usize) {
    let (mut computed, mut lowered) = (0, 0);
    plan.apply_with_subqueries(|node| {
        if let LogicalPlan::Join(join) = node {
            for (l, r) in &join.on {
                for key in [l, r] {
                    match key {
                        Expr::Column(c) if c.name.starts_with("__gqe_join_key_") => lowered += 1,
                        Expr::Column(_) => {}
                        _ => computed += 1,
                    }
                }
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .unwrap();
    (computed, lowered)
}

const TWO: &str = "SELECT i, least(a, b) AS l, greatest(a, b) AS g, least(s, t) AS ls, \
                   greatest(s, t) AS gs FROM k ORDER BY i";
const LEFT_JOIN: &str = "SELECT k.i, m.n FROM k LEFT JOIN m ON least(k.a, k.b) = m.src AND \
                         greatest(k.a, k.b) = m.dst ORDER BY k.i";

#[test]
fn least_and_greatest_execute_as_in_duckdb() {
    let ctx = context();
    let cases: [(&str, &str, &[&str]); 10] = [
        (
            "two",
            TWO,
            &[
                "1|1|2|x|y",
                "2|3|5|a|b",
                "3|4|4|m|m",
                "4|7|7|q|q",
                "5|8|8|r|r",
                "6|NULL|NULL|NULL|NULL",
                "7|2|6|z|zz",
            ],
        ),
        (
            "three",
            "SELECT i, least(a, b, i) AS l, greatest(b, i, a) AS g FROM k ORDER BY i",
            &[
                "1|1|2", "2|2|5", "3|3|4", "4|4|7", "5|5|8", "6|6|6", "7|2|7",
            ],
        ),
        (
            "left_join",
            LEFT_JOIN,
            &["1|10", "2|20", "3|30", "4|50", "5|NULL", "6|NULL", "7|40"],
        ),
        (
            "left_join_sum",
            "SELECT k.i, m.n FROM k LEFT JOIN m ON k.a + 1 = m.src ORDER BY k.i, m.n",
            &[
                "1|40", "2|NULL", "3|NULL", "4|NULL", "5|60", "6|NULL", "7|50",
            ],
        ),
        (
            "right_join",
            "SELECT k.i, m.n FROM k RIGHT JOIN m ON least(k.a, k.b) = m.src AND greatest(k.a, \
             k.b) = m.dst ORDER BY m.n",
            &["1|10", "2|20", "3|30", "7|40", "4|50", "NULL|60"],
        ),
        (
            "semi",
            "SELECT i FROM k WHERE EXISTS (SELECT 1 FROM m WHERE m.src = least(k.a, k.b)) ORDER \
             BY i",
            &["1", "2", "3", "4", "7"],
        ),
        (
            "anti",
            "SELECT i FROM k WHERE NOT EXISTS (SELECT 1 FROM m WHERE m.src = greatest(k.a, k.b)) \
             ORDER BY i",
            &["2", "5", "6", "7"],
        ),
        (
            "bi15_weights",
            "SELECT k.i, 10::DOUBLE PRECISION / (coalesce(x.w, 0) + 10) AS w FROM k LEFT JOIN \
             (SELECT least(src, dst) AS lo, greatest(src, dst) AS hi, sum(n) AS w FROM m GROUP BY \
             lo, hi) AS x ON least(k.a, k.b) = x.lo AND greatest(k.a, k.b) = x.hi ORDER BY k.i",
            &[
                "1|0.5",
                "2|0.3333333333333333",
                "3|0.25",
                "4|0.16666666666666666",
                "5|1.0",
                "6|1.0",
                "7|0.2",
            ],
        ),
        // A sort key of a SUM of integers plus a literal (bi-15's `coalesce(w, 0) + 10`):
        // HUGEINT in DuckDB.
        (
            "sum_plus_literal",
            "SELECT b, coalesce(sum(a), 0) + 10 AS s FROM k GROUP BY b ORDER BY coalesce(sum(a), \
             0) + 10, b",
            &["7|10", "4|14", "3|15", "2|17", "NULL|18"],
        ),
        // A SUM plus a column plus a literal: HUGEINT + BIGINT + 10 in DuckDB, admitted (the sum
        // of two integers is the base grammar; an overflow is class B).
        (
            "sum_plus_column_plus_literal",
            "SELECT b, sum(a) + b + 10 AS s FROM k GROUP BY b ORDER BY sum(a) + b + 10, b",
            &["3|18", "4|18", "2|19", "7|NULL", "NULL|NULL"],
        ),
    ];
    let mut wrong = vec![];
    for (name, sql, expected) in cases {
        let plan = plan(&ctx, sql).unwrap_or_else(|e| panic!("{name}: {e}"));
        if calls_least_or_greatest(&plan) {
            wrong.push(format!(
                "{name}: GQE's plan calls least or greatest\n{plan}"
            ));
        }
        let (computed, _) = join_keys(&plan);
        if computed > 0 {
            wrong.push(format!("{name}: a join on a computed key\n{plan}"));
        }
        let rows = execute(&ctx, sql);
        if rows != expected {
            wrong.push(format!("{name}: {rows:?}, DuckDB {expected:?}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The LEFT join's keys `least(k.a, k.b)` and `greatest(k.a, k.b)` are columns of a projection
/// below the join; an INNER join keeps its computed key (GQE's conditional join).
#[test]
fn outer_join_keys_are_computed_below_the_join() {
    let ctx = context();
    let lowered = plan(&ctx, LEFT_JOIN).unwrap();
    assert_eq!(join_keys(&lowered), (0, 2), "{lowered}");
    let inner = plan(
        &ctx,
        "SELECT k.i, m.n FROM k JOIN m ON least(k.a, k.b) = m.src ORDER BY k.i",
    )
    .unwrap();
    assert_eq!(join_keys(&inner).1, 0, "{inner}");
}

/// SNB bi-15's search (its `mm` and `path` over k) plans; ExecutesWeightedSearches runs it.
#[test]
fn bi15_search_plans() {
    let ctx = context();
    let sql = "WITH RECURSIVE srcs (f) AS (SELECT 1::BIGINT), dsts (t) AS (SELECT 6::BIGINT), mm \
               AS (SELECT least(x.a, y.a) AS src, greatest(x.a, y.a) AS dst, sum(CASE WHEN x.s IS \
               NULL THEN 10 ELSE 5 END) AS w FROM k AS pp, k AS x, k AS y WHERE pp.a = x.a AND \
               pp.b = y.a AND y.b = x.a GROUP BY src, dst), path (src, dst, w) AS (SELECT pp.a, \
               pp.b, 10::DOUBLE PRECISION / (coalesce(w, 0) + 10) FROM k AS pp LEFT JOIN mm ON \
               least(pp.a, pp.b) = mm.src AND greatest(pp.a, pp.b) = mm.dst), \
               shorts (dir, gsrc, dst, w, dead, iter) AS ((SELECT false, f, f, 0::DOUBLE \
               PRECISION, false, 0 FROM srcs UNION ALL SELECT true, t, t, 0::DOUBLE PRECISION, \
               false, 0 FROM dsts) UNION ALL (WITH ss AS (SELECT * FROM shorts), toExplore AS \
               (SELECT * FROM ss WHERE dead = false ORDER BY w LIMIT 2), newPoints (dir, gsrc, \
               dst, w, dead) AS (SELECT e.dir, e.gsrc AS gsrc, p.dst AS dst, e.w + p.w AS w, false \
               AS dead FROM path AS p JOIN toExplore AS e ON (e.dst = p.src) UNION ALL SELECT dir, \
               gsrc, dst, w, dead OR EXISTS (SELECT * FROM toExplore AS e WHERE e.dir = o.dir AND \
               e.gsrc = o.gsrc AND e.dst = o.dst) FROM ss AS o), fullTable AS (SELECT DISTINCT ON \
               (dir, gsrc, dst) dir, gsrc, dst, w, dead FROM newPoints ORDER BY dir, gsrc, dst, w, \
               dead DESC), found AS (SELECT min(l.w + r.w) AS w FROM fullTable AS l, fullTable AS \
               r WHERE l.dir = false AND r.dir = true AND l.dst = r.dst) SELECT dir, gsrc, dst, w, \
               dead OR (coalesce(t.w > (SELECT f.w / 2 FROM found AS f), false)), e.iter + 1 AS \
               iter FROM fullTable AS t, (SELECT iter FROM toExplore LIMIT 1) AS e)), ss (dir, \
               gsrc, dst, w, iter) AS (SELECT dir, gsrc, dst, w, iter FROM shorts WHERE iter = \
               (SELECT max(iter) FROM shorts)), results (f, t, w) AS (SELECT l.gsrc, r.gsrc, \
               min(l.w + r.w) FROM ss AS l, ss AS r WHERE l.dir = false AND r.dir = true AND \
               l.dst = r.dst GROUP BY l.gsrc, r.gsrc) SELECT coalesce(min(w), -1) FROM results";
    let plan = plan(&ctx, sql).unwrap_or_else(|e| panic!("{e}"));
    assert!(!calls_least_or_greatest(&plan), "{plan}");
    assert_eq!(join_keys(&plan).0, 0, "{plan}");
}

#[test]
fn least_greatest_and_literal_sums_outside_the_scope_are_refused() {
    let ctx = context();
    let cases = [
        // A DOUBLE: NaN and -0.0 compare unlike DuckDB's.
        (
            "double",
            "SELECT i FROM k ORDER BY least(d, 1.0), i",
            "GQE supports least only of",
        ),
        // An INTEGER plus a literal: INT32 in GQE, BIGINT in DuckDB (adversarial r4).
        (
            "narrow_sum",
            "SELECT i FROM k ORDER BY i + 1",
            "computed sort key over 1",
        ),
        // A BIGINT plus a literal: DuckDB raises on an overflow, GQE wraps (framework r4).
        (
            "bigint_sum",
            "SELECT i FROM k ORDER BY coalesce(a, 0) + 10, i",
            "computed sort key over 10",
        ),
        // A SUM cast to BIGINT plus a literal: BIGINT in DuckDB, which raises on an overflow.
        (
            "cast_sum",
            "SELECT b FROM k GROUP BY b ORDER BY CAST(sum(a) AS BIGINT) + 10, b",
            "computed sort key",
        ),
        // Arguments of two type families (DuckDB: "Cannot combine types of BIGINT and VARCHAR").
        (
            "mixed_family",
            "SELECT least(a, s) AS x FROM k",
            "one type family",
        ),
        // A computed DOUBLE key of a LEFT and of an anti join: bit equality is not DuckDB's
        // (-0.0 = 0.0, NaN = NaN).
        (
            "double_left_join",
            "SELECT k.i, m.n FROM k LEFT JOIN m ON k.d + 1.0 = CAST(m.n AS DOUBLE) ORDER BY k.i",
            "its hash join compares bits",
        ),
        (
            "double_anti_join",
            "SELECT i FROM k WHERE NOT EXISTS (SELECT 1 FROM m WHERE CAST(m.n AS DOUBLE) = k.d / \
             2.0) ORDER BY i",
            "its hash join compares bits",
        ),
        // A literal beyond 2^31.
        (
            "large_literal",
            "SELECT b FROM k GROUP BY b ORDER BY coalesce(sum(a), 0) + 3000000000, b",
            "3000000000",
        ),
    ];
    let mut wrong = vec![];
    for (name, sql, reason) in cases {
        match plan(&ctx, sql) {
            Ok(plan) => wrong.push(format!("{name}: planned\n{plan}")),
            Err(e) if !e.to_string().contains(reason) => wrong.push(format!("{name}: {e}")),
            Err(_) => {}
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Computed keys on both sides, a join filter and a USING join (INTEGER `x.i` with BIGINT `y.i`:
/// the analyzer casts `x.i`, a computed key): the client's schema holds the written columns only
/// (no `__gqe_join_key_<n>`), and the rows are DuckDB's.
#[test]
fn computed_keys_leave_the_output_schema_unchanged() {
    let ctx = context();
    let sql = "SELECT * FROM (SELECT i, a, b FROM k) AS x LEFT JOIN (SELECT src AS i, n AS yn \
               FROM m) AS y USING (i) LEFT JOIN m AS z ON least(x.a, x.b) = \
               greatest(z.src, z.dst) AND z.n > 10 ORDER BY x.i, z.n";
    let plan = plan(&ctx, sql).unwrap_or_else(|e| panic!("{e}"));
    let names: Vec<&str> = plan
        .schema()
        .fields()
        .iter()
        .map(|f| f.name().as_str())
        .collect();
    assert_eq!(names, ["i", "a", "b", "yn", "src", "dst", "n"], "{plan}");
    assert_eq!(join_keys(&plan).0, 0, "{plan}");
    assert_eq!(
        execute(&ctx, sql),
        [
            "1|1|2|10|NULL|NULL|NULL",
            "2|5|3|40|NULL|NULL|NULL",
            "3|4|4|20|4|4|30",
            "4|NULL|7|30|7|7|50",
            "5|8|NULL|NULL|NULL|NULL|NULL",
            "6|NULL|NULL|NULL|NULL|NULL|NULL",
            "7|6|2|50|NULL|NULL|NULL",
        ]
    );
}
