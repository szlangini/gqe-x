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

//! F23b (design `F23-SEMI-FIRSTVALUE.md`, "(b) F23b implementation design"): DataFusion plans
//! `SELECT DISTINCT ON (k) ... ORDER BY k, o` as ordered `first_value` aggregates, which GQE
//! refused ("first_value with ORDER BY"; SNB bi-14a/b). GQE plans it as F19a's ordered
//! `ROW_NUMBER() OVER (PARTITION BY k ORDER BY k, o) = 1`, whose (PARTITION BY, ORDER BY) tuples
//! the engine checks for uniqueness on the GPU. The keys pass F19a's guard (grammar keys); a
//! DISTINCT ON without ORDER BY (DuckDB: any row) is refused.
//!
//! The expected rows come from DuckDB 1.5.6 over the same tables and SQL.

use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray};
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::datasource::MemTable;
use datafusion::logical_expr::{Expr, LogicalPlan};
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

/// DISTINCT ON plans as a ROW_NUMBER window (no `first_value` remains) and returns DuckDB's rows:
/// NULL ON keys, a DESC order key, a VARCHAR ON key with NULL, two ON keys, a select list without
/// the ON key, in a CTE under an outer ORDER BY (bi-14's shape) and over a LEFT JOIN.
#[test]
fn distinct_on_plans_as_row_number() {
    let ctx = context();
    let cases: [(&str, &str, &[&str]); 6] = [
        (
            "by_key",
            "SELECT DISTINCT ON (k) k, v, s FROM l ORDER BY k, v DESC",
            &["0|60|e", "1|50|a", "2|20|b", "3|40|NULL", "4|-1|d", "NULL|30|c"],
        ),
        (
            "varchar_on",
            "SELECT DISTINCT ON (s) s, k, v FROM l ORDER BY s, k, v",
            &["a|1|10", "b|2|20", "c|NULL|30", "d|4|-1", "e|0|60", "NULL|3|40"],
        ),
        (
            "two_on",
            "SELECT DISTINCT ON (k, s) k, s, v FROM l ORDER BY k, s, v DESC",
            &["0|e|60", "1|a|50", "2|b|20", "3|NULL|40", "4|d|-1", "NULL|c|30"],
        ),
        (
            "not_selected",
            "SELECT DISTINCT ON (k) v FROM l ORDER BY k, v",
            &["60", "10", "20", "40", "-1", "30"],
        ),
        (
            "cte_outer",
            "WITH c AS (SELECT DISTINCT ON (r.s) r.s, r.w, l.v FROM r JOIN l ON l.k = r.k ORDER BY \
             r.s, r.w DESC, l.v) SELECT s, w, v FROM c ORDER BY v DESC NULLS LAST, s",
            &["NULL|6|20", "a|2|10"],
        ),
        (
            "left_join",
            "WITH c AS (SELECT l.k, l.v, coalesce(x.n, 0) AS n FROM l LEFT JOIN (SELECT k, count(*) \
             AS n FROM r GROUP BY k) AS x ON x.k = l.k) SELECT DISTINCT ON (k) k, n, v FROM c ORDER \
             BY k, n DESC, v",
            &["0|0|60", "1|2|10", "2|1|20", "3|1|40", "4|0|-1", "NULL|0|30"],
        ),
    ];
    let mut wrong = vec![];
    for (name, sql, expected) in cases {
        match plan(&ctx, sql) {
            Ok(p) => {
                if has_function(&p, "first_value") || !has_function(&p, "row_number") {
                    wrong.push(format!("{name}: not a ROW_NUMBER:\n{}", p.display_indent()));
                    continue;
                }
            }
            Err(e) => {
                wrong.push(format!("{name}: {e}"));
                continue;
            }
        }
        match execute(&ctx, sql) {
            Ok(rows) if rows == expected => {}
            Ok(rows) => wrong.push(format!("{name}: {rows:?} != {expected:?}")),
            Err(e) => wrong.push(format!("{name}: {e}")),
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Refused: a DISTINCT ON without ORDER BY (DuckDB returns any row of each group), an order key
/// outside the grammar (a DOUBLE aggregate), and an ordered `first_value` that is not a DISTINCT ON.
#[test]
fn distinct_on_outside_the_row_number_shape_is_refused() {
    let ctx = context();
    let cases = [
        (
            "no_order_by",
            "SELECT DISTINCT ON (k) k, v FROM l",
            "DISTINCT ON only with an ORDER BY",
        ),
        // F27b admits a DOUBLE order key, which the engine checks on the GPU, but not one computed
        // by a DOUBLE aggregate.
        (
            "double_aggregate_order_key",
            "WITH m AS (SELECT k, max(x) AS x FROM l GROUP BY k) SELECT DISTINCT ON (k) k FROM m \
             ORDER BY k, x",
            "ordered windows only as RANK or ROW_NUMBER",
        ),
        (
            "first_value_aggregate",
            "SELECT k, first_value(v ORDER BY v) AS f FROM l GROUP BY k",
            "first_value with ORDER BY",
        ),
    ];
    let mut wrong = vec![];
    for (name, sql, reason) in cases {
        match plan(&ctx, sql) {
            Ok(_) => wrong.push(format!("{name}: planned")),
            Err(e) if !e.to_string().contains(reason) => wrong.push(format!("{name}: {e}")),
            Err(_) => {}
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// F23b (bi-14a/b): a CASE predicate that is a truth value both engines compute alike: a column
/// of boolean literals through a UNION (bi-14's `Flipped`), EXISTS and NOT EXISTS (F25b's marks),
/// and a boolean literal from the NULL side of a LEFT JOIN (NULL: the ELSE branch in both). The
/// CASE is in the lineage of the ROW_NUMBER keys, so the guard traces it.
#[test]
fn distinct_on_keys_through_boolean_case_predicates() {
    let ctx = context();
    let cases: [(&str, &str, &[&str]); 4] = [
        (
            "bool_union",
            "WITH p AS (SELECT k AS a, v AS b, false AS f FROM l UNION ALL SELECT v AS a, k AS b, \
             true AS f FROM l), s AS (SELECT CASE WHEN f THEN b ELSE a END AS a1, CASE WHEN f THEN \
             a ELSE b END AS b1, sum(CASE WHEN f THEN 1 ELSE 10 END) AS n FROM p GROUP BY 1, 2) \
             SELECT DISTINCT ON (a1) a1, b1, n FROM s ORDER BY a1, n DESC, b1",
            &["0|60|11", "1|10|11", "2|20|11", "3|40|11", "4|-1|11", "NULL|30|11"],
        ),
        (
            "exists",
            "WITH s AS (SELECT k, v, CASE WHEN EXISTS (SELECT 1 FROM r WHERE r.k = l.k) THEN 1 \
             ELSE 0 END AS e FROM l) SELECT DISTINCT ON (e) e, k, v FROM s ORDER BY e, v DESC",
            &["0|0|60", "1|1|50"],
        ),
        (
            "not_exists",
            "WITH s AS (SELECT k, v, CASE WHEN NOT EXISTS (SELECT 1 FROM r WHERE r.k = l.k AND r.w \
             > 1) THEN 1 ELSE 0 END AS e FROM l) SELECT DISTINCT ON (e) e, k, v FROM s ORDER BY e, v",
            &["0|1|10", "1|4|-1"],
        ),
        (
            "outer_null",
            "WITH s AS (SELECT l.k, l.v, CASE WHEN x.hit THEN 1 ELSE 0 END AS e FROM l LEFT JOIN \
             (SELECT k, true AS hit FROM r GROUP BY k) AS x ON x.k = l.k) SELECT DISTINCT ON (e) e, \
             k, v FROM s ORDER BY e, v",
            &["0|4|-1", "1|1|10"],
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

/// A boolean column computed by an expression outside the truth grammar (here a DOUBLE
/// comparison) stays refused as a CASE predicate of a ROW_NUMBER key.
#[test]
fn distinct_on_keys_through_other_boolean_columns_are_refused() {
    let ctx = context();
    let sql = "WITH s AS (SELECT k, v, x > 30.0 AS f FROM l) SELECT DISTINCT ON (k) k, v FROM s \
               ORDER BY k, CASE WHEN f THEN v ELSE 0 END";
    match plan(&ctx, sql) {
        Ok(p) => panic!("planned:\n{}", p.display_indent()),
        Err(e) => assert!(e.to_string().contains("whose predicate holds"), "{e}"),
    }
}

/// F27-U (SNB bi-15a/b, bi-20b): a DISTINCT ON whose select items are all ON or ORDER BY
/// expressions reads the distinct rows of those keys, so rows that tie on every key (identical in
/// the output, whichever DuckDB keeps) no longer make the engine's ROW_NUMBER raise. Ties of
/// identical rows over BIGINT and VARCHAR keys, over a DOUBLE order key (whose NaN, infinities
/// and -0.0 the engine refuses on the GPU), and an aliased select item; DuckDB's rows.
#[test]
fn distinct_on_over_identical_rows_reads_distinct_keys() {
    let ctx = context();
    let cases: [(&str, &str, &[&str]); 3] = [
        (
            "varchar_ties",
            "SELECT DISTINCT ON (k) k, s FROM l ORDER BY k, s",
            &["0|e", "1|a", "2|b", "3|NULL", "4|d", "NULL|c"],
        ),
        (
            "double_ties",
            "SELECT DISTINCT ON (k) k, x FROM (SELECT k, x FROM l UNION ALL SELECT k, x FROM l) AS \
             u ORDER BY k, x DESC",
            &["0|90.0", "1|75.0", "2|30.0", "3|60.0", "4|-1.5", "NULL|45.0"],
        ),
        (
            "aliased",
            "SELECT DISTINCT ON (s) s AS t FROM l ORDER BY s",
            &["a", "b", "c", "d", "e", "NULL"],
        ),
    ];
    let mut wrong = vec![];
    for (name, sql, expected) in cases {
        match plan(&ctx, sql) {
            Ok(p) if !p.display_indent().to_string().contains("__gqe_distinct_on_key_0") => {
                wrong.push(format!("{name}: no distinct keys:\n{}", p.display_indent()));
                continue;
            }
            Ok(_) => {}
            Err(e) => {
                wrong.push(format!("{name}: {e}"));
                continue;
            }
        }
        match execute(&ctx, sql) {
            Ok(rows) if rows == expected => {}
            Ok(rows) => wrong.push(format!("{name}: {rows:?} != {expected:?}")),
            Err(e) => wrong.push(format!("{name}: {e}")),
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// F27-U keeps F23b's plan when a select item (a BIGINT, a DOUBLE) is not an ON or ORDER BY
/// expression: tied rows could differ in it, and the engine raises on the tie.
#[test]
fn distinct_on_with_other_select_items_keeps_the_row_number() {
    let ctx = context();
    for sql in [
        "SELECT DISTINCT ON (k) k, v FROM l ORDER BY k, s",
        "SELECT DISTINCT ON (k) k, s, x FROM l ORDER BY k, s",
    ] {
        match plan(&ctx, sql) {
            Ok(p) => {
                let text = p.display_indent().to_string();
                assert!(!text.contains("__gqe_distinct_on_key"), "{sql}:\n{text}");
                assert!(has_function(&p, "row_number"), "{sql}:\n{text}");
            }
            Err(e) => panic!("{sql}: {e}"),
        }
    }
}
