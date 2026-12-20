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

//! F25b (design `F25-LEFT-MARK.md` §8): DataFusion 52.5 decorrelates an EXISTS only in a filter.
//! An EXISTS in a SELECT list or in an aggregate (SNB bi-13 `sum(CASE WHEN EXISTS (...) ...)`,
//! bi-14 `CASE WHEN EXISTS (...)`) reached the Substrait producer unchanged ("Cannot convert
//! Exists"). GQE plans it as the same LeftMark join as an EXISTS inside a filter expression, which
//! F25a lowers to a left join with the distinct right keys. The F25a guards apply unchanged; an IN
//! subquery in a SELECT list stays refused as before.
//!
//! The expected rows come from DuckDB 1.5.6 over the same tables and SQL.

use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, Int64Array, RecordBatch, StringArray};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::datasource::MemTable;
use datafusion::logical_expr::{JoinType, LogicalPlan};
use datafusion::prelude::SessionContext;
use datafusion_substrait::logical_plan::producer::to_substrait_plan;
use gqe_cli::validate::{gqe_plan, plan_sql};

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Runtime::new().unwrap()
}

fn table(ctx: &SessionContext, name: &str, columns: Vec<(&str, DataType, ArrayRef)>) {
    let schema = Arc::new(Schema::new(
        columns
            .iter()
            .map(|(n, t, _)| Field::new(*n, t.clone(), true))
            .collect::<Vec<_>>(),
    ));
    let batch =
        RecordBatch::try_new(schema.clone(), columns.into_iter().map(|c| c.2).collect()).unwrap();
    ctx.register_table(name, Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap()))
        .unwrap();
}

/// l(k, v, s): (1, 10, a), (2, 20, b), (NULL, 30, c), (3, 40, NULL), (1, 50, a), (4, -1, d),
/// (0, 60, e). r(k, s, w): (1, a, 1), (1, a, 2), (NULL, b, 3), (3, NULL, 4), (5, x, 5),
/// (2, NULL, 6): duplicate and NULL keys on both sides (the tables of `left_mark.rs`). e(k) is
/// empty.
fn context() -> SessionContext {
    let ctx = SessionContext::new();
    gqe_cli::functions::register_gqe_functions(&ctx);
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
            ("v", DataType::Int64, Arc::new(Int64Array::from(vec![10, 20, 30, 40, 50, -1, 60]))),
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
    table(&ctx, "e", vec![("k", DataType::Int64, Arc::new(Int64Array::from(Vec::<i64>::new())))]);
    ctx
}

fn plan(ctx: &SessionContext, sql: &str) -> datafusion::common::Result<LogicalPlan> {
    let rt = runtime();
    let df = rt.block_on(plan_sql(ctx, sql))?;
    gqe_plan(df)
}

/// Whether `plan` (any depth, subqueries included) has a join of `join_type`.
fn has_join(plan: &LogicalPlan, join_type: JoinType) -> bool {
    use datafusion::common::tree_node::TreeNodeRecursion;
    let mut found = false;
    plan.apply_with_subqueries(|node| {
        if matches!(node, LogicalPlan::Join(join) if join.join_type == join_type) {
            found = true;
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .unwrap();
    found
}

/// Whether `plan` (any depth) still has a subquery expression.
fn has_subquery_expr(plan: &LogicalPlan) -> bool {
    use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
    use datafusion::logical_expr::Expr;
    let mut found = false;
    plan.apply_with_subqueries(|node| {
        node.apply_expressions(|e| {
            e.apply(|x| {
                if matches!(x, Expr::Exists(_) | Expr::InSubquery(_) | Expr::ScalarSubquery(_)) {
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

/// The rows of `plan` executed by DataFusion, columns joined by `|`, NULL as `NULL`.
fn execute(ctx: &SessionContext, plan: LogicalPlan) -> Vec<String> {
    let rt = runtime();
    let batches = rt
        .block_on(async { ctx.execute_logical_plan(plan).await?.collect().await })
        .unwrap();
    let mut rows = vec![];
    for batch in batches {
        for i in 0..batch.num_rows() {
            let row: Vec<String> = batch
                .columns()
                .iter()
                .map(|c| {
                    if c.is_null(i) {
                        "NULL".to_string()
                    } else {
                        array_value_to_string(c, i).unwrap()
                    }
                })
                .collect();
            rows.push(row.join("|"));
        }
    }
    rows
}

/// An EXISTS in a SELECT list, in an aggregate argument and as a grouping key becomes a LeftMark
/// join lowered to a left join (no subquery expression and no LeftMark join remain), the Substrait
/// plan is produced, and the rows are DuckDB's: CASE and NOT over the mark, two keys, a VARCHAR
/// key, a nested EXISTS (bi-14), two correlated outer columns over a UNION ALL, an empty right
/// input, user columns with the generated names, and a grouped subquery.
#[test]
fn exists_in_expressions_plans_as_marks() {
    let ctx = context();
    let cases: [(&str, &str, &[&str]); 11] = [
        (
            "case_exists",
            "SELECT v, CASE WHEN EXISTS (SELECT 1 FROM r WHERE r.k = l.k) THEN 1 ELSE 0 END AS m \
             FROM l ORDER BY v",
            &["-1|0", "10|1", "20|1", "30|0", "40|1", "50|1", "60|0"],
        ),
        (
            "not_exists",
            "SELECT v, NOT EXISTS (SELECT 1 FROM r WHERE r.k = l.k) AS m FROM l ORDER BY v",
            &["-1|true", "10|false", "20|false", "30|true", "40|false", "50|false", "60|true"],
        ),
        (
            // SNB bi-13: sum(CASE WHEN EXISTS ...) per group.
            "sum_exists",
            "SELECT s, count(*) AS n, sum(CASE WHEN EXISTS (SELECT 1 FROM r WHERE r.k = l.k) THEN \
             1 ELSE 0 END) AS m FROM l GROUP BY s ORDER BY s NULLS LAST",
            &["a|2|2", "b|1|1", "c|1|0", "d|1|0", "e|1|0", "NULL|1|1"],
        ),
        (
            "group_key",
            "SELECT EXISTS (SELECT 1 FROM r WHERE r.k = l.k) AS x, count(*) AS n, sum(v) AS t FROM l \
             GROUP BY x ORDER BY x",
            &["false|3|89", "true|4|120"],
        ),
        (
            "two_keys",
            "SELECT v, EXISTS (SELECT 1 FROM r WHERE r.k = l.k AND r.s = l.s) AS m FROM l ORDER BY v",
            &["-1|false", "10|true", "20|false", "30|false", "40|false", "50|true", "60|false"],
        ),
        (
            "varchar_key",
            "SELECT v, EXISTS (SELECT 1 FROM r WHERE r.s = l.s) AS m FROM l ORDER BY v",
            &["-1|false", "10|true", "20|true", "30|false", "40|false", "50|true", "60|false"],
        ),
        (
            // SNB bi-14: a nested correlated EXISTS in the subquery's WHERE, and two marks.
            "nested",
            "SELECT v, CASE WHEN EXISTS (SELECT 1 FROM r WHERE r.k = l.k AND EXISTS (SELECT 1 FROM \
             l AS l2 WHERE l2.s = r.s)) THEN 4 ELSE 0 END + CASE WHEN EXISTS (SELECT 1 FROM r \
             WHERE r.w = l.k) THEN 10 ELSE 0 END AS score FROM l ORDER BY v",
            &["-1|10", "10|14", "20|10", "30|0", "40|10", "50|14", "60|0"],
        ),
        (
            // SNB bi-14: correlated on two outer columns of a UNION ALL.
            "two_outer",
            "WITH p AS (SELECT k AS a, v AS b FROM l UNION ALL SELECT w AS a, k AS b FROM r) \
             SELECT a, b, CASE WHEN EXISTS (SELECT 1 FROM r WHERE r.w = p.a AND r.k = p.b) THEN 1 \
             ELSE 0 END AS m FROM p ORDER BY a NULLS LAST, b NULLS LAST",
            &[
                "0|60|0", "1|1|1", "1|10|0", "1|50|0", "2|1|1", "2|20|0", "3|40|0", "3|NULL|0",
                "4|-1|0", "4|3|1", "5|5|1", "6|2|1", "NULL|30|0",
            ],
        ),
        (
            "empty_right",
            "SELECT v, EXISTS (SELECT 1 FROM e WHERE e.k = l.k) AS m FROM l ORDER BY v",
            &["-1|false", "10|false", "20|false", "30|false", "40|false", "50|false", "60|false"],
        ),
        (
            // Generated names that a user column already has.
            "name_collision",
            "SELECT v, EXISTS (SELECT 1 FROM r WHERE r.k = x.k) AS mark, __gqe_mark_0 FROM (SELECT \
             v, k, s AS __gqe_mark_0 FROM l) AS x ORDER BY v",
            &[
                "-1|false|d", "10|true|a", "20|true|b", "30|false|c", "40|true|NULL", "50|true|a",
                "60|false|e",
            ],
        ),
        (
            // A correlated EXISTS over a grouped aggregate keeps its rows.
            "grouped_subquery",
            "SELECT v, EXISTS (SELECT r.k, count(*) FROM r WHERE r.k = l.k GROUP BY r.k) AS m FROM \
             l ORDER BY v",
            &["-1|false", "10|true", "20|true", "30|false", "40|true", "50|true", "60|false"],
        ),
    ];
    let mut wrong = vec![];
    for (name, sql, expected) in cases {
        let lowered = match plan(&ctx, sql) {
            Ok(p) => p,
            Err(e) => {
                wrong.push(format!("{name}: {e}"));
                continue;
            }
        };
        if has_join(&lowered, JoinType::LeftMark) || has_subquery_expr(&lowered) {
            wrong.push(format!("{name}: a mark or subquery is left:\n{}", lowered.display_indent()));
            continue;
        }
        if !has_join(&lowered, JoinType::Left) {
            wrong.push(format!("{name}: no left join:\n{}", lowered.display_indent()));
            continue;
        }
        if let Err(e) = to_substrait_plan(&lowered, &ctx.state()) {
            wrong.push(format!("{name}: Substrait: {e}"));
            continue;
        }
        let rows = execute(&ctx, lowered);
        if rows != expected {
            wrong.push(format!("{name}: {rows:?} != {expected:?}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// The output names of the rewritten node stay those of the written expressions.
#[test]
fn exists_in_expressions_keeps_output_names() {
    let ctx = context();
    let lowered = plan(
        &ctx,
        "SELECT v, CASE WHEN EXISTS (SELECT 1 FROM r WHERE r.k = l.k) THEN 1 ELSE 0 END FROM l",
    )
    .unwrap();
    let names: Vec<String> =
        lowered.schema().fields().iter().map(|f| f.name().clone()).collect();
    assert_eq!(names[0], "v");
    assert!(names[1].starts_with("CASE WHEN EXISTS"), "{names:?}");
}

/// Refused in a SELECT list as inside a filter (F25a's guards, while planning): an uncorrelated
/// EXISTS, a further condition, keys that match NULL, a computed key, a correlated subquery over
/// an ungrouped aggregate or with a LIMIT.
#[test]
fn exists_in_expressions_outside_the_mark_guards_is_refused() {
    let ctx = context();
    let cases = [
        (
            "uncorrelated",
            "SELECT v, EXISTS (SELECT 1 FROM r WHERE r.w > 5) AS m FROM l",
            "only on equality keys",
        ),
        (
            "residual",
            "SELECT v, EXISTS (SELECT 1 FROM r WHERE r.k = l.k AND r.w > l.v) AS m FROM l",
            "only on equality keys",
        ),
        (
            "null_matching",
            "SELECT v, EXISTS (SELECT 1 FROM r WHERE r.k IS NOT DISTINCT FROM l.k) AS m FROM l",
            "never match NULL",
        ),
        (
            "computed_left_key",
            "SELECT v, EXISTS (SELECT 1 FROM r WHERE r.k = l.k + 1) AS m FROM l",
            "only on plain column keys",
        ),
        (
            // DuckDB: true for every row (count(*) has a row over no input).
            "correlated_count",
            "SELECT v, EXISTS (SELECT count(*) FROM r WHERE r.k = l.k) AS m FROM l",
            "a correlated subquery over an ungrouped aggregate",
        ),
        (
            "correlated_offset",
            "SELECT v, EXISTS (SELECT 1 FROM r WHERE r.k = l.k LIMIT 1 OFFSET 5) AS m FROM l",
            "a correlated subquery with a LIMIT",
        ),
        (
            "aggregate_count",
            "SELECT s, sum(CASE WHEN EXISTS (SELECT count(*) FROM r WHERE r.k = l.k) THEN 1 ELSE 0 \
             END) AS m FROM l GROUP BY s",
            "a correlated subquery over an ungrouped aggregate",
        ),
    ];
    let mut wrong = vec![];
    for (name, sql, reason) in cases {
        let planned = plan(&ctx, sql).and_then(|p| to_substrait_plan(&p, &ctx.state()).map(|_| ()));
        match planned {
            Ok(_) => wrong.push(format!("{name}: planned")),
            Err(e) if !e.to_string().contains(reason) => wrong.push(format!("{name}: {e}")),
            Err(_) => {}
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// An IN subquery in a SELECT list (whose mark SQL makes NULL where DataFusion's is false) is not
/// planned as a mark: the plan keeps the subquery expression, as before F25b.
#[test]
fn in_subquery_in_a_select_list_is_left_as_written() {
    let ctx = context();
    let p = plan(&ctx, "SELECT v, k IN (SELECT k FROM r) AS m FROM l").unwrap();
    assert!(has_subquery_expr(&p), "{}", p.display_indent());
    assert!(!has_join(&p, JoinType::LeftMark) && !has_join(&p, JoinType::Left), "{}", p.display_indent());
}
