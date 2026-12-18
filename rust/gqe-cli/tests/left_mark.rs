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

//! F25a (design `F25-LEFT-MARK.md`): DataFusion plans an EXISTS or IN subquery inside an
//! expression of a filter (Prod-DS query_26, query_47: `EXISTS (...) OR EXISTS (...)`) as a
//! LeftMark join, Substrait join type 11, which GQE cannot read. GQE receives it lowered to a left
//! join with the distinct right keys and a marker column instead. Only EXISTS and NOT EXISTS
//! marks are lowered (r2): a mark of an IN subquery or of an IN list with a subquery (SQL makes
//! it NULL, DataFusion's mark is false), a mark join with a further condition, without equality
//! keys or with a computed left key, keys that match NULL, and a mark in a query with a correlated
//! subquery over an ungrouped aggregate or with a LIMIT are refused.
//!
//! The expected rows come from DuckDB 1.5.5 over the same tables.

use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, Int64Array, RecordBatch, StringArray};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::datasource::MemTable;
use datafusion::logical_expr::LogicalPlan;
use datafusion::prelude::SessionContext;
use datafusion_substrait::logical_plan::producer::to_substrait_plan;
use gqe_cli::validate::{gqe_plan, plan_sql};

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Runtime::new().unwrap()
}

fn table(
    ctx: &SessionContext,
    name: &str,
    nullable: bool,
    columns: Vec<(&str, DataType, ArrayRef)>,
) {
    let schema = Arc::new(Schema::new(
        columns
            .iter()
            .map(|(n, t, _)| Field::new(*n, t.clone(), nullable))
            .collect::<Vec<_>>(),
    ));
    let batch =
        RecordBatch::try_new(schema.clone(), columns.into_iter().map(|c| c.2).collect()).unwrap();
    ctx.register_table(
        name,
        Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap()),
    )
    .unwrap();
}

/// l(k, v, s): (1, 10, a), (2, 20, b), (NULL, 30, c), (3, 40, NULL), (1, 50, a), (4, -1, d),
/// (0, 60, e). r(k, s, w): (1, a, 1), (1, a, 2), (NULL, b, 3), (3, NULL, 4), (5, x, 5),
/// (2, NULL, 6): duplicate and NULL keys on both sides. ln(k) = 1, 2, 3, -4 and rn(k) = 2, 2, 3,
/// 7 are NOT NULL.
fn context() -> SessionContext {
    let ctx = SessionContext::new();
    gqe_cli::functions::register_gqe_functions(&ctx);
    table(
        &ctx,
        "l",
        true,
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
            (
                "v",
                DataType::Int64,
                Arc::new(Int64Array::from(vec![10, 20, 30, 40, 50, -1, 60])),
            ),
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
        true,
        vec![
            (
                "k",
                DataType::Int64,
                Arc::new(Int64Array::from(vec![
                    Some(1),
                    Some(1),
                    None,
                    Some(3),
                    Some(5),
                    Some(2),
                ])),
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
            (
                "w",
                DataType::Int64,
                Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5, 6])),
            ),
        ],
    );
    table(
        &ctx,
        "ln",
        false,
        vec![(
            "k",
            DataType::Int64,
            Arc::new(Int64Array::from(vec![1, 2, 3, -4])),
        )],
    );
    table(
        &ctx,
        "rn",
        false,
        vec![(
            "k",
            DataType::Int64,
            Arc::new(Int64Array::from(vec![2, 2, 3, 7])),
        )],
    );
    ctx
}

fn plan(ctx: &SessionContext, sql: &str) -> datafusion::common::Result<LogicalPlan> {
    let rt = runtime();
    let df = rt.block_on(plan_sql(ctx, sql))?;
    gqe_plan(df)
}

/// Whether `plan` (any depth, subqueries included) has a join of `join_type`.
fn has_join(plan: &LogicalPlan, join_type: datafusion::logical_expr::JoinType) -> bool {
    use datafusion::common::tree_node::TreeNodeRecursion;
    let mut found = false;
    plan.apply_with_subqueries(|node| {
        if let LogicalPlan::Join(join) = node {
            if join.join_type == join_type {
                found = true;
                return Ok(TreeNodeRecursion::Stop);
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .unwrap();
    found
}

/// The first column of `plan` executed by DataFusion, as text, in its order.
fn execute(ctx: &SessionContext, plan: LogicalPlan) -> Vec<String> {
    let rt = runtime();
    let batches = rt
        .block_on(async { ctx.execute_logical_plan(plan).await?.collect().await })
        .unwrap();
    let mut rows = vec![];
    for batch in batches {
        for i in 0..batch.num_rows() {
            rows.push(array_value_to_string(batch.column(0), i).unwrap());
        }
    }
    rows
}

/// Every LeftMark becomes a left join, the Substrait plan is produced, and the lowered plan
/// returns DuckDB's rows: duplicate right keys, NULL keys on both sides, NOT and CASE above the
/// mark, a VARCHAR key, two keys, query_26's shape (a semi join and two marks under OR), user
/// columns with the generated names, and a correlated EXISTS over a grouped aggregate.
#[test]
fn marks_lower_to_left_joins_with_exists_semantics() {
    let ctx = context();
    let cases: [(&str, &str, &[&str]); 10] = [
        (
            "exists_or",
            "SELECT v FROM l WHERE v < 0 OR EXISTS (SELECT 1 FROM r WHERE r.k = l.k) ORDER BY v",
            &["-1", "10", "20", "40", "50"],
        ),
        (
            "not_exists_or",
            "SELECT v FROM l WHERE v < 0 OR NOT EXISTS (SELECT 1 FROM r WHERE r.k = l.k) ORDER BY v",
            &["-1", "30", "60"],
        ),
        (
            // NULL k: NOT ((NULL OR false) AND true) is NULL, the row is filtered. (DataFusion
            // plans `NOT (a OR EXISTS ...)` alone as an anti join.)
            "not_of_or",
            "SELECT v FROM l WHERE NOT ((k > 2 OR EXISTS (SELECT 1 FROM r WHERE r.k = l.k)) AND \
             v < 55) ORDER BY v",
            &["60"],
        ),
        (
            "not_of_or_not_exists",
            "SELECT v FROM l WHERE NOT ((k > 2 OR NOT EXISTS (SELECT 1 FROM r WHERE r.k = l.k)) \
             AND v < 45) ORDER BY v",
            &["10", "20", "50", "60"],
        ),
        (
            "case_mark",
            "SELECT v FROM l WHERE CASE WHEN EXISTS (SELECT 1 FROM r WHERE r.k = l.k) THEN v >= 20 \
             ELSE v < 20 END ORDER BY v",
            &["-1", "20", "40", "50"],
        ),
        (
            "varchar_key",
            "SELECT v FROM l WHERE v > 45 OR EXISTS (SELECT 1 FROM r WHERE r.s = l.s) ORDER BY v",
            &["10", "20", "50", "60"],
        ),
        (
            "two_keys",
            "SELECT v FROM l WHERE v > 45 OR EXISTS (SELECT 1 FROM r WHERE r.k = l.k AND r.s = l.s) \
             ORDER BY v",
            &["10", "50", "60"],
        ),
        (
            "q26_shape",
            "SELECT v FROM l WHERE EXISTS (SELECT 1 FROM r WHERE r.k = l.k) AND (EXISTS (SELECT 1 \
             FROM r WHERE r.w > 1 AND r.k = l.k) OR EXISTS (SELECT 1 FROM r WHERE r.s = l.s)) \
             ORDER BY v",
            &["10", "20", "40", "50"],
        ),
        (
            // Generated names that a user column already has (Codex F25a r1 B).
            "name_collision",
            "SELECT v, __gqe_mark_0, __gqe_mark_0_k0 FROM (SELECT v, k, s AS __gqe_mark_0, k AS \
             __gqe_mark_0_k0 FROM l) AS x WHERE v < 0 OR EXISTS (SELECT 1 FROM r WHERE r.k = x.k) \
             ORDER BY v",
            &["-1", "10", "20", "40", "50"],
        ),
        (
            // A correlated EXISTS over a grouped aggregate keeps its rows.
            "grouped_aggregate",
            "SELECT v FROM l WHERE v < 0 OR EXISTS (SELECT r.k, count(*) FROM r WHERE r.k = l.k \
             GROUP BY r.k) ORDER BY v",
            &["-1", "10", "20", "40", "50"],
        ),
    ];
    for (name, sql, expected) in cases {
        let lowered = plan(&ctx, sql).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(
            !has_join(&lowered, datafusion::logical_expr::JoinType::LeftMark),
            "{name}: a LeftMark join is left:\n{}",
            lowered.display_indent()
        );
        assert!(
            has_join(&lowered, datafusion::logical_expr::JoinType::Left),
            "{name}: no left join:\n{}",
            lowered.display_indent()
        );
        to_substrait_plan(&lowered, &ctx.state())
            .unwrap_or_else(|e| panic!("{name}: Substrait: {e}"));
        assert_eq!(execute(&ctx, lowered), expected, "{name}");
    }
}

/// The marker column of the distinct right keys is a constant, not a right key (which may be
/// NULL), and the mark that replaces DataFusion's is never NULL.
#[test]
fn the_mark_comes_from_a_constant_marker() {
    let ctx = context();
    let lowered = plan(
        &ctx,
        "SELECT v FROM l WHERE v < 0 OR EXISTS (SELECT 1 FROM r WHERE r.k = l.k) ORDER BY v",
    )
    .unwrap();
    let text = lowered.display_indent().to_string();
    assert!(text.contains("Int32(1) AS __gqe_mark_"), "{text}");
    assert!(text.contains(" IS NOT NULL AS mark"), "{text}");
    assert!(text.contains("aggr=[[]]"), "{text}");
}

/// Refused: the mark of an IN subquery or of an IN list with a subquery, whatever the nullability
/// of its sides (DuckDB: NULL, DataFusion's mark: false), a mark join with a further condition,
/// without equality keys or with a computed left key, keys that match NULL (IS NOT DISTINCT FROM),
/// and a mark in a query whose correlated subquery is over an ungrouped aggregate or has a LIMIT.
#[test]
fn marks_outside_exists_semantics_are_refused() {
    let ctx = context();
    let cases = [
        (
            "not_in_nullable",
            "SELECT v FROM l WHERE v < 0 OR k NOT IN (SELECT k FROM r) ORDER BY v",
            "only for EXISTS and NOT EXISTS",
        ),
        (
            "in_nullable",
            "SELECT v FROM l WHERE v < 0 OR k IN (SELECT k FROM r) ORDER BY v",
            "only for EXISTS and NOT EXISTS",
        ),
        (
            "in_nullable_right",
            "SELECT k FROM ln WHERE k < 0 OR k IN (SELECT k FROM r) ORDER BY k",
            "only for EXISTS and NOT EXISTS",
        ),
        (
            // r1 planned IN with NOT NULL sides; r2 admits only EXISTS origins.
            "in_not_null",
            "SELECT k FROM ln WHERE k < 0 OR k IN (SELECT k FROM rn) ORDER BY k",
            "only for EXISTS and NOT EXISTS",
        ),
        (
            "not_in_not_null",
            "SELECT k FROM ln WHERE k < 0 OR k NOT IN (SELECT k FROM rn) ORDER BY k",
            "only for EXISTS and NOT EXISTS",
        ),
        (
            // Codex F25a r1 A1: a scalar subquery that DataFusion types NOT NULL is NULL over no
            // row (DuckDB: only -4).
            "scalar_subquery_operand",
            "SELECT k FROM (SELECT k, (SELECT coalesce(k, 0) FROM rn WHERE k > 100) AS m FROM ln) \
             AS x WHERE k < 0 OR m NOT IN (SELECT k FROM rn) ORDER BY k",
            "only for EXISTS and NOT EXISTS",
        ),
        (
            // Codex F25a r1 A2: a one-element IN list with a folded scalar subquery, which the
            // simplifier turns into an IN subquery (DuckDB: only -4).
            "folded_in_list",
            "SELECT k FROM ln WHERE k < 0 OR k NOT IN (CASE WHEN 1 < 2 THEN (SELECT k FROM r \
             WHERE w = 3) ELSE 0 END) ORDER BY k",
            "only for EXISTS and NOT EXISTS",
        ),
        (
            "residual",
            "SELECT v FROM l WHERE v < 0 OR EXISTS (SELECT 1 FROM r WHERE r.k = l.k AND r.w > l.v) \
             ORDER BY v",
            "only on equality keys",
        ),
        (
            "uncorrelated",
            "SELECT v FROM l WHERE v < 0 OR EXISTS (SELECT 1 FROM r WHERE r.w > 5) ORDER BY v",
            "only on equality keys",
        ),
        (
            "null_matching",
            "SELECT v FROM l WHERE v < 0 OR EXISTS (SELECT 1 FROM r WHERE r.k IS NOT DISTINCT FROM \
             l.k) ORDER BY v",
            "never match NULL",
        ),
        (
            // Codex F25a r1 A3: GQE's left join has no computed keys.
            "computed_left_key",
            "SELECT v FROM l WHERE v < 0 OR EXISTS (SELECT 1 FROM r WHERE r.k = l.k + 1) ORDER BY v",
            "only on plain column keys",
        ),
        (
            "coalesce_left_key",
            "SELECT v FROM l WHERE v < 0 OR EXISTS (SELECT 1 FROM r WHERE r.k = coalesce(l.k, 0)) \
             ORDER BY v",
            "only on plain column keys",
        ),
        (
            // Codex F25a r1 B2: DuckDB keeps every row (count(*) has a row over no input),
            // decorrelation groups by the key and loses it. With OFFSET 5 DuckDB keeps only -1.
            "correlated_count",
            "SELECT v FROM l WHERE v < 0 OR EXISTS (SELECT count(*) FROM r WHERE r.k = l.k) \
             ORDER BY v",
            "a correlated subquery over an ungrouped aggregate",
        ),
        (
            "correlated_offset",
            "SELECT v FROM l WHERE v < 0 OR EXISTS (SELECT 1 FROM r WHERE r.k = l.k LIMIT 1 \
             OFFSET 5) ORDER BY v",
            "a correlated subquery with a LIMIT",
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

/// A top-level EXISTS or IN is DataFusion's semi or anti join, as before.
#[test]
fn top_level_subqueries_keep_their_semi_joins() {
    let ctx = context();
    for sql in [
        "SELECT v FROM l WHERE EXISTS (SELECT 1 FROM r WHERE r.k = l.k)",
        "SELECT v FROM l WHERE k IN (SELECT k FROM r)",
        "SELECT v FROM l WHERE NOT EXISTS (SELECT 1 FROM r WHERE r.k = l.k)",
    ] {
        let p = plan(&ctx, sql).unwrap();
        let text = p.display_indent().to_string();
        assert!(
            !text.contains("Left Join") && !text.contains("__gqe_mark"),
            "{text}"
        );
    }
}
