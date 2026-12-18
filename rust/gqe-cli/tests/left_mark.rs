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
//! join with the distinct right keys and a marker column instead. An IN subquery whose sides may
//! be NULL (SQL makes it NULL, DataFusion's mark is false), a mark join with a further condition
//! or without equality keys, and keys that match NULL are refused.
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
/// mark, a VARCHAR key, two keys, and query_26's shape (a semi join and two marks under OR).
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
            // IN with NOT NULL sides is EXISTS.
            "in_not_null",
            "SELECT k FROM ln WHERE k < 0 OR k IN (SELECT k FROM rn) ORDER BY k",
            &["-4", "2", "3"],
        ),
        (
            "not_in_not_null",
            "SELECT k FROM ln WHERE k < 0 OR k NOT IN (SELECT k FROM rn) ORDER BY k",
            &["-4", "1"],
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

/// Refused: an IN subquery inside an expression whose sides may be NULL (DuckDB: NULL, DataFusion's
/// mark: false), a mark join with a further condition, one without equality keys, and keys that
/// match NULL (IS NOT DISTINCT FROM).
#[test]
fn marks_outside_exists_semantics_are_refused() {
    let ctx = context();
    let cases = [
        (
            "not_in_nullable",
            "SELECT v FROM l WHERE v < 0 OR k NOT IN (SELECT k FROM r) ORDER BY v",
            "an IN subquery inside an expression",
        ),
        (
            "in_nullable",
            "SELECT v FROM l WHERE v < 0 OR k IN (SELECT k FROM r) ORDER BY v",
            "an IN subquery inside an expression",
        ),
        (
            "in_nullable_right",
            "SELECT k FROM ln WHERE k < 0 OR k IN (SELECT k FROM r) ORDER BY k",
            "an IN subquery inside an expression",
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
    ];
    for (name, sql, reason) in cases {
        match plan(&ctx, sql) {
            Ok(p) => panic!("{name}: planned:\n{}", p.display_indent()),
            Err(e) => assert!(e.to_string().contains(reason), "{name}: {e}"),
        }
    }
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
