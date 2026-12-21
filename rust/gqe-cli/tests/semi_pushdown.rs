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

//! build-095 (SNB bi-15a/b ran out of device memory, tgt094): a semi or anti join whose
//! condition reads one input of an INNER join below it filters that input before the join.
//!
//! bi-15's `mm` is `FROM Person_knows_Person pp, Message msg, Message reply WHERE ... AND EXISTS
//! (... f.id = msg.containerforumid) AND EXISTS (... f.id = reply.containerforumid)`. DataFusion
//! decorrelates each EXISTS into a semi join above the inner joins, and GQE keeps the written
//! join order, so `pp JOIN msg ON pp.person1id = msg.creatorpersonid` (3.9 billion rows on the
//! SNB data) was built before the forum filter (20,255 of 26.5 million messages). A semi or anti
//! join keeps or drops each row of its input by that row's columns alone, so when those columns
//! all come from one input of an INNER join, it keeps or drops the same rows below the join.
//!
//! The cases execute through Substrait and DataFusion; their expected rows come from DuckDB 1.5.6
//! over the same tables and SQL (oracle/semi_pushdown_duckdb.py, 1 and 4 threads).

use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, Int64Array, RecordBatch};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::common::Column;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::datasource::MemTable;
use datafusion::logical_expr::{Expr, JoinType, LogicalPlan};
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_substrait::logical_plan::consumer::from_substrait_plan;
use datafusion_substrait::logical_plan::producer::to_substrait_plan;
use gqe_cli::validate::{gqe_plan, plan_sql};

fn register(ctx: &SessionContext, table: &str, columns: Vec<(&str, Vec<Option<i64>>)>) {
    let schema = Arc::new(Schema::new(
        columns
            .iter()
            .map(|(n, _)| Field::new(*n, DataType::Int64, true))
            .collect::<Vec<_>>(),
    ));
    let arrays: Vec<ArrayRef> = columns
        .into_iter()
        .map(|(_, v)| Arc::new(Int64Array::from(v)) as ArrayRef)
        .collect();
    let batch = RecordBatch::try_new(schema.clone(), arrays).unwrap();
    ctx.register_table(
        table,
        Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap()),
    )
    .unwrap();
}

/// The tables of oracle/semi_pushdown_duckdb.py.
fn context() -> SessionContext {
    let ctx = SessionContext::new_with_config(SessionConfig::new());
    gqe_cli::functions::register_gqe_functions(&ctx);
    let n = None;
    register(
        &ctx,
        "knows",
        vec![
            (
                "p1",
                vec![
                    Some(1),
                    Some(2),
                    Some(1),
                    Some(3),
                    Some(2),
                    Some(3),
                    Some(3),
                    Some(4),
                    Some(5),
                    n,
                ],
            ),
            (
                "p2",
                vec![
                    Some(2),
                    Some(1),
                    Some(3),
                    Some(1),
                    Some(3),
                    Some(2),
                    Some(4),
                    Some(3),
                    n,
                    Some(1),
                ],
            ),
        ],
    );
    register(
        &ctx,
        "msg",
        vec![
            ("id", (10..=20).map(Some).collect()),
            (
                "creator",
                vec![
                    Some(1),
                    Some(2),
                    Some(3),
                    Some(1),
                    Some(4),
                    Some(3),
                    Some(2),
                    Some(1),
                    n,
                    Some(3),
                    Some(2),
                ],
            ),
            (
                "parent",
                vec![
                    n,
                    Some(10),
                    Some(10),
                    Some(12),
                    Some(12),
                    Some(14),
                    n,
                    Some(16),
                    Some(10),
                    Some(11),
                    Some(13),
                ],
            ),
            (
                "forum",
                vec![
                    Some(100),
                    Some(100),
                    Some(101),
                    Some(102),
                    Some(101),
                    n,
                    Some(103),
                    Some(103),
                    Some(100),
                    Some(100),
                    Some(102),
                ],
            ),
        ],
    );
    register(
        &ctx,
        "forum",
        vec![
            (
                "id",
                vec![Some(100), Some(101), Some(102), Some(103), Some(103), n],
            ),
            (
                "d",
                vec![Some(2), Some(5), Some(7), Some(3), Some(3), Some(9)],
            ),
        ],
    );
    ctx
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Runtime::new().unwrap()
}

/// The plan GQE would receive.
fn plan(ctx: &SessionContext, sql: &str) -> LogicalPlan {
    runtime()
        .block_on(async { gqe_plan(plan_sql(ctx, sql).await?) })
        .unwrap_or_else(|e| panic!("{sql}: {e}"))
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

/// `plan` below its projections of bare columns.
fn below_column_projections(mut plan: &LogicalPlan) -> &LogicalPlan {
    while let LogicalPlan::Projection(p) = plan
        && p.expr.iter().all(|e| matches!(e, Expr::Column(_)))
    {
        plan = p.input.as_ref();
    }
    plan
}

/// The semi and anti joins of `plan` (any depth) above an INNER join (through projections of bare
/// columns), as (pushable, kept): pushable if every column of the semi join's input that its
/// condition reads comes from one input of the INNER join.
fn semi_joins_above_inner_joins(plan: &LogicalPlan) -> (usize, usize) {
    let (mut pushable, mut kept) = (0, 0);
    plan.apply_with_subqueries(|node| {
        if let LogicalPlan::Join(semi) = node
            && matches!(semi.join_type, JoinType::LeftSemi | JoinType::LeftAnti)
            && let LogicalPlan::Join(inner) = below_column_projections(semi.left.as_ref())
            && inner.join_type == JoinType::Inner
        {
            let mut read: Vec<Column> = vec![];
            for (l, _) in &semi.on {
                read.extend(l.column_refs().into_iter().cloned());
            }
            if let Some(f) = &semi.filter {
                read.extend(
                    f.column_refs()
                        .into_iter()
                        .filter(|c| semi.left.schema().has_column(c))
                        .cloned(),
                );
            }
            let one_side = [&inner.left, &inner.right]
                .iter()
                .any(|side| read.iter().all(|c| side.schema().has_column(c)));
            if one_side && !read.is_empty() {
                pushable += 1;
            } else {
                kept += 1;
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .unwrap();
    (pushable, kept)
}

const MM: &str = "SELECT least(m.creator, r.creator) AS s, greatest(m.creator, r.creator) AS d, \
                  count(*) AS c FROM knows AS p, msg AS m, msg AS r WHERE p.p1 = m.creator AND \
                  p.p2 = r.creator AND r.parent = m.id AND EXISTS (SELECT * FROM forum AS f WHERE \
                  f.id = m.forum AND f.d BETWEEN 2 AND 5) AND EXISTS (SELECT * FROM forum AS f \
                  WHERE f.id = r.forum AND f.d BETWEEN 2 AND 5) GROUP BY s, d ORDER BY s, d";

const BOTH_SIDES: &str = "SELECT p.p1, p.p2, m.id FROM knows AS p JOIN msg AS m ON p.p1 = \
                          m.creator WHERE EXISTS (SELECT 1 FROM forum AS f WHERE f.id = m.forum \
                          AND f.d > p.p2) ORDER BY p.p1, p.p2, m.id";

/// bi-15's mm: both semi joins filter their message input below the inner joins.
#[test]
fn semi_joins_over_one_input_filter_it_below_the_inner_join() {
    let ctx = context();
    let mm = plan(&ctx, MM);
    assert_eq!(semi_joins_above_inner_joins(&mm), (0, 0), "{mm}");
    // A condition over both inputs keeps its semi join above the inner join.
    let both = plan(&ctx, BOTH_SIDES);
    assert_eq!(semi_joins_above_inner_joins(&both), (0, 1), "{both}");
}

/// The rows of DuckDB 1.5.6 (oracle/semi_pushdown_duckdb.py).
#[test]
fn semi_joins_below_inner_joins_return_duckdb_rows() {
    let ctx = context();
    let cases: [(&str, &str, &[&str]); 6] = [
        ("mm", MM, &["1|2|2", "1|3|1", "2|3|1", "3|4|1"]),
        (
            "anti_right",
            "SELECT p.p1, p.p2, m.id FROM knows AS p JOIN msg AS m ON p.p1 = m.creator WHERE NOT \
             EXISTS (SELECT 1 FROM forum AS f WHERE f.id = m.forum AND f.d > 3) ORDER BY p.p1, \
             p.p2, m.id",
            &[
                "1|2|10", "1|2|17", "1|3|10", "1|3|17", "2|1|11", "2|1|16", "2|3|11", "2|3|16",
                "3|1|15", "3|1|19", "3|2|15", "3|2|19", "3|4|15", "3|4|19",
            ],
        ),
        (
            "semi_left",
            "SELECT p.p1, p.p2, m.id FROM knows AS p JOIN msg AS m ON p.p1 = m.creator WHERE p.p2 \
             IN (SELECT m2.creator FROM msg AS m2 WHERE m2.forum = 100) ORDER BY p.p1, p.p2, m.id",
            &[
                "1|2|10", "1|2|13", "1|2|17", "1|3|10", "1|3|13", "1|3|17", "2|1|11", "2|1|16",
                "2|1|20", "2|3|11", "2|3|16", "2|3|20", "3|1|12", "3|1|15", "3|1|19", "3|2|12",
                "3|2|15", "3|2|19", "4|3|14",
            ],
        ),
        (
            "semi_both_sides",
            BOTH_SIDES,
            &[
                "1|2|13", "1|2|17", "1|3|13", "2|1|11", "2|1|16", "2|1|20", "2|3|20", "3|1|12",
                "3|1|19", "3|2|12", "3|4|12", "4|3|14",
            ],
        ),
        (
            "semi_residual",
            "SELECT p.p1, m.id FROM knows AS p JOIN msg AS m ON p.p2 = m.creator WHERE EXISTS \
             (SELECT 1 FROM forum AS f WHERE f.id = m.forum AND f.d < m.id - 8) ORDER BY p.p1, \
             m.id",
            &[
                "1|11", "1|16", "1|19", "1|20", "2|17", "2|19", "3|11", "3|14", "3|16", "3|17",
                "3|20", "4|19", "NULL|17",
            ],
        ),
        (
            "semi_over_left_join",
            "SELECT p.p1, p.p2, m.id FROM knows AS p LEFT JOIN msg AS m ON p.p2 = m.creator AND \
             m.id > 15 WHERE NOT EXISTS (SELECT 1 FROM forum AS f WHERE f.id = m.forum) ORDER BY \
             p.p1, p.p2, m.id",
            &["3|4|NULL", "5|NULL|NULL"],
        ),
    ];
    let more: [(&str, &str, &[&str]); 4] = [
        (
            "cross_join",
            "SELECT p.p1, p.p2, m.id FROM knows AS p CROSS JOIN msg AS m WHERE EXISTS (SELECT 1 \
             FROM forum AS f WHERE f.id = m.forum AND f.d = 7) AND p.p1 = 4 ORDER BY p.p1, p.p2, \
             m.id",
            &["4|3|13", "4|3|20"],
        ),
        (
            "both_sides_filter",
            "SELECT p.p1, p.p2, m.id FROM knows AS p JOIN msg AS m ON p.p1 = m.creator AND p.p2 + \
             10 < m.id WHERE EXISTS (SELECT 1 FROM forum AS f WHERE f.id = m.forum AND f.d < 6) \
             ORDER BY p.p1, p.p2, m.id",
            &[
                "1|2|17", "1|3|17", "2|1|16", "2|3|16", "3|1|12", "3|1|19", "3|2|19", "3|4|19",
                "4|3|14",
            ],
        ),
        (
            "not_in",
            "SELECT p.p1, m.id FROM knows AS p JOIN msg AS m ON p.p1 = m.creator WHERE m.forum IS \
             NOT NULL AND m.forum NOT IN (SELECT f.id FROM forum AS f WHERE f.d > 3 AND f.id IS \
             NOT NULL) ORDER BY p.p1, m.id",
            &[
                "1|10", "1|10", "1|17", "1|17", "2|11", "2|11", "2|16", "2|16", "3|19", "3|19",
                "3|19",
            ],
        ),
        (
            "using_join",
            "SELECT q.p1, q.id FROM (SELECT p.p1, m.id, m.forum FROM knows AS p JOIN (SELECT \
             creator AS p1, id, forum FROM msg) AS m USING (p1)) AS q WHERE EXISTS (SELECT 1 FROM \
             forum AS f WHERE f.id = q.forum AND f.d >= 5) ORDER BY q.p1, q.id",
            &[
                "1|13", "1|13", "2|20", "2|20", "3|12", "3|12", "3|12", "4|14",
            ],
        ),
    ];
    let mut wrong = vec![];
    for (name, sql, expected) in cases.into_iter().chain(more) {
        let rows = execute(&ctx, sql);
        if rows != expected {
            wrong.push(format!("{name}: {rows:?}, DuckDB {expected:?}"));
        }
        let shape = plan(&ctx, sql);
        let (pushable, _) = semi_joins_above_inner_joins(&shape);
        if pushable > 0 {
            wrong.push(format!(
                "{name}: a semi join over one input above an inner join\n{shape}"
            ));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// A semi join in a recursive term, over the join of the work table with `knows`, filters
/// `knows` (review of 34c3bba). DataFusion does not execute GQE's recursive extension, so the
/// rows (DuckDB: oracle case `recursive`) are checked on the server (Flight
/// ExecutesSemiJoinsBelowInnerJoins).
#[test]
fn semi_join_in_a_recursive_term_filters_its_table_input() {
    let ctx = context();
    let sql = "WITH RECURSIVE t(k, d) AS (SELECT CAST(1 AS BIGINT), 0 UNION ALL SELECT p.p2, t.d + \
               1 FROM t JOIN knows AS p ON p.p1 = t.k WHERE t.d < 3 AND EXISTS (SELECT 1 FROM msg \
               AS m WHERE m.creator = p.p2 AND m.forum = 100)) SELECT k, d, count(*) AS c FROM t \
               GROUP BY k, d ORDER BY k, d";
    let recursive = plan(&ctx, sql);
    assert_eq!(
        semi_joins_above_inner_joins(&recursive),
        (0, 0),
        "{recursive}"
    );
    let mut semis = 0;
    recursive
        .apply_with_subqueries(|node| {
            if let LogicalPlan::Join(j) = node
                && j.join_type == JoinType::LeftSemi
            {
                semis += 1;
            }
            Ok(TreeNodeRecursion::Continue)
        })
        .unwrap();
    assert_eq!(semis, 1, "{recursive}");
}

/// KNOWN-GQE-LIMITS B-27 (class B, numeric keys): DataFusion plans `x NOT IN (subquery)` as an anti
/// join without NULL awareness and INTERSECT ALL as a semi join that ignores the right input's
/// multiplicity. Over one input of an inner join these joins move below it like any other and
/// return the same rows as the base, not DuckDB's (oracle cases `not_in_null`, `intersect_all`:
/// DuckDB returns no row, and 100|101|102|103|103|NULL).
#[test]
fn class_b_semi_and_anti_joins_keep_their_base_rows_below_inner_joins() {
    let ctx = context();
    let cases: [(&str, &str, &[&str]); 2] = [
        (
            "not_in_null",
            "SELECT p.p1, m.id FROM knows AS p JOIN msg AS m ON p.p1 = m.creator WHERE m.forum NOT \
             IN (SELECT f.id FROM forum AS f) ORDER BY p.p1, m.id",
            &["3|15", "3|15", "3|15"],
        ),
        (
            "intersect_all",
            "SELECT x FROM (SELECT m.forum AS x FROM knows AS p JOIN msg AS m ON p.p1 = m.creator \
             INTERSECT ALL SELECT f.id FROM forum AS f) AS u ORDER BY x",
            &[
                "100", "100", "100", "100", "100", "100", "100", "101", "101", "101", "101", "102",
                "102", "102", "102", "103", "103", "103", "103", "NULL", "NULL", "NULL",
            ],
        ),
    ];
    let mut wrong = vec![];
    for (name, sql, base) in cases {
        let rows = execute(&ctx, sql);
        if rows != base {
            wrong.push(format!("{name}: {rows:?}, base {base:?}"));
        }
        let shape = plan(&ctx, sql);
        if semi_joins_above_inner_joins(&shape).0 > 0 {
            wrong.push(format!(
                "{name}: a semi join over one input above an inner join\n{shape}"
            ));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
