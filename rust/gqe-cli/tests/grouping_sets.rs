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

//! F12: GROUPING SETS, ROLLUP and CUBE reach GQE as a UNION ALL of plain aggregates, one per
//! grouping set, each over the same input (measures recomputed per set, never re-aggregated).
//! GQE's Substrait consumer refuses an aggregate with more than one grouping, so the plan GQE
//! receives must not contain one. GROUPING() over several grouping sets is a BIGINT literal per
//! set (F13, DuckDB's bits); without an expansion (a plain GROUP BY, a single explicit set)
//! gqe-cli leaves it to DataFusion, which resolves it to 0 as in the base (INT32 where DuckDB has
//! BIGINT: KNOWN-GQE-LIMITS B-32).
//!
//! The expected rows come from DuckDB 1.5.6 over the same table and SQL (sorted, `NULL` for SQL
//! NULL). They include real NULL keys next to the NULLs of excluded keys, duplicate grouping sets,
//! the empty grouping set over empty input (one row) and grouping sets without aggregates.

use std::sync::Arc;

use datafusion::arrow::array::{Array, Int32Array, StringArray};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::common::tree_node::TreeNodeRecursion;
use datafusion::datasource::MemTable;
use datafusion::logical_expr::{Expr, LogicalPlan};
use datafusion::prelude::SessionContext;
use gqe_cli::functions::register_gqe_functions;
use gqe_cli::validate::{gqe_plan, plan_sql};

/// `t(k INT, s VARCHAR, v INT)` = (1, 'a', 10), (1, NULL, 20), (NULL, 'b', 30), (2, 'a', 40).
fn context() -> SessionContext {
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, true),
        Field::new("s", DataType::Utf8, true),
        Field::new("v", DataType::Int32, true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![Some(1), Some(1), None, Some(2)])),
            Arc::new(StringArray::from(vec![
                Some("a"),
                None,
                Some("b"),
                Some("a"),
            ])),
            Arc::new(Int32Array::from(vec![10, 20, 30, 40])),
        ],
    )
    .unwrap();
    let ctx = SessionContext::new();
    register_gqe_functions(&ctx);
    ctx.register_table(
        "t",
        Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap()),
    )
    .unwrap();
    ctx
}

/// Whether `plan` (with subqueries) still has an aggregate over grouping sets or a column of the
/// internal grouping set id.
fn has_grouping_sets(plan: &LogicalPlan) -> bool {
    let mut found = false;
    plan.apply_with_subqueries(|node| {
        if let LogicalPlan::Aggregate(aggregate) = node
            && aggregate
                .group_expr
                .iter()
                .any(|e| matches!(e, Expr::GroupingSet(_)))
        {
            found = true;
        }
        if node
            .schema()
            .fields()
            .iter()
            .any(|f| f.name() == "__grouping_id")
        {
            found = true;
        }
        Ok(if found {
            TreeNodeRecursion::Stop
        } else {
            TreeNodeRecursion::Continue
        })
    })
    .unwrap();
    found
}

/// The rows of `batches`, each as `|`-joined values with `NULL` for SQL NULL, sorted.
fn rows(batches: &[RecordBatch]) -> Vec<String> {
    let mut rows = Vec::new();
    for batch in batches {
        for row in 0..batch.num_rows() {
            let values: Vec<String> = batch
                .columns()
                .iter()
                .map(|column| {
                    if column.is_null(row) {
                        "NULL".to_string()
                    } else {
                        array_value_to_string(column, row).unwrap()
                    }
                })
                .collect();
            rows.push(values.join("|"));
        }
    }
    rows.sort();
    rows
}

const CASES: &[(&str, &[&str])] = &[
    // Real NULL keys (k NULL, s NULL) next to the NULLs of excluded keys.
    (
        "SELECT k, s, sum(v) AS sv, count(*) AS c FROM t GROUP BY ROLLUP(k, s)",
        &[
            "1|NULL|20|1",
            "1|NULL|30|2",
            "1|a|10|1",
            "2|NULL|40|1",
            "2|a|40|1",
            "NULL|NULL|100|4",
            "NULL|NULL|30|1",
            "NULL|b|30|1",
        ],
    ),
    (
        "SELECT k, s, min(v) AS lo FROM t GROUP BY CUBE(k, s)",
        &[
            "1|NULL|10",
            "1|NULL|20",
            "1|a|10",
            "2|NULL|40",
            "2|a|40",
            "NULL|NULL|10",
            "NULL|NULL|20",
            "NULL|NULL|30",
            "NULL|a|10",
            "NULL|b|30",
            "NULL|b|30",
        ],
    ),
    // A duplicate grouping set yields its rows twice.
    (
        "SELECT k, sum(v) AS sv FROM t GROUP BY GROUPING SETS ((k), (k), ())",
        &[
            "1|30", "1|30", "2|40", "2|40", "NULL|100", "NULL|30", "NULL|30",
        ],
    ),
    // The empty grouping set over empty input is one row.
    (
        "SELECT k, count(*) AS c, sum(v) AS sv FROM t WHERE v < 0 GROUP BY ROLLUP(k)",
        &["NULL|0|NULL"],
    ),
    // Without aggregates and without the empty set (Codex F12 r1 #3: with () it is refused).
    (
        "SELECT k, s FROM t GROUP BY GROUPING SETS ((k), (s))",
        &[
            "1|NULL",
            "2|NULL",
            "NULL|NULL",
            "NULL|NULL",
            "NULL|a",
            "NULL|b",
        ],
    ),
    // DISTINCT aggregates are rewritten per grouping set.
    (
        "SELECT k, count(DISTINCT s) AS ds FROM t GROUP BY ROLLUP(k)",
        &["1|1", "2|1", "NULL|1", "NULL|2"],
    ),
    // Two DISTINCT aggregates per grouping set (before F12: "GQE does not support DISTINCT
    // aggregates with grouping sets").
    (
        "SELECT k, s, count(DISTINCT s) AS ds, count(DISTINCT v) AS dv FROM t GROUP BY ROLLUP(k, s)",
        &[
            "1|NULL|0|1",
            "1|NULL|1|2",
            "1|a|1|1",
            "2|NULL|1|1",
            "2|a|1|1",
            "NULL|NULL|1|1",
            "NULL|NULL|2|4",
            "NULL|b|1|1",
        ],
    ),
    // A single grouping set is a plain aggregate.
    (
        "SELECT k, sum(v) AS sv FROM t GROUP BY GROUPING SETS ((k))",
        &["1|30", "2|40", "NULL|30"],
    ),
    // Codex F12 r3: a BOOLEAN key in every set is never padded (DuckDB 1.5.6 rows).
    (
        "SELECT b, k, count(*) AS c FROM (SELECT v > 15 AS b, k FROM t) AS x \
         GROUP BY b, ROLLUP(k)",
        &[
            "false|1|1",
            "false|NULL|1",
            "true|1|1",
            "true|2|1",
            "true|NULL|1",
            "true|NULL|3",
        ],
    ),
    // A string key computed in a subquery (Prod-DS query_6/98 'store' || store_id): a string
    // has one GQE type.
    (
        "SELECT id, sum(v) AS sv FROM (SELECT 'x' || s AS id, v FROM t) AS x GROUP BY ROLLUP(id)",
        &["NULL|100", "NULL|20", "xa|50", "xb|30"],
    ),
];

#[tokio::test]
async fn grouping_sets_reach_gqe_as_unions_of_aggregates() {
    for (sql, expected) in CASES {
        let ctx = context();
        let plan =
            gqe_plan(plan_sql(&ctx, sql).await.unwrap()).unwrap_or_else(|e| panic!("{sql}: {e}"));
        assert!(
            !has_grouping_sets(&plan),
            "{sql}: grouping sets reach GQE:\n{plan}"
        );
        // The Substrait plan GQE receives has one grouping per aggregate.
        let proto =
            datafusion_substrait::logical_plan::producer::to_substrait_plan(&plan, &ctx.state())
                .unwrap();
        let text = format!("{proto:?}");
        assert!(
            !text.contains("}, Grouping {"),
            "{sql}: an aggregate with several groupings"
        );
        // GQE reads named tables only (from_substrait.cpp parse_read_relation).
        assert!(
            !text.contains("VirtualTable"),
            "{sql}: a virtual table reaches GQE"
        );
        let batches = ctx
            .execute_logical_plan(plan)
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let expected: Vec<String> = expected.iter().map(|r| r.to_string()).collect();
        assert_eq!(rows(&batches), expected, "{sql}");
    }
}

/// The unsorted rows of `batches` ([`rows`] without the sort).
fn ordered_rows(batches: &[RecordBatch]) -> Vec<String> {
    let mut rows = Vec::new();
    for batch in batches {
        for row in 0..batch.num_rows() {
            let values: Vec<String> = batch
                .columns()
                .iter()
                .map(|column| {
                    if column.is_null(row) {
                        "NULL".to_string()
                    } else {
                        array_value_to_string(column, row).unwrap()
                    }
                })
                .collect();
            rows.push(values.join("|"));
        }
    }
    rows
}

/// F13: GROUPING() as in DuckDB 1.5.6 (BIGINT; GROUPING(a, b) has a as the most significant bit,
/// set when a is outside the grouping set), in SELECT and ORDER BY, over ROLLUP, CUBE and explicit
/// sets (HAVING over several sets is refused since F13 r8, see
/// `unsupported_grouping_functions_are_refused`). Each branch of the expansion carries its value as
/// a literal: the plan that GQE receives has no grouping id and no bit operations. Expected rows
/// from DuckDB over the same table and SQL; `true` marks an ORDER BY whose order is checked.
const GROUPING_CASES: &[(&str, bool, &[&str])] = &[
    (
        "SELECT k, s, grouping(k) AS gk, grouping(s) AS gs, grouping(k, s) AS gks, \
         grouping(s, k) AS gsk, sum(v) AS sv FROM t GROUP BY ROLLUP(k, s)",
        false,
        &[
            "1|NULL|0|0|0|0|20",
            "1|NULL|0|1|1|2|30",
            "1|a|0|0|0|0|10",
            "2|NULL|0|1|1|2|40",
            "2|a|0|0|0|0|40",
            "NULL|NULL|0|1|1|2|30",
            "NULL|NULL|1|1|3|3|100",
            "NULL|b|0|0|0|0|30",
        ],
    ),
    (
        "SELECT k, s, grouping(k, s) AS g, grouping(s, k, s) AS g3, count(*) AS c FROM t \
         GROUP BY CUBE(k, s)",
        false,
        &[
            "1|NULL|0|0|1",
            "1|NULL|1|5|2",
            "1|a|0|0|1",
            "2|NULL|1|5|1",
            "2|a|0|0|1",
            "NULL|NULL|1|5|1",
            "NULL|NULL|2|2|1",
            "NULL|NULL|3|7|4",
            "NULL|a|2|2|2",
            "NULL|b|0|0|1",
            "NULL|b|2|2|1",
        ],
    ),
    (
        "SELECT k, s, grouping(s, k) AS g, sum(v) AS sv FROM t \
         GROUP BY GROUPING SETS ((k), (s), (k, s), ())",
        false,
        &[
            "1|NULL|0|20",
            "1|NULL|2|30",
            "1|a|0|10",
            "2|NULL|2|40",
            "2|a|0|40",
            "NULL|NULL|1|20",
            "NULL|NULL|2|30",
            "NULL|NULL|3|100",
            "NULL|a|1|50",
            "NULL|b|0|30",
            "NULL|b|1|30",
        ],
    ),
    (
        "SELECT k, s, sum(v) AS sv FROM t GROUP BY ROLLUP(k, s) \
         ORDER BY grouping(k, s) DESC, k NULLS FIRST, s NULLS FIRST, sv",
        true,
        &[
            "NULL|NULL|100",
            "NULL|NULL|30",
            "1|NULL|30",
            "2|NULL|40",
            "NULL|b|30",
            "1|NULL|20",
            "1|a|10",
            "2|a|40",
        ],
    ),
    (
        "SELECT k, grouping(k) + 1 AS g1, sum(v) AS sv FROM t GROUP BY ROLLUP(k)",
        false,
        &["1|1|30", "2|1|40", "NULL|1|30", "NULL|2|100"],
    ),
    // The empty set over empty input.
    (
        "SELECT k, count(*) AS c, grouping(k) AS g FROM t WHERE v < 0 GROUP BY ROLLUP(k)",
        false,
        &["NULL|0|1"],
    ),
    // In a subquery.
    (
        "SELECT * FROM (SELECT k, grouping(k) AS g, sum(v) AS sv FROM t GROUP BY ROLLUP(k)) AS z \
         WHERE g = 1",
        false,
        &["NULL|1|100"],
    ),
];

#[tokio::test]
async fn grouping_function_is_a_literal_per_set() {
    for (sql, ordered, expected) in GROUPING_CASES {
        let ctx = context();
        let plan =
            gqe_plan(plan_sql(&ctx, sql).await.unwrap()).unwrap_or_else(|e| panic!("{sql}: {e}"));
        assert!(
            !has_grouping_sets(&plan),
            "{sql}: grouping sets reach GQE:\n{plan}"
        );
        let proto =
            datafusion_substrait::logical_plan::producer::to_substrait_plan(&plan, &ctx.state())
                .unwrap();
        let text = format!("{proto:?}");
        for forbidden in [
            "bitwise",
            "shift",
            "name: \"grouping\"",
            "gqe_grouping",
            "VirtualTable",
        ] {
            assert!(!text.contains(forbidden), "{sql}: {forbidden} reaches GQE");
        }
        let batches = ctx
            .execute_logical_plan(plan)
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        // BIGINT as in DuckDB.
        for (index, field) in batches[0].schema().fields().iter().enumerate() {
            if field.name().starts_with('g') {
                assert_eq!(field.data_type(), &DataType::Int64, "{sql}: column {index}");
            }
        }
        let got = if *ordered {
            ordered_rows(&batches)
        } else {
            rows(&batches)
        };
        let expected: Vec<String> = expected.iter().map(|r| r.to_string()).collect();
        assert_eq!(got, expected, "{sql}");
    }
}

#[tokio::test]
async fn unsupported_grouping_functions_are_refused() {
    for (sql, message) in [
        // Codex F12 r6: more than 63 GROUPING() arguments, also when the outer query prunes
        // the measure (DuckDB refuses the statement).
        (
            "SELECT c FROM (SELECT k, grouping(k, k, k, k, k, k, k, k, k, k, k, k, k, k, k, k, \
             k, k, k, k, k, k, k, k, k, k, k, k, k, k, k, k, k, k, k, k, k, k, k, k, k, k, k, \
             k, k, k, k, k, k, k, k, k, k, k, k, k, k, k, k, k, k, k, k, k) AS g, \
             count(*) AS c FROM t GROUP BY ROLLUP(k)) AS x",
            "GQE supports GROUPING() of 1 to 63 grouping keys",
        ),
        // Codex F12 r6: a subquery in a measure would run once per grouping set.
        (
            "SELECT k, grouping(k) AS g, sum(CASE WHEN k IN (SELECT k FROM t LIMIT 1) THEN v \
             ELSE 0 END) AS sv FROM t GROUP BY ROLLUP(k)",
            "GQE does not support a subquery in an aggregate over grouping sets",
        ),
        (
            "SELECT k, sum(CASE WHEN k IN (SELECT k FROM t WHERE random() < 0.5) THEN v ELSE 0 \
             END) AS sv FROM t GROUP BY ROLLUP(k)",
            "GQE does not support a subquery in an aggregate over grouping sets",
        ),
        // A computed GROUPING() argument in an expansion: not a key, or a computed key.
        (
            "SELECT k, grouping(k + 1) AS g, count(*) AS c FROM t GROUP BY ROLLUP(k)",
            "GQE supports GROUPING() only of grouping keys",
        ),
        (
            "SELECT k + 1 AS k1, grouping(k + 1) AS g, count(*) AS c FROM t GROUP BY ROLLUP(k + 1)",
            "GQE supports only columns as grouping keys of grouping sets",
        ),
        // The empty set with GROUPING() as its only measure has no aggregate (F12 r2 #3).
        (
            "SELECT k, grouping(k) AS g FROM t GROUP BY ROLLUP(k)",
            "the empty grouping set ()",
        ),
        // F13 r8 (Codex F12 r7): every HAVING over several sets is refused. DataFusion moves a
        // predicate that is constant per branch below the aggregate (KNOWN-GQE-LIMITS B-31), also
        // one that the optimizer does not prove false (coalesce(k, 0) = grouping(k)).
        (
            "SELECT k, sum(v) AS sv FROM t GROUP BY ROLLUP(k) HAVING grouping(k) = 1",
            "GQE does not support HAVING over ROLLUP, CUBE or several grouping sets",
        ),
        (
            "SELECT k, sum(v) AS sv FROM t GROUP BY ROLLUP(k) HAVING grouping(k) = 0",
            "GQE does not support HAVING over ROLLUP, CUBE or several grouping sets",
        ),
        (
            "SELECT k, s, sum(v) AS sv FROM t GROUP BY ROLLUP(k, s) HAVING grouping(k, s) = 1",
            "GQE does not support HAVING over ROLLUP, CUBE or several grouping sets",
        ),
        (
            "SELECT k, grouping(k) AS g, sum(v) AS sv FROM t GROUP BY ROLLUP(k) \
             HAVING coalesce(k, 0) = grouping(k)",
            "GQE does not support HAVING over ROLLUP, CUBE or several grouping sets",
        ),
        // A GROUPING() that is not a measure of an aggregate.
        ("SELECT grouping(k) OVER () AS g FROM t", "GROUPING()"),
        // The F12 rules stay: repeatability.
        (
            "SELECT k, grouping(k) AS g, sum(v) AS sv FROM (SELECT k, v FROM t LIMIT 2) AS x \
             GROUP BY ROLLUP(k)",
            "could see different rows",
        ),
    ] {
        let ctx = context();
        let error = match plan_sql(&ctx, sql).await.and_then(gqe_plan) {
            Ok(plan) => panic!("{sql}: planned\n{plan}"),
            Err(error) => error.to_string(),
        };
        assert!(error.contains(message), "{sql}: {error}");
    }
}

/// Codex F12 r2 #2 / r6: without an expansion (a plain GROUP BY, a single explicit set) GROUPING()
/// stays DataFusion's 0, as in the base (also with a computed key, a computed sort key and a user
/// column named __grouping_id); DuckDB 1.5.6 returns the same rows.
#[tokio::test]
async fn grouping_without_expansion_keeps_the_base_shape() {
    for (sql, expected) in [
        (
            "SELECT k, count(*) AS c FROM t GROUP BY k HAVING grouping(k) = 0",
            vec!["1|2", "2|1", "NULL|1"],
        ),
        (
            "SELECT k + 1 AS k1, grouping(k + 1) AS g, count(*) AS c FROM t GROUP BY k + 1",
            vec!["2|0|2", "3|0|1", "NULL|0|1"],
        ),
        (
            "SELECT x.__grouping_id, grouping(x.__grouping_id) AS g, count(*) AS c \
             FROM (SELECT k AS __grouping_id FROM t) AS x GROUP BY x.__grouping_id",
            vec!["1|0|2", "2|0|1", "NULL|0|1"],
        ),
        (
            "SELECT k, grouping(k) AS g, count(*) AS c FROM t GROUP BY GROUPING SETS ((k))",
            vec!["1|0|2", "2|0|1", "NULL|0|1"],
        ),
    ] {
        let ctx = context();
        let plan =
            gqe_plan(plan_sql(&ctx, sql).await.unwrap()).unwrap_or_else(|e| panic!("{sql}: {e}"));
        // (has_grouping_sets also flags a column named __grouping_id: the user column.)
        assert!(
            sql.contains("__grouping_id") || !has_grouping_sets(&plan),
            "{sql}:\n{plan}"
        );
        let batches = ctx
            .execute_logical_plan(plan)
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(rows(&batches), expected, "{sql}");
    }
    // A computed sort key: the same outcome as without GROUPING() (the test table has no load
    // manifest, so the guard refuses the computed sort key in both, as in the base).
    let with = "SELECT k, grouping(k) AS g, count(*) AS c FROM t GROUP BY k ORDER BY abs(k)";
    let without = "SELECT k, count(*) AS c FROM t GROUP BY k ORDER BY abs(k)";
    let outcome = |sql: &'static str| async move {
        let ctx = context();
        match plan_sql(&ctx, sql).await.and_then(gqe_plan) {
            Ok(_) => "planned".to_string(),
            Err(error) => error.to_string(),
        }
    };
    assert_eq!(outcome(with).await, outcome(without).await);
}

/// Codex F12 r2 #3: a mixed CUBE with exactly 64 sets plans.
#[tokio::test]
async fn mixed_cube_with_64_sets_is_planned() {
    let sql = "SELECT x.s, count(*) AS c FROM t AS x, t AS y, t AS z \
               GROUP BY x.s, CUBE(x.k, x.v, y.k, y.s, y.v), ROLLUP(z.k)";
    let ctx = context();
    let plan =
        gqe_plan(plan_sql(&ctx, sql).await.unwrap()).unwrap_or_else(|e| panic!("{sql}: {e}"));
    let batches = ctx
        .execute_logical_plan(plan)
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    // DuckDB 1.5.6: 1620 rows (1 x 32 x 2 = 64 sets of bare columns).
    assert_eq!(rows(&batches).len(), 1620, "{sql}");
}

/// Codex F12 r1 #5: a user column named `__grouping_id` is not GROUPING().
#[tokio::test]
async fn user_column_named_grouping_id_is_planned() {
    for (sql, expected) in [
        (
            "SELECT z.__grouping_id FROM (SELECT k AS __grouping_id FROM t) z",
            &["1", "1", "2", "NULL"][..],
        ),
        (
            "SELECT __grouping_id FROM (SELECT k AS __grouping_id FROM t) z",
            &["1", "1", "2", "NULL"],
        ),
        // Codex F12 r5: grouped by the user column, without GROUPING(), as in the base.
        (
            "SELECT x.__grouping_id, count(*) AS c FROM (SELECT k AS __grouping_id FROM t) AS x \
             GROUP BY x.__grouping_id",
            &["1|2", "2|1", "NULL|1"],
        ),
    ] {
        let ctx = context();
        let plan =
            gqe_plan(plan_sql(&ctx, sql).await.unwrap()).unwrap_or_else(|e| panic!("{sql}: {e}"));
        let batches = ctx
            .execute_logical_plan(plan)
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(rows(&batches), expected, "{sql}");
    }
}

/// Codex F12 r1 #1-#4: forms that the expansion would get wrong or make too large are refused
/// before execution, each with its reason.
#[tokio::test]
async fn unsupported_grouping_sets_are_refused() {
    // CUBE over 7 keys: 128 grouping sets.
    let cube7 = "SELECT count(*) AS c FROM t GROUP BY CUBE(k, s, v, k + 1, k + 2, k + 3, k + 4)";
    // 2 x 64 branches: a ROLLUP over an input that filters by a CUBE of 6 keys.
    let nested = "SELECT s, count(*) AS c FROM t WHERE v IN (SELECT count(*) FROM t AS x, t AS y \
                  GROUP BY CUBE(x.k, x.s, x.v, y.k, y.s, y.v)) GROUP BY ROLLUP(s)";
    let cases: &[(&str, &str)] = &[
        // #1: DuckDB returns no row over empty input; a constant-only set would return one.
        (
            "SELECT k, count(*) AS c FROM t WHERE v < 0 GROUP BY GROUPING SETS ((k), ('x'))",
            "GQE does not support grouping by constants only",
        ),
        (
            "SELECT k, count(*) AS c FROM t WHERE v < 0 GROUP BY ROLLUP('x', k)",
            "GQE does not support grouping by constants only",
        ),
        (
            "SELECT k, count(*) AS c FROM t GROUP BY CUBE(k, 1 + 1)",
            "GQE does not support grouping by constants only",
        ),
        // #2: each grouping set reads the input again.
        (
            "SELECT k, sum(v) AS sv FROM (SELECT k, v FROM t LIMIT 1) AS x GROUP BY ROLLUP(k)",
            "could see different rows",
        ),
        (
            "SELECT k, sum(v) AS sv FROM t WHERE random() < 2 GROUP BY ROLLUP(k)",
            "could see different rows",
        ),
        (
            "SELECT k, sum(v + random()) AS sv FROM t GROUP BY ROLLUP(k)",
            "could see different rows",
        ),
        // #3: the empty set without aggregates is an aggregate without keys and measures.
        (
            "SELECT k FROM t WHERE v < 0 GROUP BY ROLLUP(k)",
            "the empty grouping set ()",
        ),
        (
            "SELECT k, s FROM t GROUP BY ROLLUP(k, s)",
            "the empty grouping set ()",
        ),
        (
            "SELECT k FROM t GROUP BY GROUPING SETS ((k), ())",
            "the empty grouping set ()",
        ),
        // #4: at most 64 aggregates per query after the expansion.
        (cube7, "at most 64 grouping sets"),
        (nested, "at most 64 grouping sets"),
        // Codex F12 r2 #1: keys that the optimizer folds to constants (CASE WHEN FALSE ...); F12
        // r4 refuses them as computed keys. A constant subquery column stays a column (no
        // dropped key); its padding is refused as computed below the aggregate (F12 r4).
        (
            "SELECT k, c1, count(*) AS c FROM (SELECT k, 1 AS c1 FROM t WHERE v < 0) AS x \
             GROUP BY GROUPING SETS ((k), (c1))",
            "computed below the aggregate",
        ),
        (
            "SELECT k, count(*) AS c FROM t WHERE v < 0 \
             GROUP BY GROUPING SETS ((k), (CASE WHEN FALSE THEN v ELSE 1 END))",
            "GQE supports only columns as grouping keys of grouping sets",
        ),
        (
            "SELECT k, count(*) AS c FROM t WHERE v < 0 \
             GROUP BY ROLLUP(CASE WHEN FALSE THEN v ELSE 1 END, k)",
            "GQE supports only columns as grouping keys of grouping sets",
        ),
        (
            "SELECT k, count(*) AS c FROM t GROUP BY CUBE(k, CASE WHEN FALSE THEN v ELSE 1 END)",
            "GQE supports only columns as grouping keys of grouping sets",
        ),
        // Codex F12 r2 #3: a CUBE mixed with other grouping expressions is bounded on the SQL
        // text, before DataFusion enumerates its sets (here 128).
        (
            "SELECT s, k, count(*) AS c FROM t GROUP BY s, CUBE(k, v, k + 1, k + 2, k + 3, k + 4, \
             k + 5)",
            "at most 64 grouping sets",
        ),
        (
            "SELECT s, count(*) AS c FROM t GROUP BY ROLLUP(s, k), CUBE(v, k + 1, k + 2, k + 3, \
             k + 4)",
            "at most 64 grouping sets",
        ),
        // Codex F12 r3 / F12 r4 whitelist: a grouping key of grouping sets is a bare column.
        (
            "SELECT k + v AS kv, count(*) AS c FROM t GROUP BY ROLLUP(k + v)",
            "GQE supports only columns as grouping keys of grouping sets",
        ),
        (
            "SELECT k + 1 AS k1, sum(v) AS sv FROM t GROUP BY ROLLUP(k + 1)",
            "GQE supports only columns as grouping keys of grouping sets",
        ),
        (
            "SELECT CAST(k AS BIGINT) AS kb, count(*) AS c FROM t GROUP BY ROLLUP(CAST(k AS BIGINT))",
            "GQE supports only columns as grouping keys of grouping sets",
        ),
        // Codex F12 r3 B: an ordinal inside explicit sets stays a literal in DataFusion.
        (
            "SELECT s, k, count(*) AS c FROM t GROUP BY GROUPING SETS ((s), (k, 1))",
            "GQE supports only columns as grouping keys of grouping sets",
        ),
        // A column computed below the aggregate may have another type in GQE than in DataFusion
        // (k + v: INT64 in GQE, Int32 here), so its NULL padding could differ from the branch.
        (
            "SELECT kv, count(*) AS c FROM (SELECT k + v AS kv FROM t) AS x GROUP BY ROLLUP(kv)",
            "computed below the aggregate",
        ),
        // Codex F12 r3: the same key twice in a set (the BOOLEAN b is padded in the second).
        (
            "SELECT b, k, count(*) AS c FROM (SELECT v > 15 AS b, k FROM t) AS x \
             GROUP BY GROUPING SETS ((b, k), (k, k))",
            "the same grouping key twice",
        ),
        (
            "SELECT k, count(*) AS c FROM t GROUP BY k, ROLLUP(k)",
            "the same grouping key twice",
        ),
        // Codex F12 r3: a timestamp padding that is not lowered.
        (
            "SELECT ts, count(*) AS c FROM (SELECT to_timestamp(v) AS ts FROM t) AS x \
             GROUP BY ROLLUP(ts)",
            "GQE has no NULL literal of type Timestamp",
        ),
        // Codex F12 r2 B: GQE has no NULL literal of BOOLEAN or SMALLINT for an excluded key.
        (
            "SELECT b, count(*) AS c FROM (SELECT v > 15 AS b FROM t) AS x GROUP BY ROLLUP(b)",
            "GQE has no NULL literal of type Boolean",
        ),
        (
            "SELECT h, count(*) AS c FROM (SELECT CAST(k AS SMALLINT) AS h FROM t) AS x \
             GROUP BY ROLLUP(h)",
            "GQE has no NULL literal of type Int16",
        ),
        // Codex F12 r2 B / F13 r8: HAVING over several sets is refused (DataFusion moves a
        // predicate that is constant on the empty set below its aggregate without keys).
        (
            "SELECT k, sum(v) AS sv FROM t GROUP BY ROLLUP(k) HAVING k IS NOT NULL",
            "GQE does not support HAVING over ROLLUP, CUBE or several grouping sets",
        ),
        (
            "SELECT k, sum(v) AS sv FROM t GROUP BY ROLLUP(k) HAVING k = 2",
            "GQE does not support HAVING over ROLLUP, CUBE or several grouping sets",
        ),
        // F13 r9 (Codex F12 r8, class B closed): a filter above the expansion that DataFusion
        // pushes into a branch, where the padded key and GROUPING() are literals (a constant
        // predicate below the aggregate of (); DuckDB 1.5.6 returns only NULL|0|30).
        (
            "SELECT * FROM (SELECT k, grouping(k) AS g, sum(v) AS sv FROM t GROUP BY ROLLUP(k)) \
             AS x WHERE coalesce(k, 0) = g",
            "filter pushed into a grouping-set branch",
        ),
        // F13 r10 (Codex F12 r9): the pushed constant joins a filter of the input as a conjunct
        // (`v > 0 AND <constant>`); each conjunct is checked.
        (
            "SELECT * FROM (SELECT k, grouping(k) AS g, sum(v) AS sv FROM \
             (SELECT * FROM t WHERE v > 0) AS i GROUP BY ROLLUP(k)) AS x WHERE coalesce(k, 0) = g",
            "filter pushed into a grouping-set branch",
        ),
        (
            "SELECT * FROM (SELECT k, grouping(k) AS g, sum(v) AS sv FROM t WHERE v > 0 \
             GROUP BY ROLLUP(k)) AS x WHERE coalesce(CAST(k AS INTEGER), 0) = g",
            "filter pushed into a grouping-set branch",
        ),
        // F13 r8 (Codex F12 r7): a window function below the expansion; each branch would
        // number the rows again.
        (
            "SELECT s, sum(v) AS sv FROM (SELECT s, v, row_number() OVER () AS rn FROM t) AS x \
             WHERE rn = 1 GROUP BY ROLLUP(s)",
            "window function",
        ),
        // F13 r8 (Codex F12 r7): the DISTINCT rewrite after the expansion copies the 64 branches
        // again (two DISTINCT aggregates over a join with them); the final plan is bounded.
        (
            "SELECT count(DISTINCT t.s) AS ds, count(DISTINCT t.v) AS dv FROM t JOIN \
             (SELECT x.k FROM t AS x, t AS y, t AS z \
             GROUP BY x.k, CUBE(x.s, x.v, y.k, y.s, y.v, z.k)) AS u ON u.k = t.k",
            "GQE expands at most",
        ),
    ];
    for (sql, message) in cases {
        let ctx = context();
        let error = match plan_sql(&ctx, sql).await.and_then(gqe_plan) {
            Ok(plan) => panic!("{sql}: planned\n{plan}"),
            Err(error) => error.to_string(),
        };
        assert!(error.contains(message), "{sql}: {error}");
    }
    // A CUBE wider than the word: an error, not a panic or a wrapped count.
    let keys: Vec<String> = (0..70).map(|i| format!("k + {i}")).collect();
    let sql = format!(
        "SELECT count(*) AS c FROM t GROUP BY CUBE({})",
        keys.join(", ")
    );
    let ctx = context();
    assert!(
        plan_sql(&ctx, &sql).await.and_then(gqe_plan).is_err(),
        "{sql}"
    );
}

/// Codex F12 r4 #2: a single explicit grouping set pads nothing, so it is an ordinary GROUP BY,
/// also over computed keys (DuckDB 1.5.6 rows).
#[tokio::test]
async fn single_grouping_set_takes_the_plain_path() {
    for (sql, expected) in [
        (
            "SELECT k + 1 AS k1, count(*) AS c FROM t GROUP BY GROUPING SETS ((k + 1))",
            vec!["2|2", "3|1", "NULL|1"],
        ),
        (
            "SELECT k + v AS kv, s, count(*) AS c FROM t GROUP BY GROUPING SETS ((k + v, s))",
            vec!["11|a|1", "21|NULL|1", "42|a|1", "NULL|b|1"],
        ),
    ] {
        let ctx = context();
        let plan =
            gqe_plan(plan_sql(&ctx, sql).await.unwrap()).unwrap_or_else(|e| panic!("{sql}: {e}"));
        assert!(!has_grouping_sets(&plan), "{sql}:\n{plan}");
        let batches = ctx
            .execute_logical_plan(plan)
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        assert_eq!(rows(&batches), expected, "{sql}");
    }
}

/// Codex F12 r8 (major): a single explicit grouping set is not an expansion and does not count
/// against the budget of [`gqe_cli::grouping_sets::MAX_BRANCHES`]. Six CTEs, each joining its
/// predecessor with itself, read the aggregate over `GROUPING SETS ((k))` 65 times; the base plans
/// it (65 aggregates, no UNION), as the plain GROUP BY.
#[tokio::test]
async fn single_grouping_sets_do_not_count_against_the_budget() {
    let ctes = "WITH a0 AS (SELECT k FROM t GROUP BY GROUPING SETS ((k))), \
                a1 AS (SELECT x.k FROM a0 AS x JOIN a0 AS y ON x.k = y.k), \
                a2 AS (SELECT x.k FROM a1 AS x JOIN a1 AS y ON x.k = y.k), \
                a3 AS (SELECT x.k FROM a2 AS x JOIN a2 AS y ON x.k = y.k), \
                a4 AS (SELECT x.k FROM a3 AS x JOIN a3 AS y ON x.k = y.k), \
                a5 AS (SELECT x.k FROM a4 AS x JOIN a4 AS y ON x.k = y.k), \
                a6 AS (SELECT x.k FROM a5 AS x JOIN a5 AS y ON x.k = y.k) ";
    let sql = format!("{ctes}SELECT a6.k FROM a6 JOIN a0 ON a6.k = a0.k");
    let ctx = context();
    let plan =
        gqe_plan(plan_sql(&ctx, &sql).await.unwrap()).unwrap_or_else(|e| panic!("{sql}: {e}"));
    assert!(!has_grouping_sets(&plan), "{sql}:\n{plan}");
    let plain = sql.replace("GROUP BY GROUPING SETS ((k))", "GROUP BY k");
    let ctx = context();
    gqe_plan(plan_sql(&ctx, &plain).await.unwrap()).unwrap_or_else(|e| panic!("{plain}: {e}"));
}

/// Codex F12 r4 #1: the padding tracer visits each (plan node, column) once. 32 layers of
/// `CASE ... THEN a ELSE b END AS a`, `... AS b` would take 2^32 visits without memoization; the
/// planning must finish within 60 seconds (it takes milliseconds).
#[test]
fn padding_tracer_is_memoized() {
    let mut inner = "SELECT k AS a, v AS b, s FROM t".to_string();
    for _ in 0..32 {
        inner = format!(
            "SELECT CASE WHEN s = 'a' THEN a ELSE b END AS a, \
             CASE WHEN s = 'b' THEN b ELSE a END AS b, s FROM ({inner}) AS x"
        );
    }
    let sql = format!("SELECT a, count(*) AS c FROM ({inner}) AS y GROUP BY ROLLUP(a)");
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let result = runtime.block_on(async {
            let ctx = context();
            match plan_sql(&ctx, &sql).await.and_then(gqe_plan) {
                Ok(_) => "planned".to_string(),
                Err(error) => error.to_string(),
            }
        });
        let _ = sender.send(result);
    });
    let result = receiver
        .recv_timeout(std::time::Duration::from_secs(60))
        .expect("the padding tracer did not finish within 60 seconds");
    assert_eq!(
        result, "planned",
        "32 CASE layers of columns keep DataFusion's type"
    );
}
