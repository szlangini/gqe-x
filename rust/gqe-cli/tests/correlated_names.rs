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

//! b094 triage (SNB bi-14a/b): correlated subqueries whose correlation runs through two inner
//! columns of one name (bi-14's `Message m, Message r ... Person1Id = r.CreatorPersonId AND
//! Person2Id = m.CreatorPersonId`), or through an inner column with the name of the subquery's
//! output column (an IN). DataFusion 52.5's decorrelation, and GQE's F25b marks built the same
//! way, re-qualify the pulled-up columns by the subquery alias only, so both join keys named one
//! column and a correlation was lost (bi-14's reply scores were 0).
//!
//! The scalar case reaches GQE's scalar-subquery decorrelation (crate::subqueries). Every case
//! runs GQE's plan in DataFusion over nation (the 25 TPC-H nations) and compares the rows with
//! DuckDB 1.5.6's (`test/resource/gqex_tpch_sf0.01/b094_correlated_name_collisions_duckdb.py`).

use std::sync::Arc;

use datafusion::arrow::array::{Int64Array, RecordBatch};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::datasource::MemTable;
use datafusion::logical_expr::{LogicalPlan, LogicalPlanBuilder, col, in_subquery, out_ref_col};
use datafusion::optimizer::{OptimizerContext, OptimizerRule};
use datafusion::prelude::{DataFrame, SessionContext};
use datafusion_substrait::logical_plan::producer::to_substrait_plan;
use gqe_cli::correlated_names::DisambiguateCorrelatedColumns;
use gqe_cli::validate::{gqe_plan, plan_sql};

/// The region of each TPC-H nation, by n_nationkey.
const REGIONS: [i64; 25] = [
    0, 1, 1, 1, 4, 0, 3, 3, 2, 2, 4, 4, 2, 4, 0, 0, 0, 1, 2, 3, 4, 2, 3, 3, 1,
];

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Runtime::new().unwrap()
}

fn context() -> SessionContext {
    let ctx = SessionContext::new();
    gqe_cli::functions::register_gqe_functions(&ctx);
    let schema = Arc::new(Schema::new(vec![
        Field::new("n_nationkey", DataType::Int64, false),
        Field::new("n_regionkey", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int64Array::from((0..25).collect::<Vec<i64>>())),
            Arc::new(Int64Array::from(REGIONS.to_vec())),
        ],
    )
    .unwrap();
    ctx.register_table(
        "nation",
        Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap()),
    )
    .unwrap();
    ctx
}

/// GQE's plan of `sql`, its Substrait plan produced, executed by DataFusion: the rows, columns
/// joined by `|`.
fn run(ctx: &SessionContext, sql: &str) -> Vec<String> {
    try_run(ctx, sql).unwrap()
}

/// [`run`], or the planning or execution error.
fn try_run(ctx: &SessionContext, sql: &str) -> datafusion::common::Result<Vec<String>> {
    let plan = runtime().block_on(plan_sql(ctx, sql))?;
    try_run_plan(ctx, plan)
}

/// GQE's plan of the unoptimized plan of `df`, executed as by [`try_run`].
fn try_run_plan(ctx: &SessionContext, df: DataFrame) -> datafusion::common::Result<Vec<String>> {
    let rt = runtime();
    let plan: LogicalPlan = gqe_plan(df)?;
    to_substrait_plan(&plan, &ctx.state())?;
    let batches = rt.block_on(async { ctx.execute_logical_plan(plan).await?.collect().await })?;
    let mut rows = vec![];
    for batch in batches {
        for i in 0..batch.num_rows() {
            let row: Vec<String> = batch
                .columns()
                .iter()
                .map(|c| array_value_to_string(c, i).unwrap())
                .collect();
            rows.push(row.join("|"));
        }
    }
    Ok(rows)
}

/// A mark in an aggregate's CASE with a nested EXISTS on a correlated column (bi-14's shape),
/// EXISTS and NOT EXISTS in a WHERE (semi and anti joins), EXISTS under OR (a mark from a filter)
/// an IN whose output column has a correlated column's name, an EXISTS over a derived table and a
/// scalar subquery with an aggregate: DuckDB's rows. With a lost
/// correlation the subquery holds for the pairs a = b with a.n_nationkey < 5 instead. b094 r3: a
/// derived table in a nested subquery binds r again only within itself, so the nested subquery's
/// `x.n_nationkey = r.n_nationkey` reads the outer r and is renamed (it failed with "No field named
/// r.n_nationkey").
#[test]
fn correlations_through_columns_of_one_name_keep_both_keys() {
    let ctx = context();
    let cases: [(&str, &str, &[&str]); 14] = [
        (
            "b094_mark_in_aggregate",
            "SELECT a.n_regionkey AS g, sum(CASE WHEN EXISTS (SELECT 1 FROM nation m, nation r \
             WHERE m.n_nationkey = r.n_regionkey AND a.n_nationkey = r.n_nationkey AND \
             b.n_nationkey = m.n_nationkey AND EXISTS (SELECT 1 FROM nation x WHERE \
             x.n_nationkey = r.n_nationkey AND x.n_regionkey < 5)) THEN 4 ELSE 0 END) AS score, \
             count(*) AS pairs FROM nation a JOIN nation b ON a.n_regionkey = b.n_regionkey \
             GROUP BY a.n_regionkey ORDER BY g",
            &["0|20|25", "1|20|25", "2|0|25", "3|0|25", "4|20|25"],
        ),
        (
            "b094_semi",
            "SELECT a.n_regionkey AS g, count(*) AS hits FROM nation a JOIN nation b ON \
             a.n_regionkey = b.n_regionkey WHERE EXISTS (SELECT 1 FROM nation m, nation r WHERE \
             m.n_nationkey = r.n_regionkey AND a.n_nationkey = r.n_nationkey AND b.n_nationkey = \
             m.n_nationkey) GROUP BY a.n_regionkey ORDER BY g",
            &["0|5", "1|5", "4|5"],
        ),
        (
            "b094_anti",
            "SELECT a.n_regionkey AS g, count(*) AS misses FROM nation a JOIN nation b ON \
             a.n_regionkey = b.n_regionkey WHERE NOT EXISTS (SELECT 1 FROM nation m, nation r \
             WHERE m.n_nationkey = r.n_regionkey AND a.n_nationkey = r.n_nationkey AND \
             b.n_nationkey = m.n_nationkey) GROUP BY a.n_regionkey ORDER BY g",
            &["0|20", "1|20", "2|25", "3|25", "4|20"],
        ),
        (
            "b094_mark_in_filter",
            "SELECT a.n_regionkey AS g, count(*) AS hits FROM nation a JOIN nation b ON \
             a.n_regionkey = b.n_regionkey WHERE a.n_nationkey < 0 OR EXISTS (SELECT 1 FROM \
             nation m, nation r WHERE m.n_nationkey = r.n_regionkey AND a.n_nationkey = \
             r.n_nationkey AND b.n_nationkey = m.n_nationkey) GROUP BY a.n_regionkey ORDER BY g",
            &["0|5", "1|5", "4|5"],
        ),
        (
            "b094_in_output_name",
            "SELECT a.n_regionkey AS g, count(*) AS hits FROM nation a JOIN nation b ON \
             a.n_regionkey = b.n_regionkey WHERE a.n_nationkey IN (SELECT r.n_nationkey FROM \
             nation m, nation r WHERE m.n_nationkey = r.n_regionkey AND b.n_nationkey = \
             m.n_nationkey) GROUP BY a.n_regionkey ORDER BY g",
            &["0|5", "1|5", "4|5"],
        ),
        (
            "b094_derived_table",
            "SELECT a.n_regionkey AS g, count(*) AS hits FROM nation a JOIN nation b ON \
             a.n_regionkey = b.n_regionkey WHERE EXISTS (SELECT 1 FROM (SELECT n_nationkey FROM \
             nation) m, nation r WHERE m.n_nationkey = r.n_regionkey AND a.n_nationkey = \
             r.n_nationkey AND b.n_nationkey = m.n_nationkey) GROUP BY a.n_regionkey ORDER BY g",
            &["0|5", "1|5", "4|5"],
        ),
        (
            "b094_scalar",
            "SELECT a.n_nationkey AS k, (SELECT max(r.n_regionkey) FROM nation m, nation r WHERE \
             m.n_nationkey = r.n_regionkey AND a.n_regionkey = m.n_nationkey AND a.n_nationkey = \
             r.n_nationkey) AS v FROM nation a WHERE a.n_nationkey < 8 ORDER BY k",
            &["0|0", "1|1", "2|1", "3|1", "4|4", "5|0", "6|3", "7|3"],
        ),
        (
            "b094_nested_binding",
            "SELECT a.n_regionkey AS g, sum(CASE WHEN EXISTS (SELECT 1 FROM nation m, nation r \
             WHERE m.n_nationkey = r.n_regionkey AND a.n_nationkey = r.n_nationkey AND \
             b.n_nationkey = m.n_nationkey AND EXISTS (SELECT 1 FROM nation x WHERE \
             x.n_nationkey = r.n_nationkey AND x.n_nationkey > 4)) THEN 1 ELSE 0 END) AS hits \
             FROM nation a JOIN nation b ON a.n_regionkey = b.n_regionkey GROUP BY a.n_regionkey \
             ORDER BY g",
            &["0|4", "1|2", "2|0", "3|0", "4|4"],
        ),
        (
            "b094_shadowed_binding",
            "SELECT a.n_regionkey AS g, count(*) AS hits FROM nation a JOIN nation b ON \
             a.n_regionkey = b.n_regionkey WHERE EXISTS (SELECT 1 FROM nation m, nation r WHERE \
             m.n_nationkey = r.n_regionkey AND a.n_nationkey = r.n_nationkey AND b.n_nationkey = \
             m.n_nationkey AND EXISTS (SELECT 1 FROM nation r WHERE r.n_regionkey = \
             m.n_regionkey AND EXISTS (SELECT 1 FROM nation y WHERE y.n_regionkey = \
             r.n_nationkey))) GROUP BY a.n_regionkey ORDER BY g",
            &["0|5", "1|5", "4|5"],
        ),
        (
            "b094_scalar_aggregate",
            "SELECT a.n_nationkey AS k, (SELECT sum(m.n_nationkey * 100 + r.n_nationkey) FROM \
             nation m, nation r WHERE m.n_nationkey = r.n_regionkey AND a.n_regionkey = \
             m.n_nationkey AND a.n_nationkey = r.n_nationkey) AS v FROM nation a WHERE \
             a.n_nationkey < 8 ORDER BY k",
            &[
                "0|0", "1|101", "2|102", "3|103", "4|404", "5|5", "6|306", "7|307",
            ],
        ),
        (
            "b094_exists_output_name",
            "SELECT count(*) AS c FROM nation a WHERE EXISTS (SELECT r.n_nationkey FROM nation \
             m, nation r WHERE m.n_nationkey = a.n_nationkey AND m.n_regionkey = r.n_nationkey)",
            &["25"],
        ),
        (
            "b094_scalar_output_name",
            "SELECT a.n_nationkey AS k, (SELECT max(r.n_regionkey) AS n_nationkey FROM nation r \
             WHERE r.n_nationkey = a.n_nationkey + 1) AS v FROM nation a WHERE a.n_nationkey < 8 \
             ORDER BY k",
            &["0|1", "1|1", "2|1", "3|4", "4|0", "5|3", "6|3", "7|2"],
        ),
        (
            "b094_derived_table_rebinding",
            "SELECT a.n_regionkey AS g, sum(CASE WHEN EXISTS (SELECT 1 FROM nation m, nation r \
             WHERE m.n_nationkey = r.n_regionkey AND a.n_nationkey = r.n_nationkey AND \
             b.n_nationkey = m.n_nationkey AND EXISTS (SELECT 1 FROM (SELECT r.n_nationkey FROM \
             nation r WHERE r.n_nationkey > 4) x WHERE x.n_nationkey = r.n_nationkey)) THEN 1 \
             ELSE 0 END) AS hits FROM nation a JOIN nation b ON a.n_regionkey = b.n_regionkey \
             GROUP BY a.n_regionkey ORDER BY g",
            &["0|4", "1|2", "2|0", "3|0", "4|4"],
        ),
        (
            "b094_derived_table_rebinding_semi",
            "SELECT a.n_regionkey AS g, count(*) AS hits FROM nation a JOIN nation b ON \
             a.n_regionkey = b.n_regionkey WHERE EXISTS (SELECT 1 FROM nation m, nation r WHERE \
             m.n_nationkey = r.n_regionkey AND a.n_nationkey = r.n_nationkey AND b.n_nationkey = \
             m.n_nationkey AND EXISTS (SELECT 1 FROM (SELECT r.n_nationkey FROM nation r WHERE \
             r.n_nationkey > 4) x WHERE x.n_nationkey = r.n_nationkey)) GROUP BY a.n_regionkey \
             ORDER BY g",
            &["0|4", "1|2", "4|4"],
        ),
    ];
    let mut failures = vec![];
    for (name, sql, expected) in cases {
        match try_run(&ctx, sql) {
            Ok(got) if got == expected => {}
            Ok(got) => failures.push(format!("{name}: got {got:?}, DuckDB {expected:?}")),
            Err(e) => failures.push(format!("{name}: failed ({e}), DuckDB {expected:?}")),
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The output column names of GQE's plan of `sql`.
fn output_names(ctx: &SessionContext, sql: &str) -> datafusion::common::Result<Vec<String>> {
    let rt = runtime();
    let plan = gqe_plan(rt.block_on(plan_sql(ctx, sql))?)?;
    Ok(plan
        .schema()
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .collect())
}

/// b094 r2: the renaming keeps every output name. An unaliased scalar subquery whose aggregate
/// reads a renamed column keeps the aggregate's name (`max(r.n_regionkey)`, as without a collision;
/// DuckDB names the column by the subquery's SQL text, `(SELECT max(r.n_regionkey) FROM ...)`, for
/// every unaliased scalar subquery, which GQE does not reproduce); a projected IN output and an
/// aliased scalar subquery keep theirs. No generated `__gqe` name reaches the result.
#[test]
fn renamed_columns_keep_output_names() {
    let ctx = context();
    let cases: [(&str, &[&str]); 3] = [
        (
            "SELECT a.n_nationkey, (SELECT max(r.n_regionkey) FROM nation m, nation r WHERE \
             m.n_nationkey = r.n_regionkey AND a.n_regionkey = m.n_nationkey AND a.n_nationkey = \
             r.n_nationkey) FROM nation a WHERE a.n_nationkey < 8 ORDER BY a.n_nationkey",
            &["n_nationkey", "max(r.n_regionkey)"],
        ),
        (
            "SELECT a.n_nationkey, (SELECT sum(m.n_nationkey * 100 + r.n_nationkey) FROM nation m, \
             nation r WHERE m.n_nationkey = r.n_regionkey AND a.n_regionkey = m.n_nationkey AND \
             a.n_nationkey = r.n_nationkey) FROM nation a ORDER BY a.n_nationkey",
            &[
                "n_nationkey",
                "sum(m.n_nationkey * Int64(100) + r.n_nationkey)",
            ],
        ),
        (
            "SELECT a.n_nationkey AS k, (SELECT max(r.n_regionkey) AS n_nationkey FROM nation r \
             WHERE r.n_nationkey = a.n_nationkey + 1) AS v FROM nation a ORDER BY k",
            &["k", "v"],
        ),
    ];
    let mut failures = vec![];
    for (sql, expected) in cases {
        match output_names(&ctx, sql) {
            Ok(names) if names == expected => {}
            got => failures.push(format!("{sql}: {got:?}, expected {expected:?}")),
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    let rows = run(&ctx, cases[0].0);
    assert_eq!(
        rows,
        ["0|0", "1|1", "2|1", "3|1", "4|4", "5|0", "6|3", "7|3"]
    );
}

/// b094 r2: a NOT IN whose output column has the correlated column's name runs as its twin
/// without the collision (the output renamed to `k`). Neither is DuckDB's result: DataFusion's
/// anti join for a correlated NOT IN is not NULL-aware (KNOWN-GQE-LIMITS B-27, class B for numeric
/// keys; DuckDB 1.5.6: 20, 20, 25, 25, 20); before the renaming the collision gave 20, 21, 20, 20,
/// 20.
#[test]
fn not_in_with_null_keys_runs_as_without_the_collision() {
    let ctx = context();
    let colliding = "SELECT a.n_regionkey AS g, count(*) AS c FROM nation a JOIN nation b ON \
                     a.n_regionkey = b.n_regionkey WHERE a.n_nationkey NOT IN (SELECT \
                     r.n_nationkey FROM (SELECT CASE WHEN n_nationkey = 3 THEN NULL ELSE \
                     n_nationkey END AS n_nationkey, n_regionkey FROM nation) r, nation m WHERE \
                     m.n_nationkey = r.n_regionkey AND b.n_nationkey = m.n_nationkey) GROUP BY \
                     a.n_regionkey ORDER BY g";
    let twin = colliding.replace("r.n_nationkey FROM", "r.k FROM").replace(
        "ELSE n_nationkey END AS n_nationkey",
        "ELSE n_nationkey END AS k",
    );
    assert_ne!(colliding, twin);
    let rows = run(&ctx, colliding);
    assert_eq!(rows, run(&ctx, &twin));
    assert_eq!(rows, ["0|20", "1|21", "2|25", "3|25", "4|20"]);
}

/// The analyzed plan of `sql`, as the optimizer receives it.
fn analyzed(ctx: &SessionContext, sql: &str) -> LogicalPlan {
    let rt = runtime();
    let state = ctx.state();
    let plan = rt.block_on(state.create_logical_plan(sql)).unwrap();
    state
        .analyzer()
        .execute_and_check(plan, state.config_options(), |_, _| {})
        .unwrap()
}

/// b094 r2: without a collision the rule changes nothing (the plan is identical), also for an
/// output column that shares no name with a correlated column and for nested subqueries; with one
/// it rewrites.
#[test]
fn plans_without_a_collision_are_unchanged() {
    let ctx = context();
    let rule = DisambiguateCorrelatedColumns::new();
    let config = OptimizerContext::new();
    let unchanged = [
        "SELECT count(*) FROM nation a WHERE EXISTS (SELECT 1 FROM nation r WHERE r.n_regionkey = \
         a.n_nationkey)",
        "SELECT count(*) FROM nation a WHERE a.n_nationkey IN (SELECT r.n_nationkey FROM nation r \
         WHERE r.n_regionkey = a.n_regionkey)",
        "SELECT a.n_nationkey, (SELECT max(r.n_regionkey) FROM nation r WHERE r.n_nationkey = \
         a.n_nationkey) AS v FROM nation a",
        "SELECT count(*) FROM nation a WHERE EXISTS (SELECT 1 FROM nation m, nation r WHERE \
         m.n_nationkey = r.n_regionkey AND m.n_regionkey = a.n_regionkey AND EXISTS (SELECT 1 \
         FROM nation x WHERE x.n_nationkey = r.n_nationkey))",
        "SELECT count(*) FROM nation a WHERE NOT EXISTS (SELECT 1 FROM nation m, nation r WHERE \
         m.n_nationkey = r.n_regionkey AND a.n_nationkey = r.n_nationkey)",
    ];
    for sql in unchanged {
        let plan = analyzed(&ctx, sql);
        let before = format!("{}", plan.display_indent_schema());
        let result = rule.rewrite(plan, &config).unwrap();
        assert!(!result.transformed, "{sql}");
        assert_eq!(
            format!("{}", result.data.display_indent_schema()),
            before,
            "{sql}"
        );
    }
    let colliding = "SELECT count(*) FROM nation a JOIN nation b ON a.n_regionkey = b.n_regionkey \
                     WHERE EXISTS (SELECT 1 FROM nation m, nation r WHERE m.n_nationkey = \
                     r.n_regionkey AND a.n_nationkey = r.n_nationkey AND b.n_nationkey = \
                     m.n_nationkey)";
    let result = rule.rewrite(analyzed(&ctx, colliding), &config).unwrap();
    assert!(result.transformed);
    let text = format!("{}", result.data.display_indent());
    assert!(
        text.contains("n_nationkey__gqe_m") && text.contains("n_nationkey__gqe_r"),
        "{text}"
    );
}

/// b094 r3: a collision whose correlated filter sits under a derived table or a union arm is
/// refused, never answered: the renamed column does not reach the decorrelation (DataFusion fails
/// with "No field named t.n_nationkey__gqe_m" or leaves an outer reference that Substrait cannot
/// express). DuckDB 1.5.6 answers each SQL case with 0|5, 1|5, 4|5. A plan whose alias reads the
/// renamed column directly (built here; SQL puts a projection between) is refused by the rule
/// itself: it would otherwise decorrelate the original, colliding plan.
#[test]
fn collisions_under_aliases_and_unions_are_refused() {
    let ctx = context();
    let pairs = "FROM nation a JOIN nation b ON a.n_regionkey = b.n_regionkey";
    let correlated = "nation m, nation r WHERE m.n_nationkey = r.n_regionkey AND a.n_nationkey = \
                      r.n_nationkey AND b.n_nationkey = m.n_nationkey";
    let refused = [
        format!(
            "SELECT a.n_regionkey AS g, count(*) AS hits {pairs} WHERE EXISTS (SELECT 1 FROM \
             (SELECT m.n_nationkey FROM {correlated}) t) GROUP BY a.n_regionkey ORDER BY g"
        ),
        format!(
            "SELECT a.n_regionkey AS g, count(*) AS hits {pairs} WHERE EXISTS (SELECT * FROM \
             (SELECT * FROM {correlated}) t) GROUP BY a.n_regionkey ORDER BY g"
        ),
        format!(
            "SELECT a.n_regionkey AS g, count(*) AS hits {pairs} WHERE EXISTS (SELECT 1 FROM \
             {correlated} UNION ALL SELECT 1 FROM nation z WHERE z.n_nationkey < 0) GROUP BY \
             a.n_regionkey ORDER BY g"
        ),
        format!(
            "SELECT a.n_regionkey AS g, count(*) AS hits {pairs} WHERE a.n_nationkey IN (SELECT \
             r.n_nationkey FROM nation m, nation r WHERE m.n_nationkey = r.n_regionkey AND \
             b.n_nationkey = m.n_nationkey UNION ALL SELECT z.n_nationkey FROM nation z WHERE \
             z.n_nationkey < 0) GROUP BY a.n_regionkey ORDER BY g"
        ),
    ];
    for sql in &refused {
        let result = try_run(&ctx, sql);
        assert!(result.is_err(), "{sql}: {result:?}");
    }

    // a.n_regionkey IN (SELECT t.n_regionkey AS n_nationkey FROM <alias t directly over the
    // filter r.n_nationkey = a.n_nationkey>): the correlated r.n_nationkey has the output's name.
    let inner = LogicalPlanBuilder::from(analyzed(&ctx, "SELECT * FROM nation r"))
        .filter(col("r.n_nationkey").eq(out_ref_col(DataType::Int64, "a.n_nationkey")))
        .unwrap()
        .alias("t")
        .unwrap()
        .project(vec![col("t.n_regionkey").alias("n_nationkey")])
        .unwrap()
        .build()
        .unwrap();
    let plan = LogicalPlanBuilder::from(analyzed(&ctx, "SELECT * FROM nation a"))
        .filter(in_subquery(col("a.n_regionkey"), Arc::new(inner)))
        .unwrap()
        .build()
        .unwrap();
    let rule = DisambiguateCorrelatedColumns::new();
    let rewritten = rule.rewrite(plan.clone(), &OptimizerContext::new());
    assert!(
        rewritten.as_ref().is_err_and(|e| e
            .to_string()
            .contains("gqe_disambiguate_correlated_columns")),
        "{:?}",
        rewritten.map(|r| r.data.display_indent().to_string())
    );
    let result = try_run_plan(&ctx, DataFrame::new(ctx.state(), plan));
    assert!(result.is_err(), "{result:?}");
}
