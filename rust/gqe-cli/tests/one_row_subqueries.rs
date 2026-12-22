// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! F48 piece 3 (Prod-DS query_19, KNOWN-GQE-LIMITS B-22): an uncorrelated scalar subquery that
//! is not one row by construction (`(SELECT d_week_seq FROM date_dim WHERE d_date =
//! '2002-04-24')`) has DuckDB's cardinality check: no row gives NULL, one row its value, more
//! rows fail the query (`crate::subqueries::CheckedOneRowSubqueries`). The F18 hoist then admits
//! it inside query_19's `max(CAST((SELECT max(d_date) ...) AS TIMESTAMP))`.
//!
//! The plans are executed by DataFusion over three `d` tables (the date once, never, twice); the
//! expected rows are DuckDB 1.5.6's (`p3.py` in the F48 work log; DuckDB prints the timestamp
//! `2002-04-25 00:00:00`, DataFusion `2002-04-25T00:00:00`).

use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, Date32Array, Int32Array, RecordBatch};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::datasource::MemTable;
use datafusion::logical_expr::LogicalPlan;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_substrait::logical_plan::producer::to_substrait_plan;
use gqe_cli::validate::{gqe_plan, plan_sql};

/// Days since 1970-01-01 of 2002-04-24, 2002-04-25 and 2002-05-01.
const APR24: i32 = 11801;
const APR25: i32 = 11802;
const MAY01: i32 = 11808;

/// A context with `t` and the `d` rows (d_date, d_week_seq).
fn context(d: &[(i32, i32)]) -> SessionContext {
    let d: Vec<(i32, Option<i32>)> = d.iter().map(|r| (r.0, Some(r.1))).collect();
    context_nullable(&d)
}

/// [`context`] with NULL week numbers.
fn context_nullable(d: &[(i32, Option<i32>)]) -> SessionContext {
    let ctx = SessionContext::new_with_config(SessionConfig::new());
    gqe_cli::functions::register_gqe_functions(&ctx);
    let d_schema = Arc::new(Schema::new(vec![
        Field::new("d_date", DataType::Date32, true),
        Field::new("d_week_seq", DataType::Int32, true),
    ]));
    let d_batch = RecordBatch::try_new(
        d_schema.clone(),
        vec![
            Arc::new(Date32Array::from(d.iter().map(|r| r.0).collect::<Vec<_>>())) as ArrayRef,
            Arc::new(Int32Array::from(d.iter().map(|r| r.1).collect::<Vec<_>>())),
        ],
    )
    .unwrap();
    ctx.register_table("d", Arc::new(MemTable::try_new(d_schema, vec![vec![d_batch]]).unwrap()))
        .unwrap();
    let t_schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, true),
        Field::new("w", DataType::Int32, true),
        Field::new("dt", DataType::Date32, true),
    ]));
    let t_batch = RecordBatch::try_new(
        t_schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 1])) as ArrayRef,
            Arc::new(Int32Array::from(vec![Some(10), Some(11), None, Some(10)])),
            Arc::new(Date32Array::from(vec![APR25, MAY01, APR24, APR24])),
        ],
    )
    .unwrap();
    ctx.register_table("t", Arc::new(MemTable::try_new(t_schema, vec![vec![t_batch]]).unwrap()))
        .unwrap();
    ctx
}

const ONE: [(i32, i32); 3] = [(APR24, 10), (APR25, 10), (MAY01, 11)];
const NONE: [(i32, i32); 2] = [(APR25, 10), (MAY01, 11)];
const TWO: [(i32, i32); 3] = [(APR24, 10), (APR24, 11), (MAY01, 11)];

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Runtime::new().unwrap()
}

fn plan(ctx: &SessionContext, sql: &str) -> datafusion::common::Result<LogicalPlan> {
    runtime().block_on(async {
        let plan = gqe_plan(plan_sql(ctx, sql).await?)?;
        to_substrait_plan(&plan, &ctx.state())?;
        Ok(plan)
    })
}

fn checked(plan: &LogicalPlan) -> bool {
    plan.display_indent().to_string().contains("__gqe_one_row_count")
}

fn execute(ctx: &SessionContext, sql: &str) -> datafusion::common::Result<Vec<String>> {
    let plan = plan(ctx, sql)?;
    assert!(checked(&plan), "{sql}\nis not checked:\n{}", plan.display_indent());
    runtime().block_on(async {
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

const W: &str = "(SELECT d_week_seq FROM d WHERE d_date = '2002-04-24')";

/// The shapes, with DuckDB 1.5.6's rows for `d` = ONE and NONE (TWO: DuckDB fails).
fn cases() -> Vec<(&'static str, String, Vec<&'static str>, Vec<&'static str>)> {
    vec![
        (
            "filter",
            format!("SELECT k, w FROM t WHERE w = {W} ORDER BY k, dt"),
            vec!["1|10", "1|10"],
            vec![],
        ),
        (
            "IN subquery (query_19's CTEs)",
            format!(
                "SELECT k, dt FROM t WHERE dt IN (SELECT d_date FROM d WHERE d_week_seq = {W}) \
                 ORDER BY k, dt"
            ),
            vec!["1|2002-04-24", "1|2002-04-25", "3|2002-04-24"],
            vec![],
        ),
        (
            "select list",
            format!("SELECT k, {W} AS w FROM t ORDER BY k, dt"),
            vec!["1|10", "1|10", "2|10", "3|10"],
            vec!["1|NULL", "1|NULL", "2|NULL", "3|NULL"],
        ),
        (
            "aggregate argument (query_19's max_week_ts)",
            format!(
                "SELECT k, max(CAST((SELECT max(d_date) FROM d WHERE d_week_seq = {W}) AS \
                 TIMESTAMP)) AS ts FROM t GROUP BY k ORDER BY k"
            ),
            vec![
                "1|2002-04-25T00:00:00",
                "2|2002-04-25T00:00:00",
                "3|2002-04-25T00:00:00",
            ],
            vec!["1|NULL", "2|NULL", "3|NULL"],
        ),
    ]
}

#[test]
fn checked_subqueries_compute_duckdb_rows() {
    let mut failures = vec![];
    for (origin, sql, one, none) in cases() {
        for (d, rows) in [(&ONE[..], one), (&NONE[..], none)] {
            match execute(&context(d), &sql) {
                Ok(got) if got == rows => {}
                Ok(got) => failures.push(format!("{origin} ({d:?}): {got:?}, DuckDB {rows:?}")),
                Err(e) => failures.push(format!("{origin} ({d:?}): {e}")),
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// DuckDB 1.5.6: "More than one row returned by a subquery used as an expression".
#[test]
fn more_than_one_row_fails() {
    let mut failures = vec![];
    for (origin, sql, ..) in cases() {
        if let Ok(rows) = execute(&context(&TWO), &sql) {
            failures.push(format!("{origin}: returns {rows:?}"));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Subqueries that are one row by construction (an ungrouped aggregate, a FROM-less SELECT),
/// LIMIT 1, and correlated subqueries keep their plans (no check).
#[test]
fn other_subqueries_are_not_checked() {
    let ctx = context(&ONE);
    let mut failures = vec![];
    for sql in [
        "SELECT k FROM t WHERE w = (SELECT max(d_week_seq) FROM d)",
        "SELECT k FROM t WHERE w = (SELECT 10)",
        "SELECT k FROM t WHERE w = (SELECT d_week_seq FROM d WHERE d_date = '2002-04-24' LIMIT 1)",
        "SELECT k, (SELECT max(d_week_seq) FROM d WHERE d.d_date = t.dt) AS w FROM t",
    ] {
        if let Ok(p) = plan(&ctx, sql)
            && checked(&p)
        {
            failures.push(format!("{sql}: checked\n{}", p.display_indent()));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Review B8: the date once with a NULL week number: the subquery's one value is NULL (DuckDB
/// 1.5.6: the filter keeps no row, the select list is NULL).
#[test]
fn one_null_row_is_null() {
    let ctx = context_nullable(&[(APR24, None), (APR25, Some(10)), (MAY01, Some(11))]);
    let filter = format!("SELECT k, w FROM t WHERE w = {W} ORDER BY k, dt");
    assert_eq!(execute(&ctx, &filter).unwrap(), Vec::<String>::new());
    let select = format!("SELECT k, {W} AS w FROM t ORDER BY k, dt");
    assert_eq!(
        execute(&ctx, &select).unwrap(),
        ["1|NULL", "1|NULL", "2|NULL", "3|NULL"]
    );
}

/// Review B8: a correlated scalar subquery with a checked nested one. DuckDB 1.5.6:
/// `1|2002-04-25, 1|2002-04-25, 2|NULL, 3|NULL` (date once), all NULL (once with a NULL week).
#[test]
fn correlated_subqueries_with_a_checked_nested_one() {
    let sql = format!(
        "SELECT k, (SELECT max(d_date) FROM d WHERE d.d_week_seq = t.w AND d.d_week_seq = {W}) \
         AS m FROM t ORDER BY k, dt"
    );
    let cases: [(Vec<(i32, Option<i32>)>, &[&str]); 2] = [
        (
            ONE.iter().map(|r| (r.0, Some(r.1))).collect(),
            &["1|2002-04-25", "1|2002-04-25", "2|NULL", "3|NULL"],
        ),
        (
            vec![(APR24, None), (APR25, Some(10)), (MAY01, Some(11))],
            &["1|NULL", "1|NULL", "2|NULL", "3|NULL"],
        ),
    ];
    for (d, rows) in cases {
        let ctx = context_nullable(&d);
        assert_eq!(execute(&ctx, &sql).unwrap(), rows, "{d:?}");
    }
    let ctx = context(&TWO);
    assert!(execute(&ctx, &sql).is_err(), "two rows must fail");
}

/// Review B7: a DOUBLE subquery output is not checked (MIN over NaN is not a value of the
/// subquery in every engine); it keeps the base plan or refusal.
#[test]
fn double_outputs_are_not_checked() {
    let ctx = context(&ONE);
    let sql = format!(
        "SELECT k FROM t WHERE CAST(w AS DOUBLE) = (SELECT CAST(d_week_seq AS DOUBLE) FROM d \
         WHERE d_date = '2002-04-24')"
    );
    if let Ok(p) = plan(&ctx, &sql) {
        assert!(!checked(&p), "{}", p.display_indent());
    }
}
