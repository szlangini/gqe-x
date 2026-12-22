// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! F48 piece 2, F16c (Prod-DS query_19): `SUM op c * SUM` filter comparisons of stored DECIMALs
//! with a written decimal literal c, computed as exact INT64 comparisons of the scaled sums
//! (`crate::scaled_compare`).
//!
//! DuckDB 1.5.6 compares `0.18 >= 0.9 * 0.20` in DECIMAL (true); FLOAT64 computes 0.9 * 0.2 as
//! 0.18000000000000002 (false). The tables are planned as the campaign's batch client plans them
//! (default session options, so `0.9` is a DOUBLE literal; the server's types; the manifest). The
//! lowered plans are executed by DataFusion; the expected rows are DuckDB 1.5.6's (`p2.py` in the
//! F48 work log).

use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, Decimal128Array, Int32Array, RecordBatch};
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::common::TableReference;
use datafusion::datasource::MemTable;
use datafusion::logical_expr::LogicalPlan;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_substrait::logical_plan::producer::to_substrait_plan;
use gqe_cli::validate::{gqe_plan, plan_sql};

const MANIFEST: &str = r#"{"format": "gqe-x/load_manifest/3", "tables": [
    {"gqe_name": "store", "columns": [
        {"name": "k", "duckdb_type": "INTEGER", "gqe_type": "INTEGER", "export_expr": "\"k\"", "rule": null},
        {"name": "price", "duckdb_type": "DECIMAL(7,2)", "gqe_type": "DOUBLE", "export_expr": "CAST(\"price\" AS DOUBLE)", "rule": "L1"},
        {"name": "p3", "duckdb_type": "DECIMAL(7,3)", "gqe_type": "DOUBLE", "export_expr": "CAST(\"p3\" AS DOUBLE)", "rule": "L1"}]},
    {"gqe_name": "cat", "columns": [
        {"name": "k", "duckdb_type": "INTEGER", "gqe_type": "INTEGER", "export_expr": "\"k\"", "rule": null},
        {"name": "price", "duckdb_type": "DECIMAL(7,2)", "gqe_type": "DOUBLE", "export_expr": "CAST(\"price\" AS DOUBLE)", "rule": "L1"}]},
    {"gqe_name": "big", "columns": [
        {"name": "k", "duckdb_type": "INTEGER", "gqe_type": "INTEGER", "export_expr": "\"k\"", "rule": null},
        {"name": "v", "duckdb_type": "DECIMAL(15,2)", "gqe_type": "DOUBLE", "export_expr": "CAST(\"v\" AS DOUBLE)", "rule": "L1"}]}]}"#;

fn server_schema(table: &str) -> Schema {
    let stored = DataType::Decimal128(15, 2);
    let mut fields = vec![Field::new("k", DataType::Int32, true)];
    match table {
        "store" => {
            fields.push(Field::new("price", stored.clone(), true));
            fields.push(Field::new("p3", stored, true));
        }
        "cat" => fields.push(Field::new("price", stored, true)),
        _ => fields.push(Field::new("v", stored, true)),
    }
    Schema::new(fields)
}

fn planning_schema(table: &str) -> SchemaRef {
    let schema = gqe_cli::l2::L2Types::from_manifest(MANIFEST)
        .unwrap()
        .server_table(table, &server_schema(table))
        .unwrap()
        .unwrap();
    Arc::new(gqe_cli::client::all_nullable(&schema))
}

/// `store` rows (k, price in cents, p3 in thousandths).
const STORE: [(i32, Option<i128>, Option<i128>); 10] = [
    (1, Some(4000), Some(1500)),
    (1, Some(5000), None),
    (2, Some(11000), Some(1)),
    (3, Some(11001), None),
    (4, None, None),
    (5, Some(10), None),
    (5, Some(20), None),
    (6, Some(-900), None),
    (7, Some(18), None),
    (8, Some(17), None),
];

/// `cat` rows (k, price in cents).
const CAT: [(i32, Option<i128>); 9] = [
    (1, Some(10000)),
    (2, Some(6000)),
    (2, Some(4000)),
    (3, Some(10000)),
    (4, Some(500)),
    (5, Some(30)),
    (6, Some(-1000)),
    (7, Some(20)),
    (8, Some(15)),
];

fn decimals(values: Vec<Option<i128>>, scale: i8) -> ArrayRef {
    Arc::new(
        Decimal128Array::from(values)
            .with_precision_and_scale(15, scale)
            .unwrap(),
    )
}

/// The batch client's context over the rows above, `big` with `big_rows` rows of
/// 9999999999999.99 in group 1.
fn context(big_rows: usize) -> SessionContext {
    context_with(big_rows, SessionConfig::new())
}

/// [`context`] in a session that reads `0.9` as a DECIMAL literal (`parse_float_as_decimal`).
fn decimal_context() -> SessionContext {
    context_with(
        1,
        SessionConfig::new().set_str("datafusion.sql_parser.parse_float_as_decimal", "true"),
    )
}

fn context_with(big_rows: usize, config: SessionConfig) -> SessionContext {
    let ctx = SessionContext::new_with_config(config);
    gqe_cli::functions::register_gqe_functions(&ctx);
    let ints = |v: Vec<i32>| -> ArrayRef { Arc::new(Int32Array::from(v)) };
    // The server's DECIMAL(15, 2) carries the values of the DECIMAL(7,3) source p3 at scale 2 as
    // GQE advertises them; p3 is planned from the manifest, and DataFusion executes the rows at
    // the planning type's scale (3 after the manifest).
    let tables: [(&str, Vec<ArrayRef>); 3] = [
        (
            "store",
            vec![
                ints(STORE.iter().map(|r| r.0).collect()),
                decimals(STORE.iter().map(|r| r.1).collect(), 2),
                decimals(STORE.iter().map(|r| r.2).collect(), 3),
            ],
        ),
        (
            "cat",
            vec![
                ints(CAT.iter().map(|r| r.0).collect()),
                decimals(CAT.iter().map(|r| r.1).collect(), 2),
            ],
        ),
        (
            "big",
            vec![
                ints(vec![1; big_rows]),
                decimals(vec![Some(999_999_999_999_999); big_rows], 2),
            ],
        ),
    ];
    for (table, columns) in tables {
        let schema = planning_schema(table);
        let columns = columns
            .into_iter()
            .zip(schema.fields())
            .map(|(c, f)| datafusion::arrow::compute::cast(&c, f.data_type()).unwrap())
            .collect();
        let batch = RecordBatch::try_new(schema.clone(), columns).unwrap();
        ctx.register_table(
            TableReference::bare(table),
            Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap()),
        )
        .unwrap();
    }
    ctx
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Runtime::new().unwrap()
}

/// The plan GQE would receive (also serialized to Substrait).
fn plan(ctx: &SessionContext, sql: &str) -> datafusion::common::Result<LogicalPlan> {
    runtime().block_on(async {
        let plan = gqe_plan(plan_sql(ctx, sql).await?)?;
        to_substrait_plan(&plan, &ctx.state())?;
        Ok(plan)
    })
}

fn lowered(plan: &LogicalPlan) -> bool {
    plan.display_indent().to_string().contains("__gqe_f48_k_")
}

/// The rows of the plan of `sql`, executed by DataFusion in its order.
fn execute(ctx: &SessionContext, sql: &str) -> datafusion::common::Result<Vec<String>> {
    let plan = plan(ctx, sql)?;
    assert!(lowered(&plan), "{sql}\nis not lowered:\n{}", plan.display_indent());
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

const WITH: &str = "WITH s AS (SELECT k, SUM(price) AS rev, SUM(p3) AS r3 FROM store GROUP BY k), \
                    c AS (SELECT k, SUM(price) AS rev2 FROM cat GROUP BY k) ";

/// The admitted comparisons (after [`WITH`]) and DuckDB 1.5.6's rows in their ORDER BY.
const ADMITTED: [(&str, &str, &[&str]); 9] = [
    (
        "query_19's BETWEEN pair",
        "SELECT s.k, s.rev, c.rev2 FROM s, c WHERE s.k = c.k AND s.rev BETWEEN 0.9 * c.rev2 AND \
         1.1 * c.rev2 AND c.rev2 BETWEEN 0.9 * s.rev AND 1.1 * s.rev ORDER BY s.k",
        &["2|110.00|100.00", "5|0.30|0.30"],
    ),
    (
        "lower bound ties",
        "SELECT s.k, s.rev FROM s, c WHERE s.k = c.k AND s.rev >= 0.9 * c.rev2 ORDER BY s.k",
        &["1|90.00", "2|110.00", "3|110.01", "5|0.30", "6|-9.00", "7|0.18", "8|0.17"],
    ),
    (
        "literal on the left",
        "SELECT s.k FROM s, c WHERE s.k = c.k AND 0.9 * c.rev2 < s.rev ORDER BY s.k",
        &["2", "3", "5", "8"],
    ),
    (
        "products on both sides",
        "SELECT s.k FROM s, c WHERE s.k = c.k AND 2.5 * s.rev <> 0.25 * c.rev2 ORDER BY s.k",
        &["1", "2", "3", "5", "6", "7", "8"],
    ),
    (
        "sums of two scales",
        "SELECT s.k FROM s, c WHERE s.k = c.k AND s.r3 <= 0.015 * c.rev2 ORDER BY s.k",
        &["1", "2"],
    ),
    // Review B3: 0.17 <= 1.1 * 0.15 is false (DuckDB 1.5.6: 1.1 * 0.15 = 0.165, DECIMAL(38,3)).
    (
        "upper bound, 0.17 against 1.1 * 0.15",
        "SELECT s.k FROM s, c WHERE s.k = c.k AND s.rev <= 1.1 * c.rev2 ORDER BY s.k",
        &["1", "2", "5", "7"],
    ),
    // Review B4: a negative literal, and products of literals of different signs.
    (
        "negative literal",
        "SELECT s.k FROM s, c WHERE s.k = c.k AND -0.9 * c.rev2 <= s.rev ORDER BY s.k",
        &["1", "2", "3", "5", "7", "8"],
    ),
    (
        "products of literals of different signs",
        "SELECT s.k FROM s, c WHERE s.k = c.k AND 2.5 * s.rev > -0.25 * c.rev2 ORDER BY s.k",
        &["1", "2", "3", "5", "7", "8"],
    ),
    (
        "inner join on",
        "SELECT s.k FROM s JOIN c ON s.k = c.k WHERE s.rev >= 0.9 * c.rev2 ORDER BY s.k",
        &["1", "2", "3", "5", "6", "7", "8"],
    ),
];

#[test]
fn scaled_sum_comparisons_compute_duckdb_rows() {
    let ctx = context(1);
    let mut failures = vec![];
    for (origin, sql, rows) in ADMITTED {
        let sql = format!("{WITH}{sql}");
        match execute(&ctx, &sql) {
            Ok(got) if got == rows => {}
            Ok(got) => failures.push(format!("{origin}: rows {got:?}, DuckDB {rows:?}")),
            Err(e) => failures.push(format!("{origin}: {e}")),
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Review B4: with DECIMAL literals (`parse_float_as_decimal`, the srvdec mode) the same
/// comparisons are lowered and compute the same DuckDB rows.
#[test]
fn decimal_literals_compute_duckdb_rows() {
    let ctx = decimal_context();
    let mut failures = vec![];
    for (origin, sql, rows) in ADMITTED {
        let sql = format!("{WITH}{sql}");
        match execute(&ctx, &sql) {
            Ok(got) if got == rows => {}
            Ok(got) => failures.push(format!("{origin}: rows {got:?}, DuckDB {rows:?}")),
            Err(e) => failures.push(format!("{origin}: {e}")),
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The ties that FLOAT64 decides differently from DuckDB's DECIMAL (k = 7 above).
#[test]
fn float64_decides_the_ties_differently() {
    assert!(!(0.18f64 >= 0.9f64 * 0.2f64));
    assert!(!(0.09f64 >= 0.9f64 * 0.1f64));
}

/// query_19's predicate with its dependent key (tests/dependent_keys.rs's shape) plans.
#[test]
fn query_19_shape_plans() {
    let ctx = context(1);
    let sql = format!(
        "{WITH}SELECT s.k, s.rev, count(*) AS n FROM s, c WHERE s.k = c.k AND s.rev BETWEEN 0.9 * \
         c.rev2 AND 1.1 * c.rev2 AND c.rev2 BETWEEN 0.9 * s.rev AND 1.1 * s.rev GROUP BY s.k, \
         s.rev ORDER BY s.rev DESC"
    );
    assert_eq!(execute(&ctx, &sql).unwrap(), ["2|110.00|1", "5|0.30|1"]);
}

/// The INT64 range: with |A| <= 10^15 - 1 and the multiplier 11, a sum of at most 838 values
/// is checked exact; 839 values fail loudly (DuckDB returns the row: class B, as F16's checked
/// sums). The CTE is joined with itself (one shared plan node, two operands).
#[test]
fn scaled_sums_fail_loudly_beyond_int64() {
    let sql = "WITH a AS (SELECT k, SUM(v) AS r FROM big GROUP BY k) SELECT a.k FROM a, a b WHERE \
               a.k = b.k AND a.r <= 1.1 * b.r";
    assert_eq!(execute(&context(838), sql).unwrap(), ["1"]);
    let error = execute(&context(839), sql).unwrap_err().to_string();
    assert!(error.contains("exact INT64 range"), "{error}");
}

/// Shapes outside the grammar keep the base path (not lowered).
const NOT_LOWERED: [(&str, &str); 6] = [
    (
        "an exponent literal",
        "SELECT s.k FROM s, c WHERE s.k = c.k AND s.rev >= 9e-1 * c.rev2",
    ),
    (
        "a DOUBLE cast in the statement",
        "SELECT s.k FROM s, c WHERE s.k = c.k AND s.rev >= 0.9 * c.rev2 AND CAST(s.k AS DOUBLE) \
         > 0",
    ),
    (
        "row values",
        "SELECT store.k FROM store, cat WHERE store.k = cat.k AND store.price >= 0.9 * cat.price",
    ),
    (
        "NOT BETWEEN",
        "SELECT s.k FROM s, c WHERE s.k = c.k AND s.rev NOT BETWEEN 0.9 * c.rev2 AND 1.1 * c.rev2",
    ),
    (
        "a LEFT join below",
        "SELECT s.k FROM s LEFT JOIN c ON s.k = c.k WHERE s.rev >= 0.9 * c.rev2",
    ),
    (
        "a SUM of a computed value",
        "SELECT d.k FROM (SELECT k, SUM(price - p3) AS r FROM store GROUP BY k) d, c WHERE d.k = \
         c.k AND d.r >= 0.9 * c.rev2",
    ),
];

#[test]
fn other_comparisons_are_not_lowered() {
    let ctx = context(1);
    let mut failures = vec![];
    for (origin, sql) in NOT_LOWERED {
        let sql = format!("{WITH}{sql}");
        if let Ok(p) = plan(&ctx, &sql)
            && lowered(&p)
        {
            failures.push(format!("{origin}: lowered\n{}", p.display_indent()));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
