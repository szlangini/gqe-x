// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! F48 piece 1 (Prod-DS query_19): a computed DECIMAL grouping key that gqe-cli proves
//! functionally dependent on the other keys (`crate::dependent_keys`) is carried as MIN; no
//! other key is.
//!
//! The tables are planned as the campaign's batch client plans them (default session options,
//! the server's types: FLOAT64 advertised as DECIMAL(15, 2), every column nullable, with the load
//! manifest). The planned queries are also executed by DataFusion over the same rows; the
//! expected rows are DuckDB 1.5.6's (`p1.py` in the F48 work log).

use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, Decimal128Array, Int32Array, RecordBatch, StringArray};
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::common::TableReference;
use datafusion::datasource::MemTable;
use datafusion::logical_expr::LogicalPlan;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_substrait::logical_plan::producer::to_substrait_plan;
use gqe_cli::validate::{gqe_plan, plan_sql};

const MANIFEST: &str = r#"{"format": "gqe-x/load_manifest/3", "tables": [
    {"gqe_name": "sales", "columns": [
        {"name": "k", "duckdb_type": "INTEGER", "gqe_type": "INTEGER", "export_expr": "\"k\"", "rule": null},
        {"name": "item", "duckdb_type": "VARCHAR", "gqe_type": "VARCHAR", "export_expr": "\"item\"", "rule": null},
        {"name": "price", "duckdb_type": "DECIMAL(7,2)", "gqe_type": "DOUBLE", "export_expr": "CAST(\"price\" AS DOUBLE)", "rule": "L1"}]},
    {"gqe_name": "t2", "columns": [
        {"name": "k", "duckdb_type": "INTEGER", "gqe_type": "INTEGER", "export_expr": "\"k\"", "rule": null},
        {"name": "item", "duckdb_type": "VARCHAR", "gqe_type": "VARCHAR", "export_expr": "\"item\"", "rule": null}]}]}"#;

const REFUSED: &str = "GQE does not support a grouping key over a computed DECIMAL value";

fn server_schema(table: &str) -> Schema {
    match table {
        "sales" => Schema::new(vec![
            Field::new("k", DataType::Int32, true),
            Field::new("item", DataType::Utf8, true),
            Field::new("price", DataType::Decimal128(15, 2), true),
        ]),
        _ => Schema::new(vec![
            Field::new("k", DataType::Int32, true),
            Field::new("item", DataType::Utf8, true),
        ]),
    }
}

fn planning_schema(table: &str) -> SchemaRef {
    let schema = gqe_cli::l2::L2Types::from_manifest(MANIFEST)
        .unwrap()
        .server_table(table, &server_schema(table))
        .unwrap()
        .unwrap();
    Arc::new(gqe_cli::client::all_nullable(&schema))
}

/// `sales` rows (k, item, price in cents).
const SALES: [(i32, &str, Option<i128>); 8] = [
    (1, "a", Some(1000)),
    (1, "a", Some(2000)),
    (2, "a", Some(500)),
    (1, "b", None),
    (2, "c", Some(750)),
    (3, "c", Some(-750)),
    (3, "d", Some(10)),
    (3, "d", Some(20)),
];

/// `t2` rows (k, item).
const T2: [(i32, &str); 6] = [(1, "a"), (2, "a"), (3, "b"), (4, "c"), (5, "e"), (6, "d")];

/// The batch client's context over the rows above.
fn context() -> SessionContext {
    let ctx = SessionContext::new_with_config(SessionConfig::new());
    gqe_cli::functions::register_gqe_functions(&ctx);
    let tables: [(&str, Vec<ArrayRef>); 2] = [
        (
            "sales",
            vec![
                Arc::new(Int32Array::from(SALES.iter().map(|r| r.0).collect::<Vec<_>>())),
                Arc::new(StringArray::from(SALES.iter().map(|r| r.1).collect::<Vec<_>>())),
                Arc::new(
                    Decimal128Array::from(SALES.iter().map(|r| r.2).collect::<Vec<_>>())
                        .with_precision_and_scale(15, 2)
                        .unwrap(),
                ),
            ],
        ),
        (
            "t2",
            vec![
                Arc::new(Int32Array::from(T2.iter().map(|r| r.0).collect::<Vec<_>>())),
                Arc::new(StringArray::from(T2.iter().map(|r| r.1).collect::<Vec<_>>())),
            ],
        ),
    ];
    for (table, columns) in tables {
        let schema = planning_schema(table);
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

/// The rows of the plan of `sql`, executed by DataFusion in its order: `|`-joined, NULL for NULL.
fn execute(ctx: &SessionContext, sql: &str) -> datafusion::common::Result<Vec<String>> {
    let plan = plan(ctx, sql)?;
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

/// query_19's shape: CTEs grouped by an id, cross joined, equated in WHERE, grouped by the id and
/// the SUM of one CTE.
const CTE: &str = "WITH s AS (SELECT item AS id, SUM(price) AS rev FROM sales GROUP BY item), c AS \
                   (SELECT item AS id, SUM(price) AS rev2 FROM sales WHERE k < 3 GROUP BY item) \
                   SELECT s.id, s.rev, count(*) AS n, max(c.rev2) AS m FROM s, c WHERE s.id = \
                   c.id GROUP BY s.id, s.rev ORDER BY s.id";

/// The key of the inner aggregate is equal to the outer key through an inner join's `on`.
const JOIN: &str = "SELECT t2.item, s.rev, count(*) AS n FROM (SELECT item, SUM(price) AS rev FROM \
                    sales GROUP BY item) s JOIN t2 ON s.item = t2.item GROUP BY t2.item, s.rev \
                    ORDER BY t2.item";

/// An ungrouped inner aggregate: one row, so its SUM is dependent on any keys.
const SCALAR: &str = "SELECT t2.k, s.total FROM t2, (SELECT SUM(price) AS total FROM sales) s GROUP \
                      BY t2.k, s.total ORDER BY t2.k";

/// The admitted shapes and DuckDB 1.5.6's rows in their ORDER BY.
const ADMITTED: [(&str, &str, &[&str]); 3] = [
    (
        "query_19 CTE shape",
        CTE,
        &["a|35.00|1|35.00", "b|NULL|1|NULL", "c|0.00|1|7.50"],
    ),
    (
        "inner join key",
        JOIN,
        &["a|35.00|2", "b|NULL|1", "c|0.00|1", "d|0.30|1"],
    ),
    (
        "ungrouped inner aggregate",
        SCALAR,
        &["1|35.30", "2|35.30", "3|35.30", "4|35.30", "5|35.30", "6|35.30"],
    ),
];

/// Keys that are not proven dependent are not carried as MIN (they stay refused, or F16 lowers
/// them).
const NOT_DEPENDENT: [(&str, &str); 7] = [
    (
        "self-join: the key of the other instance",
        "WITH s AS (SELECT item AS id, SUM(price) AS rev FROM sales GROUP BY item) SELECT a.id, \
         b.rev FROM s a, s b WHERE a.id < b.id GROUP BY a.id, b.rev",
    ),
    (
        "an inner key not among the outer keys",
        "SELECT s.item, s.rev FROM (SELECT k, item, SUM(price) AS rev FROM sales GROUP BY k, item) \
         s GROUP BY s.item, s.rev",
    ),
    (
        "a LEFT join (not traced)",
        "SELECT t2.item, s.rev FROM t2 LEFT JOIN (SELECT item, SUM(price) AS rev FROM sales GROUP \
         BY item) s ON s.item = t2.item GROUP BY t2.item, s.rev",
    ),
    (
        "an equality under OR",
        "SELECT t2.item, s.rev FROM (SELECT item, SUM(price) AS rev FROM sales GROUP BY item) s, \
         t2 WHERE s.item = t2.item OR t2.k = 1 GROUP BY t2.item, s.rev",
    ),
    (
        "a computed outer key",
        "SELECT upper(s.item), s.rev FROM (SELECT item, SUM(price) AS rev FROM sales GROUP BY \
         item) s GROUP BY upper(s.item), s.rev",
    ),
    (
        "an inner key computed in a projection",
        "SELECT s.u, s.rev FROM (SELECT upper(item) AS u, SUM(price) AS rev FROM sales GROUP BY \
         item) s GROUP BY s.u, s.rev",
    ),
    (
        "an equality of DECIMAL sums",
        "SELECT a.rev, b.rev FROM (SELECT item, SUM(price) AS rev FROM sales GROUP BY item) a, \
         (SELECT k, SUM(price) AS rev FROM sales GROUP BY k) b WHERE a.rev = b.rev GROUP BY \
         a.rev, b.rev",
    ),
];

#[test]
fn dependent_decimal_keys_plan_and_compute_duckdb_rows() {
    let ctx = context();
    let mut failures = vec![];
    for (origin, sql, rows) in ADMITTED {
        match execute(&ctx, sql) {
            Ok(got) if got == rows => {}
            Ok(got) => failures.push(format!("{origin}: rows {got:?}, DuckDB {rows:?}")),
            Err(e) => failures.push(format!("{origin}: {e}")),
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// query_19's key with its `0.9 * SUM` predicates (formerly pinned as refused in
/// tests/decimal_keys.rs): the key is carried as MIN, the predicates are exact INT64 comparisons
/// (F48 piece 2, tests/scaled_compare.rs); DuckDB 1.5.6's rows.
const Q19_PREDICATES: &str = "SELECT s.k, s.rev FROM (SELECT k, SUM(price) AS rev FROM sales GROUP \
                              BY k) s, (SELECT k, SUM(price) AS rev2 FROM sales WHERE item <> 'd' \
                              GROUP BY k) c WHERE s.k = c.k AND s.rev BETWEEN 0.9 * c.rev2 AND \
                              1.1 * c.rev2 GROUP BY s.k, s.rev ORDER BY s.k";

#[test]
fn query_19_predicates_plan_after_the_key() {
    let ctx = context();
    assert_eq!(
        execute(&ctx, Q19_PREDICATES).unwrap_or_else(|e| panic!("{e}")),
        ["1|30.00", "2|12.50"]
    );
}

/// Review B1: only DECIMAL keys are carried as MIN (a DOUBLE key would carry MIN over NaN); a
/// DOUBLE SUM key of the dependent shape keeps its base plan or refusal.
#[test]
fn double_keys_are_not_carried() {
    let ctx = context();
    let sql = "SELECT s.id, s.rev FROM (SELECT item AS id, SUM(CAST(price AS DOUBLE)) AS rev FROM \
               sales GROUP BY item) s GROUP BY s.id, s.rev";
    if let Ok(p) = plan(&ctx, sql) {
        let text = p.display_indent().to_string();
        assert!(!text.contains("__gqe_dependent_key"), "{text}");
    }
}

#[test]
fn dependent_keys_are_carried_as_min() {
    let ctx = context();
    let plan = plan(&ctx, CTE).unwrap_or_else(|e| panic!("{e}"));
    let text = plan.display_indent().to_string();
    assert!(text.contains("min(s.rev) AS __gqe_dependent_key_1"), "{text}");
    assert!(text.contains("groupBy=[[s.id]]"), "{text}");
}

#[test]
fn keys_that_are_not_proven_dependent_are_not_carried() {
    let ctx = context();
    let mut failures = vec![];
    for (origin, sql) in NOT_DEPENDENT {
        match plan(&ctx, sql) {
            // F16 lowers some of these keys exactly (query_95's SUM key); none is carried as MIN.
            Ok(p) if p.display_indent().to_string().contains("__gqe_dependent_key") => {
                failures.push(format!("{origin}: carried as MIN\n{}", p.display_indent()))
            }
            Ok(_) => {}
            Err(e) if !e.to_string().contains(REFUSED) => {
                failures.push(format!("{origin}: fails with {e}"))
            }
            Err(_) => {}
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
