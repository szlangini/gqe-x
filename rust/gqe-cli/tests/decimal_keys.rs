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

//! F16: grouping keys over computed DECIMAL values (experiment/design/F16-DECIMAL-EXACT.md v2).
//!
//! GQE stores a DECIMAL(p, s) column (p <= 15, loader rule L1) as the FLOAT64 nearest to its
//! value. FLOAT64 arithmetic over the stored values is not DECIMAL arithmetic: 0.30 - 0.10 is
//! 0.19999999999999998 and 0.20 - 0.00 is 0.2, so a key over such a difference splits one SQL
//! group into two (DuckDB 1.5.6: the UNION of both is one row with sum 0.20, the FLOAT64 form two
//! rows with sum 0.4). F16 admits exactly the keys of Prod-DS query_3 (`price - COALESCE(returned,
//! 0.0)` under UNION, its SUM, the SUM of SUMs and the difference of two SUMs) and query_95
//! (`SUM(price)` as a key) by computing them as exact scaled integers; everything else stays
//! refused (query_19: `0.9 * SUM` predicates; query_81: DOUBLE to INT cast of a SUM).
//!
//! The tables are planned as the campaign's batch client plans them (default session options, so
//! `0.0` is a DOUBLE literal; the server's types, FLOAT64 advertised as DECIMAL(15, 2); every
//! column nullable; with the load manifest). The lowered plans are also executed by DataFusion
//! over the same rows; the expected rows are DuckDB 1.5.6's.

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

/// Prod-DS-shaped tables with L1 DECIMAL sources: DECIMAL(7,2) prices (query_3's and query_95's
/// columns), a DECIMAL(7,3) column of another scale and DECIMAL(15,2) for the bounds.
const MANIFEST: &str = r#"{"format": "gqe-x/load_manifest/3", "tables": [
    {"gqe_name": "sales", "columns": [
        {"name": "k", "duckdb_type": "INTEGER", "gqe_type": "INTEGER", "export_expr": "\"k\"", "rule": null},
        {"name": "item", "duckdb_type": "VARCHAR", "gqe_type": "VARCHAR", "export_expr": "\"item\"", "rule": null},
        {"name": "price", "duckdb_type": "DECIMAL(7,2)", "gqe_type": "DOUBLE", "export_expr": "CAST(\"price\" AS DOUBLE)", "rule": "L1"},
        {"name": "returned", "duckdb_type": "DECIMAL(7,2)", "gqe_type": "DOUBLE", "export_expr": "CAST(\"returned\" AS DOUBLE)", "rule": "L1"},
        {"name": "p3", "duckdb_type": "DECIMAL(7,3)", "gqe_type": "DOUBLE", "export_expr": "CAST(\"p3\" AS DOUBLE)", "rule": "L1"}]},
    {"gqe_name": "t2", "columns": [
        {"name": "k", "duckdb_type": "INTEGER", "gqe_type": "INTEGER", "export_expr": "\"k\"", "rule": null},
        {"name": "price", "duckdb_type": "DECIMAL(7,2)", "gqe_type": "DOUBLE", "export_expr": "CAST(\"price\" AS DOUBLE)", "rule": "L1"}]},
    {"gqe_name": "big", "columns": [
        {"name": "k", "duckdb_type": "INTEGER", "gqe_type": "INTEGER", "export_expr": "\"k\"", "rule": null},
        {"name": "v", "duckdb_type": "DECIMAL(15,2)", "gqe_type": "DOUBLE", "export_expr": "CAST(\"v\" AS DOUBLE)", "rule": "L1"}]},
    {"gqe_name": "segs", "columns": [
        {"name": "k", "duckdb_type": "INTEGER", "gqe_type": "INTEGER", "export_expr": "\"k\"", "rule": null},
        {"name": "v", "duckdb_type": "DECIMAL(15,2)", "gqe_type": "DOUBLE", "export_expr": "CAST(\"v\" AS DOUBLE)", "rule": "L1"}]},
    {"gqe_name": "edges", "columns": [
        {"name": "k", "duckdb_type": "INTEGER", "gqe_type": "INTEGER", "export_expr": "\"k\"", "rule": null},
        {"name": "v", "duckdb_type": "DECIMAL(15,2)", "gqe_type": "DOUBLE", "export_expr": "CAST(\"v\" AS DOUBLE)", "rule": "L1"}]}]}"#;

const REFUSED: &str = "GQE does not support a grouping key over a computed DECIMAL value";

/// How the planner sees the stored FLOAT64 columns.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Types {
    /// As GQE stores them.
    Physical,
    /// As the server advertises them (the campaign).
    Server,
}

/// The server schema of `table` (GQE's types; FLOAT64 as `types` shows it).
fn server_schema(table: &str, types: Types) -> Schema {
    let stored = match types {
        Types::Physical => DataType::Float64,
        Types::Server => DataType::Decimal128(15, 2),
    };
    let fields = match table {
        "sales" => vec![
            Field::new("k", DataType::Int32, true),
            Field::new("item", DataType::Utf8, true),
            Field::new("price", stored.clone(), true),
            Field::new("returned", stored.clone(), true),
            Field::new("p3", stored, true),
        ],
        "t2" => vec![
            Field::new("k", DataType::Int32, true),
            Field::new("price", stored, true),
        ],
        _ => vec![
            Field::new("k", DataType::Int32, true),
            Field::new("v", stored, true),
        ],
    };
    Schema::new(fields)
}

/// The planning schema of `table`, as the batch client registers it.
fn planning_schema(table: &str, types: Types, manifest: bool) -> SchemaRef {
    let server = server_schema(table, types);
    let schema = match manifest {
        true => gqe_cli::l2::L2Types::from_manifest(MANIFEST)
            .unwrap()
            .server_table(table, &server)
            .unwrap()
            .unwrap(),
        false => Arc::new(server),
    };
    Arc::new(gqe_cli::client::all_nullable(&schema))
}

/// The batch client's planning context (schema-only tables).
fn context(types: Types, manifest: bool) -> SessionContext {
    let ctx = SessionContext::new_with_config(SessionConfig::new());
    gqe_cli::functions::register_gqe_functions(&ctx);
    for table in ["sales", "t2", "big", "segs", "edges"] {
        gqe_cli::client::register_planning_table(
            &ctx,
            TableReference::bare(table),
            &planning_schema(table, types, manifest),
            None,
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
    plan.display_indent()
        .to_string()
        .contains("gqe_decimal_scale")
}

/// `sales` rows (k, item, price, returned) with cents; p3 is NULL.
const SALES: [(i32, &str, Option<i128>, Option<i128>); 7] = [
    (1, "a", Some(30), Some(10)),
    (1, "b", Some(20), None),
    (1, "c", Some(25), Some(5)),
    (2, "a", Some(100), Some(99)),
    (2, "b", None, Some(50)),
    (2, "c", Some(-40), Some(10)),
    (3, "a", Some(10), Some(30)),
];

/// F36: `segs` rows (k, v in cents). The sums per k are 0.50, 1.50, 2.50, -1.50, 0.75, 0.10 +
/// 0.20, 0.30, NULL, 124.99 + 0.01 and 75.00.
const SEGS: [(i32, Option<i128>); 13] = [
    (1, Some(25)),
    (1, Some(25)),
    (2, Some(150)),
    (3, Some(250)),
    (4, Some(-150)),
    (5, Some(75)),
    (6, Some(10)),
    (6, Some(20)),
    (7, Some(30)),
    (8, None),
    (9, Some(12499)),
    (9, Some(1)),
    (10, Some(7500)),
];

/// F36 r2: `edges` rows (k, v in cents): the INT32 product boundaries of `seg * 2` for L = 1
/// (2^30 - 1, 2^30, -2^30, -2^30 - 1 whole units).
const EDGES: [(i32, Option<i128>); 4] = [
    (1, Some(107_374_182_300)),
    (2, Some(107_374_182_400)),
    (3, Some(-107_374_182_400)),
    (4, Some(-107_374_182_500)),
];

fn decimals(values: impl IntoIterator<Item = Option<i128>>) -> ArrayRef {
    Arc::new(
        Decimal128Array::from(values.into_iter().collect::<Vec<_>>())
            .with_precision_and_scale(15, 2)
            .unwrap(),
    )
}

/// A context over data: the server's types with the manifest, `big` with `big_rows` rows of
/// 9999999999999.99 in group 1.
fn data_context(big_rows: usize) -> SessionContext {
    let ctx = SessionContext::new_with_config(SessionConfig::new());
    gqe_cli::functions::register_gqe_functions(&ctx);
    let ints = |v: Vec<i32>| -> ArrayRef { Arc::new(Int32Array::from(v)) };
    let tables: [(&str, Vec<ArrayRef>); 5] = [
        (
            "sales",
            vec![
                ints(SALES.iter().map(|r| r.0).collect()),
                Arc::new(StringArray::from(
                    SALES.iter().map(|r| r.1).collect::<Vec<_>>(),
                )),
                decimals(SALES.iter().map(|r| r.2)),
                decimals(SALES.iter().map(|r| r.3)),
                decimals(SALES.iter().map(|_| None)),
            ],
        ),
        (
            "t2",
            vec![
                ints(vec![1, 1, 2, 3]),
                decimals([Some(10), Some(20), Some(30), None]),
            ],
        ),
        (
            "big",
            vec![
                ints(vec![1; big_rows]),
                decimals(vec![Some(999_999_999_999_999); big_rows]),
            ],
        ),
        (
            "segs",
            vec![
                ints(SEGS.iter().map(|r| r.0).collect()),
                decimals(SEGS.iter().map(|r| r.1)),
            ],
        ),
        (
            "edges",
            vec![
                ints(EDGES.iter().map(|r| r.0).collect()),
                decimals(EDGES.iter().map(|r| r.1)),
            ],
        ),
    ];
    for (table, columns) in tables {
        let schema = planning_schema(table, Types::Server, true);
        let batch = RecordBatch::try_new(schema.clone(), columns).unwrap();
        ctx.register_table(
            table,
            Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap()),
        )
        .unwrap();
    }
    ctx
}

/// The rows of the lowered plan of `sql`, executed by DataFusion: `|`-joined, NULL for SQL NULL,
/// sorted.
fn execute(ctx: &SessionContext, sql: &str) -> datafusion::common::Result<Vec<String>> {
    runtime().block_on(async {
        let plan = gqe_plan(plan_sql(ctx, sql).await?)?;
        assert!(
            lowered(&plan),
            "{sql}\nis not lowered:\n{}",
            plan.display_indent()
        );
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
        rows.sort();
        Ok(rows)
    })
}

/// The rows of the lowered plan of `sql` in the order DataFusion returns them (not sorted).
fn execute_ordered(ctx: &SessionContext, sql: &str) -> datafusion::common::Result<Vec<String>> {
    runtime().block_on(async {
        let plan = gqe_plan(plan_sql(ctx, sql).await?)?;
        assert!(
            lowered(&plan),
            "{sql}\nis not lowered:\n{}",
            plan.display_indent()
        );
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

/// The lowered plans keep the ORDER BY: query_3's shapes in DuckDB's order (ASC, NULLs last).
/// query_95 sorts DESC; since review-gcf-f32 r2 gqe-cli plans it as DESC NULLS LAST, DuckDB's
/// order (KNOWN-GQE-LIMITS B-11), and GQE's Substrait consumer translates the placement into
/// cuDF's null order (a GPU check).
#[test]
fn lowered_plans_keep_their_order() {
    let ctx = data_context(1);
    let expected: [(&str, &[&str]); 3] = [
        (
            Q3_UNION,
            &["1|0.2|1", "2|-0.5|1", "2|0.01|1", "2|NULL|1", "3|-0.2|1"],
        ),
        (Q3_SUMS, &["2|-0.49|0.6|-1.09|3", "3|-0.2|-0.49|0.29|1"]),
        (Q95, &["0.3|2", "NULL|1"]),
    ];
    for (sql, rows) in expected {
        assert_eq!(
            execute_ordered(&ctx, sql).unwrap_or_else(|e| panic!("{sql}: {e}")),
            rows,
            "{sql}"
        );
    }
}

/// query_3's key: a difference of stored DECIMALs with a written DECIMAL zero, under UNION.
const Q3_UNION: &str = "SELECT k, amt, count(*) AS n FROM (SELECT k, price - COALESCE(returned, \
                        0.0) AS amt FROM sales WHERE item <> 'c' UNION SELECT k, price - \
                        COALESCE(returned, 0.0) AS amt FROM sales WHERE item <> 'a') u GROUP BY \
                        k, amt ORDER BY k, amt";

/// query_3's measures: SUM of the key split into SUM of SUMs by COUNT(DISTINCT), and the
/// difference of two such SUMs.
const Q3_SUMS: &str = "WITH s AS (SELECT k, SUM(amt) AS total, COUNT(DISTINCT item) AS items FROM \
                       (SELECT k, item, price - COALESCE(returned, 0.0) AS amt FROM sales UNION \
                       SELECT k, item, price - COALESCE(returned, 0.0) AS amt FROM sales WHERE \
                       item = 'a') d GROUP BY k) SELECT c.k, c.total, p.total AS prev, c.total - \
                       p.total AS diff, c.items FROM s c, s p WHERE c.k = p.k + 1 ORDER BY diff, \
                       c.k";

/// query_95's key: a SUM of a stored DECIMAL.
const Q95: &str = "SELECT rev, count(*) AS n FROM (SELECT k, SUM(price) AS rev FROM t2 GROUP BY k) \
                   d GROUP BY rev ORDER BY rev DESC";

/// The shapes that F16 admits (server types, manifest).
const ADMITTED: [(&str, &str); 4] = [
    ("query_3 UNION key", Q3_UNION),
    ("query_3 SUM of SUMs and difference", Q3_SUMS),
    ("query_95 SUM key", Q95),
    (
        "difference key",
        "SELECT price - returned AS d, count(*) FROM sales GROUP BY price - returned",
    ),
];

/// Computed DECIMAL keys that stay refused.
const REFUSED_KEYS: [(&str, &str); 34] = [
    (
        "price + returned",
        "SELECT price + returned, count(*) FROM sales GROUP BY price + returned",
    ),
    (
        "price * 3",
        "SELECT price * 3, count(*) FROM sales GROUP BY price * 3",
    ),
    (
        "query_19 (0.9 * SUM predicates)",
        "SELECT s.k, s.rev FROM (SELECT k, SUM(price) AS rev FROM sales GROUP BY k) s, (SELECT k, \
         SUM(returned) AS rev2 FROM sales GROUP BY k) c WHERE s.k = c.k AND s.rev BETWEEN 0.9 * \
         c.rev2 AND 1.1 * c.rev2 GROUP BY s.k, s.rev",
    ),
    // F36: only CAST(CAST(SUM AS DOUBLE) / CAST(L AS DOUBLE) AS INT), 1 <= L, L * 10^s < 2^20.
    (
        "F36 BIGINT target",
        "SELECT seg, count(*) FROM (SELECT CAST(CAST(rev AS DOUBLE) / CAST(50 AS DOUBLE) AS \
         BIGINT) AS seg FROM (SELECT k, SUM(price) AS rev FROM sales GROUP BY k)) GROUP BY seg",
    ),
    (
        "F36 column divisor",
        "SELECT seg, count(*) FROM (SELECT CAST(CAST(rev AS DOUBLE) / CAST(k AS DOUBLE) AS INT) \
         AS seg FROM (SELECT k, SUM(price) AS rev FROM sales GROUP BY k)) GROUP BY seg",
    ),
    (
        "F36 zero divisor",
        "SELECT seg, count(*) FROM (SELECT CAST(CAST(rev AS DOUBLE) / CAST(0 AS DOUBLE) AS INT) \
         AS seg FROM (SELECT k, SUM(price) AS rev FROM sales GROUP BY k)) GROUP BY seg",
    ),
    (
        "F36 large divisor",
        "SELECT seg, count(*) FROM (SELECT CAST(CAST(rev AS DOUBLE) / CAST(20000 AS DOUBLE) AS \
         INT) AS seg FROM (SELECT k, SUM(price) AS rev FROM sales GROUP BY k)) GROUP BY seg",
    ),
    (
        "F36 fractional divisor",
        "SELECT seg, count(*) FROM (SELECT CAST(CAST(rev AS DOUBLE) / CAST(2.5 AS DOUBLE) AS INT) \
         AS seg FROM (SELECT k, SUM(price) AS rev FROM sales GROUP BY k)) GROUP BY seg",
    ),
    (
        "F36 row value",
        "SELECT seg, count(*) FROM (SELECT CAST(CAST(price - returned AS DOUBLE) / CAST(50 AS \
         DOUBLE) AS INT) AS seg FROM sales) GROUP BY seg",
    ),
    (
        "F36 no division",
        "SELECT seg, count(*) FROM (SELECT CAST(CAST(rev AS DOUBLE) AS INT) AS seg FROM (SELECT \
         k, SUM(price) AS rev FROM sales GROUP BY k)) GROUP BY seg",
    ),
    (
        "mixed scales",
        "SELECT price - p3, count(*) FROM sales GROUP BY price - p3",
    ),
    (
        "exponent zero",
        "SELECT price - COALESCE(returned, 0.0e0) AS a, count(*) FROM sales GROUP BY \
         price - COALESCE(returned, 0.0e0)",
    ),
    (
        "DOUBLE zero",
        "SELECT price - COALESCE(returned, CAST(0 AS DOUBLE)) AS a, count(*) FROM sales GROUP BY \
         price - COALESCE(returned, CAST(0 AS DOUBLE))",
    ),
    (
        "integer zero",
        "SELECT price - COALESCE(returned, 0) AS a, count(*) FROM sales GROUP BY \
         price - COALESCE(returned, 0)",
    ),
    (
        "AVG of a lowered key",
        "SELECT avg(a) FROM (SELECT DISTINCT k, price - returned AS a FROM sales) d",
    ),
    (
        "ROUND of a lowered key",
        "SELECT round(a, 1) FROM (SELECT DISTINCT k, price - returned AS a FROM sales) d",
    ),
    (
        "filter on a lowered key",
        "SELECT k, a FROM (SELECT DISTINCT k, price - returned AS a FROM sales) d WHERE a > 0",
    ),
    (
        "MAX of a lowered key",
        "SELECT max(a) FROM (SELECT DISTINCT k, price - returned AS a FROM sales) d",
    ),
    (
        "explicit NULLS LAST",
        "SELECT rev, count(*) AS n FROM (SELECT k, SUM(price) AS rev FROM t2 GROUP BY k) d GROUP \
         BY rev ORDER BY rev DESC NULLS LAST",
    ),
    (
        "UNION of different scales",
        "SELECT a FROM (SELECT price - returned AS a FROM sales UNION SELECT p3 - p3 AS a FROM \
         sales) u",
    ),
    (
        "SUM times a literal",
        "SELECT r, count(*) FROM (SELECT k, SUM(price) * 2 AS r FROM t2 GROUP BY k) d GROUP BY r",
    ),
    // Codex F16 r1: the written and coerced lineage decides, not the optimized key.
    (
        "UNION with a DECIMAL(38,0) zero",
        "SELECT k, SUM(amt) AS total FROM (SELECT k, price - COALESCE(returned, 0::DECIMAL(38,0)) AS \
         amt FROM sales UNION SELECT k, price - COALESCE(returned, 0::DECIMAL(38,0)) AS amt FROM \
         sales WHERE item = 'a') u GROUP BY k",
    ),
    (
        "UNION with an integer zero",
        "SELECT k, SUM(amt) AS total FROM (SELECT k, price - COALESCE(returned, 0) AS amt FROM sales \
         UNION SELECT k, price - COALESCE(returned, 0) AS amt FROM sales WHERE item = 'a') u \
         GROUP BY k",
    ),
    (
        "UNION with a division by one",
        "SELECT k, SUM(amt) AS total FROM (SELECT k, price / 1 - COALESCE(returned, 0.0) AS amt FROM \
         sales UNION SELECT k, price / 1 - COALESCE(returned, 0.0) AS amt FROM sales WHERE item = \
         'a') u GROUP BY k",
    ),
    (
        "UNION with a zero of scale 13",
        "SELECT k, SUM(amt) AS total FROM (SELECT k, price - COALESCE(returned, 0.0000000000000) AS \
         amt FROM sales UNION SELECT k, price - COALESCE(returned, 0.0000000000000) AS amt FROM \
         sales WHERE item = 'a') u GROUP BY k",
    ),
    (
        "UNION with a zero of 38 leading zeros",
        "SELECT k, SUM(amt) AS total FROM (SELECT k, price - COALESCE(returned, \
         00000000000000000000000000000000000000.0) AS amt FROM sales UNION SELECT k, price - \
         COALESCE(returned, 00000000000000000000000000000000000000.0) AS amt FROM sales WHERE \
         item = 'a') u GROUP BY k",
    ),
    (
        "rounding cast on a DECIMAL(7,3) source advertised as DECIMAL(15,2)",
        "SELECT CAST(p3 AS DECIMAL(15,2)) - p3 AS d, count(*) FROM sales GROUP BY 1",
    ),
    (
        "query_95 key under explicit NULLS LAST and LIMIT 0",
        "SELECT rev, count(*) AS n FROM (SELECT k, SUM(price) AS rev FROM t2 GROUP BY k) d GROUP \
         BY rev ORDER BY rev DESC NULLS LAST LIMIT 0",
    ),
    (
        "SUM of a SUM of a SUM",
        "SELECT s3, count(*) FROM (SELECT k, SUM(s2) AS s3 FROM (SELECT k, item, SUM(s1) AS s2 \
         FROM (SELECT k, item, returned, SUM(price) AS s1 FROM sales GROUP BY k, item, returned) \
         a GROUP BY k, item) b GROUP BY k) c GROUP BY s3",
    ),
    (
        "quoted internal function",
        "SELECT \"gqe_decimal_scale\"(price, 2) AS k, count(*) FROM sales GROUP BY 1",
    ),
    // Codex F16 r2: a UNION ALL branch that the optimizer removes still decides the type.
    (
        "UNION ALL with a removed AVG branch",
        "SELECT count(*), sum(d) FROM (SELECT DISTINCT x - y AS d FROM (SELECT price x, returned \
         y FROM sales WHERE k <= 100 UNION ALL SELECT avg(price), avg(returned) FROM sales WHERE \
         false GROUP BY k) u) s",
    ),
    (
        "query_95 key with MAX of it under LIMIT 0",
        "SELECT rev, count(*) AS n, max(rev) AS m FROM (SELECT k, SUM(price) AS rev FROM t2 GROUP \
         BY k) d GROUP BY rev ORDER BY rev DESC LIMIT 0",
    ),
    // Codex F16 r3: a DISTINCT SUM key whose argument has a removed AVG branch.
    (
        "DISTINCT SUM over UNION ALL with a removed AVG branch",
        "SELECT count(*) FROM (SELECT DISTINCT sum(y) AS d FROM (SELECT k, price y FROM sales \
         WHERE k = 1 UNION ALL SELECT k, returned FROM sales WHERE k = 2 UNION ALL SELECT k, \
         avg(price) FROM sales WHERE false GROUP BY k) u GROUP BY k) z",
    ),
    // Codex F16 r3: one deferred key's MAX consumer under LIMIT 0 beside a surviving key.
    (
        "removed MAX consumer of one of two deferred keys",
        "WITH s AS (SELECT SUM(price) AS r FROM t2 GROUP BY k) SELECT r FROM s GROUP BY r UNION \
         ALL (SELECT max(r) FROM s GROUP BY r LIMIT 0)",
    ),
];

/// The reason of a refused case: the F16 refusal, or the base's earlier refusal of the shape.
fn refusal(origin: &str) -> &'static str {
    match origin {
        // CAST(Float64 AS DECIMAL) outside a comparison (validate::check_decimal_cast).
        "DOUBLE zero" => "GQE does not support a cast from Float64",
        // The function is unknown to the base and refused as written SQL by F16.
        "quoted internal function" => "gqe_decimal_scale",
        _ => REFUSED,
    }
}

#[test]
fn query_3_and_query_95_keys_are_lowered() {
    let ctx = context(Types::Server, true);
    for (origin, sql) in ADMITTED {
        match plan(&ctx, sql) {
            Ok(plan) => assert!(
                lowered(&plan),
                "{origin}: not lowered\n{}",
                plan.display_indent()
            ),
            Err(e) => panic!("{origin}: {e}"),
        }
    }
}

#[test]
fn other_computed_decimal_keys_are_refused() {
    let mut failures = vec![];
    for (manifest, cases) in [(true, &REFUSED_KEYS[..]), (false, &ADMITTED[..])] {
        let ctx = context(Types::Server, manifest);
        for (origin, sql) in cases {
            match plan(&ctx, sql) {
                Ok(_) => failures.push(format!("manifest {manifest}, {origin}: plans")),
                Err(e) if !e.to_string().contains(refusal(origin)) => {
                    failures.push(format!("manifest {manifest}, {origin}: fails with {e}"))
                }
                Err(_) => {}
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Only the lineage of a lowered key is lowered: a SUM beside it stays as the base plans it.
#[test]
fn only_the_key_lineage_is_lowered() {
    let ctx = context(Types::Server, true);
    let sql = "SELECT rev, count(*) AS n, max(other) AS m FROM (SELECT k, SUM(t2.price) AS rev, \
               SUM(returned) AS other FROM t2 JOIN sales USING (k) GROUP BY k) d GROUP BY rev";
    let plan = plan(&ctx, sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
    let text = plan.display_indent().to_string();
    assert_eq!(text.matches("gqe_decimal_checked_sum").count(), 1, "{text}");
    assert!(text.contains("sum(sales.returned)"), "{text}");
}

/// A SUM of checked SUMs also checks the number of summed counts, so that their INT64 sum
/// cannot wrap (Codex F16 r2): the count argument of its check is itself checked.
#[test]
fn nested_sums_check_their_counts() {
    let ctx = context(Types::Server, true);
    let query = "SELECT s2, count(*) AS n FROM (SELECT k, SUM(t) AS s2 FROM (SELECT k, item, \
                 SUM(price) AS t FROM sales GROUP BY k, item) x GROUP BY k) y GROUP BY s2";
    let text = plan(&ctx, query).unwrap().display_indent().to_string();
    assert!(
        text.contains("gqe_decimal_checked_sum(sum(x.t), gqe_decimal_checked_sum(__gqe_f16_count"),
        "{text}"
    );
    // Per k: 0.30 + 0.20 + 0.25, 1.00 + NULL - 0.40, 0.10.
    assert_eq!(
        execute(&data_context(1), query).unwrap(),
        ["0.1|1", "0.6|1", "0.75|1"]
    );
}

/// Keys whose FLOAT64 values are injective images of the DECIMAL values plan as on the base.
#[test]
fn bare_and_cast_keys_are_not_lowered() {
    let ctx = context(Types::Server, true);
    for sql in [
        "SELECT price, count(*) FROM sales GROUP BY price",
        "SELECT CAST(price AS DOUBLE) AS p, count(*) FROM sales GROUP BY CAST(price AS DOUBLE)",
    ] {
        let plan = plan(&ctx, sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
        assert!(!lowered(&plan), "{sql}");
    }
}

/// With the physical types (no DECIMAL in the plan) F16 never applies: what the base plans is
/// planned unchanged (query_95's shape plans on the base there). query_81's shape, which planned
/// there before G-CF, is refused for its cast of a DOUBLE to INT (DuckDB rounds, GQE truncates).
#[test]
fn physical_types_are_not_lowered() {
    for manifest in [true, false] {
        let ctx = context(Types::Physical, manifest);
        for (_, sql) in ADMITTED.iter().chain(REFUSED_KEYS.iter()) {
            if let Ok(plan) = plan(&ctx, sql) {
                assert!(!lowered(&plan), "physical, manifest {manifest}: {sql}");
            }
        }
        plan(&ctx, Q95).unwrap_or_else(|e| panic!("physical, manifest {manifest}: {Q95}: {e}"));
        let q81 = Q81_SALES;
        let error = plan(&ctx, q81).expect_err(q81).to_string();
        assert!(
            error.contains("DuckDB rounds to an integer, DataFusion and GQE truncate"),
            "physical, manifest {manifest}: {q81}: {error}"
        );
    }
}

/// The lowered plans compute DuckDB's rows: 0.30 - 0.10 and 0.20 - 0.00 are one key, as are
/// 0.10 + 0.20 and 0.30 as SUMs (DuckDB 1.5.6 over the same rows).
#[test]
fn lowered_plans_compute_duckdb_rows() {
    let ctx = data_context(1);
    let expected: [(&str, &[&str]); 3] = [
        (
            Q3_UNION,
            &["1|0.2|1", "2|-0.5|1", "2|0.01|1", "2|NULL|1", "3|-0.2|1"],
        ),
        (Q3_SUMS, &["2|-0.49|0.6|-1.09|3", "3|-0.2|-0.49|0.29|1"]),
        (Q95, &["0.3|2", "NULL|1"]),
    ];
    for (sql, rows) in expected {
        assert_eq!(
            execute(&ctx, sql).unwrap_or_else(|e| panic!("{sql}: {e}")),
            rows,
            "{sql}"
        );
    }
}

/// A checked SUM of DECIMAL(15,2) values (B = 10^15 - 1) accepts at most
/// floor((2^62 - 1) / B) = 4611 values per group and fails loudly above; an output beyond 2^53
/// scaled units fails loudly too (9 values of 9999999999999.99 are below, 10 above).
#[test]
fn checked_sums_fail_loudly() {
    let key_only = "SELECT count(*) AS n FROM (SELECT k, SUM(v) AS s FROM big GROUP BY k) d GROUP \
                    BY s";
    assert_eq!(execute(&data_context(4611), key_only).unwrap(), ["1"]);
    let error = execute(&data_context(4612), key_only)
        .unwrap_err()
        .to_string();
    assert!(error.contains("exact INT64 range"), "{error}");
    let output = "SELECT s, count(*) AS n FROM (SELECT k, SUM(v) AS s FROM big GROUP BY k) d \
                  GROUP BY s";
    // RN(8999999999999991 / 100), the DOUBLE of DuckDB's 89999999999999.91, printed shortest.
    assert_eq!(89999999999999.91f64, 89999999999999.9f64);
    assert_eq!(
        execute(&data_context(9), output).unwrap(),
        ["89999999999999.9|1"]
    );
    let error = execute(&data_context(10), output).unwrap_err().to_string();
    assert!(error.contains("2^53"), "{error}");
}

/// F36: query_81's key reads the checked sum K only for |K| < 2^50 (beyond, DuckDB's DOUBLE
/// quotient may round differently from K / D): one `big` row (K = 999999999999999 < 2^50) gives
/// round(K / 1048500) = 953743443; two rows (K >= 2^50, K / D still below 2^31) fail loudly.
#[test]
fn query_81_keys_fail_loudly_beyond_their_range() {
    let sql = "SELECT seg, count(*) AS n FROM (SELECT CAST(CAST(rev AS DOUBLE) / CAST(10485 AS \
               DOUBLE) AS INT) AS seg FROM (SELECT k, SUM(v) AS rev FROM big GROUP BY k) r) s \
               GROUP BY seg";
    assert_eq!(execute(&data_context(1), sql).unwrap(), ["953743443|1"]);
    let error = execute(&data_context(2), sql).unwrap_err().to_string();
    assert!(error.contains("1125899906842624"), "{error}");
}

/// query_81's shape on `sales` (F36: lowered with the server types, refused for its cast with the
/// physical ones).
const Q81_SALES: &str = "SELECT seg, count(*) FROM (SELECT CAST(CAST(rev AS DOUBLE) / CAST(50 AS \
                         DOUBLE) AS INT) AS seg FROM (SELECT k, SUM(price) AS rev FROM sales \
                         GROUP BY k)) GROUP BY seg";

/// F36: Prod-DS query_81's key `CAST(CAST(SUM(v) AS DOUBLE) / CAST(L AS DOUBLE) AS INT)`, whose
/// DOUBLE-to-INT cast DuckDB 1.5.6 rounds half to even (0.5 -> 0, 1.5 -> 2, 2.5 -> 2, -1.5 -> -2;
/// truncation gives 0, 1, 2, -1), with `segment * L` as in query_81 (for L > 1: the optimizer
/// writes `seg * 1` as `CAST(seg AS BIGINT)`, a consumer that query_81 does not have and F36
/// refuses). Rows: DuckDB 1.5.6 over `SEGS`.
fn q81(l: i64) -> String {
    let base = match l {
        1 => String::new(),
        l => format!(", seg * {l} AS base"),
    };
    format!(
        "SELECT seg, count(*) AS n{base} FROM (SELECT CAST(CAST(rev AS DOUBLE) / CAST({l} AS \
         DOUBLE) AS INT) AS seg FROM (SELECT k, SUM(v) AS rev FROM segs GROUP BY k) r) s GROUP \
         BY seg ORDER BY seg, n"
    )
}

#[test]
fn query_81_keys_round_like_duckdb() {
    let ctx = context(Types::Server, true);
    for sql in [q81(1), q81(50), Q81_SALES.to_string()] {
        let plan = plan(&ctx, &sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
        assert!(lowered(&plan), "{sql}: not lowered\n{}", plan.display_indent());
    }
    // DuckDB's order (ORDER BY seg, n: numeric, NULLs last), not sorted as text (Codex F36 r1).
    let data = data_context(1);
    let expected: [(i64, &[&str]); 2] = [
        (
            1,
            &["-2|1", "0|3", "1|1", "2|2", "75|1", "125|1", "NULL|1"],
        ),
        (50, &["0|7|0", "2|2|100", "NULL|1|NULL"]),
    ];
    for (l, rows) in expected {
        let sql = q81(l);
        assert_eq!(
            execute_ordered(&data, &sql).unwrap_or_else(|e| panic!("{sql}: {e}")),
            rows,
            "{sql}"
        );
    }
}

/// The Substrait extension functions of `plan` (as the batch client serializes it).
fn substrait_functions(ctx: &SessionContext, plan: &LogicalPlan) -> Vec<String> {
    use datafusion_substrait::substrait::proto::extensions::simple_extension_declaration::MappingType;
    let substrait = to_substrait_plan(plan, &ctx.state()).unwrap();
    substrait
        .extensions
        .iter()
        .filter_map(|e| match &e.mapping_type {
            Some(MappingType::ExtensionFunction(f)) => Some(f.name.clone()),
            _ => None,
        })
        .collect()
}

/// F36 r2 (Codex F36 r1 blocker): every function of a lowered query_81 plan is one that GQE's
/// Substrait consumer parses (a quoted name in src/logical/from_substrait.cpp): DataFusion
/// serializes `%` as `modulus`, which it does not.
#[test]
fn query_81_plans_use_only_functions_gqe_parses() {
    let consumer = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../src/logical/from_substrait.cpp"
    ))
    .unwrap();
    let ctx = context(Types::Server, true);
    let sqls = [q81(1), q81(50), Q81_SALES.to_string(), Q81_DIRECT.to_string()];
    for sql in sqls.iter().map(String::as_str).chain(ADMITTED.iter().map(|(_, sql)| *sql)) {
        let plan = plan(&ctx, sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
        for name in substrait_functions(&ctx, &plan) {
            let base = name.split(':').next().unwrap();
            assert!(
                consumer.contains(&format!("\"{base}\"")),
                "{sql}: GQE's Substrait consumer does not parse {name}\n{}",
                plan.display_indent()
            );
        }
    }
}

/// query_81's key grouped directly (no projection below the aggregate).
const Q81_DIRECT: &str = "SELECT CAST(CAST(rev AS DOUBLE) / CAST(50 AS DOUBLE) AS INT) AS seg, \
                          count(*) AS n FROM (SELECT k, SUM(v) AS rev FROM segs GROUP BY k) r \
                          GROUP BY CAST(CAST(rev AS DOUBLE) / CAST(50 AS DOUBLE) AS INT) ORDER BY \
                          seg";

/// F36 r2 (Codex F36 r1 minor B): the key grouped directly, and `CAST(rev / 50.0 AS INT)`, whose
/// coerced plan has the same DOUBLE operands: DuckDB 1.5.6 divides `DECIMAL / 50.0` in DOUBLE
/// (`typeof` DOUBLE), so it computes the same RN(RN(K / 10^s) / 50) and its rows are q81(50)'s.
#[test]
fn query_81_key_forms_compute_duckdb_rows() {
    let data = data_context(1);
    let coerced = "SELECT seg, count(*) AS n FROM (SELECT CAST(rev / 50.0 AS INT) AS seg FROM \
                   (SELECT k, SUM(v) AS rev FROM segs GROUP BY k) r) s GROUP BY seg ORDER BY seg";
    for sql in [Q81_DIRECT, coerced] {
        assert_eq!(
            execute_ordered(&data, sql).unwrap_or_else(|e| panic!("{sql}: {e}")),
            ["0|7", "2|2", "NULL|1"],
            "{sql}"
        );
    }
}

/// F36 r2 (Codex F36 r1 major 2): DuckDB computes query_81's `segment * 50` in INT32 and fails on
/// an overflow ("Overflow in multiplication of INT32"); GQE computes it in INT64. The product of
/// a key by an INT32 literal is checked exactly: -2^31 <= p < 2^31 (DuckDB 1.5.6 over `edges`,
/// both operand orders).
#[test]
fn query_81_products_fail_like_duckdb() {
    let data = data_context(1);
    let sql = |k: i32, product: &str| {
        format!(
            "SELECT seg, count(*) AS n, {product} AS d FROM (SELECT CAST(CAST(rev AS DOUBLE) / \
             CAST(1 AS DOUBLE) AS INT) AS seg FROM (SELECT k, SUM(v) AS rev FROM edges WHERE k = \
             {k} GROUP BY k) r) s GROUP BY seg ORDER BY d"
        )
    };
    for product in ["seg * 2", "2 * seg"] {
        assert_eq!(execute(&data, &sql(1, product)).unwrap(), ["1073741823|1|2147483646"]);
        assert_eq!(execute(&data, &sql(3, product)).unwrap(), ["-1073741824|1|-2147483648"]);
        for k in [2, 4] {
            let error = execute(&data, &sql(k, product)).expect_err(&sql(k, product)).to_string();
            assert!(error.contains("4294967296"), "{}: {error}", sql(k, product));
        }
    }
    // The genuine-data counterexample's shape: a key below 2^31 whose product is not.
    let big = "SELECT seg, count(*) AS n, seg * 10485 AS base FROM (SELECT CAST(CAST(rev AS \
               DOUBLE) / CAST(10485 AS DOUBLE) AS INT) AS seg FROM (SELECT k, SUM(v) AS rev FROM \
               big GROUP BY k) r) s GROUP BY seg";
    let error = execute(&data, big).expect_err(big).to_string();
    assert!(error.contains("4294967296"), "{big}: {error}");
}

/// F36 r2/r3: query_81's consumers only (the key grouped, passed through, sorted, counted, and
/// one product by an INT32 literal, itself passed through or sorted); every other consumer is
/// refused (F16 declines; the base refuses the cast): INT32 arithmetic other than that product, a
/// BIGINT literal (DuckDB multiplies in BIGINT), a product by a column, a filter, `CAST(seg AS
/// BIGINT)` (the optimizer's `seg * 1`), MIN, MAX and SUM of the key (Codex F36 r2 major 1:
/// `max(seg) * 50` is an unchecked INT64 product), and any consumer of the product other than a
/// pass-through and a sort key (Codex F36 r2 major 2: `b * 25` of `b = seg * 2`). A written
/// `CAST(seg AS BIGINT) * 50` (DuckDB multiplies in BIGINT, Codex F36 r2 minor B) is refused in
/// planning, not checked as an INT32 product.
const UNSAFE_CONSUMERS: [&str; 15] = [
    "SELECT seg + 1 AS s FROM (SELECT CAST(CAST(rev AS DOUBLE) / CAST(50 AS DOUBLE) AS INT) AS \
     seg FROM (SELECT k, SUM(v) AS rev FROM segs GROUP BY k) r) s GROUP BY seg",
    "SELECT seg * 3000000000 AS s FROM (SELECT CAST(CAST(rev AS DOUBLE) / CAST(50 AS DOUBLE) AS \
     INT) AS seg FROM (SELECT k, SUM(v) AS rev FROM segs GROUP BY k) r) s GROUP BY seg",
    "SELECT seg * k AS s FROM (SELECT k, CAST(CAST(rev AS DOUBLE) / CAST(50 AS DOUBLE) AS INT) AS \
     seg FROM (SELECT k, SUM(v) AS rev FROM segs GROUP BY k) r) s GROUP BY seg, k",
    "SELECT seg, count(*) AS n FROM (SELECT CAST(CAST(rev AS DOUBLE) / CAST(50 AS DOUBLE) AS INT) \
     AS seg FROM (SELECT k, SUM(v) AS rev FROM segs GROUP BY k) r) s GROUP BY seg HAVING seg > 0",
    "SELECT seg, count(*) AS n, CAST(seg AS BIGINT) * 50 AS b FROM (SELECT CAST(CAST(rev AS \
     DOUBLE) / CAST(50 AS DOUBLE) AS INT) AS seg FROM (SELECT k, SUM(v) AS rev FROM segs GROUP BY \
     k) r) s GROUP BY seg",
    "SELECT seg, count(*) AS n, seg * 1 AS b FROM (SELECT CAST(CAST(rev AS DOUBLE) / CAST(50 AS \
     DOUBLE) AS INT) AS seg FROM (SELECT k, SUM(v) AS rev FROM segs GROUP BY k) r) s GROUP BY seg",
    "SELECT seg, count(*) AS n, max(seg) * 50 AS m FROM (SELECT CAST(CAST(rev AS DOUBLE) / CAST(50 \
     AS DOUBLE) AS INT) AS seg FROM (SELECT k, SUM(v) AS rev FROM segs GROUP BY k) r) s GROUP BY \
     seg",
    "SELECT rev, max(seg) AS m FROM (SELECT rev, CAST(CAST(rev AS DOUBLE) / CAST(1 AS DOUBLE) AS \
     INT) AS seg FROM (SELECT k, SUM(v) AS rev FROM segs GROUP BY k) r) s GROUP BY rev",
    "SELECT min(seg) AS lo FROM (SELECT seg FROM (SELECT CAST(CAST(rev AS DOUBLE) / CAST(1 AS \
     DOUBLE) AS INT) AS seg FROM (SELECT k, SUM(v) AS rev FROM segs GROUP BY k) r) s GROUP BY \
     seg) g",
    "SELECT sum(seg) AS t FROM (SELECT seg FROM (SELECT CAST(CAST(rev AS DOUBLE) / CAST(1 AS \
     DOUBLE) AS INT) AS seg FROM (SELECT k, SUM(v) AS rev FROM segs GROUP BY k) r) s GROUP BY \
     seg) g",
    "SELECT seg, n, b * 25 AS c FROM (SELECT seg, count(*) AS n, seg * 2 AS b FROM (SELECT \
     CAST(CAST(rev AS DOUBLE) / CAST(50 AS DOUBLE) AS INT) AS seg FROM (SELECT k, SUM(v) AS rev \
     FROM segs GROUP BY k) r) s GROUP BY seg) t",
    "SELECT seg, n, b + 1 AS c FROM (SELECT seg, count(*) AS n, seg * 2 AS b FROM (SELECT \
     CAST(CAST(rev AS DOUBLE) / CAST(50 AS DOUBLE) AS INT) AS seg FROM (SELECT k, SUM(v) AS rev \
     FROM segs GROUP BY k) r) s GROUP BY seg) t",
    "SELECT max(b) AS m FROM (SELECT seg, count(*) AS n, seg * 2 AS b FROM (SELECT \
     CAST(CAST(rev AS DOUBLE) / CAST(50 AS DOUBLE) AS INT) AS seg FROM (SELECT k, SUM(v) AS rev \
     FROM segs GROUP BY k) r) s GROUP BY seg) t",
    "SELECT b, count(*) AS n FROM (SELECT seg, seg * 2 AS b FROM (SELECT CAST(CAST(rev AS DOUBLE) \
     / CAST(50 AS DOUBLE) AS INT) AS seg FROM (SELECT k, SUM(v) AS rev FROM segs GROUP BY k) r) \
     s GROUP BY seg) t GROUP BY b",
    "SELECT seg, b FROM (SELECT seg, seg * 2 AS b FROM (SELECT CAST(CAST(rev AS DOUBLE) / CAST(50 \
     AS DOUBLE) AS INT) AS seg FROM (SELECT k, SUM(v) AS rev FROM segs GROUP BY k) r) s GROUP BY \
     seg) t WHERE b > 2",
];

/// F36 r3: COUNT of the key (query_81 counts its rows; MIN, MAX and SUM are refused above).
#[test]
fn query_81_key_counts_compute_duckdb_rows() {
    let data = data_context(1);
    let grouped = "SELECT count(seg) AS c, count(*) AS n FROM (SELECT seg FROM (SELECT \
                   CAST(CAST(rev AS DOUBLE) / CAST(1 AS DOUBLE) AS INT) AS seg FROM (SELECT k, \
                   SUM(v) AS rev FROM segs GROUP BY k) r) s GROUP BY seg) g";
    assert_eq!(
        execute(&data, grouped).unwrap_or_else(|e| panic!("{grouped}: {e}")),
        ["6|7"],
        "{grouped}"
    );
}

#[test]
fn query_81_unsafe_consumers_are_refused() {
    let ctx = context(Types::Server, true);
    for sql in UNSAFE_CONSUMERS {
        match plan(&ctx, sql) {
            Ok(plan) => panic!("{sql}: planned\n{}", plan.display_indent()),
            Err(e) => {
                let e = e.to_string();
                assert!(
                    e.contains("DuckDB rounds to an integer") || e.contains(REFUSED),
                    "{sql}: {e}"
                );
            }
        }
    }
}

/// F36 r2 (Codex F36 r1 major 1, reproducer c094324): the optimizer's common subexpression
/// elimination moves the quotient into a column, leaving `CAST(<DOUBLE column> AS INT)`, which
/// GQE truncates (8502) where DuckDB rounds (8503). Any rounding cast that survives the
/// optimizer is refused by its type, with or without a deferred key.
///
/// F36 r3 (Codex F36 r2 minor B): the exemption from G-CF's refusal holds only for the written
/// key over a proven SUM column before the optimizer: a quotient that the optimizer folds to a
/// constant (`COALESCE(76, SUM(..))`: DataFusion truncates 76 / 50 to 1, DuckDB rounds it to 2)
/// is refused; an output named like the optimizer's common subexpression (`__common_expr_1`)
/// does not hide the shared DOUBLE column.
const SHARED_QUOTIENTS: [&str; 5] = [
    "SELECT CAST(CAST(rev AS DOUBLE) / CAST(50 AS DOUBLE) AS INT) AS seg, CAST(rev AS DOUBLE) / \
     CAST(50 AS DOUBLE) AS units FROM (SELECT k, SUM(price) AS rev FROM sales GROUP BY k) t",
    "SELECT seg, max(units) AS u, count(*) AS n FROM (SELECT CAST(CAST(rev AS DOUBLE) / CAST(50 \
     AS DOUBLE) AS INT) AS seg, CAST(rev AS DOUBLE) / CAST(50 AS DOUBLE) AS units FROM (SELECT \
     k, SUM(price) AS rev FROM sales GROUP BY k) t) s GROUP BY seg",
    "SELECT seg, units FROM (SELECT CAST(CAST(rev AS DOUBLE) / CAST(50 AS DOUBLE) AS INT) AS seg, \
     CAST(rev AS DOUBLE) / CAST(50 AS DOUBLE) AS units FROM (SELECT k, SUM(price) AS rev FROM \
     sales GROUP BY k) t) s GROUP BY seg, units",
    "SELECT k, CAST(CAST(COALESCE(76, SUM(price)) AS DOUBLE) / CAST(50 AS DOUBLE) AS INT) AS seg, \
     SUM(price) AS revenue FROM sales WHERE k = 1 GROUP BY k",
    "SELECT __common_expr_1, max(units) AS u, count(*) AS n FROM (SELECT CAST(CAST(rev AS DOUBLE) \
     / CAST(50 AS DOUBLE) AS INT) AS __common_expr_1, CAST(rev AS DOUBLE) / CAST(50 AS DOUBLE) AS \
     units FROM (SELECT k, SUM(price) AS rev FROM sales GROUP BY k) t) s GROUP BY \
     __common_expr_1",
];

#[test]
fn shared_quotients_are_refused() {
    let ctx = context(Types::Server, true);
    for sql in SHARED_QUOTIENTS {
        match plan(&ctx, sql) {
            Ok(plan) => panic!("{sql}: planned\n{}", plan.display_indent()),
            Err(e) => {
                let e = e.to_string();
                assert!(
                    e.contains("DuckDB rounds to an integer") || e.contains(REFUSED),
                    "{sql}: {e}"
                );
            }
        }
    }
}

/// The counterexamples behind the refusal of FLOAT64 arithmetic.
#[test]
fn float64_arithmetic_splits_equal_decimals() {
    let stored = |cents: i64| cents as f64 / 100.0; // the loader's CAST(DECIMAL(7,2) AS DOUBLE)
    assert_ne!(stored(30) - stored(10), stored(20) - stored(0)); // 0.20 = 0.20 in DECIMAL
    assert_ne!(stored(10) * 3.0, stored(30)); // 0.30 = 0.30
    assert_ne!(
        (stored(10) + stored(20)) + stored(30),
        stored(10) + (stored(20) + stored(30))
    );
    assert_eq!(stored(20), 0.20);
    assert_ne!(stored(9_999_999), stored(9_999_998));
}
