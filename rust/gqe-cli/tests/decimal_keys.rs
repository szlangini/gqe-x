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

//! F16: grouping keys over computed DECIMAL values stay refused.
//!
//! GQE stores a DECIMAL(p, s) column (p <= 15, loader rule L1) as the FLOAT64 nearest to its
//! value. That map is injective, so a bare stored DECIMAL is a sound grouping key. FLOAT64
//! arithmetic over the stored values is not DECIMAL arithmetic: `+`, `-`, `*` by an integer and
//! `SUM` round each result, so two equal DECIMAL results can be two different FLOAT64 values and
//! split one SQL group into two (0.30 - 0.10 is 0.19999999999999998, 0.20 - 0.00 is 0.2; DuckDB
//! 1.5.6 returns one row with sum 0.20 for the UNION of both, the FLOAT64 form two rows with sum
//! 0.4). The Prod-DS targets query_3 (`price - COALESCE(returned, 0.0)` under UNION), query_19
//! and query_95 (`SUM(price)` as a key) and query_81 (`CAST(SUM(price) / 50 AS INT)` as a key)
//! therefore stay refused (experiment/design/NUMERIC-DOMAIN-POLICY.md, section F16).
//!
//! The tables are planned as gqe-cli's client plans them: the server's types (FLOAT64 advertised
//! as DECIMAL(15, 2)), DECIMAL literals, every column nullable, with and without the load manifest.

use std::sync::Arc;

use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::common::TableReference;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_substrait::logical_plan::producer::to_substrait_plan;
use gqe_cli::validate::{gqe_plan, plan_sql};

/// Prod-DS-shaped sales with DECIMAL(7,2) prices (loader rule L1).
const MANIFEST: &str = r#"{"format": "gqe-x/load_manifest/3", "tables": [
    {"gqe_name": "sales", "columns": [
        {"name": "k", "duckdb_type": "INTEGER", "gqe_type": "INTEGER", "export_expr": "\"k\"", "rule": null},
        {"name": "item", "duckdb_type": "VARCHAR", "gqe_type": "VARCHAR", "export_expr": "\"item\"", "rule": null},
        {"name": "price", "duckdb_type": "DECIMAL(7,2)", "gqe_type": "DOUBLE", "export_expr": "CAST(\"price\" AS DOUBLE)", "rule": "L1"},
        {"name": "returned", "duckdb_type": "DECIMAL(7,2)", "gqe_type": "DOUBLE", "export_expr": "CAST(\"returned\" AS DOUBLE)", "rule": "L1"}]}]}"#;

const REFUSED: &str = "GQE does not support a grouping key over a computed DECIMAL value";

/// The client's planning context with the server's types, with or without the manifest.
fn context(manifest: bool) -> SessionContext {
    let config =
        SessionConfig::new().set_str("datafusion.sql_parser.parse_float_as_decimal", "true");
    let ctx = SessionContext::new_with_config(config);
    gqe_cli::functions::register_gqe_functions(&ctx);
    let server = Schema::new(vec![
        Field::new("k", DataType::Int32, true),
        Field::new("item", DataType::Utf8, true),
        Field::new("price", DataType::Decimal128(15, 2), true),
        Field::new("returned", DataType::Decimal128(15, 2), true),
    ]);
    let planning = match manifest {
        true => gqe_cli::l2::L2Types::from_manifest(MANIFEST)
            .unwrap()
            .server_table("sales", &server)
            .unwrap()
            .unwrap(),
        false => Arc::new(server),
    };
    gqe_cli::client::register_planning_table(&ctx, TableReference::bare("sales"), &planning, None)
        .unwrap();
    ctx
}

fn plan(ctx: &SessionContext, sql: &str) -> datafusion::common::Result<()> {
    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        let plan = gqe_plan(plan_sql(ctx, sql).await?)?;
        to_substrait_plan(&plan, &ctx.state())?;
        Ok(())
    })
}

/// The key shapes of the targets and of the operations that FLOAT64 does not compute exactly.
const REFUSED_KEYS: [(&str, &str); 7] = [
    (
        "query_3 (UNION of price - COALESCE(returned, 0.0))",
        "SELECT k, amt FROM (SELECT k, price - COALESCE(returned, 0.0) AS amt FROM sales UNION \
         SELECT k, price - COALESCE(returned, 0.0) AS amt FROM sales)",
    ),
    (
        "price - returned",
        "SELECT price - returned, count(*) FROM sales GROUP BY price - returned",
    ),
    (
        "price + returned",
        "SELECT price + returned, count(*) FROM sales GROUP BY price + returned",
    ),
    (
        "price * 3",
        "SELECT price * 3, count(*) FROM sales GROUP BY price * 3",
    ),
    (
        "query_19 (key SUM(price) beside the key of its aggregate)",
        "SELECT item, rev FROM (SELECT item, SUM(price) AS rev FROM sales GROUP BY item) \
         GROUP BY item, rev",
    ),
    (
        "query_95 (key SUM(price) with other keys)",
        "SELECT k, rev, count(*) FROM (SELECT k, item, SUM(price) AS rev FROM sales GROUP BY k, \
         item) GROUP BY k, rev",
    ),
    (
        "query_81 (key CAST(SUM(price) / 50 AS INT))",
        "SELECT seg, count(*) FROM (SELECT CAST(CAST(rev AS DOUBLE) / CAST(50 AS DOUBLE) AS INT) \
         AS seg FROM (SELECT k, SUM(price) AS rev FROM sales GROUP BY k)) GROUP BY seg",
    ),
];

/// Keys whose FLOAT64 values are injective images of the DECIMAL values.
const PLANNED_KEYS: [(&str, &str); 2] = [
    (
        "bare stored DECIMAL",
        "SELECT price, count(*) FROM sales GROUP BY price",
    ),
    (
        "CAST(stored DECIMAL AS DOUBLE)",
        "SELECT CAST(price AS DOUBLE) AS p, count(*) FROM sales GROUP BY CAST(price AS DOUBLE)",
    ),
];

#[test]
fn computed_decimal_keys_are_refused() {
    let mut failures = vec![];
    for manifest in [true, false] {
        let ctx = context(manifest);
        for (origin, sql) in REFUSED_KEYS {
            match plan(&ctx, sql) {
                Ok(()) => failures.push(format!("manifest {manifest}, {origin}: plans")),
                Err(e) if !e.to_string().contains(REFUSED) => {
                    failures.push(format!("manifest {manifest}, {origin}: fails with {e}"))
                }
                Err(_) => {}
            }
        }
        for (origin, sql) in PLANNED_KEYS {
            if let Err(e) = plan(&ctx, sql) {
                failures.push(format!("manifest {manifest}, {origin}: fails with {e}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The counterexamples behind the refusal: FLOAT64 `-`, `*` and `+` over the stored values of
/// equal DECIMAL results give different FLOAT64 values (a SUM also depends on the order of rows).
#[test]
fn float64_arithmetic_splits_equal_decimals() {
    let stored = |cents: i64| cents as f64 / 100.0; // the loader's CAST(DECIMAL(7,2) AS DOUBLE)
    assert_ne!(stored(30) - stored(10), stored(20) - stored(0)); // 0.20 = 0.20 in DECIMAL
    assert_ne!(stored(10) * 3.0, stored(30)); // 0.30 = 0.30
    assert_ne!(
        (stored(10) + stored(20)) + stored(30),
        stored(10) + (stored(20) + stored(30))
    );
    // Bare stored values: equal DECIMALs are equal FLOAT64s and distinct ones distinct.
    assert_eq!(stored(20), 0.20);
    assert_ne!(stored(9_999_999), stored(9_999_998));
}
