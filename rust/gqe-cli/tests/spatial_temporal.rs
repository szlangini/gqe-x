// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.
//! Spatial T and S2b (experiment/design/SPATIAL-T-INTERVAL.md): SpatialBench q03 and q10 as GQE
//! plans. DATE_TRUNC('month', TIMESTAMP) is civil arithmetic on the L2 microseconds (bounded by
//! the data, crate::data_bounds); AVG(TIMESTAMP - TIMESTAMP) is DuckDB's AVG of an INTERVAL
//! (avg.cpp:181-212) from integer sums, ordered as DuckDB orders intervals and returned as the
//! Duration(Microsecond) that DuckDB's client gives (Interval::GetMicro); ST_DWithin of a point and
//! a constant POLYGON is DuckDB's sgl distance; a LEFT join on ST_Within keeps the unmatched rows.
//! The tables are the Flight fixture's under its spatial manifest (the parts under `@DATA@`, here
//! the fixture directory); the expected rows are DuckDB 1.5.6's (spatial_temporal_duckdb.py).

use std::sync::Arc;

use datafusion::arrow::array::RecordBatch;
use datafusion::arrow::compute::cast;
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::datasource::MemTable;
use datafusion::logical_expr::LogicalPlan;
use datafusion::prelude::{ParquetReadOptions, SessionContext};
use datafusion_substrait::logical_plan::consumer::from_substrait_plan;
use datafusion_substrait::logical_plan::producer::to_substrait_plan;
use gqe_cli::validate::{gqe_plan, plan_sql};

const FLAGSTAFF: &str = "POLYGON((-111.9060 34.7347, -111.6160 34.7347, -111.6160 35.0047, \
    -111.9060 35.0047, -111.9060 34.7347))";

/// SpatialBench q03 as packaged for the campaign (the request's sql/q03.sql, byte for byte, with
/// its comments and terminator; spatial_temporal_duckdb.py checks its SHA-256).
const Q03: &str = include_str!("../../../test/resource/gqex_tpch_sf0.01/spatialbench/q03.sql");

/// SpatialBench q10 as packaged for the campaign (the request's sql/q10.sql, byte for byte).
const Q10: &str = include_str!("../../../test/resource/gqex_tpch_sf0.01/spatialbench/q10.sql");

// The other queries are semantic fixtures (spatial_temporal_duckdb.py).
const GROUPS: &str = "SELECT g, AVG(a - b) AS m, COUNT(a - b) AS n FROM gqex_temporal GROUP BY g \
    ORDER BY m DESC NULLS LAST, g";
const DIFFERENCES: &str = "SELECT k, a - b AS d FROM gqex_temporal WHERE g IN (2, 3, 8, 9) ORDER \
    BY d DESC, k";
const MONTHS: &str = "SELECT k, DATE_TRUNC('month', a) AS mo FROM gqex_temporal WHERE g = 10 ORDER \
    BY k";

const TABLES: [&str; 4] = ["trip", "zone", "gqex_temporal", "gqex_temporal_bad"];

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../test/resource/gqex_tpch_sf0.01"
);

/// The fixture's tables with their planning schemas under the spatial manifest, whose `@DATA@`
/// is the fixture directory (written to `dir`).
async fn context(dir: &std::path::Path) -> SessionContext {
    let fixture = std::fs::canonicalize(FIXTURE).unwrap();
    let manifest = std::fs::read_to_string(format!("{FIXTURE}/load_manifest_spatial.json"))
        .unwrap()
        .replace("@DATA@", &fixture.to_string_lossy());
    let path = dir.join("load_manifest_spatial.json");
    std::fs::write(&path, manifest).unwrap();
    let types = gqe_cli::l2::L2Types::from_path(&path).unwrap();
    let ctx = SessionContext::new();
    gqe_cli::functions::register_gqe_functions(&ctx);
    let reader = SessionContext::new();
    for table in ["trip", "zone", "gqex_temporal", "gqex_temporal_bad"] {
        let batches = reader
            .read_parquet(format!("{FIXTURE}/{table}/"), ParquetReadOptions::default())
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let read = batches[0].schema();
        let server = Schema::new(
            read.fields()
                .iter()
                .map(|f| {
                    let t = match f.data_type() {
                        DataType::Utf8View | DataType::LargeUtf8 => DataType::Utf8,
                        t => t.clone(),
                    };
                    Field::new(f.name(), t, true)
                })
                .collect::<Vec<_>>(),
        );
        let schema = types.planning_schema(table, &server).unwrap();
        let batches = batches
            .iter()
            .map(|b| {
                let columns = b
                    .columns()
                    .iter()
                    .zip(schema.fields())
                    .map(|(c, f)| cast(c, f.data_type()).unwrap())
                    .collect();
                RecordBatch::try_new(schema.clone(), columns).unwrap()
            })
            .collect();
        ctx.register_table(
            table,
            Arc::new(MemTable::try_new(schema.clone(), vec![batches]).unwrap()),
        )
        .unwrap();
    }
    ctx
}

/// The fixture's tables with the schemas that GQE stores (L2 columns Int64, L3 columns Utf8), as
/// gqe-cli's test server holds them.
async fn stored() -> SessionContext {
    let ctx = SessionContext::new();
    gqe_cli::functions::register_gqe_functions(&ctx);
    for table in TABLES {
        let batches = ctx
            .read_parquet(format!("{FIXTURE}/{table}/"), ParquetReadOptions::default())
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let read = batches[0].schema();
        let schema = Arc::new(Schema::new(
            read.fields()
                .iter()
                .map(|f| {
                    let t = match f.data_type() {
                        DataType::Utf8View | DataType::LargeUtf8 => DataType::Utf8,
                        t => t.clone(),
                    };
                    Field::new(f.name(), t, true)
                })
                .collect::<Vec<_>>(),
        ));
        let batches = batches
            .iter()
            .map(|b| {
                let columns = b
                    .columns()
                    .iter()
                    .zip(schema.fields())
                    .map(|(c, f)| cast(c, f.data_type()).unwrap())
                    .collect();
                RecordBatch::try_new(schema.clone(), columns).unwrap()
            })
            .collect();
        ctx.register_table(
            table,
            Arc::new(MemTable::try_new(schema.clone(), vec![batches]).unwrap()),
        )
        .unwrap();
    }
    ctx
}

async fn plan(ctx: &SessionContext, sql: &str) -> datafusion::common::Result<LogicalPlan> {
    gqe_plan(plan_sql(ctx, sql).await?)
}

/// The plan GQE receives (its logical text and its Substrait), and DataFusion's rows of it.
async fn plan_and_rows(ctx: &SessionContext, sql: &str) -> (String, String, Vec<Vec<String>>) {
    let plan = match plan(ctx, sql).await {
        Ok(plan) => plan,
        Err(e) => panic!("{sql}: {e}"),
    };
    let logical = format!("{}", plan.display_indent());
    let substrait = format!("{:?}", to_substrait_plan(&plan, &ctx.state()).unwrap());
    let rows = execute(ctx, plan).await.unwrap();
    (logical, substrait, rows)
}

async fn execute(
    ctx: &SessionContext,
    plan: LogicalPlan,
) -> datafusion::common::Result<Vec<Vec<String>>> {
    // As GQE: the Substrait plan over the stored tables (gqe-cli's test server).
    let substrait = to_substrait_plan(&plan, &ctx.state())?;
    let store = stored().await;
    let plan = from_substrait_plan(&store.state(), &substrait).await?;
    let batches = store.execute_logical_plan(plan).await?.collect().await?;
    let mut rows = vec![];
    for batch in batches {
        for r in 0..batch.num_rows() {
            rows.push(
                batch
                    .columns()
                    .iter()
                    .map(|c| match c.is_null(r) {
                        true => "NULL".to_string(),
                        false => array_value_to_string(c, r).unwrap(),
                    })
                    .collect(),
            );
        }
    }
    Ok(rows)
}

/// Asserts `got` equals `expected` cell by cell, a DOUBLE within the comparator's tolerance
/// (relative 1e-6 or absolute 1e-9): DuckDB averages DECIMAL(15,5) exactly, GQE the loaded
/// DOUBLEs (rule L1).
fn assert_rows(got: &[Vec<String>], expected: &[&[&str]], context: &str) {
    let close = |a: &str, b: &str| match (a.parse::<f64>(), b.parse::<f64>()) {
        _ if a == b => true,
        (Ok(x), Ok(y)) if a.contains('.') && b.contains('.') => {
            (x - y).abs() <= 1e-9 || (x - y).abs() <= 1e-6 * y.abs()
        }
        _ => false,
    };
    let same = got.len() == expected.len()
        && got
            .iter()
            .zip(expected)
            .all(|(g, e)| g.len() == e.len() && g.iter().zip(e.iter()).all(|(a, b)| close(a, b)));
    assert!(same, "{context}\n  got: {got:?}\n want: {expected:?}");
}

fn rows(expected: &[&[&str]]) -> Vec<Vec<String>> {
    expected
        .iter()
        .map(|r| r.iter().map(|v| v.to_string()).collect())
        .collect()
}

#[tokio::test]
async fn spatialbench_q03_as_duckdb() {
    let dir = tempfile::tempdir().unwrap();
    let ctx = context(dir.path()).await;
    let (logical, substrait, got) = plan_and_rows(&ctx, Q03).await;
    for name in [
        "gqe_st_dwithin",
        "gqe_ts_diff",
        "gqe_interval_avg",
        "gqe_interval_micros",
    ] {
        assert!(
            substrait.contains(&format!("\"{name}\"")),
            "{name}: {logical}"
        );
    }
    // The output: an L2 microsecond month, a Duration(Microsecond) average.
    assert_rows(&got, Q03_ROWS, &logical);
}

#[tokio::test]
async fn spatialbench_q10_as_duckdb() {
    let dir = tempfile::tempdir().unwrap();
    let ctx = context(dir.path()).await;
    let (logical, _, got) = plan_and_rows(&ctx, Q10).await;
    // One LEFT join whose whole condition is the lowered ST_Within, zones preserved.
    let joins: Vec<&str> = logical.lines().filter(|l| l.contains("Join")).collect();
    assert_eq!(joins.len(), 1, "{logical}");
    assert!(
        joins[0]
            .trim()
            .starts_with("Left Join:  Filter: gqe_st_within("),
        "{logical}"
    );
    assert_rows(&got, Q10_ROWS, &logical);
}

/// The batch client's planning context over the Flight server (gqe-cli client.rs): numeric
/// literals parsed as DECIMAL (`parse_float_as_decimal`), and the schemas the server advertises
/// (FLOAT64 as Decimal128(15, 2), src/utility/cudf_to_arrow.cpp) typed by the spatial manifest
/// (`L2Types::server_table`), as schema-only tables.
async fn flight_context(dir: &std::path::Path) -> SessionContext {
    let fixture = std::fs::canonicalize(FIXTURE).unwrap();
    let manifest = std::fs::read_to_string(format!("{FIXTURE}/load_manifest_spatial.json"))
        .unwrap()
        .replace("@DATA@", &fixture.to_string_lossy());
    let path = dir.join("load_manifest_spatial.json");
    std::fs::write(&path, manifest).unwrap();
    let types = gqe_cli::l2::L2Types::from_path(&path).unwrap();
    let config = datafusion::prelude::SessionConfig::new()
        .set_str("datafusion.sql_parser.parse_float_as_decimal", "true");
    let ctx = SessionContext::new_with_config(config);
    gqe_cli::functions::register_gqe_functions(&ctx);
    let reader = SessionContext::new();
    for table in TABLES {
        let read = reader
            .read_parquet(format!("{FIXTURE}/{table}/"), ParquetReadOptions::default())
            .await
            .unwrap()
            .schema()
            .as_arrow()
            .clone();
        let server = Schema::new(
            read.fields()
                .iter()
                .map(|f| {
                    let t = match f.data_type() {
                        DataType::Utf8View | DataType::LargeUtf8 => DataType::Utf8,
                        DataType::Float64 => DataType::Decimal128(15, 2),
                        t => t.clone(),
                    };
                    Field::new(f.name(), t, true)
                })
                .collect::<Vec<_>>(),
        );
        let planning = types.server_table(table, &server).unwrap().unwrap();
        gqe_cli::client::register_planning_table(
            &ctx,
            datafusion::common::TableReference::bare(table),
            &planning,
            None,
        )
        .unwrap();
    }
    ctx
}

/// q03 and q10 (the packaged SQL) as the Flight client plans them: q03's radius `0.045` is a
/// DECIMAL literal whose DOUBLE is the one DuckDB compares with (45 / 10^3, correctly rounded:
/// the nearest DOUBLE of 0.045), and the averages of the advertised DECIMAL columns plan.
#[tokio::test]
async fn spatialbench_plans_as_the_flight_client_plans() {
    let dir = tempfile::tempdir().unwrap();
    let ctx = flight_context(dir.path()).await;
    for (sql, functions) in [
        (
            Q03,
            &[
                "gqe_st_dwithin",
                "gqe_ts_diff",
                "gqe_interval_avg",
                "gqe_interval_micros",
            ][..],
        ),
        (
            Q10,
            &[
                "gqe_st_within",
                "gqe_ts_diff",
                "gqe_interval_avg",
                "gqe_interval_micros",
            ][..],
        ),
    ] {
        let plan = match plan(&ctx, sql).await {
            Ok(plan) => plan,
            Err(e) => panic!("{sql}: {e}"),
        };
        let logical = format!("{}", plan.display_indent());
        let substrait = format!("{:?}", to_substrait_plan(&plan, &ctx.state()).unwrap());
        for name in functions {
            assert!(
                substrait.contains(&format!("\"{name}\"")),
                "{name}: {logical}"
            );
        }
        // The output: the durations as Duration(Microsecond); the averages of the advertised
        // DECIMAL(15, 2) columns as DataFusion types them.
        let types: Vec<(String, DataType)> = plan
            .schema()
            .fields()
            .iter()
            .map(|f| (f.name().clone(), f.data_type().clone()))
            .collect();
        let duration = types.iter().find(|(n, _)| n == "avg_duration").unwrap();
        assert_eq!(
            duration.1,
            DataType::Duration(datafusion::arrow::datatypes::TimeUnit::Microsecond),
            "{logical}"
        );
        for (name, t) in &types {
            if name.starts_with("avg_distance") || name.starts_with("avg_fare") {
                assert_eq!(*t, DataType::Decimal128(19, 6), "{name}: {logical}");
            }
        }
        if sql == Q03 {
            // The radius reaches the ST_DWithin call as the DOUBLE 0.045 (the display is the
            // shortest text that reads back as the same DOUBLE).
            assert!(logical.contains(", Float64(0.045))"), "{logical}");
        } else {
            let joins: Vec<&str> = logical.lines().filter(|l| l.contains("Join")).collect();
            assert_eq!(joins.len(), 1, "{logical}");
            assert!(
                joins[0]
                    .trim()
                    .starts_with("Left Join:  Filter: gqe_st_within("),
                "{logical}"
            );
        }
    }
}

/// AVG of intervals per group (DuckDB's micros remainder added undivided, negative and mixed
/// parts, NULLs, an all-NULL group), ordered as DuckDB orders intervals; differences as outputs
/// and ORDER BY keys; DATE_TRUNC('month') at month boundaries, leap days and before 1970.
#[tokio::test]
async fn intervals_and_months_as_duckdb() {
    let dir = tempfile::tempdir().unwrap();
    let ctx = context(dir.path()).await;
    for (sql, expected) in [
        (GROUPS, GROUPS_ROWS),
        (DIFFERENCES, DIFFERENCES_ROWS),
        (MONTHS, MONTHS_ROWS),
    ] {
        let (logical, _, got) = plan_and_rows(&ctx, sql).await;
        assert_rows(&got, expected, &format!("{sql}\n{logical}"));
    }
    // DuckDB 1.5.6: the ascending order is not the order of the totals (group 4 before 3).
    let (_, _, got) = plan_and_rows(
        &ctx,
        "SELECT g FROM gqex_temporal WHERE g <> 7 GROUP BY g ORDER BY AVG(a - b), g",
    )
    .await;
    let order: Vec<&str> = got.iter().map(|r| r[0].as_str()).collect();
    assert_eq!(order, ["9", "2", "10", "6", "5", "4", "3", "1", "8"]);
    // One group over all rows; over no rows NULL; no groups.
    let (_, _, got) = plan_and_rows(
        &ctx,
        "SELECT AVG(a - b) AS m, COUNT(*) AS n FROM gqex_temporal",
    )
    .await;
    assert_eq!(got, rows(&[&["PT256899.600018S", "29"]]));
    let (_, _, got) = plan_and_rows(
        &ctx,
        "SELECT AVG(a - b) AS m FROM gqex_temporal WHERE k < 0",
    )
    .await;
    assert_eq!(got, rows(&[&["NULL"]]));
    let (_, _, got) = plan_and_rows(
        &ctx,
        "SELECT g, AVG(a - b) AS m FROM gqex_temporal WHERE k < 0 GROUP BY g",
    )
    .await;
    assert!(got.is_empty());
    // DATE_TRUNC('month') as a grouping key, NULL first (DuckDB 1.5.6).
    let (_, _, got) = plan_and_rows(
        &ctx,
        "SELECT DATE_TRUNC('month', a) AS mo, COUNT(*) AS n FROM gqex_temporal GROUP BY mo ORDER \
         BY mo NULLS FIRST",
    )
    .await;
    assert_eq!(got.len(), 12);
    assert_eq!(got[0], ["NULL", "2"]);
    assert_eq!(got[9], ["1622505600000000", "16"]);
}

/// ST_DWithin of a point and a constant POLYGON (either argument order, holes) and LEFT joins on
/// ST_Within and ST_Intersects (DuckDB 1.5.6).
#[tokio::test]
async fn polygon_distances_and_left_joins_as_duckdb() {
    let dir = tempfile::tempdir().unwrap();
    let ctx = context(dir.path()).await;
    let (_, _, got) = plan_and_rows(
        &ctx,
        &format!(
            "SELECT t.t_tripkey, ST_DWithin(ST_GeomFromText('{FLAGSTAFF}'), \
             ST_GeomFromWKB(t.t_pickuploc), 0.02) AS w FROM trip AS t WHERE t.t_tripkey <= 12 \
             ORDER BY t.t_tripkey"
        ),
    )
    .await;
    let w: Vec<&str> = got.iter().map(|r| r[1].as_str()).collect();
    let mut expected = ["false"; 12];
    expected[8] = "true";
    assert_eq!(w, expected);
    let (_, _, got) = plan_and_rows(
        &ctx,
        "SELECT COUNT(*) AS n FROM trip AS t WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), \
         ST_GeomFromText('POLYGON ((-112.3 34.9, -111.3 34.9, -111.3 35.7, -112.3 35.7, -112.3 \
         34.9), (-112.0 35.1, -111.6 35.1, -111.6 35.5, -112.0 35.5, -112.0 35.1))'), 0.01)",
    )
    .await;
    assert_eq!(got, rows(&[&["243"]]));
    let (_, _, got) = plan_and_rows(
        &ctx,
        "SELECT t.t_tripkey, z.z_zonekey FROM trip AS t LEFT JOIN zone AS z ON \
         ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) WHERE \
         t.t_tripkey <= 20 ORDER BY t.t_tripkey, z.z_zonekey",
    )
    .await;
    let null = "NULL";
    assert_eq!(
        got,
        rows(&[
            &["1", "2"],
            &["1", "434037"],
            &["2", "2"],
            &["2", "434037"],
            &["3", null],
            &["4", null],
            &["5", null],
            &["6", null],
            &["7", null],
            &["8", null],
            &["9", "434037"],
            &["10", "434037"],
            &["11", "2"],
            &["12", "2"],
            &["13", "2"],
            &["14", "2"],
            &["14", "434037"],
            &["15", null],
            &["16", null],
            &["17", null],
            &["18", null],
            &["19", null],
            &["20", "434037"],
        ])
    );
    let (_, _, got) = plan_and_rows(
        &ctx,
        "SELECT z.z_zonekey, COUNT(t.t_tripkey) AS n FROM zone AS z LEFT JOIN (SELECT * FROM trip \
         WHERE t_tripkey < 0) AS t ON ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), \
         ST_GeomFromWKB(z.z_boundary)) GROUP BY z.z_zonekey ORDER BY z.z_zonekey",
    )
    .await;
    assert_eq!(got.len(), 13);
    assert!(got.iter().all(|r| r[1] == "0"), "{got:?}");
}

/// GQE's refusal at planning, or (`fails`) DuckDB's error at execution.
#[tokio::test]
async fn refuses_and_fails_outside_the_scope() {
    let dir = tempfile::tempdir().unwrap();
    let ctx = context(dir.path()).await;
    let interval = "(an INTERVAL) only as an output column, an ORDER BY key or the argument of AVG";
    let trunc = "GQE supports date_trunc('month') only of a TIMESTAMP";
    let refused: &[(&str, &str)] = &[
        (
            "SELECT DATE_TRUNC('month', z) AS mo FROM gqex_temporal",
            trunc,
        ),
        (
            "SELECT DATE_TRUNC('month', d) AS mo FROM gqex_temporal",
            trunc,
        ),
        (
            "SELECT DATE_TRUNC('year', a) AS y FROM gqex_temporal",
            "date_trunc",
        ),
        ("SELECT AVG(z - z) AS m FROM gqex_temporal", interval),
        (
            "SELECT k FROM gqex_temporal WHERE a - b > INTERVAL '1 hour'",
            "",
        ),
        (
            "SELECT AVG(a - b) + INTERVAL '1 day' AS m FROM gqex_temporal",
            "",
        ),
        ("SELECT SUM(a - b) AS s FROM gqex_temporal", ""),
        (
            "SELECT AVG(DISTINCT a - b) AS m FROM gqex_temporal",
            interval,
        ),
        (
            "SELECT a - b AS iv, COUNT(*) AS n FROM gqex_temporal GROUP BY iv",
            interval,
        ),
        (
            "SELECT g FROM gqex_temporal GROUP BY g HAVING AVG(a - b) > INTERVAL '1 day'",
            "",
        ),
        ("SELECT MIN(a - b) AS m FROM gqex_temporal", interval),
        (
            "SELECT CAST(AVG(a - b) AS VARCHAR) AS m FROM gqex_temporal",
            "",
        ),
        (
            "SELECT COUNT(*) AS n FROM trip AS t WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), \
             ST_GeomFromText('MULTIPOLYGON (((0 0, 1 0, 1 1, 0 0)))'), 1.0)",
            "GQE does not support the constant expression",
        ),
        (
            "SELECT COUNT(*) AS n FROM trip AS t WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), \
             ST_GeomFromText('POLYGON ((0 0, 1 0, 1 1, 0 1))'), 1.0)",
            "GQE does not support the constant expression",
        ),
        (
            "SELECT COUNT(*) AS n FROM trip AS t WHERE ST_Within(ST_GeomFromWKB(t.t_pickuploc), \
             ST_GeomFromText('POLYGON((-111.9060 34.7347, -111.6160 34.7347, -111.6160 35.0047, \
             -111.9060 35.0047, -111.9060 34.7347))'))",
            "GQE supports ST_Within and ST_Intersects only of two geometry columns",
        ),
        (
            "SELECT ST_Distance(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POLYGON((0 0, 1 \
             0, 1 1, 0 0))')) AS d FROM trip AS t",
            "GQE supports ST_Distance only between a geometry and a constant POINT",
        ),
        (
            "SELECT COUNT(*) AS n FROM zone AS z LEFT JOIN trip AS t ON \
             ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) AND \
             z.z_zonekey > 2",
            "in a join condition",
        ),
        (
            "SELECT COUNT(*) AS n FROM zone AS z FULL JOIN trip AS t ON \
             ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))",
            "in a join condition",
        ),
    ];
    for (sql, reason) in refused {
        match plan(&ctx, sql).await {
            Ok(plan) => panic!("planned {sql}:\n{}", plan.display_indent()),
            Err(e) => assert!(e.to_string().contains(reason), "{sql}: {e}"),
        }
    }
    // DuckDB 1.5.6: "Timestamp difference is out of bounds"; "Overflow in addition of INT32".
    for (sql, reason) in [
        (
            "SELECT AVG(a - b) AS m FROM gqex_temporal_bad WHERE k = 1",
            "Timestamp difference is out of bounds",
        ),
        (
            "SELECT AVG(a - b) AS m FROM gqex_temporal_bad WHERE k > 1",
            "Overflow in addition of INT32",
        ),
        (
            "SELECT k, a - b AS d FROM gqex_temporal_bad ORDER BY k",
            "Timestamp difference is out of bounds",
        ),
    ] {
        let plan = match plan(&ctx, sql).await {
            Ok(plan) => plan,
            Err(e) => panic!("{sql}: {e}"),
        };
        let e = execute(&ctx, plan).await.unwrap_err().to_string();
        assert!(e.contains(reason), "{sql}: {e}");
    }
}

/// DuckDB 1.5.6 (spatial_temporal_duckdb.py "Q03").
const Q03_ROWS: &[&[&str]] = &[
    &[
        "1572566400000000",
        "4",
        "27.4436325",
        "PT11390.816967S",
        "60.991325",
    ],
    &[
        "1575158400000000",
        "3",
        "42.012526666666666",
        "PT8891.929105S",
        "45.392633333333336",
    ],
    &[
        "1577836800000000",
        "7",
        "22.897031428571427",
        "PT9570.335337S",
        "48.05621571428571",
    ],
    &[
        "1580515200000000",
        "9",
        "27.16178111111111",
        "PT6841.855489S",
        "51.39887777777778",
    ],
    &[
        "1583020800000000",
        "9",
        "23.564024444444446",
        "PT4225.901013S",
        "46.17704555555556",
    ],
    &[
        "1585699200000000",
        "2",
        "9.10836",
        "PT4274.891806S",
        "71.95073",
    ],
];

/// DuckDB 1.5.6 (spatial_temporal_duckdb.py "Q10").
const Q10_ROWS: &[&[&str]] = &[
    &[
        "434037",
        "Coconino County",
        "PT10081.012926S",
        "25.017756365461846",
        "498",
    ],
    &["5", "L shape", "PT9916.948445S", "15.32103", "1"],
    &["4", "Multi", "PT9800.164488S", "27.312816666666667", "3"],
    &[
        "2",
        "Rectangle",
        "PT9760.411611S",
        "26.759874666666665",
        "270",
    ],
    &["7", "Triangle", "PT5501.858303S", "32.2983", "6"],
    &["6", "Diamond", "PT5348.035422S", "8.380405", "2"],
    &[
        "13",
        "Square rectangle",
        "PT3867.809259S",
        "29.7491075",
        "4",
    ],
    &["9", "Touching hole", "PT2739.921446S", "44.84539", "1"],
    &["3", "Square with hole", "PT2354.687805S", "30.05908", "1"],
    &["8", "Sliver", "NULL", "NULL", "0"],
    &["10", "Polygon empty", "NULL", "NULL", "0"],
    &["11", "Multipolygon empty", "NULL", "NULL", "0"],
    &["12", "No boundary", "NULL", "NULL", "0"],
];

/// DuckDB 1.5.6 (spatial_temporal_duckdb.py "GROUPS").
const GROUPS_ROWS: &[&[&str]] = &[
    &["8", "PT2646000S", "2"],
    &["1", "PT196200.000032S", "4"],
    &["3", "PT129600S", "2"],
    &["4", "PT133200S", "1"],
    &["5", "PT129600S", "1"],
    &["6", "PT90S", "1"],
    &["10", "PT0.000001S", "9"],
    &["2", "-PT30000.000003S", "3"],
    &["9", "-PT43199.999996S", "2"],
    &["7", "NULL", "0"],
];

/// DuckDB 1.5.6 (spatial_temporal_duckdb.py "DIFFERENCES").
const DIFFERENCES_ROWS: &[&[&str]] = &[
    &["18", "PT2678400S"],
    &["17", "PT2613600S"],
    &["8", "PT345600S"],
    &["20", "PT172800.000007S"],
    &["5", "-PT0.000005S"],
    &["7", "-PT3600.000001S"],
    &["9", "-PT86399.999999S"],
    &["6", "-PT86400.000001S"],
    &["19", "-PT259200S"],
];

/// DuckDB 1.5.6 (spatial_temporal_duckdb.py "MONTHS").
const MONTHS_ROWS: &[&[&str]] = &[
    &["21", "1580515200000000"],
    &["22", "1583020800000000"],
    &["23", "949363200000000"],
    &["24", "-2206310400000000"],
    &["25", "-2203891200000000"],
    &["26", "-2678400000000"],
    &["27", "0"],
    &["28", "1733011200000000"],
    &["29", "-11673417600000000"],
];
