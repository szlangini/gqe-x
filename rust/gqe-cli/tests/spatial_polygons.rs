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

//! Spatial S2 (experiment/design/SPATIAL-DESIGN.md): DuckDB spatial's `ST_Within` and
//! `ST_Intersects` of a point and a polygon (SpatialBench q02 and q04) are sent to GQE as
//! `gqe_st_within` and `gqe_st_intersects` over the L3 strings of BLOB columns. A spatial
//! predicate that joins two inputs is the whole condition of an inner join without equality keys,
//! which GQE runs as a spatial join; q02's scalar subquery (a keyless LEFT join under a filter
//! with the strict predicate) becomes such an inner join. Everything outside S2 fails at planning
//! with GQE's reason. The plans are also executed by DataFusion (the test server's evaluation of
//! the lowered functions, a port of GEOS 3.14.1). The tables are the Flight fixture's
//! (`test/resource/gqex_tpch_sf0.01/{trip,zone,gqex_spatial_badzone}`) under its manifest; the
//! expected rows are DuckDB 1.5.6's (spatial 04270fe) over the same values
//! (`spatial_polygons_duckdb.py`).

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

/// SpatialBench q02 (benchmark SQL verbatim).
const Q02: &str = "SELECT COUNT(*) AS trip_count_in_coconino_county FROM trip AS t WHERE \
    ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), (SELECT ST_GeomFromWKB(z.z_boundary) FROM zone \
    AS z WHERE z.z_name = 'Coconino County' LIMIT 1))";

/// SpatialBench q04 (benchmark SQL verbatim).
const Q04: &str = "SELECT z.z_zonekey, z.z_name, COUNT(*) AS trip_count FROM zone AS z JOIN \
    (SELECT t.t_pickuploc FROM trip AS t ORDER BY t.t_tip DESC, t.t_tripkey ASC LIMIT 1000) AS \
    top_trips ON ST_Within(ST_GeomFromWKB(top_trips.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) \
    GROUP BY z.z_zonekey, z.z_name ORDER BY trip_count DESC, z.z_zonekey ASC";

const TABLES: [&str; 4] = [
    "trip",
    "zone",
    "gqex_spatial_badzone",
    "gqex_spatial_points",
];

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../test/resource/gqex_tpch_sf0.01"
);

/// The fixture's spatial tables, with their planning schemas under the fixture's spatial manifest
/// (or none). Strings are Utf8 and the other columns keep their types, as the server reports them.
async fn context(manifest: bool) -> SessionContext {
    let ctx = SessionContext::new();
    gqe_cli::functions::register_gqe_functions(&ctx);
    let types = gqe_cli::l2::L2Types::from_path(std::path::Path::new(&format!(
        "{FIXTURE}/load_manifest_spatial.json"
    )))
    .unwrap();
    let reader = SessionContext::new();
    for table in [
        "trip",
        "zone",
        "gqex_spatial_badzone",
        "gqex_spatial_points",
    ] {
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
        let schema = match manifest {
            true => types.planning_schema(table, &server).unwrap(),
            false => Arc::new(server),
        };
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
    let plan = plan(ctx, sql).await.unwrap();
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

fn rows(expected: &[&[&str]]) -> Vec<Vec<String>> {
    expected
        .iter()
        .map(|r| r.iter().map(|v| v.to_string()).collect())
        .collect()
}

/// The join of `logical` (one line), which must be an inner join whose whole condition is the
/// lowered spatial predicate `name` (no equality keys).
fn spatial_join_line(logical: &str, name: &str) -> String {
    let joins: Vec<&str> = logical.lines().filter(|l| l.contains("Join")).collect();
    assert_eq!(joins.len(), 1, "{logical}");
    let join = joins[0].trim();
    assert!(
        join.starts_with(&format!("Inner Join:  Filter: {name}(")),
        "{logical}"
    );
    join.to_string()
}

#[tokio::test]
async fn spatialbench_q02_is_a_spatial_join() {
    let ctx = context(true).await;
    let (logical, substrait, got) = plan_and_rows(&ctx, Q02).await;
    // The keyless LEFT join of the scalar subquery under the strict filter is an inner join on
    // the predicate; the subquery's geometry is projected (`gqe_st_geomfromwkb`).
    spatial_join_line(&logical, "gqe_st_intersects");
    assert!(!logical.contains("Left Join"), "{logical}");
    assert!(
        logical.contains("gqe_st_geomfromwkb(z.z_boundary)"),
        "{logical}"
    );
    assert!(logical.contains("Limit: skip=0, fetch=1"), "{logical}");
    assert!(substrait.contains("\"gqe_st_intersects\""), "{substrait}");
    // Only lowered calls (the projected column keeps its written name).
    assert!(
        !logical.contains("Binary")
            && !logical.contains("(st_")
            && !logical.contains(" st_intersects("),
        "{logical}"
    );
    // DuckDB 1.5.6 (spatial_polygons_duckdb.py "Q02").
    assert_eq!(got, rows(&[&["504"]]));

    // No 'Nowhere' zone: the subquery is NULL, no trip intersects it.
    let (_, _, got) = plan_and_rows(&ctx, &Q02.replace("'Coconino County'", "'Nowhere'")).await;
    assert_eq!(got, rows(&[&["0"]]));
}

#[tokio::test]
async fn spatialbench_q04_is_a_spatial_join() {
    let ctx = context(true).await;
    let (logical, substrait, got) = plan_and_rows(&ctx, Q04).await;
    spatial_join_line(&logical, "gqe_st_within");
    assert!(substrait.contains("\"gqe_st_within\""), "{substrait}");
    // DuckDB 1.5.6 (spatial_polygons_duckdb.py "Q04").
    assert_eq!(
        got,
        rows(&[
            &["434037", "Coconino County", "430"],
            &["2", "Rectangle", "232"],
            &["7", "Triangle", "6"],
            &["13", "Square rectangle", "4"],
            &["4", "Multi", "3"],
            &["6", "Diamond", "2"],
            &["3", "Square with hole", "1"],
            &["5", "L shape", "1"],
            &["9", "Touching hole", "1"],
        ])
    );
}

/// ST_Within and ST_Intersects as values (gqe-cli lowers them in the projection; GQE evaluates
/// them row by row) over every designed (trip, zone) pair: the boundary cases of
/// spatial_polygons_duckdb.py (points on edges and vertices, on horizontal edges and their lines,
/// rays through vertices, holes and their boundaries, MULTIPOLYGON parts, empty geometries, NULL,
/// rectangles, both byte orders, and the points where only GEOS's double-double orientation gives
/// DuckDB's answer).
#[tokio::test]
async fn every_designed_pair_as_duckdb() {
    let ctx = context(true).await;
    let sql = "SELECT z.z_zonekey, ST_Within(ST_GeomFromWKB(t.t_pickuploc), \
        ST_GeomFromWKB(z.z_boundary)) AS w, ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), \
        ST_GeomFromWKB(z.z_boundary)) AS i, COUNT(*) AS n, SUM(t.t_tripkey) AS keys FROM trip AS t \
        CROSS JOIN zone AS z WHERE t.t_tripkey <= 64 GROUP BY z.z_zonekey, w, i ORDER BY \
        z.z_zonekey, w, i";
    let (logical, _, got) = plan_and_rows(&ctx, sql).await;
    assert!(logical.contains("gqe_st_within") && logical.contains("gqe_st_intersects"));
    // DuckDB 1.5.6 (spatial_polygons_duckdb.py "PAIRS").
    assert_eq!(got, rows(PAIRS));
}

/// The spatial joins of the Flight cases: zones or points built, ST_Within and ST_Intersects.
#[tokio::test]
async fn spatial_joins_as_duckdb() {
    let ctx = context(true).await;
    for (predicate, expected) in [
        ("ST_Within", WITHIN_BY_ZONE),
        ("ST_Intersects", INTERSECTS_BY_ZONE),
    ] {
        let sql = format!(
            "SELECT z.z_zonekey, COUNT(*) AS n, SUM(t.t_tripkey) AS keys FROM trip AS t JOIN zone \
             AS z ON {predicate}(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) \
             GROUP BY z.z_zonekey ORDER BY z.z_zonekey"
        );
        let (logical, _, got) = plan_and_rows(&ctx, &sql).await;
        spatial_join_line(&logical, &format!("gqe_{}", predicate.to_lowercase()));
        assert_eq!(got, rows(expected), "{predicate}");
    }
    let (logical, _, got) = plan_and_rows(
        &ctx,
        "SELECT t.t_tripkey, z.z_zonekey FROM zone AS z JOIN (SELECT t_tripkey, t_pickuploc FROM \
         trip ORDER BY t_tripkey LIMIT 8) AS t ON ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), \
         ST_GeomFromWKB(z.z_boundary)) ORDER BY t.t_tripkey, z.z_zonekey",
    )
    .await;
    spatial_join_line(&logical, "gqe_st_intersects");
    assert_eq!(
        got,
        rows(&[
            &["1", "2"],
            &["1", "434037"],
            &["2", "2"],
            &["2", "434037"],
            &["3", "434037"],
            &["4", "434037"],
            &["5", "434037"],
            &["8", "434037"],
        ])
    );
}

/// Outside S2: GQE's reason at planning.
#[tokio::test]
async fn refuses_spatial_predicates_outside_s2() {
    let ctx = context(true).await;
    let within = "ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))";
    let cases: Vec<(String, &str)> = vec![
        (
            "SELECT count(*) AS c FROM trip AS t WHERE ST_Within(ST_GeomFromText('POINT (1 1)'), \
             ST_GeomFromWKB(t.t_pickuploc))"
                .to_string(),
            "GQE supports ST_Within and ST_Intersects only of two geometry columns",
        ),
        (
            "SELECT count(*) AS c FROM trip AS t WHERE ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), \
             ST_GeomFromText('POINT (1 1)'))"
                .to_string(),
            "GQE supports ST_Within and ST_Intersects only of two geometry columns",
        ),
        (
            "SELECT count(*) AS c FROM trip AS t WHERE ST_Within(ST_GeomFromWKB(t.t_pickuploc), \
             ST_GeomFromText('POLYGON ((0 0, 1 0, 1 1, 0 0))'))"
                .to_string(),
            // S2b folds a POLYGON literal (for ST_DWithin), never a constant of ST_Within.
            "GQE supports ST_Within and ST_Intersects only of two geometry columns",
        ),
        (
            format!(
                "SELECT count(*) AS c FROM zone AS z RIGHT JOIN trip AS t ON {within}"
            ),
            "in a join condition",
        ),
        (
            format!(
                "SELECT count(*) AS c FROM zone AS z JOIN trip AS t ON {within} AND z.z_zonekey = \
                 t.t_tripkey"
            ),
            "in a join condition",
        ),
        (
            format!(
                "SELECT count(*) AS c FROM zone AS z JOIN trip AS t ON {within} OR z.z_zonekey = \
                 t.t_tripkey"
            ),
            "in a join condition",
        ),
        (
            format!(
                "SELECT count(*) AS c FROM zone AS z JOIN trip AS t ON NOT {within}"
            ),
            "in a join condition",
        ),
        (
            format!(
                "SELECT count(*) AS c FROM zone AS z JOIN trip AS t ON {within} AND \
                 ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))"
            ),
            "in a join condition",
        ),
        (
            "SELECT count(*) AS c FROM trip AS t JOIN zone AS z ON ST_GeomFromWKB(t.t_pickuploc) = \
             ST_GeomFromWKB(z.z_boundary)"
                .to_string(),
            "in a join condition",
        ),
        (
            "SELECT count(*) AS c FROM trip AS t JOIN zone AS z ON ST_X(ST_GeomFromWKB(t.t_pickuploc)) \
             < z.z_zonekey"
                .to_string(),
            "in a join condition",
        ),
        (
            "SELECT gqe_st_within(t_pickuploc, t_pickuploc) AS w FROM trip".to_string(),
            "GQE plans gqe_st_within only for the spatial functions",
        ),
    ];
    for (sql, reason) in &cases {
        match plan(&ctx, sql).await {
            Ok(plan) => panic!("planned {sql}:\n{}", plan.display_indent()),
            Err(e) => assert!(e.to_string().contains(reason), "{sql}: {e}"),
        }
    }
    // Without the manifest no column is a loaded BLOB.
    let ctx = context(false).await;
    let e = plan(&ctx, Q04).await.unwrap_err().to_string();
    assert!(
        e.contains("GQE supports ST_GeomFromWKB only of a BLOB column"),
        "{e}"
    );
}

/// Codex review-spatial-r1 F2: a scalar subquery's geometry is admitted only with a proof that the
/// subquery returns at most one row (a LIMIT of at most 1, a keyless aggregate): DataFusion
/// decorrelates it into a keyless LEFT join without DuckDB's cardinality check. F4: a BLOB loaded
/// as its text (rule L3) only as the argument of ST_GeomFromWKB.
#[tokio::test]
async fn refuses_unproven_scalar_subqueries_and_raw_blobs() {
    let ctx = context(true).await;
    let q02_shape = |subquery: &str| {
        format!(
            "SELECT COUNT(*) AS n FROM trip AS t WHERE ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), \
             (SELECT ST_GeomFromWKB(z.z_boundary) FROM zone AS z WHERE {subquery}))"
        )
    };
    // DuckDB 1.5.6: "More than one row returned by a subquery used as an expression" for the
    // first two; 272 for the third (GQE refuses it: no proof).
    for subquery in [
        "z.z_zonekey < 5 LIMIT 2",
        "z.z_zonekey < 5",
        "z.z_zonekey = 2 LIMIT 2",
    ] {
        let sql = q02_shape(subquery);
        match plan(&ctx, &sql).await {
            Ok(plan) => panic!("planned {sql}:\n{}", plan.display_indent()),
            Err(e) => assert!(
                e.to_string()
                    .contains("GQE supports a scalar subquery of a geometry only when it returns at most one row"),
                "{sql}: {e}"
            ),
        }
    }
    // DuckDB 1.5.6: 272 (zone 2, the first by key).
    let (_, _, got) = plan_and_rows(
        &ctx,
        &q02_shape("z.z_zonekey < 5 ORDER BY z.z_zonekey LIMIT 1"),
    )
    .await;
    assert_eq!(got, rows(&[&["272"]]));

    // DuckDB 1.5.6 returns trip 1's 21-byte BLOB (OCTET_LENGTH 21); GQE holds its L3 text (75
    // bytes).
    for sql in [
        "SELECT t_pickuploc FROM trip WHERE t_tripkey = 1",
        "SELECT t_tripkey, octet_length(t_pickuploc) AS n FROM trip WHERE t_tripkey = 1",
        "SELECT octet_length(p) AS n FROM (SELECT t_pickuploc AS p FROM trip) AS x",
        "SELECT p FROM (SELECT t_pickuploc AS p, t_tripkey FROM trip) AS x WHERE t_tripkey = 1",
        "SELECT t_tripkey FROM trip ORDER BY t_pickuploc LIMIT 1",
        "SELECT DISTINCT t_pickuploc FROM trip",
        "SELECT count(*) AS n FROM trip WHERE t_pickuploc > 'a'",
        "SELECT count(*) AS n FROM trip AS t JOIN zone AS z ON t.t_pickuploc = z.z_boundary",
        "SELECT t_pickuploc FROM trip UNION SELECT z_boundary FROM zone",
        "SELECT min(t_pickuploc) AS m FROM trip",
        "SELECT t_tripkey FROM trip WHERE t_pickuploc IN (SELECT z_boundary FROM zone)",
        "SELECT t_pickuploc FROM trip WHERE t_tripkey IN (SELECT z_zonekey FROM zone)",
        "SELECT t_pickuploc FROM trip AS t WHERE NOT EXISTS (SELECT 1 FROM zone AS z WHERE \
         z.z_zonekey = t.t_tripkey)",
        "SELECT ST_X(ST_GeomFromWKB(t_pickuploc)) AS x, t_pickuploc FROM trip WHERE t_tripkey = 1",
    ] {
        match plan(&ctx, sql).await {
            Ok(plan) => panic!("planned {sql}:\n{}", plan.display_indent()),
            Err(e) => assert!(
                e.to_string().contains(
                    "GQE supports a BLOB column (loaded as its text by rule L3) only as the \
                     argument of ST_GeomFromWKB"
                ),
                "{sql}: {e}"
            ),
        }
    }
    // Through an alias into ST_GeomFromWKB: admitted (DuckDB 1.5.6: 31).
    let (_, _, got) = plan_and_rows(
        &ctx,
        "SELECT count(*) AS n FROM (SELECT t_pickuploc AS p FROM trip) AS x WHERE \
         ST_X(ST_GeomFromWKB(x.p)) > 0",
    )
    .await;
    assert_eq!(got, rows(&[&["31"]]));
}

/// Values the evaluation refuses (gqe-cli's test server as GQE): not a 2D POINT and a POLYGON or
/// MULTIPOLYGON of closed rings of at least 3 finite points. DuckDB returns a value for some of
/// them and fails on others (spatial_polygons_duckdb.py prints which).
#[tokio::test]
async fn fails_loudly_on_other_geometries() {
    let ctx = context(true).await;
    for k in 1..=12 {
        let sql = format!(
            "SELECT COUNT(*) AS n FROM trip AS t JOIN gqex_spatial_badzone AS b ON \
             ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.g)) WHERE b.k = {k}"
        );
        let plan = plan(&ctx, &sql).await.unwrap();
        let e = execute(&ctx, plan).await.unwrap_err().to_string();
        assert!(
            e.contains("only of a 2D POINT and a POLYGON or MULTIPOLYGON"),
            "{k}: {e}"
        );
    }
    for sql in [
        "SELECT COUNT(*) AS n FROM zone AS z JOIN zone AS y ON \
         ST_Intersects(ST_GeomFromWKB(z.z_boundary), ST_GeomFromWKB(y.z_boundary)) WHERE \
         z.z_zonekey = 2 AND y.z_zonekey = 2",
        // A predicate of one side is a value below the join (a polygon as the point).
        "SELECT COUNT(*) AS n FROM zone AS z JOIN zone AS y ON \
         ST_Within(ST_GeomFromWKB(z.z_boundary), ST_GeomFromWKB(z.z_boundary)) AND y.z_zonekey = \
         z.z_zonekey",
        "SELECT COUNT(*) AS n FROM gqex_spatial_points AS p JOIN zone AS z ON \
         ST_Within(ST_GeomFromWKB(p.g), ST_GeomFromWKB(z.z_boundary)) WHERE p.k = 42",
    ] {
        let plan = plan(&ctx, sql).await.unwrap();
        let e = execute(&ctx, plan).await.unwrap_err().to_string();
        assert!(
            e.contains("only of a 2D POINT and a POLYGON or MULTIPOLYGON"),
            "{sql}: {e}"
        );
    }
}

/// DuckDB 1.5.6 (spatial_polygons_duckdb.py, Flight case "ST_Within join").
const WITHIN_BY_ZONE: &[&[&str]] = &[
    &["2", "270", "158730"],
    &["3", "1", "21"],
    &["4", "3", "79"],
    &["5", "1", "33"],
    &["6", "2", "73"],
    &["7", "6", "335"],
    &["9", "1", "48"],
    &["13", "4", "99"],
    &["434037", "498", "298553"],
];

/// DuckDB 1.5.6 (spatial_polygons_duckdb.py, Flight case "ST_Intersects join").
const INTERSECTS_BY_ZONE: &[&[&str]] = &[
    &["2", "272", "158769"],
    &["3", "7", "172"],
    &["4", "9", "230"],
    &["5", "2", "65"],
    &["6", "4", "150"],
    &["7", "8", "416"],
    &["8", "1", "44"],
    &["9", "2", "94"],
    &["13", "8", "197"],
    &["434037", "504", "298598"],
];

/// DuckDB 1.5.6 (spatial_polygons_duckdb.py "PAIRS").
const PAIRS: &[&[&str]] = &[
    &["2", "false", "false", "50", "1685"],
    &["2", "false", "true", "2", "39"],
    &["2", "true", "true", "11", "338"],
    &["2", "NULL", "NULL", "1", "18"],
    &["3", "false", "false", "56", "1890"],
    &["3", "false", "true", "6", "151"],
    &["3", "true", "true", "1", "21"],
    &["3", "NULL", "NULL", "1", "18"],
    &["4", "false", "false", "54", "1832"],
    &["4", "false", "true", "6", "151"],
    &["4", "true", "true", "3", "79"],
    &["4", "NULL", "NULL", "1", "18"],
    &["5", "false", "false", "61", "1997"],
    &["5", "false", "true", "1", "32"],
    &["5", "true", "true", "1", "33"],
    &["5", "NULL", "NULL", "1", "18"],
    &["6", "false", "false", "59", "1912"],
    &["6", "false", "true", "2", "77"],
    &["6", "true", "true", "2", "73"],
    &["6", "NULL", "NULL", "1", "18"],
    &["7", "false", "false", "55", "1646"],
    &["7", "false", "true", "2", "81"],
    &["7", "true", "true", "6", "335"],
    &["7", "NULL", "NULL", "1", "18"],
    &["8", "false", "false", "62", "2018"],
    &["8", "false", "true", "1", "44"],
    &["8", "NULL", "NULL", "1", "18"],
    &["9", "false", "false", "61", "1968"],
    &["9", "false", "true", "1", "46"],
    &["9", "true", "true", "1", "48"],
    &["9", "NULL", "NULL", "1", "18"],
    &["10", "false", "false", "63", "2062"],
    &["10", "NULL", "NULL", "1", "18"],
    &["11", "false", "false", "63", "2062"],
    &["11", "NULL", "NULL", "1", "18"],
    &["12", "NULL", "NULL", "64", "2080"],
    &["13", "false", "false", "55", "1865"],
    &["13", "false", "true", "4", "98"],
    &["13", "true", "true", "4", "99"],
    &["13", "NULL", "NULL", "1", "18"],
    &["434037", "false", "false", "46", "1682"],
    &["434037", "false", "true", "6", "45"],
    &["434037", "true", "true", "11", "335"],
    &["434037", "NULL", "NULL", "1", "18"],
];
