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

//! Spatial S0/S1 (experiment/design/SPATIAL-DESIGN.md): DuckDB spatial's point functions
//! (SpatialBench q01) are sent to GQE as `gqe_st_*` functions over the L3 string of a BLOB column,
//! with a constant POINT as the L3 string literal of its WKB; everything outside S1 fails at
//! planning with GQE's reason. The plans are also executed by DataFusion (the test server's
//! evaluation of the lowered functions); the expected rows are DuckDB 1.5.6's (spatial 04270fe)
//! over the same values (`test/resource/gqex_tpch_sf0.01/spatial_points_duckdb.py`, which builds
//! the same 42 points).

use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, Int64Array, RecordBatch, StringArray};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::datasource::MemTable;
use datafusion::logical_expr::LogicalPlan;
use datafusion::prelude::SessionContext;
use datafusion_substrait::logical_plan::producer::to_substrait_plan;
use gqe_cli::validate::{gqe_plan, plan_sql};

/// SpatialBench q01 (benchmark SQL verbatim).
const Q01: &str = "SELECT
   t.t_tripkey, ST_X(ST_GeomFromWKB(t.t_pickuploc)) AS pickup_lon, ST_Y(ST_GeomFromWKB(t.t_pickuploc)) AS pickup_lat, t.t_pickuptime,
   ST_Distance(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POINT (-111.7610 34.8697)')) AS distance_to_center
FROM trip t
WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POINT (-111.7610 34.8697)'), 0.45) -- 50km radius around Sedona center
ORDER BY distance_to_center ASC, t.t_tripkey ASC;";

/// DuckDB 1.5.6: `CAST(ST_AsWKB(ST_GeomFromText('POINT (-111.7610 34.8697)')) AS VARCHAR)`.
const CENTER_L3: &str = "\\x01\\x01\\x00\\x00\\x00b\\x10X9\\xB4\\xF0[\\xC0e\\xAA`TRoA@";

const CENTER: (f64, f64) = (-111.7610, 34.8697);
const NAN: u64 = 0x7FF8_0000_0000_0000;

fn le(x: u64, y: u64) -> Vec<u8> {
    let mut b = vec![1u8, 1, 0, 0, 0];
    b.extend_from_slice(&x.to_le_bytes());
    b.extend_from_slice(&y.to_le_bytes());
    b
}

fn be(x: u64, y: u64) -> Vec<u8> {
    let mut b = vec![0u8, 0, 0, 0, 1];
    b.extend_from_slice(&x.to_be_bytes());
    b.extend_from_slice(&y.to_be_bytes());
    b
}

fn with_low_bytes(value: f64, low: &[u8]) -> u64 {
    let mut raw = value.to_le_bytes();
    raw[..low.len()].copy_from_slice(low);
    u64::from_le_bytes(raw)
}

/// DuckDB's VARCHAR of a BLOB (rule L3).
fn blob_text(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(
            |&b| match (0x20..=0x7E).contains(&b) && !matches!(b, b'"' | b'\'' | b'\\') {
                true => (b as char).to_string(),
                false => format!("\\x{b:02X}"),
            },
        )
        .collect()
}

/// The 42 points of `spatial_points_duckdb.py` (k, WKB or NULL).
fn points() -> Vec<(i64, Option<Vec<u8>>)> {
    let b = f64::to_bits;
    let mut rows = vec![
        (1, Some(le(b(CENTER.0), b(CENTER.1)))),
        (2, Some(le(b(-111.75), b(34.87)))),
        (3, Some(be(b(-111.9), b(34.6)))),
        (4, Some(le(b(-112.3), b(34.8697)))),
        (5, Some(le(NAN, NAN))),
        (6, None),
        (
            7,
            Some(le(
                with_low_bytes(-111.661, b"\"'\\"),
                with_low_bytes(34.9697, b"\\'\""),
            )),
        ),
        (8, Some(be(NAN, NAN))),
        (9, Some(le(0x7FF0_0000_0000_0001, 0xFFF8_0000_0000_0000))),
    ];
    let mut state: u64 = 2026;
    let mut next = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for k in 10..42 {
        let u = (next() >> 11) as f64 / 2f64.powi(53);
        let v = (next() >> 11) as f64 / 2f64.powi(53);
        let (x, y) = (CENTER.0 + (u * 1.2 - 0.6), CENTER.1 + (v * 1.2 - 0.6));
        rows.push((
            k,
            Some(if k % 3 != 0 {
                le(b(x), b(y))
            } else {
                be(b(x), b(y))
            }),
        ));
    }
    rows.push((42, Some(le(NAN, b(1.0)))));
    rows
}

/// The load manifest: `trip.t_pickuploc` is a DuckDB BLOB loaded as its text (rule L3);
/// `t_note` is a VARCHAR that holds the same text.
const MANIFEST: &str = r#"{"format": "gqe-x/load_manifest/3", "tables": [
 {"gqe_name": "trip", "columns": [
  {"name": "t_tripkey", "duckdb_type": "BIGINT", "gqe_type": "BIGINT", "rule": null},
  {"name": "t_pickuploc", "duckdb_type": "BLOB", "gqe_type": "VARCHAR", "rule": "L3"},
  {"name": "t_pickuptime", "duckdb_type": "BIGINT", "gqe_type": "BIGINT", "rule": null},
  {"name": "t_note", "duckdb_type": "VARCHAR", "gqe_type": "VARCHAR", "rule": null}]},
 {"gqe_name": "names", "columns": [
  {"name": "n_key", "duckdb_type": "BIGINT", "gqe_type": "BIGINT", "rule": null},
  {"name": "n_name", "duckdb_type": "VARCHAR", "gqe_type": "VARCHAR", "rule": null}]}]}"#;

/// `trip` (the 42 points in three partitions) and `names` (keys 1 to 4), with or without the
/// manifest.
fn context(manifest: bool) -> SessionContext {
    let ctx = SessionContext::new();
    gqe_cli::functions::register_gqe_functions(&ctx);
    let types = gqe_cli::l2::L2Types::from_manifest(MANIFEST).unwrap();
    let planning = |table: &str, schema: Schema| match manifest {
        true => types.planning_schema(table, &schema).unwrap(),
        false => Arc::new(schema),
    };
    let trip = planning(
        "trip",
        Schema::new(vec![
            Field::new("t_tripkey", DataType::Int64, true),
            Field::new("t_pickuploc", DataType::Utf8, true),
            Field::new("t_pickuptime", DataType::Int64, true),
            Field::new("t_note", DataType::Utf8, true),
        ]),
    );
    let points = points();
    let partitions = points
        .chunks(15)
        .map(|chunk| {
            let text: Vec<Option<String>> = chunk
                .iter()
                .map(|(_, w)| w.as_deref().map(blob_text))
                .collect();
            let columns: Vec<ArrayRef> = vec![
                Arc::new(Int64Array::from_iter_values(chunk.iter().map(|(k, _)| *k))),
                Arc::new(StringArray::from(text.clone())),
                Arc::new(Int64Array::from_iter_values(
                    chunk.iter().map(|(k, _)| k * 1000),
                )),
                Arc::new(StringArray::from(text)),
            ];
            vec![RecordBatch::try_new(trip.clone(), columns).unwrap()]
        })
        .collect();
    ctx.register_table(
        "trip",
        Arc::new(MemTable::try_new(trip, partitions).unwrap()),
    )
    .unwrap();
    let names = planning(
        "names",
        Schema::new(vec![
            Field::new("n_key", DataType::Int64, true),
            Field::new("n_name", DataType::Utf8, true),
        ]),
    );
    let batch = RecordBatch::try_new(
        names.clone(),
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3, 4])),
            Arc::new(StringArray::from(vec!["one", "two", "three", "four"])),
        ],
    )
    .unwrap();
    ctx.register_table(
        "names",
        Arc::new(MemTable::try_new(names, vec![vec![batch]]).unwrap()),
    )
    .unwrap();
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
    let batches = ctx
        .execute_logical_plan(plan)
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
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
    (logical, substrait, rows)
}

fn rows(expected: &[&[&str]]) -> Vec<Vec<String>> {
    expected
        .iter()
        .map(|r| r.iter().map(|v| v.to_string()).collect())
        .collect()
}

/// DuckDB 1.5.6 (spatial_points_duckdb.py "Q01").
const Q01_ROWS: &[&[&str]] = &[
    &["1", "-111.761", "34.8697", "1000", "0.0"],
    &["2", "-111.75", "34.87", "2000", "0.011004090148663014"],
    &[
        "25",
        "-111.7678008058048",
        "34.82206623103789",
        "25000",
        "0.048116804810073716",
    ],
    &[
        "40",
        "-111.75105666187838",
        "34.80703516045329",
        "40000",
        "0.06344881471245975",
    ],
    &[
        "30",
        "-111.84860943067922",
        "34.86391415852552",
        "30000",
        "0.08780027508786839",
    ],
    &[
        "26",
        "-111.87290993508759",
        "34.87922237155699",
        "26000",
        "0.11231433181646605",
    ],
    &[
        "22",
        "-111.8736622458444",
        "34.800803526857486",
        "22000",
        "0.13205872046246128",
    ],
    &[
        "7",
        "-111.6609998607569",
        "34.96969999473251",
        "7000",
        "0.14142145097240147",
    ],
    &[
        "37",
        "-111.7466728002058",
        "35.03895343219417",
        "37000",
        "0.16985874414774346",
    ],
    &[
        "19",
        "-111.61525877233329",
        "34.9705702624258",
        "19000",
        "0.17724366077140255",
    ],
    &[
        "11",
        "-111.56018605374054",
        "34.73142930304925",
        "11000",
        "0.2438135079267436",
    ],
    &[
        "20",
        "-111.59796044268502",
        "35.05186650260726",
        "20000",
        "0.24447194506041664",
    ],
    &["3", "-111.9", "34.6", "3000", "0.3034124091068177"],
    &[
        "28",
        "-111.44229537815835",
        "34.92028618629112",
        "28000",
        "0.3226942798171469",
    ],
    &[
        "16",
        "-111.97857718210211",
        "34.60653097326237",
        "16000",
        "0.3414641515672313",
    ],
    &[
        "14",
        "-111.95918524538482",
        "34.54577676901343",
        "14000",
        "0.37974155824853045",
    ],
    &[
        "36",
        "-111.68971929850929",
        "34.486471443191725",
        "36000",
        "0.3898013149777228",
    ],
    &[
        "32",
        "-112.03179559100589",
        "35.15630792758029",
        "32000",
        "0.3943023665413391",
    ],
    &[
        "18",
        "-112.08636037579592",
        "34.64308057041298",
        "18000",
        "0.3965044009899682",
    ],
    &[
        "31",
        "-112.13739987919398",
        "34.71643856261338",
        "31000",
        "0.4064061235353857",
    ],
    &[
        "10",
        "-111.33157493238653",
        "34.83565286072975",
        "10000",
        "0.43077267367756394",
    ],
    &[
        "12",
        "-111.41107428283905",
        "35.14138505977722",
        "12000",
        "0.4430132946501171",
    ],
    &[
        "17",
        "-111.58905958933623",
        "34.45819312472795",
        "17000",
        "0.4459836468026529",
    ],
];

/// DuckDB 1.5.6 (spatial_points_duckdb.py "ALL"): x, y, the distance to the q01 center and
/// ST_DWithin 0.45 of every point (NULL; POINT EMPTY of both orders and NaN payloads: NULL
/// coordinates, 0.0, false; one NaN coordinate: NaN, +infinity, false).
const ALL_ROWS: &[&[&str]] = &[
    &["1", "-111.761", "34.8697", "0.0", "true"],
    &["2", "-111.75", "34.87", "0.011004090148663014", "true"],
    &["3", "-111.9", "34.6", "0.3034124091068177", "true"],
    &["4", "-112.3", "34.8697", "0.5390000000000015", "false"],
    &["5", "NULL", "NULL", "0.0", "false"],
    &["6", "NULL", "NULL", "NULL", "NULL"],
    &[
        "7",
        "-111.6609998607569",
        "34.96969999473251",
        "0.14142145097240147",
        "true",
    ],
    &["8", "NULL", "NULL", "0.0", "false"],
    &["9", "NULL", "NULL", "0.0", "false"],
    &[
        "10",
        "-111.33157493238653",
        "34.83565286072975",
        "0.43077267367756394",
        "true",
    ],
    &[
        "11",
        "-111.56018605374054",
        "34.73142930304925",
        "0.2438135079267436",
        "true",
    ],
    &[
        "12",
        "-111.41107428283905",
        "35.14138505977722",
        "0.4430132946501171",
        "true",
    ],
    &[
        "13",
        "-111.21738810794909",
        "35.235155977634534",
        "0.6550358469335675",
        "false",
    ],
    &[
        "14",
        "-111.95918524538482",
        "34.54577676901343",
        "0.37974155824853045",
        "true",
    ],
    &[
        "15",
        "-111.95883338270102",
        "35.3519419312417",
        "0.5212440192065982",
        "false",
    ],
    &[
        "16",
        "-111.97857718210211",
        "34.60653097326237",
        "0.3414641515672313",
        "true",
    ],
    &[
        "17",
        "-111.58905958933623",
        "34.45819312472795",
        "0.4459836468026529",
        "true",
    ],
    &[
        "18",
        "-112.08636037579592",
        "34.64308057041298",
        "0.3965044009899682",
        "true",
    ],
    &[
        "19",
        "-111.61525877233329",
        "34.9705702624258",
        "0.17724366077140255",
        "true",
    ],
    &[
        "20",
        "-111.59796044268502",
        "35.05186650260726",
        "0.24447194506041664",
        "true",
    ],
    &[
        "21",
        "-111.53705531426245",
        "34.4521442060309",
        "0.4738185975109627",
        "false",
    ],
    &[
        "22",
        "-111.8736622458444",
        "34.800803526857486",
        "0.13205872046246128",
        "true",
    ],
    &[
        "23",
        "-111.5787437159147",
        "35.433158248837955",
        "0.5922014448412922",
        "false",
    ],
    &[
        "24",
        "-111.27816349356367",
        "35.17252124896956",
        "0.5699401729788147",
        "false",
    ],
    &[
        "25",
        "-111.7678008058048",
        "34.82206623103789",
        "0.048116804810073716",
        "true",
    ],
    &[
        "26",
        "-111.87290993508759",
        "34.87922237155699",
        "0.11231433181646605",
        "true",
    ],
    &[
        "27",
        "-111.53380186483368",
        "34.42023236480131",
        "0.5036269926385588",
        "false",
    ],
    &[
        "28",
        "-111.44229537815835",
        "34.92028618629112",
        "0.3226942798171469",
        "true",
    ],
    &[
        "29",
        "-111.26819504832986",
        "35.2648166778995",
        "0.631643815409401",
        "false",
    ],
    &[
        "30",
        "-111.84860943067922",
        "34.86391415852552",
        "0.08780027508786839",
        "true",
    ],
    &[
        "31",
        "-112.13739987919398",
        "34.71643856261338",
        "0.4064061235353857",
        "true",
    ],
    &[
        "32",
        "-112.03179559100589",
        "35.15630792758029",
        "0.3943023665413391",
        "true",
    ],
    &[
        "33",
        "-111.24948853800187",
        "35.05823119802646",
        "0.5451495101206203",
        "false",
    ],
    &[
        "34",
        "-111.20833826891895",
        "34.78732341429068",
        "0.5587672958169816",
        "false",
    ],
    &[
        "35",
        "-111.41947712842497",
        "34.46120977207585",
        "0.5324491882972286",
        "false",
    ],
    &[
        "36",
        "-111.68971929850929",
        "34.486471443191725",
        "0.3898013149777228",
        "true",
    ],
    &[
        "37",
        "-111.7466728002058",
        "35.03895343219417",
        "0.16985874414774346",
        "true",
    ],
    &[
        "38",
        "-112.21859149148635",
        "35.13121830503902",
        "0.5270500896036237",
        "false",
    ],
    &[
        "39",
        "-112.11363054480455",
        "35.447316269144686",
        "0.6767487388313195",
        "false",
    ],
    &[
        "40",
        "-111.75105666187838",
        "34.80703516045329",
        "0.06344881471245975",
        "true",
    ],
    &[
        "41",
        "-112.28411512873261",
        "34.453610573603136",
        "0.6684159249062",
        "false",
    ],
    &["42", "NaN", "1.0", "inf", "false"],
];

const ALL: &str = "SELECT t_tripkey, ST_X(ST_GeomFromWKB(t_pickuploc)) AS x, \
    ST_Y(ST_GeomFromWKB(t_pickuploc)) AS y, ST_Distance(ST_GeomFromWKB(t_pickuploc), \
    ST_GeomFromText('POINT (-111.7610 34.8697)')) AS d, ST_DWithin(ST_GeomFromText('POINT \
    (-111.7610 34.8697)'), ST_GeomFromWKB(t_pickuploc), 0.45) AS w FROM trip ORDER BY t_tripkey";

#[tokio::test]
async fn spatialbench_q01_goes_to_gqe() {
    let ctx = context(true);
    let (logical, substrait, got) = plan_and_rows(&ctx, Q01).await;
    for name in ["gqe_st_dwithin", "gqe_st_x", "gqe_st_y", "gqe_st_distance"] {
        assert!(
            substrait.contains(&format!("\"{name}\"")),
            "{name}: {substrait}"
        );
    }
    // The constant is the L3 text of DuckDB's WKB; nothing of the written functions is left.
    assert!(logical.contains(CENTER_L3), "{logical}");
    assert!(
        !logical.contains("st_geomfromtext") && !logical.contains(" st_"),
        "{logical}"
    );
    assert!(!logical.contains("Binary"), "{logical}");
    assert!(logical.contains("Float64(0.45)"), "{logical}");
    assert_eq!(got, rows(Q01_ROWS));
}

#[tokio::test]
async fn every_point_as_duckdb() {
    let ctx = context(true);
    let (_, substrait, got) = plan_and_rows(&ctx, ALL).await;
    assert!(substrait.contains("\"gqe_st_dwithin\""), "{substrait}");
    assert_eq!(got, rows(ALL_ROWS));
}

/// A projected geometry (a CTE column, `gqe_st_geomfromwkb` alone) and a geometry string through a
/// join; the POINT EMPTY constant; empty input; COUNT(*) under the q01 filter.
#[tokio::test]
async fn carried_geometries_and_constants() {
    let ctx = context(true);
    let (logical, _, got) = plan_and_rows(
        &ctx,
        "WITH p AS (SELECT t_tripkey AS k, ST_GeomFromWKB(t_pickuploc) AS geom FROM trip WHERE \
         t_tripkey > 1) SELECT k, ST_X(geom) AS x, ST_Distance(geom, ST_GeomFromText('POINT \
         (-111.7610 34.8697)')) AS d FROM p WHERE k <= 12 ORDER BY k",
    )
    .await;
    assert!(logical.contains("gqe_st_geomfromwkb"), "{logical}");
    // DuckDB 1.5.6 (spatial_points_duckdb.py, Flight case "a projected geometry").
    assert_eq!(
        got,
        rows(&[
            &["2", "-111.75", "0.011004090148663014"],
            &["3", "-111.9", "0.3034124091068177"],
            &["4", "-112.3", "0.5390000000000015"],
            &["5", "NULL", "0.0"],
            &["6", "NULL", "NULL"],
            &["7", "-111.6609998607569", "0.14142145097240147"],
            &["8", "NULL", "0.0"],
            &["9", "NULL", "0.0"],
            &["10", "-111.33157493238653", "0.43077267367756394"],
            &["11", "-111.56018605374054", "0.2438135079267436"],
            &["12", "-111.41107428283905", "0.4430132946501171"],
        ])
    );
    let (_, _, got) = plan_and_rows(
        &ctx,
        "SELECT n_name, ST_Y(ST_GeomFromWKB(t_pickuploc)) AS y FROM trip JOIN names ON n_key = \
         t_tripkey ORDER BY n_name",
    )
    .await;
    assert_eq!(
        got,
        rows(&[
            &["four", "34.8697"],
            &["one", "34.8697"],
            &["three", "34.6"],
            &["two", "34.87"],
        ])
    );
    // DuckDB 1.5.6: ST_Distance to POINT EMPTY is 0.0, ST_DWithin false (NULL for NULL).
    let (logical, _, got) = plan_and_rows(
        &ctx,
        "SELECT t_tripkey, ST_Distance(ST_GeomFromWKB(t_pickuploc), ST_GeomFromText('POINT \
         EMPTY')) AS d, ST_DWithin(ST_GeomFromWKB(t_pickuploc), ST_GeomFromText('POINT EMPTY'), \
         1.5) AS w FROM trip WHERE t_tripkey IN (1, 5, 6, 42) ORDER BY t_tripkey",
    )
    .await;
    assert!(
        logical.contains("\\x01\\x01\\x00\\x00\\x00\\x00\\x00\\x00\\x00\\x00\\x00\\xF8\\x7F\\x00\\x00\\x00\\x00\\x00\\x00\\xF8\\x7F"),
        "{logical}"
    );
    assert_eq!(
        got,
        rows(&[
            &["1", "0.0", "false"],
            &["5", "0.0", "false"],
            &["6", "NULL", "NULL"],
            &["42", "0.0", "false"],
        ])
    );
    let (_, _, got) = plan_and_rows(
        &ctx,
        "SELECT t_tripkey, ST_X(ST_GeomFromWKB(t_pickuploc)) AS x FROM trip WHERE t_tripkey < 0",
    )
    .await;
    assert!(got.is_empty());
    let (_, _, got) = plan_and_rows(
        &ctx,
        "SELECT count(*) AS c FROM trip WHERE ST_DWithin(ST_GeomFromWKB(t_pickuploc), \
         ST_GeomFromText('POINT (-111.7610 34.8697)'), 0.45)",
    )
    .await;
    assert_eq!(got, rows(&[&["23"]]));
}

/// Outside S1: GQE's reason at planning.
#[tokio::test]
async fn refuses_spatial_outside_s1() {
    let ctx = context(true);
    let cases: &[(&str, &str)] = &[
        (
            "SELECT ST_GeomFromWKB(t_pickuploc) AS g FROM trip",
            "GQE does not output geometry values",
        ),
        (
            "SELECT ST_X(ST_GeomFromWKB(t_note)) AS x FROM trip",
            "GQE supports ST_GeomFromWKB only of a BLOB column",
        ),
        (
            "SELECT ST_X(ST_GeomFromWKB(CAST(t_tripkey AS VARCHAR))) AS x FROM trip",
            "GQE supports ST_GeomFromWKB only of a BLOB column",
        ),
        (
            "SELECT ST_Distance(ST_GeomFromWKB(t_pickuploc), ST_GeomFromText('LINESTRING (0 0, 1 \
             1)')) AS d FROM trip",
            "GQE does not support the constant expression",
        ),
        (
            "SELECT ST_Distance(ST_GeomFromWKB(t_pickuploc), ST_GeomFromText('POINT (1 2)x')) AS \
             d FROM trip",
            "GQE does not support the constant expression",
        ),
        (
            "SELECT ST_Distance(ST_GeomFromWKB(t_pickuploc), ST_GeomFromText('SRID=4326;POINT (1 \
             2)')) AS d FROM trip",
            "GQE does not support the constant expression",
        ),
        (
            "SELECT ST_Distance(ST_GeomFromWKB(t_pickuploc), ST_GeomFromText(t_note)) AS d FROM \
             trip",
            "GQE supports ST_GeomFromText only of a literal",
        ),
        (
            "SELECT ST_Distance(ST_GeomFromWKB(t_pickuploc), ST_GeomFromWKB(t_pickuploc)) AS d \
             FROM trip",
            "only between a geometry and a constant POINT",
        ),
        (
            "SELECT ST_DWithin(ST_GeomFromWKB(t_pickuploc), ST_GeomFromText('POINT (0 0)'), \
             CAST(t_tripkey AS DOUBLE)) AS w FROM trip",
            "GQE supports ST_DWithin only with a constant non-NULL distance",
        ),
        (
            "SELECT ST_DWithin(ST_GeomFromWKB(t_pickuploc), ST_GeomFromText('POINT (0 0)'), NULL) \
             AS w FROM trip",
            "GQE supports ST_DWithin only with a constant non-NULL distance",
        ),
        (
            "SELECT gqe_st_x(t_pickuploc) AS x FROM trip",
            "GQE plans gqe_st_x only for the spatial functions",
        ),
        (
            "SELECT a.t_tripkey FROM trip a JOIN trip b ON ST_DWithin(ST_GeomFromWKB(a.t_pickuploc), \
             ST_GeomFromText('POINT (0 0)'), 0.1) AND a.t_tripkey = b.t_tripkey",
            "in a join condition",
        ),
        (
            "SELECT t_tripkey FROM trip ORDER BY ST_GeomFromWKB(t_pickuploc)",
            "GQE supports a geometry only as the argument of ST_X, ST_Y, ST_Distance or ST_DWithin",
        ),
        (
            "SELECT t_tripkey FROM trip WHERE ST_GeomFromWKB(t_pickuploc) = \
             ST_GeomFromText('POINT (0 0)')",
            "GQE supports a geometry only as the argument of ST_X, ST_Y, ST_Distance or ST_DWithin",
        ),
        (
            "SELECT count(*) AS c FROM trip GROUP BY ST_GeomFromWKB(t_pickuploc)",
            "GQE passes a geometry only through projections, filters, sorts, limits and joins",
        ),
        (
            "SELECT ST_X(ST_GeomFromText('POINT (1 2)')) AS x FROM trip",
            "GQE does not support the constant expression",
        ),
        (
            "WITH c AS (SELECT X'0101000000000000000000F03F0000000000000040' AS g FROM trip) \
             SELECT ST_X(g) AS x FROM c",
            "GQE supports the geometry argument of st_x only as ST_GeomFromWKB",
        ),
    ];
    for (sql, reason) in cases {
        match plan(&ctx, sql).await {
            Ok(plan) => panic!("planned {sql}:\n{}", plan.display_indent()),
            Err(e) => assert!(e.to_string().contains(reason), "{sql}: {e}"),
        }
    }
    // Without the manifest no column is a loaded BLOB.
    let ctx = context(false);
    let e = plan(&ctx, Q01).await.unwrap_err().to_string();
    assert!(
        e.contains("GQE supports ST_GeomFromWKB only of a BLOB column"),
        "{e}"
    );
}
