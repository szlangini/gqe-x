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

//! F47 (SNB bi-9): the packaged bi-9 reads `Post_View`, a view of the SNB schema (harness
//! `snb_benchmark/schema.py` POST_VIEW_DDL) that the load manifest does not hold, so planning
//! fails with "table 'datafusion.public.post_view' not found". Jan's decision Q2 (TOOLS-NEXT-765)
//! loads the view's rows as a table `post_view`; the SQL is not changed. This test plans and runs
//! bi-9 as packaged (test/resource/gqex_tpch_sf0.01/snb/bi-9.sql, byte for byte the batch's
//! sql/bi-9.sql; snb_post_view_duckdb.py checks its SHA-256) through the batch client's entry
//! point against the DataFusion test server, with message, person and post_view loaded as the
//! loader would (creationdate as rule-L2 BIGINT microseconds), and checks DuckDB 1.5.6's rows over
//! the same data (oracle/snb_post_view_duckdb.py, post_view as the view). The data puts posts and
//! comments on both DATE bounds, one microsecond outside them, a comment of a root outside
//! post_view, a post without a person and a tie on messageCount. Without post_view loaded the
//! error is the one of the official verdict.

use std::path::Path;
use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, Int32Array, Int64Array, StringArray};
use datafusion::arrow::datatypes::{Field, Schema};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::parquet::arrow::ArrowWriter;
use datafusion_common_runtime::SpawnedTask;
use gqe_cli::{client, l2::L2Types, server};

/// bi-9 as packaged in the official SNB batches (gqe-20261219T085449125374 job/sql/bi-9.sql,
/// SHA-256 02dc687d2b76c76cc6eb4320b674f1c9492c0c8ea4fd14e969ae073f03c02008).
const BI9: &str = include_str!("../../../test/resource/gqex_tpch_sf0.01/snb/bi-9.sql");

const LO: i64 = 1_346_198_400_000_000;
const HI: i64 = 1_353_715_200_000_000;
const S: i64 = 1_000_000;

/// (creationdate, messageid, rootpostid, creatorpersonid, parentmessageid), as in the oracle.
const MESSAGE: [(i64, i64, i64, i64, Option<i64>); 18] = [
    (LO, 10, 10, 1, None),
    (HI, 11, 11, 1, None),
    (LO + 5 * S, 12, 12, 2, None),
    (LO - 1, 13, 13, 2, None),
    (HI + 1, 14, 14, 3, None),
    (LO + 7 * S, 15, 15, 3, None),
    (LO + 9 * S, 16, 16, 4, None),
    (LO + 9 * S, 17, 17, 9, None),
    (LO + S, 20, 10, 2, Some(10)),
    (LO + 2 * S, 21, 10, 3, Some(20)),
    (HI + 1, 22, 10, 3, Some(10)),
    (LO + 3 * S, 23, 12, 1, Some(12)),
    (LO - 1, 24, 15, 1, Some(15)),
    (LO + 4 * S, 25, 13, 4, Some(13)),
    (LO + 4 * S, 26, 16, 4, Some(16)),
    (LO + 4 * S, 27, 16, 4, Some(16)),
    (LO + 4 * S, 28, 15, 2, Some(15)),
    (LO + 6 * S, 29, 99, 5, Some(98)),
];

const PERSON: [(i64, &str, Option<&str>); 5] = [
    (1, "Ada", Some("Lovelace")),
    (2, "Bob", Some("Builder")),
    (3, "Cy", None),
    (4, "Dee", Some("Dee")),
    (5, "Eve", Some("E")),
];

/// DuckDB 1.5.6 (oracle/snb_post_view_duckdb.py).
const EXPECTED: [&str; 4] = [
    "1|Ada|Lovelace|2|4",
    "4|Dee|Dee|1|3",
    "2|Bob|Builder|1|2",
    "3|Cy|NULL|1|2",
];

fn write(path: &Path, columns: Vec<(&str, ArrayRef)>) {
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    let schema = Arc::new(Schema::new(
        columns
            .iter()
            .map(|(n, a)| Field::new(*n, a.data_type().clone(), true))
            .collect::<Vec<_>>(),
    ));
    let batch =
        RecordBatch::try_new(schema.clone(), columns.into_iter().map(|c| c.1).collect()).unwrap();
    let mut writer =
        ArrowWriter::try_new(std::fs::File::create(path).unwrap(), schema, None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

fn strings(n: usize, v: &str) -> ArrayRef {
    Arc::new(StringArray::from(vec![v; n]))
}

fn longs(v: Vec<i64>) -> ArrayRef {
    Arc::new(Int64Array::from(v))
}

/// The tables under `root`: message and person as exported, post_view as the rows of the view
/// (the posts of message, `messageid AS id`).
fn write_tables(root: &Path) {
    let n = MESSAGE.len();
    write(
        &root.join("message/part.parquet"),
        vec![
            ("creationdate", longs(MESSAGE.iter().map(|m| m.0).collect())),
            ("messageid", longs(MESSAGE.iter().map(|m| m.1).collect())),
            ("rootpostid", longs(MESSAGE.iter().map(|m| m.2).collect())),
            ("rootpostlanguage", strings(n, "en")),
            ("content", strings(n, "c")),
            (
                "imagefile",
                Arc::new(StringArray::from(vec![None::<&str>; n])),
            ),
            ("locationip", strings(n, "ip")),
            ("browserused", strings(n, "b")),
            ("length", Arc::new(Int32Array::from(vec![1; n]))),
            (
                "creatorpersonid",
                longs(MESSAGE.iter().map(|m| m.3).collect()),
            ),
            ("containerforumid", longs(vec![7; n])),
            ("locationcountryid", longs(vec![8; n])),
            (
                "parentmessageid",
                Arc::new(Int64Array::from(
                    MESSAGE.iter().map(|m| m.4).collect::<Vec<_>>(),
                )),
            ),
        ],
    );
    let posts: Vec<_> = MESSAGE.iter().filter(|m| m.4.is_none()).collect();
    let p = posts.len();
    write(
        &root.join("post_view/part.parquet"),
        vec![
            ("creationdate", longs(posts.iter().map(|m| m.0).collect())),
            ("id", longs(posts.iter().map(|m| m.1).collect())),
            (
                "imagefile",
                Arc::new(StringArray::from(vec![None::<&str>; p])),
            ),
            ("locationip", strings(p, "ip")),
            ("browserused", strings(p, "b")),
            ("rootpostlanguage", strings(p, "en")),
            ("content", strings(p, "c")),
            ("length", Arc::new(Int32Array::from(vec![1; p]))),
            (
                "creatorpersonid",
                longs(posts.iter().map(|m| m.3).collect()),
            ),
            ("containerforumid", longs(vec![7; p])),
            ("locationcountryid", longs(vec![8; p])),
        ],
    );
    write(
        &root.join("person/part.parquet"),
        vec![
            ("creationdate", longs(vec![LO; PERSON.len()])),
            ("id", longs(PERSON.iter().map(|p| p.0).collect())),
            (
                "firstname",
                Arc::new(StringArray::from(
                    PERSON.iter().map(|p| p.1).collect::<Vec<_>>(),
                )),
            ),
            (
                "lastname",
                Arc::new(StringArray::from(
                    PERSON.iter().map(|p| p.2).collect::<Vec<_>>(),
                )),
            ),
        ],
    );
}

const MESSAGE_DDL: &str = "creationdate BIGINT, messageid BIGINT, rootpostid BIGINT, \
    rootpostlanguage VARCHAR, content VARCHAR, imagefile VARCHAR, locationip VARCHAR, \
    browserused VARCHAR, length INTEGER, creatorpersonid BIGINT, containerforumid BIGINT, \
    locationcountryid BIGINT, parentmessageid BIGINT";
const POST_VIEW_DDL: &str =
    "creationdate BIGINT, id BIGINT, imagefile VARCHAR, locationip VARCHAR, \
    browserused VARCHAR, rootpostlanguage VARCHAR, content VARCHAR, length INTEGER, \
    creatorpersonid BIGINT, containerforumid BIGINT, locationcountryid BIGINT";
const PERSON_DDL: &str = "creationdate BIGINT, id BIGINT, firstname VARCHAR, lastname VARCHAR";

/// The load manifest's columns of a table: creationdate is a rule-L2 TIMESTAMP.
fn manifest_table(name: &str, ddl: &str) -> serde_json::Value {
    let columns: Vec<_> = ddl
        .split(", ")
        .map(|c| {
            let (column, t) = c.trim().split_once(' ').unwrap();
            if column == "creationdate" {
                serde_json::json!({"name": column, "duckdb_type": "TIMESTAMP",
                    "gqe_type": "BIGINT", "parquet_type": "int64",
                    "export_expr": "epoch_us(\"creationdate\")", "rule": "L2"})
            } else {
                serde_json::json!({"name": column, "duckdb_type": t, "gqe_type": t, "rule": null})
            }
        })
        .collect();
    serde_json::json!({"gqe_name": name, "duckdb_ident": name, "columns": columns})
}

async fn serve() -> (String, SpawnedTask<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let task = SpawnedTask::spawn(async move {
        server::serve_listener(listener)
            .await
            .expect("the test server failed");
    });
    (format!("http://{addr}"), task)
}

async fn rows(url: &str, sql: &str, types: &L2Types) -> Result<Vec<String>, String> {
    let result = client::execute_with_l2(url, sql, Some(types))
        .await
        .map_err(|e| e.to_string())?;
    let client::ExecuteResult::Query(batches) = result else {
        panic!("not a query result")
    };
    let mut rows = vec![];
    for batch in &batches {
        for row in 0..batch.num_rows() {
            let cells: Vec<String> = batch
                .columns()
                .iter()
                .map(|c| match c.is_null(row) {
                    true => "NULL".to_string(),
                    false => arrow::util::display::array_value_to_string(c, row).unwrap(),
                })
                .collect();
            rows.push(cells.join("|"));
        }
    }
    Ok(rows)
}

/// The server with `tables` loaded, and the manifest's types.
async fn loaded(dir: &Path, tables: &[(&str, &str)]) -> (String, SpawnedTask<()>, L2Types) {
    write_tables(dir);
    let manifest = serde_json::json!({"format": "gqe-x/load_manifest/3", "tables":
        tables.iter().map(|(t, ddl)| manifest_table(t, ddl)).collect::<Vec<_>>()});
    let types = L2Types::from_manifest(&manifest.to_string()).unwrap();
    let (url, server) = serve().await;
    for (table, columns) in tables {
        client::execute_with_l2(
            &url,
            &format!("CREATE TABLE {table} ({columns})"),
            Some(&types),
        )
        .await
        .expect("CREATE");
        let copy = format!(
            "COPY {table} FROM '{}' (FORMAT 'parquet')",
            dir.join(table).to_string_lossy()
        );
        client::execute_with_l2(&url, &copy, Some(&types))
            .await
            .expect("COPY");
    }
    (url, server, types)
}

/// bi-9 as packaged, with post_view loaded as a table: DuckDB's rows.
#[tokio::test]
async fn bi9_reads_the_loaded_post_view() {
    let dir = tempfile::tempdir().unwrap();
    let (url, _server, types) = loaded(
        dir.path(),
        &[
            ("message", MESSAGE_DDL),
            ("person", PERSON_DDL),
            ("post_view", POST_VIEW_DDL),
        ],
    )
    .await;
    assert_eq!(rows(&url, BI9, &types).await.unwrap(), EXPECTED);
}

/// Without post_view the planning error is the official verdict's.
#[tokio::test]
async fn bi9_without_post_view_is_the_verdict_error() {
    let dir = tempfile::tempdir().unwrap();
    let (url, _server, types) = loaded(
        dir.path(),
        &[("message", MESSAGE_DDL), ("person", PERSON_DDL)],
    )
    .await;
    let error = rows(&url, BI9, &types).await.unwrap_err();
    assert!(
        error.contains("table 'datafusion.public.post_view' not found"),
        "{error}"
    );
}
