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

//! F44 (design `F44-LATERAL-TOP1.md`, TSBS lastpoint): a correlated top-1 LATERAL subquery
//! `JOIN LATERAL (SELECT ... FROM c WHERE c.k = t.id ORDER BY o LIMIT 1) ON true`, which
//! DataFusion leaves correlated ("Unsupported plan type: <subquery>"), is planned as the
//! ROW_NUMBER() OVER (PARTITION BY c.k ORDER BY o) = 1 row per key, joined on the key (INNER, or
//! LEFT with NULL padding for keys without rows). F44a: a rule-L2 TIMESTAMP WITH TIME ZONE column
//! (TSBS cpu.time) is a key of the guard's grammar, as TIMESTAMP is.
//!
//! The queries run through the batch client's entry point (`client::execute_with_l2` with the load
//! manifest's types) against the DataFusion test server. The expected rows come from DuckDB 1.5.6
//! over the same rows and SQL (oracle/lateral_top1_duckdb.py); GQE returns the L2 column as
//! BIGINT microseconds, DuckDB's epoch_us(time).

use std::path::Path;
use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, Float64Array, Int32Array, Int64Array, StringArray};
use datafusion::arrow::datatypes::{Field, Schema};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::parquet::arrow::ArrowWriter;
use datafusion_common_runtime::SpawnedTask;
use gqe_cli::{client, l2::L2Types, server};

/// 2016-01-03 13:25:00 UTC.
const TSBS: i64 = 1_451_827_500_000_000;
const S: i64 = 1_000_000;

fn write(path: &Path, columns: Vec<(&str, ArrayRef)>) {
    let schema = Arc::new(Schema::new(
        columns
            .iter()
            .map(|(n, a)| Field::new(*n, a.data_type().clone(), true))
            .collect::<Vec<_>>(),
    ));
    let batch =
        RecordBatch::try_new(schema.clone(), columns.into_iter().map(|c| c.1).collect()).unwrap();
    let mut writer = ArrowWriter::try_new(std::fs::File::create(path).unwrap(), schema, None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
}

/// Writes tags and cpu (the rows of oracle/lateral_top1_duckdb.py) under `root` and returns the
/// load manifest's text.
fn write_tables(root: &Path) -> String {
    let tags = root.join("tags");
    let cpu = root.join("cpu");
    std::fs::create_dir_all(&tags).unwrap();
    std::fs::create_dir_all(&cpu).unwrap();
    write(
        &tags.join("part.parquet"),
        vec![
            (
                "id",
                Arc::new(Int32Array::from(vec![Some(1), Some(2), Some(3), Some(4), None, Some(2)])),
            ),
            ("hostname", Arc::new(StringArray::from(vec!["h1", "h2", "h3", "h4", "hn", "h2b"]))),
        ],
    );
    write(
        &cpu.join("part.parquet"),
        vec![
            (
                "time",
                Arc::new(Int64Array::from(vec![
                    TSBS,
                    TSBS + 10 * S,
                    TSBS + 20 * S,
                    TSBS,
                    TSBS + 10 * S,
                    TSBS + 5 * S,
                    TSBS,
                    TSBS + 30 * S,
                    TSBS + 40 * S,
                ])),
            ),
            (
                "tags_id",
                Arc::new(Int32Array::from(vec![
                    Some(1),
                    Some(1),
                    Some(1),
                    Some(2),
                    Some(2),
                    Some(3),
                    None,
                    None,
                    Some(5),
                ])),
            ),
            (
                "usage_user",
                Arc::new(Float64Array::from(vec![1.5, 2.5, 0.5, 3.0, -1.0, 7.0, 9.0, 4.0, 6.0])),
            ),
        ],
    );
    serde_json::json!({"format": "gqe-x/load_manifest/3", "tables": [
        {"gqe_name": "tags", "duckdb_ident": "tags", "columns": [
            {"name": "id", "duckdb_type": "INTEGER", "gqe_type": "INTEGER", "rule": null},
            {"name": "hostname", "duckdb_type": "VARCHAR", "gqe_type": "VARCHAR", "rule": null}]},
        {"gqe_name": "cpu", "duckdb_ident": "cpu", "columns": [
            {"name": "time", "duckdb_type": "TIMESTAMP WITH TIME ZONE", "gqe_type": "BIGINT",
             "parquet_type": "int64", "export_expr": "epoch_us(\"time\")", "rule": "L2"},
            {"name": "tags_id", "duckdb_type": "INTEGER", "gqe_type": "INTEGER", "rule": null},
            {"name": "usage_user", "duckdb_type": "DOUBLE", "gqe_type": "DOUBLE", "rule": null}]}]})
    .to_string()
}

/// The test server on a listener bound here; the task is kept for the test's duration.
async fn serve() -> (String, SpawnedTask<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let task = SpawnedTask::spawn(async move {
        server::serve_listener(listener).await.expect("the test server failed");
    });
    (format!("http://{addr}"), task)
}

async fn rows(url: &str, sql: &str, types: &L2Types) -> Result<Vec<String>, String> {
    let result = client::execute_with_l2(url, sql, Some(types)).await.map_err(|e| e.to_string())?;
    let client::ExecuteResult::Query(batches) = result else { panic!("not a query result") };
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

/// The server with tags and cpu loaded, and the manifest's types.
async fn loaded(dir: &Path) -> (String, SpawnedTask<()>, L2Types) {
    let manifest = write_tables(dir);
    let types = L2Types::from_manifest(&manifest).unwrap();
    let (url, server) = serve().await;
    for (table, columns) in [
        ("tags", "id INTEGER, hostname VARCHAR"),
        ("cpu", "time BIGINT, tags_id INTEGER, usage_user DOUBLE"),
    ] {
        client::execute_with_l2(&url, &format!("CREATE TABLE {table} ({columns})"), Some(&types))
            .await
            .expect("CREATE");
        let copy = format!(
            "COPY {table} FROM '{}' (FORMAT 'parquet')",
            dir.join(table).to_string_lossy()
        );
        client::execute_with_l2(&url, &copy, Some(&types)).await.expect("COPY");
    }
    (url, server, types)
}

/// TSBS lastpoint as written (DISTINCT ON over an INNER JOIN LATERAL), a LEFT JOIN LATERAL (NULL
/// padding for a tag without rows and a NULL id), a comma LATERAL with an uncorrelated predicate,
/// a projection above the LIMIT and OFFSET 0, and two sort keys: DuckDB's rows. A duplicate outer
/// id (h2, h2b) gets its key's row twice; cpu rows with a NULL tags_id or a key without a tag
/// match nothing. A DOUBLE order key (F27e review).
#[tokio::test]
async fn lateral_top_one_returns_duckdb_rows() {
    let dir = tempfile::tempdir().unwrap();
    let (url, _server, types) = loaded(dir.path()).await;
    let cases: [(&str, &str, &[&str]); 5] = [
        (
            "lastpoint",
            "SELECT DISTINCT ON (t.hostname) * FROM tags t INNER JOIN LATERAL(SELECT * FROM cpu c \
             WHERE c.tags_id = t.id ORDER BY time DESC LIMIT 1) AS b ON true ORDER BY t.hostname, \
             b.time DESC",
            &[
                "1|h1|1451827520000000|1|0.5",
                "2|h2|1451827510000000|2|-1.0",
                "2|h2b|1451827510000000|2|-1.0",
                "3|h3|1451827505000000|3|7.0",
            ],
        ),
        (
            "left_first",
            "SELECT t.hostname, b.time, b.usage_user FROM tags t LEFT JOIN LATERAL (SELECT time, \
             usage_user FROM cpu c WHERE c.tags_id = t.id ORDER BY time LIMIT 1) b ON true \
             ORDER BY t.hostname",
            &[
                "h1|1451827500000000|1.5",
                "h2|1451827500000000|3.0",
                "h2b|1451827500000000|3.0",
                "h3|1451827505000000|7.0",
                "h4|NULL|NULL",
                "hn|NULL|NULL",
            ],
        ),
        (
            "comma_filtered",
            "SELECT t.hostname, b.u FROM tags t, LATERAL (SELECT usage_user AS u FROM cpu c WHERE \
             c.tags_id = t.id AND c.usage_user > 1 ORDER BY c.time DESC LIMIT 1 OFFSET 0) b \
             ORDER BY t.hostname",
            &["h1|2.5", "h2|3.0", "h2b|3.0", "h3|7.0"],
        ),
        (
            "two_keys",
            "SELECT t.hostname, b.time FROM tags t JOIN LATERAL (SELECT time FROM cpu c WHERE \
             c.tags_id = t.id ORDER BY c.tags_id, c.time DESC LIMIT 1) b ON true ORDER BY \
             t.hostname",
            &[
                "h1|1451827520000000",
                "h2|1451827510000000",
                "h2b|1451827510000000",
                "h3|1451827505000000",
            ],
        ),
        // F27e review (F44 replacement): a DOUBLE top-1 order key, unique per tag. F27b admits
        // it as a ROW_NUMBER order key; the engine refuses NaN, infinities, -0.0 and ties on the
        // GPU (ExecutesLateralTopOneOverDoubles, RejectsLateralTopOneOverTiedOrNonFiniteDoubles).
        (
            "double_order_key",
            "SELECT t.hostname, b.time FROM tags t JOIN LATERAL (SELECT time FROM cpu c WHERE \
             c.tags_id = t.id ORDER BY usage_user DESC LIMIT 1) b ON true ORDER BY t.hostname",
            &[
                "h1|1451827510000000",
                "h2|1451827500000000",
                "h2b|1451827500000000",
                "h3|1451827505000000",
            ],
        ),
    ];
    let mut wrong = vec![];
    for (name, sql, expected) in cases {
        match rows(&url, sql, &types).await {
            Ok(rows) if rows == expected => {}
            Ok(rows) => wrong.push(format!("{name}: {rows:?} != {expected:?}")),
            Err(e) => wrong.push(format!("{name}: {e}")),
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

/// Outside the top-1 shape the LATERAL keeps DataFusion's correlated plan and its refusal: more
/// than one row (LIMIT 2), an OFFSET, no ORDER BY (DuckDB: any row), a correlation that is not an
/// equality; an outer column in a computed ORDER BY key is refused by the sort-key policy. (F27b
/// admits a row-wise DOUBLE ROW_NUMBER order key, which the engine checks on the GPU for NaN,
/// infinities, -0.0 and ties, so a DOUBLE top-1 order key is no longer refused while planning.)
#[tokio::test]
async fn lateral_outside_the_top_one_shape_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let (url, _server, types) = loaded(dir.path()).await;
    let lateral = |inner: &str| {
        format!(
            "SELECT t.hostname, b.time FROM tags t JOIN LATERAL (SELECT time FROM cpu c WHERE \
             {inner}) b ON true ORDER BY t.hostname, b.time"
        )
    };
    let subquery = "Unsupported plan type: <subquery>";
    let cases = [
        ("limit_2", lateral("c.tags_id = t.id ORDER BY time DESC LIMIT 2"), subquery),
        ("offset_1", lateral("c.tags_id = t.id ORDER BY time DESC LIMIT 1 OFFSET 1"), subquery),
        ("no_order_by", lateral("c.tags_id = t.id LIMIT 1"), subquery),
        ("not_equality", lateral("c.tags_id < t.id ORDER BY time DESC LIMIT 1"), subquery),
        (
            "outer_order_key",
            lateral("c.tags_id = t.id ORDER BY c.tags_id + t.id, time LIMIT 1"),
            "computed sort key over <Outer>",
        ),
    ];
    let mut wrong = vec![];
    for (name, sql, reason) in cases {
        match rows(&url, &sql, &types).await {
            Ok(rows) => wrong.push(format!("{name}: planned, {rows:?}")),
            Err(e) if !e.contains(reason) => wrong.push(format!("{name}: {e}")),
            Err(_) => {}
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
