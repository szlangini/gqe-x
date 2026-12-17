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

//! F20a: the range proof of `date_trunc` and `time_bucket` from the data's bounds, through the
//! entry point of a run (`client::execute_with_l2` with the load manifest's types) against the
//! test server, which loads each table with COPY from the directory that the manifest names.
//!
//! ClickBench Q42 (`DATE_TRUNC('minute', EventTime)` with filters on EventDate only) and TSBS
//! groupby-orderby-limit (`time_bucket('60 seconds', time)` with only `time < ...`) have no
//! filter bound on one or both sides. Their L2 column's values are bounded by the min/max
//! statistics of every row group in the Parquet footers of the parts that the manifest lists and
//! that the loader reads. Before F20a both were refused ("GQE cannot prove ... stays in range");
//! with F20a they plan and return DuckDB's rows. Every table whose footers do not prove a bound
//! (a row group without min/max, a file in the COPY directory that the manifest does not list, a
//! size that differs from the manifest, no COPY statement, a bound beyond the safe range) keeps
//! that refusal.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, Float64Array, Int32Array, Int64Array};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::parquet::arrow::ArrowWriter;
use datafusion::parquet::file::properties::{EnabledStatistics, WriterProperties};
use datafusion_common_runtime::SpawnedTask;
use gqe_cli::{client, l2::L2Types, server};

/// One Parquet file of a table: its values and whether the writer records statistics.
struct File {
    name: &'static str,
    ts: Vec<Option<i64>>,
    statistics: bool,
}

/// A test table: an L2 column (TIMESTAMP, or TIMESTAMP WITH TIME ZONE if `zoned`) named `ts`
/// with one INTEGER (`c`) or DOUBLE (`v`) column, stored in `dir/<table>/p0`.
struct Table {
    name: &'static str,
    l2: &'static str,
    zoned: bool,
    other: (&'static str, &'static str),
    files: Vec<File>,
    /// Files in the COPY directory that the manifest does not list.
    unlisted: Vec<File>,
    /// Added to each listed part's size in the manifest.
    size_error: u64,
    /// Whether the manifest's statements load the directory with COPY.
    copy: bool,
}

fn write_file(path: &Path, table: &Table, file: &File) -> (u64, u64) {
    let (other_name, other_type) = table.other;
    let other_dt = if other_type == "DOUBLE" { DataType::Float64 } else { DataType::Int32 };
    let schema = Arc::new(Schema::new(vec![
        Field::new(table.l2, DataType::Int64, true),
        Field::new(other_name, other_dt.clone(), true),
    ]));
    let n = file.ts.len();
    let other: ArrayRef = if other_dt == DataType::Float64 {
        Arc::new(Float64Array::from((0..n).map(|i| i as f64 + 0.5).collect::<Vec<_>>()))
    } else {
        Arc::new(Int32Array::from((0..n).map(|i| if i % 4 == 3 { 1 } else { 62 }).collect::<Vec<_>>()))
    };
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(Int64Array::from(file.ts.clone())), other],
    )
    .unwrap();
    let statistics =
        if file.statistics { EnabledStatistics::Chunk } else { EnabledStatistics::None };
    let props = WriterProperties::builder()
        .set_statistics_enabled(statistics)
        .set_max_row_group_size(2)
        .build();
    let mut writer =
        ArrowWriter::try_new(std::fs::File::create(path).unwrap(), schema, Some(props)).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    (std::fs::metadata(path).unwrap().len(), n as u64)
}

/// Writes the tables' files under `root` and returns the load manifest's text.
fn write_tables(root: &Path, tables: &[Table]) -> String {
    let mut entries = vec![];
    for table in tables {
        let dir: PathBuf = root.join(table.name).join("p0");
        std::fs::create_dir_all(&dir).unwrap();
        let mut parts = vec![];
        let mut rows = 0;
        for file in &table.files {
            let path = dir.join(file.name);
            let (bytes, n) = write_file(&path, table, file);
            rows += n;
            parts.push(serde_json::json!({
                "relative": format!("{}/p0/{}", table.name, file.name),
                "remote_path": path.to_string_lossy(),
                "sha256": "0".repeat(64),
                "rows": n,
                "bytes": bytes + table.size_error,
            }));
        }
        for file in &table.unlisted {
            write_file(&dir.join(file.name), table, file);
        }
        let (other_name, other_type) = table.other;
        let mut statements = vec![
            format!("DROP TABLE IF EXISTS {}", table.name),
            format!("CREATE TABLE {} ({} BIGINT, {other_name} {other_type})", table.name, table.l2),
        ];
        if table.copy {
            statements.push(format!(
                "COPY {} FROM '{}' (FORMAT parquet)",
                table.name,
                dir.to_string_lossy()
            ));
        }
        let source = if table.zoned { "TIMESTAMP WITH TIME ZONE" } else { "TIMESTAMP" };
        entries.push(serde_json::json!({
            "gqe_name": table.name,
            "duckdb_ident": table.name,
            "rows": rows,
            "parts": parts,
            "statements": statements,
            "columns": [
                {"name": table.l2, "source_name": table.l2, "duckdb_type": source,
                 "gqe_type": "BIGINT", "parquet_type": "int64",
                 "export_expr": format!("epoch_us(\"{}\")", table.l2), "rule": "L2"},
                {"name": other_name, "source_name": other_name, "duckdb_type": other_type,
                 "gqe_type": other_type, "rule": null},
            ],
        }));
    }
    serde_json::json!({"format": "gqe-x/load_manifest/3", "tables": entries}).to_string()
}

fn file(name: &'static str, ts: &[Option<i64>]) -> File {
    File { name, ts: ts.to_vec(), statistics: true }
}

fn table(name: &'static str, files: Vec<File>) -> Table {
    Table {
        name,
        l2: "ts",
        zoned: false,
        other: ("c", "INTEGER"),
        files,
        unlisted: vec![],
        size_error: 0,
        copy: true,
    }
}

/// 2013-07-15 12:40:00 UTC (ClickBench Q42's first minute) and 2016-01-03 13:25:00 UTC (TSBS).
const MINUTE: i64 = 1_373_892_000_000_000;
const TSBS: i64 = 1_451_827_500_000_000;

fn tables() -> Vec<Table> {
    let s = 1_000_000;
    let hits = Table {
        l2: "eventtime",
        other: ("counterid", "INTEGER"),
        ..table(
            "hits",
            vec![
                // counterid is 1 for every fourth row of a file.
                file("part0.parquet", &[Some(MINUTE), Some(MINUTE + 30 * s), Some(MINUTE + 60 * s), Some(MINUTE + 61 * s)]),
                file("part1.parquet", &[Some(MINUTE + 120 * s), Some(MINUTE + 150 * s), Some(MINUTE + 185 * s)]),
            ],
        )
    };
    let cpu = Table {
        l2: "time",
        zoned: true,
        other: ("usage_user", "DOUBLE"),
        ..table(
            "cpu",
            vec![file(
                "part.parquet",
                &[Some(TSBS), Some(TSBS + 30 * s), Some(TSBS + 60 * s), Some(TSBS + 106_646_325), Some(TSBS + 120 * s)],
            )],
        )
    };
    let values = [Some(MINUTE), Some(MINUTE + 60 * s), Some(MINUTE + 120 * s)];
    vec![
        hits,
        cpu,
        table("nostats", vec![File { name: "part.parquet", ts: values.to_vec(), statistics: false }]),
        table("nulls", vec![file("part.parquet", &[None, None, Some(MINUTE), Some(MINUTE + 60 * s)])]),
        Table { unlisted: vec![file("other.parquet", &values)], ..table("unlisted", vec![file("part.parquet", &values)]) },
        Table { size_error: 1, ..table("badsize", vec![file("part.parquet", &values)]) },
        Table { copy: false, ..table("nocopy", vec![file("part.parquet", &values)]) },
        table("extreme", vec![file("part.parquet", &[Some(-9_223_372_036_854_775_000), Some(MINUTE)])]),
    ]
}

async fn serve() -> String {
    let addr = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
    let server = SpawnedTask::spawn(async move {
        let _ = server::serve(addr).await;
    });
    // The server runs as long as the test.
    std::mem::forget(server);
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    format!("http://{addr}")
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
                .map(|c| arrow::util::display::array_value_to_string(c, row).unwrap())
                .collect();
            rows.push(cells.join("|"));
        }
    }
    Ok(rows)
}

#[tokio::test]
async fn data_bounds_prove_the_range_of_date_trunc_and_time_bucket() {
    let dir = tempfile::tempdir().unwrap();
    let tables = tables();
    let manifest = write_tables(dir.path(), &tables);
    let types = L2Types::from_manifest(&manifest).unwrap();
    let url = serve().await;
    for t in &tables {
        let (other_name, other_type) = t.other;
        client::execute_with_l2(
            &url,
            &format!("CREATE TABLE {} ({} BIGINT, {other_name} {other_type})", t.name, t.l2),
            Some(&types),
        )
        .await
        .expect("CREATE");
        let copy = format!(
            "COPY {} FROM '{}' (FORMAT 'parquet')",
            t.name,
            dir.path().join(t.name).join("p0").to_string_lossy()
        );
        client::execute_with_l2(&url, &copy, Some(&types)).await.expect("COPY");
    }

    // ClickBench Q42's shape: no filter on EventTime at all.
    let q42 = "SELECT DATE_TRUNC('minute', eventtime) AS m, COUNT(*) AS pageviews FROM hits \
               WHERE counterid = 62 GROUP BY DATE_TRUNC('minute', eventtime) \
               ORDER BY DATE_TRUNC('minute', eventtime) LIMIT 10 OFFSET 1";
    let m = |k: i64| MINUTE + k * 60_000_000;
    assert_eq!(
        rows(&url, q42, &types).await,
        Ok(vec![format!("{}|1", m(1)), format!("{}|2", m(2)), format!("{}|1", m(3))]),
        "{q42}"
    );
    // A filter bound on one side, the data's on the other.
    let one_sided = "SELECT date_trunc('hour', eventtime) AS h, count(*) FROM hits \
                     WHERE eventtime >= TIMESTAMP '2013-07-15 12:41:00' GROUP BY 1";
    assert_eq!(rows(&url, one_sided, &types).await, Ok(vec![format!("{}|5", MINUTE - 40 * 60_000_000)]));
    // TSBS groupby-orderby-limit (the approved literal variant): only an upper filter bound.
    let tsbs = "SELECT time_bucket('60 seconds', time) AS minute, max(usage_user) FROM cpu \
                WHERE time < '2016-01-03 13:26:46.646325+00:00' GROUP BY minute \
                ORDER BY minute DESC LIMIT 5";
    assert_eq!(
        rows(&url, tsbs, &types).await,
        Ok(vec![format!("{}|2.5", TSBS + 60_000_000), format!("{TSBS}|1.5")]),
        "{tsbs}"
    );

    // No proof: the refusal of the base, unchanged.
    for name in ["nostats", "nulls", "unlisted", "badsize", "nocopy", "extreme"] {
        let sql = format!("SELECT date_trunc('minute', ts) AS m, count(*) FROM {name} GROUP BY 1");
        let error = rows(&url, &sql, &types).await.expect_err(&sql);
        let expected = format!("GQE cannot prove that date_trunc of {name}.ts stays in range");
        assert!(error.contains(&expected), "{sql}: {error}");
    }
    // Statistics only bound the range: they never replace a filter's rows.
    let filtered = "SELECT date_trunc('minute', eventtime) AS m FROM hits \
                    WHERE eventtime > TIMESTAMP '2013-07-15 12:42:00' ORDER BY 1";
    assert_eq!(rows(&url, filtered, &types).await, Ok(vec![format!("{}", m(2)), format!("{}", m(3))]));
}
