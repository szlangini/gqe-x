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

//! F2 review r1 (blocker), through the public entry point that the harness uses
//! (`client::execute`, one call per request) and the manifest lookup of a run
//! (`GQEX_LOAD_MANIFEST`). Its own test binary, because it sets that variable for the process.
//!
//! The harness creates a table, then loads it with COPY, then queries it, in separate requests.
//! The load manifest marks `cpu.time` as rule L2 (TIMESTAMP WITH TIME ZONE stored as BIGINT
//! microseconds). Discovery of the created table must not change the schema that COPY sends:
//! that is the physical BIGINT. At fba38fe COPY encoded the planning timestamp type and panicked.

use datafusion_common_runtime::SpawnedTask;
use gqe_cli::{client, server};

#[tokio::test]
async fn create_copy_select_with_an_l2_manifest() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = dir.path().join("load_manifest.json");
    std::fs::write(
        &manifest,
        r#"{"format": "gqe-x/load_manifest/3", "tables": [{"gqe_name": "cpu", "columns": [
            {"name": "time", "duckdb_type": "TIMESTAMP WITH TIME ZONE", "gqe_type": "BIGINT", "export_expr": "epoch_us(\"time\")", "rule": "L2"},
            {"name": "v", "duckdb_type": "INTEGER", "gqe_type": "INTEGER", "rule": null}]}]}"#,
    )
    .unwrap();
    // SAFETY: the only test of this binary; no other thread reads the environment yet.
    unsafe { std::env::set_var("GQEX_LOAD_MANIFEST", &manifest) };

    let parquet = dir.path().join("cpu.parquet").to_string_lossy().to_string();
    let data = datafusion::prelude::SessionContext::new();
    data.sql(
        "SELECT CAST(column1 AS BIGINT) AS time, CAST(column2 AS INT) AS v FROM (VALUES \
         (1451649600000000, 1), (1451653199999999, 2), (1451653200000000, 3), (-1, 4))",
    )
    .await
    .unwrap()
    .write_parquet(&parquet, datafusion::dataframe::DataFrameWriteOptions::new(), None)
    .await
    .unwrap();

    let addr = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
    let _server = SpawnedTask::spawn(async move {
        let _ = server::serve(addr).await;
    });
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    let url = format!("http://{addr}");

    client::execute(&url, "CREATE TABLE cpu (time BIGINT, v INTEGER)").await.expect("CREATE");
    client::execute(&url, &format!("COPY cpu FROM '{parquet}' (FORMAT 'parquet')"))
        .await
        .expect("COPY");
    let result = client::execute(
        &url,
        "SELECT time_bucket('3600 seconds', time) AS hour, count(*) AS n FROM cpu \
         WHERE time >= '2016-01-01 00:00:00+00:00' AND time < '2017-01-01 00:00:00+00:00' \
         GROUP BY hour ORDER BY hour",
    )
    .await
    .expect("SELECT");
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
    assert_eq!(rows, ["1451649600000000|2", "1451653200000000|1"]);

    // The binary's entry point (`gqe-cli`, `run_against`) fails closed: without a manifest (none
    // in the working directory either) it refuses to run unless the run opts out.
    client::run_against(&url, "SELECT count(*) FROM cpu", None).await.expect("run with the manifest");
    // SAFETY: as above, the only test of this binary.
    unsafe { std::env::remove_var("GQEX_LOAD_MANIFEST") };
    assert!(!std::path::Path::new("load_manifest.json").exists());
    let error = client::run_against(&url, "SELECT count(*) FROM cpu", None)
        .await
        .err()
        .expect("a run without the manifest")
        .to_string();
    assert!(error.contains("needs the load manifest"), "{error}");
    unsafe { std::env::set_var("GQEX_NO_LOAD_MANIFEST", "1") };
    assert!(gqe_cli::l2::L2Types::for_run().unwrap().is_none());
    client::run_against(&url, "SELECT count(*) FROM cpu", None).await.expect("an opted-out run");
    unsafe { std::env::set_var("GQEX_LOAD_MANIFEST", &manifest) };
    assert!(gqe_cli::l2::L2Types::for_run().is_err(), "both variables set");
}
