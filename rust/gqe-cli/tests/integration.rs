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

//! Integration tests for the Flight SQL + Substrait example.
//!
//! Most tests require TPC-H parquet data and reference results.
//! Set the following environment variables to run them:
//!
//!   TPCH_DATA_PATH     - path to TPC-H parquet data directory
//!   TPCH_REF_RESULTS   - path to TPC-H reference results directory
//!
//! Example:
//!   TPCH_DATA_PATH=/scratch/local/tpch/sf10_chunk16m_id64 \
//!   TPCH_REF_RESULTS=/scratch/local/tpch/reference_results/sf10 \
//!   cargo test -p gqe-cli --test integration --release
//!
//! Tests that do not require external data (e.g. SET/SHOW session options)
//! run without any environment variables set.

use datafusion_common_runtime::SpawnedTask;
use gqe_cli::{client, server};

const TPCH_TABLES: &[&str] = &[
    "customer", "lineitem", "nation", "orders", "part", "partsupp", "region", "supplier",
];

const VERIFY_PARQUET_SCRIPT: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../test/end_to_end/verify_parquet.py"
);

/// Return TPC-H data path from env, or skip the test.
fn tpch_data_path() -> Option<String> {
    std::env::var("TPCH_DATA_PATH").ok()
}

/// Return TPC-H reference results path from env, or None.
fn tpch_ref_results() -> Option<String> {
    std::env::var("TPCH_REF_RESULTS").ok()
}

/// Allocate a random free port by binding to port 0, then immediately releasing it.
fn free_addr() -> std::net::SocketAddr {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.local_addr().unwrap()
}

/// Start a server on a random address, returning the address and a spawned task.
/// The task is aborted on drop (cancel-safe via SpawnedTask).
fn start_server() -> (std::net::SocketAddr, SpawnedTask<()>) {
    let addr = free_addr();
    let task = SpawnedTask::spawn(async move {
        let _ = server::serve(addr).await;
    });
    (addr, task)
}

/// Build SQL to create the TPC-H schema and load data from the given path.
/// Reads ci_schema.sql from the data directory and generates COPY statements
/// that point to the per-table subdirectories.
fn tpch_setup_sql(data_path: &str) -> String {
    let schema_path = format!("{data_path}/ci_schema.sql");
    let schema_sql = std::fs::read_to_string(&schema_path)
        .unwrap_or_else(|e| panic!("Failed to read {schema_path}: {e}"));

    let mut copy_stmts = String::new();
    for table in TPCH_TABLES {
        copy_stmts.push_str(&format!(
            "COPY {table} FROM '{data_path}/{table}' (FORMAT 'parquet');\n"
        ));
    }

    format!("{schema_sql}\n{copy_stmts}")
}

fn load_tpch_query(query_num: u32) -> String {
    let query_dir =
        std::env::var("TPCH_QUERIES").unwrap_or_else(|_| "/home/gqe/tpch/queries".to_string());
    let query_path = std::path::PathBuf::from(query_dir).join(format!("q{query_num}.sql"));
    std::fs::read_to_string(&query_path)
        .unwrap_or_else(|e| panic!("Failed to read {}: {e}", query_path.display()))
}

macro_rules! tpch_test {
    ($name:ident, $query_num:expr) => {
        #[tokio::test]
        async fn $name() {
            let Some(data_path) = tpch_data_path() else {
                eprintln!("Skipping {}: TPCH_DATA_PATH not set", stringify!($name));
                return;
            };
            let ref_results = tpch_ref_results();

            let (addr, _server_task) = start_server();
            tokio::time::sleep(std::time::Duration::from_millis(200)).await;

            let url = format!("http://{addr}");

            // The data's load manifest, if it has one; else explicitly none (the plain TPC-H
            // tables have no loader rule L2 columns), as GQEX_NO_LOAD_MANIFEST would choose.
            let manifest = std::path::Path::new(&data_path).join("load_manifest.json");
            let l2_types = manifest.exists().then(|| {
                gqe_cli::l2::L2Types::from_manifest(&std::fs::read_to_string(&manifest).unwrap())
                    .expect("the data's load manifest")
            });

            // Create schema and load data
            let setup_sql = tpch_setup_sql(&data_path);
            client::execute_with_l2(&url, &setup_sql, l2_types.as_ref())
                .await
                .expect("schema/data setup failed");

            let sql = load_tpch_query($query_num);

            // Write results to a temp parquet file for validation.
            let tmpdir = tempfile::tempdir().expect("failed to create temp dir");
            let parquet_path = tmpdir.path().join(format!("q{}.parquet", $query_num));
            let parquet_str = parquet_path.to_str().unwrap();

            client::run_against_with_l2(&url, &sql, Some(parquet_str), l2_types.as_ref())
                .await
                .unwrap_or_else(|e| panic!("Q{} failed: {e}", $query_num));

            // Validate against reference results if available.
            if let Some(ref_dir) = &ref_results {
                let ref_file =
                    std::path::Path::new(ref_dir).join(format!("q{}.parquet", $query_num));
                if ref_file.exists() {
                    let status = std::process::Command::new("python3")
                        .arg(VERIFY_PARQUET_SCRIPT)
                        .arg(parquet_str)
                        .arg(&ref_file)
                        .status()
                        .expect("failed to run verify_parquet.py");
                    assert!(status.success(), "Q{} validation failed", $query_num);
                }
            }
        }
    };
}

#[tokio::test]
async fn adhoc_count_lineitem() {
    let Some(data_path) = tpch_data_path() else {
        eprintln!("Skipping adhoc_count_lineitem: TPCH_DATA_PATH not set");
        return;
    };

    let (addr, _server_task) = start_server();
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;

    let url = format!("http://{addr}");

    // Create schema and load data
    let setup_sql = tpch_setup_sql(&data_path);
    client::execute(&url, &setup_sql)
        .await
        .expect("schema/data setup failed");

    let result = client::execute(&url, "SELECT COUNT(*) FROM lineitem")
        .await
        .expect("query failed");

    let batches = match result {
        client::ExecuteResult::Query(b) => b,
        _ => panic!("expected Query result from SELECT"),
    };

    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].num_columns(), 1);
    assert_eq!(batches[0].num_rows(), 1);

    let count = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<arrow::array::Int64Array>()
        .expect("expected Int64Array for COUNT(*)");
    assert!(
        count.value(0) > 0,
        "expected positive row count, got {}",
        count.value(0)
    );
}

#[tokio::test]
async fn drop_table() {
    let Some(data_path) = tpch_data_path() else {
        eprintln!("Skipping drop_table: TPCH_DATA_PATH not set");
        return;
    };

    let (addr, _server_task) = start_server();
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;

    let url = format!("http://{addr}");

    // Create schema and load data
    let setup_sql = tpch_setup_sql(&data_path);
    client::execute(&url, &setup_sql)
        .await
        .expect("schema/data setup failed");

    // Verify the table exists
    let tables = client::discover(&url).await.expect("discovery failed");
    assert!(
        tables.iter().any(|t| t.name == "region"),
        "region table should exist before DROP"
    );

    // Drop the table
    client::execute(&url, "DROP TABLE region")
        .await
        .expect("DROP TABLE failed");

    // Verify the table is gone
    let tables = client::discover(&url).await.expect("discovery failed");
    assert!(
        !tables.iter().any(|t| t.name == "region"),
        "region table should not exist after DROP"
    );
}

#[tokio::test]
async fn schema_discovery_after_create() {
    let Some(data_path) = tpch_data_path() else {
        eprintln!("Skipping schema_discovery_after_create: TPCH_DATA_PATH not set");
        return;
    };

    let (addr, _server_task) = start_server();
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;

    let url = format!("http://{addr}");

    // Create schema and load data via client
    let setup_sql = tpch_setup_sql(&data_path);
    client::execute(&url, &setup_sql)
        .await
        .expect("schema/data setup failed");

    // Discover tables — all 8 TPC-H tables should be present
    let tables = client::discover(&url).await.expect("discovery failed");

    let expected_tables = [
        "customer", "lineitem", "nation", "orders", "part", "partsupp", "region", "supplier",
    ];
    for name in &expected_tables {
        let table = tables
            .iter()
            .find(|t| t.name == *name)
            .unwrap_or_else(|| panic!("table '{name}' not discovered"));
        assert!(table.row_count.is_some(), "table '{name}' has no row count");
        assert!(
            table.row_count.unwrap() > 0,
            "table '{name}' has zero row count"
        );
        assert!(
            !table.schema.fields().is_empty(),
            "table '{name}' has empty schema"
        );
    }
}

/// A table created with a quoted identifier must stay resolvable by a later query.
///
/// Regression: the server used to register the DDL name via `&str`, re-parsing an
/// already-normalized identifier — lowercasing `MixedCase`/`Order` and splitting `a.b`
/// into `schema.table` — so a subsequent `SELECT` no longer matched. Uses no shell (SQL
/// is a plain Rust string), so the quotes are preserved end to end.
#[tokio::test]
async fn quoted_identifier_roundtrip() {
    let (addr, _server_task) = start_server();
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    let url = format!("http://{addr}");

    for name in ["\"MixedCase\"", "\"Order\"", "\"a.b\""] {
        client::execute(&url, &format!("CREATE TABLE {name}(id INTEGER NOT NULL)"))
            .await
            .unwrap_or_else(|e| panic!("CREATE TABLE {name} failed: {e}"));

        let result = client::execute(&url, &format!("SELECT COUNT(*) FROM {name}"))
            .await
            .unwrap_or_else(|e| panic!("SELECT FROM {name} failed: {e}"));

        let client::ExecuteResult::Query(batches) = result else {
            panic!("expected Query result from SELECT FROM {name}");
        };
        let count = batches[0]
            .column(0)
            .as_any()
            .downcast_ref::<arrow::array::Int64Array>()
            .expect("expected Int64Array for COUNT(*)")
            .value(0);
        assert_eq!(count, 0, "empty table {name} should have 0 rows");
    }
}

#[tokio::test]
async fn set_session_option() {
    let (addr, _server_task) = start_server();
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    let url = format!("http://{addr}");

    let result = client::execute(&url, "SET join_use_unique_keys TO true")
        .await
        .expect("SET failed");

    match result {
        client::ExecuteResult::Statement(rows) => assert_eq!(rows, 0),
        _ => panic!("expected Statement result from SET"),
    }
}

#[tokio::test]
async fn set_and_show_roundtrip() {
    let (addr, _server_task) = start_server();
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    let url = format!("http://{addr}");

    client::execute(&url, "SET join_use_unique_keys TO true")
        .await
        .expect("SET failed");

    let result = client::execute(&url, "SHOW join_use_unique_keys")
        .await
        .expect("SHOW failed");

    let batches = match result {
        client::ExecuteResult::Query(b) => b,
        _ => panic!("expected Query result from SHOW"),
    };

    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].num_rows(), 1);

    let name_col = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<arrow::array::StringArray>()
        .expect("expected StringArray for name column");
    let value_col = batches[0]
        .column(1)
        .as_any()
        .downcast_ref::<arrow::array::StringArray>()
        .expect("expected StringArray for value column");

    assert_eq!(name_col.value(0), "join_use_unique_keys");
    assert_eq!(value_col.value(0), "true");
}

#[tokio::test]
async fn set_rejected_option_fails() {
    let (addr, _server_task) = start_server();
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    let url = format!("http://{addr}");

    client::execute(&url, "SET join_use_unique_keys TO true")
        .await
        .expect("SET failed");

    // The mock server rejects a value whose type differs from the option's current one.
    let err = match client::execute(&url, "SET join_use_unique_keys TO 0").await {
        Ok(_) => panic!("expected the rejected SET to fail"),
        Err(e) => e.to_string(),
    };
    assert_eq!(
        err,
        "SET join_use_unique_keys TO 0 was rejected by the server (invalid value, sent as int64)"
    );
}

#[tokio::test]
async fn show_all() {
    let (addr, _server_task) = start_server();
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    let url = format!("http://{addr}");

    client::execute(&url, "SET join_use_unique_keys TO false").await.expect("SET failed");
    client::execute(&url, "SET num_workers TO 4").await.expect("SET failed");

    let result = client::execute(&url, "SHOW ALL").await.expect("SHOW ALL failed");

    let batches = match result {
        client::ExecuteResult::Query(b) => b,
        _ => panic!("expected Query result from SHOW ALL"),
    };

    assert_eq!(batches.len(), 1);

    let name_col = batches[0]
        .column(0)
        .as_any()
        .downcast_ref::<arrow::array::StringArray>()
        .expect("expected StringArray for name column");

    let names: Vec<&str> = name_col.iter().flatten().collect();
    assert!(names.contains(&"join_use_unique_keys"), "expected join_use_unique_keys in SHOW ALL");
    assert!(names.contains(&"num_workers"), "expected num_workers in SHOW ALL");
    assert!(names.windows(2).all(|w| w[0] <= w[1]), "expected results sorted");
}

tpch_test!(tpch_q1, 1);
tpch_test!(tpch_q2, 2);
tpch_test!(tpch_q3, 3);
tpch_test!(tpch_q4, 4);
tpch_test!(tpch_q5, 5);
tpch_test!(tpch_q6, 6);
tpch_test!(tpch_q7, 7);
tpch_test!(tpch_q8, 8);
tpch_test!(tpch_q9, 9);
tpch_test!(tpch_q10, 10);
// Q11 is skipped: the benchmark SQL uses the SF1 fraction (0.0001) which is
// incorrect for other scale factors. The correct fraction is 0.0001/SF.
// tpch_test!(tpch_q11, 11);
tpch_test!(tpch_q12, 12);
tpch_test!(tpch_q13, 13);
tpch_test!(tpch_q14, 14);
tpch_test!(tpch_q15, 15);
tpch_test!(tpch_q16, 16);
tpch_test!(tpch_q17, 17);
tpch_test!(tpch_q18, 18);
tpch_test!(tpch_q19, 19);
tpch_test!(tpch_q20, 20);
tpch_test!(tpch_q21, 21);
tpch_test!(tpch_q22, 22);

/// Writes the rows `(time µs, v)` to a new Parquet file `name` in `dir`, with an Int64 `time`
/// column, as the GQE-X loader exports an L2 column.
async fn write_l2_parquet(dir: &std::path::Path, name: &str, rows: &[(i64, i32)]) -> String {
    let values: Vec<String> = rows.iter().map(|(t, v)| format!("({t}, {v})")).collect();
    let sql = format!(
        "SELECT CAST(column1 AS BIGINT) AS time, CAST(column2 AS INT) AS v FROM (VALUES {})",
        values.join(", ")
    );
    let ctx = datafusion::prelude::SessionContext::new();
    let path = dir.join(name).to_string_lossy().to_string();
    ctx.sql(&sql)
        .await
        .unwrap()
        .write_parquet(&path, datafusion::dataframe::DataFrameWriteOptions::new(), None)
        .await
        .unwrap();
    path
}

/// The rows of a query result as `|`-joined strings.
fn result_rows(result: client::ExecuteResult) -> Vec<String> {
    let client::ExecuteResult::Query(batches) = result else {
        panic!("expected a query result");
    };
    let mut rows = vec![];
    for batch in &batches {
        for row in 0..batch.num_rows() {
            let values: Vec<String> = batch
                .columns()
                .iter()
                .map(|c| arrow::util::display::array_value_to_string(c, row).unwrap())
                .collect();
            rows.push(values.join("|"));
        }
    }
    rows
}

/// F2 review r1 (blocker): the harness loads a table with separate CREATE TABLE and COPY
/// requests, then queries it. With a load manifest that marks `cpu.time` as an L2 column, the
/// table is planned with a timestamp `time`, but CREATE and COPY must use the physical BIGINT
/// (encoding a timestamp column for COPY panics). The query then plans with the timestamp type
/// and runs on the BIGINT microseconds. Covers a zoned and a naive source type, separate requests
/// and one request, and a repeated COPY.
#[tokio::test]
async fn l2_tables_load_with_physical_schemas() {
    let (addr, _server_task) = start_server();
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    let url = format!("http://{addr}");
    let dir = tempfile::tempdir().unwrap();
    // 2016-01-01 12:00:00, +1 µs, 12:59:59.999999, 13:00:00 and 1969-12-31 23:59:59.999999 UTC.
    let rows = [
        (1451649600000000, 1),
        (1451649600000001, 2),
        (1451653199999999, 3),
        (1451653200000000, 4),
        (-1, 5),
    ];
    let first = write_l2_parquet(dir.path(), "part0.parquet", &rows[..3]).await;
    let second = write_l2_parquet(dir.path(), "part1.parquet", &rows[3..]).await;
    // One manifest for every table that the server will hold (it must name each of them).
    let table_entry = |table: &str, source: &str, time_type: &str| {
        format!(
            r#"{{"gqe_name": "{table}", "columns": [
                {{"name": "time", "duckdb_type": "{source}", "gqe_type": "{time_type}", "export_expr": "epoch_us(\"time\")", "rule": "L2"}},
                {{"name": "v", "duckdb_type": "INTEGER", "gqe_type": "INTEGER", "rule": null}}]}}"#
        )
    };
    let cases = [("TIMESTAMP WITH TIME ZONE", "cpu", "+00:00"), ("TIMESTAMP", "trades", "")];
    let mut entries = vec![];
    for (source, table, _) in cases {
        entries.push(table_entry(table, source, "BIGINT"));
        entries.push(table_entry(&format!("{table}_one"), source, "BIGINT"));
    }
    let manifest =
        format!(r#"{{"format": "gqe-x/load_manifest/3", "tables": [{}]}}"#, entries.join(", "));
    let types = gqe_cli::l2::L2Types::from_manifest(&manifest).unwrap();
    let l2 = Some(&types);
    for (_, table, offset) in cases {
        let create = format!("CREATE TABLE {table} (time BIGINT, v INTEGER)");
        client::execute_with_l2(&url, &create, l2).await.expect("CREATE TABLE failed");
        for path in [&first, &second] {
            client::execute_with_l2(&url, &format!("COPY {table} FROM '{path}' (FORMAT 'parquet')"), l2)
                .await
                .expect("COPY failed");
        }
        let tables = client::discover(&url).await.unwrap();
        let loaded = tables.iter().find(|t| t.name == table).unwrap();
        assert_eq!(loaded.schema.field_with_name("time").unwrap().data_type(), &arrow::datatypes::DataType::Int64);
        let query = format!(
            "SELECT time_bucket('3600 seconds', time) AS hour, count(*) AS n FROM {table} \
             WHERE time >= '2016-01-01 00:00:00{offset}' AND time < '2017-01-01 00:00:00{offset}' \
             GROUP BY hour ORDER BY hour"
        );
        let result = client::execute_with_l2(&url, &query, l2).await.expect("query failed");
        // The second COPY replaces the first in this test server, so only part1 remains.
        assert_eq!(result_rows(result), ["1451653200000000|1"], "{table}");
        // The same sequence within one request, on a new table.
        let other = format!("{table}_one");
        let sql = format!(
            "CREATE TABLE {other} (time BIGINT, v INTEGER); \
             COPY {other} FROM '{first}' (FORMAT 'parquet'); \
             SELECT time_bucket(INTERVAL '1 hour', time) AS hour, count(*) AS n FROM {other} \
             WHERE time BETWEEN '2016-01-01 00:00:00{offset}' AND '2016-01-02 00:00:00{offset}' \
             GROUP BY hour ORDER BY hour"
        );
        let result = client::execute_with_l2(&url, &sql, l2).await.expect("one request failed");
        assert_eq!(result_rows(result), ["1451649600000000|3"], "{other}");
    }
    // Fail closed: a table that the manifest does not name, or with other columns, is an error
    // before the server creates it.
    let error = client::execute_with_l2(&url, "CREATE TABLE extra (time BIGINT, v INTEGER)", l2)
        .await
        .err()
        .expect("an error")
        .to_string();
    assert!(error.contains("not in the load manifest"), "{error}");
    let error = client::execute_with_l2(&url, "CREATE TABLE cpu_two (time VARCHAR)", l2)
        .await
        .err()
        .expect("an error")
        .to_string();
    assert!(error.contains("not in the load manifest"), "{error}");
    // The query without bounds cannot be lowered (see timestamps::bounded_column).
    let error = client::execute_with_l2(
        &url,
        "SELECT time_bucket(INTERVAL '1 hour', time) AS hour FROM cpu",
        l2,
    )
    .await
    .err()
    .expect("an error")
    .to_string();
    assert!(error.contains("stays in range"), "{error}");
    // Without the manifest the server's tables are planned as BIGINT, and a timestamp use of the
    // column fails loudly instead of treating microseconds as a timestamp.
    for sql in [
        "SELECT count(*) FROM trades WHERE time >= TIMESTAMP '2016-01-01 00:00:00'",
        "SELECT count(*) FROM trades WHERE CAST(time AS TIMESTAMP) >= TIMESTAMP '2016-01-01 00:00:00'",
        "SELECT time_bucket(INTERVAL '1 hour', time) FROM trades",
        "SELECT extract(hour FROM time) FROM trades",
    ] {
        assert!(client::execute_with_l2(&url, sql, None).await.is_err(), "{sql}");
    }
}

/// The committed SF0.01 fixture of `flight_sql_gqex_semantics_test` loads through gqe-cli with
/// its load manifest (`test/resource/gqex_tpch_sf0.01/load_manifest.json`, no L2 column), as
/// `scripts/load_tpch.py` loads it: schema.sql in one request, then one COPY per table. Its
/// columns are planned as stored, so a CAST of a DATE to TIMESTAMP keeps GQE's own cast.
#[tokio::test]
async fn gqex_tpch_fixture_loads_with_its_manifest() {
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../test/resource/gqex_tpch_sf0.01");
    let types = gqe_cli::l2::L2Types::from_path(&fixture.join("load_manifest.json")).unwrap();
    assert!(types.is_empty(), "the fixture has no L2 column");
    let l2 = Some(&types);
    let (addr, _server_task) = start_server();
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    let url = format!("http://{addr}");
    let schema = std::fs::read_to_string(fixture.join("schema.sql")).unwrap();
    client::execute_with_l2(&url, &schema, l2).await.expect("schema.sql");
    for table in ["nation", "region", "part", "supplier", "customer", "orders"] {
        let dir = fixture.join(table);
        client::execute_with_l2(&url, &format!("COPY {table} FROM '{}' (FORMAT parquet)", dir.display()), l2)
            .await
            .unwrap_or_else(|e| panic!("COPY {table}: {e}"));
    }
    let result = client::execute_with_l2(&url, "SELECT count(*) FROM nation", l2).await.expect("count");
    assert_eq!(result_rows(result), ["25"]);
    let plan_only = client::execute_with_l2(
        &url,
        "SELECT max(CAST(o_orderdate AS TIMESTAMP)) FROM orders",
        l2,
    )
    .await;
    assert!(plan_only.is_ok(), "{:?}", plan_only.err().map(|e| e.to_string()));
}

/// build-029: every GQE server registers its statistics tables (`_gqe_table_stats`,
/// `_gqe_column_stats`) at startup, and discovery returns them. With a manifest they are skipped
/// by name (exactly those names) and planned with their server types as before; a partly loaded
/// suite is accepted; any other table outside the manifest, `_gqe_foo` included, is an error.
#[tokio::test]
async fn system_tables_and_partial_loads_pass_the_manifest() {
    let (addr, _server_task) = start_server();
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    let url = format!("http://{addr}");
    let dir = tempfile::tempdir().unwrap();
    let part = write_l2_parquet(dir.path(), "cpu.parquet", &[(1451649600000000, 1), (-1, 2)]).await;
    // The test server registers both statistics tables at startup and a `__pq_<table>_<n>`
    // staging table for each COPY, as GQE does (stats_tables.cpp, from_substrait.cpp).
    let manifest = r#"{"format": "gqe-x/load_manifest/3", "tables": [
        {"gqe_name": "cpu", "columns": [
            {"name": "time", "duckdb_type": "TIMESTAMP WITH TIME ZONE", "gqe_type": "BIGINT", "export_expr": "epoch_us(\"time\")", "rule": "L2"},
            {"name": "v", "duckdb_type": "INTEGER", "gqe_type": "INTEGER", "rule": null}]},
        {"gqe_name": "tags", "columns": [
            {"name": "id", "duckdb_type": "INTEGER", "gqe_type": "INTEGER", "rule": null}]}]}"#;
    let types = gqe_cli::l2::L2Types::from_manifest(manifest).unwrap();
    let l2 = Some(&types);
    client::execute_with_l2(&url, "CREATE TABLE cpu (time BIGINT, v INTEGER)", l2).await.expect("CREATE");
    client::execute_with_l2(&url, &format!("COPY cpu FROM '{part}' (FORMAT parquet)"), l2).await.expect("COPY");
    // tags is not loaded yet.
    let result = client::execute_with_l2(&url, "SELECT count(*) FROM cpu", l2).await.expect("count");
    assert_eq!(result_rows(result), ["2"]);
    for table in ["_gqe_table_stats", "_gqe_column_stats"] {
        let result = client::execute_with_l2(&url, &format!("SELECT count(*) FROM {table}"), l2)
            .await
            .expect("the statistics table is planned as before");
        assert_eq!(result_rows(result), ["0"], "{table}");
    }
    // The COPY left a staging table on the server; it is checked against cpu and not planned.
    let staging: Vec<String> = client::discover(&url)
        .await
        .unwrap()
        .into_iter()
        .map(|t| t.name)
        .filter(|n| n.starts_with("__pq_cpu_"))
        .collect();
    assert_eq!(staging.len(), 1, "{staging:?}");
    let error = client::execute_with_l2(&url, &format!("SELECT count(*) FROM {}", staging[0]), l2)
        .await
        .err()
        .expect("staging tables are not planned")
        .to_string();
    assert!(error.contains("not found"), "{error}");
    // A staging table of a table outside the manifest fails every request.
    client::execute_with_l2(&url, "CREATE TABLE __pq_extra_0 (x BIGINT)", None).await.expect("__pq_extra_0");
    let error = client::execute_with_l2(&url, "SELECT count(*) FROM cpu", l2)
        .await
        .err()
        .expect("an error")
        .to_string();
    assert!(error.contains("__pq_extra_0 stages a COPY into extra, which is not in the load manifest"), "{error}");
    client::execute_with_l2(&url, "DROP TABLE __pq_extra_0", None).await.expect("DROP");
    // Any other table that the manifest does not name fails every request.
    client::execute_with_l2(&url, "CREATE TABLE _gqe_foo (x BIGINT)", None).await.expect("_gqe_foo");
    let error = client::execute_with_l2(&url, "SELECT count(*) FROM cpu", l2)
        .await
        .err()
        .expect("an error")
        .to_string();
    assert!(error.contains("_gqe_foo is not in the load manifest"), "{error}");
}
