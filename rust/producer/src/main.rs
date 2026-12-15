/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

use datafusion::error::Result;
use datafusion::prelude::*;

use colored::Colorize;
use std::env;
extern crate yaml_rust;
use yaml_rust::{Yaml, YamlLoader};

#[derive(Debug)]
struct TableConfig {
    name: String,
    file_or_directory: String,
}

#[derive(Debug)]
struct QueryConfig {
    sql: String,
    output: String,
    tables: Vec<TableConfig>,
}

fn get_query_config(config_path: &String) -> QueryConfig {
    let s = std::fs::read_to_string(config_path).unwrap();
    let docs = YamlLoader::load_from_str(&s).unwrap();
    let mut tables: Vec<TableConfig> = vec![];
    let mut sql: String = "".to_string();
    let mut output: String = "".to_string();

    let map = &docs[0].as_hash().unwrap();

    for (section, value) in map.iter() {
        match section.as_str().unwrap() {
            "output" => output = value.as_str().unwrap().to_string(),
            "sql" => sql = value.as_str().unwrap().to_string(),
            "tables" => {
                for (name, config) in value.as_hash().unwrap().iter() {
                    let table_name = name.as_str().unwrap().to_string();
                    let table_config = config.as_hash().unwrap();
                    let key_file = Yaml::String("file".to_string());
                    let key_dir = Yaml::String("directory".to_string());
                    if table_config.contains_key(&key_dir) && table_config.contains_key(&key_file) {
                        // The user should not supply both directory and files
                        panic!("Only files OR directory should be specified for each table")
                    }
                    if let Some(file) = table_config.get(&key_file) {
                        tables.push(TableConfig {
                            name: table_name,
                            file_or_directory: file.as_str().unwrap().to_string(),
                        });
                    } else if let Some(directory) = table_config.get(&key_dir) {
                        // TODO: Combine with above when Rust supports if-let chain in the format `if let Some(x) = a || let Some(x) = b`
                        tables.push(TableConfig {
                            name: table_name,
                            file_or_directory: directory.as_str().unwrap().to_string(),
                        });
                    } else {
                        panic!("{}", format!(
                            "Please make sure file or directory section is defined for table {table_name}"
                        ))
                    }
                }
            }
            _ => panic!("Section should be either output, sql or tables"),
        }
    }
    // Return query config
    QueryConfig {
        sql,
        output,
        tables,
    }
}

async fn create_context(
    table_confs: Vec<TableConfig>,
    l2_types: Option<&gqe_cli::l2::L2Types>,
) -> Result<SessionContext> {
    // Parse numeric literals like `0.05` as DECIMAL instead of FLOAT64 so the
    // generated Substrait plans preserve decimal arithmetic intent.
    let config =
        SessionConfig::new().set_str("datafusion.sql_parser.parse_float_as_decimal", "true");
    let ctx = SessionContext::new_with_config(config);
    // The GQE functions and rules: they rewrite DISTINCT aggregates and reject plans whose
    // modifiers the Substrait producer would drop, before `serialize` writes the plan.
    gqe_cli::functions::register_gqe_functions(&ctx);
    for table in table_confs {
        // register parquet file with the execution context
        ctx.register_parquet(
            &table.name,
            &table.file_or_directory,
            ParquetReadOptions::default(),
        )
        .await?;
        // Loader rule L2 columns (BIGINT microseconds in the Parquet files) are planned as their
        // source timestamps; every table must then be in the manifest.
        if let Some(types) = l2_types {
            let physical = ctx.table(table.name.as_str()).await?.schema().as_arrow().clone();
            // As discovery (gqe-cli, batch client): GQE's statistics tables keep their types, a
            // COPY staging table is not planned, any other table must be the manifest's.
            let Some(planning) = types.server_table(&table.name, &physical)? else {
                return datafusion::common::plan_err!(
                    "{} is a GQE COPY staging table, which is not planned",
                    table.name
                );
            };
            ctx.deregister_table(table.name.as_str())?;
            gqe_cli::client::register_planning_table(
                &ctx,
                table.name.as_str().into(),
                &planning,
                None,
            )?;
        }
    }

    Ok(ctx)
}

/// Writes the Substrait plan of `sql` to `path` (a new file). The statement is parsed once, in the
/// session's dialect, and the SQL checks that every SQL producer for GQE must apply run on that
/// same AST before it is planned (`gqe_cli::validate::plan_sql`): numeric literals that FLOAT64
/// does not hold exactly, and zoned time types, which DataFusion's default session would plan as
/// naive timestamps. A text that does not parse is an error.
async fn write_plan(sql: &str, ctx: &SessionContext, path: &str) -> Result<()> {
    let bytes = gqe_cli::validate::sql_to_substrait_bytes(ctx, sql).await?;
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .and_then(|mut file| std::io::Write::write_all(&mut file, &bytes))?;
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<String> = env::args().collect();
    if args.len() != 2 {
        panic!("Usage: producer <path_to_config_file>")
    }

    let query_config = get_query_config(&args[1]);
    print!("{}\n{}", format!("[SQL]").blue(), query_config.sql);
    print!(
        "{}\n{:#?}\n",
        format!("[TABLE CONFIGS]").blue(),
        query_config.tables
    );
    print!(
        "{}\n {}\n",
        format!("[OUTPUT PATH]").blue(),
        query_config.output
    );

    // The load manifest, if found (GQEX_LOAD_MANIFEST, or load_manifest.json in the working
    // directory). Without one, L2 columns are plain BIGINT, and the planner rejects any timestamp
    // operation on them.
    // Fails closed: the run's load manifest is required unless GQEX_NO_LOAD_MANIFEST is set.
    let l2_types = gqe_cli::l2::L2Types::for_run()?;
    let ctx = create_context(query_config.tables, l2_types.as_ref()).await?;
    let path = query_config.output;
    let sql = query_config.sql;

    // Write substrait plan to file. An error fails the producer with a nonzero exit.
    write_plan(&sql, &ctx, &path).await?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::array::Int32Array;
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::datasource::MemTable;
    use std::sync::Arc;

    /// The producer applies the GQE rules: a window DISTINCT or FILTER, which datafusion-substrait
    /// would drop, fails instead of being serialized as a plain window function.
    #[tokio::test]
    async fn modifiers_the_substrait_producer_drops_fail() {
        let ctx = create_context(vec![], None).await.unwrap();
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int32, true),
            Field::new("x", DataType::Int32, true),
        ]));
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(Int32Array::from(vec![Some(1), Some(1), None])),
                Arc::new(Int32Array::from(vec![Some(5), Some(5), Some(7)])),
            ],
        )
        .unwrap();
        let table = MemTable::try_new(schema, vec![vec![batch]]).unwrap();
        ctx.register_table("t", Arc::new(table)).unwrap();
        assert!(gqe_cli::validate::sql_to_substrait_bytes(&ctx, "SELECT sum(x) OVER (PARTITION BY k) FROM t")
            .await
            .is_ok());
        for (sql, message) in [
            (
                "SELECT sum(DISTINCT x) OVER (PARTITION BY k) FROM t",
                "GQE does not support DISTINCT in window function sum",
            ),
            (
                "SELECT sum(x) FILTER (WHERE x > 5) OVER (PARTITION BY k) FROM t",
                "GQE does not support FILTER in window function sum",
            ),
            (
                "SELECT k, count(DISTINCT x), sum(x ORDER BY k) FROM t GROUP BY k",
                "GQE does not support sum with ORDER BY",
            ),
        ] {
            let error = gqe_cli::validate::sql_to_substrait_bytes(&ctx, sql).await.unwrap_err().to_string();
            assert!(error.contains(message), "{sql}: {error}");
        }
    }

    /// F2 review r1: with a load manifest, the producer plans an L2 column as its source
    /// timestamp and writes the lowered plan; a table that the manifest lacks is an error.
    #[tokio::test]
    async fn l2_columns_are_typed_from_the_manifest() {
        let dir = std::env::temp_dir().join(format!("gqe-producer-l2-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let parquet = dir.join("cpu.parquet").to_string_lossy().to_string();
        SessionContext::new()
            .sql("SELECT CAST(1451649600000000 AS BIGINT) AS time, 1 AS v")
            .await
            .unwrap()
            .write_parquet(&parquet, datafusion::dataframe::DataFrameWriteOptions::new(), None)
            .await
            .unwrap();
        let manifest = r#"{"format": "gqe-x/load_manifest/3", "tables": [{"gqe_name": "cpu", "columns": [
            {"name": "time", "duckdb_type": "TIMESTAMP WITH TIME ZONE", "gqe_type": "BIGINT", "export_expr": "epoch_us(\"time\")", "rule": "L2"},
            {"name": "v", "duckdb_type": "BIGINT", "gqe_type": "BIGINT", "rule": null}]}]}"#;
        let types = gqe_cli::l2::L2Types::from_manifest(manifest).unwrap();
        let config = |name: &str| {
            vec![TableConfig { name: name.to_string(), file_or_directory: parquet.clone() }]
        };
        let sql = "SELECT time_bucket('3600 seconds', time) AS h, count(*) FROM cpu \
                   WHERE time >= '2016-01-01 00:00:00+00:00' AND time < '2017-01-01 00:00:00+00:00' \
                   GROUP BY h";
        let ctx = create_context(config("cpu"), Some(&types)).await.unwrap();
        gqe_cli::validate::sql_to_substrait_bytes(&ctx, sql).await.unwrap();
        // Without the manifest, time is a BIGINT: time_bucket and the string comparison fail.
        let ctx = create_context(config("cpu"), None).await.unwrap();
        assert!(gqe_cli::validate::sql_to_substrait_bytes(&ctx, sql).await.is_err());
        let Err(error) = create_context(config("other"), Some(&types)).await else {
            panic!("a table that the manifest lacks was registered");
        };
        let error = error.to_string();
        assert!(error.contains("other is not in the load manifest"), "{error}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// r10: the producer applies the SQL-text check. DataFusion's default session would plan the
    /// zoned cast exactly as the naive one; it fails instead, and no plan is written.
    #[tokio::test]
    async fn zoned_timestamps_fail() {
        let ctx = create_context(vec![], None).await.unwrap();
        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, true)]));
        let table = MemTable::try_new(schema, vec![vec![]]).unwrap();
        ctx.register_table("t", Arc::new(table)).unwrap();
        let dir = std::env::temp_dir().join(format!("gqe-producer-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (i, sql) in [
            "SELECT max(CAST('2020-07-01 12:00:00' AS TIMESTAMP WITH TIME ZONE)) FROM t",
            "SELECT max(CAST('2020-07-01 12:00:00' AS TIMESTAMPTZ)) FROM t",
            // r11: FROM-first syntax, which the producer's Generic dialect parses.
            "FROM t SELECT max(CAST('2020-07-01 12:00:00' AS TIMESTAMP WITH TIME ZONE))",
        ]
        .into_iter()
        .enumerate()
        {
            let path = dir.join(format!("zoned{i}.substrait"));
            let error = write_plan(sql, &ctx, path.to_str().unwrap())
                .await
                .unwrap_err()
                .to_string();
            assert!(error.contains("time zones are not supported"), "{sql}: {error}");
            assert!(!path.exists(), "{sql}: a plan was written");
        }
        // Control: the naive cast is written.
        let path = dir.join("naive.substrait");
        write_plan(
            "SELECT max(CAST('2020-07-01 12:00:00' AS TIMESTAMP)) FROM t",
            &ctx,
            path.to_str().unwrap(),
        )
        .await
        .unwrap();
        assert!(path.exists());
        let path = dir.join("naive-from-first.substrait");
        write_plan(
            "FROM t SELECT max(CAST('2020-07-01 12:00:00' AS TIMESTAMP))",
            &ctx,
            path.to_str().unwrap(),
        )
        .await
        .unwrap();
        assert!(path.exists());
        // A text that does not parse fails; nothing is written.
        let path = dir.join("unparsable.substrait");
        assert!(write_plan("SELECT (", &ctx, path.to_str().unwrap()).await.is_err());
        assert!(!path.exists());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// r11: the producer checks the AST that it plans, parsed in the dialect of its session
    /// (DataFusion's Generic dialect, as `SessionContext::sql` would use).
    #[tokio::test]
    async fn checks_use_the_planning_dialect() {
        let ctx = create_context(vec![], None).await.unwrap();
        let dialect = ctx.state().config().options().sql_parser.dialect;
        assert_eq!(dialect.to_string(), "generic");
        let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, true)]));
        ctx.register_table("t", Arc::new(MemTable::try_new(schema, vec![vec![]]).unwrap()))
            .unwrap();
        let zoned = "FROM t SELECT max(CAST('2020-07-01 12:00:00' AS TIMESTAMP WITH TIME ZONE))";
        // The planner itself accepts the text and plans the cast as a naive timestamp.
        assert!(ctx.sql(zoned).await.is_ok());
        let error = gqe_cli::validate::sql_to_substrait_bytes(&ctx, zoned)
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains("time zones are not supported"), "{error}");
        // With another session dialect, the producer parses in that dialect.
        ctx.state_ref().write().config_mut().options_mut().sql_parser.dialect =
            "PostgreSQL".parse().unwrap();
        let error = gqe_cli::validate::sql_to_substrait_bytes(&ctx, zoned)
            .await
            .unwrap_err()
            .to_string();
        assert!(error.contains("GQE cannot parse the SQL text"), "{error}");
    }
}
