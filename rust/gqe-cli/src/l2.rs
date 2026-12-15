/*
 * SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights
 * reserved. SPDX-License-Identifier: Apache-2.0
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

//! Planning types of the columns that the GQE-X loader converted by rule L2.
//!
//! GQE has no timestamp column type, so the loader (`export_gqe_tables.py`, rule L2) stores a
//! DuckDB `TIMESTAMP` or `TIMESTAMP WITH TIME ZONE` column as BIGINT microseconds since
//! 1970-01-01 UTC. The server reports such a column as Int64, but the SQL treats it as a
//! timestamp. With the load manifest ([`L2Types::discover`]), a planner types each L2 column
//! as its source type, `Timestamp(Microsecond)` (time zone "UTC" for a `TIMESTAMP WITH TIME
//! ZONE` source), and [`crate::timestamps::lower_timestamps`] lowers every timestamp expression
//! of the optimized plan back to the Int64 microseconds that GQE stores.

use std::collections::HashMap;
use std::sync::Arc;

use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef, TimeUnit};
use datafusion::common::{Result, plan_datafusion_err, plan_err};

/// The environment variable with the path of the GQE-X load manifest
/// (`gqe-x/load_manifest/3`).
pub const MANIFEST_ENV: &str = "GQEX_LOAD_MANIFEST";

/// The load manifest's file name in a harness job directory.
pub const MANIFEST_FILE: &str = "load_manifest.json";

/// The time zone of a column whose source is `TIMESTAMP WITH TIME ZONE`: the loader stores its
/// instant as microseconds since 1970-01-01 UTC.
pub const UTC: &str = "UTC";

/// The planning types of the L2 columns: table name -> column name -> type.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct L2Types {
    tables: HashMap<String, HashMap<String, DataType>>,
}

impl L2Types {
    /// The types of the load manifest of a run: the file named by [`MANIFEST_ENV`] if it is set,
    /// else [`MANIFEST_FILE`] in the working directory if it exists (a harness job directory),
    /// else none. Returns the path read as well.
    pub fn discover() -> Result<Option<(std::path::PathBuf, Self)>> {
        let path = match std::env::var_os(MANIFEST_ENV) {
            Some(path) => std::path::PathBuf::from(path),
            None => {
                let path = std::path::PathBuf::from(MANIFEST_FILE);
                if !path.exists() {
                    return Ok(None);
                }
                path
            }
        };
        Self::from_path(&path).map(|types| Some((path, types)))
    }

    /// The types of the load manifest at `path`.
    pub fn from_path(path: &std::path::Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| {
            plan_datafusion_err!("GQE cannot read the load manifest {}: {e}", path.display())
        })?;
        Self::from_manifest(&text)
            .map_err(|e| plan_datafusion_err!("load manifest {}: {e}", path.display()))
    }

    /// The types of the L2 columns of a load manifest's JSON text.
    pub fn from_manifest(text: &str) -> Result<Self> {
        let manifest: serde_json::Value = serde_json::from_str(text)
            .map_err(|e| plan_datafusion_err!("GQE cannot parse the load manifest: {e}"))?;
        let Some(tables) = manifest.get("tables").and_then(|t| t.as_array()) else {
            return plan_err!("the load manifest has no table list");
        };
        let mut types = L2Types::default();
        for table in tables {
            let Some(name) = table.get("gqe_name").and_then(|n| n.as_str()) else {
                return plan_err!("a table of the load manifest has no gqe_name");
            };
            let Some(columns) = table.get("columns").and_then(|c| c.as_array()) else {
                return plan_err!("table {name} of the load manifest has no column list");
            };
            for column in columns {
                if column.get("rule").and_then(|r| r.as_str()) != Some("L2") {
                    continue;
                }
                let text = |key: &str| column.get(key).and_then(|v| v.as_str());
                let Some(column_name) = text("name") else {
                    return plan_err!("an L2 column of table {name} has no name");
                };
                let Some(source) = text("duckdb_type") else {
                    return plan_err!(
                        "the load manifest lacks the source type of L2 column {name}.{column_name}"
                    );
                };
                if text("gqe_type") != Some("BIGINT") {
                    return plan_err!(
                        "L2 column {name}.{column_name} is not stored as BIGINT in the load manifest"
                    );
                }
                let data_type = match source.to_ascii_uppercase().as_str() {
                    "TIMESTAMP" => DataType::Timestamp(TimeUnit::Microsecond, None),
                    "TIMESTAMP WITH TIME ZONE" | "TIMESTAMPTZ" => {
                        DataType::Timestamp(TimeUnit::Microsecond, Some(UTC.into()))
                    }
                    other => {
                        return plan_err!(
                            "GQE cannot plan L2 column {name}.{column_name} of source type \
                             {other}: only TIMESTAMP and TIMESTAMP WITH TIME ZONE are typed"
                        );
                    }
                };
                types
                    .tables
                    .entry(name.to_string())
                    .or_default()
                    .insert(column_name.to_string(), data_type);
            }
        }
        Ok(types)
    }

    /// Whether no column is typed.
    pub fn is_empty(&self) -> bool {
        self.tables.is_empty()
    }

    /// The planning schema of table `table`, whose server schema is `schema`: each L2 column with
    /// its source type. An L2 column that the table lacks, or that is not Int64, is an error.
    pub fn planning_schema(&self, table: &str, schema: &Schema) -> Result<SchemaRef> {
        let Some(columns) = self.tables.get(table) else {
            return Ok(Arc::new(schema.clone()));
        };
        for (name, _) in columns {
            match schema.field_with_name(name) {
                Ok(field) if field.data_type() == &DataType::Int64 => {}
                Ok(field) => {
                    return plan_err!(
                        "L2 column {table}.{name} is {} on the server, not BIGINT",
                        field.data_type()
                    );
                }
                Err(_) => return plan_err!("the server's table {table} has no L2 column {name}"),
            }
        }
        let fields: Vec<Field> = schema
            .fields()
            .iter()
            .map(|f| match columns.get(f.name()) {
                Some(t) => f.as_ref().clone().with_data_type(t.clone()),
                None => f.as_ref().clone(),
            })
            .collect();
        Ok(Arc::new(Schema::new_with_metadata(fields, schema.metadata().clone())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MANIFEST: &str = r#"{"format": "gqe-x/load_manifest/3", "tables": [
        {"gqe_name": "cpu", "columns": [
            {"name": "time", "duckdb_type": "TIMESTAMP WITH TIME ZONE", "gqe_type": "BIGINT", "rule": "L2"},
            {"name": "tags_id", "duckdb_type": "INTEGER", "gqe_type": "INTEGER", "rule": null}]},
        {"gqe_name": "books", "columns": [
            {"name": "timestamp", "duckdb_type": "TIMESTAMP", "gqe_type": "BIGINT", "rule": "L2"},
            {"name": "n", "duckdb_type": "BIGINT", "gqe_type": "BIGINT", "rule": null}]}]}"#;

    fn schema(fields: &[(&str, DataType)]) -> Schema {
        Schema::new(fields.iter().map(|(n, t)| Field::new(*n, t.clone(), true)).collect::<Vec<_>>())
    }

    #[test]
    fn l2_columns_get_their_source_types() {
        let types = L2Types::from_manifest(MANIFEST).unwrap();
        let cpu = types
            .planning_schema("cpu", &schema(&[("time", DataType::Int64), ("tags_id", DataType::Int32)]))
            .unwrap();
        assert_eq!(
            cpu.field(0).data_type(),
            &DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into()))
        );
        assert_eq!(cpu.field(1).data_type(), &DataType::Int32);
        let books = types
            .planning_schema("books", &schema(&[("timestamp", DataType::Int64), ("n", DataType::Int64)]))
            .unwrap();
        assert_eq!(books.field(0).data_type(), &DataType::Timestamp(TimeUnit::Microsecond, None));
        assert_eq!(books.field(1).data_type(), &DataType::Int64);
        // A table without L2 columns is unchanged.
        let other = schema(&[("time", DataType::Int64)]);
        assert_eq!(types.planning_schema("tags", &other).unwrap().as_ref(), &other);
    }

    #[test]
    fn inconsistent_manifests_are_errors() {
        let missing = MANIFEST.replace(r#""duckdb_type": "TIMESTAMP WITH TIME ZONE", "#, "");
        let error = L2Types::from_manifest(&missing).unwrap_err().to_string();
        assert!(error.contains("lacks the source type of L2 column cpu.time"), "{error}");
        let time = MANIFEST.replace(r#""duckdb_type": "TIMESTAMP", "#, r#""duckdb_type": "TIME", "#);
        let error = L2Types::from_manifest(&time).unwrap_err().to_string();
        assert!(error.contains("books.timestamp of source type TIME"), "{error}");
        assert!(L2Types::from_manifest("{}").is_err());
        assert!(L2Types::from_manifest("not json").is_err());
        let types = L2Types::from_manifest(MANIFEST).unwrap();
        let error = types
            .planning_schema("cpu", &schema(&[("time", DataType::Utf8)]))
            .unwrap_err()
            .to_string();
        assert!(error.contains("not BIGINT"), "{error}");
        let error =
            types.planning_schema("cpu", &schema(&[("x", DataType::Int64)])).unwrap_err().to_string();
        assert!(error.contains("has no L2 column time"), "{error}");
    }
}
