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

/// Set (to any value) to run the gqe-cli and producer binaries without a load manifest, for
/// workloads without loader rules (no L2 column). Without it they require one
/// ([`L2Types::for_run`]).
pub const NO_MANIFEST_ENV: &str = "GQEX_NO_LOAD_MANIFEST";

/// The system tables that every GQE server registers at startup (the node manager's statistics
/// tables, `include/gqe/node_manager/stats_tables.hpp`: `table_stats_table_name` and
/// `column_stats_table_name`). Discovery returns them with the loaded tables. They are not loaded
/// by the manifest, so the manifest checks skip exactly these names; they are planned as before
/// (with their server types).
pub const GQE_SYSTEM_TABLES: [&str; 2] = ["_gqe_table_stats", "_gqe_column_stats"];

/// Whether `table` is one of [`GQE_SYSTEM_TABLES`] (exact names).
pub fn is_system_table(table: &str) -> bool {
    GQE_SYSTEM_TABLES.contains(&table)
}

/// The prefix of the parquet staging tables that GQE registers for every COPY and never removes
/// (`src/logical/from_substrait.cpp`, Write relation:
/// `std::format("__pq_{}_{}", cmd.table_name, temp_table_counter.fetch_add(1))`, a process-wide
/// `std::atomic<uint64_t>` counter). Discovery lists them with the user's tables.
pub const COPY_STAGING_PREFIX: &str = "__pq_";

/// The destination table of a COPY staging table `__pq_<table>_<n>`: `<table>` if the name has
/// exactly that form, with `<n>` a decimal u64 as `std::format` writes it (no sign, no leading
/// zero). The counter is the last `_` field, so `<table>` may itself contain `_`.
pub fn copy_staging_target(table: &str) -> Option<&str> {
    let rest = table.strip_prefix(COPY_STAGING_PREFIX)?;
    let (target, n) = rest.rsplit_once('_')?;
    let canonical = !n.is_empty()
        && n.bytes().all(|b| b.is_ascii_digit())
        && (n == "0" || !n.starts_with('0'))
        && n.parse::<u64>().is_ok();
    (canonical && !target.is_empty()).then_some(target)
}

/// The time zone of a column whose source is `TIMESTAMP WITH TIME ZONE`: the loader stores its
/// instant as microseconds since 1970-01-01 UTC.
pub const UTC: &str = "UTC";

/// The load manifest formats whose column entries [`L2Types`] reads.
const FORMATS: [&str; 2] = ["gqe-x/load_manifest/1", "gqe-x/load_manifest/3"];

/// The rules of the loader; `null` is a column loaded unchanged.
const RULES: [&str; 3] = ["L1", "L2", "L3"];

/// The tables of a load manifest: table name -> column names, and the planning types of the L2
/// columns: table name -> column name -> type.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct L2Types {
    columns: HashMap<String, Vec<String>>,
    tables: HashMap<String, HashMap<String, DataType>>,
    /// The source of every column: table name -> column name -> (DuckDB type (uppercase), load
    /// rule (`L1`, `L2`, `L3` or `none`), GQE type (uppercase)). The server advertises DOUBLE and
    /// loader-converted (rule L1) DECIMAL columns as DECIMAL(15, 2) whatever their source type, so
    /// the policies of new shapes read the source from the planning schema
    /// ([`crate::guard::SOURCE_TYPE_KEY`], [`crate::guard::LOAD_RULE_KEY`],
    /// [`crate::guard::GQE_TYPE_KEY`]), and only it.
    sources: HashMap<String, HashMap<String, (String, String, String)>>,
    /// F19 (MLFE): the two-part DuckDB name of a table, by its GQE name, when the manifest's
    /// `duckdb_ident` is `schema."table"` (or `schema.table`) and its `gqe_name` is
    /// `schema_table`: `train_order` -> (`train`, `order`). See [`L2Types::qualified_names`].
    qualified: HashMap<String, (String, String)>,
    /// F20a: the parts and COPY sources of each table that lists them
    /// ([`crate::data_bounds::TableData`]), carried on its L2 fields for the range proof of
    /// `date_trunc` and `time_bucket`.
    data: HashMap<String, crate::data_bounds::TableData>,
}

/// The (schema, table) of a two-part DuckDB identifier `schema."table"` or `schema.table` whose
/// table part is quoted or a plain identifier, if `gqe_name` is exactly `schema_table` (the
/// loader's naming), else `None`.
fn qualified_name(duckdb_ident: &str, gqe_name: &str) -> Option<(String, String)> {
    let (schema, table) = duckdb_ident.split_once('.')?;
    let plain = |s: &str| {
        !s.is_empty()
            && s.chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
            && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
    };
    let table = match table.strip_prefix('"').and_then(|t| t.strip_suffix('"')) {
        Some(quoted) if !quoted.contains('"') => quoted,
        Some(_) => return None,
        None => table,
    };
    (plain(schema) && plain(table) && gqe_name == format!("{schema}_{table}"))
        .then(|| (schema.to_string(), table.to_string()))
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

    /// [`L2Types::discover`], where a missing manifest is an error: for clients of a GQE-X run,
    /// which loads every table by the manifest.
    pub fn require() -> Result<(std::path::PathBuf, Self)> {
        match Self::discover()? {
            Some(found) => Ok(found),
            None => plan_err!(
                "GQE-X needs the load manifest: set {MANIFEST_ENV} or run in the job directory \
                 that holds {MANIFEST_FILE}"
            ),
        }
    }

    /// The types for a binary run (gqe-cli, the producer): [`L2Types::require`], unless
    /// [`NO_MANIFEST_ENV`] is set, which plans every column with its stored type. Without the
    /// manifest an L2 column is a plain BIGINT, so the binaries fail closed rather than plan it so
    /// by accident.
    pub fn for_run() -> Result<Option<Self>> {
        if std::env::var_os(NO_MANIFEST_ENV).is_some() {
            if std::env::var_os(MANIFEST_ENV).is_some() {
                return plan_err!("set either {MANIFEST_ENV} or {NO_MANIFEST_ENV}, not both");
            }
            return Ok(None);
        }
        Self::require().map(|(_, types)| Some(types))
    }

    /// The types of the load manifest at `path`.
    pub fn from_path(path: &std::path::Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| {
            plan_datafusion_err!("GQE cannot read the load manifest {}: {e}", path.display())
        })?;
        Self::from_manifest(&text)
            .map_err(|e| plan_datafusion_err!("load manifest {}: {e}", path.display()))
    }

    /// The tables and L2 types of a load manifest's JSON text. The manifest must be unambiguous:
    /// a known format, unique table and column names, a known rule (or null) on every column,
    /// rule L2 on exactly the TIMESTAMP and TIMESTAMP WITH TIME ZONE columns and on the columns
    /// exported with `epoch_us`, each stored as BIGINT. Anything else is an error.
    pub fn from_manifest(text: &str) -> Result<Self> {
        let manifest: serde_json::Value = serde_json::from_str(text)
            .map_err(|e| plan_datafusion_err!("GQE cannot parse the load manifest: {e}"))?;
        // serde_json keeps the last of duplicate keys; the manifest must not have any.
        check_unique_keys(text)?;
        let format = manifest.get("format").and_then(|f| f.as_str());
        if !format.is_some_and(|f| FORMATS.contains(&f)) {
            return plan_err!("the load manifest has format {format:?}, not one of {FORMATS:?}");
        }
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
            if types.columns.contains_key(name) {
                return plan_err!("the load manifest lists table {name} twice");
            }
            // GQE's own names: its statistics tables and COPY's staging tables.
            if is_system_table(name) || name.starts_with(COPY_STAGING_PREFIX) {
                return plan_err!("the load manifest names table {name}, which is a GQE table name");
            }
            let mut names = vec![];
            for column in columns {
                let text = |key: &str| column.get(key).and_then(|v| v.as_str());
                let Some(column_name) = text("name") else {
                    return plan_err!("a column of table {name} has no name");
                };
                if names.iter().any(|n| n == column_name) {
                    return plan_err!("the load manifest lists column {name}.{column_name} twice");
                }
                names.push(column_name.to_string());
                let rule = match column.get("rule") {
                    Some(serde_json::Value::Null) => None,
                    Some(serde_json::Value::String(r)) if RULES.contains(&r.as_str()) => {
                        Some(r.as_str())
                    }
                    other => {
                        return plan_err!(
                            "column {name}.{column_name} has rule {other:?}, not null or one of \
                             {RULES:?}"
                        );
                    }
                };
                let Some(source) = text("duckdb_type") else {
                    return plan_err!(
                        "the load manifest lacks the source type of column {name}.{column_name}"
                    );
                };
                let source = source.to_ascii_uppercase();
                let timestamp = match source.as_str() {
                    "TIMESTAMP" => Some(DataType::Timestamp(TimeUnit::Microsecond, None)),
                    "TIMESTAMP WITH TIME ZONE" | "TIMESTAMPTZ" => {
                        Some(DataType::Timestamp(TimeUnit::Microsecond, Some(UTC.into())))
                    }
                    _ => None,
                };
                let export = text("export_expr");
                let epoch = export.is_some_and(|e| e.contains("epoch_"));
                // The loader reads the column under its source name (`EventTime` for
                // ClickBench's `eventtime`).
                let source_name = match column.get("source_name") {
                    None => column_name,
                    Some(serde_json::Value::String(n)) => n.as_str(),
                    Some(other) => {
                        return plan_err!(
                            "column {name}.{column_name} has source_name {other}, not a string"
                        );
                    }
                };
                // The loader names each column by its lowercased source name (export_gqe_tables:
                // `"name": name.lower(), "source_name": name`; the campaign verifier checks it), so
                // a column cannot take another column's source, type or zone.
                if column_name != source_name.to_lowercase() {
                    return plan_err!(
                        "column {name}.{column_name} has source_name {source_name:?}: the loader \
                         names a column by its lowercased source name"
                    );
                }
                let quoted = format!("\"{}\"", source_name.replace('"', "\"\""));
                // Every column whose manifest entry is complete and consistent carries its source:
                // the policies of new shapes read only it (GQE stores DOUBLE and rule-L1 DECIMAL
                // columns as FLOAT64, which the server advertises as DECIMAL(15, 2); Codex
                // framework r2). A column without a GQE type, or an L1 column not exported as
                // the DOUBLE cast of its own source column, carries none (Codex framework r4).
                let gqe_type = text("gqe_type").unwrap_or("").to_ascii_uppercase();
                let consistent = match rule {
                    Some("L1") => {
                        gqe_type == "DOUBLE"
                            && export == Some(format!("CAST({quoted} AS DOUBLE)").as_str())
                    }
                    _ => true,
                };
                if !gqe_type.is_empty() && consistent {
                    types.sources.entry(name.to_string()).or_default().insert(
                        column_name.to_string(),
                        (source.clone(), rule.unwrap_or("none").to_string(), gqe_type),
                    );
                }
                let temporal = source.starts_with("TIME") || source.starts_with("INTERVAL");
                match (rule, timestamp) {
                    (Some("L2"), Some(data_type)) => {
                        if text("gqe_type") != Some("BIGINT") {
                            return plan_err!(
                                "L2 column {name}.{column_name} is not stored as BIGINT in the \
                                 load manifest"
                            );
                        }
                        // Exactly the microseconds since 1970-01-01 (UTC for a TIMESTAMP WITH
                        // TIME ZONE) of the source column itself.
                        let expected = format!("epoch_us({quoted})");
                        if export != Some(expected.as_str()) {
                            return plan_err!(
                                "L2 column {name}.{column_name} is exported as {export:?}, not \
                                 {expected}: GQE plans it as microseconds of its source column"
                            );
                        }
                        if let Some(parquet) = column.get("parquet_type") {
                            if parquet.as_str() != Some("int64") {
                                return plan_err!(
                                    "L2 column {name}.{column_name} has parquet_type {parquet}, \
                                     not int64"
                                );
                            }
                        }
                        types
                            .tables
                            .entry(name.to_string())
                            .or_default()
                            .insert(column_name.to_string(), data_type);
                    }
                    (Some("L2"), None) => {
                        return plan_err!(
                            "GQE cannot plan L2 column {name}.{column_name} of source type \
                             {source}: only TIMESTAMP and TIMESTAMP WITH TIME ZONE are typed"
                        );
                    }
                    _ if temporal || epoch => {
                        return plan_err!(
                            "column {name}.{column_name} ({source}) lacks rule L2 in the load \
                             manifest"
                        );
                    }
                    // A column without a rule is the source column, unchanged.
                    (None, _) if export.is_some_and(|e| e != quoted) => {
                        return plan_err!(
                            "column {name}.{column_name} has no rule but is exported as \
                             {export:?}, not {quoted}"
                        );
                    }
                    _ => {}
                }
            }
            if let Some(qualified) = table
                .get("duckdb_ident")
                .and_then(|i| i.as_str())
                .and_then(|ident| qualified_name(ident, name))
            {
                types.qualified.insert(name.to_string(), qualified);
            }
            if let Some(data) = crate::data_bounds::TableData::from_manifest_table(name, table) {
                types.data.insert(name.to_string(), data);
            }
            types.columns.insert(name.to_string(), names);
        }
        Ok(types)
    }

    /// F19 (MLFE): every manifest table with a two-part DuckDB name, as (GQE name, schema,
    /// table), sorted by GQE name. The benchmark SQL names these tables `train."order"`; the
    /// loader stored them as `train_order`.
    pub fn qualified_names(&self) -> Vec<(&str, &str, &str)> {
        let mut names: Vec<_> = self
            .qualified
            .iter()
            .map(|(gqe, (schema, table))| (gqe.as_str(), schema.as_str(), table.as_str()))
            .collect();
        names.sort();
        names
    }

    /// Whether no column is typed.
    pub fn is_empty(&self) -> bool {
        self.tables.is_empty()
    }

    /// Checks that each table on the server (name, schema) is one of the manifest's tables, with
    /// its columns, or one of GQE's own tables ([`L2Types::server_table`]). Manifest tables that are not on the server yet are
    /// fine: the harness loads one table at a time and counts its rows before loading the next,
    /// and `strict_run.verify_load` checks completeness after loading (a missing table also fails
    /// planning).
    pub fn check_loaded<'a>(
        &self,
        server: impl IntoIterator<Item = (&'a str, &'a Schema)>,
    ) -> Result<()> {
        for (table, schema) in server {
            self.server_table(table, schema)?;
        }
        Ok(())
    }

    /// Checks a table that the server lists against the manifest and returns its planning
    /// schema, or `None` for a table that is not planned:
    /// - GQE's [`GQE_SYSTEM_TABLES`] keep their server types (planned as at f151f8f);
    /// - a manifest table must have the manifest's columns ([`L2Types::check_table`]);
    /// - a COPY staging table `__pq_<table>_<n>` ([`copy_staging_target`]) must stage a manifest
    ///   table, with that table's columns (COPY sends the destination's columns); it is not
    ///   planned (`None`);
    /// - any other table is an error.
    pub fn server_table(&self, table: &str, schema: &Schema) -> Result<Option<SchemaRef>> {
        if is_system_table(table) {
            return Ok(Some(Arc::new(schema.clone())));
        }
        if self.columns.contains_key(table) {
            self.check_table(table, schema)?;
            return self.planning_schema(table, schema).map(Some);
        }
        if let Some(target) = copy_staging_target(table) {
            if !self.columns.contains_key(target) {
                return plan_err!(
                    "the loaded table {table} stages a COPY into {target}, which is not in the load \
                     manifest"
                );
            }
            return match self.check_table(target, schema) {
                Ok(()) => Ok(None),
                Err(error) => plan_err!("the COPY staging table {table} does not match {target}: {error}"),
            };
        }
        plan_err!("the loaded table {table} is not in the load manifest")
    }

    /// Checks that the loaded table `table` is in the manifest with the manifest's columns, and
    /// that each of its L2 columns is BIGINT.
    pub fn check_table(&self, table: &str, schema: &Schema) -> Result<()> {
        let Some(columns) = self.columns.get(table) else {
            return plan_err!("the loaded table {table} is not in the load manifest");
        };
        let mut names: Vec<&str> = schema.fields().iter().map(|f| f.name().as_str()).collect();
        let mut expected: Vec<&str> = columns.iter().map(String::as_str).collect();
        names.sort_unstable();
        expected.sort_unstable();
        if names != expected {
            return plan_err!(
                "the loaded table {table} has columns {names:?}, the load manifest {expected:?}"
            );
        }
        self.planning_schema(table, schema).map(|_| ())
    }

    /// The planning schema of table `table`, whose server schema is `schema`: each L2 column with
    /// its source type. An L2 column that the table lacks, or that is not Int64, is an error.
    /// F19 (MLFE): a table with a two-part DuckDB name ([`L2Types::qualified_names`]) carries it
    /// in the schema metadata ([`QUALIFIED_SCHEMA_KEY`], [`QUALIFIED_TABLE_KEY`]), for
    /// [`register_qualified_names`]; these keys of the server's schema are dropped.
    pub fn planning_schema(&self, table: &str, schema: &Schema) -> Result<SchemaRef> {
        let mut metadata = schema.metadata().clone();
        metadata.remove(QUALIFIED_SCHEMA_KEY);
        metadata.remove(QUALIFIED_TABLE_KEY);
        metadata.remove(QUALIFIED_TOKEN_KEY);
        if let Some((qualified_schema, qualified_table)) = self.qualified.get(table) {
            metadata.insert(QUALIFIED_SCHEMA_KEY.to_string(), qualified_schema.clone());
            metadata.insert(QUALIFIED_TABLE_KEY.to_string(), qualified_table.clone());
            metadata.insert(
                QUALIFIED_TOKEN_KEY.to_string(),
                qualified_token().to_string(),
            );
        }
        let sources = self.sources.get(table);
        let empty = HashMap::new();
        let columns = match (self.tables.get(table), sources) {
            (None, None) => {
                return Ok(Arc::new(Schema::new_with_metadata(
                    schema.fields().clone(),
                    metadata,
                )));
            }
            (columns, _) => columns.unwrap_or(&empty),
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
            .map(|f| {
                let field = match columns.get(f.name()) {
                    Some(t) => {
                        let mut field = f.as_ref().clone().with_data_type(t.clone());
                        // F20a: the table's parts, for a bound of the L2 column's values.
                        let mut metadata = field.metadata().clone();
                        metadata.remove(crate::data_bounds::DATA_KEY);
                        metadata.remove(crate::data_bounds::DATA_TOKEN_KEY);
                        if let Some(data) = self.data.get(table) {
                            metadata.insert(
                                crate::data_bounds::DATA_KEY.to_string(),
                                data.metadata_value(f.name()),
                            );
                            metadata.insert(
                                crate::data_bounds::DATA_TOKEN_KEY.to_string(),
                                data_token(),
                            );
                        }
                        field = field.with_metadata(metadata);
                        field
                    }
                    None => f.as_ref().clone(),
                };
                match sources.and_then(|s| s.get(f.name())) {
                    Some((source, rule, gqe_type)) => {
                        let mut metadata = field.metadata().clone();
                        metadata.insert(crate::guard::SOURCE_TYPE_KEY.to_string(), source.clone());
                        metadata.insert(crate::guard::LOAD_RULE_KEY.to_string(), rule.clone());
                        metadata.insert(crate::guard::GQE_TYPE_KEY.to_string(), gqe_type.clone());
                        field.with_metadata(metadata)
                    }
                    None => field,
                }
            })
            .collect();
        Ok(Arc::new(Schema::new_with_metadata(fields, metadata)))
    }
}

/// F19 (MLFE): the schema metadata key of a planning schema ([`L2Types::planning_schema`]) with
/// the schema part of the table's two-part DuckDB name (`train` of `train."order"`).
pub const QUALIFIED_SCHEMA_KEY: &str = "gqex.duckdb_schema";

/// F19 (MLFE): the schema metadata key with the table part of the two-part DuckDB name (`order`).
pub const QUALIFIED_TABLE_KEY: &str = "gqex.duckdb_table";

/// F19 (MLFE, Codex F19a r2 #5): the schema metadata key with this process's token
/// ([`qualified_token`]): only a planning schema made by [`L2Types::planning_schema`] from the
/// manifest has it, so metadata from elsewhere (a server schema, or any table registered without
/// the manifest) is not trusted.
const QUALIFIED_TOKEN_KEY: &str = "gqex.duckdb_name_token";

/// A random token, fixed for the process, that marks the two-part names of the manifest.
fn qualified_token() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    static TOKEN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *TOKEN.get_or_init(|| {
        let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
        hasher.write_u64(std::process::id().into());
        hasher.finish()
    })
}

/// F20a: this process's token as the value of [`crate::data_bounds::DATA_TOKEN_KEY`].
pub(crate) fn data_token() -> String {
    qualified_token().to_string()
}

/// F19 (MLFE): registers, for every table of `ctx`'s default schema whose planning schema carries
/// a two-part DuckDB name of the manifest ([`L2Types::planning_schema`], with this process's
/// token) and whose name is exactly
/// `schema_table`, the two-part name `schema.table` as a view whose plan is the scan of that
/// table. Name resolution only: the SQL keeps `train."order"`, the plan reads the loaded table
/// `train_order` (and its Substrait names it so), with the same planning schema.
///
/// Every planning path calls it ([`crate::validate::plan_statement`]), so a client that registers
/// the server's tables with their planning schemas (gqe-cli, gqe-batch-client) needs no call of
/// its own. It is idempotent: a name already registered is left as it is, and a context built
/// again after rediscovery is aliased again.
pub async fn register_qualified_names(ctx: &datafusion::prelude::SessionContext) -> Result<()> {
    use datafusion::catalog::{MemorySchemaProvider, TableProvider};
    use datafusion::common::TableReference;
    let options = ctx.state().config().options().catalog.clone();
    let Some(catalog) = ctx.catalog(&options.default_catalog) else {
        return Ok(());
    };
    let Some(default_schema) = catalog.schema(&options.default_schema) else {
        return Ok(());
    };
    let mut names = default_schema.table_names();
    names.sort();
    for gqe in names {
        let Some(provider) = default_schema.table(&gqe).await? else {
            continue;
        };
        let table_schema = provider.schema();
        let (Some(schema), Some(table), Some(token)) = (
            table_schema.metadata().get(QUALIFIED_SCHEMA_KEY),
            table_schema.metadata().get(QUALIFIED_TABLE_KEY),
            table_schema.metadata().get(QUALIFIED_TOKEN_KEY),
        ) else {
            continue;
        };
        if *token != qualified_token().to_string() {
            continue;
        }
        if gqe != format!("{schema}_{table}") || schema == &options.default_schema {
            continue;
        }
        if catalog.schema(schema).is_none() {
            catalog.register_schema(schema, Arc::new(MemorySchemaProvider::new()))?;
        }
        let reference = TableReference::partial(schema.as_str(), table.as_str());
        if ctx.table_exist(reference.clone())? {
            continue;
        }
        let plan = ctx
            .table(TableReference::bare(gqe.as_str()))
            .await?
            .into_unoptimized_plan();
        let view: Arc<dyn TableProvider> =
            Arc::new(datafusion::catalog::view::ViewTable::new(plan, None));
        ctx.register_table(reference, view)?;
    }
    Ok(())
}

/// Rejects a JSON text in which an object has the same key twice (after unescaping). The text
/// is already known to be valid JSON.
fn check_unique_keys(text: &str) -> Result<()> {
    // One entry per open object or array: the keys seen (objects) and whether a key comes next.
    let mut stack: Vec<Option<(std::collections::HashSet<String>, bool)>> = vec![];
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'{' => stack.push(Some((Default::default(), true))),
            b'[' => stack.push(None),
            b'}' | b']' => {
                stack.pop();
            }
            b',' => {
                if let Some(Some((_, expecting_key))) = stack.last_mut() {
                    *expecting_key = true;
                }
            }
            b'"' => {
                let start = i;
                i += 1;
                while bytes[i] != b'"' {
                    i += if bytes[i] == b'\\' { 2 } else { 1 };
                }
                if let Some(Some((keys, expecting_key))) = stack.last_mut() {
                    if *expecting_key {
                        let key: String = serde_json::from_str(&text[start..=i]).map_err(|e| {
                            plan_datafusion_err!("GQE cannot parse the load manifest: {e}")
                        })?;
                        if !keys.insert(key.clone()) {
                            return plan_err!("the load manifest has the key {key:?} twice in an object");
                        }
                        *expecting_key = false;
                    }
                }
            }
            _ => {}
        }
        i += 1;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const MANIFEST: &str = r#"{"format": "gqe-x/load_manifest/3", "tables": [
        {"gqe_name": "cpu", "columns": [
            {"name": "time", "duckdb_type": "TIMESTAMP WITH TIME ZONE", "gqe_type": "BIGINT", "export_expr": "epoch_us(\"time\")", "rule": "L2"},
            {"name": "tags_id", "duckdb_type": "INTEGER", "gqe_type": "INTEGER", "rule": null}]},
        {"gqe_name": "books", "columns": [
            {"name": "timestamp", "source_name": "Timestamp", "duckdb_type": "TIMESTAMP", "gqe_type": "BIGINT", "parquet_type": "int64", "export_expr": "epoch_us(\"Timestamp\")", "rule": "L2"},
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

    /// Every column carries its manifest source type as field metadata: the server advertises
    /// FLOAT64 columns as DECIMAL(15, 2), whatever their source (Codex F13 r3, framework r2).
    #[test]
    fn l1_columns_carry_their_source_types() {
        use crate::guard::{GQE_TYPE_KEY, LOAD_RULE_KEY, SOURCE_TYPE_KEY};
        let manifest = r#"{"format": "gqe-x/load_manifest/3", "tables": [
            {"gqe_name": "sales", "columns": [
                {"name": "price", "duckdb_type": "DECIMAL(18,2)", "gqe_type": "DOUBLE", "export_expr": "CAST(\"price\" AS DOUBLE)", "rule": "L1"},
                {"name": "big", "duckdb_type": "HUGEINT", "gqe_type": "DOUBLE", "export_expr": "CAST(\"big\" AS DOUBLE)", "rule": "L1"},
                {"name": "x", "duckdb_type": "DOUBLE", "gqe_type": "DOUBLE", "rule": null},
                {"name": "n", "duckdb_type": "BIGINT", "gqe_type": "BIGINT", "rule": null}]}]}"#;
        let types = L2Types::from_manifest(manifest).unwrap();
        let server = schema(&[
            ("price", DataType::Decimal128(15, 2)),
            ("big", DataType::Decimal128(15, 2)),
            ("x", DataType::Decimal128(15, 2)),
            ("n", DataType::Int64),
        ]);
        let planned = types.planning_schema("sales", &server).unwrap();
        let source = |i: usize| planned.field(i).metadata().get(SOURCE_TYPE_KEY).cloned();
        assert_eq!(source(0).as_deref(), Some("DECIMAL(18,2)"));
        assert_eq!(source(1).as_deref(), Some("HUGEINT"));
        assert_eq!(source(2).as_deref(), Some("DOUBLE"));
        assert_eq!(source(3).as_deref(), Some("BIGINT"));
        let key = |i: usize, key: &str| planned.field(i).metadata().get(key).cloned();
        assert_eq!(key(0, LOAD_RULE_KEY).as_deref(), Some("L1"));
        assert_eq!(key(0, GQE_TYPE_KEY).as_deref(), Some("DOUBLE"));
        assert_eq!(key(3, LOAD_RULE_KEY).as_deref(), Some("none"));
        assert_eq!(key(3, GQE_TYPE_KEY).as_deref(), Some("BIGINT"));
        assert_eq!(planned.field(0).data_type(), &DataType::Decimal128(15, 2));
        // A table that the manifest does not list is unchanged.
        let other = schema(&[("time", DataType::Int64)]);
        assert_eq!(types.planning_schema("other", &other).unwrap().as_ref(), &other);
        // Codex framework r4: an entry without a GQE type, or an L1 column exported from another
        // column, or not exported, carries no source.
        let manifest = r#"{"format": "gqe-x/load_manifest/3", "tables": [
            {"gqe_name": "sales", "columns": [
                {"name": "a", "duckdb_type": "DECIMAL(7,2)", "gqe_type": "DOUBLE", "export_expr": "CAST(\"b\" AS DOUBLE)", "rule": "L1"},
                {"name": "b", "duckdb_type": "DECIMAL(7,2)", "gqe_type": "DOUBLE", "rule": "L1"},
                {"name": "n", "duckdb_type": "BIGINT", "rule": null}]}]}"#;
        let types = L2Types::from_manifest(manifest).unwrap();
        let server = schema(&[
            ("a", DataType::Decimal128(15, 2)),
            ("b", DataType::Decimal128(15, 2)),
            ("n", DataType::Int64),
        ]);
        let planned = types.planning_schema("sales", &server).unwrap();
        for i in 0..3 {
            assert!(planned.field(i).metadata().is_empty(), "{i}");
        }
    }

    #[test]
    fn inconsistent_manifests_are_errors() {
        let error = |text: &str| L2Types::from_manifest(text).unwrap_err().to_string();
        // Codex r3: two columns swapping their sources (with matching exports and zones).
        let pair = |ts: &str, tz: &str| {
            format!(
                r#"{{"format": "gqe-x/load_manifest/3", "tables": [{{"gqe_name": "trades", "columns": [
                {{"name": "ts", "source_name": "{ts}", "duckdb_type": "{}", "gqe_type": "BIGINT", "export_expr": "epoch_us(\"{ts}\")", "rule": "L2"}},
                {{"name": "tz", "source_name": "{tz}", "duckdb_type": "{}", "gqe_type": "BIGINT", "export_expr": "epoch_us(\"{tz}\")", "rule": "L2"}}]}}]}}"#,
                if ts == "ts" { "TIMESTAMP" } else { "TIMESTAMP WITH TIME ZONE" },
                if tz == "tz" { "TIMESTAMP WITH TIME ZONE" } else { "TIMESTAMP" },
            )
        };
        L2Types::from_manifest(&pair("ts", "tz")).unwrap();
        L2Types::from_manifest(&pair("TS", "Tz")).unwrap();
        assert!(error(&pair("tz", "ts")).contains("column trades.ts has source_name \"tz\""), "{}", error(&pair("tz", "ts")));
        let unlowered = MANIFEST.replace(r#""name": "timestamp""#, r#""name": "Timestamp""#);
        assert!(error(&unlowered).contains("lowercased source name"), "{}", error(&unlowered));
        let missing = MANIFEST.replace(r#""duckdb_type": "TIMESTAMP WITH TIME ZONE", "#, "");
        assert!(error(&missing).contains("lacks the source type of column cpu.time"));
        let time = MANIFEST.replace(r#""duckdb_type": "TIMESTAMP", "#, r#""duckdb_type": "TIME", "#);
        assert!(error(&time).contains("books.timestamp of source type TIME"));
        // A timestamp without rule L2, or with an unknown rule.
        let untagged = MANIFEST.replacen(r#""rule": "L2""#, r#""rule": null"#, 1);
        assert!(error(&untagged).contains("cpu.time (TIMESTAMP WITH TIME ZONE) lacks rule L2"), "{}", error(&untagged));
        let unknown = MANIFEST.replacen(r#""rule": "L2""#, r#""rule": "l2""#, 1);
        assert!(error(&unknown).contains("has rule"));
        let no_rule = MANIFEST.replacen(r#", "rule": "L2""#, "", 1);
        assert!(error(&no_rule).contains("has rule None"));
        // An epoch export without rule L2.
        let epoch = MANIFEST.replace(
            r#"{"name": "n", "duckdb_type": "BIGINT", "gqe_type": "BIGINT", "rule": null}"#,
            r#"{"name": "n", "duckdb_type": "BIGINT", "gqe_type": "BIGINT", "export_expr": "epoch_us(n)", "rule": null}"#,
        );
        assert!(error(&epoch).contains("books.n (BIGINT) lacks rule L2"));
        // Duplicates and conflicting entries.
        let twice = MANIFEST.replace(
            r#"{"name": "n", "duckdb_type""#,
            r#"{"name": "timestamp", "duckdb_type": "TIMESTAMP WITH TIME ZONE", "gqe_type": "BIGINT", "rule": "L2"}, {"name": "n", "duckdb_type""#,
        );
        assert!(error(&twice).contains("lists column books.timestamp twice"));
        let table_twice = MANIFEST.replace(r#""gqe_name": "books""#, r#""gqe_name": "cpu""#);
        assert!(error(&table_twice).contains("lists table cpu twice"));
        // The export of an L2 column must be exactly the microseconds of its source column.
        let replace = |from: &str, to: &str| {
            assert!(MANIFEST.contains(from), "{from}");
            MANIFEST.replacen(from, to, 1)
        };
        let millis = replace(r#"epoch_us(\"time\")"#, r#"epoch_ms(\"time\")"#);
        assert!(error(&millis).contains("exported as Some(\"epoch_ms"), "{}", error(&millis));
        let other = replace(r#"epoch_us(\"time\")"#, r#"epoch_us(\"tags_id\")"#);
        assert!(error(&other).contains("not epoch_us(\"time\")"), "{}", error(&other));
        let named = replace(r#"epoch_us(\"Timestamp\")"#, r#"epoch_us(\"timestamp\")"#);
        assert!(error(&named).contains("not epoch_us(\"Timestamp\")"), "{}", error(&named));
        let unexported = replace(r#", "export_expr": "epoch_us(\"time\")""#, "");
        assert!(error(&unexported).contains("exported as None"), "{}", error(&unexported));
        let parquet = replace(r#""parquet_type": "int64""#, r#""parquet_type": "int32""#);
        assert!(error(&parquet).contains("parquet_type"), "{}", error(&parquet));
        let plain = MANIFEST.replace(
            r#"{"name": "n", "duckdb_type": "BIGINT", "gqe_type": "BIGINT", "rule": null}"#,
            r#"{"name": "n", "duckdb_type": "BIGINT", "gqe_type": "BIGINT", "export_expr": "\"m\"", "rule": null}"#,
        );
        assert!(error(&plain).contains("no rule but is exported"), "{}", error(&plain));
        // Duplicate keys, which serde_json would resolve to the last one.
        let duplicate = replace(
            r#""duckdb_type": "TIMESTAMP WITH TIME ZONE","#,
            r#""duckdb_type": "TIMESTAMP WITH TIME ZONE", "duckdb_type": "TIMESTAMP","#,
        );
        assert!(error(&duplicate).contains("key \"duckdb_type\" twice"), "{}", error(&duplicate));
        let escaped = replace(r#""gqe_type": "BIGINT", "export_expr""#, r#""gqe_type": "BIGINT", "gqe_\u0074ype": "BIGINT", "export_expr""#);
        assert!(error(&escaped).contains("twice"), "{}", error(&escaped));
        let top = MANIFEST.replacen(r#"{"format""#, r#"{"tables": [], "format""#, 1);
        assert!(error(&top).contains("key \"tables\" twice"), "{}", error(&top));
        // Keys may repeat in different objects, and strings may contain braces and quotes.
        L2Types::from_manifest(&MANIFEST.replacen(r#""gqe_name": "cpu""#, r#""note": "{\"a\": [1, \"}\"]}", "gqe_name": "cpu""#, 1)).unwrap();
        let format = MANIFEST.replace("load_manifest/3", "load_manifest/9");
        assert!(error(&format).contains("format"));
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

    #[test]
    fn copy_staging_names_parse_as_gqe_formats_them() {
        // std::format("__pq_{}_{}", table, counter): the counter is the last `_` field.
        assert_eq!(copy_staging_target("__pq_customer_0"), Some("customer"));
        assert_eq!(copy_staging_target("__pq_store_sales_12"), Some("store_sales"));
        assert_eq!(copy_staging_target("__pq_a_1_2"), Some("a_1"));
        assert_eq!(copy_staging_target("__pq_x_18446744073709551615"), Some("x"));
        for name in ["__pq_x", "__pq__0", "__pq_x_", "__pq_x_01", "__pq_x_+1", "__pq_x_1a", "pq_x_0", "x"] {
            assert_eq!(copy_staging_target(name), None, "{name}");
        }
        // Table names with `_`: each staging table maps to its own table.
        let manifest = r#"{"format": "gqe-x/load_manifest/3", "tables": [
            {"gqe_name": "store_sales", "columns": [{"name": "k", "duckdb_type": "INTEGER", "gqe_type": "INTEGER", "rule": null}]},
            {"gqe_name": "store", "columns": [{"name": "s", "duckdb_type": "INTEGER", "gqe_type": "INTEGER", "rule": null}]}]}"#;
        let types = L2Types::from_manifest(manifest).unwrap();
        let k = schema(&[("k", DataType::Int32)]);
        let s = schema(&[("s", DataType::Int32)]);
        types.check_loaded([("__pq_store_sales_0", &k), ("__pq_store_1", &s), ("store_sales", &k)]).unwrap();
        let error = types.check_loaded([("__pq_store_sales_0", &s)]).unwrap_err().to_string();
        assert!(error.contains("__pq_store_sales_0 does not match store_sales"), "{error}");
        let error = types.check_loaded([("__pq_sales_0", &k)]).unwrap_err().to_string();
        assert!(error.contains("stages a COPY into sales, which is not in the load manifest"), "{error}");
        // Codex r3: a manifest that types a statistics column as L2 is refused, so statistics
        // tables keep their server types on every path (gqe-cli, batch client, producer).
        let stats_l2 = r#"{"format": "gqe-x/load_manifest/3", "tables": [{"gqe_name": "_gqe_table_stats", "columns": [
            {"name": "num_rows", "duckdb_type": "TIMESTAMP", "gqe_type": "BIGINT", "export_expr": "epoch_us(\"num_rows\")", "rule": "L2"}]}]}"#;
        let error = L2Types::from_manifest(stats_l2).unwrap_err().to_string();
        assert!(error.contains("_gqe_table_stats, which is a GQE table name"), "{error}");
        let stats = schema(&[("table_name", DataType::Utf8), ("num_rows", DataType::Int64)]);
        assert_eq!(types.server_table("_gqe_table_stats", &stats).unwrap().unwrap().as_ref(), &stats);
        // No manifest table may take a GQE table name.
        for name in ["__pq_x_0", "__pq_x", "_gqe_table_stats", "_gqe_column_stats"] {
            let error = L2Types::from_manifest(&manifest.replace("\"store\"", &format!("\"{name}\"")))
                .unwrap_err()
                .to_string();
            assert!(error.contains("which is a GQE table name"), "{name}: {error}");
        }
    }

    #[test]
    fn loaded_tables_must_match_the_manifest() {
        let types = L2Types::from_manifest(MANIFEST).unwrap();
        let cpu = schema(&[("time", DataType::Int64), ("tags_id", DataType::Int32)]);
        let books = schema(&[("timestamp", DataType::Int64), ("n", DataType::Int64)]);
        types.check_loaded([("cpu", &cpu), ("books", &books)]).unwrap();
        let error = |server: Vec<(&str, &Schema)>| types.check_loaded(server).unwrap_err().to_string();
        // A partly loaded server (the harness loads and counts one table at a time).
        types.check_loaded([("cpu", &cpu)]).unwrap();
        types.check_loaded(std::iter::empty()).unwrap();
        // GQE's statistics tables are on every server; other `_gqe_` names are not exempt.
        let stats = schema(&[("table_name", DataType::Utf8)]);
        types.check_loaded([("_gqe_column_stats", &stats), ("_gqe_table_stats", &stats), ("cpu", &cpu)]).unwrap();
        assert!(error(vec![("_gqe_foo", &stats), ("cpu", &cpu)]).contains("_gqe_foo is not in the load manifest"));
        assert!(error(vec![("_GQE_COLUMN_STATS", &stats)]).contains("not in the load manifest"));
        // build-030: COPY leaves a parquet staging table `__pq_<table>_<n>` with the
        // destination's columns.
        types.check_loaded([("__pq_cpu_0", &cpu), ("cpu", &cpu), ("__pq_cpu_17", &cpu)]).unwrap();
        assert_eq!(types.server_table("__pq_cpu_0", &cpu).unwrap(), None, "staging is not planned");
        assert!(types.server_table("cpu", &cpu).unwrap().is_some());
        assert!(types.server_table("_gqe_table_stats", &stats).unwrap().is_some());
        assert!(error(vec![("__pq_tags_0", &cpu)]).contains("stages a COPY into tags, which is not in the load manifest"));
        assert!(error(vec![("__pq_cpu_0", &stats)]).contains("the COPY staging table __pq_cpu_0 does not match cpu"));
        for name in ["__pq_cpu", "__pq_cpu_", "__pq_cpu_01", "__pq_cpu_x", "__pq_cpu_-1", "__pq__0", "__pq_cpu_18446744073709551616", "_pq_cpu_0", "__PQ_cpu_0"] {
            assert!(error(vec![(name, &cpu)]).contains(&format!("{name} is not in the load manifest")), "{name}");
        }
        let tags = schema(&[("id", DataType::Int32)]);
        assert!(error(vec![("cpu", &cpu), ("books", &books), ("tags", &tags)]).contains("tags is not in the load manifest"));
        let renamed = schema(&[("time", DataType::Int64), ("tag", DataType::Int32)]);
        assert!(error(vec![("cpu", &renamed), ("books", &books)]).contains("has columns"));
        let typed = schema(&[("time", DataType::Float64), ("tags_id", DataType::Int32)]);
        assert!(error(vec![("cpu", &typed), ("books", &books)]).contains("not BIGINT"));
    }
}
