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

//! F20a: bounds of a loader rule L2 column from the data that GQE loads.
//!
//! [`crate::timestamps`] lowers `date_trunc` and `time_bucket` of an L2 column only if the
//! column's values provably lie in a range where the Int64 arithmetic equals DuckDB. Filters with
//! constant bounds prove it; so do the min/max statistics of the Parquet files that the loader
//! reads. A table's data bound is the least minimum and the greatest maximum of the column over
//! every row group of the parts that the load manifest lists, and only if:
//! - the manifest lists the table's parts (`remote_path`, `bytes`, `rows`) and loads the table
//!   with `COPY <table> FROM '<path>'` statements, and the files that these statements read (every
//!   entry of a directory, or the file) are exactly the listed parts, each a regular file of the
//!   listed size whose footer counts the listed rows (run.sh has verified the parts' sha256 before
//!   the load);
//! - the column is one top-level INT64 leaf of that name (no logical type other than a signed
//!   64-bit integer), and every row group records its minimum and maximum;
//! - (F20a r2, Codex F20a r1) the bound lies within [-[`DATA_BOUND_LIMIT_MICROS`],
//!   [`DATA_BOUND_LIMIT_MICROS`]]: DuckDB 1.5.6 buckets a TIMESTAMP WITH TIME ZONE through ICU's
//!   double milliseconds, exact only there (`oracle/time_bucket_precision_duckdb.py`).
//!
//! Otherwise there is no data bound and the base refusal stands. A data bound is used only as a
//! bound of the values' range, never for anything else.
//!
//! The planning schema ([`crate::l2::L2Types::planning_schema`]) carries the table's parts on
//! each L2 field ([`DATA_KEY`]), marked with the process's token ([`DATA_TOKEN_KEY`]), so that
//! metadata from elsewhere is not trusted. The footers are read only when a lowering needs a
//! bound, once per process and column.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

use datafusion::arrow::datatypes::Field;
use datafusion::parquet::basic::{ConvertedType, LogicalType, Type as PhysicalType};
use datafusion::parquet::file::reader::{FileReader, SerializedFileReader};
use datafusion::parquet::file::statistics::Statistics;

/// The field metadata key with the parts of an L2 column's table (JSON).
pub const DATA_KEY: &str = "gqex.l2_data";

/// The field metadata key with the process's token ([`crate::l2`]), set with [`DATA_KEY`].
pub const DATA_TOKEN_KEY: &str = "gqex.l2_data_token";

/// The largest |microseconds| of an admitted data bound: 2^53 milliseconds less one day.
/// DuckDB 1.5.6 computes `time_bucket` of a TIMESTAMP WITH TIME ZONE through ICU, whose calendar
/// holds double milliseconds; beyond about 2^53 ms it rounds (Codex F20a r1: -9007199254740993000
/// and -9007199254740992000 fall into one millisecond bucket). A dense probe
/// (`oracle/time_bucket_precision_duckdb.py`: 172672 values around this limit, 49 sub-day widths)
/// finds no difference from GQE's Int64 formula within it, for TIMESTAMP WITH TIME ZONE and
/// TIMESTAMP buckets and TIMESTAMP `date_trunc`; TIMESTAMP, exact further out, is held to the
/// same limit. The packaged targets lie in 2010-2016 (|t| < 2^51).
pub const DATA_BOUND_LIMIT_MICROS: i64 = (1_i64 << 53) * 1000 - 86_400_000_000;

/// The data that the load manifest lists for a table and the paths that its COPY statements
/// read.
#[derive(Debug, Clone, PartialEq)]
pub struct TableData {
    parts: Vec<Part>,
    copy_sources: Vec<String>,
    rows: Option<u64>,
}

#[derive(Debug, Clone, PartialEq)]
struct Part {
    path: String,
    bytes: u64,
    rows: u64,
}

impl TableData {
    /// The data of the manifest's table entry `table` (named `name`), or `None` if it lists no
    /// parts, or a part or a COPY statement that this module does not read exactly.
    pub fn from_manifest_table(name: &str, table: &serde_json::Value) -> Option<Self> {
        let parts = table
            .get("parts")?
            .as_array()?
            .iter()
            .map(|p| {
                Some(Part {
                    path: p.get("remote_path")?.as_str()?.to_string(),
                    bytes: p.get("bytes")?.as_u64()?,
                    rows: p.get("rows")?.as_u64()?,
                })
            })
            .collect::<Option<Vec<_>>>()?;
        let mut copy_sources = vec![];
        for statement in table.get("statements")?.as_array()? {
            let statement = statement.as_str()?.trim();
            let Some(rest) = strip_keyword(statement, "COPY") else { continue };
            copy_sources.push(copy_source(name, rest)?);
        }
        if parts.is_empty() || copy_sources.is_empty() {
            return None;
        }
        // The loader counts the table's rows; a manifest without them proves nothing.
        let rows = Some(table.get("rows")?.as_u64()?);
        Some(TableData { parts, copy_sources, rows })
    }

    /// A table of one part `path` (`bytes`, `rows`) loaded from the COPY directory `copy` (tests).
    #[cfg(test)]
    pub(crate) fn single_part(path: &str, bytes: u64, rows: u64, copy: &str) -> Self {
        TableData {
            parts: vec![Part { path: path.to_string(), bytes, rows }],
            copy_sources: vec![copy.to_string()],
            rows: Some(rows),
        }
    }

    /// The metadata value ([`DATA_KEY`]) of column `column` of this table.
    pub fn metadata_value(&self, column: &str) -> String {
        serde_json::json!({
            "column": column,
            "parts": self.parts.iter().map(|p| serde_json::json!({
                "path": p.path, "bytes": p.bytes, "rows": p.rows,
            })).collect::<Vec<_>>(),
            "copy": self.copy_sources,
            "rows": self.rows,
        })
        .to_string()
    }

    fn from_metadata_value(value: &str) -> Option<(String, Self)> {
        let v: serde_json::Value = serde_json::from_str(value).ok()?;
        let parts = v
            .get("parts")?
            .as_array()?
            .iter()
            .map(|p| {
                Some(Part {
                    path: p.get("path")?.as_str()?.to_string(),
                    bytes: p.get("bytes")?.as_u64()?,
                    rows: p.get("rows")?.as_u64()?,
                })
            })
            .collect::<Option<Vec<_>>>()?;
        let copy_sources = v
            .get("copy")?
            .as_array()?
            .iter()
            .map(|c| c.as_str().map(str::to_string))
            .collect::<Option<Vec<_>>>()?;
        let rows = v.get("rows").and_then(|r| r.as_u64());
        Some((v.get("column")?.as_str()?.to_string(), TableData { parts, copy_sources, rows }))
    }
}

/// `statement` after its leading `keyword` (ASCII case-insensitive) and whitespace.
fn strip_keyword<'a>(statement: &'a str, keyword: &str) -> Option<&'a str> {
    let head = statement.get(..keyword.len())?;
    let rest = &statement[keyword.len()..];
    (head.eq_ignore_ascii_case(keyword) && rest.starts_with(char::is_whitespace))
        .then(|| rest.trim_start())
}

/// The path of `<table> FROM '<path>' ...` (the rest of a COPY statement), if it loads `table`
/// from a plain quoted path.
fn copy_source(table: &str, rest: &str) -> Option<String> {
    let (target, rest) = rest.split_once(char::is_whitespace)?;
    if target != table {
        return None;
    }
    let rest = strip_keyword(rest.trim_start(), "FROM")?;
    let quoted = rest.strip_prefix('\'')?;
    let (path, tail) = quoted.split_once('\'')?;
    // Only the manifests' form (all 148 COPY statements of the eight suites): nothing but
    // `(FORMAT parquet)` and an optional `;` may follow (Codex F20a r1, B). A doubled quote would
    // continue the string literal and is refused with every other tail.
    let tail = tail.trim();
    let tail = tail.strip_suffix(';').unwrap_or(tail).trim_end();
    let options = tail.strip_prefix('(')?.strip_suffix(')')?.split_whitespace().collect::<Vec<_>>();
    let parquet = matches!(options.as_slice(), [format, kind]
        if format.eq_ignore_ascii_case("FORMAT") && kind.eq_ignore_ascii_case("parquet"));
    if !parquet || path.is_empty() {
        return None;
    }
    Some(path.to_string())
}

/// The data bound (least minimum, greatest maximum) of the L2 column of `field`, a field of a
/// planning schema, or `None` if the field has no data from this process's manifest or its
/// footers do not prove a bound.
pub fn field_bounds(field: &Field, token: &str) -> Option<(i64, i64)> {
    let metadata = field.metadata();
    if metadata.get(DATA_TOKEN_KEY).map(String::as_str) != Some(token) {
        return None;
    }
    let value = metadata.get(DATA_KEY)?;
    let (column, data) = TableData::from_metadata_value(value)?;
    // The cache key holds the identity of every file and COPY directory (device, inode, size,
    // modification and change times; Codex F20a r1, B): a part replaced at the same path, or a
    // file added to a COPY directory, is read again.
    let identity = |path: &str| {
        use std::os::unix::fs::MetadataExt;
        std::fs::metadata(path).ok().map(|m| {
            format!("{}:{}:{}:{}.{}:{}.{}", m.dev(), m.ino(), m.len(), m.mtime(), m.mtime_nsec(), m.ctime(), m.ctime_nsec())
        })
    };
    let identities = data
        .parts
        .iter()
        .map(|p| identity(&p.path))
        .chain(data.copy_sources.iter().map(|c| identity(c)))
        .collect::<Option<Vec<_>>>();
    let key = identities.map(|ids| format!("{value}\n{}", ids.join("\n")));
    static CACHE: OnceLock<Mutex<HashMap<String, Option<(i64, i64)>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    if let Some(bounds) = key.as_ref().and_then(|k| cache.lock().unwrap().get(k).copied()) {
        return bounds;
    }
    let bounds = match column_bounds(&data, &column) {
        Ok(bounds) => Some(bounds),
        Err(reason) => {
            log::info!("no data bound for {}: {reason}", field.name());
            None
        }
    };
    if let Some(key) = key {
        cache.lock().unwrap().insert(key, bounds);
    }
    bounds
}

/// The data bound of column `column` over the parts of `data`, or why there is none.
fn column_bounds(data: &TableData, column: &str) -> Result<(i64, i64), String> {
    let canonical = |path: &str| {
        std::fs::canonicalize(path).map_err(|e| format!("cannot resolve {path}: {e}"))
    };
    // The files that the loader reads.
    let mut loaded: HashSet<PathBuf> = HashSet::new();
    for source in &data.copy_sources {
        let meta = std::fs::metadata(source).map_err(|e| format!("cannot read {source}: {e}"))?;
        // GQE's COPY reads a directory (include/gqe/utility/helpers.hpp); a file is not admitted.
        if meta.is_dir() {
            let entries = std::fs::read_dir(source).map_err(|e| format!("{source}: {e}"))?;
            for entry in entries {
                let path = entry.map_err(|e| format!("{source}: {e}"))?.path();
                // GQE reads the regular `.parquet` files below the directory; anything else (a
                // subdirectory, another file) is refused rather than modelled.
                let file = std::fs::metadata(&path).map_err(|e| format!("{}: {e}", path.display()))?.is_file();
                if !file || path.extension().and_then(|e| e.to_str()) != Some("parquet") {
                    return Err(format!("{} in {source} is not a .parquet file", path.display()));
                }
                loaded.insert(canonical(&path.to_string_lossy())?);
            }
        } else {
            return Err(format!("{source} is not a directory"));
        }
    }
    let listed = data
        .parts
        .iter()
        .map(|p| canonical(&p.path))
        .collect::<Result<HashSet<_>, _>>()?;
    if listed != loaded || listed.len() != data.parts.len() {
        return Err(format!("the COPY statements read {loaded:?}, the manifest lists {listed:?}"));
    }
    match data.rows {
        Some(rows) if data.parts.iter().map(|p| p.rows).sum::<u64>() == rows => {}
        rows => return Err(format!("the parts' rows do not sum to the table's {rows:?}")),
    }
    let mut bounds: Option<(i64, i64)> = None;
    for part in &data.parts {
        let (lo, hi) = part_bounds(part, column)?;
        bounds = Some(match bounds {
            Some((a, b)) => (a.min(lo), b.max(hi)),
            None => (lo, hi),
        });
    }
    let (least, greatest) = bounds.ok_or_else(|| "no parts".to_string())?;
    if least < -DATA_BOUND_LIMIT_MICROS || greatest > DATA_BOUND_LIMIT_MICROS {
        return Err(format!(
            "the data's range [{least}, {greatest}] exceeds +-{DATA_BOUND_LIMIT_MICROS}, where \
             DuckDB's time_bucket of a TIMESTAMP WITH TIME ZONE is not exact"
        ));
    }
    Ok((least, greatest))
}

/// The bound of column `column` over the row groups of `part`.
fn part_bounds(part: &Part, column: &str) -> Result<(i64, i64), String> {
    let path = &part.path;
    let file = std::fs::File::open(path).map_err(|e| format!("cannot open {path}: {e}"))?;
    let size = file.metadata().map_err(|e| format!("{path}: {e}"))?.len();
    if size != part.bytes {
        return Err(format!("{path} has {size} bytes, the manifest {}", part.bytes));
    }
    let reader = SerializedFileReader::new(file).map_err(|e| format!("{path}: {e}"))?;
    let metadata = reader.metadata();
    let rows = metadata.file_metadata().num_rows();
    if u64::try_from(rows).ok() != Some(part.rows) {
        return Err(format!("{path} has {rows} rows, the manifest {}", part.rows));
    }
    let schema = metadata.file_metadata().schema_descr();
    let matching: Vec<usize> = (0..schema.num_columns())
        .filter(|&i| schema.column(i).path().parts() == [column.to_string()])
        .collect();
    let [index] = matching.as_slice() else {
        return Err(format!("{path} has {} top-level columns {column}", matching.len()));
    };
    let descr = schema.column(*index);
    let integer = matches!(
        descr.logical_type_ref(),
        None | Some(LogicalType::Integer { bit_width: 64, is_signed: true })
    ) && matches!(descr.converted_type(), ConvertedType::NONE | ConvertedType::INT_64);
    if descr.physical_type() != PhysicalType::INT64 || !integer {
        return Err(format!(
            "{path}: column {column} is {:?} ({:?}), not a signed INT64",
            descr.physical_type(),
            descr.logical_type_ref()
        ));
    }
    let mut bounds: Option<(i64, i64)> = None;
    for (g, group) in metadata.row_groups().iter().enumerate() {
        let (lo, hi) = match group.column(*index).statistics() {
            Some(Statistics::Int64(s)) => match (s.min_opt(), s.max_opt()) {
                (Some(lo), Some(hi)) => (*lo, *hi),
                _ => return Err(format!("{path}: row group {g} has no min/max of {column}")),
            },
            _ => return Err(format!("{path}: row group {g} has no INT64 statistics of {column}")),
        };
        bounds = Some(match bounds {
            Some((a, b)) => (a.min(lo), b.max(hi)),
            None => (lo, hi),
        });
    }
    bounds.ok_or_else(|| format!("{path} has no row group"))
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::Arc;

    use datafusion::arrow::array::{ArrayRef, Int32Array, Int64Array, TimestampMicrosecondArray};
    use datafusion::arrow::datatypes::{DataType, Schema};
    use datafusion::arrow::record_batch::RecordBatch;
    use datafusion::parquet::arrow::ArrowWriter;

    fn write(path: &std::path::Path, name: &str, array: ArrayRef) -> u64 {
        let schema = Arc::new(Schema::new(vec![Field::new(name, array.data_type().clone(), true)]));
        let batch = RecordBatch::try_new(schema.clone(), vec![array]).unwrap();
        let mut writer =
            ArrowWriter::try_new(std::fs::File::create(path).unwrap(), schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
        std::fs::metadata(path).unwrap().len()
    }

    fn data(path: &std::path::Path, bytes: u64, rows: u64, copy: &std::path::Path) -> TableData {
        TableData {
            parts: vec![Part { path: path.to_string_lossy().into(), bytes, rows }],
            copy_sources: vec![copy.to_string_lossy().into()],
            rows: Some(rows),
        }
    }

    #[test]
    fn only_signed_int64_columns_with_min_max_are_bounded() {
        let dir = tempfile::tempdir().unwrap();
        let ok = dir.path().join("ok");
        std::fs::create_dir(&ok).unwrap();
        let file = ok.join("part.parquet");
        let bytes = write(&file, "ts", Arc::new(Int64Array::from(vec![Some(5), None, Some(-3)])));
        assert_eq!(column_bounds(&data(&file, bytes, 3, &ok), "ts"), Ok((-3, 5)));
        // A copy source that is a file: GQE's COPY reads directories.
        assert!(column_bounds(&data(&file, bytes, 3, &file), "ts").is_err());
        // A table without a row count.
        let mut no_rows = data(&file, bytes, 3, &ok);
        no_rows.rows = None;
        assert!(column_bounds(&no_rows, "ts").is_err());
        // The admitted range ends at +-DATA_BOUND_LIMIT_MICROS.
        for (i, (values, admitted)) in [
            ([-DATA_BOUND_LIMIT_MICROS, DATA_BOUND_LIMIT_MICROS], true),
            ([-DATA_BOUND_LIMIT_MICROS - 1, 0], false),
            ([0, DATA_BOUND_LIMIT_MICROS + 1], false),
        ]
        .into_iter()
        .enumerate()
        {
            let sub = dir.path().join(format!("limit{i}"));
            std::fs::create_dir(&sub).unwrap();
            let file = sub.join("part.parquet");
            let bytes = write(&file, "ts", Arc::new(Int64Array::from(values.to_vec())));
            let result = column_bounds(&data(&file, bytes, 2, &sub), "ts");
            assert_eq!(result.is_ok(), admitted, "{values:?}: {result:?}");
        }
        // A COPY directory with a file that is not a listed .parquet part.
        std::fs::write(ok.join("_SUCCESS"), b"").unwrap();
        assert!(column_bounds(&data(&file, bytes, 3, &ok), "ts").is_err());
        std::fs::remove_file(ok.join("_SUCCESS")).unwrap();
        // Wrong size, rows or column name.
        assert!(column_bounds(&data(&file, bytes + 1, 3, &ok), "ts").is_err());
        assert!(column_bounds(&data(&file, bytes, 4, &ok), "ts").is_err());
        assert!(column_bounds(&data(&file, bytes, 3, &ok), "TS").is_err());
        // A table row count that the parts do not sum to.
        let mut wrong_rows = data(&file, bytes, 3, &ok);
        wrong_rows.rows = Some(4);
        assert!(column_bounds(&wrong_rows, "ts").is_err());
        // Other physical or logical types.
        for (name, array) in [
            ("int32", Arc::new(Int32Array::from(vec![1, 2])) as ArrayRef),
            ("timestamp", Arc::new(TimestampMicrosecondArray::from(vec![1, 2])) as ArrayRef),
        ] {
            let sub = dir.path().join(name);
            std::fs::create_dir(&sub).unwrap();
            let file = sub.join("part.parquet");
            let bytes = write(&file, "ts", array);
            let error = column_bounds(&data(&file, bytes, 2, &sub), "ts").unwrap_err();
            assert!(error.contains("not a signed INT64"), "{name}: {error}");
        }
        // A subdirectory in the COPY directory, or a directory that the manifest does not name.
        std::fs::create_dir(ok.join("sub")).unwrap();
        assert!(column_bounds(&data(&file, bytes, 3, &ok), "ts").is_err());
        assert!(column_bounds(&data(&file, bytes, 3, dir.path()), "ts").is_err());
        let _ = DataType::Int64;
    }

    #[test]
    fn copy_statements_are_read_exactly() {
        let table = |statements: &[&str]| {
            serde_json::json!({
                "parts": [{"remote_path": "/d/t/p0/part.parquet", "bytes": 1, "rows": 1}],
                "statements": statements,
                "rows": 1,
            })
        };
        let copy = |statement: &str| {
            TableData::from_manifest_table("t", &table(&["CREATE TABLE t (x BIGINT)", statement]))
                .map(|d| d.copy_sources)
        };
        assert_eq!(copy("COPY t FROM '/d/t/p0' (FORMAT parquet)"), Some(vec!["/d/t/p0".into()]));
        assert_eq!(copy("copy t from '/d/t/p0' ( format PARQUET );"), Some(vec!["/d/t/p0".into()]));
        // Only `(FORMAT parquet)` may follow the path (Codex F20a r1, B).
        assert_eq!(copy("COPY t FROM '/d/t/p0'"), None);
        assert_eq!(copy("COPY t FROM '/d/t/p0' (FORMAT csv)"), None);
        assert_eq!(copy("COPY t FROM '/d/t/p0' (FORMAT parquet, FILENAME true)"), None);
        assert_eq!(copy("COPY t FROM '/d/t/p0' (FORMAT parquet) WHERE x > 0"), None);
        assert_eq!(copy("COPY u FROM '/d/t/p0' (FORMAT parquet)"), None);
        assert_eq!(copy("COPY t FROM '/d/t/''p0' (FORMAT parquet)"), None);
        assert_eq!(copy("COPY t FROM /d/t/p0"), None);
        assert_eq!(copy("COPY t TO '/d/t/p0'"), None);
        assert_eq!(copy("SELECT 1"), None, "no COPY statement");
        // Without parts there is no data.
        let mut no_parts = table(&["COPY t FROM '/d' (FORMAT parquet)"]);
        no_parts["parts"] = serde_json::json!([]);
        assert_eq!(TableData::from_manifest_table("t", &no_parts), None);
        // The metadata value round-trips.
        let data =
            TableData::from_manifest_table("t", &table(&["COPY t FROM '/d/t/p0' (FORMAT parquet)"])).unwrap();
        assert_eq!(
            TableData::from_metadata_value(&data.metadata_value("x")),
            Some(("x".to_string(), data))
        );
    }

    #[test]
    fn untrusted_metadata_is_ignored() {
        let mut metadata = HashMap::new();
        metadata.insert(DATA_KEY.to_string(), "{}".to_string());
        metadata.insert(DATA_TOKEN_KEY.to_string(), "1".to_string());
        let field = Field::new("ts", DataType::Int64, true).with_metadata(metadata);
        assert_eq!(field_bounds(&field, "2"), None);
        assert_eq!(field_bounds(&field, "1"), None);
    }
}
