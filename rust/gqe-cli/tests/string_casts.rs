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

//! F14: GQE casts to a string only signed integers (cuDF's `from_integers`, DuckDB 1.5.6's text)
//! and strings (a copy). gqe-cli refuses every other cast to a string after type coercion, also an
//! implicit one (a UNION of VARCHAR and DOUBLE) and one that DataFusion would fold on the client
//! (`CAST(1.5 AS VARCHAR)`), because the text of a float, DECIMAL, date, timestamp or boolean
//! could differ from DuckDB's.

use std::sync::Arc;

use datafusion::arrow::datatypes::{DataType, Field, Schema, TimeUnit};
use datafusion::datasource::MemTable;
use datafusion::prelude::SessionContext;
use gqe_cli::functions::register_gqe_functions;
use gqe_cli::validate::{gqe_plan, plan_sql};

/// An empty table `u` with one column of each relevant type.
fn context() -> SessionContext {
    let schema = Arc::new(Schema::new(vec![
        Field::new("i", DataType::Int32, true),
        Field::new("b", DataType::Int64, true),
        Field::new("h", DataType::Int16, true),
        Field::new("s", DataType::Utf8, true),
        Field::new("d", DataType::Float64, true),
        Field::new("m", DataType::Decimal128(10, 2), true),
        Field::new("dt", DataType::Date32, true),
        Field::new("f", DataType::Boolean, true),
        Field::new("ts", DataType::Timestamp(TimeUnit::Microsecond, None), true),
        Field::new("ui", DataType::UInt32, true),
    ]));
    let ctx = SessionContext::new();
    register_gqe_functions(&ctx);
    ctx.register_table(
        "u",
        Arc::new(MemTable::try_new(schema, vec![vec![]]).unwrap()),
    )
    .unwrap();
    ctx
}

async fn outcome(sql: &str) -> Result<String, String> {
    let ctx = context();
    plan_sql(&ctx, sql)
        .await
        .and_then(gqe_plan)
        .map(|plan| plan.display_indent().to_string())
        .map_err(|error| error.to_string())
}

#[tokio::test]
async fn integer_and_string_casts_to_string_are_planned() {
    for sql in [
        "SELECT CAST(i AS VARCHAR) AS x, CAST(b AS VARCHAR) AS y, CAST(h AS VARCHAR) AS z FROM u",
        "SELECT CAST(s AS VARCHAR) AS x, CAST(s AS TEXT) AS y FROM u",
        // The J-queries' fingerprint and query_1's min over VARCHAR(8).
        "SELECT COALESCE(LENGTH(CAST(i AS VARCHAR)), 0) * 1 + COALESCE(LENGTH(CAST(s AS VARCHAR)), \
         0) * 2 AS fp FROM u",
        "SELECT min(CAST(i AS VARCHAR(8))) AS m FROM u",
        // query_78: UNION ALL of VARCHAR and INTEGER coerces the INTEGER to a string.
        "SELECT id FROM (SELECT s AS id FROM u UNION ALL SELECT i AS id FROM u) AS x",
        "SELECT CAST(5 AS VARCHAR) AS x, s || i AS y FROM u",
    ] {
        outcome(sql).await.unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
    let plan =
        outcome("SELECT id FROM (SELECT s AS id FROM u UNION ALL SELECT i AS id FROM u) AS x")
            .await
            .unwrap();
    assert!(plan.contains("CAST(u.i AS Utf8"), "{plan}");
}

#[tokio::test]
async fn other_casts_to_string_are_refused() {
    for sql in [
        "SELECT CAST(d AS VARCHAR) AS x FROM u",
        "SELECT CAST(m AS VARCHAR) AS x FROM u",
        "SELECT CAST(dt AS VARCHAR) AS x FROM u",
        "SELECT CAST(f AS VARCHAR) AS x FROM u",
        "SELECT CAST(ui AS VARCHAR) AS x FROM u",
        "SELECT LENGTH(CAST(d AS VARCHAR)) AS x FROM u",
        // Implicit: a UNION of VARCHAR and DOUBLE, a concatenation with a DATE.
        "SELECT id FROM (SELECT s AS id FROM u UNION ALL SELECT d AS id FROM u) AS x",
        "SELECT s || dt AS x FROM u",
        // Folded on the client by DataFusion, with DataFusion's text.
        "SELECT CAST(1.5 AS VARCHAR) AS x FROM u",
        "SELECT CAST(DATE '2020-01-02' AS VARCHAR) AS x FROM u",
    ] {
        let error = outcome(sql)
            .await
            .err()
            .unwrap_or_else(|| panic!("planned: {sql}"));
        assert!(
            error.contains("GQE casts to a string only signed integers and strings"),
            "{sql}: {error}"
        );
    }
    // Codex F14 r1 (blocker): a timestamp without a timestamp column of the table rules, which
    // the timestamp checks leave alone and DataFusion folds with its text ('T' separator; DuckDB
    // 1.5.6: '2001-02-03 04:05:06'): a literal, TRY_CAST and an implicit concatenation.
    for sql in [
        "SELECT CAST(TIMESTAMP '2001-02-03 04:05:06' AS VARCHAR) AS x FROM u",
        "SELECT TRY_CAST(TIMESTAMP '2001-02-03 04:05:06' AS VARCHAR) AS x FROM u",
        "SELECT s || TIMESTAMP '2001-02-03 04:05:06' AS x FROM u",
        "SELECT CAST(CAST('2001-02-03 04:05:06' AS TIMESTAMP) AS VARCHAR) AS x FROM u",
    ] {
        let error = outcome(sql)
            .await
            .err()
            .unwrap_or_else(|| panic!("planned: {sql}"));
        assert!(
            error.contains("GQE casts to a string only signed integers and strings")
                || error.contains("GQE does not convert a timestamp"),
            "{sql}: {error}"
        );
    }
    // A timestamp keeps the timestamp checks' own reason (in the coerced plan, before F14's).
    let sql = "SELECT CAST(ts AS VARCHAR) AS x FROM u";
    let error = outcome(sql)
        .await
        .err()
        .unwrap_or_else(|| panic!("planned: {sql}"));
    assert!(
        error.contains("GQE does not convert a timestamp to Utf8View"),
        "{sql}: {error}"
    );
}
