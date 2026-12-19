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

//! F38 (MLFE uc08: `ROW_NUMBER() OVER (ORDER BY department COLLATE "C")`). DuckDB 1.5.6 orders a
//! VARCHAR under the collation C (any case, quoted or not) by its bytes, as without a collation
//! and as GQE (cuDF) and DataFusion sort strings, and rejects it on any other type ("COLLATE can
//! only be applied to varchar columns"). gqe-cli admits exactly `<column> COLLATE C` as a whole
//! ORDER BY item of a query or an inline window, on a VARCHAR column; every other collation and
//! position stays refused. Rows: DuckDB 1.5.6 over `t`.

use std::collections::HashMap;
use std::sync::Arc;

use datafusion::arrow::array::{Array, Int32Array, StringArray};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::datasource::MemTable;
use datafusion::prelude::SessionContext;
use gqe_cli::functions::register_gqe_functions;
use gqe_cli::guard::{GQE_TYPE_KEY, LOAD_RULE_KEY, SOURCE_TYPE_KEY};
use gqe_cli::validate::{gqe_plan, plan_sql};

/// A column with its load-manifest entry, as the server plans a loaded table (`l2::L2Types`
/// copies `GQEX_LOAD_MANIFEST`'s `duckdb_type`, `rule` and `gqe_type` into these keys; the guard
/// verifies new shapes only over such columns).
fn loaded(name: &str, t: DataType, nullable: bool, source: &str) -> Field {
    Field::new(name, t, nullable).with_metadata(HashMap::from([
        (SOURCE_TYPE_KEY.to_string(), source.to_string()),
        (LOAD_RULE_KEY.to_string(), "none".to_string()),
        (GQE_TYPE_KEY.to_string(), source.to_string()),
    ]))
}

fn context() -> SessionContext {
    let schema = Arc::new(Schema::new(vec![
        loaded("i", DataType::Int32, false, "INTEGER"),
        loaded("s", DataType::Utf8, true, "VARCHAR"),
    ]));
    let strings = ["a", "B", "é", "Z", "e", "", "", "ab", "a b", "A"];
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from((1..=10).collect::<Vec<i32>>())),
            Arc::new(StringArray::from(
                strings
                    .iter()
                    .enumerate()
                    .map(|(i, s)| (i != 6).then_some(*s))
                    .collect::<Vec<_>>(),
            )),
        ],
    )
    .unwrap();
    let ctx = SessionContext::new();
    register_gqe_functions(&ctx);
    ctx.register_table("t", Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap()))
        .unwrap();
    ctx
}

async fn plan(ctx: &SessionContext, sql: &str) -> datafusion::common::Result<String> {
    let plan = gqe_plan(plan_sql(ctx, sql).await?)?;
    Ok(plan.display_indent().to_string())
}

async fn rows(ctx: &SessionContext, sql: &str) -> Vec<String> {
    let plan = gqe_plan(plan_sql(ctx, sql).await.unwrap()).unwrap();
    let batches = ctx.execute_logical_plan(plan).await.unwrap().collect().await.unwrap();
    let mut out = vec![];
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
            out.push(cells.join("|"));
        }
    }
    out
}

/// DuckDB's rows, and the plan of the same statement without the collation.
const ADMITTED: [(&str, &[&str]); 6] = [
    (
        "SELECT s FROM t ORDER BY s COLLATE \"C\"",
        &["", "A", "B", "Z", "a", "a b", "ab", "e", "é", "NULL"],
    ),
    (
        "SELECT s FROM t ORDER BY s COLLATE c DESC",
        &["é", "e", "ab", "a b", "a", "Z", "B", "A", "", "NULL"],
    ),
    (
        "SELECT i, row_number() OVER (ORDER BY s COLLATE \"C\") AS r FROM t ORDER BY i",
        &["1|5", "2|3", "3|9", "4|4", "5|8", "6|1", "7|10", "8|7", "9|6", "10|2"],
    ),
    // uc08's shape: the rank of each distinct value.
    (
        "SELECT s, row_number() OVER (ORDER BY s COLLATE \"c\") AS r FROM (SELECT DISTINCT s \
         FROM t WHERE s IS NOT NULL) AS u ORDER BY r",
        &["|1", "A|2", "B|3", "Z|4", "a|5", "a b|6", "ab|7", "e|8", "é|9"],
    ),
    // A subquery's select item names a computed value as the collated column (the Flight cases
    // c_desc and c_ranks): the name is that subquery's output column, a VARCHAR.
    (
        "SELECT s FROM (SELECT i, CASE WHEN i % 3 = 0 THEN upper(s) ELSE s END AS s FROM t) AS x \
         ORDER BY s COLLATE \"C\" DESC, i LIMIT 5",
        &["É", "e", "ab", "a", "Z"],
    ),
    (
        "SELECT s, row_number() OVER (ORDER BY s COLLATE \"C\") AS r FROM (SELECT DISTINCT v AS s \
         FROM (SELECT s AS v FROM t WHERE i < 5 UNION ALL SELECT s AS v FROM t WHERE i >= 8) AS a) \
         AS u ORDER BY r",
        &["A|1", "B|2", "Z|3", "a|4", "a b|5", "ab|6", "é|7"],
    ),
];

#[tokio::test]
async fn collate_c_orders_bytes_like_duckdb() {
    let ctx = context();
    for (sql, expected) in ADMITTED {
        assert_eq!(rows(&ctx, sql).await, expected, "{sql}");
        let without = sql
            .replace(" COLLATE \"C\"", "")
            .replace(" COLLATE \"c\"", "")
            .replace(" COLLATE c", "");
        assert_eq!(plan(&ctx, sql).await.unwrap(), plan(&ctx, &without).await.unwrap(), "{sql}");
    }
}

/// Refused: other collations (NOCASE and en_US order 'a' < 'A' < 'B', POSIX is not needed), a
/// non-VARCHAR value (DuckDB: "COLLATE can only be applied to varchar columns", also through a
/// select alias), a computed value, and every position other than a query's or an inline
/// window's ORDER BY item (a comparison, a select item, a GROUP BY key, an aggregate's ORDER BY,
/// a named window).
const REFUSED: [&str; 11] = [
    "SELECT s FROM t ORDER BY s COLLATE NOCASE",
    "SELECT s FROM t ORDER BY s COLLATE \"en_US\"",
    "SELECT s FROM t ORDER BY s COLLATE \"POSIX\"",
    "SELECT i FROM t ORDER BY i COLLATE \"C\"",
    "SELECT i AS s2 FROM t ORDER BY s2 COLLATE \"C\"",
    "SELECT s FROM t ORDER BY upper(s) COLLATE \"C\"",
    "SELECT s FROM t WHERE s COLLATE \"C\" < 'b' ORDER BY i",
    "SELECT s COLLATE \"C\" AS c FROM t",
    "SELECT s, count(*) AS n FROM t GROUP BY s COLLATE \"C\"",
    "SELECT string_agg(s, ',' ORDER BY s COLLATE \"C\") AS a FROM t",
    "SELECT s, row_number() OVER w AS r FROM t WINDOW w AS (ORDER BY s COLLATE \"C\")",
];

#[tokio::test]
async fn other_collations_and_positions_are_refused() {
    let ctx = context();
    for sql in REFUSED {
        assert!(plan(&ctx, sql).await.is_err(), "{sql}: planned");
    }
}
