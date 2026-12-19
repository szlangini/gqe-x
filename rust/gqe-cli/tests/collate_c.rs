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
//! VARCHAR under the collation C by its bytes, as without a collation under the campaign
//! database's binary default and as GQE (cuDF) sorts strings, and rejects it on any other type
//! ("COLLATE can only be applied to varchar columns"). gqe-cli admits exactly `COLLATE C` or
//! `COLLATE "C"` as a whole ORDER BY item of a query or an inline window, on an unqualified
//! column whose lineage is a plain VARCHAR table column (src/collate.rs); everything else is
//! refused. Rows: DuckDB 1.5.6 over `t`.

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
/// copies `GQEX_LOAD_MANIFEST`'s `duckdb_type`, `rule` and `gqe_type` into these keys).
fn entry(name: &str, t: DataType, source: &str, rule: &str, gqe: &str) -> Field {
    Field::new(name, t, true).with_metadata(HashMap::from([
        (SOURCE_TYPE_KEY.to_string(), source.to_string()),
        (LOAD_RULE_KEY.to_string(), rule.to_string()),
        (GQE_TYPE_KEY.to_string(), gqe.to_string()),
    ]))
}

fn loaded(name: &str, t: DataType, source: &str) -> Field {
    entry(name, t, source, "none", source)
}

fn empty(ctx: &SessionContext, name: &str, fields: Vec<Field>) {
    let schema = Arc::new(Schema::new(fields));
    ctx.register_table(name, Arc::new(MemTable::try_new(schema, vec![vec![]]).unwrap())).unwrap();
}

/// `t` with rows, and empty tables with the columns of Codex's MLFE and Spatial counterexamples
/// (review-f38-r1; the two-part names `train.product` etc. become `product` etc.).
fn context() -> SessionContext {
    let schema = Arc::new(Schema::new(vec![
        loaded("i", DataType::Int32, "INTEGER"),
        loaded("s", DataType::Utf8, "VARCHAR"),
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
    empty(
        &ctx,
        "product",
        vec![
            loaded("p_product_id", DataType::Int64, "BIGINT"),
            loaded("name", DataType::Utf8, "VARCHAR"),
            loaded("department", DataType::Utf8, "VARCHAR"),
        ],
    );
    empty(
        &ctx,
        "order",
        vec![loaded("o_order_id", DataType::Int64, "BIGINT"), loaded("date", DataType::Date32, "DATE")],
    );
    empty(
        &ctx,
        "store_dept",
        vec![loaded("store", DataType::Int64, "BIGINT"), loaded("department", DataType::Utf8, "VARCHAR")],
    );
    empty(
        &ctx,
        "building",
        vec![
            loaded("b_buildingkey", DataType::Int64, "BIGINT"),
            entry("b_boundary", DataType::Utf8, "BLOB", "L3", "VARCHAR"),
        ],
    );
    // A table without manifest entries.
    empty(&ctx, "unloaded", vec![Field::new("s", DataType::Utf8, true)]);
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
const ADMITTED: [(&str, &[&str]); 9] = [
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
    // A sort key that is not a select item, NULLS FIRST.
    (
        "SELECT i FROM t ORDER BY s COLLATE \"C\" NULLS FIRST, i",
        &["7", "6", "10", "2", "4", "1", "9", "8", "5", "3"],
    ),
    // Through a join.
    (
        "SELECT x.i, s FROM t AS x JOIN (SELECT i AS j FROM t) AS y ON x.i = y.j ORDER BY s \
         COLLATE \"C\" DESC, x.i",
        &["3|é", "5|e", "8|ab", "9|a b", "1|a", "4|Z", "2|B", "10|A", "6|", "7|NULL"],
    ),
    // A grouping key.
    (
        "SELECT s, count(*) AS n FROM t GROUP BY s ORDER BY s COLLATE \"C\"",
        &["|1", "A|1", "B|1", "Z|1", "a|1", "a b|1", "ab|1", "e|1", "é|1", "NULL|1"],
    ),
    // Empty input.
    ("SELECT s, row_number() OVER (ORDER BY s COLLATE \"C\") AS r FROM t WHERE i < 0", &[]),
    // F38 r3 control: a derived table whose other names differ from s also ignoring case.
    (
        "SELECT i FROM (SELECT i AS \"S2\", s, i FROM t) AS d ORDER BY s COLLATE \"C\"",
        &["6", "10", "2", "4", "1", "9", "8", "5", "3", "7"],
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

/// Refused, with the reason: Codex review-f38-r1's counterexamples (majors 1-5, minors 7-9), other
/// collations (NOCASE and en_US order 'a' < 'A' < 'B'), non-VARCHAR, computed or unloaded values,
/// and every position other than a query's or an inline window's ORDER BY item.
const REFUSED: [(&str, &str); 37] = [
    // Major 1: a quoted alias that DuckDB binds ignoring case, in a query and in a window's input.
    (
        "SELECT p_product_id, name AS \"Department\" FROM product WHERE p_product_id IN (1251, \
         1507) ORDER BY department COLLATE \"C\" LIMIT 1",
        "which a select item of the same query names",
    ),
    (
        "SELECT p_product_id, row_number() OVER (ORDER BY department COLLATE \"C\") AS r FROM \
         (SELECT name AS \"Department\", department, p_product_id FROM product) AS d",
        "ignoring case",
    ),
    // F38 r3 (Codex review-f38-r2 major): the same alias behind an intervening projection, which
    // DuckDB binds (1507 first; with the alias "ProductName" 1251 first) ...
    (
        "SELECT p_product_id FROM (SELECT name AS \"Department\", department, p_product_id FROM \
         product WHERE p_product_id IN (1251, 1507)) d ORDER BY department COLLATE \"C\" LIMIT 1",
        "ignoring case",
    ),
    // ... and behind a DISTINCT projection, which reverses ROW_NUMBER's ranks.
    (
        "SELECT department, row_number() OVER (ORDER BY department COLLATE \"C\") AS r FROM \
         (SELECT DISTINCT department FROM (SELECT name AS \"Department\", department FROM \
         product) AS x) AS d",
        "ignoring case",
    ),
    // An INTEGER alias that DuckDB binds (and refuses: "collations are only supported for type
    // varchar"), in a derived table, a grouped query and a CTE.
    (
        "SELECT i FROM (SELECT i AS \"S\", s, i FROM t) AS d ORDER BY s COLLATE \"C\"",
        "ignoring case",
    ),
    (
        "SELECT s, count(*) AS n FROM (SELECT i AS \"S\", s FROM t) AS d GROUP BY s ORDER BY s \
         COLLATE \"C\"",
        "ignoring case",
    ),
    (
        "WITH c AS (SELECT i AS \"S\", s FROM t) SELECT s FROM c ORDER BY s COLLATE \"C\"",
        "ignoring case",
    ),
    // Major 2: a UNION that coerces a DATE and a VARCHAR literal.
    (
        "SELECT o_order_id FROM (SELECT o_order_id, '2011-2-01' AS k FROM \"order\" WHERE \
         o_order_id = 1 UNION ALL SELECT o_order_id, date FROM \"order\" WHERE o_order_id = 2) u \
         ORDER BY k COLLATE \"C\" LIMIT 1",
        "not a table column",
    ),
    // Major 3: the inner sort key is the INTEGER store, the outer one an unrelated VARCHAR.
    (
        "SELECT department AS store FROM (SELECT store AS id, department FROM store_dept GROUP \
         BY store, department ORDER BY store COLLATE \"C\", department LIMIT 1) q ORDER BY store",
        "COLLATE \"C\" key store",
    ),
    // Major 4: an L3 BLOB exported as VARCHAR, directly and through a derived table.
    (
        "SELECT b_buildingkey FROM building ORDER BY b_boundary COLLATE \"C\" LIMIT 1",
        "source type BLOB (load rule L3)",
    ),
    (
        "SELECT b_buildingkey FROM (SELECT b_buildingkey, b_boundary FROM building) AS x ORDER BY \
         b_boundary COLLATE \"C\" LIMIT 1",
        "source type BLOB (load rule L3)",
    ),
    // Major 5: a CASE with an INTEGER branch.
    (
        "SELECT p_product_id FROM (SELECT p_product_id, CASE WHEN p_product_id = 1251 THEN '2' \
         ELSE p_product_id END AS k FROM product WHERE p_product_id IN (1251, 1507)) a ORDER BY \
         k COLLATE \"C\" LIMIT 1",
        "not a table column",
    ),
    // Minor 7: other quote styles.
    ("SELECT s FROM t ORDER BY s COLLATE 'C'", "only as COLLATE C or COLLATE \"C\""),
    ("SELECT s FROM t ORDER BY s COLLATE `C`", "COLLATE"),
    // Minor 8: a wildcard replacement.
    (
        "SELECT * REPLACE (name || department AS department) FROM product ORDER BY department \
         COLLATE C LIMIT 1",
        "REPLACE, RENAME",
    ),
    // Minor 9: qualified names, in a query and in a window.
    (
        "SELECT d.department FROM store_dept d ORDER BY d.department COLLATE \"C\"",
        "only on an unqualified column name",
    ),
    (
        "SELECT row_number() OVER (ORDER BY d.department COLLATE \"C\") AS r FROM store_dept d",
        "only on an unqualified column name",
    ),
    // Aliases, also of the same column, renames and computed values.
    ("SELECT s AS s FROM t ORDER BY s COLLATE \"C\"", "which a select item of the same query names"),
    ("SELECT i AS s2 FROM t ORDER BY s2 COLLATE \"C\"", "which a select item of the same query names"),
    (
        "SELECT v FROM (SELECT s AS v FROM t) AS x ORDER BY v COLLATE \"C\"",
        "a renamed or computed value",
    ),
    (
        "SELECT s FROM (SELECT max(s) AS s FROM t GROUP BY i) AS x ORDER BY s COLLATE \"C\"",
        "not a table column",
    ),
    (
        "SELECT s FROM (SELECT CAST(i AS VARCHAR) AS s FROM t) AS x ORDER BY s COLLATE \"C\"",
        "not a table column",
    ),
    (
        "SELECT s FROM (SELECT upper(s) AS s FROM t) AS x ORDER BY s COLLATE \"C\"",
        "not a table column",
    ),
    // Unions, in the input and in the ORDER BY of the set operation.
    (
        "SELECT s FROM (SELECT s FROM t UNION ALL SELECT s FROM t) AS u ORDER BY s COLLATE \"C\"",
        "a UNION's column",
    ),
    ("SELECT s FROM t UNION ALL SELECT s FROM t ORDER BY s COLLATE \"C\"", "set operation"),
    // Non-VARCHAR and unloaded columns.
    ("SELECT i FROM t ORDER BY i COLLATE \"C\"", "source type INTEGER"),
    ("SELECT s FROM unloaded ORDER BY s COLLATE \"C\"", "source type unknown"),
    // Other collations and positions.
    ("SELECT s FROM t ORDER BY s COLLATE NOCASE", "Collate"),
    ("SELECT s FROM t ORDER BY s COLLATE \"en_US\"", "Collate"),
    ("SELECT s FROM t ORDER BY s COLLATE \"POSIX\"", "Collate"),
    ("SELECT s FROM t ORDER BY upper(s) COLLATE \"C\"", "only on an unqualified column name"),
    ("SELECT s FROM t WHERE s COLLATE \"C\" < 'b' ORDER BY i", "Collate"),
    ("SELECT s COLLATE \"C\" AS c FROM t", "Collate"),
    ("SELECT s, count(*) AS n FROM t GROUP BY s COLLATE \"C\"", "Collate"),
    ("SELECT string_agg(s, ',' ORDER BY s COLLATE \"C\") AS a FROM t", "Collate"),
    (
        "SELECT s, row_number() OVER w AS r FROM t WINDOW w AS (ORDER BY s COLLATE \"C\")",
        "Collate",
    ),
    ("SELECT s FROM t ORDER BY (s COLLATE \"C\")", "Collate"),
];

#[tokio::test]
async fn other_collations_and_positions_are_refused() {
    let ctx = context();
    let mut wrong = vec![];
    for (sql, reason) in REFUSED {
        match plan(&ctx, sql).await {
            Ok(_) => wrong.push(format!("{sql}: planned")),
            Err(e) if !e.to_string().contains(reason) => {
                wrong.push(format!("{sql}: refused without '{reason}': {e}"))
            }
            Err(_) => {}
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
