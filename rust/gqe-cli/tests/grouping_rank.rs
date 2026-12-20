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

//! F28a: RANK over the outputs of a ROLLUP (experiment/design/F28-RANK-GROUPING.md), the shapes of
//! Prod-DS query_11 and query_21.
//!
//! - query_11 ranks `sum(ws_net_paid)` DESC, a DECIMAL(7,2) SUM, within
//!   `PARTITION BY grouping(a) + grouping(b), CASE WHEN grouping(b) = 0 THEN a END`, and orders by
//!   that GROUPING() sum, the CASE and the rank.
//! - query_21 ranks `CAST(SUM(x) AS DOUBLE) / CAST(SUM(y) AS DOUBLE)` ASC (DuckDB's DOUBLE of the
//!   DECIMAL(38,2) sums, each RN(K / 100) below 2^53 cents).
//!
//! The rows hold a data NULL in both ROLLUP keys (a level-0 group whose key is NULL next to the
//! padding NULL of the rolled-up levels), ties in the SUM and in the quotient, negative sums, and
//! (`big`) two sums of 80000000000000.01 and .02 whose DOUBLE values are equal (ulp 2^-6): DuckDB
//! ranks the DECIMALs, so the rank must use the exact integers K, not RN(K / 100). The tables have
//! Prod-DS's names and manifest types, planned as the campaign's batch client plans them (server
//! types); DataFusion executes the plans that GQE would receive, and the rows must be DuckDB
//! 1.5.6's (`$SP/f28r/oracle.py`).

use std::sync::Arc;

use datafusion::arrow::array::{
    ArrayRef, Decimal128Array, Int16Array, Int32Array, Int64Array, RecordBatch, StringArray,
};
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::common::TableReference;
use datafusion::datasource::MemTable;
use datafusion::logical_expr::LogicalPlan;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_substrait::logical_plan::consumer::from_substrait_plan;
use datafusion_substrait::logical_plan::producer::to_substrait_plan;
use gqe_cli::validate::{gqe_plan, plan_sql};

/// A column's source type in the load manifest.
#[derive(Clone, Copy)]
enum Col {
    Varchar,
    Integer,
    Smallint,
    Bigint,
    /// A rule-L1 DECIMAL(p, 2), stored as DOUBLE.
    Money(u8),
}

use Col::{Bigint, Integer, Money, Smallint, Varchar};

/// F43b: the product tables share their columns.
const PRODUCT_COLUMNS: &[(&str, Col)] = &[
    ("ps_item_sk", Varchar),
    ("ps_cat", Varchar),
    ("ps_quantity", Integer),
    ("ps_price", Money(7)),
];

/// F43b (Codex F43b r1): DuckDB's product widths: DECIMAL(9,2) * SMALLINT is DECIMAL(14,2),
/// DECIMAL(8,2) * INTEGER DECIMAL(18,2); DECIMAL(9,2) * INTEGER (19 digits) is capped at
/// DECIMAL(18,2) and fails at 10^18 units, a BIGINT factor gives DECIMAL(p + 19, s).
const PRODUCT_TYPE_COLUMNS: &[(&str, Col)] = &[
    ("pt_item", Varchar),
    ("pt_small", Smallint),
    ("pt_long", Bigint),
    ("pt_quantity", Integer),
    ("pt_price8", Money(8)),
    ("pt_price9", Money(9)),
];

const TABLES: [(&str, &[(&str, Col)]); 9] = [
    (
        "web_sales",
        &[
            ("ws_item_sk", Varchar),
            ("ws_net_paid", Money(7)),
            ("ws_ext_sales_price", Money(7)),
        ],
    ),
    (
        "item",
        &[
            ("i_item_sk", Varchar),
            ("i_category", Varchar),
            ("i_class", Varchar),
        ],
    ),
    ("big", &[("g", Varchar), ("k", Integer), ("v", Money(15))]),
    (
        "store_sales",
        &[
            ("ss_item_sk", Varchar),
            ("ss_quantity", Integer),
            ("ss_sales_price", Money(7)),
            ("ss_net_profit", Money(7)),
        ],
    ),
    ("prod_sales", PRODUCT_COLUMNS),
    ("prod_big", PRODUCT_COLUMNS),
    ("prod_over", PRODUCT_COLUMNS),
    ("prod_edge", PRODUCT_COLUMNS),
    ("prod_types", PRODUCT_TYPE_COLUMNS),
];

/// The load manifest of [`TABLES`].
fn manifest() -> String {
    let tables: Vec<String> = TABLES
        .iter()
        .map(|(table, columns)| {
            let columns: Vec<String> = columns
                .iter()
                .map(|(name, col)| {
                    let (duckdb, gqe, export, rule) = match col {
                        Varchar => (
                            "VARCHAR".to_string(),
                            "VARCHAR",
                            format!("\\\"{name}\\\""),
                            "null",
                        ),
                        Integer => (
                            "INTEGER".to_string(),
                            "INTEGER",
                            format!("\\\"{name}\\\""),
                            "null",
                        ),
                        Smallint => (
                            "SMALLINT".to_string(),
                            "SMALLINT",
                            format!("\\\"{name}\\\""),
                            "null",
                        ),
                        Bigint => (
                            "BIGINT".to_string(),
                            "BIGINT",
                            format!("\\\"{name}\\\""),
                            "null",
                        ),
                        Money(p) => (
                            format!("DECIMAL({p},2)"),
                            "DOUBLE",
                            format!("CAST(\\\"{name}\\\" AS DOUBLE)"),
                            "\"L1\"",
                        ),
                    };
                    format!(
                        "{{\"name\": \"{name}\", \"duckdb_type\": \"{duckdb}\", \"gqe_type\": \
                         \"{gqe}\", \"export_expr\": \"{export}\", \"rule\": {rule}}}"
                    )
                })
                .collect();
            format!(
                "{{\"gqe_name\": \"{table}\", \"columns\": [{}]}}",
                columns.join(", ")
            )
        })
        .collect();
    format!(
        "{{\"format\": \"gqe-x/load_manifest/3\", \"tables\": [{}]}}",
        tables.join(", ")
    )
}

/// How the planner sees the stored FLOAT64 columns.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Types {
    /// As GQE stores them.
    Physical,
    /// As the server advertises them (the campaign).
    Server,
}

/// The planning schema of `table`, as the batch client registers it.
fn planning_schema(table: &str, types: Types) -> SchemaRef {
    let (_, columns) = TABLES.iter().find(|(name, _)| *name == table).unwrap();
    let fields: Vec<Field> = columns
        .iter()
        .map(|(name, col)| {
            let t = match (col, types) {
                (Varchar, _) => DataType::Utf8,
                (Integer, _) => DataType::Int32,
                (Smallint, _) => DataType::Int16,
                (Bigint, _) => DataType::Int64,
                (Money(_), Types::Physical) => DataType::Float64,
                (Money(_), Types::Server) => DataType::Decimal128(15, 2),
            };
            Field::new(*name, t, true)
        })
        .collect();
    let server = Schema::new(fields);
    let schema = gqe_cli::l2::L2Types::from_manifest(&manifest())
        .unwrap()
        .server_table(table, &server)
        .unwrap()
        .unwrap();
    Arc::new(gqe_cli::client::all_nullable(&schema))
}

/// The batch client's planning context (schema-only tables).
fn context(types: Types) -> SessionContext {
    let ctx = SessionContext::new_with_config(SessionConfig::new());
    gqe_cli::functions::register_gqe_functions(&ctx);
    for (table, _) in TABLES {
        gqe_cli::client::register_planning_table(
            &ctx,
            TableReference::bare(table),
            &planning_schema(table, types),
            None,
        )
        .unwrap();
    }
    ctx
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Runtime::new().unwrap()
}

/// The plan GQE would receive (also serialized to Substrait).
fn plan(ctx: &SessionContext, sql: &str) -> datafusion::common::Result<LogicalPlan> {
    runtime().block_on(async {
        let plan = gqe_plan(plan_sql(ctx, sql).await?)?;
        to_substrait_plan(&plan, &ctx.state())?;
        Ok(plan)
    })
}

// ------------------------------------------------------------------------------------------------
// The rows.

/// (i_item_sk, i_category, i_class): i3's class and i7's category are data NULLs.
const ITEMS: [(&str, Option<&str>, Option<&str>); 7] = [
    ("i1", Some("Books"), Some("fiction")),
    ("i2", Some("Books"), Some("history")),
    ("i3", Some("Books"), None),
    ("i4", Some("Music"), Some("rock")),
    ("i5", Some("Music"), Some("pop")),
    ("i6", Some("Music"), Some("jazz")),
    ("i7", None, Some("misc")),
];

/// (ws_item_sk, ws_net_paid, ws_ext_sales_price) in cents. Books and Music both sum to 37.00
/// (tied), i1 and i2 to 15.00 (tied, and both at the margin 0.5), i4 and i5 to 20.00.
const WEB_SALES: [(&str, Option<i128>, Option<i128>); 10] = [
    ("i1", Some(1000), Some(2000)),
    ("i1", Some(500), Some(1000)),
    ("i2", Some(1500), Some(3000)),
    ("i3", Some(700), Some(1400)),
    ("i3", None, Some(100)),
    ("i4", Some(2000), Some(3000)),
    ("i5", Some(2000), Some(7000)),
    ("i6", Some(-300), Some(900)),
    ("i7", Some(50), Some(100)),
    ("i8", Some(999), Some(999)),
];

/// (g, k, v in cents): the groups (a, 1) and (a, 2) sum to 80000000000000.01 and .02, (a, 3) to
/// -80000000000000.00, so every level stays below 2^53 cents.
const BIG: [(&str, i32, i128); 27] = [
    ("a", 1, 900_000_000_000_000),
    ("a", 1, 900_000_000_000_000),
    ("a", 1, 900_000_000_000_000),
    ("a", 1, 900_000_000_000_000),
    ("a", 1, 900_000_000_000_000),
    ("a", 1, 900_000_000_000_000),
    ("a", 1, 900_000_000_000_000),
    ("a", 1, 900_000_000_000_000),
    ("a", 1, 800_000_000_000_001),
    ("a", 2, 900_000_000_000_000),
    ("a", 2, 900_000_000_000_000),
    ("a", 2, 900_000_000_000_000),
    ("a", 2, 900_000_000_000_000),
    ("a", 2, 900_000_000_000_000),
    ("a", 2, 900_000_000_000_000),
    ("a", 2, 900_000_000_000_000),
    ("a", 2, 900_000_000_000_000),
    ("a", 2, 800_000_000_000_002),
    ("a", 3, -900_000_000_000_000),
    ("a", 3, -900_000_000_000_000),
    ("a", 3, -900_000_000_000_000),
    ("a", 3, -900_000_000_000_000),
    ("a", 3, -900_000_000_000_000),
    ("a", 3, -900_000_000_000_000),
    ("a", 3, -900_000_000_000_000),
    ("a", 3, -900_000_000_000_000),
    ("a", 3, -800_000_000_000_000),
];

/// (ss_item_sk, ss_quantity, ss_sales_price, ss_net_profit in cents) (Codex F28a r1 A2, A3): s1
/// to s4 share the AVG profit 5.00 and s1/s2 also the quantity sum, s5's quantity sums to 0.
const STORE_SALES: [(&str, Option<i32>, Option<i128>, Option<i128>); 9] = [
    ("s1", Some(3), Some(100), Some(400)),
    ("s1", Some(1), Some(100), Some(600)),
    ("s2", Some(4), Some(250), Some(500)),
    ("s3", Some(2), Some(250), Some(500)),
    ("s3", None, None, Some(500)),
    ("s4", Some(7), Some(100), Some(500)),
    ("s5", Some(0), Some(300), Some(-100)),
    ("s6", Some(5), None, Some(900)),
    ("s6", Some(-5), Some(300), None),
];

/// F43b (Prod-DS query_35's `sum(coalesce(ss_sales_price * ss_quantity, 0))`): (item, category,
/// quantity, price in cents). A ties B's p3 and p4 at 5.00 (a NULL quantity and a NULL price count
/// 0); the NULL category is a data NULL next to the ROLLUP's padding, and its subtotal -15.00 ties
/// p6.
const PROD_SALES: [(&str, Option<&str>, Option<i32>, Option<i128>); 9] = [
    ("p1", Some("A"), Some(3), Some(100)),
    ("p1", Some("A"), Some(1), Some(100)),
    ("p2", Some("A"), Some(4), Some(250)),
    ("p3", Some("B"), Some(2), Some(250)),
    ("p3", Some("B"), None, Some(500)),
    ("p4", Some("B"), Some(7), None),
    ("p4", Some("B"), Some(5), Some(100)),
    ("p5", None, Some(0), Some(300)),
    ("p6", None, Some(-5), Some(300)),
];

/// F43b: p7 and p8 sum to 214748343225163.53 and .54 (9999999 * 2147483647 cents, p8 one cent
/// more), whose DOUBLE values are equal; p9 is the negative of p7.
const PROD_BIG: [(&str, Option<&str>, Option<i32>, Option<i128>); 4] = [
    ("p7", Some("C"), Some(2147483647), Some(9999999)),
    ("p8", Some("C"), Some(2147483647), Some(9999999)),
    ("p8", Some("C"), Some(1), Some(1)),
    ("p9", Some("C"), Some(-2147483647), Some(9999999)),
];

/// F43b: 215 such rows in one group: N * max |K| = 215 * 21474834322516353 > 2^62 - 1, the
/// run-time bound fails (DuckDB sums it in HUGEINT); `prod_edge` holds 214, the largest count
/// that the bound admits ((2^62 - 1) / (21474834322516353 + 1) = 214).
const PROD_OVER_ROWS: usize = 215;

/// F43b: (item, small, long, quantity, price8 and price9 in cents). t1 sums one cent less than
/// t2 in both products (equal DOUBLE values for the INTEGER product, 2^57.6 cents); t3's products
/// are NULL but one (SMALLINT) or all (INTEGER).
#[allow(clippy::type_complexity)]
const PROD_TYPES: [(
    &str,
    Option<i32>,
    Option<i32>,
    Option<i32>,
    Option<i128>,
    Option<i128>,
); 5] = [
    (
        "t1",
        Some(32767),
        Some(5),
        Some(2147483647),
        Some(99999999),
        Some(999999999),
    ),
    ("t1", Some(-1), Some(1), Some(-1), Some(1), Some(1)),
    (
        "t2",
        Some(32767),
        Some(5),
        Some(2147483647),
        Some(99999999),
        Some(999999999),
    ),
    ("t3", None, Some(7), Some(3), None, Some(100)),
    ("t3", Some(2), None, None, Some(250), Some(250)),
];

enum Value {
    Str(Option<String>),
    Int(Option<i32>),
    Cents(Option<i128>),
}

fn s(v: Option<&str>) -> Value {
    Value::Str(v.map(str::to_string))
}

/// The rows of `table`.
fn rows(table: &str) -> Vec<Vec<Value>> {
    match table {
        "web_sales" => WEB_SALES
            .iter()
            .map(|(item, paid, price)| {
                vec![s(Some(item)), Value::Cents(*paid), Value::Cents(*price)]
            })
            .collect(),
        "item" => ITEMS
            .iter()
            .map(|(item, category, class)| vec![s(Some(item)), s(*category), s(*class)])
            .collect(),
        "big" => BIG
            .iter()
            .map(|(g, k, v)| vec![s(Some(g)), Value::Int(Some(*k)), Value::Cents(Some(*v))])
            .collect(),
        "store_sales" => STORE_SALES
            .iter()
            .map(|(item, q, price, profit)| {
                vec![
                    s(Some(item)),
                    Value::Int(*q),
                    Value::Cents(*price),
                    Value::Cents(*profit),
                ]
            })
            .collect(),
        "prod_types" => PROD_TYPES
            .iter()
            .map(|(item, small, long, q, price8, price9)| {
                vec![
                    s(Some(item)),
                    Value::Int(*small),
                    Value::Int(*long),
                    Value::Int(*q),
                    Value::Cents(*price8),
                    Value::Cents(*price9),
                ]
            })
            .collect(),
        "prod_sales" | "prod_big" | "prod_over" | "prod_edge" => {
            let over = [("p0", Some("D"), Some(2147483647), Some(9999999))];
            let rows: Vec<_> = match table {
                "prod_sales" => PROD_SALES.to_vec(),
                "prod_big" => PROD_BIG.to_vec(),
                "prod_edge" => over.repeat(PROD_OVER_ROWS - 1),
                _ => over.repeat(PROD_OVER_ROWS),
            };
            rows.iter()
                .map(|(item, cat, q, price)| {
                    vec![s(Some(item)), s(*cat), Value::Int(*q), Value::Cents(*price)]
                })
                .collect()
        }
        _ => unreachable!(),
    }
}

/// The tables with their rows, as the server advertises them.
fn data_context() -> SessionContext {
    let ctx = SessionContext::new_with_config(SessionConfig::new());
    gqe_cli::functions::register_gqe_functions(&ctx);
    for (table, _) in TABLES {
        let schema = planning_schema(table, Types::Server);
        let rows = rows(table);
        let columns: Vec<ArrayRef> = (0..schema.fields().len())
            .map(|c| -> ArrayRef {
                match schema.field(c).data_type() {
                    DataType::Int32 => Arc::new(Int32Array::from(
                        rows.iter()
                            .map(|r| match &r[c] {
                                Value::Int(v) => *v,
                                _ => unreachable!(),
                            })
                            .collect::<Vec<_>>(),
                    )),
                    DataType::Int16 => Arc::new(Int16Array::from(
                        rows.iter()
                            .map(|r| match &r[c] {
                                Value::Int(v) => v.map(|v| i16::try_from(v).unwrap()),
                                _ => unreachable!(),
                            })
                            .collect::<Vec<_>>(),
                    )),
                    DataType::Int64 => Arc::new(Int64Array::from(
                        rows.iter()
                            .map(|r| match &r[c] {
                                Value::Int(v) => v.map(i64::from),
                                _ => unreachable!(),
                            })
                            .collect::<Vec<_>>(),
                    )),
                    DataType::Decimal128(..) => Arc::new(
                        Decimal128Array::from(
                            rows.iter()
                                .map(|r| match &r[c] {
                                    Value::Cents(v) => *v,
                                    _ => unreachable!(),
                                })
                                .collect::<Vec<_>>(),
                        )
                        .with_precision_and_scale(15, 2)
                        .unwrap(),
                    ),
                    _ => Arc::new(StringArray::from(
                        rows.iter()
                            .map(|r| match &r[c] {
                                Value::Str(v) => v.clone(),
                                _ => unreachable!(),
                            })
                            .collect::<Vec<_>>(),
                    )),
                }
            })
            .collect();
        let batch = RecordBatch::try_new(schema.clone(), columns).unwrap();
        ctx.register_table(
            table,
            Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap()),
        )
        .unwrap();
    }
    ctx
}

/// The rows of the plan GQE would receive for `sql`, serialized to Substrait and read back (Codex
/// F28a r1 A1: the serialized plan, not the in-memory one), executed by DataFusion: `|`-joined,
/// NULL for SQL NULL, in the returned order. The plan must call `function` (the lowering).
fn execute(
    ctx: &SessionContext,
    sql: &str,
    function: &str,
) -> datafusion::common::Result<Vec<String>> {
    runtime().block_on(async {
        let plan = gqe_plan(plan_sql(ctx, sql).await?)?;
        let text = plan.display_indent().to_string();
        assert!(
            text.contains(function),
            "{sql}\ndoes not call {function}:\n{text}"
        );
        let substrait = to_substrait_plan(&plan, &ctx.state())?;
        let plan = from_substrait_plan(&ctx.state(), &substrait).await?;
        let batches = ctx.execute_logical_plan(plan).await?.collect().await?;
        let mut rows = vec![];
        for batch in &batches {
            for row in 0..batch.num_rows() {
                let values: Vec<String> = batch
                    .columns()
                    .iter()
                    .map(|c| match c.is_null(row) {
                        true => "NULL".to_string(),
                        false => array_value_to_string(c, row).unwrap(),
                    })
                    .collect();
                rows.push(values.join("|"));
            }
        }
        Ok(rows)
    })
}

// ------------------------------------------------------------------------------------------------
// The queries (the benchmark texts without the date join, a total order appended).

const QUERY_11: &str = "SELECT sum(ws_net_paid) AS total_sum, i_category, i_class, \
     grouping(i_category)+grouping(i_class) AS lochierarchy, rank() OVER (PARTITION BY \
     grouping(i_category)+grouping(i_class), CASE WHEN grouping(i_class) = 0 THEN i_category END \
     ORDER BY sum(ws_net_paid) DESC) AS rank_within_parent FROM web_sales, item WHERE i_item_sk = \
     ws_item_sk GROUP BY ROLLUP (i_category, i_class) ORDER BY \
     grouping(i_category)+grouping(i_class) DESC, CASE WHEN grouping(i_category)+grouping(i_class) \
     = 0 THEN i_category END, rank_within_parent, i_category, i_class LIMIT 10000";

const QUERY_21: &str = "SELECT CAST(SUM(ws_net_paid) AS DOUBLE) / CAST(SUM(ws_ext_sales_price) AS \
     DOUBLE) AS gross_margin, i_category, i_class, grouping(i_category)+grouping(i_class) AS \
     lochierarchy, rank() OVER (PARTITION BY grouping(i_category)+grouping(i_class), CASE WHEN \
     grouping(i_class) = 0 THEN i_category END ORDER BY CAST(SUM(ws_net_paid) AS DOUBLE) / \
     CAST(SUM(ws_ext_sales_price) AS DOUBLE) ASC) AS rank_within_parent FROM web_sales, item \
     WHERE i_item_sk = ws_item_sk GROUP BY ROLLUP (i_category, i_class) ORDER BY \
     grouping(i_category)+grouping(i_class) DESC, CASE WHEN grouping(i_category)+grouping(i_class) \
     = 0 THEN i_category END, rank_within_parent, i_category, i_class";

const BIG_SUMS: &str = "SELECT sum(v) AS s, g, k, grouping(g)+grouping(k) AS l, rank() OVER \
     (PARTITION BY grouping(g)+grouping(k) ORDER BY sum(v) DESC) AS r FROM big GROUP BY ROLLUP \
     (g, k) ORDER BY l, r, k";

/// The two keys outside grouping sets (F22a refused them as F22b).
const PLAIN_SUM: &str = "SELECT item, rank() OVER (ORDER BY a DESC) AS r FROM (SELECT ws_item_sk \
     AS item, sum(ws_net_paid) AS a FROM web_sales GROUP BY ws_item_sk) v ORDER BY r, item";

const PLAIN_QUOTIENT: &str = "SELECT item, a, rank() OVER (ORDER BY a) AS r FROM (SELECT \
     ws_item_sk AS item, CAST(SUM(ws_net_paid) AS DOUBLE) / CAST(SUM(ws_ext_sales_price) AS \
     DOUBLE) AS a FROM web_sales GROUP BY ws_item_sk) v ORDER BY r, item";

/// Codex F28a r1 A2: an AVG rank with an INTEGER SUM tie-breaker (with and without HAVING over
/// it) and an INTEGER SUM as an outer sort key: the integer SUM is a base key, never lowered.
const AVG_THEN_SUM: &str = "SELECT ss_item_sk, rank() OVER (ORDER BY avg(ss_net_profit), \
     sum(ss_quantity)) AS r FROM store_sales GROUP BY ss_item_sk HAVING sum(ss_quantity) > 0 \
     ORDER BY r, ss_item_sk";

const AVG_THEN_SUM_NO_HAVING: &str = "SELECT ss_item_sk, rank() OVER (ORDER BY \
     avg(ss_net_profit), sum(ss_quantity)) AS r FROM store_sales GROUP BY ss_item_sk ORDER BY r, \
     ss_item_sk";

const INTEGER_SUM_SORT: &str = "SELECT item, q, r FROM (SELECT ss_item_sk AS item, \
     sum(ss_quantity) AS q, rank() OVER (ORDER BY avg(ss_net_profit)) AS r FROM store_sales \
     GROUP BY ss_item_sk) v ORDER BY q, item";

/// F43b: Prod-DS query_35's shape: RANK by `sum(coalesce(d * i, 0))` within a ROLLUP partition.
const QUERY_35: &str = "SELECT * FROM (SELECT ps_cat, ps_item_sk, sumsales, rank() OVER \
     (PARTITION BY ps_cat ORDER BY sumsales DESC) AS rk FROM (SELECT ps_cat, ps_item_sk, \
     sum(coalesce(ps_price * ps_quantity, 0)) AS sumsales FROM prod_sales GROUP BY ROLLUP \
     (ps_cat, ps_item_sk)) AS dw1) AS dw2 WHERE rk <= 3 ORDER BY ps_cat, ps_item_sk, sumsales, rk";

/// F43b: the factors in the other order; the sums differ by one cent with equal DOUBLE values.
const PRODUCT_BIG: &str = "SELECT ps_item_sk, rank() OVER (ORDER BY sum(ps_quantity * ps_price) \
     DESC) AS r FROM prod_big GROUP BY ps_item_sk ORDER BY r";

/// F43b: the final ORDER BY over a ranked SUM orders by its exact DECIMAL: (a, 2) sums one cent
/// more than (a, 1), with an equal DOUBLE (by DOUBLE, the tie would fall to k).
const BIG_SORT: &str = "SELECT k, rank() OVER (ORDER BY sum(v)) AS r FROM big GROUP BY k ORDER BY \
     sum(v) DESC, k";

/// F43b: a group beyond the run-time bound.
const PRODUCT_OVER: &str = "SELECT ps_item_sk, rank() OVER (ORDER BY sum(ps_price * \
     ps_quantity)) AS r FROM prod_over GROUP BY ps_item_sk";

/// F43b: the same over 214 rows, which the bound admits.
const PRODUCT_EDGE: &str = "SELECT ps_item_sk, rank() OVER (ORDER BY sum(ps_price * \
     ps_quantity)) AS r FROM prod_edge GROUP BY ps_item_sk";

/// F43b: a COALESCE default other than 0 (5 is K = 500 at scale 2).
const COALESCE_FIVE: &str = "SELECT ps_item_sk, sum(coalesce(ps_price * ps_quantity, 5)) AS s, \
     rank() OVER (ORDER BY sum(coalesce(ps_price * ps_quantity, 5)) DESC) AS r FROM prod_sales \
     GROUP BY ps_item_sk ORDER BY r, ps_item_sk";

/// F43b: DECIMAL(9,2) * SMALLINT (DECIMAL(14,2)).
const PRODUCT_SMALLINT: &str = "SELECT pt_item, rank() OVER (ORDER BY sum(pt_price9 * pt_small) \
     DESC) AS r FROM prod_types GROUP BY pt_item ORDER BY r, pt_item";

/// F43b: INTEGER * DECIMAL(8,2) (DECIMAL(18,2), the widest), ascending (NULLS LAST).
const PRODUCT_WIDEST: &str = "SELECT pt_item, rank() OVER (ORDER BY sum(pt_quantity * \
     pt_price8)) AS r FROM prod_types GROUP BY pt_item ORDER BY r, pt_item";

/// DuckDB 1.5.6's rows (`$SP/f28r/oracle.py`; F43b:
/// `test/resource/gqex_tpch_sf0.01/f43b_product_rank_duckdb.py`), its DECIMAL sums as DOUBLE.
const QUERY_11_ROWS: [&str; 11] = [
    "74.5|NULL|NULL|2|1",
    "37.0|Books|NULL|1|1",
    "37.0|Music|NULL|1|1",
    "0.5|NULL|NULL|1|3",
    "15.0|Books|fiction|0|1",
    "15.0|Books|history|0|1",
    "7.0|Books|NULL|0|3",
    "20.0|Music|pop|0|1",
    "20.0|Music|rock|0|1",
    "-3.0|Music|jazz|0|3",
    "0.5|NULL|misc|0|1",
];

const QUERY_21_ROWS: [&str; 11] = [
    "0.4027027027027027|NULL|NULL|2|1",
    "0.3394495412844037|Music|NULL|1|1",
    "0.49333333333333335|Books|NULL|1|2",
    "0.5|NULL|NULL|1|3",
    "0.4666666666666667|Books|NULL|0|1",
    "0.5|Books|fiction|0|2",
    "0.5|Books|history|0|2",
    "-0.3333333333333333|Music|jazz|0|1",
    "0.2857142857142857|Music|pop|0|2",
    "0.6666666666666666|Music|rock|0|3",
    "0.5|NULL|misc|0|1",
];

const PLAIN_SUM_ROWS: [&str; 8] = [
    "i4|1", "i5|1", "i1|3", "i2|3", "i8|5", "i3|6", "i7|7", "i6|8",
];

const PLAIN_QUOTIENT_ROWS: [&str; 8] = [
    "i6|-0.3333333333333333|1",
    "i5|0.2857142857142857|2",
    "i3|0.4666666666666667|3",
    "i1|0.5|4",
    "i2|0.5|4",
    "i7|0.5|4",
    "i4|0.6666666666666666|7",
    "i8|1.0|8",
];

const AVG_THEN_SUM_ROWS: [&str; 4] = ["s3|1", "s1|2", "s2|2", "s4|4"];

const AVG_THEN_SUM_NO_HAVING_ROWS: [&str; 6] = ["s5|1", "s3|2", "s1|3", "s2|3", "s4|5", "s6|6"];

const INTEGER_SUM_SORT_ROWS: [&str; 6] =
    ["s5|0|1", "s6|0|6", "s3|2|2", "s1|4|2", "s2|4|2", "s4|7|2"];

const QUERY_35_ROWS: [&str; 10] = [
    "A|p1|4.0|3",
    "A|p2|10.0|2",
    "A|NULL|14.0|1",
    "B|p3|5.0|2",
    "B|p4|5.0|2",
    "B|NULL|10.0|1",
    "NULL|p5|0.0|2",
    "NULL|p6|-15.0|3",
    "NULL|NULL|-15.0|3",
    "NULL|NULL|9.0|1",
];

const PRODUCT_BIG_ROWS: [&str; 3] = ["p8|1", "p7|2", "p9|3"];

const BIG_SORT_ROWS: [&str; 3] = ["2|3", "1|2", "3|1"];

const PRODUCT_EDGE_ROWS: [&str; 1] = ["p0|1"];

const COALESCE_FIVE_ROWS: [&str; 6] = [
    "p2|10.0|1",
    "p3|10.0|1",
    "p4|10.0|1",
    "p1|4.0|4",
    "p5|0.0|5",
    "p6|-15.0|6",
];

const PRODUCT_SMALLINT_ROWS: [&str; 3] = ["t2|1", "t1|2", "t3|3"];

const PRODUCT_WIDEST_ROWS: [&str; 3] = ["t1|1", "t2|2", "t3|3"];

const BIG_ROWS: [&str; 5] = [
    "80000000000000.02|a|2|0|1",
    "80000000000000.02|a|1|0|2",
    "-80000000000000.0|a|3|0|3",
    "80000000000000.03|a|NULL|1|1",
    "80000000000000.03|NULL|NULL|2|1",
];

#[test]
fn rollup_ranks_as_duckdb() {
    let ctx = data_context();
    for (name, sql, function, expected) in [
        (
            "query_11",
            QUERY_11,
            "gqe_decimal_checked_sum",
            &QUERY_11_ROWS[..],
        ),
        (
            "query_21",
            QUERY_21,
            "gqe_decimal_range",
            &QUERY_21_ROWS[..],
        ),
        ("big", BIG_SUMS, "gqe_decimal_checked_sum", &BIG_ROWS[..]),
        (
            "plain SUM",
            PLAIN_SUM,
            "gqe_decimal_checked_sum",
            &PLAIN_SUM_ROWS[..],
        ),
        (
            "plain quotient",
            PLAIN_QUOTIENT,
            "gqe_decimal_range",
            &PLAIN_QUOTIENT_ROWS[..],
        ),
        (
            "AVG then INTEGER SUM, HAVING",
            AVG_THEN_SUM,
            "gqe_decimal_avg",
            &AVG_THEN_SUM_ROWS[..],
        ),
        (
            "AVG then INTEGER SUM",
            AVG_THEN_SUM_NO_HAVING,
            "gqe_decimal_avg",
            &AVG_THEN_SUM_NO_HAVING_ROWS[..],
        ),
        (
            "INTEGER SUM sort key",
            INTEGER_SUM_SORT,
            "gqe_decimal_avg",
            &INTEGER_SUM_SORT_ROWS[..],
        ),
        (
            "query_35",
            QUERY_35,
            "gqe_decimal_checked_sum",
            &QUERY_35_ROWS[..],
        ),
        (
            "product, one cent apart",
            PRODUCT_BIG,
            "gqe_decimal_checked_sum",
            &PRODUCT_BIG_ROWS[..],
        ),
        (
            "sort by a ranked SUM",
            BIG_SORT,
            "gqe_decimal_checked_sum",
            &BIG_SORT_ROWS[..],
        ),
        (
            "214 products, the bound",
            PRODUCT_EDGE,
            "gqe_decimal_checked_sum",
            &PRODUCT_EDGE_ROWS[..],
        ),
        (
            "COALESCE default 5",
            COALESCE_FIVE,
            "gqe_decimal_checked_sum",
            &COALESCE_FIVE_ROWS[..],
        ),
        (
            "DECIMAL(9,2) * SMALLINT",
            PRODUCT_SMALLINT,
            "gqe_decimal_checked_sum",
            &PRODUCT_SMALLINT_ROWS[..],
        ),
        (
            "INTEGER * DECIMAL(8,2)",
            PRODUCT_WIDEST,
            "gqe_decimal_checked_sum",
            &PRODUCT_WIDEST_ROWS[..],
        ),
    ] {
        let rows = execute(&ctx, sql, function).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(rows, expected, "{name}");
    }
}

/// F43b: a group whose sum of products could leave the exact INT64 range fails loudly at run time
/// (N * max |K| > 2^62 - 1), where DuckDB still sums it; the plan bounds it per group.
#[test]
fn product_sums_beyond_the_bound_fail() {
    let ctx = data_context();
    let error = execute(&ctx, PRODUCT_OVER, "gqe_decimal_checked_sum").unwrap_err();
    assert!(
        error
            .to_string()
            .contains("a DECIMAL sum outside the exact INT64 range"),
        "{error}"
    );
}

/// F43b: products outside the shape keep the base refusal: two DECIMALs, products wider than
/// DuckDB's DECIMAL(18) (DECIMAL(15,2) or DECIMAL(9,2) times INTEGER: DuckDB fails at 10^18
/// units; Codex F43b r1), a BIGINT factor, an integer literal factor, a DOUBLE factor, a sum of
/// products under the cast chains of F22a and F28, a product SUM in a HAVING, and the shapes
/// planned with the stored FLOAT64 types.
#[test]
fn other_products_are_refused() {
    let server = context(Types::Server);
    let physical = context(Types::Physical);
    for (ctx, sql) in [
        (
            &server,
            "SELECT ps_item_sk, rank() OVER (ORDER BY sum(ps_price * ps_price)) AS r FROM \
             prod_sales GROUP BY ps_item_sk",
        ),
        (
            &server,
            "SELECT g, rank() OVER (ORDER BY sum(v * k)) AS r FROM big GROUP BY g",
        ),
        (
            &server,
            "SELECT ps_item_sk, rank() OVER (ORDER BY sum(ps_price * 3)) AS r FROM prod_sales \
             GROUP BY ps_item_sk",
        ),
        (
            &server,
            "SELECT ps_item_sk, rank() OVER (ORDER BY sum(CAST(ps_price AS DOUBLE) * \
             ps_quantity)) AS r FROM prod_sales GROUP BY ps_item_sk",
        ),
        // The cast chains of F22a and F28 keep the base's refusal of a sum of products.
        (
            &server,
            "SELECT ps_item_sk, rank() OVER (ORDER BY CAST(sum(ps_price * ps_quantity) AS \
             DOUBLE)) AS r FROM prod_sales GROUP BY ps_item_sk",
        ),
        (
            &server,
            "SELECT ps_cat, rank() OVER (ORDER BY CAST(CAST(sum(ps_price * ps_quantity) AS \
             DECIMAL(15,4)) AS DOUBLE)) AS r FROM prod_sales GROUP BY ROLLUP (ps_cat)",
        ),
        (
            &server,
            "SELECT pt_item, rank() OVER (ORDER BY sum(pt_price9 * pt_quantity)) AS r FROM \
             prod_types GROUP BY pt_item",
        ),
        (
            &server,
            "SELECT pt_item, rank() OVER (ORDER BY sum(pt_price8 * pt_long)) AS r FROM \
             prod_types GROUP BY pt_item",
        ),
        (
            &server,
            "SELECT ps_item_sk, rank() OVER (ORDER BY sum(ps_price * ps_quantity)) AS r FROM \
             prod_sales GROUP BY ps_item_sk HAVING sum(ps_price * ps_quantity) > 1",
        ),
        (
            &server,
            "SELECT ps_item_sk, sum(ps_price * ps_quantity) + 1 AS s, rank() OVER (ORDER BY \
             sum(ps_price * ps_quantity)) AS r FROM prod_sales GROUP BY ps_item_sk",
        ),
        (&physical, QUERY_35),
        (&physical, PRODUCT_BIG),
    ] {
        let error = plan(ctx, sql).expect_err(sql).to_string();
        assert!(error.contains("ordered windows only"), "{sql}\n{error}");
    }
}

/// F43b: a product SUM that no RANK orders by (a plain output, a sort key, next to a RANK over
/// another SUM) is not lowered: the plan is the base's, without the F43b run-time bound.
#[test]
fn product_sums_outside_rank_keys_are_not_lowered() {
    let server = context(Types::Server);
    for sql in [
        "SELECT ps_item_sk, sum(ps_price * ps_quantity) AS s FROM prod_sales GROUP BY ps_item_sk",
        "SELECT ps_item_sk, sum(ps_price * ps_quantity) AS s FROM prod_sales GROUP BY ps_item_sk \
         ORDER BY s",
        "SELECT ps_item_sk, sum(ps_price * ps_quantity) AS s, rank() OVER (ORDER BY \
         sum(ps_quantity)) AS r FROM prod_sales GROUP BY ps_item_sk",
    ] {
        let plan = plan(&server, sql).expect(sql).display_indent().to_string();
        assert!(
            !plan.contains("gqe_decimal_checked_sum") && !plan.contains("gqe_decimal_scale"),
            "{sql}\n{plan}"
        );
    }
}

/// Planned with the stored FLOAT64 types (no DECIMAL to sum exactly), the shapes keep the base
/// refusal; so do a ROW_NUMBER over the SUM and a RANK over a computed SUM.
#[test]
fn other_rollup_ranks_are_refused() {
    let mut cases: Vec<(&str, SessionContext, String)> = vec![
        (
            "query_11, physical",
            context(Types::Physical),
            QUERY_11.into(),
        ),
        (
            "query_21, physical",
            context(Types::Physical),
            QUERY_21.into(),
        ),
    ];
    for (name, key) in [
        (
            "ROW_NUMBER",
            "row_number() OVER (PARTITION BY grouping(i_class) ORDER BY sum(ws_net_paid))",
        ),
        (
            "SUM + 1",
            "rank() OVER (PARTITION BY grouping(i_class) ORDER BY sum(ws_net_paid) + 1)",
        ),
        (
            "CAST(SUM) * CAST(SUM)",
            "rank() OVER (ORDER BY CAST(sum(ws_net_paid) AS DOUBLE) * CAST(sum(ws_net_paid) AS \
             DOUBLE))",
        ),
    ] {
        cases.push((
            name,
            context(Types::Server),
            format!(
                "SELECT i_category, i_class, {key} AS r FROM web_sales, item WHERE i_item_sk = \
                 ws_item_sk GROUP BY ROLLUP (i_category, i_class)"
            ),
        ));
    }
    // Codex F28a r1 A3: a grouping key outside the grammar (a stored DECIMAL, an integer division)
    // is refused also when the RANK key is an exact SUM, with and without a GROUPING() partition.
    // m4: ROW_NUMBER over grouping-set outputs stays refused.
    for (name, sql) in [
        (
            "DECIMAL grouping key",
            "SELECT ss_sales_price, ss_item_sk, sum(ss_net_profit) AS s, rank() OVER (ORDER BY \
             sum(ss_net_profit)) AS r FROM store_sales GROUP BY GROUPING SETS ((ss_sales_price, \
             ss_item_sk), (ss_sales_price))",
        ),
        (
            "DECIMAL grouping key, GROUPING() partition",
            "SELECT ss_sales_price, ss_item_sk, sum(ss_net_profit) AS s, rank() OVER (PARTITION BY \
             grouping(ss_item_sk) ORDER BY sum(ss_net_profit)) AS r FROM store_sales GROUP BY \
             GROUPING SETS ((ss_sales_price, ss_item_sk), (ss_sales_price))",
        ),
        (
            "integer division grouping key",
            "SELECT k, ss_item_sk, sum(ss_net_profit) AS s, rank() OVER (ORDER BY \
             sum(ss_net_profit)) AS r FROM (SELECT ss_quantity / 2 AS k, ss_item_sk, ss_net_profit \
             FROM store_sales) t GROUP BY k, ROLLUP (ss_item_sk)",
        ),
        (
            "integer division grouping key, GROUPING() partition",
            "SELECT k, ss_item_sk, sum(ss_net_profit) AS s, rank() OVER (PARTITION BY \
             grouping(ss_item_sk) ORDER BY sum(ss_net_profit)) AS r FROM (SELECT ss_quantity / 2 \
             AS k, ss_item_sk, ss_net_profit FROM store_sales) t GROUP BY k, ROLLUP (ss_item_sk)",
        ),
        // Codex F28a r3: an ordinary GROUP BY with a key outside the grammar is refused when the
        // RANK key is a measure that F28 newly admits (a bare SUM, a direct DOUBLE cast of a SUM).
        (
            "integer division key, ordinary GROUP BY",
            "SELECT k, rank() OVER (ORDER BY sum(ss_net_profit) DESC) AS r FROM (SELECT \
             ss_quantity / 2 AS k, ss_net_profit FROM store_sales) t GROUP BY k",
        ),
        (
            "integer CASE predicate key, ordinary GROUP BY",
            "SELECT k, rank() OVER (ORDER BY sum(ss_net_profit) DESC) AS r FROM (SELECT CASE WHEN \
             ss_quantity / 2 = 1 THEN NULL ELSE ss_quantity END AS k, ss_net_profit FROM \
             store_sales) t GROUP BY k",
        ),
        (
            "DECIMAL key, ordinary GROUP BY",
            "SELECT ss_sales_price, rank() OVER (ORDER BY sum(ss_net_profit)) AS r FROM \
             store_sales GROUP BY ss_sales_price",
        ),
        (
            "integer division key, ordinary GROUP BY, DOUBLE SUM quotient",
            "SELECT k, rank() OVER (ORDER BY CAST(sum(ss_net_profit) AS DOUBLE) / \
             CAST(sum(ss_sales_price) AS DOUBLE)) AS r FROM (SELECT ss_quantity / 2 AS k, \
             ss_net_profit, ss_sales_price FROM store_sales) t GROUP BY k",
        ),
        (
            "integer division key, ordinary GROUP BY, F22a quotient computed in the window",
            "SELECT k, rank() OVER (ORDER BY CAST(CAST(sum(ss_net_profit) AS DECIMAL(15, 4)) AS \
             DOUBLE) / CAST(CAST(sum(ss_sales_price) AS DECIMAL(15, 4)) AS DOUBLE)) AS r FROM \
             (SELECT ss_quantity / 2 AS k, ss_net_profit, ss_sales_price FROM store_sales) t \
             GROUP BY k",
        ),
        (
            "integer division key, ordinary GROUP BY, F22a cast chain computed in the window",
            "SELECT k, rank() OVER (ORDER BY CAST(CAST(sum(ss_net_profit) AS DECIMAL(15, 4)) AS \
             DOUBLE)) AS r FROM (SELECT ss_quantity / 2 AS k, ss_net_profit FROM store_sales) t \
             GROUP BY k",
        ),
        (
            "ROW_NUMBER over grouping keys",
            "SELECT i_category, i_class, count(*) AS c, row_number() OVER (PARTITION BY \
             grouping(i_category), grouping(i_class) ORDER BY i_category, i_class) AS r FROM item \
             GROUP BY ROLLUP (i_category, i_class)",
        ),
    ] {
        cases.push((name, context(Types::Server), sql.to_string()));
    }
    for (name, ctx, sql) in &cases {
        let outcome = plan(ctx, sql);
        assert!(outcome.is_err(), "{name}: planned\n{sql}");
    }
}
