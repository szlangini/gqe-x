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

//! F22a: RANK over exact DOUBLE values of stored DECIMALs (experiment/design/F22-DECIMAL-RANK.md),
//! the keys of Prod-DS query_4 and query_48.
//!
//! - query_4 ranks `avg(ss_net_profit)`, which DuckDB 1.5.6 computes as
//!   `(double)((long double)S / (long double)(100 N))` over the exact sum S of cents: an x87
//!   division rounded to 64 bits and then to 53 bits. The correctly rounded quotient differs in
//!   about 1 of 2,800 groups (i01 to i12 below are such groups, confirmed in DuckDB), and the
//!   FLOAT64 average of the stored values differs more often.
//! - query_48 ranks `CAST(CAST(SUM(x) AS DECIMAL(15,4)) AS DOUBLE)` quotients: the SUM of an
//!   INTEGER (exact) or of a DECIMAL(7,2) (the exact sum of cents, then RN(K / 100)), with
//!   DuckDB's loud error at |value| >= 10^11.
//!
//! The tables have Prod-DS's names and manifest types, planned as the campaign's batch client
//! plans them (server types: FLOAT64 advertised as DECIMAL(15, 2); every column nullable). Both
//! queries run as written; DataFusion executes the plans that GQE would receive over the same rows
//! as DuckDB 1.5.6 (`$SP/f22/oracle/gen.py`), and the rows must be DuckDB's. Every other DOUBLE
//! ranking key keeps the base refusal, byte for byte.

use std::sync::Arc;

use datafusion::arrow::array::{
    ArrayRef, Decimal128Array, Int16Array, Int32Array, RecordBatch, StringArray,
};
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::common::TableReference;
use datafusion::datasource::MemTable;
use datafusion::logical_expr::LogicalPlan;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_substrait::logical_plan::producer::to_substrait_plan;
use gqe_cli::validate::{gqe_plan, plan_sql};

/// A column's source type in the load manifest.
#[derive(Clone, Copy)]
enum Col {
    Varchar,
    Integer,
    /// A rule-L1 DECIMAL(p, 2), stored as DOUBLE.
    Money(u8),
    /// Inconsistent loader metadata: an INTEGER source declared SMALLINT and stored as Int16.
    Narrowed,
}

use Col::{Integer, Money, Narrowed, Varchar};

/// The tables (Prod-DS names and manifest types, only the columns of the queries) and `big`.
const TABLES: [(&str, &[(&str, Col)]); 10] = [
    (
        "store_sales",
        &[
            ("ss_sold_date_sk", Varchar),
            ("ss_item_sk", Varchar),
            ("ss_store_sk", Varchar),
            ("ss_ticket_number", Integer),
            ("ss_quantity", Integer),
            ("ss_net_paid", Money(7)),
            ("ss_net_profit", Money(7)),
        ],
    ),
    (
        "store_returns",
        &[
            ("sr_ticket_number", Integer),
            ("sr_item_sk", Varchar),
            ("sr_return_quantity", Integer),
            ("sr_return_amt", Money(7)),
        ],
    ),
    (
        "web_sales",
        &[
            ("ws_sold_date_sk", Varchar),
            ("ws_item_sk", Varchar),
            ("ws_order_number", Integer),
            ("ws_quantity", Integer),
            ("ws_net_paid", Money(7)),
        ],
    ),
    (
        "web_returns",
        &[
            ("wr_order_number", Integer),
            ("wr_item_sk", Varchar),
            ("wr_return_quantity", Integer),
            ("wr_return_amt", Money(7)),
        ],
    ),
    (
        "catalog_sales",
        &[
            ("cs_sold_date_sk", Varchar),
            ("cs_item_sk", Varchar),
            ("cs_order_number", Integer),
            ("cs_quantity", Integer),
            ("cs_net_paid", Money(7)),
        ],
    ),
    (
        "catalog_returns",
        &[
            ("cr_order_number", Integer),
            ("cr_item_sk", Varchar),
            ("cr_return_quantity", Integer),
            ("cr_return_amount", Money(7)),
        ],
    ),
    (
        "date_dim",
        &[
            ("d_date_sk", Varchar),
            ("d_year", Integer),
            ("d_moy", Integer),
            ("d_day_name", Varchar),
        ],
    ),
    (
        "item",
        &[
            ("i_item_sk", Varchar),
            ("i_brand", Varchar),
            ("i_category", Varchar),
            ("i_product_name", Varchar),
        ],
    ),
    ("big", &[("k", Integer), ("n", Integer), ("v", Money(15))]),
    ("odd", &[("k", Integer), ("q", Narrowed)]),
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
                        Narrowed => (
                            "INTEGER".to_string(),
                            "SMALLINT",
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
fn planning_schema(table: &str, types: Types, manifest: bool) -> SchemaRef {
    let (_, columns) = TABLES.iter().find(|(name, _)| *name == table).unwrap();
    let fields: Vec<Field> = columns
        .iter()
        .map(|(name, col)| {
            let t = match (col, types) {
                (Varchar, _) => DataType::Utf8,
                (Integer, _) => DataType::Int32,
                (Narrowed, _) => DataType::Int16,
                (Money(_), Types::Physical) => DataType::Float64,
                (Money(_), Types::Server) => DataType::Decimal128(15, 2),
            };
            Field::new(*name, t, true)
        })
        .collect();
    let server = Schema::new(fields);
    let schema = match manifest {
        true => gqe_cli::l2::L2Types::from_manifest(&self::manifest())
            .unwrap()
            .server_table(table, &server)
            .unwrap()
            .unwrap(),
        false => Arc::new(server),
    };
    Arc::new(gqe_cli::client::all_nullable(&schema))
}

/// The batch client's planning context (schema-only tables).
fn context(types: Types, manifest: bool) -> SessionContext {
    let ctx = SessionContext::new_with_config(SessionConfig::new());
    gqe_cli::functions::register_gqe_functions(&ctx);
    for (table, _) in TABLES {
        gqe_cli::client::register_planning_table(
            &ctx,
            TableReference::bare(table),
            &planning_schema(table, types, manifest),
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
// The rows (`$SP/f22/oracle/gen.py`, seeds 22, 1, 2, 3).

/// query_4's groups: (item, store, S cents, N rows): r rows of q + 1 cents and N - r rows of q
/// cents, (q, r) = divmod(S, N). i01 to i12 are groups whose DuckDB AVG is not the correctly
/// rounded S / (100 N) (DuckDB 1.5.6 confirmed); i13 and i14 are peers (1.00); i02 also sells in
/// another store.
const AVERAGE_GROUPS: [(&str, &str, i128, i128); 16] = [
    ("i01", "s000026", -40409529606, 4271),
    ("i02", "s000026", 14950139031, 4203),
    ("i03", "s000026", -1669338695, 3822),
    ("i04", "s000026", 7839773484, 2409),
    ("i05", "s000026", 28032676509, 2852),
    ("i06", "s000026", 4954861437, 1570),
    ("i07", "s000026", 10024432496, 3647),
    ("i08", "s000026", 2930914648, 457),
    ("i09", "s000026", 25279992576, 3294),
    ("i10", "s000026", 3999044390, 447),
    ("i11", "s000026", 16263007769, 2104),
    ("i12", "s000026", 85774887, 3340),
    ("i13", "s000026", 300, 3),
    ("i14", "s000026", 200, 2),
    ("i15", "s000026", 1, 3),
    ("i02", "s000099", 5, 1),
];

/// (i_item_sk, i_brand, i_category, i_product_name): i09 has no brand, i11 is a book.
fn items() -> Vec<Vec<Value>> {
    (1..=16)
        .map(|n: i32| {
            let category = match (n, n % 3) {
                (11, _) => "Books",
                (_, 0) => "Home",
                (_, 1) => "Electronics",
                _ => "Sports",
            };
            vec![
                s(Some(&format!("i{n:02}"))),
                s((n != 9).then(|| format!("brand{}", n % 4)).as_deref()),
                s(Some(category)),
                s(Some(&format!("product{n:02}"))),
            ]
        })
        .collect()
}

const DATES: [(&str, i32, i32, &str); 5] = [
    ("d1", 2002, 11, "Monday"),
    ("d2", 2002, 11, "Sunday"),
    ("d3", 2001, 11, "Tuesday"),
    ("d4", 2002, 11, "Wednesday"),
    ("d5", 2002, 10, "Monday"),
];

/// A sale: (sold date, item, order or ticket number, quantity, net paid in cents).
type Sale = (
    Option<&'static str>,
    &'static str,
    i32,
    Option<i32>,
    Option<i128>,
);
/// A return: (order or ticket number, item, return quantity, return amount in cents).
type Return = (i32, &'static str, Option<i32>, Option<i128>);

/// WEB_SALES: (sold date, item, order or ticket number, quantity, net paid in cents).
const WEB_SALES: [Sale; 45] = [
    (Some("d3"), "w01", 1, Some(98), Some(1978348)),
    (Some("d1"), "w01", 2, Some(50), Some(35334)),
    (Some("d3"), "w02", 3, Some(41), None),
    (Some("d2"), "w02", 4, Some(68), Some(16247)),
    (Some("d1"), "w03", 5, Some(72), Some(6092)),
    (Some("d4"), "w03", 6, Some(43), Some(13832)),
    (Some("d5"), "w03", 7, Some(37), Some(8377906)),
    (Some("d2"), "w04", 8, Some(52), Some(12030)),
    (Some("d1"), "w05", 9, Some(66), Some(2746402)),
    (Some("d5"), "w05", 10, Some(79), Some(0)),
    (Some("d1"), "w05", 11, Some(70), Some(9199593)),
    (Some("d4"), "w06", 12, Some(35), Some(12573)),
    (Some("d1"), "w06", 13, Some(72), Some(941593)),
    (Some("d1"), "w06", 14, Some(53), Some(5985943)),
    (Some("d3"), "w06", 15, None, Some(18048)),
    (Some("d1"), "w06", 16, Some(87), Some(0)),
    (Some("d1"), "w07", 17, Some(80), Some(0)),
    (Some("d5"), "w07", 18, Some(90), Some(0)),
    (Some("d5"), "w07", 19, Some(27), Some(0)),
    (Some("d5"), "w08", 20, Some(29), Some(0)),
    (Some("d1"), "w08", 21, Some(74), Some(1927)),
    (Some("d1"), "w08", 22, Some(39), Some(6982212)),
    (Some("d3"), "w08", 23, Some(100), Some(8537485)),
    (Some("d3"), "w08", 24, Some(14), Some(9702)),
    (Some("d1"), "w09", 25, Some(42), Some(9451286)),
    (Some("d5"), "w10", 26, Some(99), Some(2141)),
    (Some("d4"), "w10", 27, Some(77), Some(4283077)),
    (Some("d1"), "w10", 28, Some(99), Some(0)),
    (Some("d3"), "w11", 29, Some(49), Some(7331)),
    (Some("d4"), "w12", 30, Some(6), Some(0)),
    (Some("d1"), "w12", 31, Some(76), Some(0)),
    (Some("d1"), "w12", 32, Some(14), Some(6346440)),
    (Some("d5"), "w12", 33, Some(13), Some(0)),
    (Some("d2"), "w13", 34, Some(9), Some(5324242)),
    (Some("d5"), "w13", 35, Some(46), Some(9086579)),
    (Some("d2"), "w13", 36, Some(74), Some(3815580)),
    (Some("d1"), "w13", 37, Some(70), Some(0)),
    (Some("d1"), "w14", 38, Some(3), Some(4879176)),
    (Some("d1"), "w14", 39, Some(86), Some(2509250)),
    (Some("d1"), "w14", 40, Some(93), None),
    (Some("d5"), "w14", 41, Some(27), Some(0)),
    (Some("d5"), "w14", 42, Some(56), Some(14399)),
    (Some("d1"), "w20", 9001, Some(4), Some(1000)),
    (Some("d4"), "w21", 9002, Some(2), Some(300)),
    (Some("d1"), "w21", 9003, Some(6), Some(700)),
];
/// WEB_RETURNS: (order or ticket number, item, return quantity, return amount in cents).
const WEB_RETURNS: [Return; 32] = [
    (1, "w01", Some(26), None),
    (3, "w02", Some(24), Some(496)),
    (4, "w02", Some(28), Some(15601)),
    (9, "w05", Some(60), None),
    (14, "w06", Some(50), Some(3843213)),
    (15, "w06", None, Some(8365)),
    (17, "w07", Some(21), Some(331)),
    (18, "w07", Some(24), Some(129)),
    (19, "w07", Some(23), Some(228)),
    (21, "w08", Some(6), Some(1758)),
    (22, "w08", Some(2), Some(1825280)),
    (23, "w08", None, Some(7263697)),
    (24, "w08", Some(13), Some(4609)),
    (25, "w09", Some(6), Some(9187648)),
    (26, "w10", Some(21), Some(872)),
    (27, "w10", Some(77), Some(4100291)),
    (28, "w10", Some(18), Some(174)),
    (29, "w11", Some(18), Some(936)),
    (30, "w12", Some(6), None),
    (33, "w12", Some(4), Some(163)),
    (34, "w13", Some(9), Some(4554285)),
    (35, "w13", Some(17), None),
    (36, "w13", Some(74), Some(1270074)),
    (37, "w13", Some(51), None),
    (38, "w14", Some(0), Some(2752248)),
    (39, "w14", Some(77), Some(867132)),
    (40, "w14", Some(86), Some(430)),
    (41, "w14", Some(7), Some(32)),
    (42, "w14", Some(21), Some(7959)),
    (9001, "w20", Some(2), Some(500)),
    (9002, "w21", Some(1), Some(150)),
    (9003, "w21", Some(3), Some(350)),
];
/// CATALOG_SALES: (sold date, item, order or ticket number, quantity, net paid in cents).
const CATALOG_SALES: [Sale; 33] = [
    (Some("d1"), "c01", 1, Some(22), Some(8244)),
    (Some("d5"), "c02", 2, Some(66), Some(14577)),
    (Some("d2"), "c02", 3, Some(49), Some(5390)),
    (Some("d3"), "c02", 4, Some(66), Some(3050828)),
    (Some("d4"), "c02", 5, Some(46), Some(7478763)),
    (Some("d5"), "c03", 6, Some(63), Some(16412)),
    (Some("d4"), "c03", 7, Some(59), Some(11495)),
    (Some("d3"), "c03", 8, Some(63), Some(5442)),
    (Some("d3"), "c03", 9, Some(84), Some(10219)),
    (Some("d1"), "c04", 10, Some(14), Some(8949)),
    (Some("d1"), "c05", 11, Some(8), Some(534742)),
    (Some("d1"), "c05", 12, None, Some(354753)),
    (Some("d2"), "c05", 13, Some(32), Some(608493)),
    (Some("d4"), "c06", 14, Some(4), Some(19830)),
    (Some("d1"), "c07", 15, Some(88), Some(1712100)),
    (Some("d1"), "c07", 16, Some(100), Some(0)),
    (Some("d4"), "c07", 17, Some(78), Some(0)),
    (Some("d4"), "c07", 18, None, Some(14857)),
    (Some("d1"), "c08", 19, Some(76), Some(8409)),
    (Some("d2"), "c08", 20, Some(66), Some(0)),
    (Some("d5"), "c08", 21, Some(40), Some(6962)),
    (Some("d1"), "c08", 22, Some(56), Some(19041)),
    (Some("d4"), "c09", 23, None, Some(1989627)),
    (Some("d4"), "c09", 24, Some(88), Some(0)),
    (Some("d5"), "c09", 25, Some(58), Some(0)),
    (Some("d3"), "c09", 26, None, Some(10022)),
    (Some("d5"), "c10", 27, Some(97), Some(0)),
    (Some("d1"), "c10", 28, Some(4), Some(1415)),
    (Some("d4"), "c10", 29, Some(59), Some(6289989)),
    (Some("d2"), "c10", 30, Some(94), Some(8256430)),
    (Some("d3"), "c11", 31, Some(74), Some(5772)),
    (Some("d1"), "c12", 32, Some(50), Some(0)),
    (Some("d1"), "c13", 33, Some(97), Some(0)),
];
/// CATALOG_RETURNS: (order or ticket number, item, return quantity, return amount in cents).
const CATALOG_RETURNS: [Return; 17] = [
    (1, "c01", None, Some(7056)),
    (2, "c02", None, None),
    (3, "c02", Some(11), Some(1119)),
    (8, "c03", Some(39), Some(4130)),
    (9, "c03", Some(79), Some(5594)),
    (10, "c04", Some(1), Some(2236)),
    (11, "c05", Some(0), None),
    (12, "c05", Some(1), Some(1015)),
    (14, "c06", Some(3), Some(5028)),
    (18, "c07", Some(0), Some(3808)),
    (19, "c08", Some(0), Some(6303)),
    (20, "c08", Some(13), Some(266)),
    (22, "c08", Some(33), Some(3073)),
    (26, "c09", Some(1), Some(6117)),
    (27, "c10", Some(42), Some(491)),
    (30, "c10", Some(33), Some(5835271)),
    (31, "c11", Some(8), Some(5581)),
];
/// STORE_SALES_48: (sold date, item, order or ticket number, quantity, net paid in cents).
const STORE_SALES_48: [Sale; 33] = [
    (Some("d3"), "s01", 1, Some(48), Some(0)),
    (Some("d2"), "s01", 2, Some(30), Some(17727)),
    (Some("d2"), "s02", 3, Some(86), Some(0)),
    (Some("d3"), "s02", 4, Some(50), Some(12943)),
    (Some("d2"), "s02", 5, Some(18), Some(0)),
    (Some("d4"), "s02", 6, Some(50), Some(8960763)),
    (Some("d4"), "s02", 7, Some(4), Some(10696)),
    (Some("d1"), "s03", 8, Some(28), Some(9622277)),
    (Some("d4"), "s03", 9, Some(53), Some(337648)),
    (Some("d1"), "s03", 10, None, Some(12380)),
    (Some("d3"), "s03", 11, Some(36), Some(0)),
    (Some("d2"), "s03", 12, Some(34), Some(711955)),
    (Some("d5"), "s04", 13, Some(88), Some(8506499)),
    (Some("d5"), "s04", 14, Some(39), Some(4332429)),
    (Some("d1"), "s04", 15, Some(75), Some(19308)),
    (Some("d3"), "s04", 16, Some(95), Some(1985)),
    (Some("d4"), "s05", 17, Some(24), Some(6193376)),
    (Some("d5"), "s05", 18, Some(40), Some(4519416)),
    (Some("d4"), "s05", 19, Some(29), Some(2840119)),
    (Some("d1"), "s05", 20, Some(58), Some(1112)),
    (Some("d4"), "s05", 21, Some(74), Some(11145)),
    (Some("d2"), "s06", 22, Some(54), Some(0)),
    (Some("d1"), "s06", 23, Some(62), Some(14233)),
    (Some("d5"), "s06", 24, Some(96), Some(9472)),
    (Some("d1"), "s07", 25, None, Some(8594931)),
    (Some("d2"), "s08", 26, Some(22), Some(651)),
    (Some("d3"), "s09", 27, Some(17), Some(0)),
    (Some("d1"), "s10", 28, Some(17), Some(15975)),
    (Some("d2"), "s10", 29, None, Some(17278)),
    (Some("d1"), "s11", 30, None, Some(2823)),
    (Some("d1"), "s12", 31, Some(45), Some(6537008)),
    (Some("d3"), "s12", 32, None, Some(0)),
    (Some("d3"), "s12", 33, Some(7), Some(8324043)),
];
/// STORE_RETURNS: (order or ticket number, item, return quantity, return amount in cents).
const STORE_RETURNS: [Return; 16] = [
    (2, "s01", Some(4), Some(4968)),
    (3, "s02", None, Some(242)),
    (5, "s02", Some(13), Some(437)),
    (8, "s03", Some(20), Some(1485087)),
    (11, "s03", Some(2), Some(497)),
    (12, "s03", Some(24), Some(545336)),
    (15, "s04", Some(42), Some(11553)),
    (16, "s04", Some(80), Some(1213)),
    (17, "s05", Some(24), Some(4775282)),
    (18, "s05", Some(6), Some(2700846)),
    (21, "s05", Some(16), Some(8493)),
    (24, "s06", Some(8), Some(4702)),
    (27, "s09", Some(17), Some(61)),
    (29, "s10", Some(0), Some(4157)),
    (31, "s12", Some(21), Some(1070471)),
    (32, "s12", Some(3), Some(22)),
];
const QUERY_4_ROWS: [&str; 8] = [
    "1|product15|product05",
    "2|product13|product10",
    "2|product14|product10",
    "5|product07|product08",
    "6|product06|product02",
    "7|product04|product04",
    "8|product02|product06",
    "9|product08|product07",
];
/// In the order of ORDER BY 1, 4, 5, 2 (total).
const QUERY_48_ROWS: [&str; 30] = [
    "catalog|c02|0.0|1|1",
    "catalog|c03|0.0|1|1",
    "catalog|c09|0.0|1|1",
    "catalog|c10|0.0|1|1",
    "catalog|c07|0.0|1|6",
    "catalog|c01|0.0|1|10",
    "catalog|c04|0.07142857142857142|7|7",
    "catalog|c05|0.1111111111111111|8|5",
    "catalog|c08|0.25|9|9",
    "catalog|c06|0.75|10|8",
    "store|s02|0.0|1|1",
    "store|s06|0.0|1|1",
    "store|s07|0.0|1|1",
    "store|s10|0.0|1|1",
    "store|s11|0.0|1|1",
    "store|s05|0.21621621621621623|6|8",
    "store|s03|0.24390243902439024|7|6",
    "store|s12|0.4666666666666667|8|7",
    "store|s04|0.56|9|9",
    "web|w01|0.0|1|1",
    "web|w03|0.0|1|1",
    "web|w12|0.0|1|1",
    "web|w08|0.07079646017699115|4|5",
    "web|w09|0.14285714285714285|5|11",
    "web|w06|0.3125|6|9",
    "web|w05|0.4411764705882353|7|1",
    "web|w20|0.5|8|7",
    "web|w21|0.5|8|7",
    "web|w14|0.8651685393258427|10|6",
    "web|w10|1.0|11|10",
];
const AVERAGE_ROWS: [&str; 16] = [
    "i01|-94613.7429313978|1",
    "i02|35570.161862955036|10",
    "i03|-4367.70982469911|2",
    "i04|32543.684034869242|9",
    "i05|98291.29210729312|15",
    "i06|31559.626987261145|8",
    "i07|27486.790501782285|7",
    "i08|64133.79973741794|11",
    "i09|76745.57551912568|12",
    "i10|89464.08031319911|14",
    "i11|77295.6643013308|13",
    "i12|256.8110389221557|6",
    "i13|1.0|4",
    "i14|1.0|4",
    "i15|0.0033333333333333335|3",
    "i16|NULL|16",
];

/// A cell of a test table.
#[derive(Clone)]
enum Value {
    Str(Option<String>),
    Int(Option<i32>),
    Cents(Option<i128>),
}

fn s(v: Option<&str>) -> Value {
    Value::Str(v.map(str::to_string))
}

fn sales(rows: &[Sale]) -> Vec<Vec<Value>> {
    rows.iter()
        .map(|(date, item, number, quantity, paid)| {
            vec![
                s(*date),
                s(Some(item)),
                Value::Int(Some(*number)),
                Value::Int(*quantity),
                Value::Cents(*paid),
            ]
        })
        .collect()
}

fn returns(rows: &[Return]) -> Vec<Vec<Value>> {
    rows.iter()
        .map(|(number, item, quantity, amount)| {
            vec![
                Value::Int(Some(*number)),
                s(Some(item)),
                Value::Int(*quantity),
                Value::Cents(*amount),
            ]
        })
        .collect()
}

/// The rows of `table`.
fn rows(table: &str) -> Vec<Vec<Value>> {
    let int = |v: i32| Value::Int(Some(v));
    match table {
        "store_sales" => {
            let mut rows = vec![];
            for (item, store, sum, count) in AVERAGE_GROUPS {
                let (q, r) = (sum.div_euclid(count), sum.rem_euclid(count));
                for i in 0..count {
                    let cents = if i < r { q + 1 } else { q };
                    rows.push(vec![
                        s(None),
                        s(Some(item)),
                        s(Some(store)),
                        Value::Int(None),
                        Value::Int(None),
                        Value::Cents(None),
                        Value::Cents(Some(cents)),
                    ]);
                }
            }
            // i16: NULL profits only (its AVG is NULL).
            for _ in 0..2 {
                rows.push(vec![
                    s(None),
                    s(Some("i16")),
                    s(Some("s000026")),
                    Value::Int(None),
                    Value::Int(None),
                    Value::Cents(None),
                    Value::Cents(None),
                ]);
            }
            for (date, item, ticket, quantity, paid) in STORE_SALES_48 {
                rows.push(vec![
                    s(date),
                    s(Some(item)),
                    s(Some("s000001")),
                    int(ticket),
                    Value::Int(quantity),
                    Value::Cents(paid),
                    Value::Cents(None),
                ]);
            }
            rows
        }
        "store_returns" => returns(&STORE_RETURNS),
        "web_sales" => sales(&WEB_SALES),
        "web_returns" => returns(&WEB_RETURNS),
        "catalog_sales" => sales(&CATALOG_SALES),
        "catalog_returns" => returns(&CATALOG_RETURNS),
        "date_dim" => DATES
            .iter()
            .map(|(d, y, m, name)| vec![s(Some(d)), int(*y), int(*m), s(Some(name))])
            .collect(),
        "item" => items(),
        "odd" => vec![],
        _ => BIG
            .iter()
            .map(|(k, n, v)| vec![int(*k), Value::Int(*n), Value::Cents(*v)])
            .collect(),
    }
}

/// `big`: (k, n, v in cents). Per k the SUM of n or v reaches, or stays just below, 10^11:
/// DuckDB's CAST to DECIMAL(15,4) fails at |value| >= 10^11.
const BIG: [(i32, Option<i32>, Option<i128>); 105] = big();

const fn big() -> [(i32, Option<i32>, Option<i128>); 105] {
    let mut rows = [(0, None, None); 105];
    let mut i = 0;
    while i < 50 {
        // k = 1: 49 * 2000000000 + 1999999999 = 10^11 - 1; k = 2: 50 * 2000000000 = 10^11.
        rows[i] = (
            1,
            Some(if i == 49 {
                1_999_999_999
            } else {
                2_000_000_000
            }),
            None,
        );
        rows[50 + i] = (2, Some(2_000_000_000), None);
        i += 1;
    }
    rows[100] = (3, None, Some(9_999_999_999_999)); // 99999999999.99
    rows[101] = (4, None, Some(5_000_000_000_000)); // 2 * 50000000000.00 = 10^11
    rows[102] = (4, None, Some(5_000_000_000_000));
    rows[103] = (5, Some(7), Some(1));
    rows[104] = (5, Some(3), Some(-2));
    rows
}

/// A context over the rows: server types with the manifest.
fn data_context() -> SessionContext {
    let ctx = SessionContext::new_with_config(SessionConfig::new());
    gqe_cli::functions::register_gqe_functions(&ctx);
    for (table, _) in TABLES {
        let schema = planning_schema(table, Types::Server, true);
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
                    // `odd` has no rows.
                    DataType::Int16 => Arc::new(Int16Array::from(Vec::<Option<i16>>::new())),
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

/// The rows of the plan GQE would receive for `sql`, executed by DataFusion: `|`-joined, NULL for
/// SQL NULL, in the returned order. The plan must call `function` (the lowering).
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

/// `rows` sorted (a query without a total ORDER BY).
fn sorted(mut rows: Vec<String>) -> Vec<String> {
    rows.sort();
    rows
}

/// `rows` with each run of peers (equal first values, ORDER BY the first column) sorted: the
/// order of the runs is the returned one.
fn peers_sorted(rows: Vec<String>) -> Vec<String> {
    let mut out: Vec<String> = vec![];
    let mut run: Vec<String> = vec![];
    for row in rows {
        let first = |r: &String| r.split('|').next().unwrap_or("").to_string();
        if run.last().is_some_and(|last| first(last) != first(&row)) {
            run.sort();
            out.append(&mut run);
        }
        run.push(row);
    }
    run.sort();
    out.append(&mut run);
    out
}

// ------------------------------------------------------------------------------------------------
// The queries.

/// Prod-DS query_4, as benchmarked.
const QUERY_4: &str = "SELECT asceding.rnk, i1.i_product_name AS best_performing, i2.i_product_name AS \
     worst_performing FROM (SELECT * FROM (SELECT item_sk, rank() OVER (ORDER BY rank_col \
     ASC) AS rnk FROM (SELECT ss_item_sk AS item_sk, avg(ss_net_profit) AS rank_col FROM \
     store_sales AS ss1 WHERE ss_store_sk = 's000026' GROUP BY ss_item_sk HAVING \
     avg(ss_net_profit) > 0) AS V1) AS V11 WHERE rnk < 11) AS asceding, (SELECT * FROM \
     (SELECT item_sk, rank() OVER (ORDER BY rank_col DESC) AS rnk FROM (SELECT ss_item_sk AS \
     item_sk, avg(ss_net_profit) AS rank_col FROM store_sales AS ss1 WHERE ss_store_sk = \
     's000026' GROUP BY ss_item_sk HAVING avg(ss_net_profit) > 0) AS V2) AS V21 WHERE rnk < \
     11) AS descending, item AS i1, item AS i2 WHERE asceding.rnk = descending.rnk AND \
     i1.i_item_sk = asceding.item_sk AND i2.i_item_sk = descending.item_sk AND i1.i_category \
     IN ('Home', 'Electronics', 'Sports') AND i2.i_category IN ('Home', 'Electronics', \
     'Sports') AND i1.i_brand IS NOT NULL AND i2.i_brand IS NOT NULL GROUP BY asceding.rnk, \
     i1.i_product_name, i2.i_product_name ORDER BY asceding.rnk";

/// query_4's ranked averages themselves (without the HAVING): the values must be DuckDB's bits.
const AVERAGES: &str = "SELECT item_sk, rank_col, rnk FROM (SELECT item_sk, rank() OVER (ORDER BY \
                        rank_col ASC) AS rnk, rank_col FROM (SELECT ss_item_sk AS item_sk, \
                        avg(ss_net_profit) AS rank_col FROM store_sales AS ss1 WHERE ss_store_sk \
                        = 's000026' GROUP BY ss_item_sk) AS V1) AS V11";

/// Prod-DS query_48, as benchmarked.
const QUERY_48: &str = "SELECT channel, item, return_ratio, return_rank, currency_rank FROM (SELECT 'web' AS \
     channel, web.item, web.return_ratio, web.return_rank, web.currency_rank FROM (SELECT \
     item, return_ratio, currency_ratio, RANK() OVER (ORDER BY return_ratio) AS return_rank, \
     RANK() OVER (ORDER BY currency_ratio) AS currency_rank FROM (SELECT ws.ws_item_sk AS \
     item, (CAST(CAST(SUM(COALESCE(wr.wr_return_quantity, 0)) AS DECIMAL(15,4)) AS DOUBLE) / \
     CAST(CAST(SUM(COALESCE(ws.ws_quantity, 1)) AS DECIMAL(15,4)) AS DOUBLE)) AS \
     return_ratio, (CAST(CAST(SUM(COALESCE(wr.wr_return_amt, 0)) AS DECIMAL(15,4)) AS DOUBLE) \
     / CAST(CAST(SUM(COALESCE(ws.ws_net_paid, 1)) AS DECIMAL(15,4)) AS DOUBLE)) AS \
     currency_ratio FROM web_sales AS ws LEFT OUTER JOIN web_returns AS wr ON \
     (ws.ws_order_number = wr.wr_order_number AND ws.ws_item_sk = wr.wr_item_sk), date_dim \
     WHERE ws.ws_net_paid > 0 AND ws_sold_date_sk = d_date_sk AND d_day_name IN ('Monday', \
     'Tuesday', 'Wednesday') AND d_year = 2002 AND d_moy = 11 GROUP BY ws.ws_item_sk) AS \
     in_web) AS web WHERE (web.return_rank <= 10 OR web.currency_rank <= 10) UNION SELECT \
     'catalog' AS channel, catalog.item, catalog.return_ratio, catalog.return_rank, \
     catalog.currency_rank FROM (SELECT item, return_ratio, currency_ratio, RANK() OVER \
     (ORDER BY return_ratio) AS return_rank, RANK() OVER (ORDER BY currency_ratio) AS \
     currency_rank FROM (SELECT cs.cs_item_sk AS item, \
     (CAST(CAST(SUM(COALESCE(cr.cr_return_quantity, 0)) AS DECIMAL(15,4)) AS DOUBLE) / \
     CAST(CAST(SUM(COALESCE(cs.cs_quantity, 1)) AS DECIMAL(15,4)) AS DOUBLE)) AS \
     return_ratio, (CAST(CAST(SUM(COALESCE(cr.cr_return_amount, 0)) AS DECIMAL(15,4)) AS \
     DOUBLE) / CAST(CAST(SUM(COALESCE(cs.cs_net_paid, 1)) AS DECIMAL(15,4)) AS DOUBLE)) AS \
     currency_ratio FROM catalog_sales AS cs LEFT OUTER JOIN catalog_returns AS cr ON \
     (cs.cs_order_number = cr.cr_order_number AND cs.cs_item_sk = cr.cr_item_sk), date_dim \
     WHERE cs.cs_net_paid > 0 AND cs_sold_date_sk = d_date_sk AND d_day_name IN ('Monday', \
     'Tuesday', 'Wednesday') AND d_year = 2002 AND d_moy = 11 GROUP BY cs.cs_item_sk) AS \
     in_cat) AS catalog WHERE (catalog.return_rank <= 10 OR catalog.currency_rank <= 10) \
     UNION SELECT 'store' AS channel, store.item, store.return_ratio, store.return_rank, \
     store.currency_rank FROM (SELECT item, return_ratio, currency_ratio, RANK() OVER (ORDER \
     BY return_ratio) AS return_rank, RANK() OVER (ORDER BY currency_ratio) AS currency_rank \
     FROM (SELECT sts.ss_item_sk AS item, (CAST(CAST(SUM(COALESCE(sr.sr_return_quantity, 0)) \
     AS DECIMAL(15,4)) AS DOUBLE) / CAST(CAST(SUM(COALESCE(sts.ss_quantity, 1)) AS \
     DECIMAL(15,4)) AS DOUBLE)) AS return_ratio, (CAST(CAST(SUM(COALESCE(sr.sr_return_amt, \
     0)) AS DECIMAL(15,4)) AS DOUBLE) / CAST(CAST(SUM(COALESCE(sts.ss_net_paid, 1)) AS \
     DECIMAL(15,4)) AS DOUBLE)) AS currency_ratio FROM store_sales AS sts LEFT OUTER JOIN \
     store_returns AS sr ON (sts.ss_ticket_number = sr.sr_ticket_number AND sts.ss_item_sk = \
     sr.sr_item_sk), date_dim WHERE sts.ss_net_paid > 0 AND ss_sold_date_sk = d_date_sk AND \
     d_day_name IN ('Monday', 'Tuesday', 'Wednesday') AND d_year = 2002 AND d_moy = 11 GROUP \
     BY sts.ss_item_sk) AS in_store) AS store WHERE (store.return_rank <= 10 OR \
     store.currency_rank <= 10)) ORDER BY 1, 4, 5, 2";

/// The admitted queries and DuckDB 1.5.6's rows.
#[test]
fn query_4_and_query_48_rank_as_duckdb() {
    let ctx = data_context();
    // query_4 orders by the rank only (its peers in any order), the averages not at all, query_48
    // totally (the returned sequence itself).
    let order: [(&str, &str, &str, &[&str], fn(Vec<String>) -> Vec<String>); 3] = [
        (
            "query_4",
            QUERY_4,
            "gqe_decimal_avg",
            &QUERY_4_ROWS[..],
            peers_sorted,
        ),
        (
            "averages",
            AVERAGES,
            "gqe_decimal_avg",
            &AVERAGE_ROWS[..],
            sorted,
        ),
        (
            "query_48",
            QUERY_48,
            "gqe_decimal_range",
            &QUERY_48_ROWS[..],
            |rows| rows,
        ),
    ];
    for (name, sql, function, expected, ordered) in order {
        let rows = execute(&ctx, sql, function).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(ordered(rows), expected, "{name}");
    }
}

/// Codex F28a r2: query_4 with each `ss_item_sk` as `COALESCE(ss_item_sk, 'unknown')` (a
/// computed VARCHAR grouping key outside grouping sets) plans as on the base and ranks as DuckDB
/// (the packaged rows have no NULL item, so the rows are query_4's).
#[test]
fn query_4_with_a_coalesced_key_ranks_as_duckdb() {
    let ctx = data_context();
    let sql = QUERY_4.replace("ss_item_sk", "COALESCE(ss_item_sk, 'unknown')");
    assert_ne!(sql, QUERY_4);
    let rows = execute(&ctx, &sql, "gqe_decimal_avg").unwrap_or_else(|e| panic!("{sql}: {e}"));
    assert_eq!(peers_sorted(rows), QUERY_4_ROWS);
}

/// Codex F31 r2 major 3: query_4 with its first `rnk < 11` written `rnk < 10 + 1` plans and ranks
/// as the original (an integer RANK compared with a folded sum of integers; the RANK orders by an
/// AVG but is not one).
#[test]
fn query_4_with_a_computed_rank_limit_ranks_as_duckdb() {
    let ctx = data_context();
    let sql = QUERY_4.replacen("rnk < 11", "rnk < 10 + 1", 1);
    assert_ne!(sql, QUERY_4);
    let rows = execute(&ctx, &sql, "gqe_decimal_avg").unwrap_or_else(|e| panic!("{sql}: {e}"));
    assert_eq!(peers_sorted(rows), QUERY_4_ROWS);
}

/// The cast chain alone, over an INTEGER and over a DECIMAL(15,2) sum: the values below 10^11
/// are exact, those at 10^11 fail loudly as DuckDB's CAST does.
#[test]
fn decimal_casts_check_their_precision() {
    let ctx = data_context();
    let ranked = |column: &str, keys: &str| {
        format!(
            "SELECT k, x, RANK() OVER (ORDER BY x) AS r FROM (SELECT k, CAST(CAST(SUM({column}) \
             AS DECIMAL(15,4)) AS DOUBLE) AS x FROM big WHERE k IN ({keys}) GROUP BY k) t"
        )
    };
    assert_eq!(
        sorted(execute(&ctx, &ranked("n", "1, 5"), "gqe_decimal_range").unwrap()),
        ["1|99999999999.0|2", "5|10.0|1"]
    );
    assert_eq!(
        sorted(execute(&ctx, &ranked("v", "3, 5"), "gqe_decimal_range").unwrap()),
        ["3|99999999999.99|2", "5|-0.01|1"]
    );
    for (column, keys) in [("n", "2, 5"), ("v", "4, 5")] {
        let error = execute(&ctx, &ranked(column, keys), "gqe_decimal_range")
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("outside the precision of a DECIMAL cast"),
            "{column}: {error}"
        );
    }
}

/// `SELECT item_sk, rank() OVER (ORDER BY a) AS r FROM (SELECT ss_item_sk AS item_sk, <value> AS
/// a FROM store_sales GROUP BY ss_item_sk) v`.
fn ranked_by(value: &str) -> String {
    format!(
        "SELECT item_sk, rank() OVER (ORDER BY a) AS r FROM (SELECT ss_item_sk AS item_sk, {value} \
         AS a FROM store_sales GROUP BY ss_item_sk) v"
    )
}

/// `CAST(CAST(SUM(<argument>) AS DECIMAL(15,4)) AS DOUBLE)`.
fn cast_sum(argument: &str) -> String {
    format!("CAST(CAST(SUM({argument}) AS DECIMAL(15,4)) AS DOUBLE)")
}

/// DOUBLE ranking keys outside F22a's lineage (server types, manifest), each with the refusal of
/// the base (fd94d19), which F22a keeps byte for byte. (A bare DECIMAL SUM and query_21's quotient
/// of DOUBLE casts of SUMs, F22b here, are F28a's: tests/grouping_rank.rs.)
fn refused_keys() -> Vec<(&'static str, String)> {
    vec![
        (
            "row-level DOUBLE quotient",
            "SELECT ws_item_sk, rank() OVER (ORDER BY CAST(ws_net_paid AS DOUBLE) / \
             CAST(ws_quantity AS DOUBLE)) AS r FROM web_sales"
                .to_string(),
        ),
        (
            "AVG of a DOUBLE cast",
            ranked_by("avg(CAST(ss_net_profit AS DOUBLE))"),
        ),
        ("AVG of an INTEGER", ranked_by("avg(ss_quantity)")),
        (
            "ROW_NUMBER over an AVG",
            "SELECT item_sk, row_number() OVER (ORDER BY a) AS r FROM (SELECT ss_item_sk AS \
             item_sk, avg(ss_net_profit) AS a FROM store_sales GROUP BY ss_item_sk) v"
                .to_string(),
        ),
        (
            "RANK partitioned by an AVG",
            "SELECT item_sk, rank() OVER (PARTITION BY a ORDER BY item_sk) AS r FROM (SELECT \
             ss_item_sk AS item_sk, avg(ss_net_profit) AS a FROM store_sales GROUP BY ss_item_sk) v"
                .to_string(),
        ),
        (
            "a cast through DECIMAL(18,4)",
            ranked_by("CAST(CAST(SUM(ss_quantity) AS DECIMAL(18,4)) AS DOUBLE)"),
        ),
        (
            "a cast to scale 1",
            ranked_by("CAST(CAST(SUM(ss_net_paid) AS DECIMAL(15,1)) AS DOUBLE)"),
        ),
        (
            "a DOUBLE COALESCE default",
            ranked_by(&cast_sum("COALESCE(ss_net_paid, 0.5)")),
        ),
        (
            "a column COALESCE default",
            ranked_by(&cast_sum("COALESCE(ss_net_paid, ss_net_profit)")),
        ),
        (
            "a quotient of an AVG and a cast SUM",
            ranked_by(&format!("avg(ss_net_paid) / {}", cast_sum("ss_net_paid"))),
        ),
        (
            "an AVG of a difference",
            ranked_by("avg(ss_net_paid - ss_net_profit)"),
        ),
        ("AVG DISTINCT", ranked_by("avg(DISTINCT ss_net_profit)")),
        ("an AVG times 2", ranked_by("avg(ss_net_profit) * 2")),
        (
            "a sum of products",
            ranked_by(&cast_sum("ss_net_paid * ss_quantity")),
        ),
        (
            "a DECIMAL(38,0) COALESCE default (Codex r1 A1)",
            ranked_by(&cast_sum("COALESCE(ss_net_paid, CAST(0 AS DECIMAL(38,0)))")),
        ),
        (
            "a DECIMAL(36,0) CASE default",
            ranked_by(&cast_sum(
                "CASE WHEN ss_net_paid IS NOT NULL THEN ss_net_paid ELSE CAST(0 AS DECIMAL(36,0)) \
                 END",
            )),
        ),
        (
            "a BIGINT default",
            ranked_by(&cast_sum("COALESCE(ss_quantity, CAST(0 AS BIGINT))")),
        ),
        (
            "a default beyond INTEGER",
            ranked_by(&cast_sum("COALESCE(ss_quantity, 3000000000)")),
        ),
        (
            "a SUM of a widened DECIMAL",
            ranked_by(&cast_sum("CAST(ss_net_paid AS DECIMAL(18,2))")),
        ),
        (
            "a SUM of a widened INTEGER",
            ranked_by(&cast_sum("CAST(ss_quantity AS BIGINT)")),
        ),
        (
            "an AVG of a widened DECIMAL (Codex r1 A3)",
            ranked_by("avg(CAST(ss_net_profit AS DECIMAL(38,25)))"),
        ),
        (
            "an AVG of a widened DECIMAL through an alias",
            "SELECT item_sk, rank() OVER (ORDER BY a) AS r FROM (SELECT item_sk, avg(p) AS a FROM \
             (SELECT ss_item_sk AS item_sk, CAST(ss_net_profit AS DECIMAL(38,25)) AS p FROM \
             store_sales) c GROUP BY item_sk) v"
                .to_string(),
        ),
        (
            "HAVING over an AVG rounded to DECIMAL(15,6) (Codex r1 A2)",
            "SELECT item_sk, rank() OVER (ORDER BY a) AS r FROM (SELECT ss_item_sk AS item_sk, \
             avg(ss_net_profit) AS a FROM store_sales GROUP BY ss_item_sk HAVING \
             CAST(CAST(avg(ss_net_profit) AS DECIMAL(15,6)) AS DOUBLE) > 12.093333) v"
                .to_string(),
        ),
        (
            "HAVING over an AVG cast to DOUBLE",
            "SELECT item_sk, rank() OVER (ORDER BY a) AS r FROM (SELECT ss_item_sk AS item_sk, \
             avg(ss_net_profit) AS a FROM store_sales GROUP BY ss_item_sk HAVING \
             CAST(avg(ss_net_profit) AS DOUBLE) > 0) v"
                .to_string(),
        ),
        (
            "an INTEGER source declared SMALLINT (Codex r1 B)",
            "SELECT k, rank() OVER (ORDER BY x) AS r FROM (SELECT k, CAST(CAST(SUM(q) AS \
             DECIMAL(15,4)) AS DOUBLE) AS x FROM odd GROUP BY k) t"
                .to_string(),
        ),
        (
            "HAVING against another aggregate",
            "SELECT item_sk, rank() OVER (ORDER BY a) AS r FROM (SELECT ss_item_sk AS item_sk, \
             avg(ss_net_profit) AS a FROM store_sales GROUP BY ss_item_sk HAVING \
             avg(ss_net_profit) > min(ss_net_paid)) v"
                .to_string(),
        ),
    ]
}

/// The refusal of each [`refused_keys`] case, and of query_4 and query_48 with the physical types
/// or without the manifest, on the base (fd94d19): F22a must keep them byte for byte.
const BASE_REFUSALS: [(&str, &str); 30] = [
    (
        "row-level DOUBLE quotient",
        "Error during planning: GQE supports ordered windows only as RANK or ROW_NUMBER over integer, DATE, TIMESTAMP or VARCHAR keys, or LAG(x) of a DOUBLE column or the midpoint c1 / 2 + c2 / 2 of two, ordered by keys and DOUBLE columns, without PARTITION BY: the key (CAST(web_sales.ws_net_paid AS Float64) / CAST(web_sales.ws_quantity AS Float64)), not an integer, DATE, TIMESTAMP or VARCHAR value without a stored DECIMAL in rank() OVER (PARTITION BY )",
    ),
    (
        "AVG of a DOUBLE cast",
        "Error during planning: GQE supports ordered windows only as RANK or ROW_NUMBER over integer, DATE, TIMESTAMP or VARCHAR keys, or LAG(x) of a DOUBLE column or the midpoint c1 / 2 + c2 / 2 of two, ordered by keys and DOUBLE columns, without PARTITION BY: avg(CAST(store_sales.ss_net_profit AS Float64)), an average of a value that is not a stored DECIMAL in rank() OVER (PARTITION BY )",
    ),
    (
        "AVG of an INTEGER",
        "Error during planning: GQE supports ordered windows only as RANK or ROW_NUMBER over integer, DATE, TIMESTAMP or VARCHAR keys, or LAG(x) of a DOUBLE column or the midpoint c1 / 2 + c2 / 2 of two, ordered by keys and DOUBLE columns, without PARTITION BY: avg(store_sales.ss_quantity), an average of a value that is not a stored DECIMAL in rank() OVER (PARTITION BY )",
    ),
    (
        "ROW_NUMBER over an AVG",
        "Error during planning: GQE supports ordered windows only as RANK or ROW_NUMBER over integer, DATE, TIMESTAMP or VARCHAR keys, or LAG(x) of a DOUBLE column or the midpoint c1 / 2 + c2 / 2 of two, ordered by keys and DOUBLE columns, without PARTITION BY: the key v.a, not an integer, DATE, TIMESTAMP or VARCHAR value without a stored DECIMAL in row_number() OVER (PARTITION BY )",
    ),
    (
        "RANK partitioned by an AVG",
        "Error during planning: GQE supports ordered windows only as RANK or ROW_NUMBER over integer, DATE, TIMESTAMP or VARCHAR keys, or LAG(x) of a DOUBLE column or the midpoint c1 / 2 + c2 / 2 of two, ordered by keys and DOUBLE columns, without PARTITION BY: the key v.a, not an integer, DATE, TIMESTAMP or VARCHAR value without a stored DECIMAL in rank() OVER (PARTITION BY v.a)",
    ),
    (
        "a cast through DECIMAL(18,4)",
        "Error during planning: GQE supports ordered windows only as RANK or ROW_NUMBER over integer, DATE, TIMESTAMP or VARCHAR keys, or LAG(x) of a DOUBLE column or the midpoint c1 / 2 + c2 / 2 of two, ordered by keys and DOUBLE columns, without PARTITION BY: CAST(sum(store_sales.ss_quantity) AS Decimal128(18, 4)), outside the verified grammar in rank() OVER (PARTITION BY )",
    ),
    (
        "a cast to scale 1",
        "gqe_reject_unsupported_modifiers_written\ncaused by\nError during planning: GQE does not support a cast from Decimal128(25, 2) to Decimal128(15, 1): GQE neither rounds to the scale of the DECIMAL nor checks its precision",
    ),
    (
        "a DOUBLE COALESCE default",
        "gqe_reject_unsupported_modifiers_written\ncaused by\nError during planning: GQE does not support a cast from Decimal128(38, 15) to Decimal128(15, 4): GQE neither rounds to the scale of the DECIMAL nor checks its precision",
    ),
    (
        "a column COALESCE default",
        "Error during planning: GQE supports ordered windows only as RANK or ROW_NUMBER over integer, DATE, TIMESTAMP or VARCHAR keys, or LAG(x) of a DOUBLE column or the midpoint c1 / 2 + c2 / 2 of two, ordered by keys and DOUBLE columns, without PARTITION BY: CAST(sum(coalesce(store_sales.ss_net_paid,store_sales.ss_net_profit)) AS Decimal128(15, 4)), outside the verified grammar in rank() OVER (PARTITION BY )",
    ),
    (
        "a quotient of an AVG and a cast SUM",
        "Error during planning: GQE supports ordered windows only as RANK or ROW_NUMBER over integer, DATE, TIMESTAMP or VARCHAR keys, or LAG(x) of a DOUBLE column or the midpoint c1 / 2 + c2 / 2 of two, ordered by keys and DOUBLE columns, without PARTITION BY: CAST(sum(store_sales.ss_net_paid) AS Decimal128(15, 4)), outside the verified grammar in rank() OVER (PARTITION BY )",
    ),
    (
        "an AVG of a difference",
        "Error during planning: GQE supports ordered windows only as RANK or ROW_NUMBER over integer, DATE, TIMESTAMP or VARCHAR keys, or LAG(x) of a DOUBLE column or the midpoint c1 / 2 + c2 / 2 of two, ordered by keys and DOUBLE columns, without PARTITION BY: the operation (store_sales.ss_net_paid - store_sales.ss_net_profit), not + or - of integers or of DOUBLE values or / of DOUBLE values in rank() OVER (PARTITION BY )",
    ),
    (
        "AVG DISTINCT",
        "Error during planning: GQE supports ordered windows only as RANK or ROW_NUMBER over integer, DATE, TIMESTAMP or VARCHAR keys, or LAG(x) of a DOUBLE column or the midpoint c1 / 2 + c2 / 2 of two, ordered by keys and DOUBLE columns, without PARTITION BY: the aggregate avg(store_sales.ss_net_profit) with DISTINCT, FILTER, ORDER BY or a null treatment in rank() OVER (PARTITION BY )",
    ),
    (
        "an AVG times 2",
        "Error during planning: GQE supports ordered windows only as RANK or ROW_NUMBER over integer, DATE, TIMESTAMP or VARCHAR keys, or LAG(x) of a DOUBLE column or the midpoint c1 / 2 + c2 / 2 of two, ordered by keys and DOUBLE columns, without PARTITION BY: 2, outside the verified grammar in rank() OVER (PARTITION BY )",
    ),
    (
        "a sum of products",
        "Error during planning: GQE supports ordered windows only as RANK or ROW_NUMBER over integer, DATE, TIMESTAMP or VARCHAR keys, or LAG(x) of a DOUBLE column or the midpoint c1 / 2 + c2 / 2 of two, ordered by keys and DOUBLE columns, without PARTITION BY: CAST(sum(store_sales.ss_net_paid * store_sales.ss_quantity) AS Decimal128(15, 4)), outside the verified grammar in rank() OVER (PARTITION BY )",
    ),
    (
        "HAVING against another aggregate",
        "Error during planning: GQE supports ordered windows only as RANK or ROW_NUMBER over integer, DATE, TIMESTAMP or VARCHAR keys, or LAG(x) of a DOUBLE column or the midpoint c1 / 2 + c2 / 2 of two, ordered by keys and DOUBLE columns, without PARTITION BY: the key v.a, not an integer, DATE, TIMESTAMP or VARCHAR value without a stored DECIMAL in rank() OVER (PARTITION BY )",
    ),
    (
        "a DECIMAL(38,0) COALESCE default (Codex r1 A1)",
        "Error during planning: GQE supports ordered windows only as RANK or ROW_NUMBER over integer, DATE, TIMESTAMP or VARCHAR keys, or LAG(x) of a DOUBLE column or the midpoint c1 / 2 + c2 / 2 of two, ordered by keys and DOUBLE columns, without PARTITION BY: CAST(sum(coalesce(store_sales.ss_net_paid,Int64(0))) AS Decimal128(15, 4)), outside the verified grammar in rank() OVER (PARTITION BY )",
    ),
    (
        "a DECIMAL(36,0) CASE default",
        "Error during planning: GQE supports ordered windows only as RANK or ROW_NUMBER over integer, DATE, TIMESTAMP or VARCHAR keys, or LAG(x) of a DOUBLE column or the midpoint c1 / 2 + c2 / 2 of two, ordered by keys and DOUBLE columns, without PARTITION BY: CAST(sum(CASE WHEN store_sales.ss_net_paid IS NOT NULL THEN store_sales.ss_net_paid ELSE Int64(0) END) AS Decimal128(15, 4)), outside the verified grammar in rank() OVER (PARTITION BY )",
    ),
    (
        "a BIGINT default",
        "Error during planning: GQE supports ordered windows only as RANK or ROW_NUMBER over integer, DATE, TIMESTAMP or VARCHAR keys, or LAG(x) of a DOUBLE column or the midpoint c1 / 2 + c2 / 2 of two, ordered by keys and DOUBLE columns, without PARTITION BY: CAST(sum(coalesce(store_sales.ss_quantity,Int64(0))) AS Decimal128(15, 4)), outside the verified grammar in rank() OVER (PARTITION BY )",
    ),
    (
        "a default beyond INTEGER",
        "Error during planning: GQE supports ordered windows only as RANK or ROW_NUMBER over integer, DATE, TIMESTAMP or VARCHAR keys, or LAG(x) of a DOUBLE column or the midpoint c1 / 2 + c2 / 2 of two, ordered by keys and DOUBLE columns, without PARTITION BY: CAST(sum(coalesce(store_sales.ss_quantity,Int64(3000000000))) AS Decimal128(15, 4)), outside the verified grammar in rank() OVER (PARTITION BY )",
    ),
    (
        "a SUM of a widened DECIMAL",
        "Error during planning: GQE supports ordered windows only as RANK or ROW_NUMBER over integer, DATE, TIMESTAMP or VARCHAR keys, or LAG(x) of a DOUBLE column or the midpoint c1 / 2 + c2 / 2 of two, ordered by keys and DOUBLE columns, without PARTITION BY: CAST(sum(store_sales.ss_net_paid) AS Decimal128(15, 4)), outside the verified grammar in rank() OVER (PARTITION BY )",
    ),
    (
        "a SUM of a widened INTEGER",
        "Error during planning: GQE supports ordered windows only as RANK or ROW_NUMBER over integer, DATE, TIMESTAMP or VARCHAR keys, or LAG(x) of a DOUBLE column or the midpoint c1 / 2 + c2 / 2 of two, ordered by keys and DOUBLE columns, without PARTITION BY: CAST(sum(store_sales.ss_quantity) AS Decimal128(15, 4)), outside the verified grammar in rank() OVER (PARTITION BY )",
    ),
    (
        "an AVG of a widened DECIMAL (Codex r1 A3)",
        "Error during planning: GQE supports ordered windows only as RANK or ROW_NUMBER over integer, DATE, TIMESTAMP or VARCHAR keys, or LAG(x) of a DOUBLE column or the midpoint c1 / 2 + c2 / 2 of two, ordered by keys and DOUBLE columns, without PARTITION BY: CAST(store_sales.ss_net_profit AS Decimal128(38, 25)), outside the verified grammar in rank() OVER (PARTITION BY )",
    ),
    (
        "an AVG of a widened DECIMAL through an alias",
        "Error during planning: GQE supports ordered windows only as RANK or ROW_NUMBER over integer, DATE, TIMESTAMP or VARCHAR keys, or LAG(x) of a DOUBLE column or the midpoint c1 / 2 + c2 / 2 of two, ordered by keys and DOUBLE columns, without PARTITION BY: CAST(store_sales.ss_net_profit AS Decimal128(38, 25)), outside the verified grammar in rank() OVER (PARTITION BY )",
    ),
    (
        "HAVING over an AVG rounded to DECIMAL(15,6) (Codex r1 A2)",
        "Error during planning: GQE supports ordered windows only as RANK or ROW_NUMBER over integer, DATE, TIMESTAMP or VARCHAR keys, or LAG(x) of a DOUBLE column or the midpoint c1 / 2 + c2 / 2 of two, ordered by keys and DOUBLE columns, without PARTITION BY: the key v.a, not an integer, DATE, TIMESTAMP or VARCHAR value without a stored DECIMAL in rank() OVER (PARTITION BY )",
    ),
    (
        "HAVING over an AVG cast to DOUBLE",
        "Error during planning: GQE supports ordered windows only as RANK or ROW_NUMBER over integer, DATE, TIMESTAMP or VARCHAR keys, or LAG(x) of a DOUBLE column or the midpoint c1 / 2 + c2 / 2 of two, ordered by keys and DOUBLE columns, without PARTITION BY: the key v.a, not an integer, DATE, TIMESTAMP or VARCHAR value without a stored DECIMAL in rank() OVER (PARTITION BY )",
    ),
    (
        "an INTEGER source declared SMALLINT (Codex r1 B)",
        "Error during planning: GQE supports ordered windows only as RANK or ROW_NUMBER over integer, DATE, TIMESTAMP or VARCHAR keys, or LAG(x) of a DOUBLE column or the midpoint c1 / 2 + c2 / 2 of two, ordered by keys and DOUBLE columns, without PARTITION BY: CAST(sum(odd.q) AS Decimal128(15, 4)), outside the verified grammar in rank() OVER (PARTITION BY )",
    ),
    (
        "query_4, Physical types, manifest true",
        "Error during planning: GQE supports ordered windows only as RANK or ROW_NUMBER over integer, DATE, TIMESTAMP or VARCHAR keys, or LAG(x) of a DOUBLE column or the midpoint c1 / 2 + c2 / 2 of two, ordered by keys and DOUBLE columns, without PARTITION BY: the key v1.rank_col, not an integer, DATE, TIMESTAMP or VARCHAR value without a stored DECIMAL in rank() OVER (PARTITION BY )",
    ),
    (
        "query_48, Physical types, manifest true",
        "gqe_reject_unsupported_modifiers_written\ncaused by\nError during planning: GQE does not support a cast from Float64 to Decimal128(15, 4): GQE neither rounds to the scale of the DECIMAL nor checks its precision",
    ),
    (
        "query_4, Server types, manifest false",
        "Error during planning: GQE verifies new shapes only over load-manifest tables: the column ss_sold_date_sk of store_sales without a source type in the load manifest",
    ),
    (
        "query_48, Server types, manifest false",
        "Optimizer rule 'gqe_reject_unsupported_modifiers' failed\ncaused by\nError during planning: GQE does not support a grouping key over a cast from Int64 to Decimal128(15, 4), which can merge values, whose values GQE can represent in another domain: return_ratio",
    ),
];

/// Every DOUBLE ranking key outside the lineage, and the two queries where F22a does not apply
/// (physical types, no manifest), fail with the base's refusal, unchanged.
#[test]
fn other_double_ranking_keys_keep_the_base_refusal() {
    let mut cases: Vec<(String, SessionContext, String)> = refused_keys()
        .into_iter()
        .map(|(origin, sql)| (origin.to_string(), context(Types::Server, true), sql))
        .collect();
    for (types, manifest) in [(Types::Physical, true), (Types::Server, false)] {
        for (name, sql) in [("query_4", QUERY_4), ("query_48", QUERY_48)] {
            cases.push((
                format!("{name}, {types:?} types, manifest {manifest}"),
                context(types, manifest),
                sql.to_string(),
            ));
        }
    }
    let mut failures = vec![];
    for (origin, ctx, sql) in &cases {
        let outcome = plan(ctx, sql).map(|_| ()).map_err(|e| e.to_string());
        let expected = BASE_REFUSALS
            .iter()
            .find(|(o, _)| o == origin)
            .map(|(_, e)| *e);
        match (outcome, expected) {
            (Err(e), Some(expected)) if e == expected => {}
            (outcome, _) => failures.push(format!("{origin}\n  {outcome:?}")),
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The lowering: query_4's two AVGs (one per RANK) become `gqe_decimal_avg` over a checked SUM of
/// cents and a COUNT, its HAVING compares the DOUBLE with 0; query_48's six cast SUMs become checked
/// SUMs behind the range check (10^11 units of an INTEGER, 10^13 cents) and an exact unscale. A
/// plan without such a RANK key is the base's.
#[test]
fn only_the_ranked_lineage_is_lowered() {
    let ctx = context(Types::Server, true);
    let text = plan(&ctx, QUERY_4).unwrap().display_indent().to_string();
    assert_eq!(text.matches("gqe_decimal_avg(").count(), 2, "{text}");
    assert_eq!(
        text.matches("gqe_decimal_checked_sum(").count(),
        2,
        "{text}"
    );
    assert!(
        !text
            .lines()
            .any(|l| l.trim_start().starts_with("Aggregate:") && l.contains("avg(")),
        "{text}"
    );
    let text = plan(&ctx, QUERY_48).unwrap().display_indent().to_string();
    assert_eq!(text.matches("gqe_decimal_range(").count(), 12, "{text}");
    assert_eq!(text.matches("Int64(100000000000))").count(), 6, "{text}");
    assert_eq!(text.matches("Int64(10000000000000))").count(), 6, "{text}");
    assert!(!text.contains("Decimal128(15, 4)"), "{text}");
    for sql in [
        "SELECT ss_item_sk, avg(ss_net_profit) FROM store_sales GROUP BY ss_item_sk",
        "SELECT ws_item_sk, CAST(CAST(SUM(ws_quantity) AS DECIMAL(15,4)) AS DOUBLE) AS x FROM \
         web_sales GROUP BY ws_item_sk",
    ] {
        let text = plan(&ctx, sql)
            .map(|p| p.display_indent().to_string())
            .unwrap_or_else(|e| e.to_string());
        assert!(!text.contains("gqe_decimal"), "{sql}\n{text}");
    }
}

/// SQL may not call the internal functions of F22a (a written `gqe_decimal_range(k, 0)` with a
/// huge limit would skip its check).
#[test]
fn sql_may_not_call_the_internal_functions() {
    let ctx = context(Types::Server, true);
    for sql in [
        "SELECT \"gqe_decimal_avg\"(ss_quantity, ss_quantity, 2) FROM store_sales",
        "SELECT gqe_decimal_range(ss_quantity, 9223372036854775807) FROM store_sales",
    ] {
        let error = plan(&ctx, sql).unwrap_err().to_string();
        assert!(error.contains("gqe_decimal_"), "{sql}: {error}");
    }
}

/// The rows of `sql` executed by DataFusion as written (no GQE planning): `|`-joined, sorted.
fn execute_as_written(ctx: &SessionContext, sql: &str) -> Vec<String> {
    runtime().block_on(async {
        let batches = ctx.sql(sql).await.unwrap().collect().await.unwrap();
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
        rows.sort();
        rows
    })
}

/// Common subexpression elimination keeps the lowering: one INTEGER column under two COALESCE
/// defaults (the optimizer splits `x IS NOT NULL` into its own column, as in the fixture's
/// supplier channel), and a quotient of one cast SUM by itself (the cast chain moves into a
/// projection below the quotient). INTEGER sums cast through DECIMAL(15,4) are exact in DataFusion
/// too, so the rows equal DataFusion's own evaluation of the SQL.
#[test]
fn common_subexpressions_keep_the_lowering() {
    let ctx = data_context();
    let ratio = |a: &str, b: &str| {
        format!(
            "SELECT k, x, RANK() OVER (ORDER BY x) AS r FROM (SELECT k, {} / {} AS x FROM big \
             WHERE k IN (1, 5) GROUP BY k) t",
            cast_sum(a),
            cast_sum(b)
        )
    };
    for sql in [
        ratio("COALESCE(n, 0)", "COALESCE(n, 1)"),
        ratio("COALESCE(n, 1)", "COALESCE(n, 1)"),
    ] {
        let lowered = sorted(execute(&ctx, &sql, "gqe_decimal_range").unwrap());
        assert_eq!(lowered, execute_as_written(&ctx, &sql), "{sql}");
    }
}
