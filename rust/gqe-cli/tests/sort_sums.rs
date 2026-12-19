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

//! F32: a final sort over exact DECIMAL sums (experiment/design/F32-Q10-EXACT-SUMS.md).
//!
//! GQE stores a rule-L1 DECIMAL(p,s) source as x = RN(A/10^s) and sums it in FLOAT64, so two
//! groups whose DECIMAL sums are equal (0.10 + 0.20 and 0.30) can sort in either order on the GPU
//! (0.30000000000000004 > 0.3), where DuckDB sorts them by the next key. The trigger is a semantic
//! plan shape, never a query's identity or text: a key of the statement's final Sort that is
//! `COALESCE(S1, 0) +/- COALESCE(S2, 0)`, S1 and S2 SUMs of stored DECIMALs of equal scale reached
//! through INNER or LEFT joins, with every other DECIMAL key of that Sort a bare such SUM. Then
//! the sums are the checked exact sums K of the scaled integers (F16/F22a), the sort orders by K
//! and the outputs are `gqe_decimal_unscale(K, s)` (RN(K / 10^s), DuckDB's DECIMAL rounded once).
//!
//! Two shapes plan: Prod-DS query_10's (three channels, LEFT joins, `+`) and a TPC-H style one on
//! other tables and columns (orders and lineitem, `-`, a NULL-extended bare SUM key). The rows
//! hold ties on the exact sums that FLOAT64 sums break (iA/iB, iC/iD), a NULL SUM of a matched
//! group (iF's catalog), a NULL sort key outside the ties (iE) and NULLS LAST on a NULL-extended
//! SUM inside a tie (order 3). The tables have manifest types, planned as the campaign's batch
//! client plans them (server types); DataFusion executes the serialized plans that GQE would
//! receive, and the rows must be DuckDB 1.5.6's (`$SP/f32/oracle/oracle.py`). Every other shape
//! keeps the base plan byte for byte.

use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, Decimal128Array, Int32Array, RecordBatch, StringArray};
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::common::TableReference;
use datafusion::datasource::MemTable;
use datafusion::logical_expr::LogicalPlan;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_substrait::logical_plan::consumer::from_substrait_plan;
use datafusion_substrait::logical_plan::producer::to_substrait_plan;
use gqe_cli::validate::{gqe_plan, gqe_plan_without_sort_sums, plan_sql};

/// A column's source type in the load manifest.
#[derive(Clone, Copy)]
enum Col {
    Varchar,
    Integer,
    /// A rule-L1 DECIMAL(p, s), stored as DOUBLE.
    Money(u8, u8),
}

use Col::{Integer, Money, Varchar};

type Table = (&'static str, &'static [(&'static str, Col)]);

const TABLES: [Table; 5] = [
    (
        "store",
        &[
            ("s_y", Integer),
            ("s_item", Varchar),
            ("s_cust", Varchar),
            ("s_qty", Integer),
            ("s_wc", Money(7, 2)),
            ("s_sp", Money(7, 2)),
        ],
    ),
    (
        "web",
        &[
            ("w_y", Integer),
            ("w_item", Varchar),
            ("w_cust", Varchar),
            ("w_qty", Integer),
            ("w_wc", Money(7, 2)),
            ("w_sp", Money(7, 2)),
        ],
    ),
    (
        "catalog",
        &[
            ("c_y", Integer),
            ("c_item", Varchar),
            ("c_cust", Varchar),
            ("c_qty", Integer),
            ("c_wc", Money(7, 2)),
            ("c_sp", Money(7, 2)),
        ],
    ),
    (
        "orders",
        &[
            ("o_orderkey", Integer),
            ("o_custkey", Integer),
            ("o_totalprice", Money(15, 2)),
        ],
    ),
    (
        "lineitem",
        &[
            ("l_orderkey", Integer),
            ("l_price", Money(15, 2)),
            ("l_disc", Money(15, 4)),
        ],
    ),
];

fn columns(table: &str) -> &'static [(&'static str, Col)] {
    TABLES.iter().find(|(name, _)| *name == table).unwrap().1
}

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
                        Money(p, s) => (
                            format!("DECIMAL({p},{s})"),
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
    let fields: Vec<Field> = columns(table)
        .iter()
        .map(|(name, col)| {
            let t = match (col, types) {
                (Varchar, _) => DataType::Utf8,
                (Integer, _) => DataType::Int32,
                (Money(..), Types::Physical) => DataType::Float64,
                (Money(_, s), Types::Server) => DataType::Decimal128(15, *s as i8),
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

/// The outcome of `sql` with F32 (`lowered`) or without it, as the base plans it: the plan's
/// display or the refusal.
fn outcome(ctx: &SessionContext, sql: &str, lowered: bool) -> Result<String, String> {
    runtime().block_on(async {
        let df = plan_sql(ctx, sql).await.map_err(|e| e.to_string())?;
        let plan = match lowered {
            true => gqe_plan(df),
            false => gqe_plan_without_sort_sums(df),
        };
        plan.map(|p| p.display_indent().to_string())
            .map_err(|e| e.to_string())
    })
}

/// The keys of the statement's final Sort (below the root's projections, aliases and limits)
/// with their types.
fn final_sort_key_types(plan: &LogicalPlan) -> Vec<(String, DataType)> {
    match plan {
        LogicalPlan::Sort(sort) => sort
            .expr
            .iter()
            .map(|key| {
                let t = datafusion::logical_expr::ExprSchemable::get_type(
                    &key.expr,
                    sort.input.schema(),
                )
                .unwrap();
                (key.expr.to_string(), t)
            })
            .collect(),
        LogicalPlan::Projection(_) | LogicalPlan::SubqueryAlias(_) | LogicalPlan::Limit(_) => {
            final_sort_key_types(plan.inputs()[0])
        }
        _ => panic!("no final sort:\n{}", plan.display_indent()),
    }
}

/// The base plan of `sql` (F32 off).
fn base_plan(ctx: &SessionContext, sql: &str) -> LogicalPlan {
    runtime().block_on(async {
        gqe_plan_without_sort_sums(plan_sql(ctx, sql).await.unwrap()).unwrap()
    })
}

/// DataFusion's own optimized plan of `sql`: the base plan of these shapes (no timestamp,
/// regexp or mark join to lower), the plan that a refused shape must keep byte for byte.
fn optimized(ctx: &SessionContext, sql: &str) -> datafusion::common::Result<LogicalPlan> {
    runtime().block_on(async { plan_sql(ctx, sql).await?.into_optimized_plan() })
}

// ------------------------------------------------------------------------------------------------
// The rows (`$SP/f32/oracle/oracle.py`).

#[derive(Clone, Copy)]
enum V {
    S(&'static str),
    I(i32),
    /// The integer of a DECIMAL of the column's scale (cents, or 1/10^4 for l_disc).
    D(i128),
    Null,
}

use V::{D, I, Null, S};

const STORE: [[V; 6]; 9] = [
    [I(1999), S("iA"), S("c1"), I(5), D(10), D(100)],
    [I(1999), S("iA"), S("c1"), I(5), D(20), D(200)],
    [I(1999), S("iB"), S("c1"), I(10), D(30), D(400)],
    [I(1999), S("iC"), S("c2"), I(7), D(100), D(200)],
    [I(1999), S("iD"), S("c2"), I(7), D(100), D(200)],
    [I(1999), S("iE"), S("c3"), I(3), D(500), Null],
    [I(1999), S("iF"), S("c3"), I(3), D(400), D(100)],
    [I(1999), S("iH"), S("c4"), I(2), D(900), D(900)],
    [I(2000), S("iA"), S("c1"), I(50), D(700), D(700)],
];

const WEB: [[V; 6]; 5] = [
    [I(1999), S("iA"), S("c1"), I(1), D(25), D(25)],
    [I(1999), S("iC"), S("c2"), I(1), D(10), D(100)],
    [I(1999), S("iD"), S("c2"), I(2), D(30), D(300)],
    [I(1999), S("iE"), S("c3"), I(1), D(50), D(50)],
    [I(2000), S("iA"), S("c1"), I(1), D(100), D(100)],
];

const CATALOG: [[V; 6]; 3] = [
    [I(1999), S("iB"), S("c1"), I(4), D(75), D(50)],
    [I(1999), S("iC"), S("c2"), I(1), D(20), D(100)],
    [I(1999), S("iF"), S("c3"), I(2), Null, Null],
];

const ORDERS: [[V; 3]; 6] = [
    [I(1), I(10), D(70)],
    [I(1), I(10), D(30)],
    [I(2), I(20), D(130)],
    [I(3), I(30), D(50)],
    [I(4), I(40), Null],
    [I(5), I(50), D(200)],
];

const LINEITEM: [[V; 3]; 7] = [
    [I(1), D(10), D(100)],
    [I(1), D(20), D(200)],
    [I(1), D(20), D(1)],
    [I(2), D(80), D(5000)],
    [I(4), D(25), D(2500)],
    [I(5), D(150), D(1234)],
    [I(6), D(300), D(0)],
];

fn rows(table: &str) -> Vec<&'static [V]> {
    match table {
        "store" => STORE.iter().map(|r| &r[..]).collect(),
        "web" => WEB.iter().map(|r| &r[..]).collect(),
        "catalog" => CATALOG.iter().map(|r| &r[..]).collect(),
        "orders" => ORDERS.iter().map(|r| &r[..]).collect(),
        "lineitem" => LINEITEM.iter().map(|r| &r[..]).collect(),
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
                            .map(|r| match r[c] {
                                I(v) => Some(v),
                                Null => None,
                                _ => unreachable!(),
                            })
                            .collect::<Vec<_>>(),
                    )),
                    DataType::Decimal128(p, s) => Arc::new(
                        Decimal128Array::from(
                            rows.iter()
                                .map(|r| match r[c] {
                                    D(v) => Some(v),
                                    Null => None,
                                    _ => unreachable!(),
                                })
                                .collect::<Vec<_>>(),
                        )
                        .with_precision_and_scale(*p, *s)
                        .unwrap(),
                    ),
                    _ => Arc::new(StringArray::from(
                        rows.iter()
                            .map(|r| match r[c] {
                                S(v) => Some(v),
                                Null => None,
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

/// The rows of the plan GQE would receive for `sql`, serialized to Substrait and read back,
/// executed by DataFusion: `|`-joined, NULL for SQL NULL, in the returned order. The plan must sum
/// exactly (`gqe_decimal_checked_sum`).
fn execute(ctx: &SessionContext, sql: &str) -> datafusion::common::Result<Vec<String>> {
    runtime().block_on(async {
        let plan = gqe_plan(plan_sql(ctx, sql).await?)?;
        let text = plan.display_indent().to_string();
        assert!(
            text.contains("gqe_decimal_checked_sum"),
            "{sql}\ndoes not sum exactly:\n{text}"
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
// The queries.

/// Prod-DS query_10's shape (its CTEs, joins, filter, outputs and ORDER BY) on [`TABLES`].
const QUERY_10: &str = "WITH ws AS (SELECT w_y AS ws_y, w_item AS ws_item, w_cust AS ws_cust, \
     SUM(w_qty) AS ws_qty, SUM(w_wc) AS ws_wc, SUM(w_sp) AS ws_sp FROM web GROUP BY w_y, w_item, \
     w_cust), cs AS (SELECT c_y AS cs_y, c_item AS cs_item, c_cust AS cs_cust, SUM(c_qty) AS \
     cs_qty, SUM(c_wc) AS cs_wc, SUM(c_sp) AS cs_sp FROM catalog GROUP BY c_y, c_item, c_cust), \
     ss AS (SELECT s_y AS ss_y, s_item AS ss_item, s_cust AS ss_cust, SUM(s_qty) AS ss_qty, \
     SUM(s_wc) AS ss_wc, SUM(s_sp) AS ss_sp FROM store GROUP BY s_y, s_item, s_cust) SELECT ss_y, \
     ss_item, ss_cust, ROUND(CAST(ss_qty AS DOUBLE) / CAST((COALESCE(ws_qty, 0) + \
     COALESCE(cs_qty, 0)) AS DOUBLE), 2) AS ratio, ss_qty AS store_qty, ss_wc AS store_wc, ss_sp \
     AS store_sp, COALESCE(ws_qty, 0) + COALESCE(cs_qty, 0) AS other_qty, COALESCE(ws_wc, 0) + \
     COALESCE(cs_wc, 0) AS other_wc, COALESCE(ws_sp, 0) + COALESCE(cs_sp, 0) AS other_sp FROM ss \
     LEFT JOIN ws ON (ws_y = ss_y AND ws_item = ss_item AND ws_cust = ss_cust) LEFT JOIN cs ON \
     (cs_y = ss_y AND cs_item = ss_item AND cs_cust = ss_cust) WHERE (COALESCE(ws_qty, 0) > 0 OR \
     COALESCE(cs_qty, 0) > 0) AND ss_y = 1999 ORDER BY ss_qty DESC, ss_wc DESC, ss_sp DESC, \
     other_qty DESC, other_wc DESC, other_sp DESC, ratio DESC LIMIT 100";

/// DuckDB 1.5.6's rows; the lowered DECIMAL sums print as their DOUBLE (RN(K / 100)).
const QUERY_10_ROWS: [&str; 6] = [
    "1999|iB|c1|2.5|10|0.3|4.0|4|0.75|0.5",
    "1999|iA|c1|10.0|10|0.3|3.0|1|0.25|0.25",
    "1999|iD|c2|3.5|7|1.0|2.0|2|0.3|3.0",
    "1999|iC|c2|3.5|7|1.0|2.0|2|0.3|2.0",
    "1999|iE|c3|3.0|3|5.0|NULL|1|0.5|0.5",
    "1999|iF|c3|1.5|3|4.0|1.0|2|0.0|0.0",
];

/// The same plan shape on TPC-H style tables and other columns: a difference of the sums, a
/// LEFT join whose bare SUM key is NULL-extended (NULLS LAST inside the tie).
const ORDER_GAP: &str = "WITH li AS (SELECT l_orderkey AS lk, SUM(l_price) AS rev FROM \
     lineitem GROUP BY l_orderkey), o AS (SELECT o_orderkey AS okey, o_custkey AS cust, \
     SUM(o_totalprice) AS tot FROM orders GROUP BY o_orderkey, o_custkey) SELECT okey, cust, tot, \
     rev, COALESCE(tot, 0) - COALESCE(rev, 0) AS gap FROM o LEFT JOIN li ON lk = okey ORDER BY \
     gap DESC, rev DESC NULLS LAST, tot, okey";

const ORDER_GAP_ROWS: [&str; 5] = [
    "5|50|2.0|1.5|0.5",
    "2|20|1.3|0.8|0.5",
    "1|10|1.0|0.5|0.5",
    "3|30|0.5|NULL|0.5",
    "4|40|NULL|0.25|-0.25",
];

#[test]
fn exact_sort_sums_as_duckdb() {
    let ctx = data_context();
    for (name, sql, expected) in [
        ("query_10's shape", QUERY_10, &QUERY_10_ROWS[..]),
        ("orders and lineitem", ORDER_GAP, &ORDER_GAP_ROWS[..]),
    ] {
        let rows = execute(&ctx, sql).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(rows, expected, "{name}");
    }
}

/// The planned shapes sort by K: each key of the final Sort that is a DECIMAL in the base plan
/// is an INT64 (K or the total of two) in the lowered plan, key by key (Codex review-gcf-f32 r1).
#[test]
fn sort_keys_are_exact() {
    let ctx = context(Types::Server);
    for sql in [QUERY_10, ORDER_GAP] {
        let lowered = plan(&ctx, sql).unwrap();
        let text = lowered.display_indent().to_string();
        assert!(text.contains("gqe_decimal_checked_sum"), "{text}");
        assert!(text.contains("gqe_decimal_unscale"), "{text}");
        let base = base_plan(&ctx, sql);
        assert_eq!(
            base.display_indent().to_string(),
            optimized(&ctx, sql).unwrap().display_indent().to_string()
        );
        let (base_keys, keys) = (final_sort_key_types(&base), final_sort_key_types(&lowered));
        assert_eq!(base_keys.len(), keys.len(), "{text}");
        let mut decimal = 0;
        for ((base_key, base_type), (key, t)) in base_keys.iter().zip(&keys) {
            match base_type {
                DataType::Decimal128(..) => {
                    decimal += 1;
                    assert_eq!(t, &DataType::Int64, "{base_key} became {key}\n{text}");
                }
                _ => assert_eq!(t, base_type, "{base_key} became {key}\n{text}"),
            }
        }
        assert!(decimal >= 2, "{text}");
    }
}

/// Every shape outside the trigger keeps the base plan byte for byte (or the base's refusal):
/// FULL joins, mixed scales, other operators and defaults, other DECIMAL sort keys, consumers of
/// the sums outside the grammar, sorts by bare sums only (no difference or sum of two), and the
/// stored FLOAT64 types (no DECIMAL to sum exactly).
#[test]
fn other_shapes_keep_the_base_plan() {
    let server = context(Types::Server);
    let physical = context(Types::Physical);
    let mut cases: Vec<(&str, &SessionContext, String)> = vec![
        ("physical types", &physical, QUERY_10.to_string()),
        ("physical types, orders", &physical, ORDER_GAP.to_string()),
        (
            "a FULL join",
            &server,
            ORDER_GAP.replace("LEFT JOIN li", "FULL JOIN li"),
        ),
        (
            "a RIGHT join",
            &server,
            ORDER_GAP.replace("LEFT JOIN li", "RIGHT JOIN li"),
        ),
        (
            "mixed scales",
            &server,
            ORDER_GAP.replace("SUM(l_price) AS rev", "SUM(l_disc) AS rev"),
        ),
        (
            "a product",
            &server,
            ORDER_GAP.replace("COALESCE(tot, 0) - COALESCE", "COALESCE(tot, 0) * COALESCE"),
        ),
        (
            "a default 1",
            &server,
            ORDER_GAP.replace("COALESCE(tot, 0)", "COALESCE(tot, 1)"),
        ),
        (
            "a default 1.5",
            &server,
            ORDER_GAP.replace("COALESCE(tot, 0)", "COALESCE(tot, 1.5)"),
        ),
        (
            "a sum without COALESCE",
            &server,
            ORDER_GAP.replace("COALESCE(tot, 0) - COALESCE(rev, 0)", "tot - rev"),
        ),
        (
            "bare sums only",
            &server,
            ORDER_GAP.replace("ORDER BY gap DESC, ", "ORDER BY "),
        ),
        (
            "another DECIMAL key",
            &server,
            ORDER_GAP.replace("tot, okey", "tot * 2, okey"),
        ),
        (
            "the difference in a filter",
            &server,
            ORDER_GAP.replace(
                "ON lk = okey",
                "ON lk = okey WHERE COALESCE(tot, 0) - COALESCE(rev, 0) > 0",
            ),
        ),
        (
            "the sum in a further aggregate",
            &server,
            format!("SELECT gap, count(*) AS c FROM ({ORDER_GAP}) AS t GROUP BY gap ORDER BY gap"),
        ),
        (
            "query_10 with a FULL join",
            &server,
            QUERY_10.replace("LEFT JOIN ws", "FULL JOIN ws"),
        ),
        (
            "query_10 with a product",
            &server,
            QUERY_10.replace(
                "COALESCE(ws_wc, 0) + COALESCE(cs_wc, 0)",
                "COALESCE(ws_wc, 0) * COALESCE(cs_wc, 0)",
            ),
        ),
        (
            "query_10 with a default 1.5",
            &server,
            QUERY_10.replace("COALESCE(ws_wc, 0)", "COALESCE(ws_wc, 1.5)"),
        ),
        // Codex review-gcf-f32 r1: the optimized plan loses the written types of defaults and
        // source casts (DuckDB rounds each value to the written scale, or sums in it).
        (
            "a DECIMAL(38,0) default inside SUM",
            &server,
            ORDER_GAP.replace(
                "SUM(o_totalprice) AS tot",
                "SUM(COALESCE(o_totalprice, 0::DECIMAL(38,0))) AS tot",
            ),
        ),
        (
            "a DECIMAL(38,1) default inside SUM",
            &server,
            ORDER_GAP.replace(
                "SUM(l_price) AS rev",
                "SUM(COALESCE(l_price, CAST(0 AS DECIMAL(38,1)))) AS rev",
            ),
        ),
        (
            "a DECIMAL(38,0) default outside SUM",
            &server,
            ORDER_GAP.replace("COALESCE(tot, 0)", "COALESCE(tot, 0::DECIMAL(38,0))"),
        ),
        (
            "a CASE default DECIMAL(38,0)",
            &server,
            ORDER_GAP.replace(
                "COALESCE(tot, 0) - COALESCE(rev, 0)",
                "CASE WHEN tot IS NOT NULL THEN tot ELSE 0::DECIMAL(38,0) END - COALESCE(rev, 0)",
            ),
        ),
        (
            "a source cast",
            &server,
            ORDER_GAP.replace("SUM(o_totalprice) AS tot", "SUM(o_totalprice::DECIMAL(28,2)) AS tot"),
        ),
        (
            "a source cast and a DECIMAL(38,0) default",
            &server,
            ORDER_GAP
                .replace("SUM(o_totalprice) AS tot", "SUM(o_totalprice::DECIMAL(28,2)) AS tot")
                .replace("COALESCE(tot, 0)", "COALESCE(tot, 0::DECIMAL(38,0))"),
        ),
        (
            "query_10 with a DECIMAL(38,0) default inside SUM",
            &server,
            QUERY_10.replace(
                "SUM(s_wc) AS ss_wc",
                "SUM(COALESCE(s_wc, 0::DECIMAL(38,0))) AS ss_wc",
            ),
        ),
        (
            "query_10 with a source cast",
            &server,
            QUERY_10.replace("SUM(w_wc) AS ws_wc", "SUM(w_wc::DECIMAL(28,2)) AS ws_wc"),
        ),
    ];
    let query_10_doubled = QUERY_10.replace("ss_wc DESC,", "2 * ss_wc DESC,");
    cases.push(("query_10 with 2 * ss_wc", &server, query_10_doubled));
    for (name, ctx, sql) in &cases {
        if !name.starts_with("physical") {
            assert!(sql != QUERY_10 && sql != ORDER_GAP, "{name}: not changed");
        }
        // The outcome, plan or refusal, is the base's (F32 off) byte for byte.
        let got = outcome(ctx, sql, true);
        assert_eq!(got, outcome(ctx, sql, false), "{name}: not the base outcome");
        match got {
            Ok(text) => {
                assert!(
                    !text.contains("gqe_decimal_checked_sum"),
                    "{name}: lowered\n{text}"
                );
                let base = optimized(ctx, sql).unwrap().display_indent().to_string();
                assert_eq!(text, base, "{name}: not DataFusion's plan");
            }
            Err(error) => assert!(!error.contains("gqe_decimal"), "{name}: {error}"),
        }
    }
}
