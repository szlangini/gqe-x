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

//! F31: `sum_sales - avg_monthly_sales`, a DECIMAL SUM minus the window AVG of such SUMs
//! (experiment/design/F31-SUM-MINUS-WINDOW-AVG.md), the shapes of Prod-DS query_42, query_56 and
//! query_70.
//!
//! DuckDB 1.5.6 computes the difference in DOUBLE: CAST(SUM AS DOUBLE), RN(K / 100) of the exact
//! cents K, minus the AVG `(double)((long double)S / (long double)(N * 100))` over the partition's
//! non-NULL sums (an x87 division). The rows hold a pair of mathematically equal keys that DuckDB
//! rounds 1 ulp apart (-778.98 in partitions a/x and a/y), a NULL group sum (b/x, m = 2) that the
//! AVG skips, a NULL partition key (b/NULL), an all-NULL partition (c/z: NULL AVG and key, sorted
//! last), tied keys across partitions (b/x, d/w, e/w), a ratio |sum - avg| / avg that is 0.1 in
//! Q but 0.10000000000000009 in DOUBLE (f/v, kept) and one exactly RN(0.1) (g/u, filtered out),
//! and two partitions whose ratios are 0.1 in Q but on either side of RN(0.1) in DuckDB (Codex
//! F31 r1 m7, r2: 6 ulps above, 2 below): i/x/2 is kept (0.10000000000000009) and j/x/2 dropped
//! (0.09999999999999998),
//! where FLOAT64 sums and means (9.24 + 7.5600000000000005, 8.8 + 7.199999999999999) would drop
//! i/x/2 and keep j/x/2.
//! The tables have Prod-DS's manifest types, planned as the campaign's batch client plans them
//! (server types); DataFusion executes the serialized plans that GQE would receive, and the rows
//! must be DuckDB 1.5.6's (`$SP/f31/rs/oracle.py`).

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
use gqe_cli::validate::{gqe_plan, plan_sql};

/// A column's source type in the load manifest.
#[derive(Clone, Copy)]
enum Col {
    Varchar,
    Integer,
    /// A rule-L1 DECIMAL(p, 2), stored as DOUBLE.
    Money(u8),
}

use Col::{Integer, Money, Varchar};

const TABLES: [(&str, &[(&str, Col)]); 1] = [(
    "sales",
    &[
        ("g1", Varchar),
        ("g2", Varchar),
        ("m", Integer),
        ("price", Money(7)),
    ],
)];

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

/// (g1, g2, m, price in cents).
const SALES: [(&str, Option<&str>, i32, Option<i128>); 30] = [
    ("a", Some("x"), 1, Some(30000)),
    ("a", Some("x"), 1, Some(5212)),
    ("a", Some("x"), 2, Some(191008)),
    ("a", Some("y"), 1, Some(19230)),
    ("a", Some("y"), 2, Some(167133)),
    ("a", Some("y"), 3, Some(105021)),
    ("b", Some("x"), 1, Some(10000)),
    ("b", Some("x"), 2, None),
    ("b", Some("x"), 3, Some(30000)),
    ("b", None, 1, Some(5000)),
    ("b", None, 2, Some(7000)),
    ("c", Some("z"), 1, None),
    ("c", Some("z"), 2, None),
    ("d", Some("w"), 1, Some(10000)),
    ("d", Some("w"), 2, Some(30000)),
    ("e", Some("w"), 1, Some(0)),
    ("e", Some("w"), 2, Some(20000)),
    ("f", Some("v"), 1, Some(110)),
    ("f", Some("v"), 2, Some(90)),
    ("g", Some("u"), 1, Some(1000)),
    ("g", Some("u"), 1, Some(100)),
    ("g", Some("u"), 2, Some(900)),
    ("h", Some("t"), 1, None),
    ("i", Some("x"), 1, Some(53)),
    ("i", Some("x"), 1, Some(871)),
    ("i", Some("x"), 2, Some(312)),
    ("i", Some("x"), 2, Some(444)),
    ("j", Some("x"), 1, Some(880)),
    ("j", Some("x"), 2, Some(668)),
    ("j", Some("x"), 2, Some(52)),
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
    assert_eq!(table, "sales");
    SALES
        .iter()
        .map(|(g1, g2, m, price)| {
            vec![
                s(Some(g1)),
                s(*g2),
                Value::Int(Some(*m)),
                Value::Cents(*price),
            ]
        })
        .collect()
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
// The queries.

/// Prod-DS query_56's shape (a total order appended), with the key as an output.
const QUERY_56: &str = "SELECT g1, g2, m, sum_sales, avg_monthly_sales, sum_sales - \
     avg_monthly_sales AS d FROM (SELECT g1, g2, m, SUM(price) AS sum_sales, AVG(SUM(price)) OVER \
     (PARTITION BY g1, g2) AS avg_monthly_sales FROM sales GROUP BY g1, g2, m) AS tmp1 WHERE CASE \
     WHEN (avg_monthly_sales <> 0) THEN (CAST(ABS(sum_sales - avg_monthly_sales) AS DOUBLE) / \
     CAST(avg_monthly_sales AS DOUBLE)) ELSE NULL END > 0.1 ORDER BY sum_sales - \
     avg_monthly_sales, g1, g2, m";

/// Every row: NULL keys sort last (an all-NULL partition, a NULL group sum).
const ALL_ROWS: &str = "SELECT g1, g2, m, sum_sales - avg_monthly_sales AS d, avg_monthly_sales \
     FROM (SELECT g1, g2, m, SUM(price) AS sum_sales, AVG(SUM(price)) OVER (PARTITION BY g1, g2) \
     AS avg_monthly_sales FROM sales GROUP BY g1, g2, m) AS t ORDER BY sum_sales - \
     avg_monthly_sales, avg_monthly_sales, g1, g2, m";

/// Prod-DS query_42/query_70's shape: the CTE read three times, joined on its RANK.
const QUERY_42: &str = "WITH v1 AS (SELECT g1, m, SUM(price) AS sum_sales, AVG(SUM(price)) OVER \
     (PARTITION BY g1) AS avg_monthly_sales, RANK() OVER (PARTITION BY g1 ORDER BY m) AS rn FROM \
     sales GROUP BY g1, m), v2 AS (SELECT v1.g1, v1.m, v1.avg_monthly_sales, v1.sum_sales, \
     v1_lag.sum_sales AS psum, v1_lead.sum_sales AS nsum FROM v1, v1 AS v1_lag, v1 AS v1_lead \
     WHERE v1.g1 = v1_lag.g1 AND v1.g1 = v1_lead.g1 AND v1.rn = v1_lag.rn + 1 AND v1.rn = \
     v1_lead.rn - 1) SELECT * FROM v2 WHERE avg_monthly_sales > 0 AND CASE WHEN avg_monthly_sales \
     > 0 THEN CAST(ABS(sum_sales - avg_monthly_sales) AS DOUBLE) / CAST(avg_monthly_sales AS \
     DOUBLE) ELSE NULL END > 0.1 ORDER BY sum_sales - avg_monthly_sales, avg_monthly_sales, g1, m";

/// Prod-DS query_70's shape: the filter on a key of the AVG's partition only (`g2`, query_70's
/// `d_year`) is pushed between the two windows, under a projection that drops `m` (the hidden
/// count of the lowering must pass it).
const QUERY_70: &str = "WITH v1 AS (SELECT g1, g2, m, SUM(price) AS sum_sales, AVG(SUM(price)) OVER \
     (PARTITION BY g1, g2) AS avg_monthly_sales, RANK() OVER (PARTITION BY g1 ORDER BY g2, m) AS \
     rn FROM sales GROUP BY g1, g2, m), v2 AS (SELECT v1.g1, v1.g2, v1.avg_monthly_sales, \
     v1.sum_sales, v1_lag.sum_sales AS psum, v1_lead.sum_sales AS nsum FROM v1, v1 AS v1_lag, v1 \
     AS v1_lead WHERE v1.g1 = v1_lag.g1 AND v1.g1 = v1_lead.g1 AND v1.rn = v1_lag.rn + 1 AND \
     v1.rn = v1_lead.rn - 1) SELECT * FROM v2 WHERE g2 = 'y' AND avg_monthly_sales > 0 AND CASE \
     WHEN avg_monthly_sales > 0 THEN CAST(ABS(sum_sales - avg_monthly_sales) AS DOUBLE) / \
     CAST(avg_monthly_sales AS DOUBLE) ELSE NULL END > 0.1 ORDER BY sum_sales - \
     avg_monthly_sales, avg_monthly_sales, g1";

/// DuckDB 1.5.6's rows (`$SP/f31/rs/oracle.py`, `oracle70.py`); the lowered SUM prints as its DOUBLE, the
/// other copies' SUMs as DataFusion's DECIMAL.
const QUERY_56_ROWS: [&str; 15] = [
    "a|y|1|192.3|971.28|-778.98",
    "a|x|1|352.12|1131.1|-778.9799999999999",
    "b|x|1|100.0|200.0|-100.0",
    "d|w|1|100.0|200.0|-100.0",
    "e|w|1|0.0|100.0|-100.0",
    "b|NULL|1|50.0|60.0|-10.0",
    "i|x|2|7.56|8.4|-0.8400000000000007",
    "f|v|1|1.1|1.0|0.10000000000000009",
    "j|x|1|8.8|8.0|0.8000000000000007",
    "b|NULL|2|70.0|60.0|10.0",
    "b|x|3|300.0|200.0|100.0",
    "d|w|2|300.0|200.0|100.0",
    "e|w|2|200.0|100.0|100.0",
    "a|y|2|1671.33|971.28|700.05",
    "a|x|2|1910.08|1131.1|778.98",
];

const ALL_ROWS_ROWS: [&str; 25] = [
    "a|y|1|-778.98|971.28",
    "a|x|1|-778.9799999999999|1131.1",
    "e|w|1|-100.0|100.0",
    "b|x|1|-100.0|200.0",
    "d|w|1|-100.0|200.0",
    "b|NULL|1|-10.0|60.0",
    "g|u|2|-1.0|10.0",
    "i|x|2|-0.8400000000000007|8.4",
    "j|x|2|-0.7999999999999998|8.0",
    "f|v|2|-0.09999999999999998|1.0",
    "f|v|1|0.10000000000000009|1.0",
    "j|x|1|0.8000000000000007|8.0",
    "i|x|1|0.8399999999999999|8.4",
    "g|u|1|1.0|10.0",
    "b|NULL|2|10.0|60.0",
    "a|y|3|78.93000000000006|971.28",
    "e|w|2|100.0|100.0",
    "b|x|3|100.0|200.0",
    "d|w|2|100.0|200.0",
    "a|y|2|700.05|971.28",
    "a|x|2|778.98|1131.1",
    "b|x|2|NULL|200.0",
    "c|z|1|NULL|NULL",
    "c|z|2|NULL|NULL",
    "h|t|1|NULL|NULL",
];

const QUERY_42_ROWS: [&str; 2] = [
    "b|2|173.33333333333334|70.0|150.00|300.00",
    "a|2|1725.3466666666666|3581.41|544.42|1050.21",
];

const QUERY_70_ROWS: [&str; 2] = [
    "a|y|971.28|192.3|1910.08|1671.33",
    "a|y|971.28|1671.33|192.30|1050.21",
];

#[test]
fn sum_minus_window_avg_as_duckdb() {
    let ctx = data_context();
    for (name, sql, expected) in [
        ("query_56", QUERY_56, &QUERY_56_ROWS[..]),
        ("all rows", ALL_ROWS, &ALL_ROWS_ROWS[..]),
        ("query_42", QUERY_42, &QUERY_42_ROWS[..]),
        ("query_70", QUERY_70, &QUERY_70_ROWS[..]),
    ] {
        let rows = execute(&ctx, sql, "gqe_decimal_avg").unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(rows, expected, "{name}");
    }
}

/// gqe-cli's own client (the Flight ctest path) parses `0.1` as a DECIMAL
/// (`parse_float_as_decimal`): DataFusion then compares the DOUBLE ratio as `CAST(.. AS
/// DECIMAL(30, 15))`, which GQE refuses in every attempt (build-080 ctest). Written as
/// `CAST(0.1 AS DOUBLE)` (DuckDB's meaning of the comparison either way), the shape plans with
/// the F31 lowering in that client too, with the batch client's rows.
#[test]
fn decimal_literal_client() {
    let ctx = context(Types::Server);
    let client = SessionContext::new_with_config(
        SessionConfig::new().set_str("datafusion.sql_parser.parse_float_as_decimal", "true"),
    );
    gqe_cli::functions::register_gqe_functions(&client);
    for (table, _) in TABLES {
        gqe_cli::client::register_planning_table(
            &client,
            TableReference::bare(table),
            &planning_schema(table, Types::Server),
            None,
        )
        .unwrap();
    }
    let error = plan(&client, QUERY_56).unwrap_err().to_string();
    assert!(
        error.contains("cast from Float64 to Decimal128(30, 15)"),
        "{error}"
    );
    let cast = QUERY_56.replace(" > 0.1 ", " > CAST(0.1 AS DOUBLE) ");
    assert_ne!(cast, QUERY_56);
    for ctx in [&ctx, &client] {
        let text = plan(ctx, &cast).unwrap().display_indent().to_string();
        assert!(text.contains("gqe_decimal_avg"), "{text}");
    }
    let data = data_context();
    let rows = execute(&data, &cast, "gqe_decimal_avg").unwrap();
    assert_eq!(rows, QUERY_56_ROWS, "CAST(0.1 AS DOUBLE)");
}

/// Codex F31 r1 M2: a computed RANK order key (the DOUBLE cast of the SUM, query_42/70's
/// RANK with `CAST(SUM(..) AS DOUBLE)` appended) next to the window AVG: the hidden count widens
/// the window's input, the rows are DuckDB 1.5.6's (`$SP/f31/rs/oracle_r2.py`), never a panic.
#[test]
fn computed_rank_key_next_to_window_avg() {
    let ctx = data_context();
    let q42 = QUERY_42.replace(
        "ORDER BY m) AS rn",
        "ORDER BY m, CAST(SUM(price) AS DOUBLE)) AS rn",
    );
    let q70 = QUERY_70.replace(
        "ORDER BY g2, m) AS",
        "ORDER BY g2, CAST(SUM(price) AS DOUBLE)) AS",
    );
    assert_ne!(q42, QUERY_42);
    assert_ne!(q70, QUERY_70);
    // The RANK key lowers every copy's SUM: psum and nsum print as their DOUBLE (DuckDB's DECIMAL
    // 150.00 and 300.00, the same values).
    let q42_rows = [
        "b|2|173.33333333333334|70.0|150.0|300.0",
        "a|2|1725.3466666666666|3581.41|544.42|1050.21",
    ];
    let q70_rows = ["a|y|971.28|192.3|1910.08|1050.21"];
    for (name, sql, expected) in [
        ("query_42", &q42, &q42_rows[..]),
        ("query_70", &q70, &q70_rows[..]),
    ] {
        let rows = execute(&ctx, sql, "gqe_decimal_avg").unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(rows, expected, "{name}");
    }
}

/// Codex F31 r1 M3: the optimizer folds a computed threshold or guard before the lowering sees
/// it. Since F27c (crate::division) `1/10` is DuckDB's DOUBLE division, 0.1 (DataFusion's integer
/// division gave 0): each query plans exactly as with `CAST(0.1 AS DOUBLE)` written, DuckDB's
/// value of `1/10` ([`same_plan_as_double_literal`]).
#[test]
fn folded_constants_are_duckdb_doubles() {
    let ctx = context(Types::Server);
    for (name, sql) in [
        ("threshold 1/10", QUERY_56.replace(" > 0.1 ", " > 1/10 ")),
        (
            "guard AVG > 1/10",
            QUERY_56.replace("(avg_monthly_sales <> 0)", "(avg_monthly_sales > 1/10)"),
        ),
        (
            "query_42's AVG > 1/10",
            QUERY_42.replace("avg_monthly_sales > 0", "avg_monthly_sales > 1/10"),
        ),
    ] {
        same_plan_as_double_literal(&ctx, name, &sql);
    }
}

/// `sql` (with `1/10`) plans, or fails, exactly as with `CAST(0.1 AS DOUBLE)` in its place.
fn same_plan_as_double_literal(ctx: &SessionContext, name: &str, sql: &str) {
    assert!(sql.contains("1/10"), "{name}");
    let double = sql.replace("1/10", "CAST(0.1 AS DOUBLE)");
    let text = |sql: &str| {
        plan(ctx, sql)
            .map(|plan| plan.display_indent().to_string())
            .map_err(|e| e.to_string())
    };
    // Both plan, or both fail alike (a DECIMAL AVG compared with a DOUBLE: DataFusion casts the
    // DOUBLE to a DECIMAL, which GQE refuses).
    assert_eq!(text(sql), text(&double), "{name}");
}

/// Codex F31 r2 majors 1-2: a constant division (`1/10`) folds into a constant that no later check
/// can tell from a written one: through an alias of the inner query, COALESCE, BETWEEN and IN.
/// Before F27c DataFusion's integer division gave 0 and such a written plan declined the F22a/F31
/// attempt; since F27c it is DuckDB's DOUBLE 0.1, and each query plans exactly as with
/// `CAST(0.1 AS DOUBLE)` written.
#[test]
fn integer_divisions_are_duckdb_doubles() {
    let ctx = context(Types::Server);
    let ratio = "CASE WHEN (avg_monthly_sales <> 0) THEN (CAST(ABS(sum_sales - avg_monthly_sales) \
         AS DOUBLE) / CAST(avg_monthly_sales AS DOUBLE)) ELSE NULL END";
    let filter = format!("{ratio} > 0.1");
    assert!(QUERY_56.contains(&filter));
    let cutoff = QUERY_56
        .replace(
            "AS avg_monthly_sales FROM sales",
            "AS avg_monthly_sales, 1/10 AS cutoff FROM sales",
        )
        .replace(&filter, &format!("{ratio} > cutoff"));
    for (name, sql) in [
        ("an aliased 1/10", cutoff),
        (
            "COALESCE(1/10, m)",
            QUERY_56.replace(&filter, &format!("{ratio} > COALESCE(1/10, m)")),
        ),
        (
            "1/10 BETWEEN 0 AND R",
            QUERY_56.replace(&filter, &format!("1/10 BETWEEN 0 AND {ratio}")),
        ),
        (
            "1/10 IN (R)",
            QUERY_56.replace(&filter, &format!("1/10 IN ({ratio})")),
        ),
    ] {
        same_plan_as_double_literal(&ctx, name, &sql);
    }
}

/// Codex F31 r1 M4: |S - A| / A is NaN for S = A = 0, and DuckDB orders NaN above every number
/// (NaN > 0.1 is true), the GPU's IEEE comparison does not. A ratio is admitted only as the THEN
/// of a CASE whose condition proves A != 0 (A <> 0, A > c >= 0, A < c <= 0, ...).
#[test]
fn unguarded_ratios_are_refused() {
    let ctx = context(Types::Server);
    let ratio = "CAST(ABS(sum_sales - avg_monthly_sales) AS DOUBLE) / CAST(avg_monthly_sales AS \
         DOUBLE)";
    for (name, sql) in [
        (
            "query_70 with AVG > -1",
            QUERY_70.replace("avg_monthly_sales > 0", "avg_monthly_sales > -1"),
        ),
        (
            "query_56 with a guard AVG >= 0",
            QUERY_56.replace("(avg_monthly_sales <> 0)", "(avg_monthly_sales >= 0)"),
        ),
        (
            "an unguarded ratio in the filter",
            format!(
                "SELECT g1 FROM ({INNER}) AS t WHERE {ratio} > 0.1 ORDER BY sum_sales - \
                 avg_monthly_sales"
            ),
        ),
        (
            "a guard in another branch",
            format!(
                "SELECT g1 FROM ({INNER}) AS t WHERE CASE WHEN g1 = 'a' THEN {ratio} ELSE NULL \
                 END > 0.1 ORDER BY sum_sales - avg_monthly_sales"
            ),
        ),
        (
            "an unguarded projected ratio",
            shape(
                &format!("g1, {ratio} AS r"),
                INNER,
                "sum_sales - avg_monthly_sales",
            ),
        ),
    ] {
        assert!(plan(&ctx, &sql).is_err(), "{name}: planned\n{sql}");
    }
}

/// Codex F31 r1 m5: the projected grammar, S - A, its abs, their DOUBLE casts and a guarded
/// ratio, planned and executed as DuckDB 1.5.6 computes them (`$SP/f31/rs/oracle_r2.py`); a
/// value outside the grammar (twice the DOUBLE difference) is refused in a projection and in a
/// filter.
#[test]
fn projected_values() {
    let ctx = data_context();
    let sql = shape(
        "g1, g2, m, CAST(sum_sales - avg_monthly_sales AS DOUBLE) AS d, CAST(ABS(sum_sales - \
         avg_monthly_sales) AS DOUBLE) AS ad, CASE WHEN avg_monthly_sales <> 0 THEN \
         CAST(ABS(sum_sales - avg_monthly_sales) AS DOUBLE) / CAST(avg_monthly_sales AS DOUBLE) \
         ELSE NULL END AS r",
        INNER,
        "sum_sales - avg_monthly_sales, g1, g2, m",
    );
    let expected = [
        "a|y|1|-778.98|778.98|0.8020138374104275",
        "a|x|1|-778.9799999999999|778.9799999999999|0.6886924233047476",
        "b|x|1|-100.0|100.0|0.5",
        "d|w|1|-100.0|100.0|0.5",
        "e|w|1|-100.0|100.0|1.0",
        "b|NULL|1|-10.0|10.0|0.16666666666666666",
        "g|u|2|-1.0|1.0|0.1",
        "i|x|2|-0.8400000000000007|0.8400000000000007|0.10000000000000009",
        "j|x|2|-0.7999999999999998|0.7999999999999998|0.09999999999999998",
        "f|v|2|-0.09999999999999998|0.09999999999999998|0.09999999999999998",
        "f|v|1|0.10000000000000009|0.10000000000000009|0.10000000000000009",
        "j|x|1|0.8000000000000007|0.8000000000000007|0.10000000000000009",
        "i|x|1|0.8399999999999999|0.8399999999999999|0.09999999999999998",
        "g|u|1|1.0|1.0|0.1",
        "b|NULL|2|10.0|10.0|0.16666666666666666",
        "a|y|3|78.93000000000006|78.93000000000006|0.08126389918458124",
        "b|x|3|100.0|100.0|0.5",
        "d|w|2|100.0|100.0|0.5",
        "e|w|2|100.0|100.0|1.0",
        "a|y|2|700.05|700.05|0.7207499382258463",
        "a|x|2|778.98|778.98|0.6886924233047477",
        "b|x|2|NULL|NULL|NULL",
        "c|z|1|NULL|NULL|NULL",
        "c|z|2|NULL|NULL|NULL",
        "h|t|1|NULL|NULL|NULL",
    ];
    let rows = execute(&ctx, &sql, "gqe_decimal_avg").unwrap();
    assert_eq!(rows, expected);
    let server = context(Types::Server);
    let twice = "2 * CAST(sum_sales - avg_monthly_sales AS DOUBLE)";
    for (name, sql) in [
        (
            "projected",
            shape(
                &format!("g1, {twice} AS x"),
                INNER,
                "sum_sales - avg_monthly_sales",
            ),
        ),
        (
            "in the filter",
            format!(
                "SELECT g1 FROM ({INNER}) AS t WHERE {twice} > 0.1 ORDER BY sum_sales - \
                 avg_monthly_sales"
            ),
        ),
    ] {
        assert!(plan(&server, &sql).is_err(), "{name}: planned\n{sql}");
    }
}

/// The inner query of QUERY_56 with `select` and `order` (refusal shapes).
fn shape(select: &str, inner: &str, order: &str) -> String {
    format!("SELECT {select} FROM ({inner}) AS t ORDER BY {order}")
}

const INNER: &str = "SELECT g1, g2, m, SUM(price) AS sum_sales, AVG(SUM(price)) OVER (PARTITION \
     BY g1, g2) AS avg_monthly_sales FROM sales GROUP BY g1, g2, m";

/// Everything outside the closed grammar keeps the base refusal; so do the shapes planned with the
/// stored FLOAT64 types (no DECIMAL to sum exactly).
#[test]
fn other_window_average_keys_are_refused() {
    let server = context(Types::Server);
    let mut cases: Vec<(&str, &SessionContext, String)> = vec![];
    let physical = context(Types::Physical);
    cases.push(("physical types", &physical, QUERY_56.to_string()));
    cases.push(("physical types, query_42", &physical, QUERY_42.to_string()));
    let inner_order = "SELECT g1, g2, m, SUM(price) AS sum_sales, AVG(SUM(price)) OVER (PARTITION \
         BY g1, g2 ORDER BY m) AS avg_monthly_sales FROM sales GROUP BY g1, g2, m";
    let inner_div = "SELECT g1, m / 2 AS h, SUM(price) AS sum_sales, AVG(SUM(price)) OVER \
         (PARTITION BY g1) AS avg_monthly_sales FROM sales GROUP BY g1, m / 2";
    let inner_dec = "SELECT g1, price AS p, SUM(price) AS sum_sales, AVG(SUM(price)) OVER \
         (PARTITION BY g1) AS avg_monthly_sales FROM sales GROUP BY g1, price";
    let inner_max = "SELECT g1, g2, m, SUM(price) AS sum_sales, AVG(MAX(price)) OVER (PARTITION \
         BY g1, g2) AS avg_monthly_sales FROM sales GROUP BY g1, g2, m";
    let inner_int = "SELECT g1, g2, SUM(m) AS sum_sales, AVG(SUM(m)) OVER (PARTITION BY g1) AS \
         avg_monthly_sales FROM sales GROUP BY g1, g2";
    let inner_rollup = "SELECT g1, g2, SUM(price) AS sum_sales, AVG(SUM(price)) OVER (PARTITION \
         BY g1) AS avg_monthly_sales FROM sales GROUP BY ROLLUP (g1, g2)";
    for (name, sql) in [
        (
            "AVG - SUM",
            shape("g1", INNER, "avg_monthly_sales - sum_sales"),
        ),
        (
            "2 * (SUM - AVG)",
            shape("g1", INNER, "2 * (sum_sales - avg_monthly_sales)"),
        ),
        (
            "SUM + AVG",
            shape("g1", INNER, "sum_sales + avg_monthly_sales"),
        ),
        ("SUM - SUM", shape("g1", INNER, "sum_sales - sum_sales / 2")),
        (
            "the key as a RANK key",
            format!(
                "SELECT g1, rank() OVER (ORDER BY sum_sales - avg_monthly_sales) AS r FROM \
                 ({INNER}) AS t"
            ),
        ),
        (
            "the key as a grouping key",
            format!(
                "SELECT sum_sales - avg_monthly_sales AS d, count(*) AS c FROM ({INNER}) AS t \
                 GROUP BY sum_sales - avg_monthly_sales ORDER BY d"
            ),
        ),
        (
            "an ordered window AVG",
            shape("g1", inner_order, "sum_sales - avg_monthly_sales"),
        ),
        (
            "an integer division grouping key",
            shape("g1", inner_div, "sum_sales - avg_monthly_sales"),
        ),
        (
            "a DECIMAL grouping key",
            shape("g1", inner_dec, "sum_sales - avg_monthly_sales"),
        ),
        (
            "the AVG of a MAX",
            shape("g1", inner_max, "sum_sales - avg_monthly_sales"),
        ),
        (
            "an INTEGER SUM",
            shape("g1", inner_int, "sum_sales - avg_monthly_sales"),
        ),
        (
            "grouping sets",
            shape("g1", inner_rollup, "sum_sales - avg_monthly_sales"),
        ),
        (
            "a cast of the key to DECIMAL in the filter",
            format!(
                "SELECT g1 FROM ({INNER}) AS t WHERE CAST(sum_sales - avg_monthly_sales AS \
                 DECIMAL(10, 1)) > 0 ORDER BY sum_sales - avg_monthly_sales"
            ),
        ),
        (
            "the key compared with a column",
            format!(
                "SELECT g1 FROM ({INNER}) AS t WHERE sum_sales - avg_monthly_sales > m ORDER BY \
                 sum_sales - avg_monthly_sales"
            ),
        ),
        (
            "a ratio over the SUM",
            format!(
                "SELECT g1 FROM ({INNER}) AS t WHERE CAST(avg_monthly_sales AS DOUBLE) / \
                 CAST(sum_sales AS DOUBLE) > 0.1 ORDER BY sum_sales - avg_monthly_sales"
            ),
        ),
    ] {
        cases.push((name, &server, sql));
    }
    for (name, ctx, sql) in &cases {
        let outcome = plan(ctx, sql);
        assert!(outcome.is_err(), "{name}: planned\n{sql}");
    }
}
