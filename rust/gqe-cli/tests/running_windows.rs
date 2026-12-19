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

//! F34: running windows (experiment/design/F34-Q46-RUNNING-WINDOWS.md).
//!
//! Prod-DS query_46 sums DECIMAL(7,2) prices per (item, day) of two channels, takes their running
//! SUM per item ordered by day, FULL joins the channels on (item, day), takes the running MAX of
//! both and keeps the rows whose web maximum exceeds the store maximum. DuckDB computes all of it
//! exactly; GQE stores a rule-L1 DECIMAL as a DOUBLE, so FLOAT64 sums break ties (0.10 + 0.20 >
//! 0.30). The trigger is a semantic plan shape, never a query's identity or text: a running SUM,
//! MIN or MAX (`UNBOUNDED PRECEDING` to `CURRENT ROW`) whose argument is a SUM of stored DECIMALs
//! reached through projections, aliases, filters, joins of any type and running windows. Then each
//! SUM is the checked exact sum K of the scaled integers (`gqe_decimal_checked_sum`), the windows
//! run over K (BIGINT), a comparison of two such values compares K, and the outputs are
//! `gqe_decimal_unscale(K, s)`; any other consumer keeps the base plan, which gqe-cli refuses.
//! Running windows of integers, DATE and TIMESTAMP keep their plans; DOUBLE values, other frames,
//! DISTINCT and FILTER are refused (gqe-cli's RunningWindow policy). The tables have manifest
//! types, planned as the batch client plans them (server types); DataFusion executes the
//! serialized plans that GQE would receive, and the rows must be DuckDB 1.5.6's
//! (`$SP/f34/oracle/oracle.py`).

use std::sync::Arc;

use datafusion::arrow::array::{
    ArrayRef, Date32Array, Decimal128Array, Float64Array, Int32Array, RecordBatch, StringArray,
};
use datafusion::arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::common::TableReference;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::datasource::MemTable;
use datafusion::logical_expr::{Expr, ExprSchemable, LogicalPlan};
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_substrait::logical_plan::consumer::from_substrait_plan;
use datafusion_substrait::logical_plan::producer::to_substrait_plan;
use gqe_cli::validate::{gqe_plan, plan_sql};

/// A column's source type in the load manifest.
#[derive(Clone, Copy)]
enum Col {
    Varchar,
    Integer,
    Date,
    Double,
    /// A rule-L1 DECIMAL(p, s), stored as DOUBLE.
    Money(u8, u8),
}

use Col::{Date, Double, Integer, Money, Varchar};

type Table = (&'static str, &'static [(&'static str, Col)]);

const TABLES: [Table; 4] = [
    (
        "web",
        &[("w_item", Varchar), ("w_day", Date), ("w_price", Money(7, 2))],
    ),
    (
        "store",
        &[("s_item", Varchar), ("s_day", Date), ("s_price", Money(7, 2))],
    ),
    (
        "nums",
        &[
            ("n_g", Varchar),
            ("n_k", Integer),
            ("n_v", Integer),
            ("n_d", Date),
            ("n_x", Double),
            ("n_m", Money(7, 2)),
        ],
    ),
    // F34 r2: a DECIMAL of another scale, for comparisons of unequal scales.
    (
        "costs",
        &[("c_item", Varchar), ("c_day", Date), ("c_cost", Money(9, 3))],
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
                    let plain = |t: &str| (t.to_string(), t.to_string(), format!("\\\"{name}\\\""), "null");
                    let (duckdb, gqe, export, rule) = match col {
                        Varchar => plain("VARCHAR"),
                        Integer => plain("INTEGER"),
                        Date => plain("DATE"),
                        Double => plain("DOUBLE"),
                        Money(p, s) => (
                            format!("DECIMAL({p},{s})"),
                            "DOUBLE".to_string(),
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
                (Date, _) => DataType::Date32,
                (Double, _) => DataType::Float64,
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

/// DataFusion's own optimized plan of `sql`.
fn optimized(ctx: &SessionContext, sql: &str) -> LogicalPlan {
    runtime()
        .block_on(async { plan_sql(ctx, sql).await?.into_optimized_plan() })
        .unwrap()
}

fn refusal(ctx: &SessionContext, sql: &str) -> String {
    match plan(ctx, sql) {
        Ok(plan) => panic!("planned: {sql}\n{}", plan.display_indent()),
        Err(error) => error.to_string(),
    }
}

// ------------------------------------------------------------------------------------------------
// The rows (`$SP/f34/oracle/oracle.py`).

#[derive(Clone, Copy)]
enum V {
    S(&'static str),
    I(i32),
    /// Days since 1970-01-01.
    Day(i32),
    F(f64),
    /// The integer of a DECIMAL of scale 2 (cents).
    D(i128),
    Null,
}

use V::{D, Day, F, I, Null, S};

/// 2000-01-01 .. 2000-01-04.
const D1: V = Day(10957);
const D2: V = Day(10958);
const D3: V = Day(10959);
const D4: V = Day(10960);

const WEB: [[V; 3]; 7] = [
    [S("iA"), D1, D(10)],
    [S("iA"), D2, D(20)],
    [S("iA"), D4, D(100)],
    [S("iB"), D1, D(500)],
    [S("iB"), D2, Null],
    [S("iB"), D3, D(400)],
    [S("iB"), D3, D(0)],
];

const STORE: [[V; 3]; 6] = [
    [S("iA"), D2, D(30)],
    [S("iA"), D3, D(5)],
    [S("iA"), D4, D(95)],
    [S("iB"), D1, D(100)],
    [S("iB"), D2, D(700)],
    [S("iC"), D1, D(200)],
];

const NUMS: [[V; 6]; 7] = [
    [S("a"), I(1), Null, Null, F(1.5), D(10)],
    [S("a"), I(2), I(5), D2, F(2.5), D(20)],
    [S("a"), I(3), Null, D1, Null, Null],
    [S("a"), I(4), I(-3), Null, F(0.5), D(30)],
    [Null, I(1), I(7), D3, F(1.0), D(100)],
    [Null, I(2), Null, Null, F(2.0), Null],
    [S("b"), I(1), Null, Null, Null, Null],
];

const COSTS: [[V; 3]; 3] = [
    [S("iA"), D1, D(100)],
    [S("iA"), D2, D(200)],
    [S("iB"), D1, D(5000)],
];

fn rows(table: &str) -> Vec<&'static [V]> {
    match table {
        "web" => WEB.iter().map(|r| &r[..]).collect(),
        "store" => STORE.iter().map(|r| &r[..]).collect(),
        "nums" => NUMS.iter().map(|r| &r[..]).collect(),
        "costs" => COSTS.iter().map(|r| &r[..]).collect(),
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
                let values = rows.iter().map(|r| r[c]);
                match schema.field(c).data_type() {
                    DataType::Int32 => Arc::new(Int32Array::from(
                        values
                            .map(|v| match v {
                                I(v) => Some(v),
                                _ => None,
                            })
                            .collect::<Vec<_>>(),
                    )),
                    DataType::Date32 => Arc::new(Date32Array::from(
                        values
                            .map(|v| match v {
                                Day(v) => Some(v),
                                _ => None,
                            })
                            .collect::<Vec<_>>(),
                    )),
                    DataType::Float64 => Arc::new(Float64Array::from(
                        values
                            .map(|v| match v {
                                F(v) => Some(v),
                                _ => None,
                            })
                            .collect::<Vec<_>>(),
                    )),
                    DataType::Decimal128(p, s) => Arc::new(
                        Decimal128Array::from(
                            values
                                .map(|v| match v {
                                    D(v) => Some(v),
                                    _ => None,
                                })
                                .collect::<Vec<_>>(),
                        )
                        .with_precision_and_scale(*p, *s)
                        .unwrap(),
                    ),
                    _ => Arc::new(StringArray::from(
                        values
                            .map(|v| match v {
                                S(v) => Some(v),
                                _ => None,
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
/// executed by DataFusion: `|`-joined, NULL for SQL NULL, in the returned order.
fn execute(ctx: &SessionContext, sql: &str) -> datafusion::common::Result<Vec<String>> {
    runtime().block_on(async {
        let plan = gqe_plan(plan_sql(ctx, sql).await?)?;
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

/// The types of the arguments of the running SUM, MIN and MAX windows of `plan`, and of the
/// operands of the comparisons in its filters.
fn running_types(plan: &LogicalPlan) -> (Vec<DataType>, Vec<DataType>) {
    let (mut arguments, mut compared) = (vec![], vec![]);
    plan.apply(|node| {
        match node {
            LogicalPlan::Window(w) => {
                for e in &w.window_expr {
                    let Expr::WindowFunction(f) = e.clone().unalias() else {
                        continue;
                    };
                    if matches!(f.fun.name(), "sum" | "min" | "max")
                        && !f.params.order_by.is_empty()
                    {
                        arguments.push(f.params.args[0].get_type(w.input.schema()).unwrap());
                    }
                }
            }
            LogicalPlan::Filter(filter) => {
                if let Expr::BinaryExpr(b) = &filter.predicate {
                    compared.push(b.left.get_type(filter.input.schema()).unwrap());
                    compared.push(b.right.get_type(filter.input.schema()).unwrap());
                }
            }
            _ => {}
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .unwrap();
    (arguments, compared)
}

// ------------------------------------------------------------------------------------------------
// The queries.

const FRAME: &str = "ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW";

/// Prod-DS query_46's shape on [`TABLES`] with the filter `cmp` and the outputs `select`.
fn query_46(select: &str, cmp: &str) -> String {
    format!(
        "WITH web_v1 AS (SELECT w_item AS item, w_day AS d, sum(sum(w_price)) OVER (PARTITION BY \
         w_item ORDER BY w_day {FRAME}) AS cume FROM web GROUP BY w_item, w_day), store_v1 AS \
         (SELECT s_item AS item, s_day AS d, sum(sum(s_price)) OVER (PARTITION BY s_item ORDER BY \
         s_day {FRAME}) AS cume FROM store GROUP BY s_item, s_day) SELECT {select} FROM (SELECT \
         item, d, web_sales, store_sales, max(web_sales) OVER (PARTITION BY item ORDER BY d \
         {FRAME}) AS wc, max(store_sales) OVER (PARTITION BY item ORDER BY d {FRAME}) AS sc FROM \
         (SELECT CASE WHEN w.item IS NOT NULL THEN w.item ELSE s.item END AS item, CASE WHEN \
         w.d IS NOT NULL THEN w.d ELSE s.d END AS d, w.cume AS web_sales, s.cume AS store_sales \
         FROM web_v1 AS w FULL JOIN store_v1 AS s ON (w.item = s.item AND w.d = s.d)) AS x) AS y \
         {cmp} ORDER BY item, d"
    )
}

/// DuckDB 1.5.6's rows; the lowered DECIMAL sums print as their DOUBLE (RN(K / 100)). With
/// FLOAT64 sums iA's 2000-01-02 (0.1 + 0.2 > 0.3) would pass `>` too.
const GREATER: [&str; 2] = ["iB|2000-01-01|5.0|1.0|5.0|1.0", "iB|2000-01-03|9.0|NULL|9.0|8.0"];

const AT_LEAST: [&str; 4] = [
    "iA|2000-01-02|0.3|0.3|0.3|0.3",
    "iA|2000-01-04|1.3|1.3|1.3|1.3",
    "iB|2000-01-01|5.0|1.0|5.0|1.0",
    "iB|2000-01-03|9.0|NULL|9.0|8.0",
];

const EQUAL: [&str; 2] = ["iA|2000-01-02|0.3|0.3", "iA|2000-01-04|1.3|1.3"];

/// Every row: the FULL join's NULL-extended sums, carried forward by the running MAX.
const ALL: [&str; 8] = [
    "iA|2000-01-01|0.1|NULL|0.1|NULL",
    "iA|2000-01-02|0.3|0.3|0.3|0.3",
    "iA|2000-01-03|NULL|0.35|0.3|0.35",
    "iA|2000-01-04|1.3|1.3|1.3|1.3",
    "iB|2000-01-01|5.0|1.0|5.0|1.0",
    "iB|2000-01-02|5.0|8.0|5.0|8.0",
    "iB|2000-01-03|9.0|NULL|9.0|8.0",
    "iC|2000-01-01|NULL|2.0|NULL|2.0",
];

/// Running windows of integers and DATEs (no lowering): an all-NULL prefix, NULLs carried
/// forward, a NULL partition key, the default RANGE frame.
const INTEGERS: &str = "SELECT n_g, n_k, sum(n_v) OVER (PARTITION BY n_g ORDER BY n_k ROWS \
     BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS s, max(n_v) OVER (PARTITION BY n_g ORDER BY \
     n_k) AS m, min(n_d) OVER (PARTITION BY n_g ORDER BY n_k ROWS BETWEEN UNBOUNDED PRECEDING AND \
     CURRENT ROW) AS md FROM nums ORDER BY n_g NULLS LAST, n_k";

const INTEGER_ROWS: [&str; 7] = [
    "a|1|NULL|NULL|NULL",
    "a|2|5|5|2000-01-02",
    "a|3|5|5|2000-01-01",
    "a|4|2|5|2000-01-01",
    "b|1|NULL|NULL|NULL",
    "NULL|1|7|7|2000-01-03",
    "NULL|2|7|7|2000-01-03",
];

/// Without PARTITION BY, ordered by two keys (one a NULL string).
const WHOLE_INPUT: &str = "SELECT n_k, max(n_v) OVER (ORDER BY n_k, n_g ROWS BETWEEN UNBOUNDED \
     PRECEDING AND CURRENT ROW) AS m FROM nums WHERE n_g = 'a' OR n_g IS NULL ORDER BY n_k, n_g";

const WHOLE_INPUT_ROWS: [&str; 6] = ["1|NULL", "1|7", "2|7", "2|7", "3|7", "4|7"];

#[test]
fn query_46_runs_exactly_as_in_duckdb() {
    let ctx = data_context();
    for (cmp, select, expected) in [
        ("WHERE wc > sc", "*", &GREATER[..]),
        ("WHERE wc >= sc", "*", &AT_LEAST[..]),
        ("WHERE wc = sc", "item, d, wc, sc", &EQUAL[..]),
        ("", "*", &ALL[..]),
    ] {
        let sql = query_46(select, cmp);
        let rows = execute(&ctx, &sql).unwrap_or_else(|e| panic!("{cmp}: {e}"));
        assert_eq!(rows, expected, "{cmp}");
    }
    for (sql, expected) in [(INTEGERS, &INTEGER_ROWS[..]), (WHOLE_INPUT, &WHOLE_INPUT_ROWS[..])] {
        assert_eq!(execute(&ctx, sql).unwrap(), expected, "{sql}");
    }
}

/// The lowered plan: checked exact sums, running windows over BIGINT K, the comparison of two K,
/// RN(K / 100) outputs.
#[test]
fn query_46_windows_and_comparison_run_over_exact_integers() {
    let ctx = context(Types::Server);
    let sql = query_46("*", "WHERE wc > sc");
    let lowered = plan(&ctx, &sql).unwrap_or_else(|e| panic!("{e}"));
    let text = lowered.display_indent().to_string();
    for function in [
        "gqe_decimal_scale",
        "gqe_decimal_checked_sum",
        "gqe_decimal_unscale",
    ] {
        assert!(text.contains(function), "{function} missing:\n{text}");
    }
    let (arguments, compared) = running_types(&lowered);
    assert_eq!(arguments, vec![DataType::Int64; 4], "{text}");
    assert_eq!(compared, vec![DataType::Int64; 2], "{text}");
    let outputs: Vec<DataType> = lowered
        .schema()
        .fields()
        .iter()
        .map(|f| f.data_type().clone())
        .collect();
    assert_eq!(
        outputs,
        vec![
            DataType::Utf8,
            DataType::Date32,
            DataType::Float64,
            DataType::Float64,
            DataType::Float64,
            DataType::Float64
        ],
        "{text}"
    );
}

/// Integer and DATE running windows keep DataFusion's plan byte for byte.
#[test]
fn integer_running_windows_keep_their_plans() {
    let ctx = context(Types::Server);
    for sql in [INTEGERS, WHOLE_INPUT] {
        let planned = plan(&ctx, sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
        assert_eq!(
            planned.display_indent().to_string(),
            optimized(&ctx, sql).display_indent().to_string(),
            "{sql}"
        );
    }
}

/// Everything else with a running SUM, MIN or MAX is refused: DOUBLE and DECIMAL values that are
/// no SUM of stored DECIMALs (decision (b)), other frames, DISTINCT, a lowered value in another
/// consumer (an arithmetic output, a comparison with a literal) and query_46 over the stored
/// FLOAT64 types.
#[test]
fn other_running_windows_are_refused() {
    let server = context(Types::Server);
    let physical = context(Types::Physical);
    let running = "GQE supports running windows only";
    let cases: Vec<(&str, &SessionContext, String)> = vec![
        (
            "a DOUBLE SUM",
            &server,
            format!("SELECT n_k, sum(n_x) OVER (PARTITION BY n_g ORDER BY n_k {FRAME}) AS s FROM nums"),
        ),
        (
            "a DOUBLE MAX",
            &server,
            "SELECT n_k, max(n_x) OVER (PARTITION BY n_g ORDER BY n_k) AS s FROM nums".to_string(),
        ),
        (
            "a stored DECIMAL, no SUM",
            &server,
            format!("SELECT n_k, sum(n_m) OVER (PARTITION BY n_g ORDER BY n_k {FRAME}) AS s FROM nums"),
        ),
        (
            "a MIN of a stored DECIMAL",
            &server,
            "SELECT n_k, min(n_m) OVER (PARTITION BY n_g ORDER BY n_k) AS s FROM nums".to_string(),
        ),
        (
            "one row preceding",
            &server,
            "SELECT n_k, sum(n_v) OVER (PARTITION BY n_g ORDER BY n_k ROWS BETWEEN 1 PRECEDING AND \
             CURRENT ROW) AS s FROM nums"
                .to_string(),
        ),
        (
            "up to the end",
            &server,
            "SELECT n_k, max(n_v) OVER (PARTITION BY n_g ORDER BY n_k ROWS BETWEEN UNBOUNDED \
             PRECEDING AND UNBOUNDED FOLLOWING) AS s FROM nums"
                .to_string(),
        ),
        (
            "an arithmetic output of the lowered values",
            &server,
            query_46("item, d, wc - sc AS gap", "WHERE wc > sc"),
        ),
        (
            "a comparison with a literal",
            &server,
            query_46("*", "WHERE wc > 1"),
        ),
        (
            "the stored FLOAT64 types",
            &physical,
            query_46("*", "WHERE wc > sc"),
        ),
    ];
    for (name, ctx, sql) in &cases {
        let error = refusal(ctx, sql);
        assert!(error.contains(running), "{name}: refused for another reason:\n{error}");
    }
}

/// Running AVG and COUNT are not F34's: they keep DataFusion's plan (the engine refuses them).
#[test]
fn running_avg_and_count_keep_the_base_plan() {
    let ctx = context(Types::Server);
    for sql in [
        "SELECT n_k, avg(n_v) OVER (PARTITION BY n_g ORDER BY n_k) AS a FROM nums",
        "SELECT n_k, count(n_v) OVER (PARTITION BY n_g ORDER BY n_k) AS c FROM nums",
    ] {
        let planned = plan(&ctx, sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
        assert_eq!(
            planned.display_indent().to_string(),
            optimized(&ctx, sql).display_indent().to_string(),
            "{sql}"
        );
    }
}

/// F34 r2 (Codex review-f34-r1): an integer running window reads only values without an
/// aggregate in their lineage (an unchecked grouped SUM(BIGINT) wraps in INT64 before the window
/// sees it; a COUNT is refused alike; r3: every window but a running SUM, MIN or MAX counts as an
/// aggregate, those are followed to their arguments), and a lowered or running value is
/// read only by a running window, an equal-scale comparison of two, a sort key or the output
/// (a DOUBLE cast or quotient of running sums keeps NaN and rounding semantics that GQE does not
/// share with DuckDB). DATE running windows over a grouped MAX stay admitted.
#[test]
fn running_windows_over_aggregates_and_other_consumers_are_refused() {
    let server = context(Types::Server);
    let running = "GQE supports running windows only";
    let window = format!("OVER (PARTITION BY n_g ORDER BY n_k {FRAME})");
    let web = format!("OVER (PARTITION BY w_item ORDER BY w_day {FRAME})");
    let costs = query_46("*", "WHERE wc > sc")
        .replace("s_item", "c_item")
        .replace("s_day", "c_day")
        .replace("s_price", "c_cost")
        .replace("FROM store", "FROM costs");
    // The computed sort key keeps G-CF's refusal (decided before F34).
    let sort_key = "GQE does not support a computed sort key";
    let cases: Vec<(&str, String)> = vec![
        (
            "a running MIN of a grouped integer SUM",
            format!("SELECT n_g, n_k, min(sum(n_v)) {window} AS s FROM nums GROUP BY n_g, n_k"),
        ),
        (
            "a running SUM of a grouped integer SUM",
            format!("SELECT n_g, n_k, sum(sum(n_v)) {window} AS s FROM nums GROUP BY n_g, n_k"),
        ),
        (
            "a running MAX of a COUNT",
            format!("SELECT n_g, n_k, max(count(*)) {window} AS s FROM nums GROUP BY n_g, n_k"),
        ),
        (
            "a running MAX of a running SUM of a grouped SUM",
            format!(
                "SELECT n_g, n_k, max(s) {window} AS m FROM (SELECT n_g, n_k, sum(sum(n_v)) \
                 {window} AS s FROM nums GROUP BY n_g, n_k) AS x"
            ),
        ),
        // r3 (Codex review-f34r2-f35-r1): a partition-only SUM window is an unchecked INT64
        // aggregate (ClickBench min(daily) over sum(watchid) OVER (PARTITION BY userid, date)).
        (
            "a running MIN of a partition-only integer SUM window",
            format!(
                "SELECT n_k, min(d) {window} AS lo FROM (SELECT n_g, n_k, sum(n_v) OVER \
                 (PARTITION BY n_g, n_d) AS d FROM nums) AS x"
            ),
        ),
        // r3b (Codex review-f34r3-f35-r2): the same partition-only SUM as an ORDER BY key (the
        // wrapped day sums reverse the order of a running MIN(watchid)), and a grouped SUM.
        (
            "a running MIN ordered by a partition-only integer SUM window",
            format!(
                "SELECT n_k, min(n_k) OVER (PARTITION BY n_g ORDER BY d, n_k {FRAME}) AS lo FROM \
                 (SELECT n_g, n_k, sum(n_v) OVER (PARTITION BY n_g, n_d) AS d FROM nums) AS x"
            ),
        ),
        (
            "a running MIN ordered by a grouped integer SUM",
            format!(
                "SELECT n_g, n_d, min(n_d) OVER (PARTITION BY n_g ORDER BY sum(n_v), n_d {FRAME}) \
                 AS lo FROM nums GROUP BY n_g, n_d"
            ),
        ),
        (
            "a running MAX of a RANK",
            format!(
                "SELECT n_k, max(r) {window} AS hi FROM (SELECT n_g, n_k, rank() OVER (PARTITION \
                 BY n_g ORDER BY n_v) AS r FROM nums) AS x"
            ),
        ),
        (
            "a DOUBLE quotient of running sums below a filter",
            format!(
                "SELECT d FROM (SELECT w_day AS d, CAST(sum(sum(w_price)) {web} AS DOUBLE) / \
                 CAST(sum(sum(w_price)) {web} AS DOUBLE) AS r FROM web GROUP BY w_item, w_day \
                 ORDER BY d LIMIT 2) AS a WHERE r > 0"
            ),
        ),
        (
            "a DOUBLE cast of a running sum",
            format!(
                "SELECT w_item, w_day, CAST(sum(sum(w_price)) {web} AS DOUBLE) AS c FROM web \
                 GROUP BY w_item, w_day"
            ),
        ),
        (
            "a comparison of DOUBLE casts",
            query_46("*", "WHERE CAST(wc AS DOUBLE) > CAST(sc AS DOUBLE)"),
        ),
        ("a comparison of unequal scales", costs),
        (
            "a sort key over arithmetic of running sums",
            query_46("item, d, wc", "WHERE wc > sc")
                .replace("ORDER BY item, d", "ORDER BY wc - sc, item, d"),
        ),
    ];
    let mut planned = vec![];
    for (name, sql) in &cases {
        let expected = match name.starts_with("a sort key") {
            true => sort_key,
            false => running,
        };
        match plan(&server, sql) {
            Ok(p) => planned.push(format!("{name}: planned\n{}", p.display_indent())),
            Err(e) if e.to_string().contains(expected) => {}
            Err(e) => planned.push(format!("{name}: refused for another reason: {e}")),
        }
    }
    assert!(planned.is_empty(), "{}", planned.join("\n"));
    // Controls: plain integers (INTEGERS, WHOLE_INPUT above), a running MAX of a running SUM of
    // plain integers (checked loudly in BIGINT; corpus P1) and a DATE MIN of a grouped MAX.
    for sql in [
        format!(
            "SELECT n_g, n_k, max(s) {window} AS m FROM (SELECT n_g, n_k, sum(n_v) {window} AS s \
             FROM nums) AS x"
        ),
        format!("SELECT n_g, n_k, min(max(n_d)) {window} AS m FROM nums GROUP BY n_g, n_k"),
    ] {
        plan(&server, &sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
}
