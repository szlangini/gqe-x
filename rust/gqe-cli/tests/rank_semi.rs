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

//! F35 (experiment/design/F35-Q34.md): a RANK over an exact DECIMAL sum whose aggregate reads a
//! semi or anti join. Prod-DS query_34 ranks `sum(ss_net_profit)` per ROLLUP level of an aggregate
//! over `s_state IN (SELECT ...)`; DataFusion decorrelates the IN to a LeftSemi join (NOT EXISTS
//! to a LeftAnti join), whose output is its left input's rows and columns. F22a/F28a rank the
//! exact sums K of stored DECIMALs, but their summand tracers stopped at any join that is not
//! left || right, so the RANK fell back to the base, which refuses the DOUBLE key. The rows must be
//! DuckDB 1.5.6's (`$SP/f35/oracle.py`): each query has a tie that FLOAT64 sums break.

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
    /// A rule-L1 DECIMAL(p, s), stored as DOUBLE.
    Money(u8, u8),
}

use Col::{Integer, Money, Varchar};

type Table = (&'static str, &'static [(&'static str, Col)]);

const TABLES: [Table; 2] = [
    (
        "sales",
        &[
            ("s_g", Varchar),
            ("s_c", Varchar),
            ("s_k", Integer),
            ("s_p", Money(7, 2)),
            ("s_x", Money(7, 2)),
        ],
    ),
    ("keep", &[("k_k", Integer)]),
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
                    let plain = |t: &str| {
                        (
                            t.to_string(),
                            t.to_string(),
                            format!("\\\"{name}\\\""),
                            "null",
                        )
                    };
                    let (duckdb, gqe, export, rule) = match col {
                        Varchar => plain("VARCHAR"),
                        Integer => plain("INTEGER"),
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

fn refusal(ctx: &SessionContext, sql: &str) -> String {
    match plan(ctx, sql) {
        Ok(plan) => panic!("planned: {sql}\n{}", plan.display_indent()),
        Err(error) => error.to_string(),
    }
}

// ------------------------------------------------------------------------------------------------
// The rows (`$SP/f35/oracle.py`).

#[derive(Clone, Copy)]
enum V {
    S(&'static str),
    I(i32),
    /// The integer of a DECIMAL of scale 2 (cents).
    D(i128),
    Null,
}

use V::{D, I, Null, S};

/// Groups a and b (and e and f) tie at 0.30 in DuckDB; FLOAT64 sums give 0.1 + 0.2 > 0.3. `s_x`
/// (0.00) is F35 r3's second SUM of F32's sort key.
const SALES: [[V; 5]; 9] = [
    [S("a"), S("x"), I(1), D(10), D(0)],
    [S("a"), S("y"), I(2), D(20), D(0)],
    [S("b"), S("x"), I(3), D(30), D(0)],
    [S("c"), S("x"), I(4), D(50), D(0)],
    [S("c"), S("x"), I(4), Null, D(0)],
    [S("c"), S("y"), I(9), D(40), D(0)],
    [S("e"), S("x"), I(6), D(10), D(0)],
    [S("e"), S("y"), I(7), D(20), D(0)],
    [S("f"), S("x"), I(8), D(30), D(0)],
];

const KEEP: [[V; 1]; 4] = [[I(1)], [I(2)], [I(3)], [I(4)]];

fn rows(table: &str) -> Vec<&'static [V]> {
    match table {
        "sales" => SALES.iter().map(|r| &r[..]).collect(),
        "keep" => KEEP.iter().map(|r| &r[..]).collect(),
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

/// The lowered plan ranks the checked exact sums.
fn assert_lowered(ctx: &SessionContext, sql: &str) {
    let lowered = plan(ctx, sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
    let text = lowered.display_indent().to_string();
    for function in ["gqe_decimal_checked_sum", "gqe_decimal_unscale"] {
        assert!(text.contains(function), "{function} missing:\n{text}");
    }
}

const SEMI: &str = "SELECT s_g, sum(s_p) AS t, rank() OVER (ORDER BY sum(s_p) DESC) AS r FROM sales \
     WHERE s_k IN (SELECT k_k FROM keep) GROUP BY s_g ORDER BY r, s_g";

const ANTI: &str = "SELECT s_g, sum(s_p) AS t, rank() OVER (ORDER BY sum(s_p) DESC) AS r FROM sales \
     WHERE NOT EXISTS (SELECT 1 FROM keep WHERE k_k = s_k) GROUP BY s_g ORDER BY r, s_g";

/// query_34's shape: ROLLUP, GROUPING(), the RANK per level, COUNT(DISTINCT), an IN subquery.
const ROLLUP: &str = "SELECT sum(s_p) AS t, s_g, s_c, grouping(s_g) + grouping(s_c) AS h, rank() \
     OVER (PARTITION BY grouping(s_g) + grouping(s_c), CASE WHEN grouping(s_c) = 0 THEN s_g END \
     ORDER BY sum(s_p) DESC) AS r, count(DISTINCT s_k) AS n FROM sales WHERE s_k IN (SELECT k_k \
     FROM keep) GROUP BY ROLLUP (s_g, s_c) ORDER BY h, s_g, s_c, r";

/// DuckDB 1.5.6: a and b tie (FLOAT64: rank 2 and 3); the sums print as RN(K / 100).
const SEMI_ROWS: [&str; 3] = ["c|0.5|1", "a|0.3|2", "b|0.3|2"];

const ANTI_ROWS: [&str; 3] = ["c|0.4|1", "e|0.3|2", "f|0.3|2"];

const ROLLUP_ROWS: [&str; 8] = [
    "0.1|a|x|0|2|1",
    "0.2|a|y|0|1|1",
    "0.3|b|x|0|1|1",
    "0.5|c|x|0|1|1",
    "0.3|a|NULL|1|2|2",
    "0.3|b|NULL|1|2|1",
    "0.5|c|NULL|1|1|1",
    "1.1|NULL|NULL|2|1|4",
];

#[test]
fn ranks_over_sums_above_semi_and_anti_joins_are_exact() {
    let planning = context(Types::Server);
    let data = data_context();
    let mut failures = vec![];
    for (sql, expected) in [
        (SEMI, &SEMI_ROWS[..]),
        (ANTI, &ANTI_ROWS[..]),
        (ROLLUP, &ROLLUP_ROWS[..]),
    ] {
        if let Err(e) = plan(&planning, sql) {
            failures.push(format!("{sql}: {e}"));
            continue;
        }
        assert_lowered(&planning, sql);
        assert_eq!(
            execute(&data, sql).unwrap_or_else(|e| panic!("{sql}: {e}")),
            expected,
            "{sql}"
        );
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Over the stored FLOAT64 types there is no exact sum: the base refusal stays.
#[test]
fn physical_types_keep_the_refusal() {
    let physical = context(Types::Physical);
    for sql in [SEMI, ANTI, ROLLUP] {
        let error = refusal(&physical, sql);
        assert!(
            error.contains("GQE supports ordered windows only"),
            "{sql}: {error}"
        );
    }
}

/// F35 r2 (Codex review-f34r2-f35-r1): the semi/anti join passes the exact sums only if the
/// query has none of the shapes whose join has other semantics (`semi_anti::unsound_source`: NOT
/// IN, a negated IN, a correlated subquery over an ungrouped aggregate), and no projection over
/// those sums drops their lineage for a later filter (a DOUBLE quotient of two zero sums is NaN,
/// which DuckDB orders above every number and cuDF's comparison does not).
#[test]
fn unsound_sources_and_unchecked_consumers_keep_the_refusal() {
    let planning = context(Types::Server);
    let ranked = |filter: &str| {
        format!(
            "SELECT s_g, sum(s_p) AS t, rank() OVER (ORDER BY sum(s_p) DESC) AS r FROM sales \
             WHERE {filter} GROUP BY s_g ORDER BY r, s_g"
        )
    };
    let cases = [
        // An anti join without NULL awareness: a NULL k_k empties DuckDB's result.
        ("NOT IN", ranked("s_k NOT IN (SELECT k_k FROM keep)")),
        ("a negated IN", ranked("(s_k IN (SELECT k_k FROM keep)) = FALSE")),
        // Decorrelation groups keep by k_k and loses the row of count(*) = 0.
        (
            "a correlated EXISTS over an ungrouped aggregate",
            ranked("EXISTS (SELECT count(*) FROM keep WHERE k_k = s_k HAVING count(*) = 0)"),
        ),
        (
            "a DOUBLE quotient of ranked sums below a filter",
            "SELECT s_g, r FROM (SELECT s_g, rank() OVER (ORDER BY sum(s_p)) AS r, CAST(sum(s_p) \
             AS DOUBLE) / CAST(sum(s_p) AS DOUBLE) AS v FROM sales WHERE s_k IN (SELECT k_k FROM \
             keep) GROUP BY s_g ORDER BY r, s_g LIMIT 10) AS x WHERE v > 0"
                .to_string(),
        ),
    ];
    let planned: Vec<String> = cases
        .iter()
        .filter_map(|(what, sql)| {
            plan(&planning, sql)
                .ok()
                .map(|p| format!("{what}: planned\n{}", p.display_indent()))
        })
        .collect();
    assert!(planned.is_empty(), "{}", planned.join("\n"));
}

/// F35 r3 (Codex review-f34r3-f35-r2 major 1): F32's exact final sort over sums above a semi join
/// keeps its lowering when the output also reads a plain DOUBLE cast of one SUM (never NaN, the
/// value of DuckDB's cast) that nothing but the output reads; a quotient of lowered sums, or the
/// cast as a sort key, is refused loudly instead of falling back to the FLOAT64 sums. DuckDB 1.5.6: a and b tie at
/// 0.30; FLOAT64 sums give a 0.30000000000000004 and sort b first.
#[test]
fn sort_sums_above_semi_joins_keep_output_casts_and_refuse_quotients() {
    let planning = context(Types::Server);
    let data = data_context();
    let sorted = |extra: &str| {
        format!(
            "SELECT s_g, COALESCE(sum(s_p), 0) + COALESCE(sum(s_x), 0) AS t{extra} FROM sales WHERE \
             s_k IN (SELECT k_k FROM keep) GROUP BY s_g ORDER BY t, s_g LIMIT 2"
        )
    };
    for (sql, expected) in [
        (sorted(""), vec!["a|0.3", "b|0.3"]),
        (
            sorted(", CAST(sum(s_p) AS DOUBLE) AS s"),
            vec!["a|0.3|0.3", "b|0.3|0.3"],
        ),
    ] {
        let lowered = plan(&planning, &sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
        let text = lowered.display_indent().to_string();
        assert!(text.contains("gqe_decimal_checked_sum"), "{sql}: not lowered\n{text}");
        assert_eq!(
            execute(&data, &sql).unwrap_or_else(|e| panic!("{sql}: {e}")),
            expected,
            "{sql}"
        );
    }
    // A quotient (also after the optimizer shares the cast of the sum), and the cast as a sort key
    // (only an output column is admitted).
    // r4 (Codex review-f35-r3 major 2): a quotient that shares the output cast of one or both
    // sums (the optimizer's __common_expr) is refused as loudly as one without it.
    for sql in [
        sorted(", CAST(sum(s_p) AS DOUBLE) / CAST(sum(s_p) AS DOUBLE) AS q"),
        sorted(", CAST(sum(s_p) AS DOUBLE) AS s").replace("ORDER BY t,", "ORDER BY t, s,"),
        sorted(", CAST(sum(s_p) AS DOUBLE) AS s, CAST(sum(s_x) AS DOUBLE) / CAST(sum(s_p) AS DOUBLE) AS q"),
        sorted(", CAST(sum(s_p) AS DOUBLE) AS s, CAST(sum(s_p) AS DOUBLE) / CAST(sum(s_x) AS DOUBLE) AS q"),
        sorted(
            ", CAST(sum(s_p) AS DOUBLE) AS s, CAST(sum(s_x) AS DOUBLE) AS x, CAST(sum(s_x) AS \
             DOUBLE) / CAST(sum(s_p) AS DOUBLE) AS q",
        ),
    ] {
        let error = refusal(&planning, &sql);
        assert!(error.contains("semi or anti join"), "{sql}: {error}");
    }
}

/// F35 r4 (Codex review-f35-r3 major 1): the output-only exception holds only for the cast of a
/// bare lowered SUM. A DOUBLE cast of a CASE that compares a lowered (exact) SUM with another
/// (FLOAT64) one is refused, with and without the outer cast (DuckDB compares two equal sums).
#[test]
fn casts_of_computed_values_above_semi_joins_are_refused() {
    let planning = context(Types::Server);
    let ranked = |v: &str| {
        format!(
            "SELECT s_g, rank() OVER (ORDER BY sum(s_p) DESC) AS r, {v} AS v FROM sales WHERE s_k \
             IN (SELECT k_k FROM keep) GROUP BY s_g ORDER BY r, s_g"
        )
    };
    let case = "CASE WHEN CAST(sum(s_p) AS DOUBLE) > CAST(sum(s_x) AS DOUBLE) THEN 1 ELSE 0 END";
    let planned: Vec<String> = [ranked(&format!("CAST({case} AS DOUBLE)")), ranked(case)]
        .iter()
        .filter_map(|sql| {
            plan(&planning, sql)
                .ok()
                .map(|p| format!("planned: {sql}\n{}", p.display_indent()))
        })
        .collect();
    assert!(planned.is_empty(), "{}", planned.join("\n"));
}
