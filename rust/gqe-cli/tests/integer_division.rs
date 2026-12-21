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

//! F27c (design `F27-RECURSIVE-CTE.md` §9): DuckDB's `/` of two integers is a DOUBLE division
//! (DuckDB 1.5.6: `7 / 2` is 3.5, `1 / 0` inf, `0 / 0` NaN, `NULL / 2` NULL); DataFusion truncates.
//! GQE plans it as `CAST(l AS DOUBLE) / CAST(r AS DOUBLE)`, where the base refused it (G-CF R1, as
//! bi-20's `f.w / 2`).
//!
//! The tests use only the public planning API, so that they run on the base as well (where they
//! fail). Expected rows come from DuckDB 1.5.6 over the same tables and SQL; DuckDB's `nan` is
//! arrow's `NaN`.

use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, Int64Array, RecordBatch, StringArray};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::datasource::MemTable;
use datafusion::logical_expr::LogicalPlan;
use datafusion::prelude::SessionContext;
use gqe_cli::validate::{gqe_plan, plan_sql};

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Runtime::new().unwrap()
}

fn table(ctx: &SessionContext, name: &str, columns: Vec<(&str, DataType, ArrayRef)>) {
    let schema = Arc::new(Schema::new(
        columns
            .iter()
            .map(|(n, t, _)| Field::new(*n, t.clone(), true))
            .collect::<Vec<_>>(),
    ));
    let batch =
        RecordBatch::try_new(schema.clone(), columns.into_iter().map(|c| c.2).collect()).unwrap();
    ctx.register_table(name, Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap()))
        .unwrap();
}

/// l(k, v, s): (1, 10, a), (2, 20, b), (NULL, 30, c), (3, 40, NULL), (1, 50, a), (4, -1, d),
/// (0, 60, e). r(k, s, w): (1, a, 1), (1, a, 2), (NULL, b, 3), (3, NULL, 4), (5, x, 5),
/// (2, NULL, 6) (the tables of `exists_expressions.rs`).
fn context() -> SessionContext {
    let ctx = SessionContext::new();
    gqe_cli::functions::register_gqe_functions(&ctx);
    let k = vec![Some(1), Some(2), None, Some(3), Some(1), Some(4), Some(0)];
    let s = vec![Some("a"), Some("b"), Some("c"), None, Some("a"), Some("d"), Some("e")];
    table(
        &ctx,
        "l",
        vec![
            ("k", DataType::Int64, Arc::new(Int64Array::from(k))),
            ("v", DataType::Int64, Arc::new(Int64Array::from(vec![10, 20, 30, 40, 50, -1, 60]))),
            ("s", DataType::Utf8, Arc::new(StringArray::from(s))),
        ],
    );
    let k = vec![Some(1), Some(1), None, Some(3), Some(5), Some(2)];
    let s = vec![Some("a"), Some("a"), Some("b"), None, Some("x"), None];
    table(
        &ctx,
        "r",
        vec![
            ("k", DataType::Int64, Arc::new(Int64Array::from(k))),
            ("s", DataType::Utf8, Arc::new(StringArray::from(s))),
            ("w", DataType::Int64, Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5, 6]))),
        ],
    );
    ctx
}

fn plan(ctx: &SessionContext, sql: &str) -> datafusion::common::Result<LogicalPlan> {
    let rt = runtime();
    let df = rt.block_on(plan_sql(ctx, sql))?;
    gqe_plan(df)
}

/// The rows of `plan` executed by DataFusion, columns joined by `|`, NULL as `NULL`.
fn execute(ctx: &SessionContext, plan: LogicalPlan) -> Vec<String> {
    let rt = runtime();
    let batches = rt
        .block_on(async { ctx.execute_logical_plan(plan).await?.collect().await })
        .unwrap();
    let mut rows = vec![];
    for batch in batches {
        for i in 0..batch.num_rows() {
            let row: Vec<String> = batch
                .columns()
                .iter()
                .map(|c| match c.is_null(i) {
                    true => "NULL".to_string(),
                    false => array_value_to_string(c, i).unwrap(),
                })
                .collect();
            rows.push(row.join("|"));
        }
    }
    rows
}


/// `sql` planned for GQE and executed by DataFusion. In a plain session: the plan is final, and
/// gqe-cli's analyzer rules (which refuse a written DOUBLE literal in a comparison) would read the
/// folded quotient `300 / 7` as written.
fn rows(ctx: &SessionContext, sql: &str) -> Vec<String> {
    let planned = plan(ctx, sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
    execute(&SessionContext::new(), planned)
}

fn refused(ctx: &SessionContext, sql: &str, reason: &str) {
    match plan(ctx, sql) {
        Ok(planned) => panic!("{sql} planned:\n{}", planned.display_indent()),
        Err(e) => assert!(e.to_string().contains(reason), "{sql}: {e}"),
    }
}

#[test]
fn integer_divisions_divide_in_double() {
    let ctx = context();
    let cases: [(&str, &[&str]); 10] = [
        // A NULL dividend, a fraction, a zero dividend (+0.0), a division by 1.
        (
            "SELECT k, k / 2 AS h, v / 1 AS o FROM l ORDER BY v",
            &["4|2.0|-1.0", "1|0.5|10.0", "2|1.0|20.0", "NULL|NULL|30.0", "3|1.5|40.0", "1|0.5|50.0", "0|0.0|60.0"],
        ),
        // Negative dividends, a TINYINT divisor, repeating fractions.
        (
            "SELECT -v / 3 AS p, v / CAST(3 AS TINYINT) AS q FROM l WHERE k = 1 ORDER BY v",
            &["-3.3333333333333335|3.3333333333333335", "-16.666666666666668|16.666666666666668"],
        ),
        (
            "SELECT k, (v - 30) / 4 AS z FROM l ORDER BY v",
            &["4|-7.75", "1|-5.0", "2|-2.5", "NULL|0.0", "3|2.5", "1|5.0", "0|7.5"],
        ),
        // Aggregates as dividends.
        (
            "SELECT sum(v) / 7 AS a, sum(v) / 4 AS b, count(*) / 2 AS c FROM l",
            &["29.857142857142858|52.25|3.5"],
        ),
        // A grouping key.
        (
            "SELECT v / 20 AS b, count(*) AS n FROM l GROUP BY v / 20 ORDER BY b",
            &["-0.05|1", "0.5|1", "1.0|1", "1.5|1", "2.0|1", "2.5|1", "3.0|1"],
        ),
        // A constant: 42.857..., not 42.
        ("SELECT k, v FROM l WHERE v > 300 / 7 ORDER BY v", &["1|50", "0|60"]),
        // In a scalar subquery compared with an integer (bi-20: `t.w > (SELECT f.w / 2 ...)`).
        (
            "SELECT k, v FROM l WHERE v > (SELECT max(w) / 4 FROM r) ORDER BY v",
            &["1|10", "2|20", "NULL|30", "3|40", "1|50", "0|60"],
        ),
        // A UNION of a DOUBLE and an integer column is DOUBLE.
        (
            "SELECT x FROM (SELECT v / 4 AS x FROM l WHERE k = 1 UNION ALL SELECT w FROM r WHERE \
             w < 3) AS u ORDER BY x",
            &["1.0", "2.0", "2.5", "12.5"],
        ),
        // In HAVING and the SELECT list of an aggregate.
        (
            "SELECT k, sum(v) / 2 AS h FROM l GROUP BY k HAVING sum(v) / 2 > 10 ORDER BY k",
            &["0|30.0", "1|30.0", "3|20.0", "NULL|15.0"],
        ),
        // A join key: 10 / 10 = 1 matches w = 1, -1 / 10 = -0.1 matches nothing.
        (
            "SELECT l.k, l.v FROM l JOIN r ON l.v / 10 = r.w ORDER BY l.v",
            &["1|10", "2|20", "NULL|30", "3|40", "1|50", "0|60"],
        ),
    ];
    for (sql, expected) in cases {
        assert_eq!(rows(&ctx, sql), expected, "{sql}");
    }
}

#[test]
fn integer_divisions_are_double_typed() {
    let ctx = context();
    let planned = plan(&ctx, "SELECT k, v / 2 AS q FROM l").unwrap();
    let fields = planned.schema().fields();
    assert_eq!(fields[1].name(), "q");
    assert_eq!(fields[1].data_type(), &DataType::Float64);
    let text = planned.display_indent().to_string();
    assert!(text.contains("CAST(l.v AS Float64) / Float64(2)"), "{text}");
    // An unaliased division keeps its written name.
    let planned = plan(&ctx, "SELECT v / 2 FROM l").unwrap();
    assert_eq!(planned.schema().fields()[0].name(), "l.v / Int64(2)");
}

/// DuckDB 1.5.6 divides these in DOUBLE as well (`v / k` is inf for k = 0, `0 / (k - k)` NaN,
/// `0 / -3` -0.0), but NaN, the infinities and -0.0 compare, order and group unlike on the GPU:
/// a divisor other than a positive integer literal stays refused (G-CF R1).
#[test]
fn divisions_outside_the_rule_stay_refused() {
    let ctx = context();
    let reason = "GQE does not support the integer division";
    for sql in [
        "SELECT k, v / k AS q FROM l",
        "SELECT 0 / (k - k) AS z FROM l",
        "SELECT sum(v) / count(*) AS a FROM l",
        "SELECT v / -3 AS q FROM l",
        "SELECT v / 0 AS q FROM l",
        "SELECT k FROM l WHERE v > 1 / 0",
        // An operand of unknown type (NULL).
        "SELECT v / NULL FROM l",
        // A VALUES list keeps its planned types.
        "SELECT * FROM (VALUES (7 / 2)) AS t(x)",
    ] {
        refused(&ctx, sql, reason);
    }
}
