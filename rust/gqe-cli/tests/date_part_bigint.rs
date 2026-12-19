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

//! F38b r2 (Codex review-f38b-r1): `EXTRACT` / `date_part` of a DATE is BIGINT in DuckDB 1.5.6, for
//! every part GQE extracts (DOW, WEEKDAY, ISODOW, YEAR, MONTH, ...). DataFusion 52.5 types the call
//! INT32 (Float64 for EPOCH), so before F38b r2 a CASE over it with a typed INTEGER branch, MLFE
//! uc08's `CASE WHEN EXTRACT(DOW FROM date) = 0 THEN 7::INTEGER ELSE EXTRACT(DOW FROM date) END`
//! with the literal typed, was planned as INT32 while GQE's datepart is another width. The plan
//! must carry Int64 from the start, before type coercion. DataFusion's own ISODOW counts from
//! Monday = 0 (DuckDB: Monday = 1 to Sunday = 7) and it has no WEEKDAY; a constant folded by the
//! optimizer must still be DuckDB's number.
//!
//! The rows are DataFusion's execution of the plan GQE receives (`gqe_plan`), serialized to
//! Substrait and read back; the expected values and types are DuckDB 1.5.6's over the same data.

use std::sync::Arc;

use datafusion::arrow::array::{Array, Date32Array, Int32Array, Int64Array, RecordBatch};
use datafusion::arrow::compute::concat_batches;
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::datasource::MemTable;
use datafusion::prelude::SessionContext;
use datafusion_substrait::logical_plan::consumer::from_substrait_plan;
use datafusion_substrait::logical_plan::producer::to_substrait_plan;
use gqe_cli::functions::register_gqe_functions;
use gqe_cli::validate::{gqe_plan, plan_sql};

/// `t(k INT, d DATE)`: 2011-02-27 (Sunday, uc08's order 7), 2011-02-28 (Monday), NULL,
/// 1969-12-28 (Sunday before 1970), 1970-01-01 (Thursday), 2012-12-29 (Saturday).
fn context() -> SessionContext {
    let ctx = SessionContext::new();
    register_gqe_functions(&ctx);
    let t = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("d", DataType::Date32, true),
    ]));
    let batch = RecordBatch::try_new(
        t.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5, 6])),
            Arc::new(Date32Array::from(vec![
                Some(15032),
                Some(15033),
                None,
                Some(-4),
                Some(0),
                Some(15703),
            ])),
        ],
    )
    .unwrap();
    ctx.register_table("t", Arc::new(MemTable::try_new(t, vec![vec![batch]]).unwrap()))
        .unwrap();
    ctx
}

/// The columns after `k` of the plan GQE receives for `sql`, which must all be typed Int64 in that
/// plan, executed by DataFusion after a Substrait round trip.
fn bigint_columns(sql: &str) -> Vec<Vec<Option<i64>>> {
    let ctx = context();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        let plan = gqe_plan(plan_sql(&ctx, sql).await.unwrap_or_else(|e| panic!("{sql}: {e}")))
            .unwrap_or_else(|e| panic!("{sql}: {e}"));
        let schema = plan.schema().clone();
        for field in schema.fields().iter().skip(1) {
            assert_eq!(field.data_type(), &DataType::Int64, "{sql}: {field:?}\n{plan}");
        }
        let substrait = to_substrait_plan(&plan, &ctx.state()).unwrap();
        let consumed = from_substrait_plan(&ctx.state(), &substrait).await.unwrap();
        let batches = ctx.execute_logical_plan(consumed).await.unwrap().collect().await.unwrap();
        let batch = concat_batches(&batches[0].schema(), &batches).unwrap();
        (1..batch.num_columns())
            .map(|i| {
                let column = batch.column(i);
                assert_eq!(column.data_type(), &DataType::Int64, "{sql}: column {i}");
                column.as_any().downcast_ref::<Int64Array>().unwrap().iter().collect()
            })
            .collect()
    })
}

#[test]
fn date_parts_of_a_date_are_bigint() {
    let columns = bigint_columns(
        "SELECT k, extract(dow FROM d) AS a, extract(weekday FROM d) AS b, \
         extract(isodow FROM d) AS c, extract(year FROM d) AS y, date_part('month', d) AS m \
         FROM t ORDER BY k",
    );
    let dow = vec![Some(0), Some(1), None, Some(0), Some(4), Some(6)];
    assert_eq!(columns[0], dow);
    assert_eq!(columns[1], dow);
    assert_eq!(columns[2], [Some(7), Some(1), None, Some(7), Some(4), Some(6)]);
    assert_eq!(columns[3], [Some(2011), Some(2011), None, Some(1969), Some(1970), Some(2012)]);
    assert_eq!(columns[4], [Some(2), Some(2), None, Some(12), Some(1), Some(12)]);
}

/// MLFE uc08's weekday number with the THEN literal typed INTEGER (Codex review-f38b-r1): DuckDB's
/// BIGINT CASE, 7 for the Sundays.
#[test]
fn uc08_weekday_number_with_an_integer_branch_is_bigint() {
    for then in ["7::INTEGER", "7", "CAST(7 AS SMALLINT)"] {
        let columns = bigint_columns(&format!(
            "SELECT k, CASE WHEN extract(dow FROM d) = 0 THEN {then} ELSE extract(dow FROM d) END \
             AS w FROM t ORDER BY k"
        ));
        assert_eq!(columns[0], [Some(7), Some(1), None, Some(7), Some(4), Some(6)], "{then}");
    }
}

/// A constant DATE's DOW, WEEKDAY or ISODOW is outside G-CF's grammar of constants
/// (crate::folding): refused at planning, not folded with DataFusion's numbering.
#[test]
fn constant_day_of_week_parts_are_refused() {
    for part in ["isodow", "dow", "weekday"] {
        let sql = format!("SELECT k, extract({part} FROM DATE '2024-06-02') AS i FROM t");
        let ctx = context();
        let runtime = tokio::runtime::Runtime::new().unwrap();
        let err = runtime
            .block_on(async { gqe_plan(plan_sql(&ctx, &sql).await?) })
            .expect_err(&sql)
            .to_string();
        let refusal = "GQE does not support the constant expression date_part";
        assert!(err.contains(refusal), "{sql}: {err}");
    }
}

/// An ISODOW that only DataFusion's optimizer makes constant (the CASE is simplified first, then
/// the part folded) must be DuckDB's number: 2024-06-02 is a Sunday, ISODOW 7, DOW and WEEKDAY 0
/// (Codex review-f38b-r1).
#[test]
fn folded_day_of_week_parts_are_duckdb_numbers() {
    let columns = bigint_columns(
        "SELECT k, extract(isodow FROM CASE WHEN TRUE THEN DATE '2024-06-02' ELSE d END) AS i, \
         extract(dow FROM CASE WHEN TRUE THEN DATE '2024-06-02' ELSE d END) AS w, \
         extract(weekday FROM CASE WHEN TRUE THEN DATE '2024-06-02' ELSE d END) AS v \
         FROM t ORDER BY k",
    );
    assert_eq!(columns, [vec![Some(7); 6], vec![Some(0); 6], vec![Some(0); 6]]);
}
