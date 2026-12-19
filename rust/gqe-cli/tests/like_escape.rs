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

//! F40 r2 (Codex review-f40-r1): LIKE escapes whose DuckDB 1.5.6 semantics GQE does not emulate
//! are refused when planning.
//!
//! - ESCAPE '%' or '_': DuckDB's matching does not follow the escape rule ('0-500%%' ESCAPE '%' is
//!   true for '0-500' and '0-500%'; 'a_b' ESCAPE '_' is true for 'ab').
//! - A constant pattern that ends in an unescaped escape: DuckDB fails ("Like pattern must not end
//!   with escape character") only for the strings that reach it ('0-50!' ESCAPE '!' over
//!   '0-500'), which no kernel reproduces.
//!
//! Admitted: any other single-character escape, and a pattern ending in an escaped escape.

use std::sync::Arc;

use datafusion::arrow::array::StringArray;
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::datasource::MemTable;
use datafusion::prelude::SessionContext;
use gqe_cli::functions::register_gqe_functions;
use gqe_cli::validate::{gqe_plan, plan_sql};

fn context() -> SessionContext {
    let schema = Arc::new(Schema::new(vec![Field::new("v", DataType::Utf8, true)]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![Arc::new(StringArray::from(vec!["0-500", "0-50", "a_b"]))],
    )
    .unwrap();
    let ctx = SessionContext::new();
    register_gqe_functions(&ctx);
    ctx.register_table("t", Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap()))
        .unwrap();
    ctx
}

async fn plan(ctx: &SessionContext, sql: &str) -> datafusion::common::Result<()> {
    gqe_plan(plan_sql(ctx, sql).await?).map(|_| ())
}

const REFUSED: [(&str, &str); 7] = [
    ("SELECT v FROM t WHERE v LIKE '0-500%%' ESCAPE '%'", "ESCAPE '%'"),
    ("SELECT v FROM t WHERE v LIKE 'a_b' ESCAPE '_'", "ESCAPE '_'"),
    ("SELECT v FROM t WHERE v NOT LIKE 'abc' ESCAPE '%'", "ESCAPE '%'"),
    ("SELECT v FROM t WHERE v LIKE '0-50!' ESCAPE '!'", "ends with an unescaped escape"),
    ("SELECT v FROM t WHERE v LIKE '!' ESCAPE '!'", "ends with an unescaped escape"),
    ("SELECT v FROM t WHERE v LIKE 'a!!!' ESCAPE '!'", "ends with an unescaped escape"),
    (
        "SELECT CASE WHEN v LIKE '0-500!' ESCAPE '!' THEN 1 ELSE 0 END AS c FROM t",
        "ends with an unescaped escape",
    ),
];

#[tokio::test]
async fn unsupported_escapes_are_refused() {
    let ctx = context();
    for (sql, reason) in REFUSED {
        let error = plan(&ctx, sql).await.expect_err(sql).to_string();
        assert!(error.contains(reason), "{sql}: {error}");
    }
}

const ADMITTED: [&str; 5] = [
    "SELECT v FROM t WHERE v LIKE '0-500!%' ESCAPE '!'",
    "SELECT v FROM t WHERE v LIKE 'a!!' ESCAPE '!'",
    "SELECT v FROM t WHERE v LIKE 'a!_b' ESCAPE '!'",
    "SELECT v FROM t WHERE v LIKE 'aabc' ESCAPE 'a'",
    "SELECT v FROM t WHERE v LIKE '0-500\\'",
];

#[tokio::test]
async fn other_escapes_are_planned() {
    let ctx = context();
    for sql in ADMITTED {
        plan(&ctx, sql).await.unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
}
