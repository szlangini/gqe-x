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
//!
//! F40 r3 (Codex review-f40-r2): GQE matches LIKE only with its shift-and kernel; cuDF's LIKE is
//! no fallback (it answers Codex's two ClickBench q20 variants wrongly). A constant pattern that the
//! kernel cannot match is refused when planning:
//!
//! - an unescaped '_' (one UTF-8 character in DuckDB; the kernel compares bytes);
//! - a middle segment (between two unescaped '%') longer than 64 bytes (no mask width);
//! - masks and lengths above a block's default shared memory, 48 KiB: middle segments times
//!   (256 masks of 1, 2, 4 or 8 bytes, by the longest middle segment, plus 8 bytes).
//!
//! The corpus' patterns need at most 264 bytes (ClickBench q20-q23 '%google%', '%Google%',
//! '%.google.%'; Prod-DS q13, q64, q65 have no middle segment) and no '_'.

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

/// Codex review-f40-r2 major 1: ClickBench hits p0 row 24101's URL split at its first '?' into h
/// and t; m joins t's runs of [A-Za-z0-9] and its '=' and '&' with '%'. `'%' || h || '?%' || m ||
/// '%коротки%ие'`: 122 middle segments, the longest 37 bytes (64-bit masks), 250,832 bytes.
const CODEX_Q20_SUFFIX: &str = "%http://sp-mamrostova.ru/search.phtml?%n%=%65%&%pvno%=%2%&%evlg%=%VC%2%VL%858%IC%11%VL%81679782327%currency%=%1%&%gearbox%=%0%&%text%=%3%&%sll%=%37%61767%&%show%34%ab%areajyt%forum%forum%abbarnault188%html%1%=%1%&%cid%=%516273294386861692%&%pt%=%b%&%pd%=%7%&%arch%countpage%aspx%&%pNum%=%20%0%50727%NET%CLR%3%5%30729%MASM%NET%CLR%2%0%Gecko%Chrome%2F9%80%Windows%1251%&%uuid%=%1777%frl%4%trashbox%ru%nizhegory%=%cinema%&%page%aspx%group%=%days%&%cid%=%577%&%oki%=%1%&%op%style%=%0%&%driver%ru%search%text%=%коротки%ие";
/// Codex review-f40-r2 major 2: `'%' || h || '??%' || m || '%'` ESCAPE '?' (an escaped escape
/// before '%'): 121 middle segments, 248,776 bytes.
const CODEX_Q20_ESCAPED_ESCAPE: &str = "%http://sp-mamrostova.ru/search.phtml??%n%=%65%&%pvno%=%2%&%evlg%=%VC%2%VL%858%IC%11%VL%81679782327%currency%=%1%&%gearbox%=%0%&%text%=%3%&%sll%=%37%61767%&%show%34%ab%areajyt%forum%forum%abbarnault188%html%1%=%1%&%cid%=%516273294386861692%&%pt%=%b%&%pd%=%7%&%arch%countpage%aspx%&%pNum%=%20%0%50727%NET%CLR%3%5%30729%MASM%NET%CLR%2%0%Gecko%Chrome%2F9%80%Windows%1251%&%uuid%=%1777%frl%4%trashbox%ru%nizhegory%=%cinema%&%page%aspx%group%=%days%&%cid%=%577%&%oki%=%1%&%op%style%=%0%&%driver%ru%search%text%=%";

/// A 33-byte segment and `n - 1` one-byte segments ('=' and '&'), 64-bit masks: n * 2,056 bytes.
fn wide_segments(n: usize) -> String {
    let mut p = String::from("%http://example.com/a/b/c/d/e/f/g/%");
    for i in 1..n {
        p.push_str(if i % 2 == 1 { "=%" } else { "&%" });
    }
    p
}

/// `n` one-byte segments ('a' and 'b'), 8-bit masks: n * 264 bytes.
fn narrow_segments(n: usize) -> String {
    let mut p = String::from("%");
    for i in 0..n {
        p.push_str(if i % 2 == 0 { "a%" } else { "b%" });
    }
    p
}

fn like(pattern: &str, escape: Option<char>) -> String {
    match escape {
        Some(e) => format!("SELECT v FROM t WHERE v LIKE '{pattern}' ESCAPE '{e}'"),
        None => format!("SELECT v FROM t WHERE v LIKE '{pattern}'"),
    }
}

#[tokio::test]
async fn patterns_beyond_the_shift_and_kernel_are_refused() {
    let ctx = context();
    let segment65 = format!("%{}%", "x".repeat(65));
    let cases = [
        (like("a_b", None), "'_'"),
        (like("%_", None), "'_'"),
        (like("_%", None), "'_'"),
        (like("%a_c%", Some('!')), "'_'"),
        ("SELECT v FROM t WHERE v NOT LIKE '%a!%_%' ESCAPE '!'".to_string(), "'_'"),
        ("SELECT CASE WHEN v LIKE 'a_' THEN 1 ELSE 0 END AS c FROM t".to_string(), "'_'"),
        (like(&segment65, None), "64 bytes"),
        (like(&wide_segments(24), None), "shared memory"),
        (like(&narrow_segments(187), None), "shared memory"),
        (like(CODEX_Q20_SUFFIX, None), "shared memory"),
        (like(CODEX_Q20_ESCAPED_ESCAPE, Some('?')), "shared memory"),
    ];
    for (sql, reason) in &cases {
        let error = plan(&ctx, sql).await.expect_err(sql).to_string();
        assert!(error.contains(reason), "{sql}: {error}");
    }
}

#[tokio::test]
async fn patterns_within_the_shift_and_kernel_are_planned() {
    let ctx = context();
    let cases = [
        // The corpus' patterns (ClickBench q20-q23, Prod-DS q13, q64, q65).
        like("%google%", None),
        like("%Google%", None),
        "SELECT v FROM t WHERE v NOT LIKE '%.google.%'".to_string(),
        like(">10000%", None),
        like("maxi%", None),
        like("univ%", None),
        // An escaped '_' is a character.
        like("a!_b%", Some('!')),
        like("%a!_!_b%", Some('!')),
        // At the limit: 47,288 and 49,104 bytes, a 64-byte segment, a long prefix and suffix
        // (no masks).
        like(&wide_segments(23), None),
        like(&narrow_segments(186), None),
        like(&format!("%{}%", "x".repeat(64)), None),
        like(&format!("{}%{}", "x".repeat(300), "y".repeat(300)), None),
    ];
    for sql in &cases {
        plan(&ctx, sql).await.unwrap_or_else(|e| panic!("{sql}: {e}"));
    }
}
