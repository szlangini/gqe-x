// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

//! F21a: `regexp_replace` of the closed grammar (Prod-DS query_24/60/94, ClickBench q28) is sent
//! to GQE as `gqe_regexp_replace(s, cuDF pattern, replacement, max_count)`; every other call is
//! sent as written (the server refuses it as before). The plans are also executed by DataFusion
//! (the test server's evaluation); the expected rows are DuckDB 1.5.6's.

use std::sync::Arc;

use datafusion::arrow::array::{Int32Array, Int64Array, RecordBatch, StringArray};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::datasource::MemTable;
use datafusion::prelude::SessionContext;
use datafusion_substrait::logical_plan::producer::to_substrait_plan;
use gqe_cli::validate::{gqe_plan, plan_sql};

/// `t(k, n, u)`: integers with a negative and a zero, and URLs (with and without `www.`, twice
/// `www.`, a trailing newline, no match, NULL); row 7 is `C:\Zbin`.
fn context() -> SessionContext {
    let ctx = SessionContext::new();
    gqe_cli::functions::register_gqe_functions(&ctx);
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, true),
        Field::new("n", DataType::Int64, true),
        Field::new("u", DataType::Utf8, true),
    ]));
    let batch = RecordBatch::try_new(
        schema.clone(),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5, 6, 7])),
            Arc::new(Int64Array::from(vec![
                Some(2451000),
                Some(-12),
                Some(0),
                Some(7),
                None,
                Some(9_223_372_036_854_775_807),
                Some(1),
            ])),
            Arc::new(StringArray::from(vec![
                Some("http://www.example.com/a/b"),
                Some("https://example.org/"),
                Some("https://www.www.x.net/p"),
                Some("http://x.com/p\n"),
                Some("ftp://x.com/p"),
                None,
                Some(r"C:\Zbin"),
            ])),
        ],
    )
    .unwrap();
    ctx.register_table(
        "t",
        Arc::new(MemTable::try_new(schema, vec![vec![batch]]).unwrap()),
    )
    .unwrap();
    ctx
}

/// The plan GQE receives (as text), and DataFusion's rows of it.
async fn plan_and_rows(ctx: &SessionContext, sql: &str) -> (String, Vec<Vec<String>>) {
    let plan = gqe_plan(plan_sql(ctx, sql).await.unwrap()).unwrap();
    let substrait = format!("{:?}", to_substrait_plan(&plan, &ctx.state()).unwrap());
    let batches = ctx
        .execute_logical_plan(plan)
        .await
        .unwrap()
        .collect()
        .await
        .unwrap();
    let mut rows = vec![];
    for batch in batches {
        for r in 0..batch.num_rows() {
            rows.push(
                batch
                    .columns()
                    .iter()
                    .map(|c| match c.is_null(r) {
                        true => "NULL".to_string(),
                        false => array_value_to_string(c, r).unwrap(),
                    })
                    .collect(),
            );
        }
    }
    (substrait, rows)
}

fn rows(expected: &[&[&str]]) -> Vec<Vec<String>> {
    expected
        .iter()
        .map(|r| r.iter().map(|v| v.to_string()).collect())
        .collect()
}

#[tokio::test]
async fn prodds_digit_class_with_g_goes_to_gqe() {
    let ctx = context();
    let (substrait, got) = plan_and_rows(
        &ctx,
        "SELECT k, CAST(regexp_replace(CAST(n AS TEXT), '[^0-9-]', '', 'g') AS BIGINT) AS v \
         FROM t ORDER BY k",
    )
    .await;
    assert!(substrait.contains("gqe_regexp_replace"), "{substrait}");
    assert!(!substrait.contains("\"regexp_replace\""), "{substrait}");
    assert!(substrait.contains(r#""[^0-9-]""#), "{substrait}");
    // DuckDB 1.5.6.
    assert_eq!(
        got,
        rows(&[
            &["1", "2451000"],
            &["2", "-12"],
            &["3", "0"],
            &["4", "7"],
            &["5", "NULL"],
            &["6", "9223372036854775807"],
            &["7", "1"],
        ])
    );
}

#[tokio::test]
async fn backreference_and_end_of_text_go_to_gqe() {
    let ctx = context();
    let (substrait, got) = plan_and_rows(
        &ctx,
        r"SELECT k, REGEXP_REPLACE(u, '^https?://([^/]+)/[a-z]*$', '\1') AS h FROM t ORDER BY k",
    )
    .await;
    assert!(substrait.contains("gqe_regexp_replace"), "{substrait}");
    // RE2's `$` is cuDF's `\Z` (cuDF's `$` also matches before a final newline).
    assert!(substrait.contains(r#"/[a-z]*\\Z""#), "{substrait}");
    // DuckDB 1.5.6: the newline row does not match (`$` is the end of the text).
    assert_eq!(
        got,
        rows(&[
            &["1", "http://www.example.com/a/b"],
            &["2", "example.org"],
            &["3", "www.www.x.net"],
            &["4", "http://x.com/p\n"],
            &["5", "ftp://x.com/p"],
            &["6", "NULL"],
            &["7", r"C:\Zbin"],
        ])
    );
}

/// Codex F21a r1 minor: an escaped backslash before a final `Z` is a literal, not the end anchor
/// (DuckDB 1.5.6: `regexp_replace('C:\Zbin', '^C:\\Z', '_')` is `_bin`).
#[tokio::test]
async fn an_escaped_backslash_before_z_is_a_literal() {
    let ctx = context();
    let (substrait, got) = plan_and_rows(
        &ctx,
        r"SELECT k, regexp_replace(u, '^C:\\Z', '_') AS r FROM t WHERE k = 7",
    )
    .await;
    assert!(substrait.contains("gqe_regexp_replace"), "{substrait}");
    assert_eq!(got, rows(&[&["7", "_bin"]]));
}

/// F43a: ClickBench q28's pattern is anchored at both ends, so its optional group before an
/// overlapping class goes to GQE; so does a greedy capture whose `.` overlaps the `/` after it.
#[tokio::test]
async fn patterns_anchored_at_both_ends_go_to_gqe() {
    let ctx = context();
    let (substrait, got) = plan_and_rows(
        &ctx,
        r"SELECT k, REGEXP_REPLACE(u, '^https?://(?:www\.)?([^/]+)/.*$', '\1') AS h FROM t ORDER BY k",
    )
    .await;
    assert!(substrait.contains("gqe_regexp_replace"), "{substrait}");
    assert!(
        substrait.contains(r#"(?:www\\.)?([^/]+)/.*\\Z""#),
        "{substrait}"
    );
    // DuckDB 1.5.6: the optional group is taken (rows 1, 3: once of two) or absent (row 2); the
    // newline row does not match.
    assert_eq!(
        got,
        rows(&[
            &["1", "example.com"],
            &["2", "example.org"],
            &["3", "www.x.net"],
            &["4", "http://x.com/p\n"],
            &["5", "ftp://x.com/p"],
            &["6", "NULL"],
            &["7", r"C:\Zbin"],
        ])
    );
    let (substrait, got) = plan_and_rows(
        &ctx,
        r"SELECT k, regexp_replace(u, '^(.+)/.*$', '\1') AS h FROM t ORDER BY k",
    )
    .await;
    assert!(substrait.contains("gqe_regexp_replace"), "{substrait}");
    // DuckDB 1.5.6: the longest prefix before a `/`.
    assert_eq!(
        got,
        rows(&[
            &["1", "http://www.example.com/a"],
            &["2", "https://example.org"],
            &["3", "https://www.www.x.net"],
            &["4", "http://x.com/p\n"],
            &["5", "ftp://x.com"],
            &["6", "NULL"],
            &["7", r"C:\Zbin"],
        ])
    );
}

/// Codex F21a r1 majors 1 and 3 (F43a: outside patterns anchored at both ends): an optional group
/// before an overlapping class, a quantified group whose repetitions are ambiguous (cuDF's matcher can extend the match beyond
/// RE2's), a repeated nullable group (cuDF's regcomp can recurse without end), a quantified atom
/// that overlaps what follows it, a nullable referenced group and an overlong pattern stay
/// `regexp_replace`.
#[tokio::test]
async fn ambiguous_patterns_are_sent_as_written() {
    let ctx = context();
    let long = format!(
        "SELECT regexp_replace(u, '{}', '', 'g') AS r FROM t",
        "a".repeat(129)
    );
    let sqls = [
        r"SELECT REGEXP_REPLACE(u, '^https?://(?:www\.)?([^/]+)/', '\1') AS h FROM t",
        r"SELECT REGEXP_REPLACE(u, 'https?://(?:www\.)?([^/]+)/.*$', '\1', 'g') AS h FROM t",
        r"SELECT REGEXP_REPLACE(u, '^(?:ab)+c$', 'x') AS h FROM t",
        "SELECT CAST(regexp_replace(CAST(n AS TEXT), '24?(?:[0-9][0-9])+', '0', 'g') AS BIGINT) \
         AS v FROM t",
        "SELECT regexp_replace(CAST(n AS TEXT), '-?(?:[0-9]*,?)+[0-9]', '9', 'g') AS v FROM t",
        "SELECT regexp_replace(u, '[0-9]*[0-9]', '', 'g') AS r FROM t",
        "SELECT regexp_replace(u, 'a?a', '', 'g') AS r FROM t",
        "SELECT regexp_replace(u, 'x+.', '', 'g') AS r FROM t",
        "SELECT regexp_replace(u, '(?:ab)+', '', 'g') AS r FROM t",
        "SELECT regexp_replace(u, '(?:ab)?c', '', 'g') AS r FROM t",
        "SELECT regexp_replace(u, '(ab)?c', '', 'g') AS r FROM t",
        r"SELECT regexp_replace(u, '^(x?)y', '\1') AS r FROM t",
        long.as_str(),
    ];
    for sql in sqls {
        let plan = gqe_plan(plan_sql(&ctx, sql).await.unwrap()).unwrap();
        let substrait = format!("{:?}", to_substrait_plan(&plan, &ctx.state()).unwrap());
        assert!(
            !substrait.contains("gqe_regexp_replace"),
            "{sql}\n{substrait}"
        );
        assert!(
            substrait.contains("\"regexp_replace\""),
            "{sql}\n{substrait}"
        );
    }
}

#[tokio::test]
async fn calls_outside_the_grammar_are_sent_as_written() {
    let ctx = context();
    for sql in [
        "SELECT regexp_replace(u, 'a|b', '', 'g') AS r FROM t",
        "SELECT regexp_replace(u, '[a-z]', '', 'gi') AS r FROM t",
        "SELECT regexp_replace(u, 'x', '') AS r FROM t",
        "SELECT regexp_replace(u, 'x*', '-', 'g') AS r FROM t",
        r"SELECT regexp_replace(u, '\d+', '', 'g') AS r FROM t",
        r"SELECT regexp_replace(u, '(x)?y', '\1', 'g') AS r FROM t",
        "SELECT regexp_replace(u, u, '', 'g') AS r FROM t",
    ] {
        let plan = gqe_plan(plan_sql(&ctx, sql).await.unwrap()).unwrap();
        let substrait = format!("{:?}", to_substrait_plan(&plan, &ctx.state()).unwrap());
        assert!(
            !substrait.contains("gqe_regexp_replace"),
            "{sql}\n{substrait}"
        );
        assert!(
            substrait.contains("\"regexp_replace\""),
            "{sql}\n{substrait}"
        );
    }
}

#[tokio::test]
async fn sql_cannot_call_the_gqe_function() {
    let ctx = context();
    for sql in [
        "SELECT gqe_regexp_replace(u, 'x', '', -1) AS r FROM t",
        "SELECT \"gqe_regexp_replace\"(u, 'x', '', -1) AS r FROM t",
    ] {
        assert!(plan_sql(&ctx, sql).await.is_err(), "{sql}");
    }
}
