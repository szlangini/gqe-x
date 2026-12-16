// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Regressions of the guards of new shapes ([`crate::guard`]): every Codex counterexample of the
//! F9, F13 and F4'a reviews whose outcome the planner decides, with its SQL as Codex wrote it (an
//! expression is placed in a minimal query over the TPC-H fixture tables of
//! `test/resource/gqex_tpch_sf0.01`), and the P1 cases that must plan as on the base. Findings
//! about the engine (C++ evaluation, lowering, Flight fixtures) are tested where they were fixed.
//!
//! Findings that the planner does not decide stay with the engine tests of their fix (F9: NaN keys
//! and REAL residuals of the expansion, DESC NULLS FIRST, nested FULL traversal, Flight fixtures
//! and backend selection, r1 to r3; F13: memory resources of the evaluator, r1 #5;
//! F4'a: ABS typing and overflow, AVG lowering of computed operands, window test counts and
//! fixtures, r1 to r6).
//!
//! Each case runs with every policy active. A case that plans must also plan exactly as with no
//! policy active, compared as canonical Substrait (P1). With no policy active, every case that
//! plans (the controls) must plan, and no case fails with a policy's reason.

use std::collections::HashMap;
use std::sync::Arc;

use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::datasource::MemTable;
use datafusion::prelude::SessionContext;
use datafusion_substrait::logical_plan::producer::to_substrait_plan;

use crate::guard::{Policy, SOURCE_TYPE_KEY, with_policies};

/// The TPC-H fixture tables (`gqex_tpch_sf0.01_ddl.json`, the columns used) and the tables of the
/// synthetic cases.
const DDL: [&str; 6] = [
    "CREATE TABLE nation (n_nationkey BIGINT NOT NULL, n_name VARCHAR NOT NULL, n_regionkey \
     BIGINT NOT NULL, n_comment VARCHAR NOT NULL)",
    "CREATE TABLE part (p_partkey BIGINT NOT NULL, p_name VARCHAR NOT NULL, p_size INTEGER NOT \
     NULL, p_retailprice DECIMAL(15,2) NOT NULL)",
    "CREATE TABLE customer (c_custkey BIGINT NOT NULL, c_name VARCHAR NOT NULL, c_nationkey \
     BIGINT NOT NULL, c_acctbal DECIMAL(15,2) NOT NULL)",
    // Codex F9 r1 to r4 (the former `truncation.rs` tests).
    "CREATE TABLE t (id BIGINT NOT NULL, rk BIGINT NOT NULL, x DOUBLE)",
    // Codex F4'a r5: (id, x) rows with x REAL.
    "CREATE TABLE r (id BIGINT NOT NULL, x REAL)",
    // Codex F13 r2: BIGINT values in one group.
    "CREATE TABLE b (g INTEGER, k BIGINT, a DOUBLE)",
];

/// A loader-converted column as the server advertises it (DECIMAL(15, 2)), with its manifest
/// source type ([`SOURCE_TYPE_KEY`], Codex F13 r3).
fn converted(name: &str, source: &str) -> Field {
    Field::new(name, DataType::Decimal128(15, 2), true).with_metadata(HashMap::from([(
        SOURCE_TYPE_KEY.to_string(),
        source.to_string(),
    )]))
}

fn context() -> SessionContext {
    let ctx = SessionContext::new();
    crate::functions::register_gqe_functions(&ctx);
    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        for ddl in DDL {
            ctx.sql(ddl).await.unwrap().collect().await.unwrap();
        }
    });
    // Synthetic L1 manifests (Codex F13 r3): DECIMAL(18,2) and HUGEINT sources, and Prod-DS's
    // DECIMAL(7,2) (query_84's web_sales and catalog_sales).
    let schema = Arc::new(Schema::new(vec![
        Field::new("g", DataType::Int32, true),
        converted("d18", "DECIMAL(18,2)"),
        converted("huge", "HUGEINT"),
        converted("d7", "DECIMAL(7,2)"),
        converted("e7", "DECIMAL(7,2)"),
        // Codex framework r1 #7, #9: a genuine DOUBLE source (TSBS usage_user) and DECIMAL
        // precisions 15 and 16 (STORED_DECIMAL_DIGITS is 15).
        converted("dbl", "DOUBLE"),
        converted("d15", "DECIMAL(15,2)"),
        converted("d16", "DECIMAL(16,2)"),
        Field::new("day", DataType::Utf8, true),
    ]));
    ctx.register_table(
        "l1",
        Arc::new(MemTable::try_new(schema, vec![vec![]]).unwrap()),
    )
    .unwrap();
    ctx
}

/// The Substrait plan GQE would receive with `policies` active, canonical: every function
/// reference is replaced by its function name (the producer numbers functions in an order that
/// varies between runs), and the extension declarations are dropped.
fn plan(
    ctx: &SessionContext,
    sql: &str,
    policies: &[Policy],
) -> datafusion::common::Result<String> {
    with_policies(policies, || {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let plan = crate::validate::gqe_plan(crate::validate::plan_sql(ctx, sql).await?)?;
            let proto = to_substrait_plan(&plan, &ctx.state())?;
            Ok(canonical(&proto))
        })
    })
}

/// `proto`'s relations with function names instead of function references.
fn canonical(proto: &datafusion_substrait::substrait::proto::Plan) -> String {
    use datafusion_substrait::substrait::proto::extensions::simple_extension_declaration::MappingType;
    let names: HashMap<u32, &str> = proto
        .extensions
        .iter()
        .filter_map(|e| match &e.mapping_type {
            Some(MappingType::ExtensionFunction(f)) => Some((f.function_anchor, f.name.as_str())),
            _ => None,
        })
        .collect();
    let text = format!("{:?}", proto.relations);
    const KEY: &str = "function_reference: ";
    let mut out = String::with_capacity(text.len());
    let mut rest = text.as_str();
    while let Some(at) = rest.find(KEY) {
        out.push_str(&rest[..at + KEY.len()]);
        rest = &rest[at + KEY.len()..];
        let digits = rest.chars().take_while(char::is_ascii_digit).count();
        let anchor: u32 = rest[..digits].parse().unwrap_or(u32::MAX);
        out.push_str(names.get(&anchor).copied().unwrap_or("?"));
        rest = &rest[digits..];
    }
    out.push_str(rest);
    out
}

enum Expect {
    /// Plans, exactly as with no policy active.
    Plans,
    /// Fails with an error that contains the text.
    Fails(&'static str),
}
use Expect::*;

const SORT: &str = "GQE does not support a computed sort key over";
const FULL: &str = "GQE does not support a FULL OUTER join condition over";
const ROUND_TYPE: &str = "GQE supports round only of DOUBLE values, not of";
const ROUND_DOMAIN: &str = "GQE supports round only of DOUBLE values computed from DOUBLE source";
const WINDOW_KEY: &str = "GQE does not support a window partition key outside bare source columns";
const WINDOW_ARG: &str = "as a window function over a value outside bare source columns";

/// (origin, SQL, expected outcome).
const CASES: &[(&str, &str, Expect)] = &[
    // ---------------------------------------------------------------- F9 (sort keys, FULL joins)
    (
        "F9 r2 #2",
        "SELECT n_nationkey FROM nation ORDER BY n_nationkey / 2, n_nationkey DESC LIMIT 1",
        Fails(SORT),
    ),
    (
        "F9 r2 #3",
        "SELECT a.id, b.rk FROM t AS a FULL JOIN t AS b ON a.rk = b.rk AND \
         CAST(CAST(a.id AS DOUBLE) / 2 AS BIGINT) > b.rk",
        Fails(FULL),
    ),
    (
        "F9 r2 #3",
        "SELECT a.id, b.rk FROM t AS a FULL JOIN t AS b ON a.rk = b.rk AND a.id / 2 > b.rk",
        Fails(FULL),
    ),
    (
        "F9 r3 #1",
        "SELECT n_nationkey FROM nation ORDER BY n_nationkey / 2 + n_nationkey / 2, n_nationkey \
         DESC LIMIT 1",
        Fails(SORT),
    ),
    (
        "F9 r3 #1",
        "SELECT id FROM t ORDER BY CAST(x AS BIGINT) + CAST(x AS BIGINT), id",
        Fails(SORT),
    ),
    (
        "F9 r3 #2",
        "SELECT a.id, b.rk FROM t AS a FULL JOIN t AS b ON a.rk = b.rk AND a.id * (1 / 2) > b.rk",
        Fails(FULL),
    ),
    (
        "F9 r3 #2",
        "SELECT a.id, b.rk FROM (SELECT id, rk, id / 2 AS h FROM t) AS a FULL JOIN t AS b ON a.rk \
         = b.rk AND a.h > b.rk",
        Fails(FULL),
    ),
    // P1 (Codex F9 r4 #1): simplified to the base's bare-column sort.
    (
        "F9 r4 #1 P1",
        "SELECT n_nationkey FROM nation ORDER BY n_nationkey / 1 LIMIT 3",
        Plans,
    ),
    (
        "F9 r4 #1 P1",
        "SELECT n_nationkey FROM nation ORDER BY CASE WHEN false THEN n_nationkey / 2 ELSE \
         n_nationkey END LIMIT 3",
        Plans,
    ),
    // P1 (Codex F9 r4 #2): the FULL join becomes the base's INNER equijoin.
    (
        "F9 r4 #2 P1",
        "SELECT a.n_nationkey FROM nation a FULL JOIN nation b ON a.n_nationkey / 1 = \
         b.n_nationkey WHERE a.n_nationkey IS NOT NULL AND b.n_nationkey IS NOT NULL ORDER BY \
         a.n_nationkey LIMIT 3",
        Plans,
    ),
    // A FULL join whose integer division the optimizer reduced to a column (`/ 1`): the written
    // query divides integers, so the FULL join policy is off for the query and the surviving FULL
    // join fails, as on the base (Codex framework r1 #1: an optimized bare column proves nothing).
    (
        "framework r1 #1",
        "SELECT a.n_nationkey FROM nation a FULL JOIN nation b ON a.n_nationkey / 1 = b.n_nationkey",
        Fails(FULL),
    ),
    (
        "guard",
        "SELECT a.n_nationkey FROM nation a FULL JOIN nation b ON a.n_nationkey / 2 = b.n_nationkey",
        Fails(FULL),
    ),
    // F9 r3, r4: computed keys and FULL conditions without truncation plan.
    ("F9 r3", "SELECT id FROM t ORDER BY id + rk DESC, id", Plans),
    (
        "F9 r3",
        "SELECT id FROM t ORDER BY CAST(id AS DOUBLE) / 2 + rk DESC, id",
        Plans,
    ),
    ("F9 r3", "SELECT id / 2 AS h FROM t ORDER BY h", Plans),
    (
        "F9 r3",
        "SELECT a.id FROM t AS a FULL JOIN t AS b ON a.id = b.rk",
        Plans,
    ),
    (
        "F9 r3",
        "SELECT a.id, b.rk FROM t AS a FULL JOIN t AS b ON a.rk = b.rk AND a.id + 1 > b.rk",
        Plans,
    ),
    // Codex framework r1 #1: folded integer division picks the CASE branch.
    (
        "framework r1 #1",
        "SELECT a.n_nationkey,b.n_nationkey FROM nation a FULL JOIN nation b ON CASE WHEN 1/2>0 \
         THEN a.n_nationkey ELSE a.n_regionkey END=b.n_nationkey",
        Fails(FULL),
    ),
    (
        "framework r1 #1",
        "SELECT a.h, b.n_nationkey FROM (SELECT n_nationkey + (1/2) AS h FROM nation) a FULL JOIN \
         nation b ON a.h = b.n_nationkey",
        Fails(FULL),
    ),
    // Codex framework r1 #2: the guarded key folds to a literal key.
    (
        "framework r1 #2",
        "SELECT n_nationkey FROM nation ORDER BY CASE WHEN 1/2>0 THEN n_nationkey ELSE 0 END, \
         n_nationkey DESC LIMIT 1",
        Fails(SORT),
    ),
    // Codex framework r1 #3: a folded inner round inside another candidate.
    (
        "framework r1 #3",
        "SELECT n_nationkey FROM nation ORDER BY n_nationkey/2+round(1,0), n_nationkey DESC LIMIT 1",
        Fails(SORT),
    ),
    (
        "framework r1 #3",
        "SELECT round(CAST(n_nationkey/2 AS DOUBLE)+round(1,0),0) FROM nation",
        Fails("GQE supports round only"),
    ),
    // Codex framework r1 #5 (P1): the FULL join becomes INNER; the base infers n = 7 on both
    // sides.
    (
        "framework r1 #5 P1",
        "SELECT a.n_nationkey FROM nation a FULL JOIN nation b ON a.n_nationkey/1=b.n_nationkey \
         WHERE a.n_nationkey=7 AND b.n_nationkey IS NOT NULL",
        Plans,
    ),
    // Prod-DS query_56 with server types: a computed sort key of DECIMAL arithmetic.
    (
        "framework q56",
        "SELECT c_custkey FROM customer ORDER BY c_acctbal - 1, c_custkey",
        Fails(SORT),
    ),
    // SNB bi-2: a CASE predicate over constant DATE + INTERVAL arithmetic below a sort key.
    (
        "framework bi-2",
        "SELECT n_nationkey, count(CASE WHEN DATE '2010-06-08' + INTERVAL '100 days' > DATE \
         '2010-01-01' THEN n_nationkey ELSE NULL END) AS c FROM nation GROUP BY n_nationkey ORDER \
         BY abs(c - 1) DESC, n_nationkey",
        Plans,
    ),
    // ---------------------------------------------------------------- F13 (round)
    (
        "F13 r1 #1",
        "SELECT ROUND(p_size, -1) FROM part",
        Fails(ROUND_TYPE),
    ),
    // A constant: DataFusion folds it, as on the base (P1).
    (
        "F13 r1 #1 P1",
        "SELECT ROUND(2147483647::INTEGER,-1) AS r FROM nation",
        Plans,
    ),
    (
        "F13 r1 #2",
        "SELECT ROUND(CASE WHEN p_size=1 THEN p_size ELSE 9007199254740993 END,0)-9007199254740992 \
         FROM part",
        Fails("GQE supports round only of DOUBLE values"),
    ),
    (
        "F13 r1 #3",
        "SELECT ROUND(p_size * 0.285,2) FROM part",
        Fails(ROUND_DOMAIN),
    ),
    (
        "F13 r1 #4",
        "SELECT ROUND(CAST(p_size AS DECIMAL(7,2)),21)=CAST(p_size AS DECIMAL(7,2)) FROM part",
        Fails(ROUND_TYPE),
    ),
    (
        "F13 r2 #3",
        "SELECT ROUND(AVG(n_nationkey),0) FROM nation",
        Fails(ROUND_DOMAIN),
    ),
    (
        "F13 r2 #3",
        "SELECT g, ROUND(AVG(k),0) FROM b GROUP BY g",
        Fails(ROUND_DOMAIN),
    ),
    // P1 (Codex F13 r2 #4): folded and pruned.
    (
        "F13 r2 #4 P1",
        "SELECT n_nationkey, round(1.5::DOUBLE) AS r FROM nation",
        Plans,
    ),
    (
        "F13 r2 #4 P1",
        "SELECT n_nationkey FROM (SELECT n_nationkey, round(n_regionkey,0) AS r FROM nation) s",
        Plans,
    ),
    (
        "F13 r2 #5",
        "SELECT ROUND(CAST(n_nationkey AS REAL),2) FROM nation",
        Fails(ROUND_TYPE),
    ),
    // P1 (Codex F13 r3 #1): a constant folded only in a later optimizer pass.
    (
        "F13 r3 #1 P1",
        "SELECT n_nationkey, round(r,0) AS z FROM (SELECT n_nationkey, 1.5::DOUBLE AS r FROM nation)",
        Plans,
    ),
    // Codex F13 r3 #2: manifest source types, not the advertised DECIMAL(15, 2).
    (
        "F13 r3 #2",
        "SELECT ROUND(CAST(SUM(d18) AS DOUBLE),0) FROM l1",
        Fails(ROUND_DOMAIN),
    ),
    (
        "F13 r3 #2",
        "SELECT ROUND(CAST(SUM(huge) AS DOUBLE),0) FROM l1",
        Fails(ROUND_DOMAIN),
    ),
    (
        "F13 r3 #2",
        "SELECT ROUND(CAST(SUM(d7) AS DOUBLE),0) FROM l1",
        Plans,
    ),
    (
        "F13 r3 #3",
        "SELECT ROUND(CAST(CASE WHEN c_custkey / 2 > 0 THEN c_acctbal ELSE NULL END AS DOUBLE),0) \
         FROM customer",
        Fails(ROUND_DOMAIN),
    ),
    // F13 r2 #1, #2: Prod-DS query_84 (sums of a CASE over a UNION ALL of stored DECIMALs, cast
    // after the aggregate) with server types, and the Flight fixture's form.
    (
        "F13 r2 #1",
        "SELECT g, ROUND(CAST(s1 AS DOUBLE) / CAST(s2 AS DOUBLE), 2) FROM (SELECT g, SUM(CASE WHEN \
         (day = 'Sunday') THEN p ELSE NULL END) AS s1, SUM(CASE WHEN (day = 'Monday') THEN p ELSE \
         NULL END) AS s2 FROM (SELECT g, day, d7 AS p FROM l1 UNION ALL SELECT g, day, e7 AS p FROM \
         l1) u GROUP BY g) q",
        Plans,
    ),
    (
        "F13 r2 #2",
        "SELECT c_nationkey, ROUND(CAST(SUM(c_acctbal) AS DOUBLE) / CAST(MAX(c_acctbal) AS DOUBLE), \
         2) FROM customer GROUP BY c_nationkey",
        Plans,
    ),
    // Codex framework r1 #4: the places of every round call, also of a constant argument.
    (
        "framework r1 #4",
        "SELECT round(1.5::DOUBLE,p_size) FROM part",
        Fails("literal integer places"),
    ),
    // Codex framework r1 #7: a genuine DOUBLE source behind the advertised DECIMAL(15, 2).
    (
        "framework r1 #7",
        "SELECT round(CAST(dbl AS DOUBLE),2) FROM l1",
        Plans,
    ),
    (
        "framework r1 #7",
        "SELECT MAX(CAST(dbl AS DOUBLE)) OVER (PARTITION BY g) FROM l1",
        Plans,
    ),
    // DECIMAL precisions 15 (held exactly by FLOAT64) and 16.
    (
        "framework r1",
        "SELECT round(CAST(SUM(d15) AS DOUBLE),0) FROM l1",
        Plans,
    ),
    (
        "framework r1",
        "SELECT round(CAST(SUM(d16) AS DOUBLE),0) FROM l1",
        Fails(ROUND_DOMAIN),
    ),
    // Every round candidate of the query decides: a constant round turns the policy off, so the
    // surviving round fails as on the base.
    (
        "framework",
        "SELECT round(x, 2), round(1.5::DOUBLE, 0) FROM t",
        Fails(ROUND_DOMAIN),
    ),
    // ---------------------------------------------------------------- F4'a (windows)
    (
        "F4'a r2 #6",
        "SELECT AVG(k) OVER (PARTITION BY g) FROM b",
        Fails(WINDOW_ARG),
    ),
    (
        "F4'a r3 #1",
        "SELECT MIN(n_nationkey) OVER (PARTITION BY CAST(n_nationkey + 9007199254740992 AS \
         DECIMAL(19,0))) FROM nation",
        Fails(WINDOW_KEY),
    ),
    (
        "F4'a r3 #2",
        "SELECT AVG(CASE WHEN n_nationkey=0 THEN CAST(n_nationkey+9007199254740993 AS \
         DECIMAL(19,0)) ELSE CAST(n_nationkey-9007199254740997 AS DECIMAL(19,0)) END) OVER \
         (PARTITION BY n_regionkey) FROM nation WHERE n_nationkey IN (0, 5)",
        Fails(WINDOW_ARG),
    ),
    (
        "F4'a r4 #1",
        "SELECT AVG(CASE WHEN n_nationkey=1 THEN CAST(0 AS INTEGER) WHEN n_nationkey=0 THEN \
         n_nationkey+9007199254740993 ELSE n_nationkey-9007199254740997 END) OVER (PARTITION BY \
         n_regionkey), AVG(CASE WHEN n_nationkey=1 THEN CAST(0 AS INTEGER) WHEN n_nationkey=0 THEN \
         n_nationkey+9007199254740993 ELSE n_nationkey-9007199254740997 END) OVER (PARTITION BY \
         n_nationkey) FROM nation WHERE n_nationkey IN (0, 5)",
        Fails(WINDOW_ARG),
    ),
    (
        "F4'a r4 #2",
        "SELECT MIN(n_nationkey) OVER (PARTITION BY (n_nationkey+9007199254740992)+0.0) FROM \
         nation WHERE n_nationkey IN (0, 1)",
        Fails(WINDOW_KEY),
    ),
    (
        "F4'a r4 #3",
        "SELECT CAST(MAX(CAST(n_nationkey+9007199254740992 AS DECIMAL(19,0))) OVER (PARTITION BY \
         n_regionkey) AS BIGINT)-9007199254740992 FROM nation WHERE n_nationkey IN (0, 5)",
        Fails(WINDOW_ARG),
    ),
    (
        "F4'a r4 #4",
        "SELECT AVG(CAST(k AS DOUBLE)) OVER (PARTITION BY g) FROM b",
        Fails(WINDOW_ARG),
    ),
    // P1 (Codex F4'a r5 #1): SUM windows keep the base behavior.
    (
        "F4'a r5 #1 P1",
        "SELECT n_nationkey, SUM(n_nationkey) OVER (PARTITION BY k) FROM (SELECT n_nationkey, CASE \
         WHEN n_nationkey < 5 THEN NULL ELSE n_regionkey END AS k FROM nation) s",
        Plans,
    ),
    (
        "F4'a r5 #2",
        "SELECT MIN(id) OVER (PARTITION BY x + 16777216.0) FROM r",
        Fails(WINDOW_KEY),
    ),
    (
        "F4'a r5 #3",
        "SELECT MAX(1000000000000.1 - 1000000000000.0) OVER (PARTITION BY n_regionkey) FROM nation",
        Fails(WINDOW_ARG),
    ),
    (
        "F4'a r6 #1",
        "SELECT MIN(c_custkey) OVER (PARTITION BY (c_acctbal + 0.1) - c_acctbal) FROM customer",
        Fails(WINDOW_KEY),
    ),
    (
        "F4'a r6 #2",
        "SELECT MAX(a-b) OVER (PARTITION BY k) FROM (SELECT n_regionkey AS k, 1000000000000.1 AS \
         a, 1000000000000.0 AS b FROM nation) q",
        Fails(WINDOW_ARG),
    ),
    // Codex framework r1 #8: a constant branch of a UNION ALL, the other branch pruned.
    (
        "framework r1 #8",
        "SELECT MAX(a-b) OVER (PARTITION BY k) FROM (SELECT x AS a,x AS b,rk AS k FROM t WHERE \
         FALSE UNION ALL SELECT 1000000000000.1,1000000000000.0,id FROM t) q",
        Fails(WINDOW_ARG),
    ),
    // P1 (Codex F4'a r6 #3): pruned windows.
    (
        "F4'a r6 #3 P1",
        "SELECT n_regionkey FROM (SELECT n_regionkey, AVG(n_nationkey) OVER (PARTITION BY \
         n_regionkey) AS unused FROM nation) s",
        Plans,
    ),
    (
        "F4'a r6 #3 P1",
        "SELECT n_regionkey FROM (SELECT n_regionkey, MAX(CASE WHEN n_nationkey > 3 THEN \
         n_nationkey / 2 ELSE 0 END) OVER (PARTITION BY n_regionkey) AS unused FROM nation) s",
        Plans,
    ),
    // P1: ordered windows (Prod-DS query_46: a cumulative MAX over window outputs) are not new.
    (
        "corpus P1",
        "SELECT MAX(s) OVER (PARTITION BY n_regionkey ORDER BY n_nationkey ROWS BETWEEN UNBOUNDED \
         PRECEDING AND CURRENT ROW) FROM (SELECT n_regionkey, n_nationkey, SUM(n_nationkey) OVER \
         (PARTITION BY n_regionkey ORDER BY n_nationkey) AS s FROM nation) q",
        Plans,
    ),
    // Windows that F4'a supports (Prod-DS query_27/56/88: AVG(SUM(stored DECIMAL))).
    (
        "F4'a",
        "SELECT MIN(n_nationkey) OVER (PARTITION BY n_regionkey) FROM nation",
        Plans,
    ),
    (
        "F4'a",
        "SELECT MAX(c_acctbal) OVER (PARTITION BY c_nationkey + 1) FROM customer",
        Plans,
    ),
    (
        "F4'a",
        "SELECT c_nationkey, AVG(SUM(c_acctbal)) OVER (PARTITION BY c_nationkey) FROM customer \
         GROUP BY c_nationkey",
        Plans,
    ),
    (
        "F4'a",
        "SELECT AVG(p_size) OVER (PARTITION BY p_partkey) FROM part",
        Plans,
    ),
];

#[test]
fn codex_counterexamples_and_p1_cases() {
    let ctx = context();
    let mut failures = vec![];
    for (origin, sql, expect) in CASES {
        let guarded = plan(&ctx, sql, &Policy::ALL);
        match (expect, guarded) {
            (Plans, Ok(guarded)) => match plan(&ctx, sql, &[]) {
                Ok(base) if base == guarded => {}
                Ok(base) => failures.push(format!(
                    "{origin}: {sql}\nplans differently:\n{guarded}\nbase:\n{base}"
                )),
                Err(e) => failures.push(format!("{origin}: {sql}\nfails without policies: {e}")),
            },
            (Plans, Err(e)) => failures.push(format!("{origin}: {sql}\nfails: {e}")),
            (Fails(text), Ok(_)) => {
                failures.push(format!("{origin}: {sql}\nplans, expected: {text}"))
            }
            (Fails(text), Err(e)) if !e.to_string().contains(text) => failures.push(format!(
                "{origin}: {sql}\nfails with: {e}\nexpected: {text}"
            )),
            (Fails(_), Err(_)) => {}
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} cases:\n\n{}",
        failures.len(),
        CASES.len(),
        failures.join("\n\n")
    );
}

/// With no policy active (the framework alone): every control (a case that plans with every
/// policy) plans, and no case fails with the reason of a policy (Codex framework r1 #9).
#[test]
fn controls_plan_without_policies() {
    let ctx = context();
    let reasons = [SORT, FULL, ROUND_TYPE, ROUND_DOMAIN, WINDOW_KEY, WINDOW_ARG];
    let mut failures = vec![];
    for (origin, sql, expect) in CASES {
        match (expect, plan(&ctx, sql, &[])) {
            (Plans, Err(e)) => failures.push(format!("{origin}: {sql}\nfails: {e}")),
            (_, Err(e)) if reasons.iter().any(|r| e.to_string().contains(r)) => failures.push(
                format!("{origin}: {sql}\nfails with a policy's reason: {e}"),
            ),
            _ => {}
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

/// P2 (Codex F9 r4 #3, F13 r2, F4'a r5): every level doubles the references to the column below.
/// The memoized tracer visits each plan column once; one budget bounds a phase.
#[test]
fn tracing_is_memoized_and_bounded() {
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(|| {
            let ctx = context();
            let mut sql = "SELECT id AS c, x AS v, rk FROM t".to_string();
            for _ in 0..20 {
                sql = format!("SELECT c + c AS c, v + v AS v, rk FROM ({sql})");
            }
            for accepted in [
                format!("SELECT c FROM ({sql}) ORDER BY c + 1"),
                format!("SELECT round(v, 2) FROM ({sql})"),
                format!("SELECT MIN(c) OVER (PARTITION BY rk + c) FROM ({sql})"),
            ] {
                if let Err(e) = plan(&ctx, &accepted, &Policy::ALL) {
                    panic!("{accepted}: {e}");
                }
            }
            let bottom = sql.replacen("SELECT id AS c", "SELECT id / 2 AS c", 1);
            let error = plan(
                &ctx,
                &format!("SELECT c FROM ({bottom}) ORDER BY c + 1"),
                &Policy::ALL,
            )
            .unwrap_err()
            .to_string();
            assert!(error.contains("the integer division"), "{error}");
            // A literal IN list larger than the budget: the computed key is unverified.
            let list = (0..120_000)
                .map(|i| i.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            let error = plan(
                &ctx,
                &format!("SELECT id FROM t ORDER BY id IN ({list}), id"),
                &Policy::ALL,
            )
            .unwrap_err()
            .to_string();
            assert!(error.contains("too large to trace"), "{error}");
            assert!(
                error.len() < 2048,
                "an unbounded diagnostic of {} bytes",
                error.len()
            );
            // Codex framework r1 #6: NULL branches are charged too, and the diagnostic is bounded.
            let branches = " WHEN false THEN NULL".repeat(99_980);
            let error = plan(
                &ctx,
                &format!("SELECT round(CASE{branches} ELSE x END, 2) FROM t"),
                &Policy::ALL,
            )
            .unwrap_err()
            .to_string();
            assert!(
                error.contains("too large to trace"),
                "{}",
                &error[..error.len().min(400)]
            );
            assert!(
                error.len() < 2048,
                "an unbounded diagnostic of {} bytes",
                error.len()
            );
        })
        .unwrap()
        .join()
        .unwrap();
}
