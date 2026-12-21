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

use crate::guard::{GQE_TYPE_KEY, LOAD_RULE_KEY, Policy, SOURCE_TYPE_KEY, with_policies};

/// The TPC-H fixture tables (`gqex_tpch_sf0.01_ddl.json`, the columns used), the Prod-DS tables
/// of query_84 (the columns used) and the tables of the synthetic cases.
const DDL: [&str; 9] = [
    "CREATE TABLE nation (n_nationkey BIGINT NOT NULL, n_name VARCHAR NOT NULL, n_regionkey \
     BIGINT NOT NULL, n_comment VARCHAR NOT NULL)",
    "CREATE TABLE part (p_partkey BIGINT NOT NULL, p_name VARCHAR NOT NULL, p_size INTEGER NOT \
     NULL, p_retailprice DECIMAL(15,2) NOT NULL)",
    "CREATE TABLE customer (c_custkey BIGINT NOT NULL, c_name VARCHAR NOT NULL, c_nationkey \
     BIGINT NOT NULL, c_acctbal DECIMAL(15,2) NOT NULL)",
    // Codex F9 r1 to r4 (the former `truncation.rs` tests), framework r2 #2 (y).
    "CREATE TABLE t (id BIGINT NOT NULL, rk BIGINT NOT NULL, x DOUBLE, y DOUBLE)",
    // Codex F4'a r5: (id, x) rows with x REAL.
    "CREATE TABLE r (id BIGINT NOT NULL, x REAL)",
    // Codex F13 r2: BIGINT values in one group.
    "CREATE TABLE b (g INTEGER, k BIGINT, a DOUBLE)",
    // Prod-DS query_84 (load manifest: DECIMAL(7,2) prices, VARCHAR surrogate keys).
    "CREATE TABLE web_sales (ws_sold_date_sk VARCHAR, ws_ext_sales_price DECIMAL(7,2))",
    "CREATE TABLE catalog_sales (cs_sold_date_sk VARCHAR, cs_ext_sales_price DECIMAL(7,2))",
    "CREATE TABLE date_dim (d_date_sk VARCHAR, d_date_id VARCHAR, d_week_seq INTEGER, \
     d_day_name VARCHAR, d_year INTEGER)",
];

/// How the planner sees the stored FLOAT64 columns (DOUBLE and loader-converted DECIMAL).
#[derive(Clone, Copy, Debug)]
enum Types {
    /// As GQE stores them: FLOAT64.
    Physical,
    /// As the server advertises them: DECIMAL(15, 2).
    Server,
}

/// The DuckDB type name of a DDL column (the load manifest's `duckdb_type`).
fn source_type(t: &DataType) -> String {
    match t {
        DataType::Int8 => "TINYINT".into(),
        DataType::Int16 => "SMALLINT".into(),
        DataType::Int32 => "INTEGER".into(),
        DataType::Int64 => "BIGINT".into(),
        DataType::Float32 => "REAL".into(),
        DataType::Float64 => "DOUBLE".into(),
        DataType::Decimal128(p, s) => format!("DECIMAL({p},{s})"),
        DataType::Date32 => "DATE".into(),
        DataType::Timestamp(..) => "TIMESTAMP".into(),
        DataType::Boolean => "BOOLEAN".into(),
        _ => "VARCHAR".into(),
    }
}

/// A column as the planner sees it with `types`, with its manifest source type if `manifest`.
fn field(name: &str, source: &str, planned: DataType, types: Types, manifest: bool) -> Field {
    // The loader's rule and GQE type for each source type (the campaign's manifests).
    let (rule, gqe) = match source {
        s if s.starts_with("DECIMAL") || s == "HUGEINT" => ("L1", "DOUBLE"),
        "TIMESTAMP" => ("L2", "BIGINT"),
        "REAL" => ("none", "FLOAT"),
        s => ("none", s),
    };
    manifest_field(name, (source, rule, gqe), planned, types, manifest)
}

/// A column with the manifest entry `(source, rule, gqe)` if `manifest`.
fn manifest_field(
    name: &str,
    (source, rule, gqe): (&str, &str, &str),
    planned: DataType,
    types: Types,
    manifest: bool,
) -> Field {
    let stored = matches!(planned, DataType::Float64 | DataType::Decimal128(..));
    let planned = match (types, stored) {
        (Types::Server, true) => DataType::Decimal128(15, 2),
        (Types::Physical, true) => DataType::Float64,
        (_, false) => planned,
    };
    let field = Field::new(name, planned, true);
    match manifest {
        true => field.with_metadata(HashMap::from([
            (SOURCE_TYPE_KEY.to_string(), source.to_string()),
            (LOAD_RULE_KEY.to_string(), rule.to_string()),
            (GQE_TYPE_KEY.to_string(), gqe.to_string()),
        ])),
        false => field,
    }
}

fn register(ctx: &SessionContext, name: &str, fields: Vec<Field>) {
    ctx.register_table(
        name,
        Arc::new(MemTable::try_new(Arc::new(Schema::new(fields)), vec![vec![]]).unwrap()),
    )
    .unwrap();
}

/// The tables with `types`, and with every column's load-manifest source type if `manifest`.
fn context_with(types: Types, manifest: bool) -> SessionContext {
    let ctx = SessionContext::new();
    crate::functions::register_gqe_functions(&ctx);
    let ddl = SessionContext::new();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        for statement in DDL {
            ddl.sql(statement).await.unwrap().collect().await.unwrap();
        }
        for name in ddl
            .catalog("datafusion")
            .unwrap()
            .schema("public")
            .unwrap()
            .table_names()
        {
            let table = ddl.table(name.as_str()).await.unwrap();
            let fields = table
                .schema()
                .as_arrow()
                .fields()
                .iter()
                .map(|f| {
                    let planned = match f.data_type() {
                        DataType::Utf8View | DataType::LargeUtf8 => DataType::Utf8,
                        t => t.clone(),
                    };
                    field(
                        f.name(),
                        &source_type(f.data_type()),
                        planned,
                        types,
                        manifest,
                    )
                })
                .collect();
            register(&ctx, &name, fields);
        }
    });
    let stored = DataType::Float64;
    // Synthetic L1 manifests (Codex F13 r3): DECIMAL(18,2) and HUGEINT sources, and Prod-DS's
    // DECIMAL(7,2) (query_84's web_sales and catalog_sales).
    register(
        &ctx,
        "l1",
        vec![
            field("g", "INTEGER", DataType::Int32, types, manifest),
            field("d18", "DECIMAL(18,2)", stored.clone(), types, manifest),
            field("huge", "HUGEINT", stored.clone(), types, manifest),
            field("d7", "DECIMAL(7,2)", stored.clone(), types, manifest),
            field("e7", "DECIMAL(7,2)", stored.clone(), types, manifest),
            // Codex framework r1 #7, #9: a genuine DOUBLE source (TSBS usage_user) and DECIMAL
            // precisions 15 and 16 (STORED_DECIMAL_DIGITS is 15).
            field("dbl", "DOUBLE", stored.clone(), types, manifest),
            field("d15", "DECIMAL(15,2)", stored.clone(), types, manifest),
            field("d16", "DECIMAL(16,2)", stored, types, manifest),
            field("day", "VARCHAR", DataType::Utf8, types, manifest),
        ],
    );
    // SNB bi-2: a rule-L2 TIMESTAMP as planned (microseconds); ClickBench: hits.eventtime.
    let micros = DataType::Timestamp(datafusion::arrow::datatypes::TimeUnit::Microsecond, None);
    register(
        &ctx,
        "ev",
        vec![
            field("id", "BIGINT", DataType::Int64, types, manifest),
            field("ts", "TIMESTAMP", micros.clone(), types, manifest),
            field("d", "DATE", DataType::Date32, types, manifest),
        ],
    );
    // Codex framework r3: manifest entries that do not establish a stored DECIMAL or an integer.
    register(
        &ctx,
        "bad",
        vec![
            manifest_field(
                "s200",
                ("DECIMAL(7,200)", "L1", "DOUBLE"),
                DataType::Float64,
                types,
                manifest,
            ),
            manifest_field(
                "sfoo",
                ("DECIMAL(7,foo)", "L1", "DOUBLE"),
                DataType::Float64,
                types,
                manifest,
            ),
            manifest_field(
                "l3",
                ("DECIMAL(7,2)", "L3", "DOUBLE"),
                DataType::Float64,
                types,
                manifest,
            ),
            manifest_field(
                "narrow",
                ("BIGINT", "none", "BIGINT"),
                DataType::Int32,
                types,
                manifest,
            ),
            manifest_field(
                "id",
                ("BIGINT", "none", "BIGINT"),
                DataType::Int64,
                types,
                manifest,
            ),
        ],
    );
    // Codex framework r4: a manifest entry without a GQE type.
    register(
        &ctx,
        "incomplete",
        vec![manifest_field(
            "id",
            ("BIGINT", "none", ""),
            DataType::Int64,
            types,
            manifest,
        )],
    );
    register(
        &ctx,
        "hits",
        vec![
            field("userid", "BIGINT", DataType::Int64, types, manifest),
            field("eventtime", "TIMESTAMP", micros.clone(), types, manifest),
            field("searchphrase", "VARCHAR", DataType::Utf8, types, manifest),
            field("paramprice", "BIGINT", DataType::Int64, types, manifest),
        ],
    );
    // F19a: the trading tables (DOUBLE prices, rule-L2 TIMESTAMP stamps), the columns used.
    register(
        &ctx,
        "books",
        vec![
            field("timestamp", "TIMESTAMP", micros.clone(), types, manifest),
            field("symbol", "VARCHAR", DataType::Utf8, types, manifest),
            field("a1price", "DOUBLE", DataType::Float64, types, manifest),
            field("b1price", "DOUBLE", DataType::Float64, types, manifest),
        ],
    );
    register(
        &ctx,
        "trades",
        vec![
            field("timestamp", "TIMESTAMP", micros, types, manifest),
            field("symbol", "VARCHAR", DataType::Utf8, types, manifest),
            field("price", "DOUBLE", DataType::Float64, types, manifest),
            field("amount", "DOUBLE", DataType::Float64, types, manifest),
            field("side", "VARCHAR", DataType::Utf8, types, manifest),
        ],
    );
    ctx
}

/// The tables as the server advertises them, with the load manifest (the campaign's setup).
fn context() -> SessionContext {
    context_with(Types::Server, true)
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
    /// Plans, differently from no policy active: the policy's lowering puts the text into the
    /// canonical Substrait plan, and the plan without policies lacks it.
    Lowers(&'static str),
    /// Fails with an error that contains the text.
    Fails(&'static str),
}
use Expect::*;

/// The canonical Substrait of STDDEV over the DOUBLE cast of the input's first column.
const STDDEV_OF_DOUBLE: &str = "AggregateFunction { function_reference: stddev, arguments: \
                                [FunctionArgument { arg_type: Some(Value(Expression { rex_type: \
                                Some(Cast(Cast { r#type: Some(Type { kind: Some(Fp64(";
const SORT: &str = "GQE does not support a computed sort key over";
const FULL: &str = "GQE does not support a FULL OUTER join condition over";
const ROUND: &str = "GQE supports round only of DOUBLE values in the verified grammar";
const PLACES: &str = "GQE supports round only with literal integer places";
const WINDOW_KEY: &str = "GQE does not support a window partition key outside the verified grammar";
const WINDOW_ARG: &str = "as a window function over a value outside the verified grammar";
const TOO_LARGE: &str = "too large to verify";
const MANIFEST: &str = "GQE verifies new shapes only over load-manifest tables";
const NULLIF: &str = "GQE supports nullif only";
const ANY_VALUE_WINDOW: &str = "GQE does not support ANY_VALUE as a window function";
const ORDERED: &str = "GQE supports ordered windows only";
const LN: &str = "GQE supports ln only";
const STDDEV: &str = "GQE supports STDDEV only";
const RUNNING: &str = "GQE supports running windows only";
// G-CF (crate::folding): a rounding cast to an integer, DATE ± a sub-day interval and constant
// arithmetic with a fractional DOUBLE literal are refused in every query, before any policy
// decides (the cases that used them to reach a policy now stop there). F27c: an integer division
// is DuckDB's DOUBLE division (crate::division); the cases that used it now reach the policies
// with `CAST(a AS DOUBLE) / CAST(b AS DOUBLE)`, or plan where that is DuckDB's result.
const GCF_CAST: &str = "DuckDB rounds to an integer, DataFusion and GQE truncate";
const GCF_DATE: &str = "DataFusion a DATE without it";
const GCF_FRACTION: &str = "with a fractional DOUBLE literal";
// G-CF r2 (Codex review-gcf-f32 r1): a column-free expression outside the reviewed grammar (a
// constant ROUND, a cast to BOOLEAN, a DOUBLE literal cast to a DECIMAL beyond 2^52 units), and an
// interval count that is no written integer, are refused before any policy decides.
const GCF_GRAMMAR: &str = "outside the reviewed grammar of constant expressions";
const GCF_INTERVAL: &str = "it accepts only a written integer count of each unit";

/// The reasons of the policies.
const REASONS: [&str; 12] = [
    SORT, FULL, ROUND, PLACES, WINDOW_KEY, WINDOW_ARG, MANIFEST, NULLIF, ORDERED, LN, STDDEV,
    RUNNING,
];

/// The closing records of the trading queries: the last books row of each 5-minute interval.
macro_rules! closing_books {
    () => {
        "(SELECT time_bucket(INTERVAL '5 minutes', timestamp) AS five_min, MAX(timestamp) AS \
         max_ts FROM books WHERE timestamp >= TIMESTAMP '2022-06-18 00:00:00' AND timestamp < \
         TIMESTAMP '2022-06-19 00:00:00' AND symbol = 'BTC-USD' GROUP BY five_min) AS last_books \
         INNER JOIN books ON books.timestamp = last_books.max_ts AND books.symbol = 'BTC-USD'"
    };
}

/// The closing trades of the trading queries.
macro_rules! closing_trades {
    () => {
        "(SELECT time_bucket(INTERVAL '5 minutes', timestamp) AS five_min, MAX(timestamp) AS \
         max_ts FROM trades WHERE timestamp >= TIMESTAMP '2022-06-18 00:00:00' AND timestamp < \
         TIMESTAMP '2022-06-19 00:00:00' AND symbol = 'BTC-USD' GROUP BY five_min) AS last_trades \
         INNER JOIN trades ON trades.timestamp = last_trades.max_ts AND trades.symbol = 'BTC-USD'"
    };
}

/// Trading C-R: log returns of the closing mid-quotes (LAG of the midpoint, ln).
const C_R: &str = concat!(
    "SELECT last_books.five_min AS interval, books.symbol, LN(books.a1price / 2 + books.b1price / \
     2) - LN(LAG(books.a1price / 2 + books.b1price / 2) OVER (ORDER BY books.timestamp, \
     books.a1price, books.b1price)) AS mid_return FROM ",
    closing_books!(),
    " ORDER BY books.timestamp, books.a1price, books.b1price"
);

/// Trading C-VO1: the hourly STDDEV of C-R's returns.
const C_VO1: &str = concat!(
    "SELECT time_bucket(INTERVAL '1 hour', log_diffs.timestamp) AS one_hour, \
     STDDEV(log_diffs.log_return) AS volatility FROM (SELECT books.timestamp, LN(books.a1price / 2 \
     + books.b1price / 2) - LN(LAG(books.a1price / 2 + books.b1price / 2) OVER (ORDER BY \
     books.timestamp, books.a1price, books.b1price)) AS log_return FROM ",
    closing_books!(),
    ") AS log_diffs GROUP BY one_hour ORDER BY one_hour"
);

/// Trading C-VT: the hourly STDDEV of the closing trade prices' log returns.
const C_VT: &str = concat!(
    "SELECT time_bucket(INTERVAL '1 hour', log_diffs.timestamp) AS one_hour, \
     STDDEV(log_diffs.log_return) AS volatility FROM (SELECT trades.timestamp, LN(trades.price) - \
     LN(LAG(trades.price) OVER (ORDER BY trades.timestamp, trades.price, trades.side)) AS \
     log_return FROM ",
    closing_trades!(),
    ") AS log_diffs GROUP BY one_hour ORDER BY one_hour"
);

/// Prod-DS query_40's NULLIF: a ratio of two keyless COUNTs, the divisor's zero made NULL.
const Q40: &str = "SELECT CAST(CAST(amc AS DECIMAL(15, 4)) AS DOUBLE) / CAST(NULLIF(CAST(pmc AS \
                   DECIMAL(15, 4)), 0) AS DOUBLE) AS r FROM (SELECT count(*) AS amc FROM nation \
                   WHERE n_regionkey = 1) AS a, (SELECT count(*) AS pmc FROM nation WHERE \
                   n_regionkey < 2) AS p";

/// SNB bi-2's sort key (counts of a CASE over a TIMESTAMP and a DATE plus whole days).
const BI_2: &str = "SELECT id, count(CASE WHEN ts < '2010-06-08 00:00:00'::DATE + INTERVAL '100 \
                    days' THEN id ELSE NULL END) AS c1, count(CASE WHEN ts >= '2010-06-08 \
                    00:00:00'::DATE + INTERVAL '100 days' THEN id ELSE NULL END) AS c2 FROM ev \
                    GROUP BY id ORDER BY abs(coalesce(c1, 0) - coalesce(c2, 0)) DESC, id LIMIT 100";

/// SNB bi-8's FULL join and sort key.
const BI_8: &str = "SELECT p.k, p.s FROM (SELECT coalesce(a.n_nationkey, q.k) AS k, CASE WHEN \
                    a.n_nationkey IS NULL THEN 0 ELSE 100 END + coalesce(q.c, 0) AS s FROM nation \
                    a FULL JOIN (SELECT n_regionkey AS k, count(*) AS c FROM nation GROUP BY \
                    n_regionkey) q ON a.n_nationkey = q.k) p ORDER BY p.s + p.k DESC, p.k LIMIT 10";

/// Prod-DS query_84 as written (the columns used).
const Q84: &str = "WITH wscs AS (SELECT sold_date_sk, sales_price FROM (SELECT ws_sold_date_sk AS \
                   sold_date_sk, ws_ext_sales_price AS sales_price FROM web_sales UNION ALL SELECT \
                   cs_sold_date_sk AS sold_date_sk, cs_ext_sales_price AS sales_price FROM \
                   catalog_sales)), wswscs AS (SELECT d_week_seq, SUM(CASE WHEN (d_day_name = \
                   'Sunday') THEN sales_price ELSE NULL END) AS sun_sales, SUM(CASE WHEN \
                   (d_day_name = 'Monday') THEN sales_price ELSE NULL END) AS mon_sales, \
                   ANY_VALUE(d_day_name) AS any_day_name_label, COUNT(DISTINCT d_date_id) AS \
                   distinct_date_id_count FROM wscs, date_dim WHERE d_date_sk = sold_date_sk GROUP \
                   BY d_week_seq) SELECT d_week_seq1, ROUND(CAST(sun_sales1 AS DOUBLE) / \
                   CAST(sun_sales2 AS DOUBLE), 2), ROUND(CAST(mon_sales1 AS DOUBLE) / \
                   CAST(mon_sales2 AS DOUBLE), 2), y.any_day_name_label AS any_day_name_label, \
                   y.distinct_date_id_count AS distinct_date_id_count FROM (SELECT \
                   wswscs.d_week_seq AS d_week_seq1, sun_sales AS sun_sales1, mon_sales AS \
                   mon_sales1, wswscs.any_day_name_label, wswscs.distinct_date_id_count FROM \
                   wswscs, date_dim WHERE date_dim.d_week_seq = wswscs.d_week_seq AND d_year = \
                   1998) AS y, (SELECT wswscs.d_week_seq AS d_week_seq2, sun_sales AS sun_sales2, \
                   mon_sales AS mon_sales2 FROM wswscs, date_dim WHERE date_dim.d_week_seq = \
                   wswscs.d_week_seq AND d_year = 1998 + 1) AS z WHERE d_week_seq1 = d_week_seq2 - \
                   53 ORDER BY d_week_seq1";

/// (origin, SQL, expected outcome), with the server's types and the load manifest.
const CASES: &[(&str, &str, Expect)] = &[
    // ---------------------------------------------------------------- targets
    ("SNB bi-2", BI_2, Plans),
    ("SNB bi-8", BI_8, Plans),
    ("Prod-DS query_84", Q84, Plans),
    // Prod-DS query_27/56/88: AVG(SUM(stored DECIMAL)) partitioned by an integer or text.
    (
        "Prod-DS query_27",
        "SELECT c_nationkey, AVG(SUM(c_acctbal)) OVER (PARTITION BY c_nationkey) AS a FROM \
         customer GROUP BY c_nationkey, c_name ORDER BY c_nationkey, a",
        Plans,
    ),
    (
        "Prod-DS query_56",
        "SELECT c_name, AVG(SUM(c_acctbal)) OVER (PARTITION BY c_name) FROM customer GROUP BY \
         c_name, c_nationkey",
        Plans,
    ),
    // query_56's sort key: arithmetic of stored DECIMAL sums (with the server's types). F31
    // lowers `s - a` itself (`query_56_sort_key_is_lowered`); any other arithmetic stays refused.
    (
        "Prod-DS query_56",
        "SELECT s, a FROM (SELECT c_name, SUM(c_acctbal) AS s, AVG(SUM(c_acctbal)) OVER \
         (PARTITION BY c_name) AS a FROM customer GROUP BY c_name, c_nationkey) q ORDER BY s + a, \
         c_name",
        Fails(SORT),
    ),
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
        Fails(GCF_CAST),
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
        // The base rejects the cast of the advertised DECIMAL(15, 2) itself.
        Fails("GQE does not support a cast from"),
    ),
    (
        "F9 r3 #2",
        "SELECT a.id, b.rk FROM t AS a FULL JOIN t AS b ON a.rk = b.rk AND a.id * (1 / 2) > b.rk",
        Fails(FULL),
    ),
    (
        "F9 r3 #2",
        "SELECT a.id, b.rk FROM (SELECT id, rk, id / 2 AS h FROM t) AS a FULL JOIN t AS b ON a.rk \
         = b.rk AND a.h = b.rk",
        Fails(FULL),
    ),
    // P1 (Codex F9 r4 #1): simplified to the base's bare-column sort.
    (
        "F9 r4 #1 P1",
        "SELECT n_nationkey FROM nation ORDER BY n_nationkey / 1 LIMIT 3",
        Fails(SORT),
    ),
    (
        "F9 r4 #1 P1",
        "SELECT n_nationkey FROM nation ORDER BY CASE WHEN false THEN n_nationkey / 2 ELSE \
         n_nationkey END LIMIT 3",
        Fails(SORT),
    ),
    // P1 (Codex F9 r4 #2): the FULL join becomes the base's INNER equijoin.
    (
        "F9 r4 #2 P1",
        "SELECT a.n_nationkey FROM nation a FULL JOIN nation b ON a.n_nationkey / 1 = \
         b.n_nationkey WHERE a.n_nationkey IS NOT NULL AND b.n_nationkey IS NOT NULL ORDER BY \
         a.n_nationkey LIMIT 3",
        Plans,
    ),
    // Codex framework r1 #1: an optimized bare column proves nothing.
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
    // Computed keys and FULL conditions in the grammar plan.
    ("F9 r3", "SELECT id FROM t ORDER BY id + rk DESC, id", Plans),
    (
        "F9 r3",
        "SELECT id / 2 AS h FROM t ORDER BY h",
        Plans,
    ),
    (
        "F9 r3",
        "SELECT a.id FROM t AS a FULL JOIN t AS b ON a.id = b.rk",
        Plans,
    ),
    (
        "F9 r3",
        "SELECT a.id, b.rk FROM t AS a FULL JOIN t AS b ON a.rk = b.rk AND a.id = b.id",
        Plans,
    ),
    // Outside the grammar: a literal in arithmetic, a non-equality FULL condition.
    (
        "framework r3",
        "SELECT id FROM t ORDER BY CAST(id AS DOUBLE) / 2 + rk DESC, id",
        Fails(SORT),
    ),
    (
        "framework r3",
        "SELECT a.id, b.rk FROM t AS a FULL JOIN t AS b ON a.rk = b.rk AND a.id + 1 > b.rk",
        Fails(FULL),
    ),
    // Codex framework r1 #1: folded integer division picks the CASE branch.
    (
        "framework r1 #1",
        "SELECT a.n_nationkey,b.n_nationkey FROM nation a FULL JOIN nation b ON CASE WHEN 1/2>0 \
         THEN a.n_nationkey ELSE a.n_regionkey END=b.n_nationkey",
        Fails(GCF_GRAMMAR),
    ),
    (
        "framework r1 #1",
        "SELECT a.h, b.n_nationkey FROM (SELECT n_nationkey + (1/2) AS h FROM nation) a FULL JOIN \
         nation b ON a.h = b.n_nationkey",
        Fails(FULL),
    ),
    // Codex framework r1 #2: the key folds to a literal key.
    (
        "framework r1 #2",
        "SELECT n_nationkey FROM nation ORDER BY CASE WHEN 1/2>0 THEN n_nationkey ELSE 0 END, \
         n_nationkey DESC LIMIT 1",
        Fails(GCF_GRAMMAR),
    ),
    // Codex framework r1 #3: a folded inner round inside another candidate.
    (
        "framework r1 #3",
        "SELECT n_nationkey FROM nation ORDER BY n_nationkey/2+round(1,0), n_nationkey DESC LIMIT 1",
        Fails(GCF_GRAMMAR),
    ),
    (
        "framework r1 #3",
        "SELECT round(CAST(n_nationkey/2 AS DOUBLE)+round(1,0),0) FROM nation",
        Fails(GCF_GRAMMAR),
    ),
    // Codex framework r1 #5 (P1): the FULL join becomes INNER.
    (
        "framework r1 #5 P1",
        "SELECT a.n_nationkey FROM nation a FULL JOIN nation b ON a.n_nationkey/1=b.n_nationkey \
         WHERE a.n_nationkey=7 AND b.n_nationkey IS NOT NULL",
        Plans,
    ),
    (
        "framework q56",
        "SELECT c_custkey FROM customer ORDER BY c_acctbal - 1, c_custkey",
        Fails(SORT),
    ),
    // ---------------------------------------------------------------- framework r2
    // #1 (P1): the lowering removes the cast of the rule-L2 timestamp; `/ 1` folds.
    (
        "framework r2 #1 P1",
        "SELECT userid FROM hits ORDER BY userid/1, CAST(eventtime AS TIMESTAMP) LIMIT 3",
        Fails(SORT),
    ),
    // #2: a sub-day interval on a DATE.
    (
        "framework r2 #2",
        "SELECT ROUND(CASE WHEN DATE '2010-01-01' + INTERVAL '1 hour' > DATE '2010-01-01' THEN x \
         ELSE y END,2) FROM t",
        Fails(GCF_DATE),
    ),
    (
        "framework r2 #2",
        "SELECT id FROM t ORDER BY CASE WHEN DATE '2010-01-01' + INTERVAL '1 hour' > DATE \
         '2010-01-01' THEN id ELSE rk END + id LIMIT 1",
        Fails(GCF_DATE),
    ),
    (
        "framework r2 #2",
        "SELECT id, count(CASE WHEN ts < DATE '2010-06-08' + INTERVAL '1 hour' THEN id ELSE NULL \
         END) AS c FROM ev GROUP BY id ORDER BY abs(c), id",
        // The base rejects sub-day temporal arithmetic in a query on timestamp columns.
        Fails("only DATE ± INTERVAL of whole days"),
    ),
    // #3: implicit FLOAT64 casts of stored DECIMALs.
    (
        "framework r2 #3",
        "SELECT c_custkey FROM customer ORDER BY (c_acctbal + 0.1) - c_acctbal, c_custkey LIMIT 1",
        Fails(SORT),
    ),
    (
        "framework r2 #3",
        "SELECT a.c_custkey FROM customer a FULL JOIN customer b ON a.c_custkey = b.c_custkey AND \
         (a.c_acctbal + 0.1) - a.c_acctbal = 0.1",
        Fails(FULL),
    ),
    // #4: a DECIMAL(15, 2) cast of a DOUBLE source is not an identity.
    (
        "framework r2 #4",
        "SELECT ROUND(CAST(CAST(dbl AS DECIMAL(15,2)) AS DOUBLE),1) FROM l1",
        Fails(ROUND),
    ),
    (
        "framework r2 #4",
        "SELECT MIN(g) OVER (PARTITION BY CAST(dbl AS DECIMAL(15,2))) FROM l1",
        Fails(WINDOW_KEY),
    ),
    // #5: DECIMAL(18,2) and HUGEINT sources in every policy.
    (
        "framework r2 #5",
        "SELECT a.g FROM l1 a FULL JOIN l1 b ON a.d18 = b.d18",
        Fails(FULL),
    ),
    (
        "framework r2 #5",
        "SELECT a.g FROM l1 a FULL JOIN l1 b ON a.huge = b.huge",
        Fails(FULL),
    ),
    (
        "framework r2 #5",
        "SELECT g FROM l1 ORDER BY -d18",
        Fails(SORT),
    ),
    (
        "framework r2 #5",
        "SELECT g FROM l1 ORDER BY -huge",
        Fails(SORT),
    ),
    // #6: a folded round, and MIN of constants, inside another candidate.
    (
        "framework r2 #6",
        "SELECT id FROM t ORDER BY round(0.285,2)*id-0.285*id, id LIMIT 1",
        Fails(GCF_GRAMMAR),
    ),
    // F27b admits FROM-less SELECTs as literal sources; the DECIMAL literals stay outside.
    (
        "framework r2 #6",
        "SELECT id FROM t, (SELECT MIN(a) AS m FROM (SELECT 0.285 AS a UNION ALL SELECT 0.29)) q \
         ORDER BY m * id - 0.285 * id, id LIMIT 1",
        Fails(SORT),
    ),
    // #10: places through casts.
    (
        "framework r2 #10",
        "SELECT ROUND(x, 2::BOOLEAN::INTEGER) FROM t",
        Fails(GCF_GRAMMAR),
    ),
    // ---------------------------------------------------------------- framework r3
    // #1: a fractional month reaches the plan as whole days; intervals are checked on the SQL.
    (
        "framework r3 #1",
        "SELECT id FROM ev ORDER BY CASE WHEN d < DATE '2010-01-01' + INTERVAL '0.5' MONTH THEN \
         id ELSE NULL END + id, id LIMIT 1",
        Fails(GCF_INTERVAL),
    ),
    (
        "framework r3 #1",
        "SELECT id FROM ev ORDER BY CASE WHEN d < DATE '2010-01-01' + INTERVAL '15 days' THEN id \
         ELSE NULL END + id, id LIMIT 1",
        Plans,
    ),
    (
        "framework r3 #1",
        "SELECT id FROM ev ORDER BY CASE WHEN d < DATE '2010-01-01' + INTERVAL 15 DAY THEN id \
         ELSE NULL END + id, id LIMIT 1",
        Plans,
    ),
    // #2: GROUP BY and PARTITION BY keys belong to the lineage.
    (
        "framework r3 #2",
        "SELECT id FROM (SELECT id, SUM(rk) OVER (PARTITION BY grp) s FROM (SELECT id,rk,id/2 grp \
         FROM t)) ORDER BY s+id,id LIMIT 1",
        Fails(SORT),
    ),
    (
        "framework r3 #2",
        "SELECT ROUND(CAST(c AS DOUBLE),0) FROM (SELECT id/2 AS g, COUNT(*) AS c FROM t GROUP BY \
         id/2) q",
        Fails(ROUND),
    ),
    (
        "framework r3 #2",
        "SELECT rk FROM (SELECT rk, COUNT(*) AS c FROM t GROUP BY rk) q ORDER BY c + rk, rk",
        Plans,
    ),
    // #3: integer multiplication leaves INT64 (DuckDB computes HUGEINT); + and - stay (class B).
    (
        "framework r3 #3",
        "SELECT rk FROM t GROUP BY rk ORDER BY SUM(id)*SUM(id),rk LIMIT 1",
        Fails(SORT),
    ),
    (
        "framework r3 #3",
        "SELECT rk FROM t GROUP BY rk ORDER BY SUM(id)+SUM(id),rk LIMIT 1",
        Plans,
    ),
    // #4: AVG of a stored DECIMAL is a DOUBLE; it is not summed or rounded.
    (
        "framework r3 #4",
        "SELECT ROUND(CAST(SUM(z) AS DOUBLE),3) FROM (SELECT g, AVG(e7) AS z FROM l1 GROUP BY g) q",
        Fails(ROUND),
    ),
    (
        "framework r3 #4",
        "SELECT g, ROUND(AVG(d7), 2) FROM l1 GROUP BY g",
        Fails(ROUND),
    ),
    (
        "framework r3 #4",
        "SELECT MAX(z) OVER (PARTITION BY g) FROM (SELECT g, AVG(e7) AS z FROM l1 GROUP BY g) q",
        Fails(WINDOW_ARG),
    ),
    // #5: COUNT(*) over a relation without the manifest.
    (
        "framework r3 #5",
        "SELECT ROUND(CAST(COUNT(*) AS DOUBLE),2) FROM (VALUES (1), (2)) v(x)",
        Fails(MANIFEST),
    ),
    // F27b: a FROM-less SELECT is one row of literals (F27d computes it on the GPU); the COUNT is
    // over the manifest table t.
    (
        "framework r3 #5",
        "SELECT ROUND(CAST(c AS DOUBLE),2) FROM (SELECT COUNT(*) AS c FROM t) q, (SELECT 1 AS one) \
         o",
        Plans,
    ),
    // #6 (an exhausted budget without a surviving new shape), #7 (charged walks) and #8 (the
    // renderer): tracing_is_memoized_and_bounded.
    // #9: stored-DECIMAL provenance through COUNT and CASE predicates.
    (
        "framework r3 #9",
        "SELECT c_custkey FROM customer GROUP BY c_custkey ORDER BY COUNT(c_acctbal) + c_custkey",
        Fails(SORT),
    ),
    (
        "framework r3 #9",
        "SELECT a.c_custkey FROM customer a FULL JOIN customer b ON CASE WHEN a.c_acctbal IS NULL \
         THEN a.c_custkey ELSE a.c_nationkey END = b.c_custkey",
        Fails(FULL),
    ),
    (
        "framework r3 #9",
        "SELECT MAX(c_custkey) OVER (PARTITION BY CASE WHEN c_acctbal IS NULL THEN 1 ELSE 0 END) \
         FROM customer",
        Fails(WINDOW_KEY),
    ),
    // #10: the manifest entry establishes the class.
    (
        "framework r3 #10",
        "SELECT ROUND(CAST(s200 AS DOUBLE),2) FROM bad",
        Fails(ROUND),
    ),
    (
        "framework r3 #10",
        "SELECT ROUND(CAST(sfoo AS DOUBLE),2) FROM bad",
        Fails(ROUND),
    ),
    (
        "framework r3 #10",
        "SELECT ROUND(CAST(l3 AS DOUBLE),2) FROM bad",
        Fails(ROUND),
    ),
    (
        "framework r3 #10",
        "SELECT id FROM bad ORDER BY narrow + id",
        Fails(SORT),
    ),
    // Adversarial r4: a DISTINCT over a stored DECIMAL decides the multiplicity of a count.
    (
        "framework r4",
        "SELECT c_custkey FROM (SELECT c_custkey, COUNT(*) AS c FROM (SELECT DISTINCT c_custkey, \
         c_acctbal FROM customer) u GROUP BY c_custkey) q ORDER BY c + c_custkey, c_custkey",
        Fails(SORT),
    ),
    (
        "framework r4",
        "SELECT rk FROM (SELECT rk, COUNT(*) AS c FROM (SELECT DISTINCT rk, id FROM t) u GROUP BY \
         rk) q ORDER BY c + rk, rk",
        Plans,
    ),
    // Adversarial r4: the analyzer's widening of an INTEGER to BIGINT is an implicit coercion.
    // F27b (SNB bi-20 `e.w + p.w`) admits the widening of a bare narrower integer column, as F24
    // does under SUM; a widening of a computed integer stays outside (F24 nested, below).
    (
        "framework r4",
        "SELECT g FROM (SELECT g, COUNT(*) AS c FROM l1 GROUP BY g) q ORDER BY c + g, g",
        Plans,
    ),
    // Adversarial r4: a DOUBLE MIN, a key over an AVG, a literal in integer arithmetic.
    (
        "framework r4",
        "SELECT ROUND(MIN(dbl), 1) FROM l1",
        Fails(ROUND),
    ),
    (
        "framework r4",
        "SELECT MIN(g) OVER (PARTITION BY z) FROM (SELECT g, AVG(e7) AS z FROM l1 GROUP BY g) q",
        Fails(WINDOW_KEY),
    ),
    (
        "framework r4",
        "SELECT id FROM t ORDER BY id + 1",
        Fails(SORT),
    ),
    // Adversarial r4: a bounded frame without an order depends on the order of the rows.
    (
        "framework r4",
        "SELECT MIN(c_custkey) OVER (PARTITION BY c_nationkey ROWS BETWEEN 1 PRECEDING AND \
         CURRENT ROW) FROM customer",
        Fails(WINDOW_ARG),
    ),
    // Adversarial r4: no DOUBLE sort keys (NaN, -0.0) and no MIN/MAX windows of DOUBLE values.
    (
        "framework r4",
        "SELECT id FROM t ORDER BY CAST(id AS DOUBLE) / CAST(rk AS DOUBLE), id",
        Fails(SORT),
    ),
    (
        "framework r4",
        "SELECT MIN(x) OVER (PARTITION BY id) FROM t",
        Fails(WINDOW_ARG),
    ),
    // ---------------------------------------------------------------- framework r4
    // #1 (class B, base grouping): COUNT(*) reads no column, so a DISTINCT or GROUP BY on an
    // integer division below it is not traced (KNOWN-GQE-LIMITS B-28, NUMERIC-DOMAIN-POLICY
    // "Class A = changed code only").
    (
        "framework r4 #1 class B",
        "SELECT ROUND(CAST(COUNT(*) AS DOUBLE),0) FROM (SELECT DISTINCT d_year/2 AS g FROM \
         date_dim) q",
        Plans,
    ),
    // #2: an aggregate output, key or value, is decided by every GROUP BY key of its node.
    (
        "framework r4 #2",
        "SELECT ROUND(CAST(COUNT(d_year) AS DOUBLE),0) FROM (SELECT d_year FROM date_dim GROUP BY \
         d_year,d_week_seq/2) q",
        Fails(ROUND),
    ),
    // #3: typed_nulls_decide_the_class (with the physical FLOAT64 types; with the server's
    // types the base rejects the DOUBLE-to-DECIMAL cast first).
    // Minor: CASE branches of different engine integer types (INT64 sum, INT32 column).
    (
        "framework r4 minor",
        "SELECT d_week_seq FROM date_dim ORDER BY CASE WHEN d_day_name='Sunday' THEN \
         d_year+d_week_seq ELSE d_year END, d_date_sk",
        Fails(SORT),
    ),
    // ---------------------------------------------------------------- framework r5
    // Major: the analyzer's INT32 NULL beside an INT64 sum (the engine's CASE asserts equal
    // types); the written NULL::INTEGER form fails too.
    (
        "framework r5 major",
        "SELECT d_date_sk FROM date_dim ORDER BY CASE WHEN d_day_name='Sunday' THEN \
         d_year+d_week_seq ELSE NULL END,d_date_sk",
        Fails(SORT),
    ),
    (
        "framework r5 major",
        "SELECT d_date_sk FROM date_dim ORDER BY CASE WHEN d_day_name='Sunday' THEN \
         d_year+d_week_seq ELSE NULL::INTEGER END,d_date_sk",
        Fails(SORT),
    ),
    // Control (Codex framework r6): an INT32 NULL beside an INT32 column is accepted. The
    // projected sort-key columns keep the projection that otherwise varies between runs.
    (
        "framework r6 control",
        "SELECT d_date_sk, d_day_name, d_year FROM date_dim ORDER BY CASE WHEN \
         d_day_name='Sunday' THEN d_year ELSE NULL END,d_date_sk",
        Plans,
    ),
    // Minor: a manifest entry without a GQE type.
    (
        "framework r4 minor",
        "SELECT ROUND(CAST(COUNT(*) AS DOUBLE),0) FROM incomplete",
        Fails(MANIFEST),
    ),
    // ---------------------------------------------------------------- F13 (round)
    (
        "F13 r1 #1",
        "SELECT ROUND(p_size, -1) FROM part",
        Fails(ROUND),
    ),
    // A constant: DataFusion folds it, as on the base (P1). G-CF r2: a constant ROUND is
    // outside the reviewed grammar of constants.
    (
        "F13 r1 #1 P1",
        "SELECT ROUND(2147483647::INTEGER,-1) AS r FROM nation",
        Fails(GCF_GRAMMAR),
    ),
    (
        "F13 r1 #2",
        "SELECT ROUND(CASE WHEN p_size=1 THEN p_size ELSE 9007199254740993 END,0)-9007199254740992 \
         FROM part",
        Fails(ROUND),
    ),
    (
        "F13 r1 #3",
        "SELECT ROUND(p_size * 0.285,2) FROM part",
        Fails(ROUND),
    ),
    (
        "F13 r1 #4",
        "SELECT ROUND(CAST(p_size AS DECIMAL(7,2)),21)=CAST(p_size AS DECIMAL(7,2)) FROM part",
        Fails(ROUND),
    ),
    (
        "F13 r2 #3",
        "SELECT ROUND(AVG(n_nationkey),0) FROM nation",
        Fails(ROUND),
    ),
    (
        "F13 r2 #3",
        "SELECT g, ROUND(AVG(k),0) FROM b GROUP BY g",
        Fails(ROUND),
    ),
    // P1 (Codex F13 r2 #4): folded and pruned.
    (
        "F13 r2 #4 P1",
        "SELECT n_nationkey, round(1.5::DOUBLE) AS r FROM nation",
        Fails(GCF_GRAMMAR),
    ),
    (
        "F13 r2 #4 P1",
        "SELECT n_nationkey FROM (SELECT n_nationkey, round(n_regionkey,0) AS r FROM nation) s",
        Plans,
    ),
    (
        "F13 r2 #5",
        "SELECT ROUND(CAST(n_nationkey AS REAL),2) FROM nation",
        Fails(ROUND),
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
        Fails(ROUND),
    ),
    (
        "F13 r3 #2",
        "SELECT ROUND(CAST(SUM(huge) AS DOUBLE),0) FROM l1",
        Fails(ROUND),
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
        Fails(ROUND),
    ),
    // F13 r2 #1, #2: query_84's form over the synthetic manifest.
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
        Fails(PLACES),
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
        Fails(WINDOW_ARG),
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
        Fails(ROUND),
    ),
    // Every round candidate of the query decides.
    (
        "framework",
        "SELECT round(x, 2), round(1.5::DOUBLE, 0) FROM t",
        Fails(GCF_GRAMMAR),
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
        Fails(GCF_FRACTION),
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
        Fails(GCF_GRAMMAR),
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
    // P1: ordered windows (Prod-DS query_46) are not new.
    (
        "corpus P1",
        "SELECT MAX(s) OVER (PARTITION BY n_regionkey ORDER BY n_nationkey ROWS BETWEEN UNBOUNDED \
         PRECEDING AND CURRENT ROW) FROM (SELECT n_regionkey, n_nationkey, SUM(n_nationkey) OVER \
         (PARTITION BY n_regionkey ORDER BY n_nationkey) AS s FROM nation) q",
        Plans,
    ),
    // F34: running SUM of integers, MIN/MAX of integers and DATE plan as before; DOUBLE and
    // DECIMAL values outside the exact lowering and other frames are refused.
    (
        "F34",
        "SELECT MIN(n_nationkey) OVER (PARTITION BY n_regionkey ORDER BY n_name) FROM nation",
        Plans,
    ),
    (
        "F34",
        "SELECT SUM(p_size) OVER (ORDER BY p_partkey) FROM part",
        Plans,
    ),
    (
        "F34",
        "SELECT SUM(c_acctbal) OVER (PARTITION BY c_nationkey ORDER BY c_custkey) FROM customer",
        Fails(RUNNING),
    ),
    (
        "F34",
        "SELECT MAX(c_acctbal) OVER (PARTITION BY c_nationkey ORDER BY c_custkey ROWS BETWEEN \
         UNBOUNDED PRECEDING AND CURRENT ROW) FROM customer",
        Fails(RUNNING),
    ),
    (
        "F34",
        "SELECT MAX(x) OVER (PARTITION BY rk ORDER BY id) FROM t",
        Fails(RUNNING),
    ),
    (
        "F34",
        "SELECT SUM(n_nationkey) OVER (PARTITION BY n_regionkey ORDER BY n_nationkey ROWS BETWEEN \
         1 PRECEDING AND CURRENT ROW) FROM nation",
        Fails(RUNNING),
    ),
    (
        "F34",
        "SELECT SUM(n_nationkey) OVER (PARTITION BY n_regionkey ORDER BY n_nationkey RANGE BETWEEN \
         UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) FROM nation",
        Fails(RUNNING),
    ),
    (
        "F4'a",
        "SELECT MIN(n_nationkey) OVER (PARTITION BY n_regionkey) FROM nation",
        Plans,
    ),
    (
        "F4'a",
        "SELECT MAX(c_acctbal) OVER (PARTITION BY c_nationkey + c_custkey) FROM customer",
        Plans,
    ),
    (
        "framework r3",
        "SELECT MAX(c_acctbal) OVER (PARTITION BY c_nationkey + 1) FROM customer",
        Fails(WINDOW_KEY),
    ),
    // AVG of integers: DuckDB sums them exactly, GQE in FLOAT64.
    (
        "framework r3",
        "SELECT AVG(p_size) OVER (PARTITION BY p_partkey) FROM part",
        Fails(WINDOW_ARG),
    ),
    // ---------------------------------------------------------------- F17 (OVER (), nullif)
    // MIN/MAX of a bare VARCHAR column over the whole input (Prod-DS query_30, query_62).
    (
        "Prod-DS query_30",
        "SELECT n_nationkey, max(n_name) OVER () AS a, min(n_comment) OVER () AS b FROM nation \
         ORDER BY n_nationkey DESC",
        Plans,
    ),
    (
        "Prod-DS query_62",
        "SELECT DISTINCT n_regionkey, max(n_name) OVER () AS a, min(n_name) OVER () AS b FROM \
         nation ORDER BY n_regionkey DESC",
        Plans,
    ),
    (
        "F17 OVER () of a VARCHAR through UNION ALL",
        "SELECT DISTINCT max(s) OVER () AS a, min(s) OVER () AS b FROM (SELECT n_name AS s FROM \
         nation UNION ALL SELECT p_name AS s FROM part) AS u",
        Plans,
    ),
    // Integer MIN OVER () plans as on the base (GQE's plan_window refuses it).
    (
        "F17 design review #5",
        "SELECT n_nationkey, min(n_nationkey) OVER () AS m FROM nation",
        Plans,
    ),
    (
        "F17 design review #5",
        "SELECT n_nationkey, max(n_name) OVER (PARTITION BY n_regionkey) AS m FROM nation",
        Fails(WINDOW_ARG),
    ),
    (
        "F17 design review #5",
        "SELECT n_nationkey, max(CASE WHEN n_name = 'BRAZIL' THEN NULL ELSE n_name END) OVER () \
         AS m FROM nation",
        Fails(WINDOW_ARG),
    ),
    // ---------------------------------------------------------------- F37 (ANY_VALUE OVER ())
    // ANY_VALUE of a bare VARCHAR column over the whole input (Prod-DS query_62): the F17 path.
    (
        "Prod-DS query_62 (F37)",
        "SELECT DISTINCT n_name, max(n_comment) OVER () AS a, any_value(n_comment) OVER () AS b \
         FROM nation ORDER BY n_name DESC",
        Plans,
    ),
    (
        "F37 partitioned ANY_VALUE",
        "SELECT n_nationkey, any_value(n_name) OVER (PARTITION BY n_regionkey) AS a FROM nation",
        Fails(ANY_VALUE_WINDOW),
    ),
    (
        "F37 ordered ANY_VALUE",
        "SELECT n_nationkey, any_value(n_name) OVER (ORDER BY n_nationkey) AS a FROM nation",
        Fails(ANY_VALUE_WINDOW),
    ),
    (
        "F37 bounded ANY_VALUE",
        "SELECT n_nationkey, any_value(n_name) OVER (ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) AS \
         a FROM nation",
        Fails(ANY_VALUE_WINDOW),
    ),
    (
        "F37 integer ANY_VALUE",
        "SELECT n_name, any_value(n_nationkey) OVER () AS a FROM nation",
        Fails(WINDOW_ARG),
    ),
    (
        "F37 computed ANY_VALUE",
        "SELECT n_nationkey, any_value(CASE WHEN n_name = 'BRAZIL' THEN NULL ELSE n_name END) OVER \
         () AS a FROM nation",
        Fails(ANY_VALUE_WINDOW),
    ),
    ("Prod-DS query_40", Q40, Plans),
    (
        "F17 nullif of a grouped COUNT",
        "SELECT n_regionkey, CAST(NULLIF(CAST(count(CASE WHEN n_name = 'CHINA' THEN n_name ELSE \
         NULL END) AS DECIMAL(15, 4)), 0) AS DOUBLE) AS c FROM nation GROUP BY n_regionkey",
        Plans,
    ),
    (
        "F17 nullif in HAVING",
        "SELECT n_regionkey FROM nation GROUP BY n_regionkey HAVING CAST(NULLIF(CAST(count(*) AS \
         DECIMAL(15, 4)), 0) AS DOUBLE) IS NULL",
        Plans,
    ),
    // Codex F17 design review #8: a SUM is not a COUNT, also beside a MAX of the same column.
    (
        "F17 design review #8",
        "SELECT CAST(NULLIF(CAST(sum(n_nationkey) AS DECIMAL(15, 4)), 0) AS DOUBLE) AS s FROM \
         nation",
        Fails(NULLIF),
    ),
    (
        "F17 design review #8",
        "SELECT CAST(NULLIF(s, d) AS DOUBLE) AS r FROM (SELECT sum(c_acctbal) AS s, \
         max(c_acctbal) AS d FROM customer) AS u",
        Fails(NULLIF),
    ),
    (
        "F17 design review #8",
        "SELECT CAST(NULLIF(CAST(c AS DECIMAL(15, 4)), 0) AS DOUBLE) AS r FROM (SELECT \
         sum(n_nationkey) AS c FROM nation UNION ALL SELECT count(*) AS c FROM nation) AS u",
        Fails(NULLIF),
    ),
    (
        "F17 design review #8",
        "SELECT CAST(NULLIF(CAST(m AS DECIMAL(15, 4)), 0) AS DOUBLE) AS r FROM (SELECT max(c) AS \
         m FROM (SELECT count(*) AS c FROM nation GROUP BY n_regionkey) AS g) AS h",
        Fails(NULLIF),
    ),
    // Codex F17 design review #6: the result type would be DataFusion's coerced type.
    (
        "F17 design review #6",
        "SELECT CAST(NULLIF(p_size, p_partkey) AS DOUBLE) AS r FROM part",
        Fails(NULLIF),
    ),
    (
        "F17 design review #6",
        "SELECT NULLIF(CAST(count(*) AS DECIMAL(15, 4)), 0) AS c FROM nation",
        Fails(NULLIF),
    ),
    (
        "F17 design review #6",
        "SELECT NULLIF(CAST(count(*) AS DECIMAL(15, 4)), 0) + 1 AS c FROM nation",
        Fails(NULLIF),
    ),
    // Codex F17 design review #7: only the zero, no other literal.
    (
        "F17 design review #7",
        "SELECT CAST(NULLIF(CAST(p_retailprice AS DECIMAL(15, 15)), 0.562967702046481) AS DOUBLE) \
         AS r FROM part",
        Fails(NULLIF),
    ),
    (
        "F17 design review #7",
        "SELECT CAST(NULLIF(CAST(count(*) AS DECIMAL(15, 4)), 25) AS DOUBLE) AS c FROM nation",
        Fails(NULLIF),
    ),
    // Codex F17 design review #9: no general operands.
    (
        "F17 design review #9",
        "SELECT CAST(NULLIF(count(*), 0) AS DOUBLE) AS c FROM nation",
        Fails(NULLIF),
    ),
    (
        "F17 design review #9",
        "SELECT CAST(NULLIF(n_nationkey, 0) AS DOUBLE) AS k FROM nation",
        Fails(NULLIF),
    ),
    (
        "F17 design review #9",
        "SELECT NULLIF(n_name, 'CHINA') AS n FROM nation",
        Fails(NULLIF),
    ),
    (
        "F17 design review #9",
        "SELECT CAST(NULLIF(CAST(c_acctbal AS DOUBLE), 0) AS DOUBLE) AS b FROM customer",
        Fails(NULLIF),
    ),
    // ---------------------------------------------------------------- F19a: ordered windows
    // The trading targets (Codex F19 design review: LAG offset 1 of the two manifest DOUBLE forms,
    // ln, STDDEV_SAMP of the log returns grouped by a TIMESTAMP bucket).
    ("trading C-R", C_R, Plans),
    ("trading C-VO1", C_VO1, Plans),
    ("trading C-VT", C_VT, Plans),
    // RANK and ROW_NUMBER over integer and string keys (#1, #3), also DESC and a repeated key.
    (
        "F19 design review #3",
        "SELECT n_nationkey, rank() OVER (PARTITION BY n_regionkey ORDER BY n_name DESC) AS r \
         FROM nation",
        Plans,
    ),
    (
        "F19 design review #12",
        "SELECT n_nationkey, rank() OVER (PARTITION BY n_regionkey ORDER BY n_regionkey, \
         n_nationkey) AS r FROM nation",
        Plans,
    ),
    (
        "F19 design review #1",
        "SELECT n_name, row_number() OVER (ORDER BY n_nationkey) AS rn FROM nation",
        Plans,
    ),
    // LAG with the written offset 1.
    (
        "F19 design review #10",
        "SELECT LAG(price, 1) OVER (ORDER BY timestamp, price, side) AS p FROM trades",
        Plans,
    ),
    // RANK over DOUBLE or stored DECIMAL keys (Prod-DS q4, q35 shapes): refused until exact
    // numeric ranking (#4).
    (
        "F19 design review #4",
        "SELECT rank() OVER (ORDER BY price) AS r FROM trades",
        Fails(ORDERED),
    ),
    (
        "F19 design review #4",
        "SELECT c_custkey, rank() OVER (PARTITION BY c_nationkey ORDER BY c_acctbal DESC) AS r \
         FROM customer",
        Fails(ORDERED),
    ),
    (
        "F19 design review #4",
        "SELECT c_custkey, row_number() OVER (PARTITION BY c_acctbal ORDER BY c_custkey) AS r \
         FROM customer",
        Fails(ORDERED),
    ),
    // LAG: only offset 1, no default, no PARTITION BY, only the two trading forms (#10, #11).
    (
        "F19 design review #10",
        "SELECT LAG(price, 2) OVER (ORDER BY timestamp, price, side) AS p FROM trades",
        Fails(ORDERED),
    ),
    (
        "F19 design review #10",
        "SELECT LAG(price, 1, 0.0) OVER (ORDER BY timestamp, price, side) AS p FROM trades",
        Fails(ORDERED),
    ),
    (
        "F19 design review #11",
        "SELECT LAG(price) OVER (PARTITION BY side ORDER BY timestamp, price) AS p FROM trades",
        Fails(ORDERED),
    ),
    (
        "F19 design review #11",
        "SELECT LAG(c_acctbal) OVER (ORDER BY c_custkey) AS p FROM customer",
        Fails(ORDERED),
    ),
    (
        "F19 design review #11",
        "SELECT LAG(a1price + b1price) OVER (ORDER BY timestamp) AS p FROM books",
        Fails(ORDERED),
    ),
    (
        "F19 design review #11",
        "SELECT LAG(n_nationkey) OVER (ORDER BY n_name) AS p FROM nation",
        Fails(ORDERED),
    ),
    // ln: only of the trading forms (DuckDB raises on zero and negatives, the engine checks).
    ("F19 ln", "SELECT ln(p_size) AS l FROM part", Fails(LN)),
    (
        "F19 ln",
        "SELECT ln(c_acctbal) AS l FROM customer",
        Fails(LN),
    ),
    (
        "F19 ln",
        "SELECT ln(a1price + b1price) AS l FROM books",
        Fails(LN),
    ),
    ("F19 ln", "SELECT ln(price) AS l FROM trades", Plans),
    // STDDEV: only STDDEV_SAMP of the log returns, grouped by keys.
    (
        "F19 stddev",
        "SELECT side, stddev_pop(ln(price)) AS s FROM trades GROUP BY side",
        Fails(STDDEV),
    ),
    // F43c: STDDEV_SAMP of an INTEGER column (Prod-DS query_5), not of a DECIMAL or a computed
    // integer.
    // F43c r2 (build-092): GQE computes STDDEV of FLOAT64 values only, so the lowering casts the
    // INTEGER argument to DOUBLE (as DuckDB's STDDEV_SAMP does) under the measure.
    (
        "F43c stddev",
        "SELECT stddev(p_size) AS s FROM part",
        Lowers(STDDEV_OF_DOUBLE),
    ),
    (
        "F43c stddev",
        "SELECT stddev(p_retailprice) AS s FROM part",
        Fails(STDDEV),
    ),
    (
        "F43c stddev",
        "SELECT stddev(p_size + 1) AS s FROM part",
        Fails(STDDEV),
    ),
    (
        "F19 stddev",
        "SELECT price, stddev(ln(price)) AS s FROM trades GROUP BY price",
        Fails(STDDEV),
    ),
    (
        "F19 stddev",
        "SELECT side, stddev(ln(price)) AS s FROM trades GROUP BY side",
        Plans,
    ),
    // ---------------------------------------------------------------- Codex F19a r1
    // #1: keys that differ only in a zero and a NULL literal (ClickBench). The engine keeps both
    // (plan_join_test OrderedWindowKeepsKeysThatDifferOnlyInNullLiterals); the guard admits them.
    (
        "Codex F19a r1 #1",
        "SELECT rank() OVER (PARTITION BY CASE WHEN searchphrase = '' THEN 0 ELSE paramprice END \
         ORDER BY CASE WHEN searchphrase = '' THEN NULL ELSE paramprice END) AS r FROM hits",
        Plans,
    ),
    // #3: a STDDEV result is only output: no HAVING, sort key or later grouping over it.
    (
        "Codex F19a r1 #3",
        "SELECT date_trunc('hour', timestamp) AS h, stddev(ln(price)) AS vol FROM trades \
         WHERE symbol = 'ETH-USD' AND price = 1043 AND timestamp >= TIMESTAMP '2022-06-19' \
         AND timestamp < TIMESTAMP '2022-06-21' GROUP BY h HAVING stddev(ln(price)) > 0",
        Fails(STDDEV),
    ),
    (
        "Codex F19a r1 #3",
        "SELECT side, stddev(ln(price)) AS s FROM trades GROUP BY side ORDER BY s",
        Fails(STDDEV),
    ),
    (
        "Codex F19a r1 #3",
        "SELECT s, count(*) AS c FROM (SELECT side, stddev(ln(price)) AS s FROM trades \
         GROUP BY side) t GROUP BY s",
        Fails(STDDEV),
    ),
    (
        "Codex F19a r1 #3",
        "SELECT side, stddev(ln(price)) AS s FROM trades GROUP BY side ORDER BY side",
        Plans,
    ),
    // Codex F19a r2: a STDDEV result is only a plain output (an allowlist on the final plan). The
    // four ETH-USD trades of 22:56:19 and 22:56:20 hold the same two prices in opposite orders:
    // DuckDB's STDDEVs differ in the last bits, GQE's two-pass ones are equal.
    (
        "Codex F19a r2 #1",
        "SELECT DISTINCT stddev(ln(price)) AS s FROM trades WHERE symbol = 'ETH-USD' AND timestamp >= TIMESTAMP '2022-06-20 22:56:19' \
         AND timestamp < TIMESTAMP '2022-06-20 22:56:21' \
         GROUP BY date_trunc('second', timestamp)",
        Fails(STDDEV),
    ),
    (
        "Codex F19a r2 #2",
        "SELECT date_trunc('second', timestamp) AS h, \
         stddev(ln(price)) > 0.000050263043688 AS high_vol FROM trades WHERE symbol = 'ETH-USD' AND timestamp >= TIMESTAMP '2022-06-20 22:56:19' \
         AND timestamp < TIMESTAMP '2022-06-20 22:56:21' GROUP BY h ORDER BY h",
        Fails(STDDEV),
    ),
    (
        "Codex F19a r2 #2",
        "SELECT side, CASE WHEN stddev(ln(price)) > 0 THEN 1 ELSE 0 END AS c FROM trades \
         GROUP BY side",
        Fails(STDDEV),
    ),
    (
        "Codex F19a r2 #2",
        "SELECT side, stddev(ln(price)) * 100 AS s FROM trades GROUP BY side",
        Fails(STDDEV),
    ),
    (
        "Codex F19a r2 #3",
        "SELECT count(*) AS c FROM trades WHERE symbol = 'ETH-USD' AND timestamp >= TIMESTAMP '2022-06-20 22:56:19' \
         AND timestamp < TIMESTAMP '2022-06-20 22:56:21' \
         AND (SELECT stddev(ln(price)) FROM trades WHERE symbol = 'ETH-USD' \
         AND timestamp >= TIMESTAMP '2022-06-20 22:56:19' \
         AND timestamp < TIMESTAMP '2022-06-20 22:56:20') \
         < (SELECT stddev(ln(price)) FROM trades WHERE symbol = 'ETH-USD' \
         AND timestamp >= TIMESTAMP '2022-06-20 22:56:20' \
         AND timestamp < TIMESTAMP '2022-06-20 22:56:21')",
        Fails(STDDEV),
    ),
    (
        "Codex F19a r2 #3",
        "SELECT side FROM trades t WHERE EXISTS (SELECT stddev(ln(price)) AS s FROM trades u \
         WHERE u.side = t.side)",
        Fails(STDDEV),
    ),
    (
        "Codex F19a r2 #3",
        "SELECT side FROM trades WHERE ln(price) IN (SELECT stddev(ln(price)) FROM trades \
         GROUP BY side)",
        Fails(STDDEV),
    ),
    // F43c: an inner join passes a STDDEV result on (tests/stddev_checks.rs), but no join
    // condition, equality, zero literal or disjunction reads one.
    (
        "Codex F19a r2 #3, F43c",
        "WITH v AS (SELECT side, stddev(ln(price)) AS s FROM trades GROUP BY side) \
         SELECT t.side, v.s FROM trades t JOIN v ON t.side = v.side",
        Plans,
    ),
    (
        "F43c stddev",
        "WITH v AS (SELECT side, stddev(ln(price)) AS s FROM trades GROUP BY side) \
         SELECT a.side, b.side AS other FROM v AS a JOIN v AS b ON a.s = b.s",
        Fails(STDDEV),
    ),
    (
        "F43c stddev",
        "WITH v AS (SELECT side, stddev(ln(price)) AS s FROM trades GROUP BY side) \
         SELECT a.side, b.side AS other FROM v AS a JOIN v AS b ON a.side <> b.side AND a.s < b.s",
        Fails(STDDEV),
    ),
    // F43c: the checked comparisons and sort keys are for STDDEVs of INTEGER columns only (the
    // margin's measurement); a STDDEV of log returns stays an output.
    (
        "F43c stddev",
        "SELECT side, s FROM (SELECT side, stddev(ln(price)) AS s FROM trades GROUP BY side) t \
         WHERE s > 0.0005",
        Fails(STDDEV),
    ),
    (
        "F43c stddev",
        "SELECT side, s FROM (SELECT side, stddev(ln(price)) AS s FROM trades GROUP BY side) t \
         ORDER BY side, s",
        Fails(STDDEV),
    ),
    (
        "F43c stddev",
        "SELECT side, s / 2 AS h FROM (SELECT side, stddev(ln(price)) AS s FROM trades GROUP BY \
         side) t",
        Fails(STDDEV),
    ),
    (
        "F43c stddev",
        "SELECT side, s FROM (SELECT side, stddev(ln(price)) AS s FROM trades GROUP BY side) t \
         WHERE s = 0.0005",
        Fails(STDDEV),
    ),
    (
        "F43c stddev",
        "SELECT side, s FROM (SELECT side, stddev(ln(price)) AS s FROM trades GROUP BY side) t \
         WHERE s > 0",
        Fails(STDDEV),
    ),
    (
        "F43c stddev",
        "SELECT side, s FROM (SELECT side, stddev(ln(price)) AS s FROM trades GROUP BY side) t \
         WHERE s > 0.0005 OR side = 'buy'",
        Fails(STDDEV),
    ),
    (
        "F43c stddev",
        "SELECT side, s FROM (SELECT side, stddev(ln(price)) AS s FROM trades GROUP BY side) t \
         WHERE s - 0.0005 > 0.0001",
        Fails(STDDEV),
    ),
    (
        "Codex F19a r2 #3",
        "SELECT stddev(ln(price)) AS s FROM trades UNION ALL SELECT stddev(ln(price)) FROM trades",
        Fails(STDDEV),
    ),
    // A plain output through a subquery alias, a projection, a sort on another key and a limit.
    (
        "Codex F19a r2",
        "SELECT h, vol FROM (SELECT date_trunc('hour', timestamp) AS h, stddev(ln(price)) AS vol \
         FROM trades WHERE timestamp >= TIMESTAMP '2022-06-19' \
         AND timestamp < TIMESTAMP '2022-06-21' GROUP BY h) t ORDER BY h LIMIT 5",
        Plans,
    ),
    // #4: the LAG argument and order keys and the ln and STDDEV arguments are manifest DOUBLE
    // columns through bare column definitions, never a derived value.
    (
        "Codex F19a r1 #4",
        "SELECT ln(p) - ln(lag(p) OVER (ORDER BY timestamp, p, side)) AS r \
         FROM (SELECT timestamp, side, price / amount AS p FROM trades) t",
        Fails(LN),
    ),
    (
        "Codex F19a r1 #4",
        "SELECT lag(price) OVER (ORDER BY timestamp, p, side) AS l \
         FROM (SELECT timestamp, side, price, price / amount AS p FROM trades) t",
        Fails(ORDERED),
    ),
    (
        "Codex F19a r1 #4",
        "SELECT lag(p) OVER (ORDER BY timestamp, price, side) AS l \
         FROM (SELECT timestamp, side, price, COALESCE(price, amount) AS p FROM trades) t",
        Fails(ORDERED),
    ),
    (
        "Codex F19a r1 #4",
        "SELECT side, stddev(ln(p)) AS s FROM (SELECT side, price / amount AS p FROM trades) t \
         GROUP BY side",
        Fails(STDDEV),
    ),
    (
        "Codex F19a r1 #4",
        "SELECT side, stddev(ln(p)) AS s \
         FROM (SELECT side, CASE WHEN amount > 0 THEN price ELSE amount END AS p FROM trades) t \
         GROUP BY side",
        Fails(STDDEV),
    ),
    (
        "Codex F19a r1 #4",
        "SELECT ln(p) - ln(lag(p) OVER (ORDER BY timestamp, p, side)) AS r \
         FROM (SELECT timestamp, side, price AS p FROM trades) t",
        Plans,
    ),
    // #5: RANK() OVER () is no F19a window and plans as on the base; the engine keeps the base
    // frame-only refusal (plan_join_test FrameOnlyWindowsOutsideTheShapeKeepTheBaseRefusal).
    (
        "Codex F19a r1 #5",
        "SELECT rank() OVER () AS r FROM nation",
        Plans,
    ),
    // ---------------------------------------------------------------- F24 (SUM widening)
    // Prod-DS query_10: round of a quotient of INTEGER sums; the analyzer widens each SUM argument
    // to BIGINT (`sum(CAST(p_size AS Int64))` in the coerced plan only). DuckDB sums in HUGEINT,
    // GQE in INT64: the same value without overflow (class B), cast to DOUBLE exactly below 2^53.
    (
        "F24 query_10",
        "WITH a AS (SELECT p_name AS b, sum(p_size) AS q FROM part GROUP BY p_name), w AS (SELECT \
         p_name AS b, sum(p_size) AS q FROM part WHERE p_size < 8 GROUP BY p_name) SELECT a.b, \
         round(CAST(a.q AS DOUBLE) / CAST(coalesce(w.q, 0) + coalesce(w.q, 0) AS DOUBLE), 2) AS r \
         FROM a LEFT JOIN w ON w.b = a.b",
        Plans,
    ),
    (
        "F24 query_10 (ungrouped)",
        "SELECT round(CAST(sum(p_size) AS DOUBLE) / CAST(count(*) AS DOUBLE), 2) AS r FROM part",
        Plans,
    ),
    (
        "F24 query_10 (INTEGER and BIGINT sums)",
        "SELECT g, round(CAST(sum(g) AS DOUBLE) / CAST(sum(k) AS DOUBLE), 1) AS r FROM b GROUP BY g",
        Plans,
    ),
    // Only the analyzer's widening of a bare narrow integer column as the whole SUM argument.
    (
        "F24 written widening",
        "SELECT round(CAST(sum(CAST(p_size AS BIGINT)) AS DOUBLE) / CAST(count(*) AS DOUBLE), 2) \
         AS r FROM part",
        Fails(ROUND),
    ),
    (
        "F24 nested: widening of a computed integer",
        "SELECT round(CAST(sum(p_size + p_size) AS DOUBLE) / CAST(count(*) AS DOUBLE), 2) AS r \
         FROM part",
        Fails(ROUND),
    ),
    (
        "F24 nested: widening of abs",
        "SELECT round(CAST(sum(abs(p_size)) AS DOUBLE) / CAST(count(*) AS DOUBLE), 2) AS r FROM \
         part",
        Fails(ROUND),
    ),
    (
        "F24 nested: widening inside another expression",
        "SELECT round(CAST(sum(p_size) + sum(p_size) AS DOUBLE) / CAST(count(CAST(p_size AS \
         BIGINT)) AS DOUBLE), 2) AS r FROM part",
        Fails(ROUND),
    ),
    (
        "F24 DECIMAL cast",
        "SELECT round(CAST(sum(CAST(p_size AS DECIMAL(10, 0))) AS DOUBLE) / CAST(count(*) AS \
         DOUBLE), 2) AS r FROM part",
        Fails(ROUND),
    ),
    (
        "F24 BIGINT to DOUBLE",
        "SELECT round(sum(CAST(k AS DOUBLE)) / CAST(count(*) AS DOUBLE), 2) AS r FROM b",
        Fails(ROUND),
    ),
    (
        "F24 widening outside SUM",
        "SELECT round(CAST(coalesce(p_size, p_partkey) AS DOUBLE), 1) AS r FROM part",
        Fails(ROUND),
    ),
    (
        "F24 AVG of an integer",
        "SELECT round(avg(p_size), 2) AS r FROM part",
        Fails(ROUND),
    ),
    // Codex F24 r1 #2: the traced engine width counts too. A narrow column holding the engine's
    // INT64 sum of a subquery (DataFusion plans p_size + p_size as INTEGER) is no widening.
    (
        "Codex F24 r1 #2",
        "SELECT round(CAST(sum(q) AS DOUBLE) / CAST(count(*) AS DOUBLE), 2) AS r FROM (SELECT \
         p_size + p_size AS q FROM part) s",
        Fails(ROUND),
    ),
    (
        "Codex F24 r1 #2 (control: a bare alias)",
        "SELECT round(CAST(sum(q) AS DOUBLE) / CAST(count(*) AS DOUBLE), 2) AS r FROM (SELECT \
         p_size AS q FROM part) s",
        Plans,
    ),
    // ---------------------------------------------------------------- F26 (SNB temporal)
    // bi-16: CAST(<TIMESTAMP> AS DATE) = <DATE> as a WHERE conjunct, and the sort key of two
    // COUNT(DISTINCT <key>), an exact INT64.
    (
        "SNB bi-16 (F26)",
        "SELECT a.id, a.cm, b.cm FROM (SELECT id, count(DISTINCT d) AS cm FROM ev WHERE ts::date = \
         '2012-10-08 00:00:00'::date GROUP BY id HAVING count(DISTINCT ts) <= 5) a JOIN (SELECT \
         id, count(DISTINCT ts) AS cm FROM ev WHERE CAST(ts AS DATE) = DATE '2012-02-21' GROUP BY \
         id) b ON a.id = b.id ORDER BY a.cm + b.cm DESC, a.id LIMIT 20",
        Plans,
    ),
    // bi-17: TIMESTAMP + INTERVAL in a non-equi join condition, bounded by the filters below.
    // The shift's overflow proof comes only from the loaded data's footer bounds, which these
    // synthetic tables lack; filters below it prove nothing (Codex F26 r1 A1). The positive cases
    // are in timestamps.rs (table b).
    (
        "F26 bi-17 shape without footer bounds",
        "SELECT a.id, count(DISTINCT b.id) AS n FROM (SELECT id, ts FROM ev WHERE ts >= TIMESTAMP \
         '2010-01-01' AND ts < TIMESTAMP '2013-01-01') a JOIN ev b ON (a.ts + '15 hour'::interval) \
         < b.ts GROUP BY a.id ORDER BY n DESC, a.id LIMIT 10",
        Fails("GQE cannot prove that a.ts ± INTERVAL stays in range"),
    ),
    // Codex F26 r1 A3: a projected layout, so that the planned aggregate columns do not depend on
    // the order in which DataFusion collects hidden sort expressions.
    (
        "F26 COUNT(DISTINCT) beside COUNT(*)",
        "SELECT id, count(DISTINCT d) AS a, count(*) AS c FROM ev GROUP BY id ORDER BY a + c DESC, \
         id",
        Plans,
    ),
    // COUNT(DISTINCT) only as an exact INT64: no cast on top, a key argument, no FILTER, and no
    // other DISTINCT aggregate.
    (
        "F26 cast of COUNT(DISTINCT)",
        "SELECT id, round(CAST(count(DISTINCT d) AS DOUBLE) / CAST(count(*) AS DOUBLE), 2) AS r \
         FROM ev GROUP BY id",
        Fails(ROUND),
    ),
    (
        "F26 cast of COUNT(DISTINCT) in a sort key",
        "SELECT id FROM ev GROUP BY id ORDER BY CAST(count(DISTINCT d) AS DOUBLE) + 1.0, id",
        Fails(SORT),
    ),
    // Codex F26 r1 A4: the COUNT(DISTINCT) lineage survives COUNT and COUNT OVER ().
    (
        "Codex F26 r1 A4 (COUNT)",
        "SELECT round(CAST(count(cm) AS DOUBLE), 2) AS r FROM (SELECT id, count(DISTINCT d) AS cm \
         FROM ev GROUP BY id) p",
        Fails("of a COUNT(DISTINCT)"),
    ),
    (
        "Codex F26 r1 A4 (COUNT OVER ())",
        "SELECT round(CAST(count(cm) OVER () AS DOUBLE), 2) AS r FROM (SELECT id, count(DISTINCT \
         d) AS cm FROM ev GROUP BY id) p",
        Fails("of a COUNT(DISTINCT)"),
    ),
    (
        "F26 COUNT(DISTINCT) of a DOUBLE",
        "SELECT g FROM l1 GROUP BY g ORDER BY count(DISTINCT dbl) + count(*), g",
        Fails(SORT),
    ),
    (
        "F26 COUNT(DISTINCT) of a stored DECIMAL",
        "SELECT g FROM l1 GROUP BY g ORDER BY count(DISTINCT d7) + count(*), g",
        Fails(SORT),
    ),
    (
        "F26 COUNT(DISTINCT) with FILTER",
        "SELECT id FROM ev GROUP BY id ORDER BY count(DISTINCT d) FILTER (WHERE id > 3) + \
         count(*), id",
        Fails("GQE does not support count(DISTINCT ...) with this form"),
    ),
    (
        "F26 SUM(DISTINCT)",
        "SELECT id FROM ev GROUP BY id ORDER BY sum(DISTINCT id) + count(*), id",
        Fails(SORT),
    ),
    // ---------------------------------------------------------------- F28 (RANK over ROLLUP)
    // Prod-DS query_11 and query_21 with an integer key: RANK over the outputs of a ROLLUP
    // (F12 expands it into a UNION ALL, F13 projects GROUPING() as a BIGINT per branch), partitioned
    // by GROUPING() sums and `CASE WHEN GROUPING(k) = 0 THEN k END`, the final ORDER BY over the
    // GROUPING() sum, that CASE and the rank.
    // One GROUPING() column: DataFusion orders several of them in a projection nondeterministically
    // (base a7f1fd2 too, e.g. Prod-DS query_36), and a Plans case compares two plannings.
    (
        "F28 query_11 shape",
        "SELECT count(*) AS c, n_regionkey, n_name, grouping(n_name) AS l, rank() OVER (PARTITION \
         BY grouping(n_name), CASE WHEN grouping(n_name) = 0 THEN n_regionkey END ORDER BY \
         count(*) DESC) AS r FROM nation GROUP BY ROLLUP (n_regionkey, n_name) ORDER BY \
         grouping(n_name) DESC, CASE WHEN grouping(n_name) = 0 THEN n_regionkey END, r, n_name",
        Plans,
    ),
    (
        "F28 RANK over GROUPING SETS keys",
        "SELECT n_regionkey, n_name, rank() OVER (PARTITION BY n_regionkey ORDER BY \
         sum(n_nationkey) DESC) AS r FROM nation GROUP BY GROUPING SETS ((n_regionkey), \
         (n_regionkey, n_name)) ORDER BY r, n_regionkey, n_name",
        Plans,
    ),
    // Codex F28a r1 m5: the engine returns RANK as a signed INT64, so the written CASE of the rank
    // and an integer literal is one integer type; the coerced plan then widens DataFusion's
    // UInt64 rank and the BIGINT literal to DECIMAL(20, 0), which stays refused.
    (
        "Codex F28a r1 m5",
        "SELECT n_regionkey, rank() OVER (ORDER BY n_regionkey) AS r FROM nation GROUP BY \
         n_regionkey ORDER BY CASE WHEN n_regionkey IS NULL THEN r ELSE 0 END, n_regionkey",
        Fails("GQE does not support a computed sort key over CAST(r AS Decimal128(20, 0))"),
    ),
    // Codex F28a r2 (B): a ROW_NUMBER over 13 projections that each read both columns of the
    // one below (no grouping sets) stays within the verification budget.
    (
        "Codex F28a r2 shared projections",
        "SELECT id, rk, ROW_NUMBER() OVER (ORDER BY a, id, rk) AS r FROM (SELECT id, rk, a + b AS \
         a, a - b AS b FROM (SELECT id, rk, a + b AS a, a - b AS b FROM (SELECT id, rk, a + b AS \
         a, a - b AS b FROM (SELECT id, rk, a + b AS a, a - b AS b FROM (SELECT id, rk, a + b AS \
         a, a - b AS b FROM (SELECT id, rk, a + b AS a, a - b AS b FROM (SELECT id, rk, a + b AS \
         a, a - b AS b FROM (SELECT id, rk, a + b AS a, a - b AS b FROM (SELECT id, rk, a + b AS \
         a, a - b AS b FROM (SELECT id, rk, a + b AS a, a - b AS b FROM (SELECT id, rk, a + b AS \
         a, a - b AS b FROM (SELECT id, rk, a + b AS a, a - b AS b FROM (SELECT id, rk, a + b AS \
         a, a - b AS b FROM (SELECT id, rk, id AS a, rk AS b FROM t) s0) s1) s2) s3) s4) s5) s6) \
         s7) s8) s9) s10) s11) s12) s13",
        Plans,
    ),
    // F28a r3 (build-077 ctest RejectsTruncatingSortKeysAndFullResiduals): the integer CASE
    // predicate of F28 is admitted only on GROUPING() values; F9's FULL JOIN on a CASE key with
    // an integer predicate stays refused.
    (
        "F28a r3: F9 full_case_integer_predicate",
        "WITH a AS (SELECT n_nationkey, CASE WHEN n_regionkey = 1 THEN NULL ELSE n_regionkey END \
         AS rk FROM nation WHERE n_nationkey < 10), b AS (SELECT n_name AS r_name, CASE WHEN \
         n_regionkey = 2 THEN NULL ELSE n_regionkey END AS rk FROM nation WHERE n_regionkey <> 3) \
         SELECT a.n_nationkey, a.rk AS a_rk, b.r_name, b.rk AS b_rk FROM a FULL JOIN b ON a.rk = \
         b.rk ORDER BY a.n_nationkey NULLS FIRST, b.r_name",
        Fails(FULL),
    ),
    (
        "F28a r3: integer CASE predicate in a sort key",
        "SELECT n_name FROM nation ORDER BY CASE WHEN n_regionkey = 1 THEN n_name END, n_name",
        Fails(SORT),
    ),
    // Codex F28a r3 (B): a CASE sort key whose integer predicate reads a GROUPING() value through
    // 13 projections that each read both GROUPING() columns below stays within the budget.
    (
        "Codex F28a r3 shared GROUPING projections",
        "SELECT cat, c FROM (SELECT a + b AS a, a - b AS b, cat, c FROM (SELECT a + b AS a, a - b \
         AS b, cat, c FROM (SELECT a + b AS a, a - b AS b, cat, c FROM (SELECT a + b AS a, a - b \
         AS b, cat, c FROM (SELECT a + b AS a, a - b AS b, cat, c FROM (SELECT a + b AS a, a - b \
         AS b, cat, c FROM (SELECT a + b AS a, a - b AS b, cat, c FROM (SELECT a + b AS a, a - b \
         AS b, cat, c FROM (SELECT a + b AS a, a - b AS b, cat, c FROM (SELECT a + b AS a, a - b \
         AS b, cat, c FROM (SELECT a + b AS a, a - b AS b, cat, c FROM (SELECT a + b AS a, a - b \
         AS b, cat, c FROM (SELECT a + b AS a, a - b AS b, cat, c FROM (SELECT \
         grouping(n_regionkey) AS a, grouping(n_name) AS b, n_name AS cat, count(*) AS c FROM \
         nation GROUP BY ROLLUP (n_regionkey, n_name)) s0) s1) s2) s3) s4) s5) s6) s7) s8) s9) \
         s10) s11) s12) s13 ORDER BY CASE WHEN a = 0 THEN cat END, cat",
        Plans,
    ),
    // Refused: a DOUBLE rank key, a CASE comparing a DECIMAL with an integer literal, and a CASE
    // comparing GROUPING() with a DOUBLE literal.
    (
        "F28 DOUBLE rank key",
        "SELECT id, rank() OVER (ORDER BY sum(x)) AS r FROM t GROUP BY ROLLUP (id, rk)",
        Fails(ORDERED),
    ),
    (
        "F28 integer literal against a DECIMAL",
        "SELECT c_custkey FROM customer ORDER BY CASE WHEN c_acctbal = 0 THEN c_name END",
        Fails(SORT),
    ),
    (
        "F28 GROUPING() against a DOUBLE literal",
        "SELECT n_regionkey, rank() OVER (PARTITION BY CASE WHEN grouping(n_name) = 0.5 THEN \
         n_regionkey END ORDER BY count(*)) AS r FROM nation GROUP BY ROLLUP (n_regionkey, n_name)",
        Fails(ORDERED),
    ),
    // ------------------------------------------------- F31 (DECIMAL SUM minus a window AVG)
    // F31 admits `S - A` (a DECIMAL SUM minus the partition-only window AVG of such SUMs) as a sort
    // key only through the rank lowering (tests/window_avg.rs). Every other DOUBLE difference
    // stays refused: an INTEGER SUM minus its window AVG (DuckDB's HUGEINT AVG, not lowered),
    // A - S, and the difference of a DECIMAL column and a window AVG of it.
    (
        "F31 INTEGER SUM minus its window AVG",
        "SELECT n_regionkey, n_name, s - a AS d FROM (SELECT n_regionkey, n_name, \
         sum(n_nationkey) AS s, avg(sum(n_nationkey)) OVER (PARTITION BY n_regionkey) AS a FROM \
         nation GROUP BY n_regionkey, n_name) t ORDER BY s - a, n_name",
        Fails(SORT),
    ),
    (
        "F31 window AVG minus the DECIMAL SUM",
        "SELECT c_nationkey, c_name FROM (SELECT c_nationkey, c_name, sum(c_acctbal) AS s, \
         avg(sum(c_acctbal)) OVER (PARTITION BY c_nationkey) AS a FROM customer GROUP BY \
         c_nationkey, c_name) t ORDER BY a - s, c_name",
        Fails(SORT),
    ),
    (
        "F31 a DECIMAL column minus its window AVG",
        "SELECT c_nationkey, c_name FROM (SELECT c_nationkey, c_name, c_acctbal AS s, \
         avg(c_acctbal) OVER (PARTITION BY c_nationkey) AS a FROM customer) t ORDER BY s - a, \
         c_name",
        Fails(SORT),
    ),
];

/// F30 (Prod-DS query_76, design F29-MATERIALIZED.md §6): `CAST(NULLIF(x, 0) AS DOUBLE)` of an
/// exact DECIMAL x (a stored DECIMAL, or its MIN/MAX, through CASE and UNION ALL, under the
/// analyzer's lossless DECIMAL casts): GQE's FLOAT64 is 0 exactly when the DECIMAL is. The zero may be the analyzer's DOUBLE
/// 0.0 or a written 0.0. Refused: SUM and AVG (FLOAT64 results that may miss an exact zero), a
/// DOUBLE column, computed DECIMALs, integers, a cast that rounds, a non-zero literal, no DOUBLE
/// cast, a window.
const F30_CASES: &[(&str, &str, Expect)] = &[
    (
        "F30 query_76 shape",
        "SELECT c_nationkey FROM customer GROUP BY c_nationkey HAVING max(CASE WHEN c_name = 'a' \
         THEN c_acctbal END) > 0 AND CAST(max(CASE WHEN c_name = 'b' THEN c_acctbal END) AS \
         DOUBLE) / CAST(NULLIF(max(CASE WHEN c_name = 'a' THEN c_acctbal END), 0) AS DOUBLE) > 1",
        Plans,
    ),
    (
        "F30 stored DECIMAL",
        "SELECT CAST(NULLIF(c_acctbal, 0) AS DOUBLE) AS b FROM customer",
        Plans,
    ),
    (
        "F30 MIN",
        "SELECT CAST(NULLIF(min(c_acctbal), 0) AS DOUBLE) AS b FROM customer",
        Plans,
    ),
    (
        "F30 decimal zero",
        "SELECT CAST(NULLIF(max(c_acctbal), 0.00) AS DOUBLE) AS b FROM customer",
        Plans,
    ),
    (
        "F30 UNION ALL",
        "SELECT CAST(NULLIF(max(m), 0) AS DOUBLE) AS b FROM (SELECT max(c_acctbal) AS m FROM \
         customer UNION ALL SELECT max(p_retailprice) AS m FROM part) AS u",
        Plans,
    ),
    // query_76's CTE: text constants through UNION ALL, CASE predicates with AND and an integer
    // key equal to an integer literal (an INTEGER widened by the analyzer).
    (
        "F30 query_76 through UNION ALL",
        "SELECT k FROM (SELECT c_nationkey AS k, p_size AS y, max(c_acctbal) AS m, 's' AS t FROM \
         customer, part WHERE c_custkey = p_partkey GROUP BY c_nationkey, p_size UNION ALL SELECT \
         c_nationkey AS k, p_size AS y, max(p_retailprice) AS m, 'w' AS t FROM customer, part \
         WHERE c_custkey = p_partkey GROUP BY c_nationkey, p_size) AS u GROUP BY k HAVING \
         max(CASE WHEN t = 's' AND y = 1 THEN m END) > 0 AND CAST(max(CASE WHEN t = 'w' AND y = \
         2 THEN m END) AS DOUBLE) / CAST(NULLIF(max(CASE WHEN t = 's' AND y = 1 THEN m END), 0) \
         AS DOUBLE) > 1 ORDER BY 1",
        Plans,
    ),
    (
        "F30 integer predicate widened",
        "SELECT CAST(NULLIF(max(CASE WHEN p_size = 5 THEN p_retailprice END), 0) AS DOUBLE) AS r \
         FROM part",
        Plans,
    ),
    (
        "F30 OR predicate",
        "SELECT CAST(NULLIF(max(CASE WHEN p_size = 5 OR p_name = 'a' THEN p_retailprice END), 0) \
         AS DOUBLE) AS r FROM part",
        Fails(NULLIF),
    ),
    (
        "F30 integer range predicate",
        "SELECT CAST(NULLIF(max(CASE WHEN p_size < 5 THEN p_retailprice END), 0) AS DOUBLE) AS r \
         FROM part",
        Fails(NULLIF),
    ),
    (
        "F30 computed integer predicate",
        "SELECT CAST(NULLIF(max(CASE WHEN p_size + 1 = 5 THEN p_retailprice END), 0) AS DOUBLE) \
         AS r FROM part",
        Fails(NULLIF),
    ),
    (
        "F30 DECIMAL against an integer literal",
        "SELECT CAST(NULLIF(max(CASE WHEN c_acctbal = 5 THEN c_acctbal END), 0) AS DOUBLE) AS r \
         FROM customer",
        Fails(NULLIF),
    ),
    (
        "F30 SUM",
        "SELECT CAST(NULLIF(sum(c_acctbal), 0) AS DOUBLE) AS b FROM customer",
        Fails(NULLIF),
    ),
    (
        "F30 SUM through MAX",
        "SELECT CAST(NULLIF(max(s), 0) AS DOUBLE) AS b FROM (SELECT sum(c_acctbal) AS s FROM \
         customer GROUP BY c_nationkey) AS g",
        Fails(NULLIF),
    ),
    (
        "F30 AVG",
        "SELECT CAST(NULLIF(avg(c_acctbal), 0) AS DOUBLE) AS b FROM customer",
        Fails(NULLIF),
    ),
    (
        "F30 DOUBLE column",
        "SELECT CAST(NULLIF(max(x), 0) AS DOUBLE) AS b FROM t",
        Fails(NULLIF),
    ),
    (
        "F30 computed DECIMAL",
        "SELECT CAST(NULLIF(max(c_acctbal - c_acctbal), 0) AS DOUBLE) AS b FROM customer",
        Fails(NULLIF),
    ),
    (
        "F30 integer MAX",
        "SELECT CAST(NULLIF(max(n_nationkey), 0) AS DOUBLE) AS b FROM nation",
        Fails(NULLIF),
    ),
    // A written cast to DECIMAL is refused before (gqe_reject_unsupported_modifiers in the
    // physical schema); a rounding one in any case.
    (
        "F30 rounding cast",
        "SELECT CAST(NULLIF(CAST(max(c_acctbal) AS DECIMAL(15, 1)), 0) AS DOUBLE) AS b FROM \
         customer",
        Fails(""),
    ),
    (
        "F30 non-zero literal",
        "SELECT CAST(NULLIF(max(c_acctbal), 1) AS DOUBLE) AS b FROM customer",
        Fails(NULLIF),
    ),
    (
        "F30 no DOUBLE cast",
        "SELECT NULLIF(max(c_acctbal), 0) AS b FROM customer",
        Fails(NULLIF),
    ),
    (
        "F30 window",
        "SELECT CAST(NULLIF(m, 0) AS DOUBLE) AS b FROM (SELECT max(c_acctbal) OVER (PARTITION BY \
         c_nationkey) AS m FROM customer) AS w",
        Fails(NULLIF),
    ),
];

/// F30 in both planning schemas (physical FLOAT64 and the server's DECIMAL(15, 2)).
#[test]
fn f30_nullif_of_exact_decimals() {
    let mut failures = vec![];
    for types in [Types::Server, Types::Physical] {
        let ctx = context_with(types, true);
        for (origin, sql, expect) in F30_CASES {
            let guarded = plan(&ctx, sql, &Policy::ALL);
            match (expect, guarded) {
                (Plans, Ok(guarded)) => match plan(&ctx, sql, &[]) {
                    Ok(base) if base == guarded => {}
                    Ok(_) => failures.push(format!("{types:?} {origin}: plans differently")),
                    Err(e) => {
                        failures.push(format!("{types:?} {origin}: fails without policies: {e}"))
                    }
                },
                (Plans, Err(e)) => failures.push(format!("{types:?} {origin}: fails: {e}")),
                (Lowers(_), _) => failures.push(format!("{types:?} {origin}: no F30 Lowers case")),
                (Fails(text), Ok(_)) => {
                    failures.push(format!("{types:?} {origin}: plans, expected: {text}"))
                }
                (Fails(text), Err(e)) if !e.to_string().contains(text) => {
                    failures.push(format!("{types:?} {origin}: fails with: {e}"))
                }
                (Fails(_), Err(_)) => {}
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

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
            (Lowers(text), Ok(guarded)) => match plan(&ctx, sql, &[]) {
                Ok(base) if guarded.contains(text) && !base.contains(text) => {}
                Ok(base) => failures.push(format!(
                    "{origin}: {sql}\nnot lowered to {text}:\n{guarded}\nbase:\n{base}"
                )),
                Err(e) => failures.push(format!("{origin}: {sql}\nfails without policies: {e}")),
            },
            (Lowers(_), Err(e)) => failures.push(format!("{origin}: {sql}\nfails: {e}")),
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

/// F31: query_56's sort key `s - a` (the former Fails case above) plans with every policy active,
/// lowered to the exact sums (tests/window_avg.rs checks the rows); it is not a Plans case, whose
/// plan must equal the plan without policies.
#[test]
fn query_56_sort_key_is_lowered() {
    let sql = "SELECT s, a FROM (SELECT c_name, SUM(c_acctbal) AS s, AVG(SUM(c_acctbal)) OVER \
               (PARTITION BY c_name) AS a FROM customer GROUP BY c_name, c_nationkey) q ORDER BY \
               s - a, c_name";
    let planned = plan(&context(), sql, &Policy::ALL).unwrap_or_else(|e| panic!("{e}"));
    for function in [
        "gqe_decimal_avg",
        "gqe_decimal_checked_sum",
        "gqe_decimal_range",
    ] {
        assert!(planned.contains(function), "{function} missing:\n{planned}");
    }
}

/// With no policy active (the framework alone): every control (a case that plans with every
/// policy) plans, and no case fails with the reason of a policy (Codex framework r1 #9).
#[test]
fn controls_plan_without_policies() {
    let ctx = context();
    let mut failures = vec![];
    for (origin, sql, expect) in CASES {
        match (expect, plan(&ctx, sql, &[])) {
            (Plans | Lowers(_), Err(e)) => failures.push(format!("{origin}: {sql}\nfails: {e}")),
            (_, Err(e)) if REASONS.iter().any(|r| e.to_string().contains(r)) => failures.push(
                format!("{origin}: {sql}\nfails with a policy's reason: {e}"),
            ),
            _ => {}
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n\n"));
}

/// Codex framework r2 minor: query_84 in every combination of planning types and load manifest.
/// Without the manifest the Round policy is off and query_84's surviving round fails, as on the
/// base; with it, query_84 plans exactly as without policies.
#[test]
fn query_84_in_every_schema_and_manifest() {
    for types in [Types::Physical, Types::Server] {
        for manifest in [true, false] {
            let ctx = context_with(types, manifest);
            let base = plan(&ctx, Q84, &[]).unwrap_or_else(|e| panic!("{types:?}: {e}"));
            match (manifest, plan(&ctx, Q84, &Policy::ALL)) {
                (true, Ok(guarded)) => assert_eq!(guarded, base, "{types:?} with the manifest"),
                (true, Err(e)) => panic!("{types:?} with the manifest: {e}"),
                (false, Ok(_)) => panic!("{types:?} without the manifest plans"),
                (false, Err(e)) => assert!(
                    e.to_string()
                        .contains("without a source type in the load manifest"),
                    "{types:?} without the manifest: {e}"
                ),
            }
        }
    }
}

/// The targets with the physical planning types and the manifest plan as with the server's
/// types; without the manifest every new shape of them fails with the manifest reason (the
/// source type comes only from the manifest). These synthetic SNB-shaped cases keep a typed
/// TIMESTAMP without the manifest; the original SNB queries without the manifest fail earlier,
/// on the inherited validation of message.creationdate (Int64 compared with a DATE), in both
/// schema modes (Codex framework r4), and do not reach the policies.
#[test]
fn targets_need_the_manifest() {
    let targets: Vec<_> = CASES
        .iter()
        .filter(|(origin, _, expect)| origin.starts_with("SNB") && matches!(expect, Plans))
        .collect();
    let physical = context_with(Types::Physical, true);
    let bare = context_with(Types::Server, false);
    for (origin, sql, _) in targets {
        let base = plan(&physical, sql, &[]).unwrap();
        assert_eq!(
            plan(&physical, sql, &Policy::ALL).unwrap_or_else(|e| panic!("{origin}: {e}")),
            base,
            "{origin} with physical types"
        );
        let error = plan(&bare, sql, &Policy::ALL).unwrap_err().to_string();
        assert!(
            error.contains("without a source type in the load manifest"),
            "{origin}: {error}"
        );
    }
}

/// P2 (Codex F9 r4 #3, F13 r2, F4'a r5, framework r2 #7, #8): every level doubles the references
/// to the column below; the memoized tracer visits each plan column once. One budget per query
/// covers both phases and the final traversal, and every diagnostic is bounded.
#[test]
fn tracing_is_memoized_and_bounded() {
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(|| {
            let ctx = context();
            let mut sql = "SELECT id AS c, rk FROM t".to_string();
            for _ in 0..20 {
                sql = format!("SELECT c + c AS c, rk FROM ({sql})");
            }
            for accepted in [
                format!("SELECT c FROM ({sql}) ORDER BY c + rk"),
                format!("SELECT round(CAST(c AS DOUBLE) / CAST(rk AS DOUBLE), 2) FROM ({sql})"),
                format!("SELECT MIN(c) OVER (PARTITION BY rk + c) FROM ({sql})"),
            ] {
                let base = plan(&ctx, &accepted, &[]).unwrap();
                match plan(&ctx, &accepted, &Policy::ALL) {
                    Ok(guarded) => assert_eq!(guarded, base, "{accepted}"),
                    Err(e) => panic!("{accepted}: {e}"),
                }
            }
            // G-CF refuses an integer division anywhere; a product leaves the policy's grammar
            // too (integer + and - only).
            let bottom = sql.replacen("SELECT id AS c", "SELECT id * 2 AS c", 1);
            let error = plan(
                &ctx,
                &format!("SELECT c FROM ({bottom}) ORDER BY c + rk"),
                &Policy::ALL,
            )
            .unwrap_err()
            .to_string();
            assert!(error.contains(SORT), "{error}");
            let bounded = |error: &str| {
                // The reason (600 characters) and DataFusion's and the planner's prefixes.
                assert!(
                    error.len() < 800,
                    "an unbounded diagnostic of {} bytes: {}",
                    error.len(),
                    &error[..error.len().min(400)]
                )
            };
            // Codex framework r2 #7: a round next to a literal IN list larger than the budget.
            let list = (0..60_000)
                .map(|i| i.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            let error = plan(
                &ctx,
                &format!("SELECT round(x, 2), id IN ({list}) FROM t"),
                &Policy::ALL,
            )
            .unwrap_err()
            .to_string();
            assert!(
                error.contains(TOO_LARGE),
                "{}",
                &error[..error.len().min(400)]
            );
            bounded(&error);
            // Codex framework r1 #6: NULL branches are charged too.
            let branches = " WHEN false THEN NULL".repeat(99_980);
            let error = plan(
                &ctx,
                &format!("SELECT round(CASE{branches} ELSE x END, 2) FROM t"),
                &Policy::ALL,
            )
            .unwrap_err()
            .to_string();
            bounded(&error);
            // Codex framework r2 #8: a nested CASE in a window argument.
            let branches = " WHEN FALSE THEN NULL".repeat(400);
            let error = plan(
                &ctx,
                &format!("SELECT MAX(CASE{branches} ELSE x END) OVER (PARTITION BY rk) FROM t"),
                &Policy::ALL,
            )
            .unwrap_err()
            .to_string();
            assert!(
                error.contains(WINDOW_ARG),
                "{}",
                &error[..error.len().min(400)]
            );
            bounded(&error);
            let nested = (0..300).fold("x".to_string(), |e, _| {
                format!("CASE WHEN rk IS NULL THEN {e} ELSE y END")
            });
            let error = plan(
                &ctx,
                &format!("SELECT MAX({nested}) OVER (PARTITION BY rk) FROM t"),
                &Policy::ALL,
            )
            .unwrap_err()
            .to_string();
            bounded(&error);
            // Codex framework r3 #6: a budget exhausted by an unused IN list, without a
            // surviving new shape, plans as on the base.
            let list = (0..51_000)
                .map(|i| i.to_string())
                .collect::<Vec<_>>()
                .join(",");
            let unused = format!("SELECT id FROM (SELECT id, id IN ({list}) AS unused FROM t) q");
            assert_eq!(
                plan(&ctx, &unused, &Policy::ALL).unwrap(),
                plan(&ctx, &unused, &[]).unwrap()
            );
            // Codex framework r3 #7: alternatives and plan depth are charged.
            let alternatives = (0..40_000)
                .map(|i| i.to_string())
                .collect::<Vec<_>>()
                .join(",");
            let error = plan(
                &ctx,
                &format!("SELECT ROUND(CAST(COALESCE(id,{alternatives}) AS DOUBLE),2) FROM t"),
                &Policy::ALL,
            )
            .unwrap_err()
            .to_string();
            assert!(
                error.contains(TOO_LARGE),
                "{}",
                &error[..error.len().min(400)]
            );
            bounded(&error);
            // 550 nested subquery aliases, as a chain of CTEs (the SQL parser limits nesting).
            let ctes = (1..550)
                .map(|i| format!("a{i} AS (SELECT x FROM a{} q{i})", i - 1))
                .collect::<Vec<_>>()
                .join(", ");
            let nested = format!("WITH a0 AS (SELECT x FROM t), {ctes} SELECT x FROM a549");
            let error = plan(
                &ctx,
                &format!("SELECT ROUND(x, 2) FROM ({nested}) q"),
                &Policy::ALL,
            )
            .unwrap_err()
            .to_string();
            assert!(
                error.contains("nested too deeply") || error.contains(TOO_LARGE),
                "{}",
                &error[..error.len().min(400)]
            );
            bounded(&error);
            // Codex framework r3 #8: a rejected wide call renders a bounded reason.
            let error = plan(
                &ctx,
                &format!(
                    "SELECT ROUND(SQRT(COALESCE(x,{})),2) FROM t",
                    "1.5,".repeat(3_000) + "1.5"
                ),
                &Policy::ALL,
            )
            .unwrap_err()
            .to_string();
            bounded(&error);
        })
        .unwrap()
        .join()
        .unwrap();
}

/// Codex framework r3 #5: without the manifest every policy is off, whatever the tracer reaches
/// (COUNT(*) reads no column), and every surviving new shape fails.
#[test]
fn without_the_manifest_every_policy_is_off() {
    let ctx = context_with(Types::Server, false);
    for sql in [
        "SELECT ROUND(CAST(COUNT(*) AS DOUBLE),2) FROM t",
        "SELECT a.c FROM (SELECT rk, COUNT(*) AS c FROM t GROUP BY rk) a FULL JOIN (SELECT rk, \
         COUNT(*) AS c FROM t GROUP BY rk) b ON a.c = b.c",
        "SELECT MAX(c) OVER (PARTITION BY z) FROM (SELECT rk, COUNT(*) AS c, COUNT(*) AS z FROM t \
         GROUP BY rk) q",
        "SELECT rk FROM (SELECT rk, COUNT(*) AS c FROM t GROUP BY rk) q ORDER BY c + rk, rk",
    ] {
        let error = plan(&ctx, sql, &Policy::ALL).unwrap_err().to_string();
        assert!(error.contains(MANIFEST), "{sql}: {error}");
        // With the manifest each plans.
        let base = plan(&context(), sql, &[]).unwrap();
        assert_eq!(plan(&context(), sql, &Policy::ALL).unwrap(), base, "{sql}");
    }
}

/// Codex framework r4 #4: the GROUP BY keys of an aggregate are checked once per node and phase,
/// charged per key: 360 grouping columns and 361 sort keys plan as on the base.
#[test]
fn grouping_keys_are_checked_once_per_node() {
    let ctx = context();
    let fields = (0..360)
        .map(|i| {
            field(
                &format!("g{i}"),
                "BIGINT",
                DataType::Int64,
                Types::Server,
                true,
            )
        })
        .collect();
    register(&ctx, "wide", fields);
    let columns = (0..360)
        .map(|i| format!("g{i}"))
        .collect::<Vec<_>>()
        .join(", ");
    let sql = format!("SELECT g0 FROM wide GROUP BY {columns} ORDER BY g0 + g1, {columns}");
    let base = plan(&ctx, &sql, &[]).unwrap();
    assert_eq!(plan(&ctx, &sql, &Policy::ALL).unwrap(), base);
}

/// Codex framework r5 and r6: the guard's work grows linearly with the width of a GROUP BY and
/// ORDER BY over all columns (each column is looked up in an index, not by a scan of its schema):
/// both the budget charged (visits) and the schema fields actually inspected, each counted once.
#[test]
fn column_lookups_are_linear() {
    let ctx = context();
    let work = |width: usize| {
        let table = format!("wide{width}");
        let fields = (0..width)
            .map(|i| {
                field(
                    &format!("g{i}"),
                    "BIGINT",
                    DataType::Int64,
                    Types::Server,
                    true,
                )
            })
            .collect();
        register(&ctx, &table, fields);
        let columns = (0..width)
            .map(|i| format!("g{i}"))
            .collect::<Vec<_>>()
            .join(", ");
        let sql = format!("SELECT g0 FROM {table} GROUP BY {columns} ORDER BY g0 + g1, {columns}");
        crate::guard::WORK.with(|work| work.set(Default::default()));
        plan(&ctx, &sql, &Policy::ALL).unwrap();
        crate::guard::WORK.with(|work| work.get())
    };
    let (narrow, wide) = (work(120), work(360));
    assert!(narrow.visits > 0 && narrow.inspected > 0, "{narrow:?}");
    // Linear work triples, quadratic work grows ninefold. Measured: 5,201 / 15,521 visits and
    // 1,564 / 4,684 inspected fields (r5 inspected over 129,000 fields per phase for 360).
    for (n, w, per_column) in [
        (narrow.visits, wide.visits, 60),
        (narrow.inspected, wide.inspected, 20),
    ] {
        assert!(w <= 4 * n, "{narrow:?} for 120 columns, {wide:?} for 360");
        assert!(w <= per_column * 360, "{wide:?} for 360 columns");
    }
}

/// Codex framework r4 #3: with the physical FLOAT64 storage of an L1 DECIMAL(15,2), a NULL cast
/// written in the SQL is a written cast and decides the class: COALESCE(d15, NULL::DOUBLE) is a
/// DOUBLE, whose SUM depends on the order of the rows; an untyped NULL keeps the stored DECIMAL.
#[test]
fn typed_nulls_decide_the_class() {
    let ctx = context_with(Types::Physical, true);
    let error = plan(
        &ctx,
        "SELECT ROUND(CAST(SUM(COALESCE(d15,NULL::DOUBLE)) AS DOUBLE),0) FROM l1",
        &Policy::ALL,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains(ROUND), "{error}");
    let control = "SELECT ROUND(CAST(SUM(COALESCE(d15,NULL)) AS DOUBLE),0) FROM l1";
    assert_eq!(
        plan(&ctx, control, &Policy::ALL).unwrap(),
        plan(&ctx, control, &[]).unwrap()
    );
}

/// Prod-DS query_92: `c_birth_country <> upper(ca_country)` beside `ca_country = 'United States'`.
/// GQE has no upper (cuDF's case mapping is not DuckDB's beyond ASCII); in a WHERE conjunction with
/// `col = '<ASCII literal>'`, upper(col) and lower(col) are the literal's ASCII upper and lower
/// case on every row that the WHERE keeps. Every other upper and lower stays and fails in GQE.
#[test]
fn upper_of_a_column_equal_to_an_ascii_literal() {
    let ctx = context();
    let rewritten = [
        "SELECT c_name FROM customer, nation WHERE c_nationkey = n_nationkey AND c_name <> \
         upper(n_name) AND n_name = 'United States'",
        "SELECT c_name FROM customer JOIN nation ON c_nationkey = n_nationkey WHERE 'United \
         States' = n_name AND lower(n_name) <> c_name",
        "SELECT n_name FROM nation WHERE n_name = 'France' AND CASE WHEN upper(n_name) = 'FRANCE' \
         THEN true ELSE false END",
    ];
    for sql in rewritten {
        let plan = plan(&ctx, sql, &Policy::ALL).unwrap();
        assert!(
            !plan.contains("upper") && !plan.contains("lower"),
            "{sql}\n{plan}"
        );
    }
    let united = plan(&ctx, rewritten[0], &Policy::ALL).unwrap();
    assert!(united.contains("\"UNITED STATES\""), "{united}");
    let lowered = plan(&ctx, rewritten[1], &Policy::ALL).unwrap();
    assert!(lowered.contains("\"united states\""), "{lowered}");
    let kept = [
        // No equality, a non-ASCII literal, a disjunction, a projection, another column.
        (
            "SELECT n_name FROM nation WHERE n_name <> upper(n_name)",
            "upper",
        ),
        (
            "SELECT n_name FROM nation WHERE n_name = 'Straße' AND upper(n_name) <> 'X'",
            "upper",
        ),
        (
            "SELECT n_name FROM nation WHERE n_name = 'France' OR upper(n_name) = 'FRANCE'",
            "upper",
        ),
        (
            "SELECT upper(n_name) AS u FROM nation WHERE n_name = 'France'",
            "upper",
        ),
        (
            "SELECT c_name FROM customer, nation WHERE c_nationkey = n_nationkey AND n_name = \
          'France' AND upper(c_name) <> 'X'",
            "upper",
        ),
        (
            "SELECT n_name FROM nation WHERE n_name = 'France' AND lower(n_name || 'X') <> 'x'",
            "lower",
        ),
    ];
    for (sql, function) in kept {
        let plan = plan(&ctx, sql, &Policy::ALL).unwrap();
        assert!(plan.contains(function), "{sql}\n{plan}");
    }
}
