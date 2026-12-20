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

//! F27 (design `F27-RECURSIVE-CTE.md` §6, §7): recursive CTEs (SNB bi-15a/b, bi-19a/b, bi-20a/b).
//!
//! - DataFusion 52 applies a CTE column list only after the body is planned: the recursive term
//!   cannot name the listed columns ("No field named src"), and a body with repeated unqualified
//!   names (`SELECT l.k, r.k`, `SELECT f, f`) is refused. GQE plans such a statement once more
//!   with the listed names written as aliases.
//! - The plan that GQE receives carries every recursive CTE as an `ExtensionMultiRel`
//!   (`gqe_recursive_query`: static term, recursive term) and every scan of its work table as an
//!   `ExtensionLeafRel` (`gqe_work_table`) with the same id; equal references share one id.
//! - Inside a recursive term a sort with a fetch orders by all its columns (F27-T), and a LIMIT
//!   without ORDER BY is refused.
//! - A correlated EXISTS over a CTE with a LIMIT below the correlation (bi-15/19 `toExplore`) plans;
//!   a LIMIT above the correlation stays refused.
//!
//! The tests use only the public planning API, so that they run on the base as well (where they
//! fail). Expected rows come from DuckDB 1.5.6 over the same tables and SQL.

use std::sync::Arc;

use datafusion::arrow::array::{ArrayRef, Int64Array, RecordBatch, StringArray};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::util::display::array_value_to_string;
use datafusion::datasource::MemTable;
use datafusion::logical_expr::LogicalPlan;
use datafusion::prelude::SessionContext;
use datafusion_substrait::logical_plan::producer::to_substrait_plan;
use gqe_cli::validate::{gqe_plan, plan_sql};
use prost::Message;
use substrait::proto::rel::RelType;
use substrait::proto::{Plan, Rel};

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

/// `proto/recursive_extension.proto` RecursiveQueryExtension, decoded independently of gqe-cli.
#[derive(Clone, PartialEq, prost::Message)]
struct RecursiveQueryExtension {
    #[prost(string, tag = "1")]
    name: String,
    #[prost(bool, tag = "2")]
    is_distinct: bool,
    #[prost(uint32, tag = "3")]
    id: u32,
}

/// `proto/recursive_extension.proto` WorkTableExtension.
#[derive(Clone, PartialEq, prost::Message)]
struct WorkTableExtension {
    #[prost(string, tag = "1")]
    name: String,
    #[prost(uint32, tag = "2")]
    id: u32,
}

/// The recursion of a Substrait plan: each recursive query (name, distinct, id, the work-table ids
/// that its recursive input reads) and the work tables outside any recursive input.
#[derive(Debug, Default, PartialEq)]
struct Recursion {
    queries: Vec<(String, bool, u32, Vec<u32>)>,
    stray_work_tables: Vec<u32>,
}

fn substrait(ctx: &SessionContext, plan: &LogicalPlan) -> Plan {
    let state = ctx.state();
    let proto = to_substrait_plan(plan, &state).unwrap();
    // Through bytes, as the client sends it.
    Plan::decode(proto.encode_to_vec().as_slice()).unwrap()
}

fn recursion(plan: &Plan) -> Recursion {
    fn children(rel: &Rel) -> Vec<&Rel> {
        use RelType::*;
        match rel.rel_type.as_ref() {
            Some(Read(_)) | Some(ExtensionLeaf(_)) | None => vec![],
            Some(Filter(r)) => r.input.iter().map(|b| b.as_ref()).collect(),
            Some(Fetch(r)) => r.input.iter().map(|b| b.as_ref()).collect(),
            Some(Aggregate(r)) => r.input.iter().map(|b| b.as_ref()).collect(),
            Some(Sort(r)) => r.input.iter().map(|b| b.as_ref()).collect(),
            Some(Project(r)) => r.input.iter().map(|b| b.as_ref()).collect(),
            Some(Join(r)) => r.left.iter().chain(r.right.iter()).map(|b| b.as_ref()).collect(),
            Some(Cross(r)) => r.left.iter().chain(r.right.iter()).map(|b| b.as_ref()).collect(),
            Some(Set(r)) => r.inputs.iter().collect(),
            Some(ExtensionSingle(r)) => r.input.iter().map(|b| b.as_ref()).collect(),
            Some(ExtensionMulti(r)) => r.inputs.iter().collect(),
            Some(other) => panic!("unexpected relation {other:?}"),
        }
    }
    fn work_tables(rel: &Rel, out: &mut Vec<u32>) {
        if let Some(RelType::ExtensionLeaf(leaf)) = &rel.rel_type {
            let detail = leaf.detail.as_ref().unwrap();
            assert_eq!(detail.type_url, "gqe_work_table");
            out.push(WorkTableExtension::decode(detail.value.as_ref()).unwrap().id);
        }
        for c in children(rel) {
            work_tables(c, out);
        }
    }
    fn walk(rel: &Rel, out: &mut Recursion, in_recursive: bool) {
        match &rel.rel_type {
            Some(RelType::ExtensionMulti(multi)) => {
                let detail = multi.detail.as_ref().unwrap();
                assert_eq!(detail.type_url, "gqe_recursive_query");
                assert_eq!(multi.inputs.len(), 2);
                let e = RecursiveQueryExtension::decode(detail.value.as_ref()).unwrap();
                let mut reads = vec![];
                work_tables(&multi.inputs[1], &mut reads);
                reads.sort();
                reads.dedup();
                out.queries.push((e.name, e.is_distinct, e.id, reads));
                walk(&multi.inputs[0], out, in_recursive);
                walk(&multi.inputs[1], out, true);
            }
            Some(RelType::ExtensionLeaf(_)) if !in_recursive => {
                let mut ids = vec![];
                work_tables(rel, &mut ids);
                out.stray_work_tables.extend(ids);
            }
            _ => {
                for c in children(rel) {
                    walk(c, out, in_recursive);
                }
            }
        }
    }
    let mut out = Recursion::default();
    for relation in &plan.relations {
        use substrait::proto::plan_rel::RelType as PlanRelType;
        match &relation.rel_type {
            Some(PlanRelType::Root(root)) => walk(root.input.as_ref().unwrap(), &mut out, false),
            Some(PlanRelType::Rel(rel)) => walk(rel, &mut out, false),
            None => {}
        }
    }
    out
}

fn query(name: &str, distinct: bool, id: u32, reads: &[u32]) -> (String, bool, u32, Vec<u32>) {
    (name.to_string(), distinct, id, reads.to_vec())
}

/// CTE column lists that DataFusion refused: the recursive term names the listed columns, the
/// static term repeats a column (bi-19 `SELECT false, f, f, ...`), a non-recursive body repeats an
/// unqualified name (`results (f, t, w) AS (SELECT l.gsrc, r.gsrc, ...)`). The non-recursive one
/// executes with DuckDB's rows.
#[test]
fn cte_column_lists_name_the_columns() {
    let ctx = context();
    let sql = "WITH c (x, y) AS (SELECT l.k, r.k FROM l JOIN r ON l.k = r.k) \
               SELECT x, y, count(*) AS n FROM c GROUP BY x, y ORDER BY x, y";
    let planned = plan(&ctx, sql).unwrap();
    assert_eq!(execute(&ctx, planned), ["1|1|4", "2|2|1", "3|3|1"]);

    for sql in [
        "WITH RECURSIVE t (n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM t WHERE n < 5) \
         SELECT n FROM t ORDER BY n",
        "WITH RECURSIVE t (a, b, n) AS (SELECT k, k, 0 FROM l WHERE k = 1 \
         UNION ALL SELECT a, b + 1, n + 1 FROM t WHERE n < 2) SELECT a, b, n FROM t",
        // Both operands of a static UNION ALL repeat a name (bi-19 srcs/dsts).
        "WITH RECURSIVE t (d, a, b) AS ((SELECT false, k, k FROM l UNION ALL SELECT true, k, k FROM r) \
         UNION ALL (WITH u AS (SELECT * FROM t) SELECT d, a, b + 1 FROM u WHERE b < 3)) \
         SELECT d, a, max(b) FROM t GROUP BY d, a",
    ] {
        let planned = plan(&ctx, sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
        let r = recursion(&substrait(&ctx, &planned));
        assert_eq!(r.queries, [query("t", false, 0, &[0])], "{sql}");
        assert!(r.stray_work_tables.is_empty(), "{sql}");
    }
}

/// A CTE whose clauses name an item's old or new name keeps DataFusion's refusal: the alias would
/// change what `ORDER BY k` or `GROUP BY y` resolves.
#[test]
fn cte_column_lists_keep_ambiguous_clauses() {
    let ctx = context();
    for sql in [
        "WITH c (k, k2) AS (SELECT l.k, r.k FROM l JOIN r ON l.k = r.k ORDER BY k) SELECT * FROM c",
        "WITH c (y, x) AS (SELECT l.k, r.k FROM l JOIN r ON l.k = r.k GROUP BY l.k, r.k, y) \
         SELECT * FROM c",
        "WITH RECURSIVE t (n) AS (SELECT * FROM (SELECT 1) UNION ALL SELECT n + 1 FROM t WHERE n < 5) \
         SELECT n FROM t",
    ] {
        assert!(plan(&ctx, sql).is_err(), "{sql}");
    }
}

/// UNION (distinct) recursion, a CTE referenced twice (one id), a recursive CTE in the static term
/// of another (bi-15 pexists, bi-20 anyPath inside shorts), and a nested WITH over the work table.
#[test]
fn recursive_queries_as_extension_relations() {
    let ctx = context();
    let distinct = "WITH RECURSIVE p (k) AS (SELECT 1 UNION SELECT r.w FROM p, r WHERE r.k = p.k) \
                    SELECT k FROM p";
    let planned = plan(&ctx, distinct).unwrap();
    assert_eq!(recursion(&substrait(&ctx, &planned)).queries, [query("p", true, 0, &[0])]);

    let twice = "WITH RECURSIVE t (n, i) AS (SELECT 1, 0 UNION ALL SELECT n * 2, i + 1 FROM t WHERE i < 3) \
                 SELECT x.n FROM t AS x JOIN t AS y ON x.n = y.n AND x.i = y.i";
    let planned = plan(&ctx, twice).unwrap();
    let r = recursion(&substrait(&ctx, &planned));
    assert_eq!(r.queries, [query("t", false, 0, &[0]), query("t", false, 0, &[0])]);
    // DataFusion prunes the unused column n from the reference in max(i): another query.
    let pruned = "WITH RECURSIVE t (n, i) AS (SELECT 1, 0 UNION ALL SELECT n * 2, i + 1 FROM t WHERE i < 3) \
                  SELECT n FROM t WHERE i = (SELECT max(i) FROM t)";
    let planned = plan(&ctx, pruned).unwrap();
    let r = recursion(&substrait(&ctx, &planned));
    assert_eq!(r.queries, [query("t", false, 0, &[0]), query("t", false, 1, &[1])]);
    // Under UNION the pruned column would take part in the deduplication: refused.
    let distinct = "WITH RECURSIVE p (a, b) AS (SELECT 1, 1 UNION SELECT r.k, p.b FROM p, r WHERE r.w = p.a) \
                    SELECT count(*) FROM (SELECT a FROM p) AS x";
    let error = plan(&ctx, distinct).map(|_| ()).unwrap_err().to_string();
    assert!(error.contains("columns that the optimizer removed"), "{error}");

    let nested = "WITH RECURSIVE a (k) AS (SELECT 1 UNION SELECT r.w FROM a, r WHERE r.k = a.k), \
                  b (k, i) AS (SELECT k, 0 FROM a UNION ALL \
                  (WITH c AS (SELECT * FROM b) SELECT k + 1, i + 1 FROM c WHERE i < 2)) \
                  SELECT k, i FROM b";
    let planned = plan(&ctx, nested).unwrap();
    let r = recursion(&substrait(&ctx, &planned));
    assert_eq!(r.queries, [query("b", false, 0, &[0]), query("a", true, 1, &[1])]);
    assert!(r.stray_work_tables.is_empty());
}

/// F27-T: in a recursive term a sort with a fetch orders by all its columns, so that the several
/// evaluations of an inlined CTE (bi-15/19 toExplore, read three times per iteration) keep the
/// same rows; outside a recursive term nothing changes. A LIMIT without ORDER BY inside a
/// recursive term is refused.
#[test]
fn sorts_with_a_fetch_in_recursive_terms_are_total() {
    let ctx = context();
    let sql = "WITH RECURSIVE t (k, w, n) AS (SELECT k, v, 0 FROM l WHERE k IS NOT NULL \
               UNION ALL (WITH e AS (SELECT * FROM t ORDER BY w LIMIT 2) \
               SELECT e.k, e.w + 1, e.n + 1 FROM e WHERE e.n < 2)) \
               SELECT * FROM (SELECT k FROM l ORDER BY v LIMIT 3) AS x, t WHERE x.k = t.k";
    let planned = plan(&ctx, sql).unwrap();
    let text = format!("{}", planned.display_indent());
    let sorts: Vec<&str> =
        text.lines().map(str::trim).filter(|l| l.starts_with("Sort:") && l.contains("fetch")).collect();
    assert_eq!(sorts.len(), 2, "{text}");
    assert!(sorts.contains(&"Sort: l.v ASC NULLS LAST, fetch=3"), "{text}");
    assert!(
        sorts.contains(&"Sort: t.w ASC NULLS LAST, t.k ASC NULLS LAST, t.n ASC NULLS LAST, fetch=2"),
        "{text}"
    );

    let sql = "WITH RECURSIVE t (k, n) AS (SELECT k, 0 FROM l UNION ALL \
               SELECT k, n + 1 FROM (SELECT * FROM t LIMIT 2) AS e WHERE n < 2) SELECT * FROM t";
    let error = plan(&ctx, sql).unwrap_err().to_string();
    assert!(error.contains("LIMIT without ORDER BY inside a recursive CTE"), "{error}");
}

/// The domain tracer follows a recursive query into both terms: a grouping key over a listed
/// column plans; a computed DECIMAL in the recursive term is still found through the work table.
#[test]
fn grouping_keys_are_traced_through_the_recursion() {
    let ctx = context();
    let sql = "WITH RECURSIVE t (k, n) AS (SELECT k, 0 FROM l UNION ALL SELECT k, n + 1 FROM t WHERE n < 1) \
               SELECT k, count(*) AS c FROM t GROUP BY k";
    let planned = plan(&ctx, sql).unwrap();
    assert_eq!(recursion(&substrait(&ctx, &planned)).queries, [query("t", false, 0, &[0])]);

    // The grouping key d inside the recursive term reads the work table, whose values include the
    // static term's computed DECIMAL.
    let sql = "WITH RECURSIVE t (d, n) AS (SELECT CAST(1.5 AS DECIMAL(12, 2)) * 2, 0 \
               UNION ALL SELECT d, n + 1 FROM (SELECT d, max(n) AS n FROM t GROUP BY d) AS g \
               WHERE n < 1) SELECT d, n FROM t";
    let error = plan(&ctx, sql).unwrap_err().to_string();
    assert!(error.contains("computed DECIMAL"), "{error}");
}

/// A correlated EXISTS over a CTE whose LIMIT is below the correlation (the CTE is the same for
/// every outer row, bi-15/19 `EXISTS (SELECT * FROM toExplore e WHERE e.dir = o.dir ...)`), as a
/// semi join, a mark and an anti join, with DuckDB's rows. A LIMIT above the correlation stays
/// refused.
#[test]
fn limits_below_the_correlation_are_decorrelated() {
    let ctx = context();
    let cases: [(&str, &[&str]); 3] = [
        (
            "SELECT v FROM l WHERE EXISTS (SELECT 1 FROM (SELECT k FROM r ORDER BY w LIMIT 3) AS t \
             WHERE t.k = l.k) ORDER BY v",
            &["10", "50"],
        ),
        (
            "SELECT v, EXISTS (SELECT 1 FROM (SELECT k FROM r ORDER BY w LIMIT 3) AS t \
             WHERE t.k = l.k) AS m FROM l ORDER BY v",
            &["-1|false", "10|true", "20|false", "30|false", "40|false", "50|true", "60|false"],
        ),
        (
            "SELECT v FROM l WHERE NOT EXISTS (SELECT 1 FROM (SELECT k FROM r ORDER BY w DESC LIMIT 2) \
             AS t WHERE t.k = l.k) ORDER BY v",
            &["-1", "10", "30", "40", "50", "60"],
        ),
    ];
    for (sql, rows) in cases {
        let planned = plan(&ctx, sql).unwrap_or_else(|e| panic!("{sql}: {e}"));
        assert_eq!(execute(&ctx, planned), rows, "{sql}");
    }
    for sql in [
        "SELECT v FROM l WHERE EXISTS (SELECT 1 FROM r WHERE r.k = l.k ORDER BY w LIMIT 1)",
        "SELECT v, EXISTS (SELECT 1 FROM r WHERE r.k = l.k LIMIT 1) AS m FROM l",
    ] {
        let error = plan(&ctx, sql)
            .and_then(|p| to_substrait_plan(&p, &ctx.state()).map(|_| ()))
            .unwrap_err()
            .to_string();
        // DataFusion leaves the first one correlated (the producer refuses it); the mark is refused
        // by F25's guard.
        assert!(error.contains("LIMIT") || error.contains("Cannot convert Exists"), "{sql}: {error}");
    }
}
