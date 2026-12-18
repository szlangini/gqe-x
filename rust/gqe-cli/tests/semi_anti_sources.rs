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

//! F23a: GQE runs a semi or anti join with a non-numeric key that builds its larger input as a
//! regular hash semi/anti join (Prod-DS query_28, query_63, query_68; before F23a QEP failed with
//! "mark join keys must be numeric"). Such a join is exactly SQL's EXISTS, NOT EXISTS, positive
//! IN, INTERSECT or EXCEPT, but DataFusion 52 also emits it for shapes with other semantics (Codex
//! F8 r6-r8): NOT IN, `(x IN (SELECT ...)) = FALSE` and `<> TRUE` (NULLs ignored), an IN list whose
//! CASE or COALESCE becomes a subquery, and a correlated subquery over an ungrouped aggregate (the
//! empty input's row is lost). gqe-cli refuses a query with such a shape if any semi, anti or mark
//! join of its plan has a non-numeric key; numeric-key joins keep the base behavior (class B,
//! KNOWN-GQE-LIMITS B-27). The DuckDB 1.5.6 rows of every case are in
//! test/resource/gqex_tpch_sf0.01/f23_semi_anti_duckdb.py.

use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::prelude::SessionContext;
use gqe_cli::validate::{gqe_plan, plan_sql};

const REFUSAL: &str =
    "GQE does not support a semi or anti join on a non-numeric key in a query with";

/// F25a r2 (`left_mark.rs`): a query whose mark may come from an IN subquery is refused before
/// [`gqe_cli::semi_anti::check_sources`] sees its join.
const F25_IN_MARK_REFUSAL: &str = "only for EXISTS and NOT EXISTS";

/// The TPC-H fixture tables, typed as discovery types them (every field nullable).
fn context() -> SessionContext {
    let ctx = SessionContext::new();
    gqe_cli::functions::register_gqe_functions(&ctx);
    let tables: [(&str, usize, &[(&str, DataType)]); 4] = [
        (
            "region",
            5,
            &[
                ("r_regionkey", DataType::Int64),
                ("r_name", DataType::Utf8),
                ("r_comment", DataType::Utf8),
            ],
        ),
        (
            "nation",
            25,
            &[
                ("n_nationkey", DataType::Int64),
                ("n_name", DataType::Utf8),
                ("n_regionkey", DataType::Int64),
                ("n_comment", DataType::Utf8),
            ],
        ),
        (
            "customer",
            1500,
            &[
                ("c_custkey", DataType::Int64),
                ("c_name", DataType::Utf8),
                ("c_nationkey", DataType::Int64),
                ("c_mktsegment", DataType::Utf8),
            ],
        ),
        (
            "orders",
            15000,
            &[
                ("o_orderkey", DataType::Int64),
                ("o_custkey", DataType::Int64),
                ("o_orderstatus", DataType::Utf8),
            ],
        ),
    ];
    for (name, rows, columns) in tables {
        let schema = Schema::new(
            columns
                .iter()
                .map(|(c, t)| Field::new(*c, t.clone(), true))
                .collect::<Vec<_>>(),
        );
        gqe_cli::client::register_planning_table(&ctx, name.into(), &schema, Some(rows)).unwrap();
    }
    ctx
}

async fn plan(sql: &str) -> Result<(), String> {
    let ctx = context();
    let df = plan_sql(&ctx, sql).await.map_err(|e| e.to_string())?;
    gqe_plan(df).map(|_| ()).map_err(|e| e.to_string())
}

/// Codex F8 r6-r8 reproducers (each refused; DuckDB's rows in the oracle script) and shapes of
/// the same kinds.
const REFUSED: &[&str] = &[
    // anti_not_in_null (DuckDB: no row; the anti join: all five)
    "SELECT r_regionkey AS k FROM region WHERE r_name NOT IN (SELECT CASE WHEN n_nationkey = 0 \
     THEN NULL ELSE n_name END FROM nation) ORDER BY k",
    // anti_in_eq_false, anti_in_ne_true (Codex F8 r7 #1)
    "SELECT r_regionkey AS k FROM region WHERE (r_name IN (SELECT CASE WHEN n_nationkey = 0 \
     THEN NULL ELSE n_name END FROM nation)) = FALSE ORDER BY k",
    "SELECT r_regionkey AS k FROM region WHERE (r_name IN (SELECT CASE WHEN n_nationkey = 0 \
     THEN NULL ELSE n_name END FROM nation)) <> TRUE ORDER BY k",
    // anti_not_in_correlated_varchar: numeric operand, VARCHAR correlation (Codex F8 r7 #2;
    // DuckDB [3, 4], the anti join [0, 2, 3, 4])
    "SELECT r.k FROM (SELECT r_regionkey AS k, substr(r_name, 1, 1) AS f FROM region) r WHERE \
     r.k NOT IN (SELECT n.m FROM (SELECT CASE WHEN n_nationkey = 0 THEN NULL ELSE n_nationkey \
     END AS m, substr(n_name, 1, 1) AS f FROM nation) n WHERE n.f = r.f) ORDER BY k",
    // anti_not_in_is_not_null (Codex F8 r7 #3): safe, refused since F23a (fail closed)
    "SELECT n_nationkey AS k FROM nation WHERE n_name IS NOT NULL AND n_name NOT IN (SELECT \
     r_name FROM region WHERE r_name IS NOT NULL) ORDER BY k",
    // IN lists that DataFusion turns into an IN subquery (Codex F8 r8 #2)
    "SELECT r_regionkey AS k FROM region WHERE r_name NOT IN (CASE WHEN true THEN (SELECT CASE \
     WHEN n_nationkey = 0 THEN NULL ELSE n_name END AS m FROM nation WHERE n_nationkey = 0) \
     ELSE r_name END) ORDER BY k",
    // correlated ungrouped COUNT(*) (Codex F8 r8 #3; DuckDB [0])
    "SELECT r_regionkey AS k FROM region WHERE r_regionkey IN (SELECT count(*) FROM nation \
     WHERE n_name = r_name) ORDER BY k",
    "SELECT r_regionkey AS k FROM region WHERE 0 IN (SELECT count(*) FROM nation WHERE n_name \
     = r_name) ORDER BY k",
    "SELECT r_regionkey AS k FROM region WHERE EXISTS (SELECT count(*) FROM nation WHERE n_name \
     = r_name) ORDER BY k",
    "SELECT r_regionkey AS k FROM region WHERE NOT EXISTS (SELECT count(*) FROM nation WHERE \
     n_name = r_name) ORDER BY k",
    // GROUPING SETS with an empty set, ROLLUP and CUBE: one row over an empty input (Codex F23a
    // r1 A1; DuckDB: every customer)
    "SELECT count(*) AS c FROM customer WHERE EXISTS (SELECT count(*) FROM orders WHERE \
     o_orderstatus = c_mktsegment GROUP BY GROUPING SETS (()))",
    "SELECT count(*) AS c FROM customer WHERE NOT EXISTS (SELECT count(*) FROM orders WHERE \
     o_orderstatus = c_mktsegment GROUP BY GROUPING SETS ((o_custkey), ()))",
    "SELECT count(*) AS c FROM customer WHERE EXISTS (SELECT count(*) FROM orders WHERE \
     o_orderstatus = c_mktsegment GROUP BY ROLLUP (o_custkey))",
    "SELECT count(*) AS c FROM customer WHERE EXISTS (SELECT count(*) FROM orders WHERE \
     o_orderstatus = c_mktsegment GROUP BY CUBE (o_custkey))",
    // INTERSECT ALL and EXCEPT ALL: DataFusion's semi/anti join ignores the right multiplicity
    // (Codex F23a r1 B; DuckDB: A once, the semi join: A three times)
    "SELECT substr(r_name, 1, 1) AS f FROM region INTERSECT ALL SELECT substr(n_name, 1, 1) \
     FROM nation WHERE n_nationkey < 1 ORDER BY f",
    "SELECT substr(n_name, 1, 1) AS f FROM nation EXCEPT ALL SELECT substr(r_name, 1, 1) FROM \
     region ORDER BY f",
    // IN subqueries inside an expression of WHERE or HAVING
    "SELECT r_regionkey AS k FROM region WHERE CASE WHEN r_name IN (SELECT n_name FROM nation) \
     THEN false ELSE true END ORDER BY k",
    "SELECT n_name AS k, count(*) AS c FROM nation GROUP BY n_name HAVING NOT (n_name IN \
     (SELECT r_name FROM region)) ORDER BY k",
    "SELECT r_regionkey AS k FROM region WHERE r_regionkey > 0 OR r_name IN (SELECT n_name FROM \
     nation) ORDER BY k",
];

/// Shapes that plan as on the base: semi/anti joins with exactly SQL's semantics (the Flight
/// cases ExecutesSemiAntiJoinsOnStringKeys and the Prod-DS target shapes), and numeric-key joins
/// of the refused kinds, which keep the base mark join (class B).
const PLANNED: &[&str] = &[
    "SELECT c_mktsegment AS seg, count(*) AS c FROM customer WHERE c_mktsegment IN (SELECT CASE \
     WHEN o_orderstatus = 'F' THEN 'BUILDING' ELSE 'MACHINERY' END FROM orders) GROUP BY \
     c_mktsegment ORDER BY seg",
    "SELECT count(*) AS c, sum(c_custkey) AS s FROM customer WHERE NOT EXISTS (SELECT 1 FROM \
     (SELECT o_custkey, CASE WHEN o_orderstatus = 'F' THEN 'BUILDING' ELSE 'MACHINERY' END AS \
     seg FROM orders) o WHERE o.o_custkey = c_custkey AND o.seg = c_mktsegment)",
    "SELECT r_regionkey AS k FROM region WHERE NOT EXISTS (SELECT 1 FROM (SELECT CASE WHEN \
     n_nationkey = 0 THEN NULL ELSE n_name END AS m FROM nation WHERE n_nationkey < 1) n WHERE \
     n.m = r_name) ORDER BY k",
    "SELECT CASE WHEN r_regionkey = 0 THEN NULL ELSE substr(r_name, 1, 1) END AS f FROM region \
     INTERSECT SELECT CASE WHEN n_nationkey < 3 THEN NULL ELSE substr(n_name, 1, 1) END FROM \
     nation ORDER BY f",
    "SELECT CASE WHEN r_regionkey = 0 THEN NULL ELSE substr(r_name, 1, 1) END AS f FROM region \
     EXCEPT SELECT CASE WHEN n_nationkey < 3 THEN NULL ELSE substr(n_name, 1, 1) END FROM \
     nation WHERE n_nationkey < 20 ORDER BY f",
    // query_68: positive top-level IN conjuncts under UNION ALL
    "SELECT count(*) AS c, sum(k) AS s FROM (SELECT c_custkey AS k FROM customer WHERE \
     c_mktsegment IN (SELECT CASE WHEN o_orderstatus = 'F' THEN 'BUILDING' ELSE 'HOUSEHOLD' END \
     FROM orders) AND c_name IN (SELECT c_name FROM customer WHERE c_nationkey < 5) UNION ALL \
     SELECT c_custkey AS k FROM customer WHERE c_mktsegment IN (SELECT CASE WHEN o_orderstatus \
     = 'P' THEN 'AUTOMOBILE' ELSE 'MACHINERY' END FROM orders))",
    // query_28: EXISTS and NOT EXISTS with a VARCHAR correlation
    "SELECT count(*) AS c FROM customer c WHERE EXISTS (SELECT 1 FROM orders WHERE \
     o_orderstatus = c.c_mktsegment) AND NOT EXISTS (SELECT 1 FROM orders WHERE o_orderstatus = \
     c.c_name)",
    // a positive IN in HAVING, a grouped correlated subquery
    "SELECT n_name AS k, count(*) AS c FROM nation GROUP BY n_name HAVING n_name IN (SELECT \
     r_name FROM region) ORDER BY k",
    "SELECT r_regionkey AS k FROM region WHERE r_name IN (SELECT max(n_name) FROM nation WHERE \
     n_regionkey = r_regionkey GROUP BY n_nationkey) ORDER BY k",
    // numeric keys: the base mark join or hash join, unchanged (B-27)
    "SELECT n_nationkey AS k FROM nation WHERE n_regionkey NOT IN (SELECT CASE WHEN r_regionkey \
     = 0 THEN NULL ELSE r_regionkey END FROM region) ORDER BY k",
    "SELECT r_regionkey AS k FROM region WHERE r_regionkey IN (SELECT count(*) FROM nation \
     WHERE n_regionkey = r_regionkey) ORDER BY k",
    // a one-element IN list with COALESCE stays a scalar subquery (left joins, no semi/anti join)
    "SELECT r_regionkey AS k FROM region WHERE r_name NOT IN (coalesce((SELECT CASE WHEN \
     n_nationkey = 0 THEN NULL ELSE n_name END AS m FROM nation WHERE n_nationkey = 0), \
     r_name)) ORDER BY k",
    // INTERSECT ALL on numeric keys keeps the base hash join (class B)
    "SELECT n_regionkey AS k FROM nation INTERSECT ALL SELECT r_regionkey FROM region ORDER BY k",
    // a tainted query without a semi or anti join on a non-numeric key
    "SELECT r_regionkey AS k FROM region WHERE r_regionkey NOT IN (SELECT n_regionkey FROM \
     nation) AND r_name = 'ASIA' ORDER BY k",
];

#[test]
fn unsound_sources_of_non_numeric_semi_anti_joins_are_refused() {
    runtime_block(async {
        let mut failures = vec![];
        for sql in REFUSED {
            match plan(sql).await {
                Err(error) if error.contains(REFUSAL) => {}
                // F25a r2 refuses the mark of an IN subquery earlier, whatever its key type.
                Err(error) if error.contains(F25_IN_MARK_REFUSAL) => {}
                other => failures.push(format!("{sql}\n  => {other:?}")),
            }
        }
        assert!(failures.is_empty(), "not refused:\n{}", failures.join("\n"));
    });
}

#[test]
fn sound_semi_anti_joins_plan_as_on_the_base() {
    runtime_block(async {
        let mut failures = vec![];
        for sql in PLANNED {
            if let Err(error) = plan(sql).await {
                failures.push(format!("{sql}\n  => {error}"));
            }
        }
        assert!(failures.is_empty(), "refused:\n{}", failures.join("\n"));
    });
}

fn runtime_block<F: std::future::Future<Output = ()>>(future: F) {
    tokio::runtime::Runtime::new().unwrap().block_on(future)
}

/// build-075: a non-numeric semi/anti join whose key is a constant over a read without columns
/// (`IN (SELECT 'AUTOMOBILE' FROM orders)`) crashed the GPU (project.cpp: "input is not a
/// column-bearing logical relation"); it is refused while planning, on either side and under
/// NOT IN or EXISTS as well. A computed key over a column plans.
#[test]
fn constant_keys_over_column_less_reads_are_refused() {
    const CONSTANT: &str = "GQE does not support a semi or anti join on a non-numeric key that \
                            is a constant";
    runtime_block(async {
        let mut failures = vec![];
        for sql in [
            "SELECT count(*) AS c FROM customer WHERE c_mktsegment IN (SELECT 'AUTOMOBILE' FROM \
             orders)",
            "SELECT count(*) AS c FROM customer WHERE EXISTS (SELECT 1 FROM (SELECT 'AUTOMOBILE' \
             AS m FROM orders) o WHERE o.m = c_mktsegment)",
            "SELECT count(*) AS c FROM (SELECT 'AUTOMOBILE' AS m FROM nation) n WHERE n.m IN \
             (SELECT c_mktsegment FROM customer)",
        ] {
            match plan(sql).await {
                Err(error) if error.contains(CONSTANT) => {}
                other => failures.push(format!("{sql}\n  => {other:?}")),
            }
        }
        assert!(failures.is_empty(), "not refused:\n{}", failures.join("\n"));
    });
}
