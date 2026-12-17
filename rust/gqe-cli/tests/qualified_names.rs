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

//! F19 (MLFE): the benchmark SQL names its tables `train."order"`; the loader stored them under
//! the manifest's `gqe_name` `train_order` (with `duckdb_ident` `train."order"`). With the
//! manifest, the two-part name resolves to the loaded table: the SQL is planned as written and
//! the Substrait reads `train_order`.

use std::collections::HashMap;
use std::sync::Arc;

use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::datasource::MemTable;
use datafusion::prelude::SessionContext;
use datafusion_substrait::logical_plan::producer::to_substrait_plan;
use gqe_cli::l2::L2Types;
use gqe_cli::validate::plan_sql;

const MANIFEST: &str = r#"{"format": "gqe-x/load_manifest/3", "tables": [
    {"gqe_name": "train_order", "duckdb_ident": "train.\"order\"", "columns": [
        {"name": "o_order_id", "duckdb_type": "INTEGER", "gqe_type": "INTEGER", "rule": null},
        {"name": "store", "duckdb_type": "INTEGER", "gqe_type": "INTEGER", "rule": null}]},
    {"gqe_name": "train_product", "duckdb_ident": "train.product", "columns": [
        {"name": "p_product_id", "duckdb_type": "INTEGER", "gqe_type": "INTEGER", "rule": null}]},
    {"gqe_name": "lineitem2", "duckdb_ident": "train.\"lineitem\"", "columns": [
        {"name": "li_order_id", "duckdb_type": "INTEGER", "gqe_type": "INTEGER", "rule": null}]},
    {"gqe_name": "plain", "duckdb_ident": "plain", "columns": [
        {"name": "x", "duckdb_type": "INTEGER", "gqe_type": "INTEGER", "rule": null}]}]}"#;

/// The tables as a client registers them (gqe-cli's `register_planning_table`, gqe-batch-client's
/// `ensure_ctx`): each under its GQE name with its planning schema, and nothing else. The two-part
/// names come from planning itself (`validate::plan_statement`).
fn context() -> SessionContext {
    let ctx = SessionContext::new();
    let types = L2Types::from_manifest(MANIFEST).unwrap();
    for (table, columns) in [
        ("train_order", vec!["o_order_id", "store"]),
        ("train_product", vec!["p_product_id"]),
        ("lineitem2", vec!["li_order_id"]),
        ("plain", vec!["x"]),
    ] {
        let fields: Vec<_> = columns
            .iter()
            .map(|c| Field::new(*c, DataType::Int32, true))
            .collect();
        // A server schema that claims another two-part name is not trusted.
        let server = Schema::new_with_metadata(
            fields,
            HashMap::from([
                ("gqex.duckdb_schema".to_string(), "serve".to_string()),
                ("gqex.duckdb_table".to_string(), "x".to_string()),
            ]),
        );
        let schema = types.server_table(table, &server).unwrap().unwrap();
        ctx.register_table(
            table,
            Arc::new(MemTable::try_new(schema, vec![vec![]]).unwrap()),
        )
        .unwrap();
    }
    ctx
}

/// The table names of every ReadRel of the Substrait plan of `sql`.
async fn read_names(ctx: &SessionContext, sql: &str) -> Vec<Vec<String>> {
    let plan = plan_sql(ctx, sql)
        .await
        .unwrap()
        .into_optimized_plan()
        .unwrap();
    let substrait = to_substrait_plan(&plan, &ctx.state()).unwrap();
    let text = format!("{substrait:?}");
    let mut names = vec![];
    let mut rest = text.as_str();
    while let Some(at) = rest.find("NamedTable { names: [") {
        rest = &rest[at + "NamedTable { names: [".len()..];
        let end = rest.find(']').unwrap();
        names.push(
            rest[..end]
                .split(", ")
                .map(|n| n.trim_matches('"').to_string())
                .collect(),
        );
    }
    names
}

#[tokio::test]
async fn two_part_names_read_the_loaded_tables() {
    let ctx = context();
    for sql in [
        r#"SELECT count(*) FROM train."order""#,
        "SELECT count(*) FROM train.order",
        r#"SELECT o.store FROM train."order" AS o WHERE o.o_order_id > 3"#,
    ] {
        assert_eq!(
            read_names(&ctx, sql).await,
            vec![vec!["train_order".to_string()]],
            "{sql}"
        );
    }
    assert_eq!(
        read_names(
            &ctx,
            r#"SELECT o.store FROM train."order" AS o JOIN train.product AS p ON o.o_order_id = p.p_product_id"#
        )
        .await,
        vec![vec!["train_order".to_string()], vec!["train_product".to_string()]]
    );
    // Column names and qualifiers are those of the written reference.
    let df = plan_sql(&ctx, r#"SELECT * FROM train."order""#)
        .await
        .unwrap();
    let fields: Vec<_> = df
        .schema()
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .collect();
    assert_eq!(fields, ["o_order_id", "store"]);
}

#[tokio::test]
async fn only_the_manifest_mapping_resolves() {
    let ctx = context();
    // `lineitem2` is not `train_lineitem`: no name `train.lineitem`.
    for sql in [
        r#"SELECT count(*) FROM train."lineitem""#,
        "SELECT count(*) FROM train.plain",
        "SELECT count(*) FROM serve.order",
    ] {
        assert!(plan_sql(&ctx, sql).await.is_err(), "{sql}");
    }
    // The bare loaded names still resolve.
    assert_eq!(
        read_names(&ctx, "SELECT count(*) FROM train_order").await,
        vec![vec!["train_order".to_string()]]
    );
    let types = L2Types::from_manifest(MANIFEST).unwrap();
    assert_eq!(
        types.qualified_names(),
        vec![
            ("train_order", "train", "order"),
            ("train_product", "train", "product")
        ]
    );
}

/// Codex F19a r1 #2: the persistent batch client caches its planning context and builds it again
/// after a statement that may change the tables. Planning resolves the two-part names in the
/// cached context every time and in each new context; a context without the manifest's planning
/// schemas has none.
#[tokio::test]
async fn every_planning_context_resolves_the_names() {
    let ctx = context();
    for _ in 0..3 {
        assert_eq!(
            read_names(&ctx, r#"SELECT count(*) FROM train."order""#).await,
            vec![vec!["train_order".to_string()]]
        );
    }
    let rediscovered = context();
    assert_eq!(
        read_names(&rediscovered, "SELECT count(*) FROM train.product").await,
        vec![vec!["train_product".to_string()]]
    );
    // The server's own claim (`serve.x`) was dropped.
    assert!(
        plan_sql(&ctx, "SELECT count(*) FROM serve.x")
            .await
            .is_err()
    );
    // Without the manifest (the server's schemas as they are), no two-part name.
    let bare = SessionContext::new();
    bare.register_table(
        "train_order",
        Arc::new(
            MemTable::try_new(
                Arc::new(Schema::new(vec![Field::new(
                    "store",
                    DataType::Int32,
                    true,
                )])),
                vec![vec![]],
            )
            .unwrap(),
        ),
    )
    .unwrap();
    assert!(
        plan_sql(&bare, r#"SELECT count(*) FROM train."order""#)
            .await
            .is_err()
    );
}

/// Codex F19a r2 #5: a table whose schema carries the two-part-name metadata without coming from
/// this process's manifest (`L2Types::planning_schema`) is not aliased: here `train_order` with
/// exactly the matching keys and no manifest.
#[tokio::test]
async fn metadata_outside_the_manifest_is_not_trusted() {
    let ctx = SessionContext::new();
    let schema = Schema::new_with_metadata(
        vec![Field::new("store", DataType::Int32, true)],
        HashMap::from([
            ("gqex.duckdb_schema".to_string(), "train".to_string()),
            ("gqex.duckdb_table".to_string(), "order".to_string()),
        ]),
    );
    ctx.register_table(
        "train_order",
        Arc::new(MemTable::try_new(Arc::new(schema), vec![vec![]]).unwrap()),
    )
    .unwrap();
    assert!(
        plan_sql(&ctx, r#"SELECT count(*) FROM train."order""#)
            .await
            .is_err()
    );
    assert!(
        plan_sql(&ctx, "SELECT count(*) FROM train_order")
            .await
            .is_ok()
    );
}
