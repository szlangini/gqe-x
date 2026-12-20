// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! F29r (design `F29R-MATERIALIZED.md`): `WITH t AS MATERIALIZED (...)` (Prod-DS query_51,
//! query_93, query_12, query_76).
//!
//! DuckDB evaluates a MATERIALIZED body once and every reference reads that result. DataFusion
//! ignores the keyword and plans every CTE as the base does: one inlined copy per reference. The
//! two agree whenever every evaluation of the body gives the same rows, i.e. the body is
//! deterministic. GQE reads MATERIALIZED as a permission to inline under that condition, and
//! refuses it otherwise; an admitted CTE is planned exactly as the same CTE without the keyword
//! (every existing guard applies to every copy).
//!
//! - **Parsing ([`parse_statement`]).** sqlparser reads `[NOT] MATERIALIZED` only in its
//!   PostgreSQL dialect. GqeDialect's statement hook parses a statement that starts with `WITH`
//!   as sqlparser's `parse_query` and its PostgreSQL `parse_cte` do. A statement whose top-level
//!   WITH has no MATERIALIZED CTE, or that fails to parse that way, is handed back to the base
//!   parse unchanged. Refused with a reason: `NOT MATERIALIZED`, a non-ASCII spelling (no keyword
//!   to DuckDB), and MATERIALIZED in `WITH RECURSIVE`. A MATERIALIZED CTE in a nested WITH stays
//!   the base parse error.
//! - **Determinism ([`check_statement`]).** Each MATERIALIZED body is planned by DataFusion in its
//!   scope (with the earlier CTEs it can read) and must have, also in its subqueries: no volatile
//!   expression, no LIMIT/OFFSET (no `Limit` node, no `Sort` or scan with a fetch), no window, only
//!   the aggregates COUNT, SUM, AVG, MIN and MAX without an ORDER BY in the call, no DISTINCT ON,
//!   no recursive query, no extension node and no view (a plan behind a scan). The statement has
//!   no TABLESAMPLE, which DataFusion drops before any plan. A MATERIALIZED CTE with a column
//!   list or `FROM` is refused.
//!
//! Not claimed: that two inlined copies round a FLOAT64 SUM of a DECIMAL alike; that is the base
//! behavior of every plain CTE that DuckDB materializes by itself (design §2).

use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::common::{Result, plan_err};
use datafusion::logical_expr::{Distinct, Expr, LogicalPlan};
use datafusion::sql::sqlparser::ast::{
    Cte, CteAsMaterialized, PipeOperator, Query, Statement, TableAlias, TableAliasColumnDef,
    TableFactor, Visit, Visitor, With,
};
use datafusion::sql::sqlparser::keywords::Keyword;
use datafusion::sql::sqlparser::parser::{Parser, ParserError};
use datafusion::sql::sqlparser::tokenizer::Token;

/// The error of the parse hook that hands a statement back to the base parse.
const NOT_OURS: &str = "__gqe_no_materialized_cte";

/// The prefix of the hook's own refusals (no other parse error starts with a NUL), removed
/// before they are reported.
const REFUSAL: &str = "\u{0}F29r ";

/// The aggregates whose result does not depend on the order of their input rows.
const ORDER_FREE_AGGREGATES: [&str; 5] = ["count", "sum", "avg", "min", "max"];

/// A refusal of the hook: `message` as a parse error.
fn refuse(message: &str) -> ParserError {
    ParserError::ParserError(format!("{REFUSAL}{message}"))
}

// ------------------------------------------------------------------------------------------------
// Parsing

/// GqeDialect's statement hook: a statement that starts with `WITH` and whose top-level WITH has
/// a MATERIALIZED CTE, parsed as sqlparser's PostgreSQL path parses it; `None` (the base parse)
/// for every other statement.
pub(crate) fn parse_statement(parser: &mut Parser) -> Option<Result<Statement, ParserError>> {
    if !parser.peek_keyword(Keyword::WITH) {
        return None;
    }
    match parser.try_parse(parse_with_query) {
        Ok(query) => Some(Ok(Statement::Query(query))),
        Err(ParserError::ParserError(message)) if message.starts_with(REFUSAL) => Some(Err(
            ParserError::ParserError(message[REFUSAL.len()..].to_string()),
        )),
        // Not ours (no MATERIALIZED CTE), or any other error (also the recursion limit): the
        // base parse, from the start, so that it reports its own error.
        Err(_) => None,
    }
}

/// `WITH [RECURSIVE] cte, ... <query>` as `Parser::parse_query`, with [`parse_cte`].
fn parse_with_query(parser: &mut Parser) -> Result<Box<Query>, ParserError> {
    let with_token = parser.expect_keyword(Keyword::WITH)?;
    let recursive = parser.parse_keyword(Keyword::RECURSIVE);
    let cte_tables = parser.parse_comma_separated(parse_cte)?;
    if !cte_tables.iter().any(|c| c.materialized.is_some()) {
        return Err(ParserError::ParserError(NOT_OURS.into()));
    }
    if recursive {
        return Err(refuse("GQE does not support a MATERIALIZED CTE in WITH RECURSIVE"));
    }
    // The rest of the query, as `parse_query` parses it after its WITH clause.
    let mut query = parser.parse_query()?;
    if query.with.is_some() {
        return Err(ParserError::ParserError(NOT_OURS.into()));
    }
    query.with = Some(With {
        with_token: with_token.into(),
        recursive,
        cte_tables,
    });
    Ok(query)
}

/// `name [(column, ...)] AS [MATERIALIZED] (query) [FROM name]`, as sqlparser's `parse_cte` in
/// its PostgreSQL dialect; `NOT MATERIALIZED` and a non-ASCII MATERIALIZED are refused.
fn parse_cte(parser: &mut Parser) -> Result<Cte, ParserError> {
    let name = parser.parse_identifier()?;
    // As `parse_cte` and its `parse_table_alias_column_defs`.
    let columns = if parser.parse_keyword(Keyword::AS) {
        vec![]
    } else {
        let columns = if parser.consume_token(&Token::LParen) {
            let columns = parser.parse_comma_separated(|p| {
                let name = p.parse_identifier()?;
                let data_type = p.maybe_parse(|p| p.parse_data_type())?;
                Ok(TableAliasColumnDef { name, data_type })
            })?;
            parser.expect_token(&Token::RParen)?;
            columns
        } else {
            vec![]
        };
        parser.expect_keyword_is(Keyword::AS)?;
        columns
    };
    let materialized = match &parser.peek_token().token {
        Token::Word(w) if w.keyword == Keyword::MATERIALIZED => {
            if !w.value.is_ascii() {
                return Err(refuse(&format!(
                    "GQE does not read {} as MATERIALIZED: only its ASCII spelling is the keyword",
                    w.value
                )));
            }
            parser.next_token();
            Some(CteAsMaterialized::Materialized)
        }
        Token::Word(w) if w.keyword == Keyword::NOT => {
            if matches!(&parser.peek_nth_token(1).token,
                Token::Word(m) if m.keyword == Keyword::MATERIALIZED)
            {
                return Err(refuse(
                    "GQE does not support NOT MATERIALIZED (only MATERIALIZED with a \
                     deterministic body)",
                ));
            }
            None
        }
        _ => None,
    };
    parser.expect_token(&Token::LParen)?;
    let query = parser.parse_query()?;
    let closing_paren_token = parser.expect_token(&Token::RParen)?;
    let mut cte = Cte {
        alias: TableAlias { name, columns },
        query,
        from: None,
        materialized,
        closing_paren_token: closing_paren_token.into(),
    };
    if parser.parse_keyword(Keyword::FROM) {
        cte.from = Some(parser.parse_identifier()?);
    }
    Ok(cte)
}

// ------------------------------------------------------------------------------------------------
// Admission

/// What a statement holds that matters here: a MATERIALIZED CTE, a sample.
#[derive(Default)]
struct Find {
    materialized: bool,
    sample: bool,
}

impl Visitor for Find {
    type Break = ();

    fn pre_visit_query(&mut self, query: &Query) -> std::ops::ControlFlow<()> {
        if let Some(with) = &query.with {
            self.materialized |= with.cte_tables.iter().any(|c| c.materialized.is_some());
        }
        self.sample |= query
            .pipe_operators
            .iter()
            .any(|p| matches!(p, PipeOperator::TableSample { .. }));
        std::ops::ControlFlow::Continue(())
    }

    fn pre_visit_table_factor(&mut self, factor: &TableFactor) -> std::ops::ControlFlow<()> {
        if let TableFactor::Table { sample: Some(_), .. } = factor {
            self.sample = true;
        }
        std::ops::ControlFlow::Continue(())
    }
}

/// Refuses `statement` unless each of its MATERIALIZED CTEs has a deterministic body (module
/// documentation). A statement without one passes unchanged.
pub async fn check_statement(
    state: &datafusion::execution::SessionState,
    statement: &Statement,
) -> Result<()> {
    let mut find = Find::default();
    let _ = statement.visit(&mut find);
    if !find.materialized {
        return Ok(());
    }
    if find.sample {
        return plan_err!(
            "GQE does not support TABLESAMPLE in a statement with a MATERIALIZED CTE: DataFusion \
             drops the sample, and a sampled body is not deterministic"
        );
    }
    let Statement::Query(query) = statement else {
        return plan_err!("GQE supports MATERIALIZED only in the WITH clause of a query");
    };
    let Some(with) = &query.with else {
        return plan_err!("GQE supports MATERIALIZED only in the top-level WITH clause");
    };
    for (i, cte) in with.cte_tables.iter().enumerate() {
        if cte.materialized.is_none() {
            continue;
        }
        let name = &cte.alias.name;
        if !cte.alias.columns.is_empty() || cte.from.is_some() {
            return plan_err!(
                "GQE supports a MATERIALIZED CTE only without a column list or FROM ({name})"
            );
        }
        // The body as DataFusion plans it in the CTE's scope: the earlier CTEs and the body.
        let mut body = (*cte.query).clone();
        if i > 0 {
            let mut cte_tables = with.cte_tables[..i].to_vec();
            if let Some(own) = body.with.take() {
                cte_tables.extend(own.cte_tables);
            }
            body.with = Some(With {
                with_token: with.with_token.clone(),
                recursive: false,
                cte_tables,
            });
        }
        let planned = state
            .statement_to_plan(datafusion::sql::parser::Statement::Statement(Box::new(
                Statement::Query(Box::new(body)),
            )))
            .await?;
        if let Err(reason) = deterministic(&planned) {
            return plan_err!(
                "GQE supports a MATERIALIZED CTE only if its body is deterministic ({name}: \
                 {reason}): GQE evaluates the body once per reference, DuckDB once"
            );
        }
    }
    Ok(())
}

/// Whether every evaluation of `plan` gives the same rows (module documentation), or the first
/// reason it may not.
fn deterministic(plan: &LogicalPlan) -> std::result::Result<(), String> {
    let mut reason = None;
    let _ = plan.apply_with_subqueries(|node| {
        let result = node_reason(node).or_else(|| {
            let mut found = None;
            let _ = node.apply_expressions(|e| {
                found = expression_reason(e);
                Ok(match found {
                    Some(_) => TreeNodeRecursion::Stop,
                    None => TreeNodeRecursion::Continue,
                })
            });
            found
        });
        match result {
            Some(r) => {
                reason = Some(r);
                Ok(TreeNodeRecursion::Stop)
            }
            None => Ok(TreeNodeRecursion::Continue),
        }
    });
    reason.map_or(Ok(()), Err)
}

/// Why the operator `node` may give other rows per evaluation, if it may.
fn node_reason(node: &LogicalPlan) -> Option<String> {
    match node {
        LogicalPlan::Limit(_) => Some("a LIMIT or OFFSET".into()),
        LogicalPlan::Sort(sort) if sort.fetch.is_some() => Some("a LIMIT".into()),
        LogicalPlan::Window(_) => Some("a window function".into()),
        LogicalPlan::Distinct(Distinct::On(_)) => Some("a DISTINCT ON".into()),
        LogicalPlan::RecursiveQuery(_) => Some("a recursive query".into()),
        LogicalPlan::Extension(_) => Some("an extension node".into()),
        LogicalPlan::TableScan(scan) if scan.fetch.is_some() => Some("a LIMIT".into()),
        LogicalPlan::TableScan(scan) if scan.source.get_logical_plan().is_some() => {
            Some(format!("the view {}", scan.table_name))
        }
        _ => None,
    }
}

/// Why the expression `e` may give other values per evaluation, if it may.
fn expression_reason(e: &Expr) -> Option<String> {
    let mut found = None;
    let _ = e.apply(|x| {
        found = match x {
            x if x.is_volatile_node() => Some(format!("the volatile expression {x}")),
            Expr::AggregateFunction(f)
                if !ORDER_FREE_AGGREGATES.contains(&f.func.name())
                    || !f.params.order_by.is_empty() =>
            {
                Some(format!("the aggregate {x}, which depends on the order of its rows"))
            }
            Expr::WindowFunction(_) => Some("a window function".into()),
            _ => None,
        };
        Ok(match found {
            Some(_) => TreeNodeRecursion::Stop,
            None => TreeNodeRecursion::Continue,
        })
    });
    found
}
