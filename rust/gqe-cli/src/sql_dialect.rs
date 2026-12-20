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

//! The SQL dialect in which GQE plans: DataFusion's Generic dialect, except that an unquoted
//! `interval` may refer to a SELECT alias `interval` in the Trading shape.
//!
//! DuckDB parses with PostgreSQL's grammar, in which INTERVAL is a column-name keyword: where an
//! expression starts, INTERVAL begins an interval literal only before a string constant, an
//! integer or `(`, and is a name before any other token. DuckDB also folds every identifier to
//! lower case, quoted ones too, while DataFusion keeps the case of quoted ones. sqlparser's Generic
//! dialect always starts a literal: `GROUP BY interval, s` does not parse, `interval + 1` is the
//! literal `INTERVAL +1` and `ORDER BY interval DESC` the literal `INTERVAL DESC`.
//!
//! GQE reads only what Trading needs (`SELECT time_bucket(…) AS interval, … GROUP BY interval, …
//! ORDER BY interval, …`) and rejects the rest:
//! * literals: as at 3f30fdb, before a string constant (`'…'`, `E'…'`, `$$…$$`), an integer or
//!   `(`;
//! * a name: the parser reads INTERVAL as a name only before a token that can end an item
//!   ([`ends_item`]), and rejects it before anything else (an operator, ISNULL, a sign, any word
//!   such as a unit or an implicit alias, a non-integer number, another kind of string). Then
//!   [`check_interval_names`] admits a statement with a name `interval` only if it has the
//!   Trading shape and spelling (see there), and `validate::check_interval_scope` only if no
//!   relation of its plan is named interval or has a column named interval, in any case. In such
//!   a statement `interval` can only be the alias, in DuckDB and in DataFusion.
//!
//! A bare column `interval` (`SELECT interval FROM c`) is rejected: no corpus query needs it.
//! Statements without a name `interval` (`AS interval` alone, `FROM interval`, `"interval"`) are
//! as at 3f30fdb. An ASCII `interval` is never an implicit alias (`SELECT k interval` is a
//! DuckDB syntax error); `SELECT k ınterval` (U+0131, no keyword to DuckDB) is one, as in DuckDB.

use datafusion::sql::sqlparser::ast::{
    Expr, GroupByExpr, Ident, OrderByKind, Query, SelectItem, SetExpr, Statement, Visit, Visitor,
    visit_expressions,
};
use datafusion::sql::sqlparser::dialect::{Dialect, GenericDialect};
use datafusion::sql::sqlparser::keywords::Keyword;
use datafusion::sql::sqlparser::parser::{Parser, ParserError};
use datafusion::sql::sqlparser::tokenizer::Token;
use std::ops::ControlFlow;

/// DataFusion's Generic dialect with `interval` as a name in a few positions (see the module docs).
#[derive(Debug, Default)]
pub struct GqeDialect;

/// The reading of an unquoted INTERVAL where an expression starts, by the token after it.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum IntervalWord {
    /// The start of an interval literal (sqlparser parses it, as before).
    Literal,
    /// A name, if [`check_interval_names`] finds it in an allowed position.
    Name,
    /// Rejected while parsing.
    Rejected,
}

/// Whether `token` can end a whole SELECT, GROUP BY or ORDER BY item.
pub(crate) fn ends_item(token: &Token) -> bool {
    match token {
        Token::Comma | Token::RParen | Token::SemiColon | Token::EOF => true,
        Token::Word(w) if w.quote_style.is_none() => matches!(
            w.keyword,
            Keyword::FROM
                | Keyword::ASC
                | Keyword::DESC
                | Keyword::NULLS
                | Keyword::HAVING
                | Keyword::ORDER
                | Keyword::LIMIT
                | Keyword::OFFSET
                | Keyword::FETCH
                | Keyword::QUALIFY
                | Keyword::WINDOW
                | Keyword::UNION
                | Keyword::EXCEPT
                | Keyword::INTERSECT
        ),
        _ => false,
    }
}

/// The reading of INTERVAL followed by `next`.
pub(crate) fn interval_word(next: &Token) -> IntervalWord {
    match next {
        Token::SingleQuotedString(_)
        | Token::EscapedStringLiteral(_)
        | Token::DollarQuotedString(_)
        | Token::LParen => IntervalWord::Literal,
        Token::Number(n, _) if !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()) => {
            IntervalWord::Literal
        }
        token if ends_item(token) => IntervalWord::Name,
        _ => IntervalWord::Rejected,
    }
}

/// The error for a name `interval` that GQE does not read.
fn rejected(what: &str) -> String {
    format!(
        "GQE does not read INTERVAL {what}: outside an interval literal, GQE reads interval only as \
         a whole GROUP BY or ORDER BY item of the outermost SELECT"
    )
}

/// Whether `text` is interval in any case, also under Unicode case mapping: sqlparser finds
/// keywords by Unicode upper case, so `ınterval` (U+0131) is the keyword INTERVAL to it, while
/// DuckDB reads it as another name.
fn folds(text: &str) -> bool {
    text.eq_ignore_ascii_case("interval")
        || text.to_uppercase() == "INTERVAL"
        || text.to_lowercase() == "interval"
}

fn folds_to_interval(ident: &Ident) -> bool {
    folds(&ident.value)
}

/// The one spelling of a name interval that GQE reads: unquoted ASCII `interval`.
fn is_exact(ident: &Ident) -> bool {
    ident.quote_style.is_none() && ident.value == "interval"
}

/// The tokens of each statement (split at top-level semicolons), if they match the statements.
fn statement_tokens(tokens: &[Token], statements: usize) -> Option<Vec<Vec<&Token>>> {
    let mut parts: Vec<Vec<&Token>> = vec![vec![]];
    for token in tokens {
        match token {
            Token::SemiColon => parts.push(vec![]),
            Token::Whitespace(_) | Token::EOF => {}
            token => parts.last_mut().unwrap().push(token),
        }
    }
    parts.retain(|part| !part.is_empty());
    (parts.len() == statements).then_some(parts)
}

/// An unquoted `interval` (or `t.interval`) in an expression: only [`GqeDialect`] produces one.
fn is_name(expr: &Expr) -> bool {
    let unquoted = |ident: &Ident| ident.quote_style.is_none() && folds_to_interval(ident);
    match expr {
        Expr::Identifier(ident) => unquoted(ident),
        Expr::CompoundIdentifier(parts) => parts.last().is_some_and(unquoted),
        _ => false,
    }
}

/// Whether `statement` reads `interval` as a name (see [`check_interval_names`]).
pub fn uses_interval_name(statement: &Statement) -> bool {
    let mut found = false;
    let _ = visit_expressions(statement, |expr| {
        found = is_name(expr);
        if found { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }
    });
    found
}

/// The whitelist for a statement that reads `interval` as a name: the Trading shape
/// `SELECT <expr> AS interval, … FROM … GROUP BY interval, … ORDER BY interval, …`. In such a
/// statement:
/// 1. every word that folds to `interval` (DuckDB folds quoted names too) is written `interval`,
///    unquoted and in lower case, or is the keyword of an interval literal (`tokens`);
/// 2. exactly one SELECT item in the statement has the alias `interval` (in any case); it is in
///    the outermost SELECT, and its expression is no column named interval;
/// 3. the name `interval` occurs only as a whole GROUP BY item of that SELECT or a whole ORDER BY
///    item of its query (with ASC/DESC, NULLS FIRST/LAST).
///
/// Then `interval` can only mean that alias, in DuckDB and in DataFusion, provided that no
/// relation in scope has a column, or is a table or alias, named interval:
/// `validate::check_interval_scope` checks that on the plan.
pub fn check_interval_names(statements: &[Statement], tokens: &[Token]) -> Result<(), String> {
    if !statements.iter().any(uses_interval_name) {
        return Ok(());
    }
    let spelling = |what: &dyn std::fmt::Display| {
        format!(
            "GQE does not read {what} where interval is a name: the statement must write every \
             name interval unquoted, in lower case and in ASCII"
        )
    };
    // The statement's tokens (all tokens if they cannot be split by statement).
    let all: Vec<&Token> = tokens.iter().filter(|t| !matches!(t, Token::Whitespace(_))).collect();
    let per_statement = statement_tokens(tokens, statements.len());
    let shape = || {
        "GQE reads a bare interval only as a whole GROUP BY or ORDER BY item of the outermost \
         SELECT, which defines exactly one alias interval (not of a column named interval)"
            .to_string()
    };
    for (index, statement) in statements.iter().enumerate() {
        if !uses_interval_name(statement) {
            continue;
        }
        // 1. Spelling: every word that folds to interval (Unicode too).
        let significant = per_statement.as_ref().map_or(&all, |parts| &parts[index]);
        for (i, token) in significant.iter().enumerate() {
            let Token::Word(word) = token else { continue };
            if !folds(&word.value) {
                continue;
            }
            let ascii = word.quote_style.is_none() && word.value.eq_ignore_ascii_case("interval");
            let literal = ascii
                && significant.get(i + 1).is_some_and(|next| interval_word(next) == IntervalWord::Literal);
            if !literal && !(word.quote_style.is_none() && word.value == "interval") {
                return Err(spelling(token));
            }
        }
        // 1. Spelling of aliases, also single-quoted ones (no Word token): SELECT items, table
        // aliases with their column lists, CTE names with their column lists.
        struct Spellings(Option<Ident>);
        impl Spellings {
            fn check(&mut self, ident: &Ident) {
                if self.0.is_none() && folds_to_interval(ident) && !is_exact(ident) {
                    self.0 = Some(ident.clone());
                }
            }
            fn table_alias(&mut self, alias: &datafusion::sql::sqlparser::ast::TableAlias) {
                self.check(&alias.name);
                for column in &alias.columns {
                    self.check(&column.name);
                }
            }
            fn set_expr(&mut self, body: &SetExpr) {
                match body {
                    SetExpr::Select(select) => {
                        for item in &select.projection {
                            if let SelectItem::ExprWithAlias { alias, .. } = item {
                                self.check(alias);
                            }
                        }
                    }
                    SetExpr::SetOperation { left, right, .. } => {
                        self.set_expr(left);
                        self.set_expr(right);
                    }
                    _ => {}
                }
            }
        }
        impl Visitor for Spellings {
            type Break = ();
            fn pre_visit_query(&mut self, query: &Query) -> ControlFlow<()> {
                self.set_expr(&query.body);
                if let Some(with) = &query.with {
                    for cte in &with.cte_tables {
                        self.table_alias(&cte.alias);
                    }
                }
                ControlFlow::Continue(())
            }
            fn pre_visit_table_factor(
                &mut self,
                factor: &datafusion::sql::sqlparser::ast::TableFactor,
            ) -> ControlFlow<()> {
                use datafusion::sql::sqlparser::ast::TableFactor;
                let alias = match factor {
                    TableFactor::Table { alias, .. }
                    | TableFactor::Derived { alias, .. }
                    | TableFactor::TableFunction { alias, .. }
                    | TableFactor::Function { alias, .. }
                    | TableFactor::UNNEST { alias, .. }
                    | TableFactor::NestedJoin { alias, .. } => alias.as_ref(),
                    _ => None,
                };
                if let Some(alias) = alias {
                    self.table_alias(alias);
                }
                ControlFlow::Continue(())
            }
        }
        let mut aliases = Spellings(None);
        let _ = statement.visit(&mut aliases);
        if let Some(ident) = aliases.0 {
            return Err(spelling(&ident));
        }
        let Statement::Query(query) = statement else { return Err(shape()) };
        let SetExpr::Select(select) = query.body.as_ref() else { return Err(shape()) };
        // 2. Exactly one alias interval, in the outermost SELECT, of no column interval.
        struct Aliases(usize);
        impl Aliases {
            fn set_expr(&mut self, body: &SetExpr) {
                match body {
                    SetExpr::Select(select) => {
                        for item in &select.projection {
                            if let SelectItem::ExprWithAlias { alias, .. } = item {
                                self.0 += usize::from(folds_to_interval(alias));
                            }
                        }
                    }
                    SetExpr::SetOperation { left, right, .. } => {
                        self.set_expr(left);
                        self.set_expr(right);
                    }
                    _ => {}
                }
            }
        }
        impl Visitor for Aliases {
            type Break = ();
            fn pre_visit_query(&mut self, query: &Query) -> ControlFlow<()> {
                self.set_expr(&query.body);
                ControlFlow::Continue(())
            }
        }
        let mut all = Aliases(0);
        let _ = statement.visit(&mut all);
        let top: Vec<&Expr> = select
            .projection
            .iter()
            .filter_map(|item| match item {
                SelectItem::ExprWithAlias { expr, alias } if folds_to_interval(alias) => Some(expr),
                _ => None,
            })
            .collect();
        let column = |expr: &Expr| match expr {
            Expr::Identifier(ident) => folds_to_interval(ident),
            Expr::CompoundIdentifier(parts) => parts.last().is_some_and(folds_to_interval),
            _ => false,
        };
        if all.0 != 1 || top.len() != 1 || column(top[0]) {
            return Err(shape());
        }
        // A constant alias: DataFusion reads `GROUP BY interval` for `2 AS interval` as the
        // ordinal 2 (B-14); DuckDB groups by the constant or fails.
        let mut value = top[0];
        while let Expr::Nested(inner) | Expr::UnaryOp { expr: inner, .. } = value {
            value = inner;
        }
        if matches!(value, Expr::Value(_)) {
            return Err(
                "GQE does not read a constant as the alias interval: DataFusion may read it as an \
                 ordinal in GROUP BY"
                    .to_string(),
            );
        }
        // 3. Positions.
        let mut allowed: Vec<*const Expr> = vec![];
        let bare = |expr: &Expr| matches!(expr, Expr::Identifier(_)) && is_name(expr);
        if let GroupByExpr::Expressions(exprs, _) = &select.group_by {
            allowed.extend(exprs.iter().filter(|e| bare(e)).map(|e| e as *const Expr));
        }
        if let Some(order_by) = &query.order_by {
            if let OrderByKind::Expressions(items) = &order_by.kind {
                allowed.extend(items.iter().filter(|i| bare(&i.expr)).map(|i| &i.expr as *const Expr));
            }
        }
        let mut misplaced = false;
        let _ = visit_expressions(statement, |expr| {
            misplaced = is_name(expr) && !allowed.contains(&(expr as *const Expr));
            if misplaced { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }
        });
        if misplaced {
            return Err(shape());
        }
    }
    Ok(())
}

impl Dialect for GqeDialect {
    /// The Generic dialect's: sqlparser's `dialect_of!(… is GenericDialect)` checks hold.
    fn dialect(&self) -> std::any::TypeId {
        std::any::TypeId::of::<GenericDialect>()
    }

    /// F29r: a statement whose top-level WITH has a CTE `AS MATERIALIZED`, parsed as sqlparser's
    /// PostgreSQL dialect parses it (`crate::materialized`); every other statement as the Generic
    /// dialect parses it.
    fn parse_statement(&self, parser: &mut Parser) -> Option<Result<Statement, ParserError>> {
        crate::materialized::parse_statement(parser)
    }

    fn parse_prefix(&self, parser: &mut Parser) -> Option<Result<Expr, ParserError>> {
        let token = parser.peek_token_ref();
        let Token::Word(word) = &token.token else {
            return None;
        };
        if word.keyword != Keyword::INTERVAL || word.quote_style.is_some() {
            return None;
        }
        let (word, span) = (word.clone(), token.span);
        let next = parser.peek_nth_token_ref(1).token.clone();
        // sqlparser finds keywords by Unicode upper case (`ınterval`); DuckDB only by ASCII.
        if !word.value.is_ascii() {
            return Some(Err(ParserError::ParserError(format!(
                "GQE does not read {} as INTERVAL ({}): only its ASCII spelling is the keyword",
                word.value, span.start
            ))));
        }
        match interval_word(&next) {
            IntervalWord::Literal => None,
            IntervalWord::Name if word.value != "interval" => {
                Some(Err(ParserError::ParserError(format!(
                    "GQE does not read {} ({}) where interval is a name: the statement must write \
                     every name interval unquoted, in lower case and in ASCII",
                    word.value, span.start
                ))))
            }
            IntervalWord::Name => {
                parser.advance_token();
                Some(Ok(Expr::Identifier(Ident { value: word.value, quote_style: None, span })))
            }
            IntervalWord::Rejected => Some(Err(ParserError::ParserError(rejected(&format!(
                "before {next} ({})",
                span.start
            ))))),
        }
    }

    /// An ASCII `interval` (any case) is no implicit alias (`SELECT k interval` is a DuckDB syntax
    /// error, which the Generic dialect accepts). A non-ASCII spelling such as `ınterval` (U+0131)
    /// is no keyword to DuckDB, so it stays an implicit alias, as with `AS` (Codex F5a r4).
    /// Otherwise the Generic dialect's rule.
    fn is_select_item_alias(&self, explicit: bool, kw: &Keyword, parser: &mut Parser) -> bool {
        // sqlparser has consumed the alias word before asking.
        let ascii = matches!(&parser.get_current_token().token, Token::Word(w) if w.value.is_ascii());
        if !explicit && *kw == Keyword::INTERVAL && ascii {
            return false;
        }
        GenericDialect.is_select_item_alias(explicit, kw, parser)
    }

    fn is_delimited_identifier_start(&self, ch: char) -> bool {
        GenericDialect.is_delimited_identifier_start(ch)
    }

    fn is_identifier_start(&self, ch: char) -> bool {
        GenericDialect.is_identifier_start(ch)
    }

    fn is_identifier_part(&self, ch: char) -> bool {
        GenericDialect.is_identifier_part(ch)
    }

    fn supports_unicode_string_literal(&self) -> bool {
        GenericDialect.supports_unicode_string_literal()
    }

    fn supports_group_by_expr(&self) -> bool {
        GenericDialect.supports_group_by_expr()
    }

    fn supports_group_by_with_modifier(&self) -> bool {
        GenericDialect.supports_group_by_with_modifier()
    }

    fn supports_left_associative_joins_without_parens(&self) -> bool {
        GenericDialect.supports_left_associative_joins_without_parens()
    }

    fn supports_connect_by(&self) -> bool {
        GenericDialect.supports_connect_by()
    }

    fn supports_match_recognize(&self) -> bool {
        GenericDialect.supports_match_recognize()
    }

    fn supports_pipe_operator(&self) -> bool {
        GenericDialect.supports_pipe_operator()
    }

    fn supports_start_transaction_modifier(&self) -> bool {
        GenericDialect.supports_start_transaction_modifier()
    }

    fn supports_window_function_null_treatment_arg(&self) -> bool {
        GenericDialect.supports_window_function_null_treatment_arg()
    }

    fn supports_dictionary_syntax(&self) -> bool {
        GenericDialect.supports_dictionary_syntax()
    }

    fn supports_window_clause_named_window_reference(&self) -> bool {
        GenericDialect.supports_window_clause_named_window_reference()
    }

    fn supports_parenthesized_set_variables(&self) -> bool {
        GenericDialect.supports_parenthesized_set_variables()
    }

    fn supports_select_wildcard_except(&self) -> bool {
        GenericDialect.supports_select_wildcard_except()
    }

    fn support_map_literal_syntax(&self) -> bool {
        GenericDialect.support_map_literal_syntax()
    }

    fn allow_extract_custom(&self) -> bool {
        GenericDialect.allow_extract_custom()
    }

    fn allow_extract_single_quotes(&self) -> bool {
        GenericDialect.allow_extract_single_quotes()
    }

    fn supports_create_index_with_clause(&self) -> bool {
        GenericDialect.supports_create_index_with_clause()
    }

    fn supports_explain_with_utility_options(&self) -> bool {
        GenericDialect.supports_explain_with_utility_options()
    }

    fn supports_limit_comma(&self) -> bool {
        GenericDialect.supports_limit_comma()
    }

    fn supports_from_first_select(&self) -> bool {
        GenericDialect.supports_from_first_select()
    }

    fn supports_projection_trailing_commas(&self) -> bool {
        GenericDialect.supports_projection_trailing_commas()
    }

    fn supports_asc_desc_in_column_definition(&self) -> bool {
        GenericDialect.supports_asc_desc_in_column_definition()
    }

    fn supports_try_convert(&self) -> bool {
        GenericDialect.supports_try_convert()
    }

    fn supports_comment_on(&self) -> bool {
        GenericDialect.supports_comment_on()
    }

    fn supports_load_extension(&self) -> bool {
        GenericDialect.supports_load_extension()
    }

    fn supports_named_fn_args_with_assignment_operator(&self) -> bool {
        GenericDialect.supports_named_fn_args_with_assignment_operator()
    }

    fn supports_struct_literal(&self) -> bool {
        GenericDialect.supports_struct_literal()
    }

    fn supports_empty_projections(&self) -> bool {
        GenericDialect.supports_empty_projections()
    }

    fn supports_nested_comments(&self) -> bool {
        GenericDialect.supports_nested_comments()
    }

    fn supports_user_host_grantee(&self) -> bool {
        GenericDialect.supports_user_host_grantee()
    }

    fn supports_string_escape_constant(&self) -> bool {
        GenericDialect.supports_string_escape_constant()
    }

    fn supports_array_typedef_with_brackets(&self) -> bool {
        GenericDialect.supports_array_typedef_with_brackets()
    }

    fn supports_match_against(&self) -> bool {
        GenericDialect.supports_match_against()
    }

    fn supports_set_names(&self) -> bool {
        GenericDialect.supports_set_names()
    }

    fn supports_comma_separated_set_assignments(&self) -> bool {
        GenericDialect.supports_comma_separated_set_assignments()
    }

    fn supports_filter_during_aggregation(&self) -> bool {
        GenericDialect.supports_filter_during_aggregation()
    }

    fn supports_select_wildcard_exclude(&self) -> bool {
        GenericDialect.supports_select_wildcard_exclude()
    }

    fn supports_data_type_signed_suffix(&self) -> bool {
        GenericDialect.supports_data_type_signed_suffix()
    }

    fn supports_interval_options(&self) -> bool {
        GenericDialect.supports_interval_options()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    include!("interval_names_oracle.rs");
    use datafusion::arrow::array::{Array, ArrayRef, Int64Array, RecordBatch, StringArray};
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::arrow::util::display::array_value_to_string;
    use datafusion::datasource::MemTable;
    use datafusion::prelude::SessionContext;
    use datafusion::sql::sqlparser::ast::Statement;
    use datafusion::sql::sqlparser::parser::Parser as SqlParser;
    use datafusion_substrait::logical_plan::consumer::from_substrait_plan;
    use datafusion_substrait::logical_plan::producer::to_substrait_plan;
    use std::sync::Arc;

    fn tables() -> Vec<(&'static str, RecordBatch)> {
        let c = Schema::new(vec![
            Field::new("interval", DataType::Int64, true),
            Field::new("k", DataType::Int64, true),
            Field::new("s", DataType::Utf8, true),
            Field::new("n", DataType::Int64, true),
        ]);
        let c = RecordBatch::try_new(
            Arc::new(c),
            vec![
                Arc::new(C_ROWS.iter().map(|r| r.0).collect::<Int64Array>()) as ArrayRef,
                Arc::new(C_ROWS.iter().map(|r| Some(r.1)).collect::<Int64Array>()),
                Arc::new(C_ROWS.iter().map(|r| r.2).collect::<StringArray>()),
                Arc::new(C_ROWS.iter().map(|r| r.3).collect::<Int64Array>()),
            ],
        )
        .unwrap();
        let d = Schema::new(vec![Field::new("k", DataType::Int64, true), Field::new("s", DataType::Utf8, true)]);
        let d = RecordBatch::try_new(
            Arc::new(d),
            vec![
                Arc::new(D_ROWS.iter().map(|r| Some(r.0)).collect::<Int64Array>()) as ArrayRef,
                Arc::new(D_ROWS.iter().map(|r| r.1).collect::<StringArray>()),
            ],
        )
        .unwrap();
        let i = Schema::new(vec![Field::new("x", DataType::Int64, true)]);
        let i = RecordBatch::try_new(
            Arc::new(i),
            vec![Arc::new(INTERVAL_ROWS.iter().copied().map(Some).collect::<Int64Array>()) as ArrayRef],
        )
        .unwrap();
        vec![("c", c), ("d", d), ("interval", i)]
    }

    fn planning_context() -> SessionContext {
        let ctx = SessionContext::new();
        crate::functions::register_gqe_functions(&ctx);
        for (name, batch) in tables() {
            crate::client::register_planning_table(
                &ctx,
                datafusion::common::TableReference::bare(name),
                batch.schema().as_ref(),
                None,
            )
            .unwrap();
        }
        ctx
    }

    fn data_context() -> SessionContext {
        let ctx = SessionContext::new();
        for (name, batch) in tables() {
            let table = MemTable::try_new(batch.schema(), vec![vec![batch]]).unwrap();
            ctx.register_table(datafusion::common::TableReference::bare(name), Arc::new(table)).unwrap();
        }
        ctx
    }

    /// Plans `sql` as GQE does (checks, DataFusion, lowering), sends it through Substrait and runs
    /// it on the same rows.
    async fn rows(sql: &str) -> datafusion::common::Result<(Vec<String>, Vec<String>)> {
        let planning = planning_context();
        let plan = crate::validate::gqe_plan(crate::validate::plan_sql(&planning, sql).await?)?;
        let substrait = to_substrait_plan(&plan, &planning.state())?;
        let data = data_context();
        let plan = from_substrait_plan(&data.state(), &substrait).await?;
        let frame = data.execute_logical_plan(plan).await?;
        let types: Vec<String> =
            frame.schema().fields().iter().map(|f| f.data_type().to_string()).collect();
        let batches = frame.collect().await?;
        let mut out = vec![];
        for batch in &batches {
            for row in 0..batch.num_rows() {
                let values: Vec<String> = batch
                    .columns()
                    .iter()
                    .map(|c| if c.is_null(row) { "NULL".into() } else { array_value_to_string(c, row).unwrap() })
                    .collect();
                out.push(values.join("|"));
            }
        }
        Ok((types, out))
    }

    /// The DuckDB 1.5.6 oracle (oracle/interval_names_duckdb.py): `interval` as a column, table
    /// and alias, interval literals, and SELECT aliases that are also input columns or tables.
    /// A rejected case must fail while planning, with the expected message.
    #[test]
    fn interval_names_match_duckdb() {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async {
            let mut failures = vec![];
            for (sql, expected) in CASES {
                match (expected, rows(sql).await) {
                    (Ok((types, expected)), Ok((got_types, mut got))) => {
                        if !sql.to_uppercase().contains("ORDER BY") {
                            got.sort();
                        }
                        if got != *expected || got_types != *types {
                            failures.push(format!(
                                "{sql}\n  GQE    {got_types:?} {got:?}\n  DuckDB {types:?} {expected:?}"
                            ));
                        }
                    }
                    (Ok(_), Err(error)) => failures.push(format!("{sql}\n  error: {error}")),
                    (Err(reason), result) => {
                        // A rejection is a planning error (parse_sql, plan_sql or gqe_plan).
                        let planning = planning_context();
                        let planned = match crate::validate::plan_sql(&planning, sql).await {
                            Ok(df) => crate::validate::gqe_plan(df).map(|_| ()),
                            Err(error) => Err(error),
                        };
                        match planned {
                            Ok(()) => failures.push(format!("{sql}\n  planned: {result:?}")),
                            Err(error) if !error.to_string().contains(reason) => failures
                                .push(format!("{sql}\n  expected {reason:?}\n  error {error}")),
                            Err(_) => {}
                        }
                    }
                }
            }
            // Known class B divergences: GQE plans them and returns the rows of the stated query.
            // They run in DataFusion as planned (the local Substrait consumer cannot run every
            // scalar subquery).
            for (sql, duckdb, gqe) in DIVERGENCES {
                let data = data_context();
                crate::functions::register_gqe_functions(&data);
                let planned = async {
                    let df = crate::validate::plan_sql(&data, sql).await?;
                    let plan = crate::validate::gqe_plan(df)?;
                    let batches = data.execute_logical_plan(plan).await?.collect().await?;
                    let mut out = vec![];
                    for batch in &batches {
                        for row in 0..batch.num_rows() {
                            let values: Vec<String> = batch
                                .columns()
                                .iter()
                                .map(|c| if c.is_null(row) { "NULL".into() } else { array_value_to_string(c, row).unwrap() })
                                .collect();
                            out.push(values.join("|"));
                        }
                    }
                    datafusion::common::Result::<_>::Ok(out)
                };
                match planned.await {
                    Ok(got) if got == *gqe && got != *duckdb => {}
                    result => failures.push(format!("{sql} (class B)\n  GQE {result:?}\n  expected {gqe:?}")),
                }
            }
            assert!(failures.is_empty(), "{} of {} cases:\n{}", failures.len(), CASES.len(), failures.join("\n"));
        });
    }

    fn assert_parse_error(sql: &str) {
        let error = crate::validate::parse_sql(&datafusion::common::config::ConfigOptions::default(), sql)
            .expect_err(sql)
            .to_string();
        assert!(error.contains("only as a whole GROUP BY or ORDER BY item of the outermost SELECT"), "{sql}: {error}");
    }

    fn parse(sql: &str) -> Vec<Statement> {
        crate::validate::parse_sql(&datafusion::common::config::ConfigOptions::default(), sql)
            .unwrap_or_else(|e| panic!("{sql}: {e}"))
    }

    /// The old reading (sqlparser's Generic dialect) and the new one differ exactly where DuckDB
    /// reads INTERVAL as a name.
    #[test]
    fn interval_is_a_name_where_duckdb_reads_one() {
        let generic = |sql: &str| SqlParser::parse_sql(&GenericDialect, sql);
        // Before: silently a literal (`INTERVAL +1`, `INTERVAL x`, `INTERVAL DESC` sorted
        // ascending); DuckDB reads the column. Now rejected while parsing.
        for (sql, before) in [
            ("SELECT interval + 1 FROM c", "SELECT INTERVAL +1 FROM c"),
            ("SELECT interval - 1 FROM c", "SELECT INTERVAL -1 FROM c"),
            ("SELECT interval x FROM c", "SELECT INTERVAL x FROM c"),
        ] {
            assert_eq!(generic(sql).unwrap()[0].to_string(), before, "{sql}");
            assert_parse_error(sql);
        }
        // Before: the literal INTERVAL with value `DESC` (a column named desc), sorted ascending;
        // DuckDB sorts by the column interval, descending. Now rejected (no alias interval), and
        // with an alias the alias, descending.
        let sql = "SELECT k FROM c ORDER BY interval DESC";
        assert_eq!(generic(sql).unwrap()[0].to_string(), "SELECT k FROM c ORDER BY INTERVAL DESC");
        assert_parse_error(sql);
        let sql = "SELECT k AS interval FROM d ORDER BY interval DESC";
        assert_eq!(generic(sql).unwrap()[0].to_string(), "SELECT k AS interval FROM d ORDER BY INTERVAL DESC");
        assert_eq!(parse(sql)[0].to_string(), sql);
        // Before: a parse error; now the alias in the allowed positions.
        for sql in [
            "SELECT k AS interval FROM d GROUP BY interval, s ORDER BY interval, s",
        ] {
            assert!(generic(sql).is_err(), "{sql}");
            assert_eq!(parse(sql)[0].to_string(), sql);
        }
        // Rejected: names outside the allowed positions, also where INTERVAL ends an item.
        for sql in [
            "SELECT interval::VARCHAR FROM c",
            "SELECT max(interval) FROM c",
            "SELECT coalesce(k, interval) FROM c",
            "SELECT +interval FROM c",
            "SELECT k FROM c ORDER BY +interval",
            "SELECT k FROM c ORDER BY (interval)",
            "SELECT interval AS x FROM c",
            "SELECT k FROM c WHERE k IN (interval)",
            "SELECT sum(k) OVER (ORDER BY interval) FROM c",
            "SELECT interval ISNULL FROM c",
            "SELECT interval quarters FROM c",
            "SELECT max(c.interval) FROM c",
            "SELECT k FROM c ORDER BY c.interval",
            "SELECT interval.x FROM interval",
            "SELECT interval, k FROM c",
            "SELECT x FROM (SELECT interval FROM c GROUP BY interval) AS q",
            "SELECT k AS interval FROM d GROUP BY interval UNION SELECT 1 ORDER BY interval",
            "SELECT (SELECT k AS interval FROM d LIMIT 1) AS x FROM d ORDER BY interval",
        ] {
            assert_parse_error(sql);
        }
        // Unchanged: literals and type names.
        for sql in [
            "SELECT INTERVAL '1 hour'",
            "SELECT INTERVAL 1 HOUR",
            "SELECT INTERVAL '1' HOUR",
            "SELECT INTERVAL (k) DAY FROM c",
            "SELECT INTERVAL E'1 day'",
            "SELECT INTERVAL $$1 day$$",
            "SELECT CAST(k AS INTERVAL) FROM c",
            "SELECT k::INTERVAL FROM c",
            "CREATE TABLE e (x INTERVAL)",
            "SELECT k AS interval FROM c",
            "SELECT x FROM interval",
            "SELECT \"interval\" FROM c",
        ] {
            assert_eq!(parse(sql), generic(sql).unwrap(), "{sql}");
        }
    }

    /// The spelling rule applies to each statement on its own (Codex r3).
    #[test]
    fn spelling_is_checked_per_statement() {
        let options = datafusion::common::config::ConfigOptions::default();
        for sql in [
            "SELECT \"interval\" FROM c; SELECT k AS interval FROM d ORDER BY interval",
            "SELECT k AS interval FROM d ORDER BY interval; SELECT \"INTERVAL\" FROM c;",
            "SELECT ';' AS \"Interval\"; SELECT k AS interval FROM d ORDER BY interval",
        ] {
            assert_eq!(crate::validate::parse_sql(&options, sql).unwrap_or_else(|e| panic!("{sql}: {e}")).len(), 2, "{sql}");
        }
        let sql = "SELECT 1; SELECT k AS \"INTERVAL\", k AS interval FROM d ORDER BY interval";
        let error = crate::validate::parse_sql(&options, sql).unwrap_err().to_string();
        assert!(error.contains("must write every name interval unquoted, in lower case and in ASCII"), "{error}");
    }

    /// The wrapper is the Generic dialect apart from `parse_prefix`: identical ASTs on statements
    /// without INTERVAL names, including the corpus's syntax (FROM-first, QUALIFY, lambdas, ...).
    #[test]
    fn the_dialect_is_generic_apart_from_interval() {
        assert_eq!(GqeDialect.dialect(), GenericDialect.dialect());
        for sql in [
            "FROM c SELECT k",
            "SELECT k FROM c QUALIFY row_number() OVER (ORDER BY k) = 1",
            "SELECT * EXCLUDE (s) FROM c",
            "SELECT k FROM c LIMIT 2, 3",
            "SELECT `k` FROM c",
            "SELECT k, FROM c",
            "SELECT {'a': 1}",
            "SELECT k FROM c WHERE s LIKE 'a%' ESCAPE '!'",
            "SELECT count(*) FILTER (WHERE k > 1) FROM c",
            "SELECT date_part('hour', TIMESTAMP '2016-01-01 01:00:00')",
            "SELECT EXTRACT(hour FROM TIMESTAMP '2016-01-01 01:00:00')",
            "SELECT U&'a'",
            "SELECT k FROM c GROUP BY ALL",
            "SELECT k FROM c ORDER BY ALL",
            "WITH w AS (SELECT 1 AS k) SELECT * FROM w",
            "SELECT k FROM c WHERE k IN (SELECT k FROM d) AND EXISTS (SELECT 1)",
            "SELECT CASE WHEN k > 1 THEN 'a' END, TRY_CAST(s AS INT), s::INT FROM c",
        ] {
            let generic = SqlParser::parse_sql(&GenericDialect, sql).map_err(|e| e.to_string());
            let gqe = SqlParser::parse_sql(&GqeDialect, sql).map_err(|e| e.to_string());
            assert_eq!(gqe, generic, "{sql}");
        }
    }
}
