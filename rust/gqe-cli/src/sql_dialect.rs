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
//! `interval` may name a column or alias in a few positions, where DuckDB 1.5.6 reads it the same
//! way.
//!
//! DuckDB parses with PostgreSQL's grammar, in which INTERVAL is a column-name keyword: where an
//! expression starts, INTERVAL begins an interval literal only before a string constant, an
//! integer or `(`, and is a column reference before any other token. sqlparser's Generic dialect
//! always starts a literal: `GROUP BY interval, s` does not parse, `interval + 1` is the literal
//! `INTERVAL +1` and `ORDER BY interval DESC` the literal `INTERVAL DESC`.
//!
//! GQE reads only what it needs for `SELECT time_bucket(…) AS interval … GROUP BY interval ORDER
//! BY interval` (Trading), and rejects the rest:
//! * literals: as sqlparser parses them, before a string constant (`'…'`, `E'…'`, `$$…$$`), an
//!   integer or `(`;
//! * a name: the whole of a SELECT item (`SELECT interval, k`), of a GROUP BY item, or of an ORDER
//!   BY item (with ASC/DESC and NULLS FIRST/LAST). The parser reads INTERVAL as a name only
//!   before a token that can end such an item ([`ends_item`]); [`check_interval_names`] then
//!   rejects every name `interval` in any other position of the parsed statement (operands,
//!   function arguments, `(interval)`, `interval AS x`, window ORDER BY, …);
//! * everything else is a planning error: INTERVAL before an operator, ISNULL, a sign, a word
//!   (a unit, an implicit alias), a non-integer number or another kind of string. DuckDB reads
//!   some of these (`interval + 1` is the column plus 1) and rejects others (`INTERVAL -1 HOUR`).
//!
//! `AS interval` (an alias), `FROM interval` and `"interval"` were names before and are unchanged.
//! `interval` is never an implicit alias (`SELECT k interval` is a DuckDB syntax error). Which
//! input a name `interval` binds to is checked by `validate::check_interval_binding`.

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
         a whole SELECT, GROUP BY or ORDER BY item"
    )
}

/// Rejects every unquoted name `interval` (only [`GqeDialect`] produces one) that is not the
/// whole of a SELECT item, a GROUP BY item or a query's ORDER BY item.
pub fn check_interval_names(statements: &[Statement]) -> Result<(), String> {
    fn is_interval(ident: &Ident) -> bool {
        ident.quote_style.is_none() && ident.value.eq_ignore_ascii_case("interval")
    }
    /// `interval` or a qualified `t.interval` (sqlparser reads the part after the period with
    /// `parse_prefix` too).
    fn is_name(expr: &Expr) -> bool {
        match expr {
            Expr::Identifier(ident) => is_interval(ident),
            Expr::CompoundIdentifier(parts) => parts.last().is_some_and(is_interval),
            _ => false,
        }
    }
    /// The addresses of the allowed names.
    struct Allowed(Vec<*const Expr>);
    impl Allowed {
        /// A whole GROUP BY or ORDER BY item: only the bare name.
        fn add(&mut self, expr: &Expr) {
            if matches!(expr, Expr::Identifier(ident) if is_interval(ident)) {
                self.0.push(expr as *const Expr);
            }
        }
        /// A whole SELECT item: `interval` or `t.interval`.
        fn add_select_item(&mut self, expr: &Expr) {
            if is_name(expr) {
                self.0.push(expr as *const Expr);
            }
        }
        fn set_expr(&mut self, body: &SetExpr) {
            match body {
                SetExpr::Select(select) => {
                    for item in &select.projection {
                        if let SelectItem::UnnamedExpr(expr) = item {
                            self.add_select_item(expr);
                        }
                    }
                    if let GroupByExpr::Expressions(exprs, _) = &select.group_by {
                        for expr in exprs {
                            self.add(expr);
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
    impl Visitor for Allowed {
        type Break = ();
        fn pre_visit_query(&mut self, query: &Query) -> ControlFlow<()> {
            self.set_expr(&query.body);
            if let Some(order_by) = &query.order_by {
                if let OrderByKind::Expressions(items) = &order_by.kind {
                    for item in items {
                        self.add(&item.expr);
                    }
                }
            }
            ControlFlow::Continue(())
        }
    }
    let mut allowed = Allowed(vec![]);
    for statement in statements {
        let _ = statement.visit(&mut allowed);
    }
    let mut bad = None;
    for statement in statements {
        let _ = visit_expressions(statement, |expr| {
            if is_name(expr) && !allowed.0.contains(&(expr as *const Expr)) {
                bad = Some(match expr {
                    Expr::Identifier(ident) => ident.span.start.to_string(),
                    Expr::CompoundIdentifier(parts) => {
                        parts.last().map(|p| p.span.start.to_string()).unwrap_or_default()
                    }
                    _ => String::new(),
                });
                return ControlFlow::Break(());
            }
            ControlFlow::Continue(())
        });
        if let Some(at) = bad {
            return Err(rejected(&format!("inside an expression or a SELECT item with AS ({at})")));
        }
    }
    Ok(())
}

impl Dialect for GqeDialect {
    /// The Generic dialect's: sqlparser's `dialect_of!(… is GenericDialect)` checks hold.
    fn dialect(&self) -> std::any::TypeId {
        std::any::TypeId::of::<GenericDialect>()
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
        match interval_word(&next) {
            IntervalWord::Literal => None,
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

    /// `interval` is no implicit alias (`SELECT k interval` is a DuckDB syntax error, which the
    /// Generic dialect accepts). Otherwise the Generic dialect's rule.
    fn is_select_item_alias(&self, explicit: bool, kw: &Keyword, parser: &mut Parser) -> bool {
        if !explicit && *kw == Keyword::INTERVAL {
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
            for (sql, duckdb, gqe) in DIVERGENCES {
                match rows(sql).await {
                    Ok((_, got)) if got == *gqe && got != *duckdb => {}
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
        assert!(error.contains("GQE reads interval only as a whole SELECT, GROUP BY or ORDER BY item"), "{sql}: {error}");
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
        // now the column `interval`, descending.
        let sql = "SELECT k FROM c ORDER BY interval DESC";
        assert_eq!(generic(sql).unwrap()[0].to_string(), "SELECT k FROM c ORDER BY INTERVAL DESC");
        assert_eq!(parse(sql)[0].to_string(), sql);
        // Before: a parse error; now a name in the allowed positions.
        for sql in [
            "SELECT k AS interval FROM d GROUP BY interval, s ORDER BY interval, s",
            "SELECT interval, k FROM c",
            "SELECT x FROM (SELECT interval FROM c GROUP BY interval) AS q",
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
