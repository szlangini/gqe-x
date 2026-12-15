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


//! The SQL dialect in which GQE plans: DataFusion's Generic dialect, except that `INTERVAL` is
//! read as a name where DuckDB 1.5.6 reads it as one.
//!
//! DuckDB parses with PostgreSQL's grammar, in which INTERVAL is a column-name keyword: a column,
//! table or alias may be called `interval`. Where an expression starts (`c_expr`), INTERVAL begins
//! an interval literal only before a string constant (`'…'`, `E'…'`, `$$…$$`), an integer
//! constant or `(`; before any other token it is a column reference. Checked with DuckDB 1.5.6:
//! `SELECT interval + 1`, `interval - 1`, `interval, k`, `GROUP BY interval, s`,
//! `ORDER BY interval DESC` and `interval::VARCHAR` read the column; `INTERVAL '1 hour'`,
//! `INTERVAL 1 HOUR` and `INTERVAL (k) DAY` are literals; `INTERVAL 1.5 HOUR` and `INTERVAL -1 HOUR`
//! are syntax errors.
//!
//! sqlparser's Generic dialect reserves INTERVAL for literals instead: `GROUP BY interval, s` does
//! not parse, and `interval + 1` / `interval - 1` parse as the literals `INTERVAL +1` and
//! `INTERVAL -1`. [`GqeDialect`] is the Generic dialect (every method that `GenericDialect`
//! overrides in sqlparser 0.59.0, forwarded) with DuckDB's rule in [`Dialect::parse_prefix`], which
//! the parser calls exactly where an expression starts. Type names (`CAST(x AS INTERVAL)`) and
//! identifiers elsewhere (`AS interval`, `FROM interval`) do not go through it.

use datafusion::sql::sqlparser::ast::{Expr, Ident};
use datafusion::sql::sqlparser::dialect::{Dialect, GenericDialect};
use datafusion::sql::sqlparser::keywords::Keyword;
use datafusion::sql::sqlparser::parser::{Parser, ParserError};
use datafusion::sql::sqlparser::tokenizer::Token;

/// DataFusion's Generic dialect with DuckDB's reading of `INTERVAL` (see the module docs).
#[derive(Debug, Default)]
pub struct GqeDialect;

/// How DuckDB 1.5.6 reads INTERVAL where an expression starts, by the token after it.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum IntervalWord {
    /// The start of an interval literal (sqlparser parses it).
    Literal,
    /// A column (or alias) named `interval`.
    Name,
    /// A form that DuckDB rejects or that GQE cannot read as DuckDB does.
    Rejected(&'static str),
}

/// DuckDB's reading of INTERVAL followed by the tokens `next`, `after` and `third`.
pub(crate) fn interval_word(next: &Token, after: &Token, third: &Token) -> IntervalWord {
    use IntervalWord::*;
    match next {
        Token::SingleQuotedString(_) | Token::EscapedStringLiteral(_) | Token::DollarQuotedString(_) => {
            Literal
        }
        Token::LParen => Literal,
        Token::Number(n, _) if !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()) => Literal,
        Token::Number(..) => Rejected("DuckDB does not read INTERVAL before a non-integer number"),
        // Other string constants (N'…', X'…', B'…', …): not DuckDB's interval syntax.
        Token::NationalStringLiteral(_)
        | Token::HexStringLiteral(_)
        | Token::SingleQuotedByteStringLiteral(_)
        | Token::DoubleQuotedByteStringLiteral(_)
        | Token::SingleQuotedRawStringLiteral(_)
        | Token::DoubleQuotedRawStringLiteral(_)
        | Token::TripleSingleQuotedString(_)
        | Token::TripleDoubleQuotedString(_)
        | Token::UnicodeStringLiteral(_) => {
            Rejected("DuckDB does not read INTERVAL before this kind of string")
        }
        // `INTERVAL -1 HOUR`: DuckDB rejects it (a sign does not start an interval literal, and a
        // unit is no bare alias); `interval - 1` is the column minus 1 in DuckDB and here.
        Token::Minus | Token::Plus
            if matches!(after, Token::Number(..))
                && matches!(third, Token::Word(w) if is_unit(w.keyword) && w.quote_style.is_none()) =>
        {
            Rejected("DuckDB rejects a signed number and a unit after INTERVAL")
        }
        // `interval hour`: DuckDB rejects a unit as a bare alias; sqlparser would accept it.
        Token::Word(w) if is_unit(w.keyword) && w.quote_style.is_none() => {
            Rejected("DuckDB rejects INTERVAL before a unit without a literal")
        }
        // `interval NULL`, `interval TRUE`, placeholders: DuckDB syntax errors.
        Token::Word(w)
            if matches!(w.keyword, Keyword::NULL | Keyword::TRUE | Keyword::FALSE)
                && w.quote_style.is_none() =>
        {
            Rejected("DuckDB rejects INTERVAL before NULL, TRUE or FALSE")
        }
        Token::Placeholder(_) => Rejected("DuckDB rejects INTERVAL before a parameter"),
        _ => Name,
    }
}

/// The units after which DuckDB rejects a bare alias (`SELECT k hour` is a syntax error).
fn is_unit(keyword: Keyword) -> bool {
    matches!(
        keyword,
        Keyword::YEAR
            | Keyword::YEARS
            | Keyword::MONTH
            | Keyword::MONTHS
            | Keyword::WEEK
            | Keyword::WEEKS
            | Keyword::DAY
            | Keyword::DAYS
            | Keyword::HOUR
            | Keyword::HOURS
            | Keyword::MINUTE
            | Keyword::MINUTES
            | Keyword::SECOND
            | Keyword::SECONDS
            | Keyword::MILLISECOND
            | Keyword::MILLISECONDS
            | Keyword::MICROSECOND
            | Keyword::MICROSECONDS
            | Keyword::QUARTER
            | Keyword::DECADE
            | Keyword::CENTURY
            | Keyword::MILLENNIUM
            | Keyword::TO
    )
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
        let after = parser.peek_nth_token_ref(2).token.clone();
        let third = parser.peek_nth_token_ref(3).token.clone();
        match interval_word(&next, &after, &third) {
            IntervalWord::Literal => None,
            IntervalWord::Name => {
                parser.advance_token();
                Some(Ok(Expr::Identifier(Ident {
                    value: word.value,
                    quote_style: None,
                    span,
                })))
            }
            IntervalWord::Rejected(why) => Some(Err(ParserError::ParserError(format!(
                "GQE does not read {} {next}: {why} (at {})",
                word.value, span.start
            )))),
        }
    }

    /// DuckDB accepts neither INTERVAL nor a unit (`SELECT k hour`) as an alias without AS;
    /// sqlparser's Generic dialect accepts both. Otherwise the Generic dialect's rule.
    fn is_select_item_alias(&self, explicit: bool, kw: &Keyword, parser: &mut Parser) -> bool {
        if !explicit && (*kw == Keyword::INTERVAL || is_unit(*kw)) {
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
    async fn rows(sql: &str) -> datafusion::common::Result<Vec<String>> {
        let planning = planning_context();
        let plan = crate::validate::gqe_plan(crate::validate::plan_sql(&planning, sql).await?)?;
        let substrait = to_substrait_plan(&plan, &planning.state())?;
        let data = data_context();
        let plan = from_substrait_plan(&data.state(), &substrait).await?;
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
        Ok(out)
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
                    (Ok(expected), Ok(mut got)) => {
                        if !sql.to_uppercase().contains("ORDER BY") {
                            got.sort();
                        }
                        if got != *expected {
                            failures.push(format!("{sql}\n  GQE    {got:?}\n  DuckDB {expected:?}"));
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
            assert!(failures.is_empty(), "{} of {} cases:\n{}", failures.len(), CASES.len(), failures.join("\n"));
        });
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
        // Before: `interval + 1` was the literal `INTERVAL +1`; now the column plus 1.
        for (sql, before, after) in [
            ("SELECT interval + 1 FROM c", "SELECT INTERVAL +1 FROM c", "SELECT interval + 1 FROM c"),
            ("SELECT interval - 1 FROM c", "SELECT INTERVAL -1 FROM c", "SELECT interval - 1 FROM c"),
            ("SELECT interval x FROM c", "SELECT INTERVAL x FROM c", "SELECT interval AS x FROM c"),
            // Before: the literal INTERVAL with value `DESC` (a column named desc), sorted ascending.
            ("SELECT k FROM c ORDER BY interval DESC", "SELECT k FROM c ORDER BY INTERVAL DESC", "SELECT k FROM c ORDER BY interval DESC"),
        ] {
            assert_eq!(generic(sql).unwrap()[0].to_string(), before, "{sql}");
            assert_eq!(parse(sql)[0].to_string(), after, "{sql}");
        }
        // Before: a parse error; now a name.
        for sql in [
            "SELECT k AS interval FROM d GROUP BY interval, s ORDER BY interval, s",
            "SELECT interval, k FROM c",
            "SELECT interval::VARCHAR FROM c",
            "SELECT max(interval) FROM c",
            "SELECT interval.x FROM interval",
        ] {
            assert!(generic(sql).is_err(), "{sql}");
            assert_eq!(parse(sql)[0].to_string(), sql);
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
