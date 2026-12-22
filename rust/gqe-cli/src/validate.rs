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

//! Rejection of plans that GQE would execute with different semantics.
//!
//! The `datafusion-substrait` producer drops some aggregate and window
//! modifiers without an error, and GQE lowers `ANY_VALUE` to `MIN`. A plan
//! with such a modifier would therefore run as a different query. This module
//! rejects those plans before they are serialized:
//!
//! - `ANY_VALUE` with an aggregate ordering. DuckDB returns the first non-NULL
//!   value in that order, which `MIN` does not compute.
//! - `ANY_VALUE` as a window function.
//! - Other aggregates with an ordering, except `MIN`, `MAX` and `COUNT`. GQE's
//!   consumer ignores the ordering, which changes for example a floating-point
//!   `SUM`.
//! - Window functions with DISTINCT or FILTER. The producer serializes them as
//!   plain window functions (`window_function.rs`, `invocation: 0`).
//! - Aggregate and window functions with `IGNORE NULLS`, which the producer
//!   drops.
//! - DISTINCT aggregates whose argument GQE can represent in another domain:
//!   a cast that can merge values or a computed DECIMAL anywhere in its
//!   derivation (`distinct::check_distinct_domain`). DataFusion's
//!   `single_distinct_to_groupby` would group on those values.
//! - Casts to DECIMAL that must round to the target scale or can overflow its
//!   precision, which GQE checks neither: a literal must be exact at the
//!   target scale, and a DOUBLE only qualifies as DataFusion's comparison
//!   coercion against an exactly represented value ([`comparison_casts`]).
//! - Grouping keys and `ANY_VALUE` arguments whose DECIMAL values GQE's
//!   FLOAT64 representation can change (`distinct::check_physical_domain`).
//!
//! The check runs three times: as the first analyzer rule on the plan as
//! written, where every cast is explicit; as the last analyzer rule, after
//! type coercion and before the optimizer folds casts of literals; and as the
//! last optimizer rule on the plan that is serialized.

use datafusion::common::config::ConfigOptions;
use datafusion::common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion::arrow::datatypes::DataType;
use datafusion::common::{DFSchema, Result, plan_err};
use datafusion::logical_expr::ExprSchemable;
use datafusion::logical_expr::expr::{GroupingSet, NullTreatment, WindowFunction};
use datafusion::logical_expr::{Expr, JoinType, LogicalPlan};
use datafusion::optimizer::analyzer::AnalyzerRule;
use datafusion::optimizer::{OptimizerConfig, OptimizerRule};

use std::collections::HashSet;

use datafusion::common::ScalarValue;
use datafusion::logical_expr::Operator;

use crate::distinct::{
    check_distinct_domain, check_physical_domain, is_decimal, is_exact_in_float64, needs_distinct,
};

/// The significant digits that FLOAT64 holds for every decimal: two different decimals of at most
/// 15 significant digits are two different FLOAT64 values, and each prints back as itself.
const FLOAT64_EXACT_DIGITS: i16 = 15;

/// Parses `sql` (all statements) as `SessionContext::sql` of a session with `options` would: in
/// its SQL dialect (`datafusion.sql_parser.dialect`, Generic by default) and with its recursion
/// limit. A text that does not parse is an error, and so is a text with a carriage return that
/// ends no CRLF line, a number that runs into a word or contains underscores, or text after the
/// statements (such as a stray END).
///
/// Every SQL check of this module runs on the parsed statements, so a client must plan exactly
/// those statements ([`plan_statement`]), never their text again: a planner that parses the text
/// itself, in another dialect or after printing, would plan an AST that no check saw.
pub fn parse_sql(
    options: &datafusion::common::config::ConfigOptions,
    sql: &str,
) -> Result<Vec<datafusion::sql::sqlparser::ast::Statement>> {
    use datafusion::sql::sqlparser::dialect::dialect_from_str;
    use datafusion::sql::sqlparser::parser::{Parser, ParserError};
    use datafusion::sql::sqlparser::tokenizer::{Token, TokenWithSpan, Tokenizer};
    let name = options.sql_parser.dialect;
    let dialect = dialect_from_str(name).ok_or_else(|| {
        datafusion::common::plan_datafusion_err!("GQE cannot parse SQL in the dialect {name}")
    })?;
    // The planning dialect (Generic) reads INTERVAL as a name where DuckDB does
    // (`crate::sql_dialect`).
    let dialect: Box<dyn datafusion::sql::sqlparser::dialect::Dialect> = if dialect.dialect()
        == std::any::TypeId::of::<datafusion::sql::sqlparser::dialect::GenericDialect>()
    {
        Box::new(crate::sql_dialect::GqeDialect)
    } else {
        dialect
    };
    // A bare CR ends a `--` comment for some readers (DuckDB) but not for the tokenizer, which
    // would swallow the rest of the line into the comment.
    let bytes = sql.as_bytes();
    if (0..bytes.len()).any(|i| bytes[i] == b'\r' && bytes.get(i + 1) != Some(&b'\n')) {
        return plan_err!("GQE does not parse SQL with a carriage return that ends no CRLF line");
    }
    let cannot_parse =
        |e: ParserError| datafusion::common::plan_datafusion_err!("GQE cannot parse the SQL text: {e}");
    let tokens = Tokenizer::new(dialect.as_ref(), sql)
        .tokenize_with_location()
        .map_err(|e| cannot_parse(e.into()))?;
    // A number glued to a word is not one literal: `10_000` reads as `10 AS _000`.
    for pair in tokens.windows(2) {
        if let [TokenWithSpan { token: Token::Number(number, _), .. }, TokenWithSpan { token: next, .. }] =
            pair
        {
            if number.contains('_') || matches!(next, Token::Word(_)) {
                return plan_err!(
                    "GQE does not support the numeric literal {number}{next}: a number must not \
                     run into a word or contain underscores"
                );
            }
        }
    }
    let words: Vec<Token> = tokens.iter().map(|t| t.token.clone()).collect();
    let mut parser = Parser::new(dialect.as_ref())
        .with_recursion_limit(options.sql_parser.recursion_limit)
        .with_tokens_with_locations(tokens);
    let statements = parser.parse_statements().map_err(cannot_parse)?;
    // `parse_statements` stops at a stray END; the whole text must be statements.
    let rest = parser.peek_token();
    if rest.token != Token::EOF {
        return plan_err!("GQE cannot parse the SQL text: unexpected {rest} after the statements");
    }
    crate::sql_dialect::check_interval_names(&statements, &words)
        .map_err(|e| datafusion::common::plan_datafusion_err!("GQE cannot parse the SQL text: {e}"))?;
    Ok(statements)
}

/// Checks `statement` ([`check_statement_literals`]) and plans that same AST with `ctx`, as
/// `SessionContext::sql` would plan its text: DDL such as CREATE VIEW takes effect in `ctx`.
pub async fn plan_statement(
    ctx: &datafusion::prelude::SessionContext,
    statement: &datafusion::sql::sqlparser::ast::Statement,
) -> Result<datafusion::prelude::DataFrame> {
    // F43e e1 (MLFE uc06): an admitted row-value IN as an EXISTS (crate::row_in); a lowered
    // statement that does not plan keeps the error of the statement as written.
    let written = statement;
    let row_in = crate::row_in::lower_row_values_in(ctx, statement).await?;
    let statement = row_in.as_ref().unwrap_or(statement);
    // F38 (MLFE uc08): `<column> COLLATE "C"` as an ORDER BY item is the column's byte order.
    let collated = crate::collate::strip_c(statement)?;
    let statement = collated.as_ref().map_or(statement, |c| &c.stripped);
    // F45: DataFusion drops a TABLESAMPLE; refused in every statement.
    crate::sample::check_no_sample(statement)?;
    check_statement_literals(std::slice::from_ref(statement))?;
    crate::grouping_sets::check_written_set_count(statement)?;
    // F19 (MLFE): the manifest's two-part table names (`train."order"` -> `train_order`), on
    // every planning path.
    crate::l2::register_qualified_names(ctx).await?;
    let planned = ctx
        .state()
        .statement_to_plan(datafusion::sql::parser::Statement::Statement(Box::new(
            statement.clone(),
        )))
        .await;
    // F27: a statement that DataFusion refuses is planned once more with its CTE column lists
    // written as aliases (crate::recursive::name_cte_columns); its error stays the base's.
    let planned = match planned {
        Err(error) => match crate::recursive::name_cte_columns(statement) {
            Some(named) => ctx
                .state()
                .statement_to_plan(datafusion::sql::parser::Statement::Statement(Box::new(named)))
                .await
                .map_err(|_| error),
            None => Err(error),
        },
        planned => planned,
    };
    let planned = match planned {
        Err(error) if row_in.is_some() => Err(ctx
            .state()
            .statement_to_plan(datafusion::sql::parser::Statement::Statement(Box::new(
                written.clone(),
            )))
            .await
            .err()
            .unwrap_or(error)),
        planned => planned,
    };
    let plan = match planned {
        Ok(plan) => plan,
        // An interval that DataFusion cannot read either: GQE's reason first.
        Err(error) => {
            check_statement_intervals(std::slice::from_ref(statement))?;
            return Err(error);
        }
    };
    // F29r: a MATERIALIZED CTE only with a deterministic body, then planned as any CTE.
    crate::materialized::check_statement(&ctx.state(), statement).await?;
    // F27c: DuckDB's `/` of two integers, a DOUBLE division (crate::division).
    let plan = crate::division::duckdb_divisions(plan)?;
    if let Some(collated) = &collated {
        // Resolve each marked key after the analyzer (type coercion), in a copy of the session
        // that knows the marker function.
        let mut state = ctx.state();
        datafusion::execution::FunctionRegistry::register_udf(
            &mut state,
            std::sync::Arc::new(crate::collate::marker_udf()),
        )?;
        let marked = state
            .statement_to_plan(datafusion::sql::parser::Statement::Statement(Box::new(
                collated.marked.clone(),
            )))
            .await?;
        let analyzed = state.analyzer().execute_and_check(marked, state.config_options(), |_, _| {})?;
        crate::collate::check_marked(&analyzed, collated.count)?;
    }
    if crate::sql_dialect::uses_interval_name(statement) {
        check_interval_scope(&plan)?;
    }
    // Before DataFusion folds any interval (the plan is not optimized yet).
    if crate::timestamps::references_timestamp_columns(&plan)? {
        check_statement_intervals(std::slice::from_ref(statement))?;
    }
    // The policies of new shapes verify intervals on the SQL text (crate::guard).
    // G-CF r2: every interval count is a written integer (crate::folding).
    crate::folding::check_written_intervals(statement)?;
    let intervals = crate::guard::WrittenIntervals::of(statement);
    let numerics = crate::decimal::WrittenNumerics::of(statement);
    let counts = crate::date_days::WrittenCounts::of(statement);
    crate::decimal::check_statement_functions(statement)?;
    crate::regexp::check_statement_functions(statement)?;
    crate::date_days::check_statement_functions(statement)?;
    crate::spatial::check_statement_functions(statement)?;
    crate::intervals::check_statement_functions(statement)?;
    crate::stddev_checks::check_statement_functions(statement)?;
    let (mut state, plan) = ctx.execute_logical_plan(plan).await?.into_parts();
    state
        .config_mut()
        .set_extension(std::sync::Arc::new(intervals));
    state.config_mut().set_extension(std::sync::Arc::new(numerics));
    state.config_mut().set_extension(std::sync::Arc::new(counts));
    Ok(datafusion::prelude::DataFrame::new(state, plan))
}

/// For a statement that reads `interval` as a name (`sql_dialect::check_interval_names`, which
/// leaves only the outermost SELECT's alias `interval` for it to mean): rejects the plan if any
/// relation in it, at any depth (base tables with all their columns, derived tables, CTEs, column
/// alias lists of joins), is named interval or has a column named interval, in any case. DuckDB
/// and DataFusion would then resolve `interval` by different rules.
fn check_interval_scope(plan: &LogicalPlan) -> Result<()> {
    fn named(name: &str) -> bool {
        name.eq_ignore_ascii_case("interval")
    }
    let mut found = None;
    plan.apply_with_subqueries(|node| {
        let (name, schema) = match node {
            LogicalPlan::TableScan(scan) => (scan.table_name.table().to_string(), scan.source.schema()),
            LogicalPlan::SubqueryAlias(alias) => {
                (alias.alias.table().to_string(), std::sync::Arc::clone(alias.schema.inner()))
            }
            _ => return Ok(TreeNodeRecursion::Continue),
        };
        if named(&name) || schema.fields().iter().any(|f| named(f.name())) {
            found = Some(name);
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    match found {
        Some(relation) => plan_err!(
            "GQE does not plan the alias interval where the relation {relation} is named interval \
             or has a column named interval (in any case): DuckDB and DataFusion may bind \
             interval differently"
        ),
        None => Ok(()),
    }
}

/// Parses the single statement `sql` as `ctx.sql` would ([`parse_sql`]), checks it and plans that
/// same AST ([`plan_statement`]). For SQL producers (`rust/producer`). A text that does not parse,
/// or that is not exactly one statement, is an error.
pub async fn plan_sql(
    ctx: &datafusion::prelude::SessionContext,
    sql: &str,
) -> Result<datafusion::prelude::DataFrame> {
    let statements = parse_sql(ctx.state().config().options(), sql)?;
    match statements.as_slice() {
        [statement] => plan_statement(ctx, statement).await,
        _ => plan_err!("GQE plans exactly one SQL statement, not {}", statements.len()),
    }
}

/// The plan that GQE receives for `df`: DataFusion's optimized plan, with the timestamps of loader
/// rule L2 columns lowered to Int64 microseconds ([`crate::timestamps::lower_timestamps`]) and the
/// lowered plan checked again. Every Substrait plan for GQE is produced from this plan.
///
/// With a policy of a newly supported shape active ([`crate::guard`]), the analyzer and the
/// optimizer run as in `DataFrame::into_optimized_plan`, and the policies are decided between them
/// on the written and the analyzed plan; a new shape of a policy that the query turned off fails.
pub fn gqe_plan(df: datafusion::prelude::DataFrame) -> Result<LogicalPlan> {
    // F27: recursive CTEs as GQE's extension nodes, after every check (crate::recursive).
    gqe_plan_checked(df).and_then(crate::recursive::lower_recursive_queries)
}

/// [`gqe_plan`] before the recursive CTEs are lowered.
fn gqe_plan_checked(df: datafusion::prelude::DataFrame) -> Result<LogicalPlan> {
    crate::semi_anti::take_refused();
    let df = lower_written(df)?;
    // F16 (crate::decimal): plan with the deferral of computed DECIMAL keys. If a key was deferred
    // and the statement fails the gate, or the lowering or any later check fails, the statement
    // is planned again exactly as the base plans it, so a refused query keeps the base's reason.
    // F35 r4: unless the failed lowering passed a semi or anti join (a loud refusal).
    let attempt = {
        let deferral = crate::decimal::Deferral::enable();
        plan_for_gqe(with_alias_copy(df.clone()), Attempt::Decimal(&deferral))
    };
    match attempt {
        Ok(Some(plan)) => return Ok(plan),
        Err(e) if crate::semi_anti::take_refused() => return Err(e),
        _ => {}
    }
    // F22a (crate::rank): plan with the exact DOUBLE ranking keys admitted. If none was admitted
    // or deferred, or the lowering or any later check fails, the base planning follows.
    let attempt = {
        let mode = crate::rank::Mode::enable();
        plan_for_gqe(with_alias_copy(df.clone()), Attempt::Rank(&mode))
    };
    match attempt {
        Ok(Some(plan)) => return Ok(plan),
        Err(e) if crate::semi_anti::take_refused() => return Err(e),
        _ => {}
    }
    plan_for_gqe(df, Attempt::Base).map(|plan| plan.expect("planned without F16 and F22a"))
}

/// The written plan as every later step sees it: F43e's exact rewrites of DuckDB operators that
/// DataFusion plans differently or that the Substrait producer would drop (MIN/MAX window FILTER,
/// [`crate::window_filter`]; DATE - DATE as BIGINT days, [`crate::date_diff`]).
fn lower_written(df: datafusion::prelude::DataFrame) -> Result<datafusion::prelude::DataFrame> {
    let (state, plan) = df.into_parts();
    let plan = crate::window_filter::lower_window_filters(plan)?;
    let plan = crate::date_diff::lower_date_differences(plan)?;
    // F48 piece 2 (F16c): comparisons of DECIMAL SUMs scaled by a written literal as exact INT64
    // comparisons (crate::scaled_compare).
    let numerics = state
        .config()
        .get_extension::<crate::decimal::WrittenNumerics>()
        .map(|n| *n)
        .unwrap_or_default();
    let plan = crate::scaled_compare::lower_scaled_comparisons(plan, numerics)?;
    Ok(datafusion::prelude::DataFrame::new(state, plan))
}

thread_local! {
    /// Whether [`gqe_plan`] applies F32 on this thread ([`gqe_plan_without_sort_sums`]).
    static SORT_SUMS: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// [`gqe_plan`] without F32 ([`lower_sort_sums`]): the base outcome, plan or refusal, that the F32
/// tests compare every shape outside its trigger with (Codex review-gcf-f32 r1).
#[doc(hidden)]
pub fn gqe_plan_without_sort_sums(df: datafusion::prelude::DataFrame) -> Result<LogicalPlan> {
    SORT_SUMS.with(|on| on.set(false));
    let plan = gqe_plan(df);
    SORT_SUMS.with(|on| on.set(true));
    plan
}

/// One planning of [`gqe_plan`].
#[derive(Clone, Copy)]
enum Attempt<'a> {
    /// F16: with the deferral of computed DECIMAL grouping keys.
    Decimal(&'a crate::decimal::Deferral),
    /// F22a: with the exact DOUBLE ranking keys.
    Rank(&'a crate::rank::Mode),
    /// As before F16 and F22a; F32 ([`lower_sort_sums`]) on its own trigger.
    Base,
}

impl Attempt<'_> {
    /// Whether the attempt planned the base's plan: the base planning, or the F16 attempt in which
    /// no rule deferred a key (its plan is the base's, [`lower_decimal_keys`]). F32 starts from it
    /// (unless [`gqe_plan_without_sort_sums`] turned F32 off).
    /// F35 r4: whether the attempt lowered the plan (F22a, or F16 with a deferred key): a failed
    /// check of its plan is a failed lowering (`crate::semi_anti::refuse_after_semi_anti`).
    fn lowered(&self) -> bool {
        match self {
            Attempt::Base => false,
            Attempt::Decimal(deferral) => deferral.happened(),
            Attempt::Rank(_) => true,
        }
    }

    fn is_base(&self) -> bool {
        match self {
            Attempt::Base => SORT_SUMS.with(|on| on.get()),
            Attempt::Decimal(deferral) => !deferral.happened() && SORT_SUMS.with(|on| on.get()),
            Attempt::Rank(_) => false,
        }
    }
}

/// `df` with its own copy of the session's alias generator (`__common_expr_<n>`, ...) at the same
/// next number: the F16 attempt names its expressions as the base planning does, and a fallback
/// planning continues from the original numbers, as without F16.
fn with_alias_copy(df: datafusion::prelude::DataFrame) -> datafusion::prelude::DataFrame {
    let (mut state, plan) = df.into_parts();
    // `AliasGenerator` exposes its next number only through `Debug` ("... next_id: <n> }").
    let text = format!("{:?}", state.execution_props().alias_generator);
    let next: usize = text
        .rsplit("next_id: ")
        .next()
        .and_then(|rest| rest.trim_end_matches(|c: char| !c.is_ascii_digit()).parse().ok())
        .unwrap_or(1);
    let copy = datafusion::common::alias::AliasGenerator::new();
    for _ in 1..next {
        copy.next("");
    }
    state.execution_props_mut().alias_generator = std::sync::Arc::new(copy);
    datafusion::prelude::DataFrame::new(state, plan)
}

/// The statement's written casts for F33's day counts ([`crate::date_days::WrittenCounts`]; a
/// plan not from [`plan_statement`] counts as writing a BIGINT cast).
fn written_counts(state: &datafusion::execution::SessionState) -> crate::date_days::WrittenCounts {
    state
        .config()
        .get_extension::<crate::date_days::WrittenCounts>()
        .map(|w| *w)
        .unwrap_or_default()
}

/// [`gqe_plan`] once: the F16 or F22a attempt (None if it declines), or the base planning.
fn plan_for_gqe(
    df: datafusion::prelude::DataFrame,
    attempt: Attempt,
) -> Result<Option<LogicalPlan>> {
    // F35 r2: the lineage tracers follow semi/anti joins only in a query with sound ones.
    let _sources = crate::semi_anti::SoundSources::enter(df.logical_plan());
    if !crate::guard::any_active() {
        let written = df.logical_plan().clone();
        let (state, _) = df.clone().into_parts();
        let query = match &written {
            LogicalPlan::Explain(explain) => explain.plan.as_ref().clone(),
            query => query.clone(),
        };
        // The analyzer's own reasons come first; G-CF refuses before DataFusion folds.
        let coerced =
            state
                .analyzer()
                .execute_and_check(query, state.config_options(), |_, _| {})?;
        crate::folding::check(&coerced, written_counts(&state))?;
        // Spatial S1: the arguments of the spatial functions, before DataFusion folds.
        crate::spatial::check_coerced(&coerced)?;
        let optimized = df.into_optimized_plan()?;
        crate::grouping_sets::check_expanded_plan(&written, &optimized)?;
        crate::recursive::check_pruned_distinct(&coerced, &optimized)?;
        // F33: DATE ± INTEGER days as gqe_date_add_days (crate::date_days).
        let optimized = crate::date_days::lower_date_days(optimized)?;
        let plan = crate::timestamps::lower_timestamps(optimized)?;
        // F21a: regexp_replace of the closed grammar for GQE (crate::regexp).
        let plan = crate::regexp::lower_regexp_replace(plan)?;
        // Spatial S1: the point functions over L3 strings for GQE (crate::spatial).
        let plan = crate::spatial::lower_spatial(plan)?;
        // F27 (SNB bi-15): least and greatest as CASEs (crate::least_greatest).
        let plan = crate::least_greatest::lower_least_greatest(plan)?;
        // build-095 (SNB bi-15): semi and anti joins over one input of an INNER join filter that
        // input (crate::semi_pushdown).
        let plan = crate::semi_pushdown::push_semi_joins(plan)?;
        // F27 (SNB bi-15): computed keys of outer, semi and anti joins as columns (crate::join_keys).
        let plan = crate::join_keys::lower_join_keys(plan)?;
        // F25a: the LeftMark joins, with the IN subqueries checked on the analyzed plan.
        let plan = crate::left_mark::lower_left_marks(plan, || Ok(coerced.clone()))?;
        let plan = match attempt {
            Attempt::Decimal(deferral) => {
                match lower_decimal_keys(plan, &state, &written, None, deferral)? {
                    Some(plan) => plan,
                    None => return Ok(None),
                }
            }
            Attempt::Rank(mode) => {
                match lower_ranks(plan, mode, || Ok(coerced.clone()))? {
                    Some(plan) => plan,
                    None => return Ok(None),
                }
            }
            Attempt::Base => plan,
        };
        check_lowered(&plan, &written, attempt)?;
        // Spatial T: the INTERVAL outputs as DuckDB's client receives them (crate::intervals).
        // F27e review: computed DOUBLE keys of outer, semi and anti joins, after every other check.
        crate::join_keys::refuse_inexact_keys(&plan)?;
        return finish(plan, &written, attempt).and_then(crate::intervals::finish).map(Some);
    }
    let (state, written) = df.into_parts();
    // An EXPLAIN plans its input inside `optimize`; its policies are decided on that input.
    let query = match &written {
        LogicalPlan::Explain(explain) => explain.plan.as_ref().clone(),
        _ => written.clone(),
    };
    let coerced =
        state
            .analyzer()
            .execute_and_check(query.clone(), state.config_options(), |_, _| {})?;
    // G-CF: before DataFusion folds (crate::folding).
    crate::folding::check(&coerced, written_counts(&state))?;
    // Spatial S1: the arguments of the spatial functions, before DataFusion folds.
    crate::spatial::check_coerced(&coerced)?;
    let intervals = state
        .config()
        .get_extension::<crate::guard::WrittenIntervals>()
        .map(|i| *i)
        .unwrap_or_default();
    let decisions = crate::guard::decide(&query, &coerced, intervals);
    let plan = match written {
        LogicalPlan::Explain(_) => state.optimize(&written)?,
        _ => state.optimizer().optimize(coerced.clone(), &state, |_, _| {})?,
    };
    crate::grouping_sets::check_expanded_plan(&query, &plan)?;
    crate::recursive::check_pruned_distinct(&coerced, &plan)?;
    // The shapes that GQE receives: after the lowering, which removes casts of timestamps (Codex
    // framework r2 #1).
    // F33: DATE ± INTEGER days as gqe_date_add_days (crate::date_days).
    let plan = crate::date_days::lower_date_days(plan)?;
    let plan = crate::timestamps::lower_timestamps(plan)?;
    // F21a: regexp_replace of the closed grammar for GQE (crate::regexp).
    let plan = crate::regexp::lower_regexp_replace(plan)?;
    // Spatial S1: the point functions over L3 strings for GQE (crate::spatial).
    let plan = crate::spatial::lower_spatial(plan)?;
    // F27 (SNB bi-15): least and greatest as CASEs (crate::least_greatest).
    let plan = crate::least_greatest::lower_least_greatest(plan)?;
    // build-095 (SNB bi-15): semi and anti joins over one input of an INNER join filter that
    // input (crate::semi_pushdown).
    let plan = crate::semi_pushdown::push_semi_joins(plan)?;
    // F27 (SNB bi-15): computed keys of outer, semi and anti joins as columns (crate::join_keys).
    let plan = crate::join_keys::lower_join_keys(plan)?;
    // F25a: the LeftMark joins, with the IN subqueries checked on the analyzed plan.
    let plan = crate::left_mark::lower_left_marks(plan, || Ok(coerced.clone()))?;
    crate::guard::check_shapes(&plan, &decisions)?;
    let plan = match attempt {
        Attempt::Decimal(deferral) => {
            match lower_decimal_keys(plan, &state, &query, Some(coerced), deferral)? {
                Some(plan) => plan,
                None => return Ok(None),
            }
        }
        Attempt::Rank(mode) => match lower_ranks(plan, mode, || Ok(coerced.clone()))? {
            Some(plan) => plan,
            None => return Ok(None),
        },
        Attempt::Base => plan,
    };
    // F43c: the run-time checks of the admitted uses of STDDEV results (crate::stddev_checks).
    let plan = match decisions.stddev_checks() {
        true => crate::stddev_checks::lower(plan)?,
        false => plan,
    };
    check_lowered(&plan, &query, attempt)?;
    // Spatial T: the INTERVAL outputs as DuckDB's client receives them (crate::intervals).
    // F27e review: computed DOUBLE keys of outer, semi and anti joins, after every other check.
    crate::join_keys::refuse_inexact_keys(&plan)?;
    finish(plan, &query, attempt).and_then(crate::intervals::finish).map(Some)
}

/// The final checks of one planning's `plan`; F35 r4: their failure after a lowering that passed
/// a semi or anti join is a loud refusal (`crate::semi_anti::refuse_after_semi_anti`).
fn check_lowered(plan: &LogicalPlan, written: &LogicalPlan, attempt: Attempt) -> Result<()> {
    let checked = check_plan(plan, Pass::Optimized)
        .and_then(|()| crate::semi_anti::check_sources(written, plan));
    match checked {
        Err(e) if attempt.lowered() => {
            Err(crate::semi_anti::refuse_after_semi_anti(&e).unwrap_or(e))
        }
        other => other,
    }
}

/// The end of one planning: on the base's plan, F34 ([`lower_running_sums`]) or else F32
/// ([`lower_sort_sums`]); with the RunningWindow policy active, a running window of a DOUBLE or
/// DECIMAL value that remains is refused (it also declines the F16 and F22a attempts).
fn finish(plan: LogicalPlan, written: &LogicalPlan, attempt: Attempt) -> Result<LogicalPlan> {
    let base_plan = match attempt {
        Attempt::Base => true,
        Attempt::Decimal(deferral) => !deferral.happened(),
        Attempt::Rank(_) => false,
    };
    if base_plan && let Some(lowered) = lower_running_sums(&plan, written)? {
        return Ok(lowered);
    }
    if crate::guard::running_windows_active()
        && let Some(why) = crate::rank::inexact_running(&plan)
    {
        return plan_err!("{}: {why}", crate::guard::RUNNING_WINDOW_SHAPE);
    }
    Ok(match attempt.is_base() {
        true => lower_sort_sums(plan, written)?,
        false => plan,
    })
}

/// F34 ([`crate::rank::lower_running_sums`]): the base `plan` with its running windows of exact
/// DECIMAL sums over their K, if it and the `written` plan have the trigger's plan shape and the
/// lowered plan passes the same checks; otherwise None.
fn lower_running_sums(plan: &LogicalPlan, written: &LogicalPlan) -> Result<Option<LogicalPlan>> {
    if !crate::rank::written_running_sums(written) || !crate::rank::has_running_sums(plan) {
        return Ok(None);
    }
    let lowered = crate::rank::lower_running_sums(plan.clone()).and_then(|lowered| {
        check_plan(&lowered, Pass::Optimized)?;
        crate::semi_anti::check_sources(written, &lowered)?;
        Ok(lowered)
    });
    match lowered {
        Ok(lowered) => Ok(Some(lowered)),
        // F35 r4: loud after a semi/anti traversal; otherwise the base plan, as before.
        Err(e) => match crate::semi_anti::refuse_after_semi_anti(&e) {
            Some(refusal) => Err(refusal),
            None => Ok(None),
        },
    }
}

/// F32 ([`crate::rank::lower_sort_sums`]): the base `plan`, checked, with the sums of its final
/// sort exact if it has the trigger's plan shape and the lowered plan passes the same checks;
/// otherwise the base `plan` itself, byte for byte. The base plan is planned without F16 and
/// F22a, so the lowering starts from the plan that the base would send.
fn lower_sort_sums(plan: LogicalPlan, written: &LogicalPlan) -> Result<LogicalPlan> {
    // The trigger holds on the written plan too (written defaults and casts).
    if !crate::rank::written_sort_sums(written) || !crate::rank::has_sort_sums(&plan) {
        return Ok(plan);
    }
    let lowered = crate::rank::lower_sort_sums(plan.clone()).and_then(|lowered| {
        check_plan(&lowered, Pass::Optimized)?;
        crate::semi_anti::check_sources(written, &lowered)?;
        Ok(lowered)
    });
    match lowered {
        Ok(lowered) => Ok(lowered),
        // F35 r3/r4 (Codex review-f34r3-f35-r2, review-f35-r3): every failure of a lowering that
        // passed a semi or anti join is refused loudly; the base's FLOAT64 sums would sort other
        // rows than DuckDB's (before F35 this lowering stopped at the join). Otherwise the base
        // plan, as before F35.
        Err(e) => match crate::semi_anti::refuse_after_semi_anti(&e) {
            Some(refusal) => Err(refusal),
            None => Ok(plan),
        },
    }
}

/// F22a ([`crate::rank`]): if the guard admitted or a planning rule deferred a key, the optimized
/// `plan` is lowered (None if the lowering fails: the base planning follows), and the `coerced`
/// plan must not divide two integers ([`crate::rank::check_integer_divisions`], None otherwise).
/// Otherwise F22a declines.
fn lower_ranks(
    plan: LogicalPlan,
    mode: &crate::rank::Mode,
    coerced: impl FnOnce() -> Result<LogicalPlan>,
) -> Result<Option<LogicalPlan>> {
    if !mode.happened() {
        return Ok(None);
    }
    // F35 r4: a failure after a semi/anti traversal is a loud refusal, otherwise F22a declines.
    let failed = |e: datafusion::error::DataFusionError| {
        match crate::semi_anti::refuse_after_semi_anti(&e) {
            Some(refusal) => Err(refusal),
            None => Ok(None),
        }
    };
    match crate::rank::has_rank_keys(&plan) {
        Ok(true) => {}
        Ok(false) => return Ok(None),
        Err(e) => return failed(e),
    }
    let lowered = match crate::rank::lower_ranks(plan) {
        Ok(lowered) => lowered,
        Err(e) => return failed(e),
    };
    // Codex F31 r2: no division of two integers as written (the optimizer folds it as DataFusion
    // divides, not as DuckDB).
    match coerced().and_then(|coerced| crate::rank::check_integer_divisions(&coerced)) {
        Ok(()) => Ok(Some(lowered)),
        Err(e) => failed(e),
    }
}

/// F16 ([`crate::decimal`]): if a planning rule deferred a key, the statement must pass
/// [`crate::decimal::gate`] on its written literals (the session extension that
/// [`plan_statement`] attached) and its coerced plan (`coerced`, or `query` analyzed again), and
/// the optimized `plan` is lowered. None: F16 declines (the base planning follows).
fn lower_decimal_keys(
    plan: LogicalPlan,
    state: &datafusion::execution::SessionState,
    query: &LogicalPlan,
    coerced: Option<LogicalPlan>,
    deferral: &crate::decimal::Deferral,
) -> Result<Option<LogicalPlan>> {
    // F36: G-CF let query_81's DOUBLE-to-INT casts through in this attempt only; each must be
    // lowered to its exact key over a proven checked SUM, or the base planning refuses it. Any
    // rounding cast that survives is found by its type (Codex F36 r1: after common subexpression
    // elimination the cast reads a DOUBLE column). F36 r3 (Codex F36 r2 minor B): before the
    // optimizer, each rounding cast must be such a key (one that the optimizer folds is not seen
    // after it), and the key is not cast to BIGINT as written.
    let segments = crate::folding::has_rounding_cast;
    let analyzed = |coerced: Option<LogicalPlan>| -> Result<LogicalPlan> {
        match coerced {
            Some(coerced) => Ok(coerced),
            None => {
                let query = match query {
                    LogicalPlan::Explain(explain) => explain.plan.as_ref().clone(),
                    query => query.clone(),
                };
                state
                    .analyzer()
                    .execute_and_check(query, state.config_options(), |_, _| {})
            }
        }
    };
    if !deferral.happened() {
        // No rule deferred a key: the plan is the base's, and no key is lowered.
        if segments(&plan) || segments(&analyzed(coerced)?) {
            return Ok(None);
        }
        return Ok(Some(plan));
    }
    let numerics = state
        .config()
        .get_extension::<crate::decimal::WrittenNumerics>()
        .map(|n| *n)
        .unwrap_or_default();
    if !numerics.exact {
        return Ok(None);
    }
    let coerced = analyzed(coerced)?;
    if crate::folding::rounding_cast_beyond(&coerced, crate::decimal::proven_segment)
        || crate::decimal::widens_segment(match query {
            LogicalPlan::Explain(explain) => explain.plan.as_ref(),
            query => query,
        })
    {
        return Ok(None);
    }
    if !crate::decimal::gate(numerics, &coerced) {
        return Ok(None);
    }
    // F35 r4: a failure after a semi/anti traversal is a loud refusal, otherwise F16 declines.
    // F36: a lowered plan that keeps a DOUBLE-to-INT cast of query_81's shape declines (the base
    // refuses the cast, G-CF).
    match crate::decimal::lower_decimal_keys(plan) {
        Ok(lowered) => Ok((!segments(&lowered)).then_some(lowered)),
        Err(e) => match crate::semi_anti::refuse_after_semi_anti(&e) {
            Some(refusal) => Err(refusal),
            None => Ok(None),
        },
    }
}

/// The encoded Substrait plan of `sql`: `datafusion_substrait::serializer::serialize_bytes`, with
/// the statement parsed, checked and planned by [`plan_sql`].
pub async fn sql_to_substrait_bytes(
    ctx: &datafusion::prelude::SessionContext,
    sql: &str,
) -> Result<Vec<u8>> {
    use prost::Message;
    let plan = gqe_plan(plan_sql(ctx, sql).await?)?;
    let proto = datafusion_substrait::logical_plan::producer::to_substrait_plan(&plan, &ctx.state())?;
    Ok(proto.encode_to_vec())
}

/// Rejects a non-integer numeric literal of `sql` with more significant digits than FLOAT64 holds,
/// and a zoned time type (see [`check_statement_literals`]). `sql` is parsed by [`parse_sql`] with
/// the default session options; a text that does not parse is an error.
///
/// DataFusion reads such a literal as a DOUBLE before any plan exists (`0.25000000000000001` is
/// 0.25, `9007199254740993.0` is 9007199254740992), while DuckDB reads it as an exact DECIMAL. The
/// plan cannot show the difference, so every client that plans SQL for GQE must check the
/// statements that it plans: [`plan_statement`] and [`plan_sql`] do. Integer literals are exact
/// (BIGINT or UBIGINT) and pass.
pub fn check_sql_literals(sql: &str) -> Result<()> {
    let options = datafusion::common::config::ConfigOptions::default();
    check_statement_literals(&parse_sql(&options, sql)?)
}

/// [`check_sql_literals`] of parsed statements. It also rejects a zoned time type (`TIMESTAMP WITH
/// TIME ZONE`, `TIMESTAMPTZ`, `TIMETZ`) and `AT TIME ZONE`: DataFusion's default session has no
/// time zone, so it plans `CAST(d AS TIMESTAMP WITH TIME ZONE)` exactly as the naive
/// `CAST(d AS TIMESTAMP)`, while DuckDB 1.5.6 returns a zoned value that differs in a session zone
/// other than UTC. The plan cannot show the difference either.
pub fn check_statement_literals(
    statements: &[datafusion::sql::sqlparser::ast::Statement],
) -> Result<()> {
    check_statement_text(statements, false)
}

/// The interval checks of the SQL text, for a statement whose plan reads a loader rule L2
/// timestamp column ([`plan_statement`]): an interval must be INTERVAL '<n> <unit>' or
/// INTERVAL '<n>' <unit> with an integer n and a unit from microseconds to days, which DataFusion
/// and DuckDB read alike, and which the lowering turns into microseconds. Other plans keep
/// DataFusion's interval semantics, as before F2 (KNOWN-GQE-LIMITS).
pub fn check_statement_intervals(
    statements: &[datafusion::sql::sqlparser::ast::Statement],
) -> Result<()> {
    check_statement_text(statements, true)
}

/// [`check_statement_literals`] (`intervals` false) or [`check_statement_intervals`] (true).
fn check_statement_text(
    statements: &[datafusion::sql::sqlparser::ast::Statement],
    intervals: bool,
) -> Result<()> {
    use datafusion::sql::sqlparser::ast::{
        CastFormat, Expr as SqlExpr, Value, visit_expressions,
    };
    use std::ops::ControlFlow;
    enum Rejected {
        Literal(String),
        Zoned(String),
        Interval(String),
        Nanoseconds(String),
    }
    let found = statements.iter().try_for_each(|statement| {
        visit_expressions(statement, |expr| {
            match expr {
                SqlExpr::Interval(interval) if intervals => {
                    if !is_exact_sql_interval(interval) {
                        return ControlFlow::Break(Rejected::Interval(expr.to_string()));
                    }
                }
                // A string cast to an interval ('15 hour'::INTERVAL) reads like INTERVAL.
                SqlExpr::Cast { data_type, expr: inner, .. } if intervals => {
                    if data_type.to_string().to_ascii_uppercase().starts_with("INTERVAL")
                        && !sql_string(inner)
                            .is_some_and(|text| interval_text_micros(text, true).is_some())
                    {
                        return ControlFlow::Break(Rejected::Interval(expr.to_string()));
                    }
                }
                SqlExpr::Function(function)
                    if intervals && function.name.to_string().eq_ignore_ascii_case("time_bucket") =>
                {
                    use datafusion::sql::sqlparser::ast::{FunctionArg, FunctionArgExpr, FunctionArguments};
                    if let FunctionArguments::List(list) = &function.args {
                        if let Some(FunctionArg::Unnamed(FunctionArgExpr::Expr(width))) = list.args.first() {
                            if let Some(text) = sql_string(width) {
                                if interval_text_micros(text, false).is_none() {
                                    return ControlFlow::Break(Rejected::Interval(width.to_string()));
                                }
                            }
                        }
                    }
                }
                _ if intervals => {}
                SqlExpr::Value(value) => {
                    if let Value::Number(text, _) = &value.value {
                        let integer = text.parse::<i64>().is_ok() || text.parse::<u64>().is_ok();
                        if !integer && !is_exact_sql_number(text) {
                            return ControlFlow::Break(Rejected::Literal(text.clone()));
                        }
                    }
                }
                SqlExpr::Cast { data_type, format, .. } => {
                    // An explicit conversion to nanoseconds: DuckDB fails for values outside
                    // 1677-2262, while GQE stores (and the lowering compares) microseconds.
                    if is_nanosecond_sql_type(data_type) {
                        return ControlFlow::Break(Rejected::Nanoseconds(expr.to_string()));
                    }
                    if is_zoned_sql_type(data_type) {
                        return ControlFlow::Break(Rejected::Zoned(data_type.to_string()));
                    }
                    if let Some(CastFormat::ValueAtTimeZone(..)) = format {
                        return ControlFlow::Break(Rejected::Zoned("AT TIME ZONE".to_string()));
                    }
                }
                SqlExpr::TypedString(typed) if is_zoned_sql_type(&typed.data_type) => {
                    return ControlFlow::Break(Rejected::Zoned(typed.data_type.to_string()));
                }
                // TIMESTAMP(9) '2016-11-02': a typed literal converts like a CAST.
                SqlExpr::TypedString(typed) if is_nanosecond_sql_type(&typed.data_type) => {
                    return ControlFlow::Break(Rejected::Nanoseconds(expr.to_string()));
                }
                SqlExpr::AtTimeZone { .. } => {
                    return ControlFlow::Break(Rejected::Zoned("AT TIME ZONE".to_string()));
                }
                _ => {}
            }
            ControlFlow::Continue(())
        })
    });
    match found {
        ControlFlow::Break(Rejected::Literal(text)) => plan_err!(
            "GQE does not support the numeric literal {text}: DataFusion reads it as a DOUBLE, \
             which holds it exactly only below 2^53 and with at most {FLOAT64_EXACT_DIGITS} \
             significant digits"
        ),
        ControlFlow::Break(Rejected::Zoned(what)) => plan_err!(
            "GQE does not support {what}: time zones are not supported, and DataFusion would plan \
             a zoned timestamp as a timestamp without time zone"
        ),
        ControlFlow::Break(Rejected::Nanoseconds(text)) => plan_err!(
            "GQE does not convert to nanoseconds ({text}): DuckDB fails for values outside \
             1677-2262, while GQE holds microseconds"
        ),
        ControlFlow::Break(Rejected::Interval(text)) => plan_err!(
            "GQE does not support the interval {text}: it accepts only INTERVAL '<n> <unit>' and \
             INTERVAL '<n>' <unit> with an integer n and a unit from microseconds to days (to hours \
             for a time_bucket width), which DataFusion and DuckDB read alike"
        ),
        ControlFlow::Continue(()) => Ok(()),
    }
}

/// The text of a single-quoted SQL string literal.
fn sql_string(expr: &datafusion::sql::sqlparser::ast::Expr) -> Option<&str> {
    use datafusion::sql::sqlparser::ast::{Expr as SqlExpr, Value};
    match expr {
        SqlExpr::Value(v) => match &v.value {
            Value::SingleQuotedString(text) => Some(text.as_str()),
            _ => None,
        },
        _ => None,
    }
}

/// The microseconds of an interval unit name, from microseconds to days (to hours if not
/// `days`).
fn interval_unit_micros(unit: &str, days: bool) -> Option<i64> {
    let micros = match unit.to_ascii_lowercase().as_str() {
        "microsecond" | "microseconds" => 1,
        "millisecond" | "milliseconds" => 1_000,
        "second" | "seconds" => 1_000_000,
        "minute" | "minutes" => 60_000_000,
        "hour" | "hours" => 3_600_000_000,
        "day" | "days" if days => 86_400_000_000,
        _ => return None,
    };
    Some(micros)
}

/// The microseconds of an interval text `'<n> <unit>'`: digits only (no sign, fraction or
/// exponent), one space, one unit from microseconds to days (to hours if not `days`). DuckDB
/// 1.5.6 and DataFusion read other texts differently (`'1.5 hours'`, `'+1 hour'`), or not alike.
pub fn interval_text_micros(text: &str, days: bool) -> Option<i64> {
    let (count, unit) = text.split_once(' ')?;
    interval_count_micros(count, unit, days, false)
}

/// The microseconds of `count` `unit`s, where `count` is digits only. The value must fit the
/// nanoseconds of DataFusion's interval (and so DuckDB's microseconds and 32-bit days). An
/// unquoted count (`INTERVAL 15 SECOND`) must also be a 32-bit integer, which is all that
/// DuckDB 1.5.6's parser accepts (`INTERVAL 2147483648 MICROSECOND` is a syntax error).
fn interval_count_micros(count: &str, unit: &str, days: bool, unquoted: bool) -> Option<i64> {
    if count.is_empty() || !count.bytes().all(|c| c.is_ascii_digit()) || count.len() > 12 {
        return None;
    }
    let count = count.parse::<i64>().ok()?;
    if unquoted && count > i64::from(i32::MAX) {
        return None;
    }
    let micros = count.checked_mul(interval_unit_micros(unit, days)?)?;
    micros.checked_mul(1000)?;
    Some(micros)
}

/// Whether a SQL `INTERVAL` is `'<n> <unit>'` ([`interval_text_micros`]), `'<n>' <unit>` or
/// `<n> <unit>` with digits only, without precisions or a second field.
fn is_exact_sql_interval(interval: &datafusion::sql::sqlparser::ast::Interval) -> bool {
    use datafusion::sql::sqlparser::ast::{Expr as SqlExpr, Value};
    if interval.leading_precision.is_some()
        || interval.last_field.is_some()
        || interval.fractional_seconds_precision.is_some()
    {
        return false;
    }
    let (text, unquoted) = match &*interval.value {
        SqlExpr::Value(v) => match &v.value {
            Value::SingleQuotedString(text) => (text.as_str(), false),
            // INTERVAL 15 SECOND: an unquoted integer with a unit.
            Value::Number(n, false) if interval.leading_field.is_some() => (n.as_str(), true),
            _ => return false,
        },
        _ => return false,
    };
    match &interval.leading_field {
        None => interval_text_micros(text, true).is_some(),
        Some(field) => interval_count_micros(text, &field.to_string(), true, unquoted).is_some(),
    }
}

/// Whether a SQL type is a timestamp with more than microsecond precision (`TIMESTAMP(9)`,
/// `TIMESTAMP_NS`, `DATETIME(9)`).
fn is_nanosecond_sql_type(data_type: &datafusion::sql::sqlparser::ast::DataType) -> bool {
    let text = data_type.to_string().to_ascii_uppercase();
    if text.contains("TIMESTAMP_NS") {
        return true;
    }
    ["TIMESTAMP(", "DATETIME(", "TIMESTAMPTZ("].iter().any(|prefix| {
        text.strip_prefix(prefix)
            .and_then(|rest| rest.split(')').next())
            .and_then(|p| p.trim().parse::<u32>().ok())
            .is_some_and(|p| p > 6)
    })
}

/// Whether a SQL type is, or contains, a time or timestamp with time zone.
fn is_zoned_sql_type(data_type: &datafusion::sql::sqlparser::ast::DataType) -> bool {
    // The display covers the element types of arrays and structs as well:
    // `TIMESTAMP WITH TIME ZONE`, `TIMESTAMPTZ`, `TIME WITH TIME ZONE` and `TIMETZ`.
    let text = data_type.to_string().to_ascii_uppercase();
    text.contains("WITH TIME ZONE") || text.contains("TIMESTAMPTZ") || text.contains("TIMETZ")
}

/// Whether a non-integer SQL number `text` reads as a FLOAT64 that is exactly that decimal in
/// GQE: its magnitude is below 2^53, it has at most 15 significant digits, and the FLOAT64 value
/// prints back (shortest round trip) as the same decimal.
fn is_exact_sql_number(text: &str) -> bool {
    let Ok(value) = text.parse::<f64>() else {
        return false;
    };
    is_exact_value_text(text)
        && has_bounded_written_scale(text)
        && written_digits(text).is_some_and(|n| n <= FLOAT64_EXACT_DIGITS)
        && normalized_decimal(text).is_some()
        && normalized_decimal(text) == normalized_decimal(&format!("{value:e}"))
}

/// Whether the last written digit of a numeric text, trailing zeros included, is at least 10^-15
/// (see [`has_bounded_exponent`]): DuckDB 1.5.6 reads `0.00000000000000300000000` as a DECIMAL of
/// scale 23, whose DOUBLE is not 3e-15 (`CAST(0.00000000000000300000000 AS DOUBLE) / 3e-15` is
/// 1.0000000000000002), while DataFusion reads the DOUBLE 3e-15.
fn has_bounded_written_scale(text: &str) -> bool {
    let unsigned = text.strip_prefix(['-', '+']).unwrap_or(text);
    let (mantissa, exponent) = match unsigned.split_once(['e', 'E']) {
        Some((m, e)) => match e.parse::<i64>() {
            Ok(e) => (m, e),
            Err(_) => return false,
        },
        None => (unsigned, 0),
    };
    let frac = mantissa.split_once('.').map_or("", |(_, f)| f);
    exponent - frac.len() as i64 >= -(FLOAT64_EXACT_DIGITS as i64)
}

/// The digits of a numeric text from its first non-zero digit to its last written digit,
/// trailing zeros included: DuckDB 1.5.6 reads `0.100000000000000000000000` as a DECIMAL of
/// scale 24, which converts to the DOUBLE 0.09999999999999999, not 0.1.
fn written_digits(text: &str) -> Option<i16> {
    let unsigned = text.strip_prefix(['-', '+']).unwrap_or(text);
    let mantissa = unsigned.split(['e', 'E']).next()?;
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    if digits.is_empty() || !digits.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    Some(digits.trim_start_matches('0').len() as i16)
}

/// The significant digits and the exponent of the last one of a numeric text (an optional sign,
/// digits with an optional point, an optional exponent), with zero as `("", 0)`.
fn normalized_decimal(text: &str) -> Option<(bool, String, i64)> {
    let (negative, unsigned) = match text.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, text.strip_prefix('+').unwrap_or(text)),
    };
    let (mantissa, exponent) = match unsigned.split_once(['e', 'E']) {
        Some((m, e)) => (m, e.parse::<i64>().ok()?),
        None => (unsigned, 0),
    };
    let (int, frac) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    if (int.is_empty() && frac.is_empty())
        || !int.chars().chain(frac.chars()).all(|c| c.is_ascii_digit())
    {
        return None;
    }
    let digits = format!("{int}{frac}");
    let digits = digits.trim_start_matches('0');
    let trimmed = digits.trim_end_matches('0');
    if trimmed.is_empty() {
        return Some((false, String::new(), 0));
    }
    let exponent = exponent - frac.len() as i64 + (digits.len() - trimmed.len()) as i64;
    Some((negative, trimmed.to_string(), exponent))
}

/// The significant digits of a numeric text (digits, an optional point and an optional exponent),
/// or `None` for another text.
fn significant_digits(text: &str) -> Option<i16> {
    let unsigned = text.strip_prefix(['-', '+']).unwrap_or(text);
    let mantissa = unsigned.split(['e', 'E']).next()?;
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    if digits.is_empty() || !digits.chars().all(|c| c.is_ascii_digit()) {
        return None;
    }
    Some(digits.trim_start_matches('0').trim_end_matches('0').len() as i16)
}

/// Aggregates whose result does not depend on the order of their input, even in floating point.
const ORDER_INSENSITIVE: [&str; 3] = ["min", "max", "count"];

/// The plan that a check sees.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pass {
    /// Before type coercion: every cast is written in the query.
    Written,
    /// After type coercion and before optimization: casts may be DataFusion's, and each
    /// comparison coercion is still next to its comparison.
    Coerced,
    /// The optimized plan that is serialized. The optimizer can move a comparison coercion away
    /// from its comparison (into the projection of a decorrelated subquery, for example), so its
    /// shape is accepted here: the [`Pass::Written`] check rejected every such cast written in the
    /// query, and the [`Pass::Coerced`] check every coercion outside an accepted comparison.
    Optimized,
}

/// Returns an error for the first expression of `plan` (including subqueries) that GQE would
/// execute with different semantics.
pub fn check_plan(plan: &LogicalPlan, pass: Pass) -> Result<()> {
    check_plan_deferring(plan, pass, false)
}

/// [`check_plan`] in the planning rules ([`RejectUnsupportedModifiers`]): a computed DECIMAL
/// grouping key that F16 recognizes ([`crate::decimal::deferrable_key`]) is left to
/// [`crate::decimal::lower_decimal_keys`], which [`gqe_plan`] calls before its final check without
/// deferral, if it is the only reason to reject the plan; otherwise the first reason without
/// deferral is returned, as before F16.
fn check_plan_in_rule(plan: &LogicalPlan, pass: Pass) -> Result<()> {
    match check_plan_deferring(plan, pass, false) {
        Ok(()) => Ok(()),
        Err(error) if crate::decimal::deferral_enabled() || crate::rank::enabled() => {
            match check_plan_deferring(plan, pass, true) {
                Ok(()) => {
                    match crate::decimal::deferral_enabled() {
                        true => crate::decimal::note_deferral(),
                        false => crate::rank::note(),
                    }
                    Ok(())
                }
                Err(_) => Err(error),
            }
        }
        Err(error) => Err(error),
    }
}

/// [`check_plan`]; with `defer`, the F16 deferral of [`check_plan_in_rule`].
fn check_plan_deferring(plan: &LogicalPlan, pass: Pass, defer: bool) -> Result<()> {
    // F27: the work tables of the plan's recursive queries are traced to their definitions.
    let _scope = crate::recursive::Scope::enter(plan);
    let allowed_casts = if pass == Pass::Coerced {
        let mut allowed = comparison_casts(plan);
        // F43c r2: a checked comparison of a STDDEV-derived value with a DECIMAL literal.
        allowed.extend(crate::stddev_checks::compared_casts(plan));
        allowed
    } else if pass == Pass::Written {
        crate::stddev_checks::checked_casts(plan)
    } else {
        HashSet::new()
    };
    plan.apply_with_subqueries(|node| {
        // Aggregate arguments refer to the input schema.
        let inputs = node.inputs();
        let (schema, input): (&DFSchema, Option<&LogicalPlan>) = match inputs.as_slice() {
            [input] => (input.schema(), Some(*input)),
            _ => (node.schema(), None),
        };
        let context = Context {
            schema,
            input: if pass == Pass::Written { None } else { input },
            pass,
            allowed_casts: &allowed_casts,
        };
        node.apply_expressions(|expr| {
            expr.apply(|e| {
                check_expr(e, &context)?;
                Ok(TreeNodeRecursion::Continue)
            })
        })?;
        // Before type coercion an expression may not have a type yet, so values are traced only in
        // the coerced plan.
        if let (Pass::Coerced | Pass::Optimized, LogicalPlan::Aggregate(aggregate)) = (pass, node) {
            for key in &aggregate.group_expr {
                let keys = match key {
                    Expr::GroupingSet(set) => set.distinct_expr(),
                    key => vec![key],
                };
                for key in keys {
                    let checked = check_physical_domain(key, &aggregate.input, "a grouping key");
                    if checked.is_err()
                        && defer
                        && ((crate::decimal::deferral_enabled()
                            && crate::decimal::deferrable_key(key, &aggregate.input))
                            || (crate::rank::enabled()
                                && crate::rank::deferrable_key(key, &aggregate.input)))
                    {
                        continue;
                    }
                    checked?;
                }
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    if pass == Pass::Written {
        check_constant_grouping(plan)?;
        check_grouping_set_columns(plan)?;
    }
    if pass == Pass::Optimized {
        check_keyless_over_empty(plan)?;
    }
    if pass == Pass::Coerced {
        crate::timestamps::check_coerced_timestamps(plan)?;
        for_each_comparison(plan, |operand, _, schema, traced| {
            check_constant_operand(operand, schema, traced)?;
            check_string_cast_operand(operand, schema)
        })?;
        check_string_case_and_subquery_comparisons(plan)?;
        // After the other checks of the coerced plan, whose reasons come first.
        check_string_casts(plan, pass)?;
    }
    Ok(())
}

/// Rejects a comparison, `BETWEEN` or `IN` operand that is a cast of a non-string value to a
/// string type. DataFusion compares a number (or a timestamp) with a string as strings, so
/// `int_col = '05'` or `bigint_time >= '2016-01-01 …'` compares text, while DuckDB casts the string
/// to the other operand's type.
fn check_string_cast_operand(operand: &Expr, schema: &DFSchema) -> Result<()> {
    // `(SELECT 5) = '05'`: DataFusion casts the subquery's own output to text.
    if let Expr::ScalarSubquery(subquery) = strip_alias(operand) {
        return check_subquery_outputs(&subquery.subquery);
    }
    let (inner, to) = match strip_alias(operand) {
        Expr::Cast(c) => (&c.expr, &c.data_type),
        Expr::TryCast(c) => (&c.expr, &c.data_type),
        _ => return Ok(()),
    };
    if !is_string_type(to) {
        return Ok(());
    }
    // An operand whose type cannot be derived here (an outer reference) is not a known string.
    let from = inner.get_type(schema).ok();
    if from.as_ref().is_some_and(is_string_type) {
        return Ok(());
    }
    let from = from.map_or("a value of unknown type".to_string(), |t| t.to_string());
    plan_err!(
        "GQE does not support comparing {from} with a string: DataFusion would compare \
         CAST({inner} AS {to}) as text, while SQL converts the string to {from}"
    )
}

/// [`check_string_cast_operand`] of the output expressions of a subquery's plan.
fn check_subquery_outputs(plan: &LogicalPlan) -> Result<()> {
    let mut plan = plan;
    while let LogicalPlan::SubqueryAlias(alias) = plan {
        plan = &alias.input;
    }
    if let LogicalPlan::Projection(projection) = plan {
        for item in &projection.expr {
            check_string_cast_operand(item, projection.input.schema())?;
        }
    }
    Ok(())
}

/// [`check_string_cast_operand`] for the comparisons that [`for_each_comparison`] does not visit:
/// the operand and the WHEN values of a simple `CASE x WHEN v`, both sides of
/// `x IN (SELECT y ...)` (DataFusion casts the subquery's column `y`), and join keys.
fn check_string_case_and_subquery_comparisons(plan: &LogicalPlan) -> Result<()> {
    plan.apply_with_subqueries(|node| {
        // Join keys (`JOIN ... USING (id)` between an integer and a string column).
        if let LogicalPlan::Join(join) = node {
            for (left, right) in &join.on {
                check_string_cast_operand(left, join.left.schema())?;
                check_string_cast_operand(right, join.right.schema())?;
            }
        }
        let inputs = node.inputs();
        let schema: &DFSchema = match inputs.as_slice() {
            [input] => input.schema(),
            _ => node.schema(),
        };
        node.apply_expressions(|expr| {
            expr.apply(|e| {
                match e {
                    Expr::Case(case) => {
                        if let Some(operand) = &case.expr {
                            check_string_cast_operand(operand, schema)?;
                            for (when, _) in &case.when_then_expr {
                                check_string_cast_operand(when, schema)?;
                            }
                        }
                    }
                    Expr::InSubquery(in_subquery) => {
                        check_string_cast_operand(&in_subquery.expr, schema)?;
                        check_subquery_outputs(&in_subquery.subquery.subquery)?;
                    }
                    _ => {}
                }
                Ok(TreeNodeRecursion::Continue)
            })
        })
    })?;
    Ok(())
}

/// Whether `t` is a string type (possibly dictionary-encoded).
fn is_string_type(t: &DataType) -> bool {
    match t {
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => true,
        DataType::Dictionary(_, value) => is_string_type(value),
        _ => false,
    }
}

/// Rejects an aggregate whose grouping keys are all constants (`GROUP BY 1 + 1`). DataFusion
/// drops such keys, so an empty input returns one row (`count` 0) where SQL returns none. A
/// numeric `GROUP BY` ordinal is a column by this point.
///
/// With grouping sets, every non-empty set is checked (F12, Codex F12 r1 #1): the expansion
/// ([`crate::grouping_sets`]) makes each set an aggregate of its own, so `GROUPING SETS ((k),
/// ('x'))` would return a row for `('x')` over empty input. The sets are not enumerated: a
/// ROLLUP has a constant-only set if its first key is constant, a CUBE if any key is.
fn check_constant_grouping(plan: &LogicalPlan) -> Result<()> {
    plan.apply_with_subqueries(|node| {
        if let LogicalPlan::Aggregate(a) = node {
            let mut budget = MAX_AVG_TRACE;
            let mut constant = |key: &Expr| is_constant(key, None, &mut budget);
            let constant_set = match a.group_expr.as_slice() {
                [Expr::GroupingSet(GroupingSet::Rollup(keys))] => {
                    keys.first().is_some_and(&mut constant)
                }
                [Expr::GroupingSet(GroupingSet::Cube(keys))] => keys.iter().any(&mut constant),
                [Expr::GroupingSet(GroupingSet::GroupingSets(sets))] => sets
                    .iter()
                    .any(|set| !set.is_empty() && set.iter().all(&mut constant)),
                keys => {
                    let keys: Vec<&Expr> = keys
                        .iter()
                        .flat_map(|g| match g {
                            Expr::GroupingSet(set) => set.distinct_expr(),
                            key => vec![key],
                        })
                        .collect();
                    !keys.is_empty() && keys.into_iter().all(&mut constant)
                }
            };
            if constant_set {
                return plan_err!(
                    "GQE does not support grouping by constants only: DataFusion drops the keys, \
                     so an empty input returns one row where SQL returns none"
                );
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(())
}

/// Refuses a grouping key of an aggregate over grouping sets that is not a bare column on the
/// written plan (F12 r4, Codex F12 r3): no expression, cast, literal or ordinal (an ordinal inside
/// `GROUPING SETS` stays a literal in DataFusion). The expansion pads a key outside a set with a
/// NULL of DataFusion's type, which for a computed key may differ from GQE's type of the key
/// (`k + v`: Int32 here, INT64 in GQE); [`crate::grouping_sets`] checks the optimized plan again.
/// Also refuses a subquery in a measure (Codex F12 r6), which every branch would run again. A
/// single explicit set is not expanded and not restricted.
fn check_grouping_set_columns(plan: &LogicalPlan) -> Result<()> {
    plan.apply_with_subqueries(|node| {
        if let LogicalPlan::Aggregate(a) = node {
            // A single explicit grouping set pads nothing: an ordinary GROUP BY (Codex F12 r4 #2).
            let single = matches!(
                a.group_expr.as_slice(),
                [Expr::GroupingSet(GroupingSet::GroupingSets(sets))] if sets.len() == 1
            );
            if !single && a.group_expr.iter().any(|key| matches!(key, Expr::GroupingSet(_))) {
                let bare = a.group_expr.iter().all(|key| match key {
                    Expr::GroupingSet(set) => {
                        set.distinct_expr().iter().all(|k| matches!(k, Expr::Column(_)))
                    }
                    key => matches!(key, Expr::Column(_)),
                });
                if !bare {
                    return plan_err!(
                        "GQE supports only columns as grouping keys of grouping sets: the \
                         expansion pads a key outside a set with a NULL of the key's type, which \
                         for a computed key may differ from GQE's type"
                    );
                }
                // Each branch would run a subquery in a measure again, and the branches could see
                // different rows (a LIMIT, random(); Codex F12 r6).
                let subquery = a.aggr_expr.iter().any(|measure| {
                    measure
                        .exists(|e| {
                            Ok(matches!(
                                e,
                                Expr::ScalarSubquery(_) | Expr::Exists(_) | Expr::InSubquery(_)
                            ))
                        })
                        .unwrap_or(true)
                });
                if subquery {
                    return plan_err!(
                        "GQE does not support a subquery in an aggregate over grouping sets: the \
                         expansion reads it once per grouping set, and the sets could see \
                         different rows"
                    );
                }
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    // F13 r8 (Codex F12 r7): a HAVING over several grouping sets. DataFusion moves a predicate
    // that is constant per branch below the branch's aggregate, also one that it does not prove
    // false (KNOWN-GQE-LIMITS B-31), so it is refused as a whole.
    plan.apply_with_subqueries(|node| {
        if let LogicalPlan::Filter(filter) = node {
            if let LogicalPlan::Aggregate(a) = filter.input.as_ref() {
                if crate::grouping_sets::expands(a) {
                    return plan_err!(
                        "GQE does not support HAVING over ROLLUP, CUBE or several grouping sets: \
                         DataFusion may move it below the aggregate of a grouping set, where it \
                         can keep a row that SQL filters out"
                    );
                }
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(())
}

/// Refuses an aggregate without keys whose input the optimizer proved empty (Codex F12 r2 B).
/// DataFusion moves a predicate without columns below such an aggregate (a `HAVING k = 2` on
/// `ROLLUP(k)`, where `k` is NULL in the branch of `()`), so the aggregate returns its one row
/// over empty input where SQL filters it out; the empty input is a Substrait virtual table, which
/// GQE does not read either.
fn check_keyless_over_empty(plan: &LogicalPlan) -> Result<()> {
    fn proven_empty(plan: &LogicalPlan) -> bool {
        match plan {
            LogicalPlan::EmptyRelation(empty) => !empty.produce_one_row,
            LogicalPlan::Projection(_)
            | LogicalPlan::Filter(_)
            | LogicalPlan::SubqueryAlias(_)
            | LogicalPlan::Sort(_)
            | LogicalPlan::Limit(_) => plan.inputs().into_iter().all(proven_empty),
            _ => false,
        }
    }
    plan.apply_with_subqueries(|node| {
        if let LogicalPlan::Aggregate(aggregate) = node {
            if aggregate.group_expr.is_empty() && proven_empty(&aggregate.input) {
                return plan_err!(
                    "GQE does not support an aggregate without grouping keys over an input that \
                     the optimizer proved empty: DataFusion may have moved a filter of its \
                     result below it, and GQE does not read the empty input (a virtual table)"
                );
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    Ok(())
}

/// What [`check_expr`] knows about the plan node of an expression.
struct Context<'a> {
    /// The schema that the expression references.
    schema: &'a DFSchema,
    /// The single input of the node, in the coerced plans only.
    input: Option<&'a LogicalPlan>,
    pass: Pass,
    /// The DOUBLE-to-DECIMAL casts that [`comparison_casts`] accepts, in [`Pass::Coerced`].
    allowed_casts: &'a HashSet<*const Expr>,
}

fn check_expr(expr: &Expr, context: &Context) -> Result<()> {
    match expr {
        Expr::AggregateFunction(function) => {
            let name = function.func.name();
            if let Some(input) = context.input {
                if needs_distinct(function) {
                    if let Some(argument) = function.params.args.first() {
                        check_distinct_domain(argument, input)?;
                    }
                }
                if name == "any_value" {
                    for argument in &function.params.args {
                        check_physical_domain(argument, input, "ANY_VALUE")?;
                    }
                }
            }
            if name == "any_value" && !function.params.order_by.is_empty() {
                return plan_err!(
                    "GQE does not support ANY_VALUE with ORDER BY: it executes ANY_VALUE as MIN"
                );
            }
            if !function.params.order_by.is_empty() && !ORDER_INSENSITIVE.contains(&name) {
                return plan_err!(
                    "GQE does not support {name} with ORDER BY: GQE ignores the ordering of \
                     aggregate inputs"
                );
            }
            if function.params.null_treatment == Some(NullTreatment::IgnoreNulls) {
                return plan_err!("GQE does not support {name} with IGNORE NULLS");
            }
            Ok(())
        }
        Expr::WindowFunction(window) => check_window(window),
        Expr::Cast(cast) => {
            check_integer_cast(&cast.expr, &cast.data_type, context)?;
            check_decimal_cast(expr, &cast.expr, &cast.data_type, false, context)
        }
        Expr::TryCast(cast) => {
            check_integer_cast(&cast.expr, &cast.data_type, context)?;
            check_decimal_cast(expr, &cast.expr, &cast.data_type, true, context)
        }
        _ => Ok(()),
    }
}

/// Rejects a cast to DECIMAL that GQE executes differently from SQL. GQE's default decimal mode
/// casts to FLOAT64 without rounding to the scale (`CAST(0.1 AS DECIMAL(4, 0))` stays 0.1) and
/// without checking the precision (`TRY_CAST(10 AS DECIMAL(1, 0))` stays 10, not NULL), and cuDF
/// truncates when it lowers a fixed-point scale, while SQL rounds half away from zero. A cast is
/// accepted if it cannot round:
///
/// - a literal whose value has at most the target's fractional digits;
/// - an integer or DECIMAL type whose every value has at most the target's fractional digits;
/// - a DOUBLE only in the comparison shape of [`comparison_casts`].
///
/// A `TRY_CAST` must also keep every value within the target's precision, because SQL returns
/// NULL for the others. A plain `CAST` of such a value fails in SQL, so the query has no result
/// that GQE could contradict.
fn check_decimal_cast(
    cast: &Expr,
    inner: &Expr,
    to: &DataType,
    try_cast: bool,
    context: &Context,
) -> Result<()> {
    let (precision, scale) = match to {
        DataType::Decimal32(p, s)
        | DataType::Decimal64(p, s)
        | DataType::Decimal128(p, s)
        | DataType::Decimal256(p, s) => (*p as i16, *s as i16),
        _ => return Ok(()),
    };
    let integer_digits = precision - scale;
    let exact = if let Some(text) = literal_text(inner) {
        match text {
            None => true, // NULL
            Some(text) => match decimal_digits(&text) {
                // A value with more significant digits than FLOAT64 holds comes from a longer
                // literal that DataFusion already rounded (see `check_sql_literals`).
                Some((int, frac)) => {
                    frac <= scale.max(0)
                        && (!try_cast || int <= integer_digits)
                        && is_exact_value_text(&text)
                }
                None => false,
            },
        }
    } else {
        // A type that cannot be derived here (for example an outer reference) is checked when
        // the coerced plan is validated.
        let Ok(from) = inner.get_type(context.schema) else {
            return Ok(());
        };
        match &from {
            DataType::Null => true,
            DataType::Float16 | DataType::Float32 | DataType::Float64 => match context.pass {
                // F43c r2: in the written plan only a cast of a checked STDDEV-derived value
                // (`stddev_checks::checked_casts`; a cast that SQL writes stays refused).
                Pass::Written | Pass::Coerced => {
                    context.allowed_casts.contains(&(cast as *const Expr))
                }
                Pass::Optimized => is_comparison_coercion(to),
            },
            DataType::Decimal32(p, s)
            | DataType::Decimal64(p, s)
            | DataType::Decimal128(p, s)
            | DataType::Decimal256(p, s) => {
                let (p, s) = (*p as i16, *s as i16);
                s <= scale && (!try_cast || p - s <= integer_digits)
            }
            t => match integer_type_digits(t) {
                Some(digits) => scale >= 0 && (!try_cast || digits <= integer_digits),
                None => false,
            },
        }
    };
    if exact {
        Ok(())
    } else {
        let from = inner
            .get_type(context.schema)
            .map(|t| t.to_string())
            .unwrap_or_else(|_| inner.to_string());
        plan_err!(
            "GQE does not support a cast from {from} to {to}: GQE neither rounds to the scale of \
             the DECIMAL nor checks its precision"
        )
    }
}

/// [`check_string_target_cast`] of every cast in `plan` (with subqueries).
fn check_string_casts(plan: &LogicalPlan, pass: Pass) -> Result<()> {
    let allowed_casts = HashSet::new();
    plan.apply_with_subqueries(|node| {
        let inputs = node.inputs();
        let schema: &DFSchema = match inputs.as_slice() {
            [input] => input.schema(),
            _ => node.schema(),
        };
        let context = Context { schema, input: None, pass, allowed_casts: &allowed_casts };
        node.apply_expressions(|expr| {
            expr.apply(|e| {
                match e {
                    Expr::Cast(c) => check_string_target_cast(&c.expr, &c.data_type, &context)?,
                    Expr::TryCast(c) => check_string_target_cast(&c.expr, &c.data_type, &context)?,
                    _ => {}
                }
                Ok(TreeNodeRecursion::Continue)
            })
        })
    })?;
    Ok(())
}

/// Rejects a cast to a string of anything but a signed integer or a string (F14), in the coerced
/// plan: there every cast is present, also an implicit one (a UNION of VARCHAR and DOUBLE, a
/// concatenation with a DATE or TIMESTAMP), and no literal is folded yet. GQE casts a signed
/// integer with cuDF's `from_integers`, whose text is DuckDB's, and copies a string; the text of a
/// float, DECIMAL, date, timestamp, boolean or unsigned integer could differ from DuckDB's, and
/// DataFusion would fold a literal with its own text (a timestamp with a 'T' separator).
///
/// It runs after the timestamp checks of the coerced plan (`crate::timestamps`), whose reason a
/// timestamp of the table rules keeps; every other timestamp (a literal, a cast of a string, one
/// that no rule covers) is refused here (Codex F14 r1). A NULL is a string NULL.
fn check_string_target_cast(inner: &Expr, to: &DataType, context: &Context) -> Result<()> {
    if context.pass != Pass::Coerced || !is_string_type(to) {
        return Ok(());
    }
    match inner.get_type(context.schema) {
        Ok(
            DataType::Int8 | DataType::Int16 | DataType::Int32 | DataType::Int64 | DataType::Null,
        ) => Ok(()),
        Ok(from) if is_string_type(&from) => Ok(()),
        from => {
            let from = from.map_or("a value of unknown type".to_string(), |t| t.to_string());
            plan_err!(
                "GQE casts to a string only signed integers and strings, not {from} \
                 (CAST({inner} AS {to})): the text of other types could differ from SQL's"
            )
        }
    }
}

/// Rejects a cast to an integer type of a DECIMAL with a fractional part, or of a literal with a
/// fractional digit. SQL rounds it (DuckDB 1.5.6: `CAST(CAST(1.5 AS DECIMAL(15, 2)) AS BIGINT)` is
/// 2, and `CAST(1.5 AS BIGINT)` too, because 1.5 is a DECIMAL); DataFusion and GQE truncate (1).
fn check_integer_cast(inner: &Expr, to: &DataType, context: &Context) -> Result<()> {
    if integer_type_digits(to).is_none() {
        return Ok(());
    }
    let rounds = match literal_text(inner) {
        Some(Some(text)) if numeric_literal(inner) => {
            decimal_digits(&text).is_none_or(|(_, frac)| frac > 0)
        }
        Some(_) => false,
        None => match inner.get_type(context.schema) {
            Ok(
                DataType::Decimal32(_, s)
                | DataType::Decimal64(_, s)
                | DataType::Decimal128(_, s)
                | DataType::Decimal256(_, s),
            ) => s > 0,
            _ => false,
        },
    };
    if rounds {
        let from = inner
            .get_type(context.schema)
            .map(|t| t.to_string())
            .unwrap_or_else(|_| inner.to_string());
        return plan_err!(
            "GQE does not support a cast from {from} to {to} of a value with a fractional part: \
             SQL rounds it, GQE truncates"
        );
    }
    Ok(())
}

/// The decimal digits of the largest value of an integer type.
fn integer_type_digits(t: &DataType) -> Option<i16> {
    use DataType::*;
    Some(match t {
        Int8 | UInt8 => 3,
        Int16 | UInt16 => 5,
        Int32 | UInt32 => 10,
        Int64 => 19,
        UInt64 => 20,
        _ => return None,
    })
}

/// The exact decimal text of a literal (possibly negated or aliased): `Some(None)` for NULL,
/// `Some(Some(text))` for a value with an exact decimal text, and `None` for an expression that
/// is not such a literal. A floating-point value is written in its shortest round-trip form, the
/// decimal that SQL reads for it.
fn literal_text(expr: &Expr) -> Option<Option<String>> {
    match expr {
        Expr::Alias(alias) => literal_text(&alias.expr),
        Expr::Negative(inner) => literal_text(inner),
        Expr::Literal(value, _) => {
            if value.is_null() {
                return Some(None);
            }
            let text = match value {
                ScalarValue::Float16(Some(v)) if v.is_finite() => format!("{v}"),
                ScalarValue::Float32(Some(v)) if v.is_finite() => format!("{v}"),
                ScalarValue::Float64(Some(v)) if v.is_finite() => format!("{v}"),
                ScalarValue::Int8(Some(v)) => v.to_string(),
                ScalarValue::Int16(Some(v)) => v.to_string(),
                ScalarValue::Int32(Some(v)) => v.to_string(),
                ScalarValue::Int64(Some(v)) => v.to_string(),
                ScalarValue::UInt8(Some(v)) => v.to_string(),
                ScalarValue::UInt16(Some(v)) => v.to_string(),
                ScalarValue::UInt32(Some(v)) => v.to_string(),
                ScalarValue::UInt64(Some(v)) => v.to_string(),
                ScalarValue::Decimal128(Some(v), _, s) => scaled_text(*v, *s),
                ScalarValue::Utf8(Some(v))
                | ScalarValue::Utf8View(Some(v))
                | ScalarValue::LargeUtf8(Some(v)) => v.trim().to_string(),
                // Infinite and NaN values, and other types, have no exact decimal text.
                _ => String::new(),
            };
            Some(Some(text))
        }
        _ => None,
    }
}

/// The decimal text of the unscaled value `value` at `scale`.
fn scaled_text(value: i128, scale: i8) -> String {
    let digits = value.unsigned_abs().to_string();
    if scale <= 0 {
        return format!("{digits}{}", "0".repeat((-scale) as usize));
    }
    let scale = scale as usize;
    let digits = format!("{digits:0>width$}", width = scale + 1);
    let (int, frac) = digits.split_at(digits.len() - scale);
    format!("{int}.{frac}")
}

/// The significant integer and fractional digits of a plain decimal text (an optional sign,
/// digits and an optional point), or `None` for any other text.
fn decimal_digits(text: &str) -> Option<(i16, i16)> {
    let unsigned = text.strip_prefix(['-', '+']).unwrap_or(text);
    let (int, frac) = unsigned.split_once('.').unwrap_or((unsigned, ""));
    if (int.is_empty() && frac.is_empty())
        || !int.chars().chain(frac.chars()).all(|c| c.is_ascii_digit())
    {
        return None;
    }
    let int = int.trim_start_matches('0');
    let frac = frac.trim_end_matches('0');
    Some((int.len() as i16, frac.len() as i16))
}

/// The scale of DataFusion's DOUBLE-to-DECIMAL comparison coercion.
const FLOAT_COMPARISON_SCALE: i8 = 15;

/// The precisions of DataFusion's DOUBLE-to-DECIMAL comparison coercion.
const FLOAT_COMPARISON_PRECISIONS: [u8; 2] = [30, 38];

/// Whether `to` is the target of DataFusion's DOUBLE-to-DECIMAL comparison coercion.
pub(crate) fn is_comparison_coercion(to: &DataType) -> bool {
    matches!(to, DataType::Decimal128(p, s)
        if *s == FLOAT_COMPARISON_SCALE && FLOAT_COMPARISON_PRECISIONS.contains(p))
}

/// Calls `visit(operand, others, schema, traced)` for every operand of every comparison, `BETWEEN`
/// and `IN` list in `plan` (including subqueries), with the operands that it is compared with: a
/// `BETWEEN` expression with both bounds, a bound with the expression, an `IN` expression with
/// every list item, and a list item with the expression. `schema` is the schema that the
/// expressions of the comparison's node reference and `traced` the plan whose output they
/// reference, to trace their columns (a join's expressions reference its own output).
fn for_each_comparison(
    plan: &LogicalPlan,
    mut visit: impl FnMut(&Expr, &[&Expr], &DFSchema, Option<&LogicalPlan>) -> Result<()>,
) -> Result<()> {
    plan.apply_with_subqueries(|node| {
        let inputs = node.inputs();
        let (schema, input): (&DFSchema, Option<&LogicalPlan>) = match inputs.as_slice() {
            [input] => (input.schema(), Some(*input)),
            _ => (node.schema(), None),
        };
        let traced = match node {
            LogicalPlan::Join(_) => Some(node),
            _ => input,
        };
        node.apply_expressions(|expr| {
            expr.apply(|e| {
                match e {
                    Expr::BinaryExpr(b)
                        if matches!(
                            b.op,
                            Operator::Eq
                                | Operator::NotEq
                                | Operator::Lt
                                | Operator::LtEq
                                | Operator::Gt
                                | Operator::GtEq
                                | Operator::IsDistinctFrom
                                | Operator::IsNotDistinctFrom
                        ) =>
                    {
                        visit(&b.left, &[&b.right], schema, traced)?;
                        visit(&b.right, &[&b.left], schema, traced)?;
                    }
                    Expr::Between(b) => {
                        visit(&b.expr, &[&b.low, &b.high], schema, traced)?;
                        visit(&b.low, &[&b.expr], schema, traced)?;
                        visit(&b.high, &[&b.expr], schema, traced)?;
                    }
                    Expr::InList(list) => {
                        let items: Vec<&Expr> = list.list.iter().collect();
                        visit(&list.expr, &items, schema, traced)?;
                        for item in &list.list {
                            visit(item, &[&list.expr], schema, traced)?;
                        }
                    }
                    _ => {}
                }
                Ok(TreeNodeRecursion::Continue)
            })
        })
    })?;
    Ok(())
}

/// The DOUBLE-to-DECIMAL comparison coercions in `plan` (including subqueries) that are accepted.
///
/// DataFusion compares a DECIMAL with a DOUBLE by casting the DOUBLE to DECIMAL(30 or 38, 15).
/// DuckDB compares both as DOUBLE, and so does GQE, which holds DECIMAL as FLOAT64. Only a closed
/// set of shapes is accepted, those of Prod-DS query_37, 44, 71 and 75 (see [`is_avg_side`]); every
/// other comparison of a DECIMAL with a computed DOUBLE is rejected.
fn comparison_casts(plan: &LogicalPlan) -> HashSet<*const Expr> {
    let mut allowed = HashSet::new();
    let _ = for_each_comparison(plan, |operand, others, schema, traced| {
        if let Some(cast) = accepted_cast(operand, others, schema, traced) {
            allowed.insert(cast as *const Expr);
        }
        Ok(())
    });
    allowed
}

/// The comparison coercion of `operand` that [`comparison_casts`] accepts against every one of
/// `others` (both bounds of a `BETWEEN`): the operand itself, or the output of a scalar subquery
/// operand.
///
/// The DOUBLE side must be `AVG(c)`, `AVG(c) * l` or `l * AVG(c)`, with `c` a column and `l` an
/// exact numeric literal ([`is_exact_literal`]). The `AVG` may be a column of a subquery or join
/// input that passes the aggregate's output through unchanged, and the whole may be the single
/// output of a scalar subquery. The other side must be `SUM(c)`, a column or a literal. DuckDB
/// computes `AVG` as DOUBLE and compares the other side as DOUBLE, as GQE does. The only casts
/// accepted inside are casts to DOUBLE of the `AVG`, of its column argument and of the literal:
/// written or inserted by the type coercion, they do not change a value that DuckDB computes as
/// DOUBLE. No `CASE`, function, other arithmetic or constant is accepted.
fn accepted_cast<'a>(
    operand: &'a Expr,
    others: &[&Expr],
    schema: &DFSchema,
    traced: Option<&LogicalPlan>,
) -> Option<&'a Expr> {
    let operand = strip_alias(operand);
    let (cast, plan): (&Expr, Option<&LogicalPlan>) = match operand {
        Expr::Cast(_) => (operand, traced),
        // DataFusion coerces a scalar subquery by casting its single output.
        Expr::ScalarSubquery(subquery) => match subquery.subquery.as_ref() {
            LogicalPlan::Projection(p) if p.expr.len() == 1 => {
                (strip_alias(&p.expr[0]), Some(p.input.as_ref()))
            }
            _ => return None,
        },
        _ => return None,
    };
    let Expr::Cast(c) = cast else { return None };
    if !is_comparison_coercion(&c.data_type) {
        return None;
    }
    let mut budget = MAX_AVG_TRACE;
    let sum_sides = !others.is_empty() && others.iter().all(|other| is_sum_side(other, schema));
    (sum_sides && is_avg_side(&c.expr, plan, &mut budget)).then_some(cast)
}

/// Whether `expr` is `AVG(c)`, `AVG(c) * l` or `l * AVG(c)` ([`accepted_cast`]).
fn is_avg_side(expr: &Expr, plan: Option<&LogicalPlan>, budget: &mut usize) -> bool {
    match strip_alias(expr) {
        Expr::BinaryExpr(b) if b.op == Operator::Multiply => {
            (is_avg_term(&b.left, plan, budget) && is_exact_literal(&b.right))
                || (is_exact_literal(&b.left) && is_avg_term(&b.right, plan, budget))
        }
        e => is_avg_term(e, plan, budget) || is_avg_product_term(e, plan, budget),
    }
}

/// F42b (Prod-DS query_12): whether `expr` is a column, possibly cast to a floating-point type,
/// whose value a projection below computes as `AVG(c) * l` or `l * AVG(c)`
/// ([`is_avg_product_column`]). One literal in total, as in the forms of [`is_avg_side`].
fn is_avg_product_term(expr: &Expr, plan: Option<&LogicalPlan>, budget: &mut usize) -> bool {
    let expr = match strip_alias(expr) {
        Expr::Cast(c) if c.data_type == DataType::Float64 => strip_alias(&c.expr),
        e => e,
    };
    match (expr, plan) {
        (Expr::Column(column), Some(plan)) => plan
            .schema()
            .index_of_column(column)
            .is_ok_and(|index| is_avg_product_column(plan, index, budget)),
        _ => false,
    }
}

/// Whether `expr` is an `AVG` of a column, possibly cast to a floating-point type.
fn is_avg_term(expr: &Expr, plan: Option<&LogicalPlan>, budget: &mut usize) -> bool {
    let expr = match strip_alias(expr) {
        Expr::Cast(c) if c.data_type == DataType::Float64 => strip_alias(&c.expr),
        e => e,
    };
    match expr {
        Expr::AggregateFunction(f) => plan.is_some_and(|plan| is_plain_avg(f, plan.schema())),
        Expr::Column(column) => plan.is_some_and(|plan| {
            plan.schema()
                .index_of_column(column)
                .is_ok_and(|index| is_avg_column(plan, index, budget))
        }),
        _ => false,
    }
}

/// Whether `f` (over `schema`) is `AVG(c)` of a column `c`, without DISTINCT, FILTER or ORDER BY.
/// A cast of `c` to DOUBLE (DataFusion's coercion of an integer argument) is accepted only if
/// FLOAT64 holds every value of `c`: `AVG(CAST(v AS DOUBLE))` of the BIGINTs 9007199254740993 and
/// -9007199254740992 is 0, where DuckDB's `AVG(v)` is 0.5.
fn is_plain_avg(f: &datafusion::logical_expr::expr::AggregateFunction, schema: &DFSchema) -> bool {
    let column_argument = match f.params.args.as_slice() {
        [argument] => match strip_alias(argument) {
            Expr::Column(_) => true,
            Expr::Cast(c) if c.data_type == DataType::Float64 => {
                let inner = strip_alias(&c.expr);
                matches!(inner, Expr::Column(_))
                    && inner.get_type(schema).is_ok_and(|t| is_exact_in_float64(&t))
            }
            _ => false,
        },
        _ => false,
    };
    f.func.name() == "avg"
        && column_argument
        && !f.params.distinct
        && f.params.filter.is_none()
        && f.params.order_by.is_empty()
}

/// Whether output column `index` of `plan` passes a plain `AVG` aggregate output through
/// unchanged ([`is_plain_avg`]).
fn is_avg_column(plan: &LogicalPlan, index: usize, budget: &mut usize) -> bool {
    avg_column(plan, index, false, budget)
}

/// Whether output column `index` of `plan` passes through unchanged the value of a projection
/// expression `AVG * l` or `l * AVG` of [`is_avg_side`]'s multiplication form, whose AVG is a
/// plain `AVG` or an [`is_avg_column`] of the projection's input (F42b).
fn is_avg_product_column(plan: &LogicalPlan, index: usize, budget: &mut usize) -> bool {
    avg_column(plan, index, true, budget)
}

/// [`is_avg_column`] (`product` false) and [`is_avg_product_column`] (`product` true).
fn avg_column(plan: &LogicalPlan, index: usize, product: bool, budget: &mut usize) -> bool {
    use datafusion::logical_expr::Distinct;
    if *budget == 0 || index >= plan.schema().fields().len() {
        return false;
    }
    *budget -= 1;
    match plan {
        LogicalPlan::Projection(p) => match p.expr.get(index).map(strip_alias) {
            Some(Expr::Column(column)) => p
                .input
                .schema()
                .index_of_column(column)
                .is_ok_and(|index| avg_column(&p.input, index, product, budget)),
            Some(Expr::BinaryExpr(b)) if product && b.op == Operator::Multiply => {
                let input = Some(p.input.as_ref());
                (is_avg_term(&b.left, input, budget) && is_exact_literal(&b.right))
                    || (is_exact_literal(&b.left) && is_avg_term(&b.right, input, budget))
            }
            _ => false,
        },
        // A product column must meet its projection first.
        LogicalPlan::Aggregate(_) if product => false,
        LogicalPlan::Aggregate(a) => {
            // Grouping sets add an internal grouping id after the keys.
            if a.group_expr.iter().any(|g| matches!(g, Expr::GroupingSet(_))) {
                return false;
            }
            let groups = a.group_expr.len();
            index >= groups
                && matches!(
                    a.aggr_expr.get(index - groups).map(strip_alias),
                    Some(Expr::AggregateFunction(f)) if is_plain_avg(f, a.input.schema())
                )
        }
        LogicalPlan::Filter(_)
        | LogicalPlan::Sort(_)
        | LogicalPlan::Limit(_)
        | LogicalPlan::Repartition(_)
        | LogicalPlan::SubqueryAlias(_)
        | LogicalPlan::Distinct(Distinct::All(_)) => plan
            .inputs()
            .first()
            .is_some_and(|input| avg_column(input, index, product, budget)),
        LogicalPlan::Join(j) => {
            let left = j.left.schema().fields().len();
            if matches!(j.join_type, JoinType::RightSemi | JoinType::RightAnti) {
                avg_column(&j.right, index, product, budget)
            } else if index < left {
                avg_column(&j.left, index, product, budget)
            } else if j.schema.fields().len() == left + j.right.schema().fields().len() {
                avg_column(&j.right, index - left, product, budget)
            } else {
                false
            }
        }
        _ => false,
    }
}

/// Whether `expr` is `SUM(c)` of a column, a column or a literal, possibly cast to a wider DECIMAL
/// or to the comparison coercion ([`accepted_cast`]).
fn is_sum_side(expr: &Expr, schema: &DFSchema) -> bool {
    let mut expr = strip_alias(expr);
    while let Expr::Cast(c) = expr {
        let widening = c.expr.get_type(schema).is_ok_and(|from| {
            is_widening_decimal_cast(&from, &c.data_type)
                || (is_decimal(&from) && is_comparison_coercion(&c.data_type))
        });
        if !widening {
            return false;
        }
        expr = strip_alias(&c.expr);
    }
    match expr {
        Expr::Column(_) => true,
        Expr::Literal(..) => is_exact_literal(expr),
        Expr::AggregateFunction(f) => {
            f.func.name() == "sum"
                && matches!(f.params.args.as_slice(), [argument]
                    if matches!(strip_alias(argument), Expr::Column(_)))
                && !f.params.distinct
                && f.params.filter.is_none()
        }
        _ => false,
    }
}

/// Whether `expr` is a non-NULL numeric literal (possibly negated, or cast to a floating-point
/// type) that [`is_exact_value_text`] accepts.
fn is_exact_literal(expr: &Expr) -> bool {
    let expr = match strip_alias(expr) {
        Expr::Cast(c) if c.data_type == DataType::Float64 => &c.expr,
        e => e,
    };
    match literal_text(expr) {
        Some(Some(text)) => {
            numeric_literal(expr)
                && decimal_digits(&text).is_some()
                && is_exact_value_text(&text)
                && has_bounded_exponent(&text)
        }
        _ => false,
    }
}

/// Whether the last digit of a numeric text is at least 10^-15. DuckDB converts a DECIMAL to
/// DOUBLE by dividing by a power of ten, which is exact (and the quotient correctly rounded) only
/// for small scales: `CAST(0.00000000000000000000001 AS DOUBLE) / CAST(1e-23 AS DOUBLE)` is
/// 1.0000000000000002 in DuckDB 1.5.6 and 1 in DataFusion.
fn has_bounded_exponent(text: &str) -> bool {
    let least = -(FLOAT64_EXACT_DIGITS as i64);
    normalized_decimal(text).is_some_and(|(_, _, exponent)| exponent >= least)
}

/// Whether `expr` is a literal (possibly aliased or negated) of a numeric type.
fn numeric_literal(expr: &Expr) -> bool {
    match expr {
        Expr::Alias(alias) => numeric_literal(&alias.expr),
        Expr::Negative(inner) => numeric_literal(inner),
        Expr::Literal(value, _) => value.data_type().is_numeric(),
        _ => false,
    }
}

/// 2^53: FLOAT64 holds every integer below it.
const FLOAT64_EXACT_INTEGER: f64 = 9_007_199_254_740_992.0;

/// Whether the decimal `text` of a value (a plain decimal, or the shortest round-trip text of a
/// FLOAT64) has the same value in GQE's FLOAT64 as in SQL: its magnitude is below 2^53 and it has
/// at most 15 significant digits, so that FLOAT64 tells it apart from every other such decimal and
/// prints it back as itself.
fn is_exact_value_text(text: &str) -> bool {
    text.parse::<f64>().is_ok_and(|v| v.is_finite() && v.abs() < FLOAT64_EXACT_INTEGER)
        && significant_digits(text).is_some_and(|n| n <= FLOAT64_EXACT_DIGITS)
}

/// Rejects a comparison operand that is a constant (through projected columns) other than a
/// literal, if it is a DOUBLE or DECIMAL. DataFusion folds such a constant in FLOAT64, or at the
/// scale 15 of a comparison coercion (`d < 0.25 + 1e-16` becomes `d < 0.25`), where SQL computes
/// it exactly. A literal operand must be exact ([`is_exact_value_text`]). The exception is DOUBLE
/// arithmetic that SQL computes in DOUBLE too ([`is_double_constant`]), such as Prod-DS query_14's
/// `CAST(2.0 AS DOUBLE) / CAST(3.0 AS DOUBLE)`; a comparison coercion of it to DECIMAL is rejected
/// by [`comparison_casts`].
fn check_constant_operand(
    operand: &Expr,
    schema: &DFSchema,
    traced: Option<&LogicalPlan>,
) -> Result<()> {
    let mut inner = operand;
    // DataFusion maps `FLOAT(53)`, a DOUBLE in DuckDB, to FLOAT32.
    let mut to_float32 = false;
    loop {
        match inner {
            Expr::Alias(alias) => inner = &alias.expr,
            Expr::Cast(c) => {
                to_float32 |= matches!(c.data_type, DataType::Float16 | DataType::Float32);
                inner = &c.expr;
            }
            Expr::TryCast(c) => {
                to_float32 |= matches!(c.data_type, DataType::Float16 | DataType::Float32);
                inner = &c.expr;
            }
            Expr::Negative(e) => inner = e,
            _ => break,
        }
    }
    let mut budget = MAX_AVG_TRACE;
    if to_float32 && is_constant(inner, traced, &mut budget) {
        return plan_err!(
            "GQE does not support a comparison with the constant {operand} cast to FLOAT32: \
             DuckDB reads FLOAT(53) as DOUBLE"
        );
    }
    let Ok(t) = inner.get_type(schema) else {
        return Ok(());
    };
    if !matches!(t, DataType::Float16 | DataType::Float32 | DataType::Float64) && !is_decimal(&t) {
        return Ok(());
    }
    if let Expr::Literal(..) = inner {
        return match literal_text(inner) {
            Some(Some(text)) if !is_exact_value_text(&text) => plan_err!(
                "GQE does not support the numeric literal {text} in a comparison: its FLOAT64 \
                 value in GQE is not the exact decimal"
            ),
            _ => Ok(()),
        };
    }
    let mut budget = MAX_AVG_TRACE;
    if is_constant(inner, traced, &mut budget) && !is_double_constant(inner, traced, &mut budget) {
        return plan_err!(
            "GQE does not support a comparison with the constant {t} expression {inner}: \
             DataFusion folds it in FLOAT64 or at scale 15, where SQL computes it exactly"
        );
    }
    Ok(())
}

/// Whether `expr` (over the output of `plan`) is DOUBLE arithmetic (`+ - * /`, negation) of
/// exact numeric literals that are each cast to DOUBLE directly (through projected columns).
/// DuckDB computes it in DOUBLE, as DataFusion folds it: a literal cast to DOUBLE is a DOUBLE in
/// DuckDB, and DOUBLE arithmetic is the same IEEE arithmetic.
fn is_double_constant(expr: &Expr, plan: Option<&LogicalPlan>, budget: &mut usize) -> bool {
    match expr {
        Expr::Alias(alias) => is_double_constant(&alias.expr, plan, budget),
        Expr::Negative(inner) => is_double_constant(inner, plan, budget),
        // Only DOUBLE: DataFusion maps `FLOAT(53)`, a DOUBLE in DuckDB, to FLOAT32.
        Expr::Cast(c) if c.data_type == DataType::Float64 => {
            match strip_alias(&c.expr) {
                literal @ Expr::Literal(..) => is_exact_literal(literal),
                inner => is_double_constant(inner, plan, budget),
            }
        }
        Expr::BinaryExpr(b)
            if matches!(
                b.op,
                Operator::Plus | Operator::Minus | Operator::Multiply | Operator::Divide
            ) =>
        {
            is_double_constant(&b.left, plan, budget) && is_double_constant(&b.right, plan, budget)
        }
        Expr::Column(column) => plan.is_some_and(|plan| {
            plan.schema()
                .index_of_column(column)
                .is_ok_and(|index| is_double_constant_column(plan, index, budget))
        }),
        _ => false,
    }
}

/// Whether output column `index` of `plan` is a [`is_double_constant`].
fn is_double_constant_column(plan: &LogicalPlan, index: usize, budget: &mut usize) -> bool {
    use datafusion::logical_expr::Distinct;
    if *budget == 0 || index >= plan.schema().fields().len() {
        return false;
    }
    *budget -= 1;
    match plan {
        LogicalPlan::Projection(p) => p
            .expr
            .get(index)
            .is_some_and(|e| is_double_constant(e, Some(&p.input), budget)),
        LogicalPlan::Filter(_)
        | LogicalPlan::Sort(_)
        | LogicalPlan::Limit(_)
        | LogicalPlan::Repartition(_)
        | LogicalPlan::SubqueryAlias(_)
        | LogicalPlan::Distinct(Distinct::All(_)) => plan
            .inputs()
            .first()
            .is_some_and(|input| is_double_constant_column(input, index, budget)),
        _ => false,
    }
}

/// Whether `expr` (over the output of `plan`) has no input but literals, through the projected
/// columns that it references.
fn is_constant(expr: &Expr, plan: Option<&LogicalPlan>, budget: &mut usize) -> bool {
    !expr
        .exists(|e| {
            Ok(match e {
                Expr::Column(column) => !plan.is_some_and(|plan| {
                    plan.schema()
                        .index_of_column(column)
                        .is_ok_and(|index| is_constant_column(plan, index, budget))
                }),
                Expr::OuterReferenceColumn(..)
                | Expr::ScalarSubquery(_)
                | Expr::Exists(_)
                | Expr::InSubquery(_)
                | Expr::AggregateFunction(_)
                | Expr::WindowFunction(_)
                | Expr::ScalarVariable(..)
                | Expr::Placeholder(_) => true,
                e => e.is_volatile(),
            })
        })
        .unwrap_or(false)
}

/// Whether output column `index` of `plan` is a constant ([`is_constant`]).
fn is_constant_column(plan: &LogicalPlan, index: usize, budget: &mut usize) -> bool {
    use datafusion::logical_expr::Distinct;
    if *budget == 0 || index >= plan.schema().fields().len() {
        return false;
    }
    *budget -= 1;
    match plan {
        LogicalPlan::Projection(p) => p
            .expr
            .get(index)
            .is_some_and(|e| is_constant(e, Some(&p.input), budget)),
        // A constant grouping key is a constant output that the optimizer can push down.
        LogicalPlan::Aggregate(a) => {
            !a.group_expr.iter().any(|g| matches!(g, Expr::GroupingSet(_)))
                && a.group_expr
                    .get(index)
                    .is_some_and(|key| is_constant(key, Some(&a.input), budget))
        }
        // A predicate over a union is pushed into each input, where it can be folded.
        LogicalPlan::Union(u) => u
            .inputs
            .iter()
            .any(|input| is_constant_column(input, index, budget)),
        LogicalPlan::Filter(_)
        | LogicalPlan::Sort(_)
        | LogicalPlan::Limit(_)
        | LogicalPlan::Repartition(_)
        | LogicalPlan::SubqueryAlias(_)
        | LogicalPlan::Distinct(Distinct::All(_)) => plan
            .inputs()
            .first()
            .is_some_and(|input| is_constant_column(input, index, budget)),
        LogicalPlan::Join(j) => {
            let left = j.left.schema().fields().len();
            if matches!(j.join_type, JoinType::RightSemi | JoinType::RightAnti) {
                is_constant_column(&j.right, index, budget)
            } else if index < left {
                is_constant_column(&j.left, index, budget)
            } else if j.schema.fields().len() == left + j.right.schema().fields().len() {
                is_constant_column(&j.right, index - left, budget)
            } else {
                false
            }
        }
        _ => false,
    }
}

fn strip_alias(expr: &Expr) -> &Expr {
    match expr {
        Expr::Alias(alias) => strip_alias(&alias.expr),
        _ => expr,
    }
}

/// The most plan columns that [`is_avg_column`] or [`is_constant_column`] visits for one
/// expression.
const MAX_AVG_TRACE: usize = 10_000;

/// Whether a cast between DECIMAL types keeps every value.
fn is_widening_decimal_cast(from: &DataType, to: &DataType) -> bool {
    let digits = |t: &DataType| match t {
        DataType::Decimal32(p, s)
        | DataType::Decimal64(p, s)
        | DataType::Decimal128(p, s)
        | DataType::Decimal256(p, s) => Some((*p as i16, *s as i16)),
        _ => None,
    };
    match (digits(from), digits(to)) {
        (Some((p1, s1)), Some((p2, s2))) => s1 <= s2 && p1 - s1 <= p2 - s2,
        _ => false,
    }
}

fn check_window(window: &WindowFunction) -> Result<()> {
    let name = window.fun.name();
    // F37 (Prod-DS query_62): `ANY_VALUE(x) OVER ()` of a bare column runs as the window MIN on
    // F17's constant key (one value of the input, the same on every row). Any other ANY_VALUE
    // window keeps the refusal; the guard's WindowArgument policy admits VARCHAR columns only.
    if name == "any_value" && !crate::guard::whole_input_min_max(window) {
        return plan_err!("GQE does not support ANY_VALUE as a window function");
    }
    if window.params.distinct {
        return plan_err!(
            "GQE does not support DISTINCT in window function {name}: the Substrait producer \
             drops it"
        );
    }
    if window.params.filter.is_some() {
        return plan_err!(
            "GQE does not support FILTER in window function {name}: the Substrait producer \
             drops it"
        );
    }
    if window.params.null_treatment == Some(NullTreatment::IgnoreNulls) {
        return plan_err!("GQE does not support {name} with IGNORE NULLS");
    }
    Ok(())
}

/// The rule form of [`check_plan`] for one [`Pass`].
#[derive(Debug)]
pub struct RejectUnsupportedModifiers {
    pass: Pass,
}

impl RejectUnsupportedModifiers {
    /// The check of the plan as written, for the start of the analyzer.
    pub fn written() -> Self {
        Self { pass: Pass::Written }
    }

    /// The check of the coerced plan, for the end of the analyzer.
    pub fn coerced() -> Self {
        Self { pass: Pass::Coerced }
    }

    /// The check of the optimized plan, for the end of the optimizer.
    pub fn optimized() -> Self {
        Self { pass: Pass::Optimized }
    }
}

impl AnalyzerRule for RejectUnsupportedModifiers {
    fn analyze(&self, plan: LogicalPlan, _config: &ConfigOptions) -> Result<LogicalPlan> {
        check_plan_in_rule(&plan, self.pass)?;
        Ok(plan)
    }

    fn name(&self) -> &str {
        match self.pass {
            Pass::Written => "gqe_reject_unsupported_modifiers_written",
            Pass::Coerced | Pass::Optimized => "gqe_reject_unsupported_modifiers",
        }
    }
}

impl OptimizerRule for RejectUnsupportedModifiers {
    fn name(&self) -> &str {
        "gqe_reject_unsupported_modifiers"
    }

    fn supports_rewrite(&self) -> bool {
        true
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        _config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        check_plan_in_rule(&plan, self.pass)?;
        Ok(Transformed::no(plan))
    }
}
