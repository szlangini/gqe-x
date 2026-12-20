// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! F45: `TABLESAMPLE` is refused in every statement. sqlparser parses a sample into the table
//! factor (`TableFactor::Table::sample`) or a pipe operator (`|> TABLESAMPLE`), and DataFusion 52
//! drops it while planning: the statement would read every row where DuckDB reads a sample. The
//! check walks the AST, so the word in a string literal, a comment or a quoted identifier is no
//! sample. DuckDB's `USING SAMPLE` does not parse at all.

use std::ops::ControlFlow;

use datafusion::common::{Result, plan_err};
use datafusion::sql::sqlparser::ast::{PipeOperator, Query, Statement, TableFactor, Visit, Visitor};

/// Finds a sample anywhere in a statement (also in subqueries and CTEs).
struct FindSample;

impl Visitor for FindSample {
    type Break = ();

    fn pre_visit_query(&mut self, query: &Query) -> ControlFlow<()> {
        match query
            .pipe_operators
            .iter()
            .any(|p| matches!(p, PipeOperator::TableSample { .. }))
        {
            true => ControlFlow::Break(()),
            false => ControlFlow::Continue(()),
        }
    }

    fn pre_visit_table_factor(&mut self, factor: &TableFactor) -> ControlFlow<()> {
        match factor {
            TableFactor::Table { sample: Some(_), .. } => ControlFlow::Break(()),
            _ => ControlFlow::Continue(()),
        }
    }
}

/// Refuses `statement` if it samples a table anywhere.
pub fn check_no_sample(statement: &Statement) -> Result<()> {
    match statement.visit(&mut FindSample) {
        ControlFlow::Break(()) => plan_err!(
            "GQE does not support TABLESAMPLE: DataFusion drops the sample, so GQE would read \
             every row"
        ),
        ControlFlow::Continue(()) => Ok(()),
    }
}
