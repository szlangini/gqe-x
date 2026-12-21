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

//! F43e e1 (experiment/design/F43-HARD-SINGLES.md, MLFE uc06): a row-value IN.
//!
//! DataFusion's SQL planner refuses `(a, b) IN (SELECT x, y ...)` ("Too many columns!") before
//! any analyzer rule could see it. Jan 2026-12-21 allowed a planner-internal lowering, with the
//! SQL text unchanged: [`lower_row_values_in`] writes such an IN in the parsed statement as
//!
//! `EXISTS (SELECT 1 FROM (SELECT x, y ...) AS __gqe_inN(__gqe_inN_c0, __gqe_inN_c1)
//!  WHERE __gqe_inN_c0 = a AND __gqe_inN_c1 = b)`
//!
//! only where this is exact:
//! - The IN is a top-level conjunct of a SELECT's WHERE (an operand of the WHERE's AND chain,
//!   parentheses allowed) and is not negated. There, a NULL and a FALSE IN both drop the row, as
//!   a failed EXISTS does, and a TRUE IN (a subquery row equal in every column) is exactly a TRUE
//!   EXISTS. Under OR, NOT, CASE, in the SELECT list, HAVING or ON, NULL and FALSE differ.
//! - The left side is a row of at least two columns (bare or qualified names).
//! - The subquery is uncorrelated: it plans on its own, with exactly the row's number of columns,
//!   and names no relation that is a CTE name anywhere in the statement (a CTE could shadow a
//!   table that the subquery resolved on its own).
//! - The statement holds no `__gqe_in` text, so the derived table's names are fresh: inside the
//!   EXISTS the row's columns resolve in the outer SELECT, as in the IN.
//!
//! Every other row-value IN keeps DataFusion's refusal.

use std::collections::HashSet;
use std::ops::ControlFlow;

use datafusion::common::Result;
use datafusion::prelude::SessionContext;
use datafusion::sql::sqlparser::ast::{
    BinaryOperator, Expr, Ident, ObjectNamePart, Query, Select, SetExpr, Statement, TableAlias,
    TableAliasColumnDef, TableFactor, Visit, VisitMut, Visitor, VisitorMut, visit_relations,
};

/// The prefix of the derived table and its columns.
const FRESH: &str = "__gqe_in";

/// `statement` with every admitted row-value IN written as an EXISTS (see the module docs), or
/// None if none is admitted.
pub async fn lower_row_values_in(
    ctx: &SessionContext,
    statement: &Statement,
) -> Result<Option<Statement>> {
    let mut collector = Rewriter::default();
    let mut copy = statement.clone();
    let _ = VisitMut::visit(&mut copy, &mut collector);
    if collector.candidates.is_empty() || statement.to_string().to_lowercase().contains(FRESH) {
        return Ok(None);
    }
    crate::l2::register_qualified_names(ctx).await?;
    let ctes = cte_names(statement);
    let mut admitted = vec![];
    for (subquery, width) in &collector.candidates {
        admitted.push(uncorrelated(ctx, subquery, *width, &ctes).await);
    }
    if !admitted.contains(&true) {
        return Ok(None);
    }
    let template = match crate::validate::parse_sql(
        ctx.state().config().options(),
        "SELECT 1 FROM (SELECT 1) AS t(c) WHERE TRUE",
    )?
    .pop()
    {
        Some(Statement::Query(query)) => *query,
        _ => return Ok(None),
    };
    let mut rewriter = Rewriter {
        admitted: Some(admitted),
        template: Some(template),
        ..Rewriter::default()
    };
    let mut lowered = statement.clone();
    let _ = VisitMut::visit(&mut lowered, &mut rewriter);
    // The two walks meet the candidates in the same order; anything else leaves it as written.
    match rewriter.next == collector.candidates.len() && rewriter.lowered > 0 {
        true => Ok(Some(lowered)),
        false => Ok(None),
    }
}

/// Whether `subquery` plans on its own with `width` columns and names no CTE of the statement.
async fn uncorrelated(
    ctx: &SessionContext,
    subquery: &Query,
    width: usize,
    ctes: &HashSet<String>,
) -> bool {
    let mut names_cte = false;
    let _ = visit_relations(subquery, |name| {
        if let Some(ObjectNamePart::Identifier(ident)) = name.0.last()
            && ctes.contains(&ident.value.to_lowercase())
        {
            names_cte = true;
        }
        ControlFlow::<()>::Continue(())
    });
    if names_cte {
        return false;
    }
    let statement = Statement::Query(Box::new(subquery.clone()));
    ctx.state()
        .statement_to_plan(datafusion::sql::parser::Statement::Statement(Box::new(
            statement,
        )))
        .await
        .is_ok_and(|plan| plan.schema().fields().len() == width)
}

/// The names of every CTE of `statement`, lowercase.
fn cte_names(statement: &Statement) -> HashSet<String> {
    struct Names(HashSet<String>);
    impl Visitor for Names {
        type Break = ();
        fn pre_visit_query(&mut self, query: &Query) -> ControlFlow<()> {
            if let Some(with) = &query.with {
                for cte in &with.cte_tables {
                    self.0.insert(cte.alias.name.value.to_lowercase());
                }
            }
            ControlFlow::Continue(())
        }
    }
    let mut names = Names(HashSet::new());
    let _ = Visit::visit(statement, &mut names);
    names.0
}

/// Walks the WHERE conjuncts of every SELECT: collects the candidates (without `admitted`), or
/// lowers the admitted ones, in the same order.
#[derive(Default)]
struct Rewriter {
    candidates: Vec<(Query, usize)>,
    admitted: Option<Vec<bool>>,
    template: Option<Query>,
    next: usize,
    lowered: usize,
}

impl VisitorMut for Rewriter {
    type Break = ();
    fn pre_visit_query(&mut self, query: &mut Query) -> ControlFlow<()> {
        selects(&mut query.body, &mut |select| {
            if let Some(selection) = &mut select.selection {
                conjuncts(selection, &mut |conjunct| self.conjunct(conjunct));
            }
        });
        ControlFlow::Continue(())
    }
}

impl Rewriter {
    fn conjunct(&mut self, conjunct: &mut Expr) {
        let Expr::InSubquery {
            expr,
            subquery,
            negated: false,
        } = &*conjunct
        else {
            return;
        };
        let Expr::Tuple(items) = expr.as_ref() else {
            return;
        };
        let column = |e: &Expr| matches!(e, Expr::Identifier(_) | Expr::CompoundIdentifier(_));
        if items.len() < 2 || !items.iter().all(column) {
            return;
        }
        let Some(admitted) = &self.admitted else {
            self.candidates
                .push((subquery.as_ref().clone(), items.len()));
            return;
        };
        let index = self.next;
        self.next += 1;
        if !admitted.get(index).copied().unwrap_or(false) {
            return;
        }
        let Some(mut query) = self.template.clone() else {
            return;
        };
        self.lowered += 1;
        let name = format!("{FRESH}{}", self.lowered);
        let columns: Vec<String> = (0..items.len()).map(|i| format!("{name}_c{i}")).collect();
        let SetExpr::Select(select) = query.body.as_mut() else {
            return;
        };
        let Some(TableFactor::Derived {
            subquery: derived,
            alias,
            ..
        }) = select.from.first_mut().map(|t| &mut t.relation)
        else {
            return;
        };
        *derived = subquery.clone();
        *alias = Some(TableAlias {
            name: Ident::new(&name),
            columns: columns.iter().map(TableAliasColumnDef::from_name).collect(),
        });
        let equal = |(column, item): (&String, &Expr)| Expr::BinaryOp {
            left: Box::new(Expr::Identifier(Ident::new(column))),
            op: BinaryOperator::Eq,
            right: Box::new(item.clone()),
        };
        select.selection =
            columns
                .iter()
                .zip(items.iter())
                .map(equal)
                .reduce(|l, r| Expr::BinaryOp {
                    left: Box::new(l),
                    op: BinaryOperator::And,
                    right: Box::new(r),
                });
        *conjunct = Expr::Exists {
            subquery: Box::new(query),
            negated: false,
        };
    }
}

/// Calls `f` on every SELECT of a query body (the operands of set operations; a parenthesized
/// query is a query of its own, which the visitor visits).
fn selects(body: &mut SetExpr, f: &mut impl FnMut(&mut Select)) {
    match body {
        SetExpr::Select(select) => f(select),
        SetExpr::SetOperation { left, right, .. } => {
            selects(left, f);
            selects(right, f);
        }
        _ => {}
    }
}

/// Calls `f` on every operand of `e`'s top-level AND chain, through parentheses.
fn conjuncts(e: &mut Expr, f: &mut impl FnMut(&mut Expr)) {
    match e {
        Expr::BinaryOp {
            left,
            op: BinaryOperator::And,
            right,
        } => {
            conjuncts(left, f);
            conjuncts(right, f);
        }
        Expr::Nested(inner) => conjuncts(inner, f),
        _ => f(e),
    }
}
