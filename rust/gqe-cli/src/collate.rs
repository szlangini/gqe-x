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

//! F38 (MLFE uc08: `ROW_NUMBER() OVER (ORDER BY department COLLATE "C")`).
//!
//! DuckDB 1.5.6 orders a VARCHAR under the collation C (any case, quoted or not) by its bytes:
//! the same order as without a collation, whatever the default collation, and the order in which
//! GQE (cuDF) and DataFusion sort strings. On any other type it fails ("COLLATE can only be
//! applied to varchar columns"). DataFusion does not plan COLLATE at all.
//!
//! [`strip_c`] removes exactly `<column> COLLATE C` where it is a whole ORDER BY item of a query or
//! of an inline window specification; every other collation and position (a comparison, a select
//! item, a GROUP BY key, an aggregate's ORDER BY, a named window, a computed value) is left in
//! place and DataFusion refuses it. [`check_columns`] then requires each such column to be a
//! VARCHAR sort key of the planned statement.

use std::ops::ControlFlow;

use datafusion::arrow::datatypes::DataType;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::common::{Result, plan_err};
use datafusion::logical_expr::{Expr, ExprSchemable, LogicalPlan};
use datafusion::sql::sqlparser::ast::{
    Expr as SqlExpr, Ident, ObjectNamePart, OrderByExpr, OrderByKind, Query, SelectItem, SetExpr,
    Statement, VisitMut, VisitorMut, WindowType,
};

/// The message part of every refusal of an admitted-looking `COLLATE "C"`.
const VARCHAR_ONLY: &str = "COLLATE \"C\" applies only to a VARCHAR column (DuckDB: COLLATE can \
                            only be applied to varchar columns)";

/// `statement` without its admitted collations, and the names (as DataFusion normalizes them) of
/// the columns they applied to; None if it has none.
pub fn strip_c(statement: &Statement) -> Result<Option<(Statement, Vec<String>)>> {
    let mut stripped = statement.clone();
    let mut visitor = Stripper::default();
    let _ = stripped.visit(&mut visitor);
    // A select item of the same query that names another value like a collated column: its ORDER
    // BY may resolve the name to that value, which is not a column that `check_columns` can see.
    // (A subquery's alias names the column that the outer query reads: F38 fixture 2.)
    if let Some(name) = visitor.conflict {
        return plan_err!(
            "GQE does not support COLLATE \"C\" on {name}, which a select item names as another \
             value: {VARCHAR_ONLY}"
        );
    }
    if visitor.columns.is_empty() {
        return Ok(None);
    }
    Ok(Some((stripped, visitor.columns)))
}

/// Every column of [`strip_c`] is a VARCHAR sort key (of a Sort or a window's ORDER BY) of `plan`,
/// the statement planned without the collations, and every sort key of its name is a VARCHAR.
pub fn check_columns(plan: &LogicalPlan, columns: &[String]) -> Result<()> {
    let mut seen = vec![false; columns.len()];
    let mut wrong: Option<(String, DataType)> = None;
    plan.apply_with_subqueries(|node| {
        let keys: Vec<Expr> = match node {
            LogicalPlan::Sort(sort) => sort.expr.iter().map(|s| s.expr.clone()).collect(),
            LogicalPlan::Window(window) => {
                let mut keys = vec![];
                for e in &window.window_expr {
                    e.apply(|x| {
                        if let Expr::WindowFunction(w) = x {
                            keys.extend(w.params.order_by.iter().map(|s| s.expr.clone()));
                        }
                        Ok(TreeNodeRecursion::Continue)
                    })?;
                }
                keys
            }
            _ => return Ok(TreeNodeRecursion::Continue),
        };
        let inputs = node.inputs();
        let [input] = inputs.as_slice() else {
            return Ok(TreeNodeRecursion::Continue);
        };
        for key in &keys {
            let Expr::Column(column) = key else { continue };
            for (i, name) in columns.iter().enumerate() {
                if column.name != *name {
                    continue;
                }
                seen[i] = true;
                let ty = key.get_type(input.schema())?;
                if !matches!(ty, DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View) {
                    wrong.get_or_insert((name.clone(), ty));
                }
            }
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    if let Some((name, ty)) = wrong {
        return plan_err!("GQE does not support COLLATE \"C\" on {name} of type {ty}: {VARCHAR_ONLY}");
    }
    if let Some(i) = seen.iter().position(|s| !s) {
        return plan_err!(
            "GQE does not support COLLATE \"C\" on {}, which is not a sort key of the plan: \
             {VARCHAR_ONLY}",
            columns[i]
        );
    }
    Ok(())
}

/// An identifier as DataFusion's planner names it (unquoted: lower case).
fn normalized(ident: &Ident) -> String {
    match ident.quote_style {
        Some(_) => ident.value.clone(),
        None => ident.value.to_lowercase(),
    }
}

#[derive(Default)]
struct Stripper {
    /// The columns whose collation C was removed.
    columns: Vec<String>,
    /// Per enclosing query (innermost last): its select aliases of values other than a column of
    /// the same name.
    renamed: Vec<Vec<String>>,
    /// A collated column that its own query's select item names as another value.
    conflict: Option<String>,
}

impl Stripper {
    fn items(&mut self, items: &mut [OrderByExpr]) {
        for item in items {
            let SqlExpr::Collate { expr, collation } = &item.expr else {
                continue;
            };
            let c = matches!(
                collation.0.as_slice(),
                [ObjectNamePart::Identifier(name)] if name.value.eq_ignore_ascii_case("c")
            );
            let column = match expr.as_ref() {
                SqlExpr::Identifier(ident) => Some(ident),
                SqlExpr::CompoundIdentifier(idents) => idents.last(),
                _ => None,
            };
            if let (true, Some(column)) = (c, column) {
                let name = normalized(column);
                if self.renamed.last().is_some_and(|r| r.contains(&name)) {
                    self.conflict.get_or_insert(name.clone());
                }
                self.columns.push(name);
                item.expr = expr.as_ref().clone();
            }
        }
    }

    fn aliases(renamed: &mut Vec<String>, body: &SetExpr) {
        match body {
            SetExpr::Select(select) => {
                for item in &select.projection {
                    let SelectItem::ExprWithAlias { expr, alias } = item else {
                        continue;
                    };
                    let alias = normalized(alias);
                    let same = match expr {
                        SqlExpr::Identifier(ident) => normalized(ident) == alias,
                        SqlExpr::CompoundIdentifier(idents) => {
                            idents.last().is_some_and(|i| normalized(i) == alias)
                        }
                        _ => false,
                    };
                    if !same {
                        renamed.push(alias);
                    }
                }
            }
            SetExpr::SetOperation { left, right, .. } => {
                Self::aliases(renamed, left);
                Self::aliases(renamed, right);
            }
            _ => {}
        }
    }
}

impl VisitorMut for Stripper {
    type Break = ();

    fn pre_visit_query(&mut self, query: &mut Query) -> ControlFlow<()> {
        let mut renamed = vec![];
        Self::aliases(&mut renamed, &query.body);
        self.renamed.push(renamed);
        if let Some(order_by) = &mut query.order_by
            && let OrderByKind::Expressions(items) = &mut order_by.kind
        {
            self.items(items);
        }
        ControlFlow::Continue(())
    }

    fn post_visit_query(&mut self, _query: &mut Query) -> ControlFlow<()> {
        self.renamed.pop();
        ControlFlow::Continue(())
    }

    fn pre_visit_expr(&mut self, expr: &mut SqlExpr) -> ControlFlow<()> {
        if let SqlExpr::Function(f) = expr
            && let Some(WindowType::WindowSpec(spec)) = &mut f.over
        {
            self.items(&mut spec.order_by);
        }
        ControlFlow::Continue(())
    }
}
