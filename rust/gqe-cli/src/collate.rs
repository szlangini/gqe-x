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
//! DuckDB 1.5.6 orders a VARCHAR under the collation C by its bytes. The campaign database uses
//! DuckDB's binary default collation, so that is the order the statement has without the
//! collation, and it is the order in which GQE (cuDF) sorts strings. On any other type DuckDB
//! fails ("COLLATE can only be applied to varchar columns"). DataFusion does not plan COLLATE.
//!
//! The admitted grammar is narrow (F38 r2, Codex review-f38-r1):
//! - the spelling `COLLATE C` or `COLLATE "C"` (any case of C; `'C'` and backticks are refused),
//! - as a whole ORDER BY item of a query or of an inline window specification,
//! - on an unqualified column name, which no select item of that query names as an alias
//!   (compared ignoring case, as DuckDB binds names) and no wildcard with REPLACE, RENAME,
//!   EXCLUDE, EXCEPT or ILIKE redefines; a query's ORDER BY must not belong to a set operation.
//!
//! [`strip_c`] records every admitted item and returns the statement twice: with the collation
//! removed, which is planned and executed, and with the item wrapped in the marker function
//! `__gqe_collate_c`, which [`check_marked`] resolves after the analyzer (type coercion): each
//! marker must be a whole key of a Sort or a window's ORDER BY, over a column whose lineage
//! reaches a table scan column through column references only (no expression, cast, CASE, UNION
//! or aggregate value), with a name that is the only one of its name ignoring case in the output
//! of every node of the lineage (F38 r3: the key's input, every projection, alias, DISTINCT,
//! window, aggregate, join and filter it passes through, and the scan), and
//! whose load-manifest entry is a plain VARCHAR (`VARCHAR`, rule `none`, GQE type `VARCHAR`; an
//! L3 BLOB or a converted type is refused). Qualified names (`d.department COLLATE "C"`) are
//! refused. Every other collation and position is left in place, and DataFusion refuses it.
//!
//! The markers are counted in the analyzed plan, which is conservative (Codex review-f38-r2 B): a
//! CTE that DataFusion inlines at two references has two markers for one written item, and two
//! identical window expressions that it deduplicates have one marker for two items; both are
//! refused although DuckDB orders them by bytes.

use std::any::Any;
use std::ops::ControlFlow;
use std::sync::Arc;

use datafusion::arrow::datatypes::DataType;
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::common::{Column, Result, exec_err, plan_err};
use datafusion::logical_expr::{
    ColumnarValue, Distinct, Expr, JoinType, LogicalPlan, ScalarFunctionArgs, ScalarUDF,
    ScalarUDFImpl, Signature, Volatility,
};
use datafusion::sql::sqlparser::ast::{
    AccessExpr, Expr as SqlExpr, Function, FunctionArg, FunctionArgExpr, FunctionArgumentList,
    FunctionArguments, Ident, ObjectName, ObjectNamePart, OrderByExpr, OrderByKind, Query,
    SelectItem, SetExpr, Statement, VisitMut, VisitorMut, WildcardAdditionalOptions, WindowType,
};

use crate::guard::{GQE_TYPE_KEY, LOAD_RULE_KEY, SOURCE_TYPE_KEY};

/// The name of the marker function of an admitted item.
pub const MARKER: &str = "__gqe_collate_c";

/// The message part of every refusal of a `COLLATE "C"`.
const VARCHAR_ONLY: &str = "GQE supports COLLATE \"C\" only on a plain VARCHAR table column \
                            (DuckDB: COLLATE can only be applied to varchar columns)";

/// A statement with admitted collations ([`strip_c`]).
pub struct Collated {
    /// The statement without the admitted collations, which is planned and executed.
    pub stripped: Statement,
    /// The statement with every admitted item wrapped in [`MARKER`], which [`check_marked`]
    /// resolves.
    pub marked: Statement,
    /// The number of admitted items.
    pub count: usize,
}

/// `statement` without and with markers for its admitted collations; None if it has none.
pub fn strip_c(statement: &Statement) -> Result<Option<Collated>> {
    let mut stripped = statement.clone();
    let mut visitor = Stripper { mark: false, ..Stripper::default() };
    let _ = stripped.visit(&mut visitor);
    if let Some(reason) = visitor.refusal {
        return plan_err!("{reason}: {VARCHAR_ONLY}");
    }
    if visitor.count == 0 {
        return Ok(None);
    }
    let mut marked = statement.clone();
    let mut marker = Stripper { mark: true, ..Stripper::default() };
    let _ = marked.visit(&mut marker);
    if marker.refusal.is_some() || marker.count != visitor.count {
        return plan_err!("GQE could not mark the COLLATE \"C\" items: {VARCHAR_ONLY}");
    }
    Ok(Some(Collated { stripped, marked, count: visitor.count }))
}

/// The marker function: the identity, for planning only.
pub fn marker_udf() -> ScalarUDF {
    ScalarUDF::new_from_impl(Marker { signature: Signature::any(1, Volatility::Immutable) })
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct Marker {
    signature: Signature,
}

impl ScalarUDFImpl for Marker {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn name(&self) -> &str {
        MARKER
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        match arg_types {
            [t] => Ok(t.clone()),
            _ => plan_err!("{MARKER} takes one argument"),
        }
    }

    fn invoke_with_args(&self, _args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        exec_err!("{MARKER} is a planning marker and is never executed")
    }
}

/// The argument of a marker call.
fn marker_argument(expr: &Expr) -> Option<&Expr> {
    match expr {
        Expr::ScalarFunction(f) if f.func.name() == MARKER => f.args.first(),
        _ => None,
    }
}

/// Every one of the `count` markers of `plan` (the marked statement after the analyzer) is a whole
/// sort key of a plain VARCHAR table column ([module docs](self)).
pub fn check_marked(plan: &LogicalPlan, count: usize) -> Result<()> {
    let mut total = 0usize;
    let mut keys: Vec<(Expr, Arc<LogicalPlan>)> = vec![];
    plan.apply_with_subqueries(|node| {
        node.apply_expressions(|e| {
            e.apply(|x| {
                if marker_argument(x).is_some() {
                    total += 1;
                }
                Ok(TreeNodeRecursion::Continue)
            })
        })?;
        let input = || node.inputs().first().map(|i| Arc::new((*i).clone()));
        match node {
            LogicalPlan::Sort(sort) => {
                for s in &sort.expr {
                    if let (Some(arg), Some(input)) = (marker_argument(&s.expr), input()) {
                        keys.push((arg.clone(), input));
                    }
                }
            }
            LogicalPlan::Window(window) => {
                for e in &window.window_expr {
                    let e = match e {
                        Expr::Alias(alias) => alias.expr.as_ref(),
                        e => e,
                    };
                    let Expr::WindowFunction(w) = e else { continue };
                    for s in &w.params.order_by {
                        if let (Some(arg), Some(input)) = (marker_argument(&s.expr), input()) {
                            keys.push((arg.clone(), input));
                        }
                    }
                }
            }
            _ => {}
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    if total != count || keys.len() != count {
        return plan_err!(
            "a COLLATE \"C\" item is not a whole key of a query's or a window's ORDER BY \
             ({} of {count} found as keys, {total} in the plan): {VARCHAR_ONLY}",
            keys.len()
        );
    }
    for (arg, input) in &keys {
        let Expr::Column(column) = arg else {
            return plan_err!(
                "the COLLATE \"C\" key {arg} is not a column reference: {VARCHAR_ONLY}"
            );
        };
        let index = input.schema().index_of_column(column)?;
        source_column(input, index, &column.name)?;
    }
    Ok(())
}

/// Follow the output column `index` of `plan` to its table scan column through column references
/// only, and check its manifest entry. F38 r3 (Codex review-f38-r2): at every node of the lineage
/// (the key's input, each node it passes through and the scan), the followed column's name must
/// be the only one of the node's output columns with that name ignoring case, as DuckDB binds
/// names; each node's input is the next node of the lineage, so its input is checked as well.
fn source_column(plan: &LogicalPlan, index: usize, name: &str) -> Result<()> {
    let fields = plan.schema().fields();
    let followed = fields[index].name();
    let same_name = fields.iter().filter(|f| f.name().eq_ignore_ascii_case(followed)).count();
    if same_name != 1 {
        return plan_err!(
            "the COLLATE \"C\" key {name} passes through the column {followed}, which matches \
             {same_name} columns of the output of {} ignoring case: {VARCHAR_ONLY}",
            plan.display()
        );
    }
    let not_a_column = |what: &str| {
        plan_err!(
            "the COLLATE \"C\" key {name} is {what}, not a table column passed through column \
             references: {VARCHAR_ONLY}"
        )
    };
    let column_of = |input: &LogicalPlan, column: &Column| input.schema().index_of_column(column);
    match plan {
        LogicalPlan::Projection(p) => match &p.expr[index] {
            Expr::Column(c) => source_column(&p.input, column_of(&p.input, c)?, name),
            Expr::Alias(a) => match a.expr.as_ref() {
                Expr::Column(c) if c.name == a.name => {
                    source_column(&p.input, column_of(&p.input, c)?, name)
                }
                _ => not_a_column("a renamed or computed value"),
            },
            _ => not_a_column("a computed value"),
        },
        LogicalPlan::Filter(f) => source_column(&f.input, index, name),
        LogicalPlan::Sort(s) => source_column(&s.input, index, name),
        LogicalPlan::Limit(l) => source_column(&l.input, index, name),
        LogicalPlan::Repartition(r) => source_column(&r.input, index, name),
        LogicalPlan::SubqueryAlias(s) => source_column(&s.input, index, name),
        LogicalPlan::Distinct(Distinct::All(input)) => source_column(input, index, name),
        LogicalPlan::Window(w) if index < w.input.schema().fields().len() => {
            source_column(&w.input, index, name)
        }
        LogicalPlan::Aggregate(a) if index < a.group_expr.len() => match &a.group_expr[index] {
            Expr::Column(c) => source_column(&a.input, column_of(&a.input, c)?, name),
            _ => not_a_column("a computed grouping key"),
        },
        LogicalPlan::Join(j) => {
            let left = j.left.schema().fields().len();
            match j.join_type {
                JoinType::Inner | JoinType::Left | JoinType::Right | JoinType::Full => {
                    if index < left {
                        source_column(&j.left, index, name)
                    } else {
                        source_column(&j.right, index - left, name)
                    }
                }
                JoinType::LeftSemi | JoinType::LeftAnti if index < left => {
                    source_column(&j.left, index, name)
                }
                JoinType::RightSemi | JoinType::RightAnti => source_column(&j.right, index, name),
                _ => not_a_column("a join's mark"),
            }
        }
        LogicalPlan::TableScan(scan) => {
            let field = scan.projected_schema.field(index);
            let metadata = field.metadata();
            let entry = (
                metadata.get(SOURCE_TYPE_KEY).map(String::as_str),
                metadata.get(LOAD_RULE_KEY).map(String::as_str),
                metadata.get(GQE_TYPE_KEY).map(String::as_str),
            );
            let utf8 = matches!(
                field.data_type(),
                DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
            );
            if entry == (Some("VARCHAR"), Some("none"), Some("VARCHAR")) && utf8 {
                return Ok(());
            }
            plan_err!(
                "the COLLATE \"C\" key {name} is the column {}.{} of source type {} (load rule \
                 {}): {VARCHAR_ONLY}",
                scan.table_name,
                field.name(),
                entry.0.unwrap_or("unknown"),
                entry.1.unwrap_or("unknown")
            )
        }
        LogicalPlan::Union(_) => not_a_column("a UNION's column"),
        LogicalPlan::Aggregate(_) | LogicalPlan::Window(_) => not_a_column("an aggregate value"),
        other => not_a_column(&format!("an output of {}", other.display())),
    }
}

/// Whether `collation` is the admitted spelling of C: one unquoted or double-quoted identifier.
/// Some(false): C in another quote style. None: another collation.
fn admitted_c(collation: &ObjectName) -> Option<bool> {
    let [ObjectNamePart::Identifier(name)] = collation.0.as_slice() else {
        return None;
    };
    if !name.value.eq_ignore_ascii_case("c") {
        return None;
    }
    Some(matches!(name.quote_style, None | Some('"')))
}

fn redefines(options: &WildcardAdditionalOptions) -> bool {
    options.opt_ilike.is_some()
        || options.opt_exclude.is_some()
        || options.opt_except.is_some()
        || options.opt_replace.is_some()
        || options.opt_rename.is_some()
}

/// The names that the select items of `body` define (aliases), and whether a wildcard redefines
/// columns.
fn select_names(body: &SetExpr, names: &mut Vec<String>, redefined: &mut bool) {
    match body {
        SetExpr::Select(select) => {
            for item in &select.projection {
                match item {
                    SelectItem::ExprWithAlias { alias, .. } => names.push(alias.value.clone()),
                    SelectItem::Wildcard(options) | SelectItem::QualifiedWildcard(_, options) => {
                        *redefined |= redefines(options);
                    }
                    SelectItem::UnnamedExpr(_) => {}
                }
            }
        }
        SetExpr::SetOperation { left, right, .. } => {
            select_names(left, names, redefined);
            select_names(right, names, redefined);
        }
        SetExpr::Query(query) => select_names(&query.body, names, redefined),
        _ => {}
    }
}

/// The scope of one query: its select names and whether its body is a plain SELECT.
struct Scope {
    names: Vec<String>,
    redefined: bool,
    select: bool,
}

#[derive(Default)]
struct Stripper {
    /// Wrap admitted items in the marker instead of removing the collation.
    mark: bool,
    /// The number of admitted items.
    count: usize,
    /// The enclosing queries, innermost last.
    scopes: Vec<Scope>,
    /// The first refusal.
    refusal: Option<String>,
}

impl Stripper {
    fn items(&mut self, items: &mut [OrderByExpr], query_order_by: bool) {
        for item in items {
            // The parser attaches a collation of `d.department` to its last part.
            if let SqlExpr::CompoundFieldAccess { access_chain, .. } = &item.expr
                && access_chain
                    .iter()
                    .any(|a| matches!(a, AccessExpr::Dot(SqlExpr::Collate { .. })))
            {
                self.refuse(format!(
                    "GQE supports COLLATE \"C\" only on an unqualified column name, not on {}",
                    item.expr
                ));
                continue;
            }
            let SqlExpr::Collate { expr, collation } = &item.expr else {
                continue;
            };
            match admitted_c(collation) {
                None => continue,
                Some(false) => {
                    self.refuse(format!(
                        "GQE admits the collation C only as COLLATE C or COLLATE \"C\", not \
                         COLLATE {collation}"
                    ));
                    continue;
                }
                Some(true) => {}
            }
            let SqlExpr::Identifier(ident) = expr.as_ref() else {
                self.refuse(format!(
                    "GQE supports COLLATE \"C\" only on an unqualified column name, not on {expr}"
                ));
                continue;
            };
            if let Some(scope) = self.scopes.last() {
                if query_order_by && !scope.select {
                    self.refuse(format!(
                        "GQE does not support COLLATE \"C\" on {ident} in the ORDER BY of a set \
                         operation"
                    ));
                    continue;
                }
                if scope.names.iter().any(|n| n.eq_ignore_ascii_case(&ident.value)) {
                    self.refuse(format!(
                        "GQE does not support COLLATE \"C\" on {ident}, which a select item of the \
                         same query names (DuckDB binds names ignoring case)"
                    ));
                    continue;
                }
                if scope.redefined {
                    self.refuse(format!(
                        "GQE does not support COLLATE \"C\" on {ident} in a query whose wildcard \
                         has REPLACE, RENAME, EXCLUDE, EXCEPT or ILIKE"
                    ));
                    continue;
                }
            }
            self.count += 1;
            item.expr = if self.mark { marked(ident) } else { SqlExpr::Identifier(ident.clone()) };
        }
    }

    fn refuse(&mut self, reason: String) {
        self.refusal.get_or_insert(reason);
    }
}

/// `__gqe_collate_c(<ident>)`.
fn marked(ident: &Ident) -> SqlExpr {
    SqlExpr::Function(Function {
        name: ObjectName::from(vec![Ident::new(MARKER)]),
        uses_odbc_syntax: false,
        parameters: FunctionArguments::None,
        args: FunctionArguments::List(FunctionArgumentList {
            duplicate_treatment: None,
            args: vec![FunctionArg::Unnamed(FunctionArgExpr::Expr(SqlExpr::Identifier(
                ident.clone(),
            )))],
            clauses: vec![],
        }),
        filter: None,
        null_treatment: None,
        over: None,
        within_group: vec![],
    })
}

impl VisitorMut for Stripper {
    type Break = ();

    fn pre_visit_query(&mut self, query: &mut Query) -> ControlFlow<()> {
        let mut scope = Scope {
            names: vec![],
            redefined: false,
            select: matches!(query.body.as_ref(), SetExpr::Select(_)),
        };
        select_names(&query.body, &mut scope.names, &mut scope.redefined);
        self.scopes.push(scope);
        if let Some(order_by) = &mut query.order_by
            && let OrderByKind::Expressions(items) = &mut order_by.kind
        {
            self.items(items, true);
        }
        ControlFlow::Continue(())
    }

    fn post_visit_query(&mut self, _query: &mut Query) -> ControlFlow<()> {
        self.scopes.pop();
        ControlFlow::Continue(())
    }

    fn pre_visit_expr(&mut self, expr: &mut SqlExpr) -> ControlFlow<()> {
        if let SqlExpr::Function(f) = expr
            && let Some(WindowType::WindowSpec(spec)) = &mut f.over
        {
            self.items(&mut spec.order_by, false);
        }
        ControlFlow::Continue(())
    }
}
