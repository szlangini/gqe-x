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

//! F27: recursive CTEs (`WITH RECURSIVE`) for GQE.
//!
//! # CTE column lists ([`name_cte_columns`])
//!
//! DataFusion 52 applies the column list of a CTE (`r (a, b) AS (…)`) only after it planned the
//! body, by projecting the body's output fields by their unqualified names:
//!
//! - in a recursive CTE, the work table takes the static term's own names, so the recursive term
//!   cannot name the listed columns ("No field named src");
//! - a body whose items repeat an unqualified name (`SELECT l.gsrc, r.gsrc …`, `SELECT f, f …`)
//!   is refused before or while the list is applied.
//!
//! In SQL the list names the body's output columns by position. When DataFusion refuses a
//! statement, [`crate::validate::plan_statement`] plans it once more with every listed name also
//! written as the alias of the item at its position, in every SELECT of the CTE body that a set
//! operation reaches (only the leftmost one names a set operation's output; the others only lose
//! duplicate names). This names the same values: an alias is visible only in the clauses that
//! resolve output names (GROUP BY, HAVING, QUALIFY, WINDOW, DISTINCT ON, ORDER BY), so a CTE in
//! which any of those clauses names an item's old or new name as a bare identifier is left as
//! written, as is a SELECT with a wildcard or with another number of items than the list. A
//! statement that DataFusion plans as written is planned as before.

use datafusion::sql::sqlparser::ast::{
    Distinct, Expr, GroupByExpr, Ident, OrderByKind, Query, SelectItem, SetExpr, Statement,
    VisitMut, VisitorMut, visit_expressions,
};
use datafusion::common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion::logical_expr::LogicalPlan;
use std::collections::HashSet;
use std::ops::ControlFlow;

/// `statement` with the column lists of its CTEs written as aliases (see the module docs), or
/// None if no CTE list was applied.
pub fn name_cte_columns(statement: &Statement) -> Option<Statement> {
    struct Namer {
        changed: bool,
    }
    impl VisitorMut for Namer {
        type Break = ();
        fn pre_visit_query(&mut self, query: &mut Query) -> ControlFlow<()> {
            if let Some(with) = &mut query.with {
                for cte in &mut with.cte_tables {
                    let names: Vec<Ident> = cte.alias.columns.iter().map(|c| c.name.clone()).collect();
                    if !names.is_empty() && name_query(&mut cte.query, &names) {
                        self.changed = true;
                    }
                }
            }
            ControlFlow::Continue(())
        }
    }
    let mut named = statement.clone();
    let mut namer = Namer { changed: false };
    let _ = VisitMut::visit(&mut named, &mut namer);
    namer.changed.then_some(named)
}

/// Writes `names` as aliases into the SELECTs of `query`'s body; false (and `query` unchanged) if
/// the leftmost SELECT, which names the output, cannot take them. Other SELECTs of a set operation
/// take them where they can (their names are not visible outside).
fn name_query(query: &mut Query, names: &[Ident]) -> bool {
    let mut copy = query.clone();
    match name_in(&mut copy, names, &HashSet::new(), true) {
        Some(true) => {
            *query = copy;
            true
        }
        _ => false,
    }
}

/// [`name_body`] of a query, with its own ORDER BY.
fn name_in(query: &mut Query, names: &[Ident], idents: &HashSet<String>, leftmost: bool) -> Option<bool> {
    let mut idents = idents.clone();
    if let Some(order_by) = &query.order_by {
        match &order_by.kind {
            OrderByKind::Expressions(exprs) => {
                for e in exprs {
                    bare_identifiers(&e.expr, &mut idents);
                }
            }
            OrderByKind::All(_) => return (!leftmost).then_some(false),
        }
    }
    name_body(&mut query.body, names, &idents, leftmost)
}

/// Names the SELECTs of `body`: Some(whether the leftmost one was named), None if the leftmost
/// one must be named and cannot be.
fn name_body(
    body: &mut SetExpr,
    names: &[Ident],
    idents: &HashSet<String>,
    leftmost: bool,
) -> Option<bool> {
    match body {
        SetExpr::Select(select) => {
            if !can_name(select, names, idents) {
                return (!leftmost).then_some(false);
            }
            for (item, name) in select.projection.iter_mut().zip(names) {
                let placeholder = SelectItem::Wildcard(Default::default());
                let expr = match std::mem::replace(item, placeholder) {
                    SelectItem::UnnamedExpr(expr) | SelectItem::ExprWithAlias { expr, .. } => expr,
                    _ => unreachable!("can_name admits only expression items"),
                };
                *item = SelectItem::ExprWithAlias { expr, alias: name.clone() };
            }
            Some(true)
        }
        SetExpr::SetOperation { left, right, .. } => {
            let named = name_body(left, names, idents, leftmost)?;
            // The ORDER BY of a set operation names its output, not the right input's columns.
            name_body(right, names, &HashSet::new(), false)?;
            Some(named)
        }
        SetExpr::Query(q) => name_in(q, names, idents, leftmost),
        _ => (!leftmost).then_some(false),
    }
}

/// The output name of an expression item as written: its alias, or the last part of a column
/// name; None for any other expression.
fn written_name(item: &SelectItem) -> Option<Option<String>> {
    match item {
        SelectItem::ExprWithAlias { alias, .. } => Some(Some(alias.value.to_lowercase())),
        SelectItem::UnnamedExpr(Expr::Identifier(id)) => Some(Some(id.value.to_lowercase())),
        SelectItem::UnnamedExpr(Expr::CompoundIdentifier(ids)) => {
            Some(ids.last().map(|id| id.value.to_lowercase()))
        }
        SelectItem::UnnamedExpr(_) => Some(None),
        // Wildcards.
        _ => None,
    }
}

/// Whether `select` can take `names` as aliases without changing what any clause resolves.
fn can_name(
    select: &datafusion::sql::sqlparser::ast::Select,
    names: &[Ident],
    order_idents: &HashSet<String>,
) -> bool {
    if select.projection.len() != names.len() {
        return false;
    }
    let mut touched = HashSet::new();
    for (item, name) in select.projection.iter().zip(names) {
        let Some(old) = written_name(item) else {
            return false;
        };
        let new = name.value.to_lowercase();
        if old.as_deref() != Some(new.as_str()) {
            touched.insert(new);
            if let Some(old) = old {
                touched.insert(old);
            }
        }
    }
    if touched.is_empty() {
        return true;
    }
    let mut idents = order_idents.clone();
    match &select.group_by {
        GroupByExpr::Expressions(exprs, _) => {
            for e in exprs {
                bare_identifiers(e, &mut idents);
            }
        }
        GroupByExpr::All(_) => return false,
    }
    for e in select.having.iter().chain(select.qualify.iter()) {
        bare_identifiers(e, &mut idents);
    }
    if let Some(Distinct::On(exprs)) = &select.distinct {
        for e in exprs {
            bare_identifiers(e, &mut idents);
        }
    }
    for e in &select.sort_by {
        bare_identifiers(&e.expr, &mut idents);
    }
    if !select.named_window.is_empty()
        || !select.cluster_by.is_empty()
        || !select.distribute_by.is_empty()
    {
        return false;
    }
    // Window specifications in the items resolve input names, but DataFusion also looks at
    // aliases there in some versions: refuse to touch a SELECT with OVER.
    let mut has_window = false;
    for item in &select.projection {
        let _ = visit_expressions(item, |e: &Expr| {
            if let Expr::Function(f) = e
                && f.over.is_some()
            {
                has_window = true;
            }
            ControlFlow::<()>::Continue(())
        });
    }
    !has_window && idents.is_disjoint(&touched)
}

/// The bare (unqualified) identifiers in `expr`, lower case, subqueries included.
fn bare_identifiers(expr: &Expr, out: &mut HashSet<String>) {
    let _ = visit_expressions(expr, |e: &Expr| {
        if let Expr::Identifier(id) = e {
            out.insert(id.value.to_lowercase());
        }
        ControlFlow::<()>::Continue(())
    });
}

/// The name of the work table that `scan` reads, if it reads one (a recursive CTE's own name inside
/// its recursive term).
pub fn work_table_name(scan: &datafusion::logical_expr::TableScan) -> Option<String> {
    use datafusion::datasource::cte_worktable::CteWorkTable;
    let provider = datafusion::datasource::source_as_provider(&scan.source).ok()?;
    provider
        .as_any()
        .downcast_ref::<CteWorkTable>()
        .map(|_| scan.table_name.table().to_string())
}

thread_local! {
    /// The work tables of the plans being checked ([`Scope`]): each work-table scan, by its
    /// address in the plan, with the recursive query that defines it. Innermost scope last.
    static SCOPES: std::cell::RefCell<Vec<Vec<(usize, std::sync::Arc<LogicalPlan>, usize)>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// The work tables of a plan while it is checked: a lineage tracer that reaches a work table
/// continues at the recursive query that defines it ([`definition`]). Scans are matched by their
/// address, so a tracer must trace the plan that entered the scope, not a copy. (Two references
/// to one CTE are planned and optimized separately and need not be equal.) The scope borrows the
/// plan, so that every address in a live scope is a node of a live plan ([`defining_node`]).
pub struct Scope<'a>(std::marker::PhantomData<&'a LogicalPlan>);

impl<'a> Scope<'a> {
    /// Enters the scope of `plan` (subqueries included).
    pub fn enter(plan: &'a LogicalPlan) -> Self {
        let mut found = Vec::new();
        let _ = plan.apply_with_subqueries(|node| {
            if let LogicalPlan::RecursiveQuery(r) = node {
                let definition = std::sync::Arc::new(node.clone());
                let address = node as *const LogicalPlan as usize;
                bind_scans(&r.recursive_term, &r.name, &definition, address, &mut found);
            }
            Ok(TreeNodeRecursion::Continue)
        });
        SCOPES.with(|s| s.borrow_mut().push(found));
        Scope(std::marker::PhantomData)
    }
}

/// Records the scans of the work table `name` in `plan` (the recursive term of `definition`), not
/// looking into a nested recursive query of the same name.
fn bind_scans(
    plan: &LogicalPlan,
    name: &str,
    definition: &std::sync::Arc<LogicalPlan>,
    address: usize,
    found: &mut Vec<(usize, std::sync::Arc<LogicalPlan>, usize)>,
) {
    let _ = plan.apply_with_subqueries(|node| match node {
        LogicalPlan::RecursiveQuery(r) if r.name == name => Ok(TreeNodeRecursion::Jump),
        LogicalPlan::TableScan(scan) if work_table_name(scan).as_deref() == Some(name) => {
            found.push((
                node as *const LogicalPlan as usize,
                std::sync::Arc::clone(definition),
                address,
            ));
            Ok(TreeNodeRecursion::Continue)
        }
        _ => Ok(TreeNodeRecursion::Continue),
    });
}

impl Drop for Scope<'_> {
    fn drop(&mut self) {
        SCOPES.with(|s| s.borrow_mut().pop());
    }
}

/// The recursive query that defines the work table that `scan` (a node of a plan in a [`Scope`])
/// reads, if the scope has it.
pub fn definition(scan: &LogicalPlan) -> Option<std::sync::Arc<LogicalPlan>> {
    definition_entry(scan).map(|(definition, _)| definition)
}

/// F27b: the address of the recursive query node, in the plan that entered the [`Scope`], that
/// defines the work table `scan` reads ([`definition`] returns a copy of it). The plan lives at
/// least as long as the scope ([`Scope`] borrows it).
pub fn defining_node(scan: &LogicalPlan) -> Option<usize> {
    definition_entry(scan).map(|(_, node)| node)
}

fn definition_entry(scan: &LogicalPlan) -> Option<(std::sync::Arc<LogicalPlan>, usize)> {
    let address = scan as *const LogicalPlan as usize;
    SCOPES.with(|s| {
        s.borrow().iter().rev().find_map(|scope| {
            scope
                .iter()
                .find(|(a, _, _)| *a == address)
                .map(|(_, p, node)| (std::sync::Arc::clone(p), *node))
        })
    })
}

/// Refuses a UNION (distinct) recursive query of the `optimized` plan with fewer columns than every
/// recursive query of its name in the `coerced` plan: DataFusion's projection pushdown prunes the
/// unused columns of a recursive query also under UNION, where the dropped columns take part in
/// the deduplication (and so in the rows and the termination).
pub fn check_pruned_distinct(coerced: &LogicalPlan, optimized: &LogicalPlan) -> datafusion::common::Result<()> {
    let mut written: Vec<(String, usize)> = vec![];
    coerced.apply_with_subqueries(|node| {
        if let LogicalPlan::RecursiveQuery(r) = node {
            written.push((r.name.clone(), node.schema().fields().len()));
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    let mut pruned = None;
    optimized.apply_with_subqueries(|node| {
        if let LogicalPlan::RecursiveQuery(r) = node
            && r.is_distinct
            && !written.iter().any(|(n, c)| *n == r.name && *c == node.schema().fields().len())
        {
            pruned = Some(r.name.clone());
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    })?;
    match pruned {
        Some(name) => datafusion::common::plan_err!(
            "GQE does not plan the UNION recursive CTE {name} with columns that the optimizer \
             removed: they take part in its deduplication"
        ),
        None => Ok(()),
    }
}

// ---------------------------------------------------------------------------------------------
// The plan that GQE receives: extension nodes for the recursion.
// ---------------------------------------------------------------------------------------------

/// The Substrait extension name (`ExtensionMultiRel` detail type URL) of [`GqeRecursiveQuery`].
pub const RECURSIVE_QUERY_NAME: &str = "gqe_recursive_query";

/// The Substrait extension name (`ExtensionLeafRel` detail type URL) of [`GqeWorkTableScan`].
pub const WORK_TABLE_NAME: &str = "gqe_work_table";

/// The most iterations that GQE runs for one recursive query; more fail the query (never a
/// truncated result). The engine holds the same bound.
pub const MAX_ITERATIONS: u32 = 10_000;

/// `proto/recursive_extension.proto` `RecursiveQueryExtension`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct RecursiveQueryExtension {
    #[prost(string, tag = "1")]
    pub name: String,
    #[prost(bool, tag = "2")]
    pub is_distinct: bool,
    #[prost(uint32, tag = "3")]
    pub id: u32,
}

/// `proto/recursive_extension.proto` `WorkTableExtension`.
#[derive(Clone, PartialEq, prost::Message)]
pub struct WorkTableExtension {
    #[prost(string, tag = "1")]
    pub name: String,
    #[prost(uint32, tag = "2")]
    pub id: u32,
}

/// A recursive query for GQE: inputs [static term, recursive term]; the recursive term reads the
/// [`GqeWorkTableScan`]s of the same `id`. Output: the static term's schema.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct GqeRecursiveQuery {
    pub name: String,
    pub id: u32,
    pub is_distinct: bool,
    pub static_term: LogicalPlan,
    pub recursive_term: LogicalPlan,
}

impl PartialOrd for GqeRecursiveQuery {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        (self.id, &self.name, self.is_distinct).partial_cmp(&(other.id, &other.name, other.is_distinct))
    }
}

impl datafusion::logical_expr::UserDefinedLogicalNodeCore for GqeRecursiveQuery {
    fn name(&self) -> &str {
        RECURSIVE_QUERY_NAME
    }
    fn inputs(&self) -> Vec<&LogicalPlan> {
        vec![&self.static_term, &self.recursive_term]
    }
    fn schema(&self) -> &datafusion::common::DFSchemaRef {
        self.static_term.schema()
    }
    fn expressions(&self) -> Vec<datafusion::logical_expr::Expr> {
        vec![]
    }
    fn fmt_for_explain(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "GqeRecursiveQuery: name={}, id={}, is_distinct={}", self.name, self.id, self.is_distinct)
    }
    fn with_exprs_and_inputs(
        &self,
        _exprs: Vec<datafusion::logical_expr::Expr>,
        mut inputs: Vec<LogicalPlan>,
    ) -> datafusion::common::Result<Self> {
        if inputs.len() != 2 {
            return datafusion::common::plan_err!("GqeRecursiveQuery has two inputs");
        }
        let recursive_term = inputs.pop().unwrap_or_else(|| unreachable!());
        let static_term = inputs.pop().unwrap_or_else(|| unreachable!());
        Ok(Self { static_term, recursive_term, ..self.clone() })
    }
}

/// The work table of the [`GqeRecursiveQuery`] with the same `id`: all its columns.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct GqeWorkTableScan {
    pub name: String,
    pub id: u32,
    pub schema: datafusion::common::DFSchemaRef,
}

impl PartialOrd for GqeWorkTableScan {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        (self.id, &self.name).partial_cmp(&(other.id, &other.name))
    }
}

impl datafusion::logical_expr::UserDefinedLogicalNodeCore for GqeWorkTableScan {
    fn name(&self) -> &str {
        WORK_TABLE_NAME
    }
    fn inputs(&self) -> Vec<&LogicalPlan> {
        vec![]
    }
    fn schema(&self) -> &datafusion::common::DFSchemaRef {
        &self.schema
    }
    fn expressions(&self) -> Vec<datafusion::logical_expr::Expr> {
        vec![]
    }
    fn fmt_for_explain(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "GqeWorkTableScan: name={}, id={}", self.name, self.id)
    }
    fn with_exprs_and_inputs(
        &self,
        _exprs: Vec<datafusion::logical_expr::Expr>,
        _inputs: Vec<LogicalPlan>,
    ) -> datafusion::common::Result<Self> {
        Ok(self.clone())
    }
}

/// Encodes [`GqeRecursiveQuery`] and [`GqeWorkTableScan`] for the Substrait producer (the detail of
/// their extension relations); every other extension node is an error, as with DataFusion's
/// default registry.
#[derive(Debug, Default)]
pub struct GqeSerializerRegistry;

impl datafusion::logical_expr::registry::SerializerRegistry for GqeSerializerRegistry {
    fn serialize_logical_plan(
        &self,
        node: &dyn datafusion::logical_expr::UserDefinedLogicalNode,
    ) -> datafusion::common::Result<Vec<u8>> {
        use prost::Message;
        if let Some(r) = node.as_any().downcast_ref::<GqeRecursiveQuery>() {
            let message =
                RecursiveQueryExtension { name: r.name.clone(), is_distinct: r.is_distinct, id: r.id };
            return Ok(message.encode_to_vec());
        }
        if let Some(w) = node.as_any().downcast_ref::<GqeWorkTableScan>() {
            return Ok(WorkTableExtension { name: w.name.clone(), id: w.id }.encode_to_vec());
        }
        datafusion::common::not_impl_err!("GQE cannot serialize the extension node {}", node.name())
    }

    fn deserialize_logical_plan(
        &self,
        name: &str,
        _bytes: &[u8],
    ) -> datafusion::common::Result<std::sync::Arc<dyn datafusion::logical_expr::UserDefinedLogicalNode>> {
        datafusion::common::not_impl_err!("GQE does not deserialize the extension node {name}")
    }
}

/// The plan that GQE receives for `plan` (the end of [`crate::validate::gqe_plan`]): every
/// `RecursiveQuery` becomes a [`GqeRecursiveQuery`] and every scan of its work table a
/// [`GqeWorkTableScan`] (with a projection for a projected scan), and in every recursive term each
/// `Sort` with a fetch orders also by all of its output columns (rule F27-T). A plan without a
/// recursive query is returned unchanged.
pub fn lower_recursive_queries(plan: LogicalPlan) -> datafusion::common::Result<LogicalPlan> {
    let mut has = false;
    plan.apply_with_subqueries(|node| {
        has = matches!(node, LogicalPlan::RecursiveQuery(_));
        Ok(if has { TreeNodeRecursion::Stop } else { TreeNodeRecursion::Continue })
    })?;
    if !has {
        return Ok(plan);
    }
    let mut env = Vec::new();
    let mut ids = Ids::default();
    let lowered = lower(plan, &mut env, &mut ids, false)?;
    // The lowering left no recursion or work table for DataFusion's producer.
    let mut left = None;
    lowered.apply_with_subqueries(|node| {
        left = match node {
            LogicalPlan::RecursiveQuery(r) => Some(format!("the recursive query {}", r.name)),
            LogicalPlan::TableScan(scan) => work_table_name(scan).map(|n| format!("the work table {n}")),
            _ => None,
        };
        Ok(if left.is_some() { TreeNodeRecursion::Stop } else { TreeNodeRecursion::Continue })
    })?;
    match left {
        Some(what) => datafusion::common::plan_err!("GQE cannot lower {what} of a recursive CTE"),
        None => Ok(lowered),
    }
}

/// [`lower_recursive_queries`] of one plan; `env` holds the work tables in scope (innermost last),
/// `in_recursive_term` whether F27-T applies.
/// The ids of the recursive queries of one plan: equal queries (up to the numbers of generated
/// names) share one id, so that GQE evaluates them once.
#[derive(Default)]
struct Ids {
    by_key: std::collections::HashMap<String, u32>,
}

impl Ids {
    fn of(&mut self, query: &datafusion::logical_expr::RecursiveQuery) -> u32 {
        // The indented display with schemas: every node with its expressions and output types
        // (the Debug text prints metadata maps in hash order). A VALUES list is displayed
        // truncated, so a query with one is never shared.
        let plan = LogicalPlan::RecursiveQuery(query.clone());
        let mut has_values = false;
        let _ = plan.apply_with_subqueries(|node| {
            has_values |= matches!(node, LogicalPlan::Values(_));
            Ok(TreeNodeRecursion::Continue)
        });
        if has_values {
            let id = self.by_key.len() as u32;
            self.by_key.insert(format!("values#{id}"), id);
            return id;
        }
        let key = canonical(&format!("{}", plan.display_indent_schema()));
        let next = self.by_key.len() as u32;
        *self.by_key.entry(key).or_insert(next)
    }
}

/// `text` with the numbers of generated names (DataFusion's `__correlated_sq_30`,
/// `__scalar_sq_4`, `__common_expr_2`, GQE's `__gqe_mark_5_k0`, ...: the first digits of a word
/// that starts with `__`) replaced by their order of first appearance per prefix: two references
/// to one CTE are planned separately and differ only in these numbers.
fn canonical(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut seen: std::collections::HashMap<(String, String), usize> = Default::default();
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let starts = bytes[i] == b'_'
            && bytes.get(i + 1) == Some(&b'_')
            && (i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_'));
        if !starts {
            let c = text[i..].chars().next().unwrap_or_else(|| unreachable!());
            out.push(c);
            i += c.len_utf8();
            continue;
        }
        let mut j = i + 2;
        while j < bytes.len() && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
            j += 1;
        }
        let word = &text[i..j];
        match word.find(|c: char| c.is_ascii_digit()) {
            Some(d) => {
                let e = word[d..].find(|c: char| !c.is_ascii_digit()).map_or(word.len(), |e| d + e);
                let key = (word[..d].to_string(), word[d..e].to_string());
                let n = seen.len();
                let n = *seen.entry(key).or_insert(n);
                out.push_str(&word[..d]);
                out.push('#');
                out.push_str(&n.to_string());
                out.push_str(&word[e..]);
            }
            None => out.push_str(word),
        }
        i = j;
    }
    out
}

fn lower(
    plan: LogicalPlan,
    env: &mut Vec<(String, u32)>,
    ids: &mut Ids,
    in_recursive_term: bool,
) -> datafusion::common::Result<LogicalPlan> {
    use datafusion::common::tree_node::Transformed;
    use datafusion::logical_expr::{Extension, Projection, Sort};
    let next = ids;
    match plan {
        LogicalPlan::RecursiveQuery(r) => {
            let id = next.of(&r);
            // The static term cannot read the query's own work table.
            let static_term = lower(unwrap(r.static_term), env, next, in_recursive_term)?;
            env.push((r.name.clone(), id));
            let recursive_term = lower(unwrap(r.recursive_term), env, next, true);
            env.pop();
            let recursive_term = recursive_term?;
            let static_fields = static_term.schema().fields();
            let recursive_fields = recursive_term.schema().fields();
            if static_fields.len() != recursive_fields.len()
                || static_fields.iter().zip(recursive_fields.iter()).any(|(s, r)| s.data_type() != r.data_type())
            {
                return datafusion::common::plan_err!(
                    "GQE requires the static and recursive terms of the recursive CTE {} to have the \
                     same column types",
                    r.name
                );
            }
            let node = GqeRecursiveQuery {
                name: r.name,
                id,
                is_distinct: r.is_distinct,
                static_term,
                recursive_term,
            };
            Ok(LogicalPlan::Extension(Extension { node: std::sync::Arc::new(node) }))
        }
        LogicalPlan::TableScan(scan) if work_table_name(&scan).is_some() => {
            let name = scan.table_name.table().to_string();
            let Some(&(_, id)) = env.iter().rev().find(|(n, _)| *n == name) else {
                return datafusion::common::plan_err!(
                    "GQE cannot bind the work table {name} to its recursive CTE"
                );
            };
            if !scan.filters.is_empty() || scan.fetch.is_some() {
                return datafusion::common::plan_err!(
                    "GQE does not scan the work table {name} with filters or a fetch"
                );
            }
            let full = datafusion::common::DFSchema::try_from_qualified_schema(
                scan.table_name.clone(),
                scan.source.schema().as_ref(),
            )?;
            let leaf = LogicalPlan::Extension(Extension {
                node: std::sync::Arc::new(GqeWorkTableScan {
                    name,
                    id,
                    schema: std::sync::Arc::new(full),
                }),
            });
            match &scan.projection {
                None => Ok(leaf),
                Some(indices) => {
                    let exprs = indices
                        .iter()
                        .map(|i| {
                            datafusion::logical_expr::Expr::Column(datafusion::common::Column::from(
                                leaf.schema().qualified_field(*i),
                            ))
                        })
                        .collect();
                    Ok(LogicalPlan::Projection(Projection::try_new(exprs, std::sync::Arc::new(leaf))?))
                }
            }
        }
        LogicalPlan::Sort(sort) if in_recursive_term && sort.fetch.is_some() => {
            let input = lower(unwrap(sort.input), env, next, in_recursive_term)?;
            let mut expr = sort.expr;
            // F27-T: a total order on the row values, so that every evaluation over one multiset
            // keeps the same rows.
            for column in input.schema().columns() {
                let present = expr.iter().any(|e| matches!(&e.expr, datafusion::logical_expr::Expr::Column(c) if *c == column));
                if !present {
                    expr.push(datafusion::logical_expr::SortExpr::new(
                        datafusion::logical_expr::Expr::Column(column),
                        true,
                        false,
                    ));
                }
            }
            Ok(LogicalPlan::Sort(Sort { expr, input: std::sync::Arc::new(input), fetch: sort.fetch }))
        }
        LogicalPlan::Limit(limit) if in_recursive_term && !limit_over_sort(&limit.input) => {
            datafusion::common::plan_err!(
                "GQE does not plan a LIMIT without ORDER BY inside a recursive CTE: its \
                 evaluations could keep different rows"
            )
        }
        other => {
            let plan = other
                .map_children(|child| lower(child, env, next, in_recursive_term).map(Transformed::yes))?
                .data;
            Ok(plan
                .map_subqueries(|sub| lower(sub, env, next, in_recursive_term).map(Transformed::yes))?
                .data)
        }
    }
}

/// Whether a LIMIT's input is a sort with a fetch, through projections and aliases.
fn limit_over_sort(plan: &LogicalPlan) -> bool {
    match plan {
        LogicalPlan::Sort(s) => s.fetch.is_some(),
        LogicalPlan::Projection(p) => limit_over_sort(&p.input),
        LogicalPlan::SubqueryAlias(a) => limit_over_sort(&a.input),
        _ => false,
    }
}

fn unwrap(plan: std::sync::Arc<LogicalPlan>) -> LogicalPlan {
    std::sync::Arc::unwrap_or_clone(plan)
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::sql::sqlparser::dialect::GenericDialect;
    use datafusion::sql::sqlparser::parser::Parser;

    fn named(sql: &str) -> Option<String> {
        let statements = Parser::parse_sql(&GenericDialect {}, sql).unwrap();
        name_cte_columns(&statements[0]).map(|s| s.to_string())
    }

    #[test]
    fn names_static_and_recursive_terms() {
        let out = named(
            "WITH RECURSIVE r (a, b) AS (SELECT 1, x FROM t UNION ALL SELECT a + 1, b FROM r) \
             SELECT * FROM r",
        )
        .unwrap();
        assert!(out.contains("SELECT 1 AS a, x AS b FROM t UNION ALL SELECT a + 1 AS a, b AS b FROM r"), "{out}");
    }

    #[test]
    fn leaves_ambiguous_clauses() {
        // GROUP BY x names the input column x; aliasing y AS x would change it.
        assert_eq!(named("WITH c (x) AS (SELECT y FROM t GROUP BY x) SELECT * FROM c"), None);
        // ORDER BY f names the old alias f.
        assert_eq!(named("WITH c (g) AS (SELECT y AS f FROM t ORDER BY f) SELECT * FROM c"), None);
        // A wildcard or another number of items.
        assert_eq!(named("WITH c (g) AS (SELECT * FROM t) SELECT * FROM c"), None);
        assert_eq!(named("WITH c (g, h) AS (SELECT y FROM t) SELECT * FROM c"), None);
        // Qualified group keys do not resolve aliases.
        assert!(named("WITH c (f) AS (SELECT l.k FROM t AS l GROUP BY l.k) SELECT * FROM c").is_some());
    }
}
