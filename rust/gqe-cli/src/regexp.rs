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

//! F21a: `regexp_replace(s, pattern, replacement[, 'g'])` for the patterns whose DuckDB 1.5.6
//! (RE2) and cuDF 26.10 (`cudf::strings::replace_re`, `replace_with_backrefs`) results are the
//! same on every input. GQE evaluates them on the GPU; every other call is left as written, so the
//! server refuses it exactly as before F21a.
//!
//! The closed grammar (design note `F21-MLFE-REGEXP.md`, r2 after Codex F21a r1):
//! - the pattern, the replacement and the flags are literals; the flags are absent or exactly `g`;
//! - the pattern is printable ASCII of at most 128 bytes and a sequence of items: an atom with at
//!   most one greedy quantifier `*`, `+` or `?`, or a group `(...)` / `(?:...)` of such atoms (one
//!   level, no alternation, not empty) that is unquantified, except that (F43a) a non-capturing
//!   group may carry a greedy `?` in a pattern anchored at both ends; an atom is a literal
//!   character (not one of `\ . ^ $ | ? * + ( ) [ ] { } < >`), an escaped character of
//!   `. \ ^ $ | ? * + ( ) [ ] { } / -`, `.`, or a class `[...]` or `[^...]` of literal characters
//!   and ranges (no `[`, `]` or `\` inside, `-` only first or last, a non-empty range);
//! - deterministic, unless anchored at both ends (F43a, below): no quantified atom shares a
//!   character with what can follow it (the atoms up to the first one that cannot match the empty
//!   string), so RE2's leftmost-first match and cuDF's match are the one path of the leftmost
//!   start;
//! - F43a (experiment/design/F43-HARD-SINGLES.md, ClickBench q28): a pattern anchored at both
//!   ends (`^` first and an unescaped `$` last) needs no determinism, and a non-capturing group
//!   whose body cannot match the empty string may carry a greedy `?` there. Such a pattern matches
//!   the whole string or nothing, so the match is the same in both engines; the only choice left
//!   is the capture of a back-reference, which RE2 and cuDF's Pike VM (`reprog_device::extract`:
//!   priority-ordered threads, a greedy `?` tries its operand first, the first thread at an
//!   instruction keeps its captures) both take by leftmost-first priority;
//! - `^` only first, `$` only last; GQE passes `$` as cuDF's `\Z` (cuDF's `$` also matches before
//!   a final newline, RE2's only at the end of the text);
//! - the pattern cannot match the empty string (DuckDB inserts at every position then);
//! - without `g` the pattern starts with `^`, so it matches at most once (DuckDB replaces the first
//!   match, `replace_with_backrefs` every match);
//! - the replacement is a literal without `\` and `$`, or exactly `\n` for a capture group
//!   1 <= n <= 9 of the pattern that cannot match the empty string.
//!
//! Facts behind it: in both engines `.` matches every character but `\n`, `[^...]` also matches
//! `\n`, classes and `.` work on code points, `^` without the multi-line mode matches only at the
//! start, and a NULL input gives NULL.

use std::any::Any;
use std::sync::Arc;

use datafusion::arrow::datatypes::DataType;
use datafusion::common::tree_node::{Transformed, TreeNode};
use datafusion::common::{Result, ScalarValue, plan_err};
use datafusion::logical_expr::expr::ScalarFunction;
use datafusion::logical_expr::expr_rewriter::NamePreserver;
use datafusion::logical_expr::{
    ColumnarValue, Expr, LogicalPlan, ScalarFunctionArgs, ScalarUDF, ScalarUDFImpl, Signature,
    Volatility, lit,
};

/// `gqe_regexp_replace(s, pattern, replacement, max_count)`: `pattern` in cuDF's syntax (the
/// grammar above, `$` as `\Z`), `max_count` -1 (`g`) or 1.
pub const REGEXP_REPLACE: &str = "gqe_regexp_replace";

/// A call of the grammar, for GQE.
#[derive(Debug, PartialEq, Eq)]
pub struct Translation {
    /// The pattern in cuDF's syntax.
    pub pattern: String,
    pub replacement: String,
    /// -1: every match (`g`); 1: the first.
    pub max_count: i64,
}

/// The characters that an unescaped literal must not be.
const SPECIAL: &[u8] = b"\\.^$|?*+()[]{}<>";
/// The characters that may be escaped (a literal in RE2 and cuDF).
const ESCAPABLE: &[u8] = b".\\^$|?*+()[]{}/-";
/// The longest pattern admitted (Codex F21a r1: a bound before cuDF's regcomp).
pub const MAX_PATTERN_BYTES: usize = 128;

/// The code points an atom matches: ASCII ones by bit, all non-ASCII ones or none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct CharSet {
    ascii: u128,
    non_ascii: bool,
}

impl CharSet {
    fn byte(c: u8) -> Self {
        CharSet {
            ascii: 1u128 << c,
            non_ascii: false,
        }
    }

    fn union(self, other: CharSet) -> Self {
        CharSet {
            ascii: self.ascii | other.ascii,
            non_ascii: self.non_ascii || other.non_ascii,
        }
    }

    fn overlaps(self, other: CharSet) -> bool {
        self.ascii & other.ascii != 0 || (self.non_ascii && other.non_ascii)
    }

    /// Every code point but these (a negated class).
    fn complement(self) -> Self {
        CharSet {
            ascii: !self.ascii,
            non_ascii: true,
        }
    }
}

/// One atom with its quantifier.
struct Item {
    set: CharSet,
    quantifier: Option<u8>,
}

impl Item {
    fn nullable(&self) -> bool {
        matches!(self.quantifier, Some(b'*' | b'?'))
    }
}

struct Parser<'a> {
    pattern: &'a [u8],
    position: usize,
    items: Vec<Item>,
    /// Per capture group: whether it can match the empty string.
    groups: Vec<bool>,
    /// F43a: whether a non-capturing group carries `?` (admitted only when anchored at both ends).
    optional_group: bool,
}

impl Parser<'_> {
    fn peek(&self) -> Option<u8> {
        self.pattern.get(self.position).copied()
    }

    /// The items up to the end of the pattern (outside groups), its final `$` or the `)` of the
    /// group (`in_group`); whether they can all match the empty string.
    fn sequence(&mut self, in_group: bool) -> Option<bool> {
        let mut nullable = true;
        let mut items = 0;
        while let Some(c) = self.peek() {
            match c {
                b')' if in_group => break,
                b')' => return None,
                // Only the last character of the pattern, outside a group.
                b'$' if !in_group && self.position + 1 == self.pattern.len() => break,
                b'(' if !in_group => {
                    self.position += 1;
                    let capture = match self.pattern[self.position..].starts_with(b"?:") {
                        true => {
                            self.position += 2;
                            None
                        }
                        false => {
                            self.groups.push(false);
                            Some(self.groups.len() - 1)
                        }
                    };
                    let group_nullable = self.sequence(true)?;
                    if self.peek() != Some(b')') {
                        return None;
                    }
                    self.position += 1;
                    // F43a: a greedy `?` on a non-capturing group with a non-empty body, which
                    // `translate` admits only in a pattern anchored at both ends.
                    let optional =
                        capture.is_none() && !group_nullable && self.peek() == Some(b'?');
                    if optional {
                        self.position += 1;
                        self.optional_group = true;
                    }
                    // No other quantified groups (Codex F21a r1): their repetitions can be
                    // ambiguous.
                    if matches!(self.peek(), Some(b'*' | b'+' | b'?' | b'{')) {
                        return None;
                    }
                    if let Some(index) = capture {
                        self.groups[index] = group_nullable;
                    }
                    nullable &= group_nullable || optional;
                }
                _ => {
                    let set = self.atom()?;
                    let quantifier = match self.peek() {
                        Some(q @ (b'*' | b'+' | b'?')) => {
                            self.position += 1;
                            Some(q)
                        }
                        _ => None,
                    };
                    if matches!(self.peek(), Some(b'*' | b'+' | b'?' | b'{')) {
                        return None;
                    }
                    let item = Item { set, quantifier };
                    nullable &= item.nullable();
                    self.items.push(item);
                }
            }
            items += 1;
        }
        if in_group && items == 0 {
            return None;
        }
        Some(nullable)
    }

    /// One atom: a literal, an escaped character, `.` or a class.
    fn atom(&mut self) -> Option<CharSet> {
        let c = self.peek()?;
        self.position += 1;
        match c {
            b'[' => self.class(),
            // Every code point but `\n`.
            b'.' => Some(CharSet::byte(b'\n').complement()),
            b'\\' => {
                let escaped = self.peek()?;
                self.position += 1;
                ESCAPABLE.contains(&escaped).then(|| CharSet::byte(escaped))
            }
            c if SPECIAL.contains(&c) => None,
            c => Some(CharSet::byte(c)),
        }
    }

    /// A class after its `[`, up to and including its `]`.
    fn class(&mut self) -> Option<CharSet> {
        let negated = self.peek() == Some(b'^');
        if negated {
            self.position += 1;
        }
        let mut set = CharSet::default();
        let mut members = 0;
        loop {
            let c = self.peek()?;
            self.position += 1;
            match c {
                b']' if members > 0 => {
                    return Some(match negated {
                        true => set.complement(),
                        false => set,
                    });
                }
                b'[' | b']' | b'\\' => return None,
                b'-' => {
                    // A literal only first or last.
                    if members > 0 && self.peek() != Some(b']') {
                        return None;
                    }
                    set = set.union(CharSet::byte(c));
                }
                _ => {
                    let mut high = c;
                    if self.peek() == Some(b'-')
                        && self.pattern.get(self.position + 1) != Some(&b']')
                    {
                        high = *self.pattern.get(self.position + 1)?;
                        if matches!(high, b'[' | b']' | b'\\' | b'-') || high < c {
                            return None;
                        }
                        self.position += 2;
                    }
                    for b in c..=high {
                        set = set.union(CharSet::byte(b));
                    }
                }
            }
            members += 1;
        }
    }

    /// Whether the pattern is deterministic (Codex F21a r1): no quantified atom overlaps what can
    /// follow it, the atoms up to and including the first one that cannot match the empty string.
    /// Then every input character decides whether a quantifier repeats or the pattern continues,
    /// so a start position has one path, and RE2's leftmost-first match (greedy, the longest of
    /// that path) is cuDF's leftmost-longest one.
    fn deterministic(&self) -> bool {
        self.items.iter().enumerate().all(|(i, item)| {
            item.quantifier.is_none() || {
                let mut follow = CharSet::default();
                for next in &self.items[i + 1..] {
                    follow = follow.union(next.set);
                    if !next.nullable() {
                        break;
                    }
                }
                !item.set.overlaps(follow)
            }
        })
    }
}

/// The translation of a call with these literals, if it is in the grammar.
pub fn translate(pattern: &str, replacement: &str, flags: Option<&str>) -> Option<Translation> {
    let bytes = pattern.as_bytes();
    if bytes.is_empty()
        || bytes.len() > MAX_PATTERN_BYTES
        || !bytes.iter().all(|b| (0x20..=0x7e).contains(b))
    {
        return None;
    }
    let anchored = bytes[0] == b'^';
    let mut parser = Parser {
        pattern: bytes,
        position: usize::from(anchored),
        items: vec![],
        groups: vec![],
        optional_group: false,
    };
    if parser.sequence(false)? {
        return None;
    }
    // The parser stops before `$` only at the last character, outside a group, unescaped.
    let end_anchored = parser.position + 1 == bytes.len();
    if !(anchored && end_anchored) && (parser.optional_group || !parser.deterministic()) {
        return None;
    }
    let max_count = match flags {
        None if anchored => 1,
        Some("g") => -1,
        _ => return None,
    };
    if replacement.contains(['\\', '$']) {
        let r = replacement.as_bytes();
        let group = match r {
            [b'\\', n @ b'1'..=b'9'] => usize::from(n - b'0'),
            _ => return None,
        };
        // An existing group that cannot match the empty string.
        if parser.groups.get(group - 1) != Some(&false) {
            return None;
        }
    }
    let pattern = match pattern.strip_suffix('$') {
        // The parser admits `$` only as the last character, unescaped.
        Some(body) if end_anchored => format!("{body}\\Z"),
        _ => pattern.to_string(),
    };
    Some(Translation {
        pattern,
        replacement: replacement.to_string(),
        max_count,
    })
}

/// Whether the cuDF pattern `pattern` ends with the end anchor `\Z`: a `Z` after an odd number of
/// backslashes (after an even number, the backslashes are escaped literals and `Z` is a literal).
pub fn ends_with_end_anchor(pattern: &str) -> bool {
    let Some(body) = pattern.strip_suffix('Z') else {
        return false;
    };
    body.bytes().rev().take_while(|&b| b == b'\\').count() % 2 == 1
}

/// A string literal, if `e` is one.
fn string_literal(e: &Expr) -> Option<&str> {
    match e {
        Expr::Literal(
            ScalarValue::Utf8(Some(s))
            | ScalarValue::LargeUtf8(Some(s))
            | ScalarValue::Utf8View(Some(s)),
            _,
        ) => Some(s),
        _ => None,
    }
}

/// The GQE form of `e`, if it is a `regexp_replace` of the grammar.
fn lower_call(e: Expr) -> Result<Transformed<Expr>> {
    let Expr::ScalarFunction(call) = &e else {
        return Ok(Transformed::no(e));
    };
    if call.name() != "regexp_replace" {
        return Ok(Transformed::no(e));
    }
    let translation = match call.args.as_slice() {
        [_, pattern, replacement] => string_literal(pattern)
            .zip(string_literal(replacement))
            .and_then(|(p, r)| translate(p, r, None)),
        [_, pattern, replacement, flags] => match (
            string_literal(pattern),
            string_literal(replacement),
            string_literal(flags),
        ) {
            (Some(p), Some(r), Some(f)) => translate(p, r, Some(f)),
            _ => None,
        },
        _ => None,
    };
    let Some(translation) = translation else {
        return Ok(Transformed::no(e));
    };
    let input = call.args[0].clone();
    Ok(Transformed::yes(Expr::ScalarFunction(
        ScalarFunction::new_udf(
            Arc::new(regexp_replace_udf()),
            vec![
                input,
                lit(translation.pattern),
                lit(translation.replacement),
                lit(translation.max_count),
            ],
        ),
    )))
}

/// Replaces every `regexp_replace` of the grammar in `plan` (and its subqueries) by
/// [`REGEXP_REPLACE`], keeping the output names.
pub fn lower_regexp_replace(plan: LogicalPlan) -> Result<LogicalPlan> {
    plan.transform_up_with_subqueries(|node| {
        let preserver = NamePreserver::new(&node);
        node.map_expressions(|e| {
            let saved = preserver.save(&e);
            Ok(e.transform_up(lower_call)?
                .update_data(|e| saved.restore(e)))
        })
    })
    .map(|t| t.data)
}

/// Rejects a statement that calls [`REGEXP_REPLACE`]: only the lowering may (its pattern is not
/// checked again here).
pub fn check_statement_functions(
    statement: &datafusion::sql::sqlparser::ast::Statement,
) -> Result<()> {
    use datafusion::sql::sqlparser::ast::{Expr as SqlExpr, ObjectNamePart, visit_expressions};
    use std::ops::ControlFlow;
    let found = visit_expressions(statement, |expr| match expr {
        SqlExpr::Function(f) => {
            let name = match f.name.0.last() {
                Some(ObjectNamePart::Identifier(ident)) => ident.value.to_ascii_lowercase(),
                Some(part) => part.to_string().to_ascii_lowercase(),
                None => String::new(),
            };
            match name.ends_with(REGEXP_REPLACE) {
                true => ControlFlow::Break(()),
                false => ControlFlow::Continue(()),
            }
        }
        _ => ControlFlow::Continue(()),
    });
    match found {
        ControlFlow::Break(()) => plan_err!("GQE plans {REGEXP_REPLACE} only for regexp_replace"),
        ControlFlow::Continue(()) => Ok(()),
    }
}

/// [`REGEXP_REPLACE`] (DataFusion evaluation for the test server: DataFusion's regexp_replace of
/// the written pattern; GQE evaluates it in eval.cpp).
#[derive(Debug, PartialEq, Eq, Hash)]
pub struct RegexpReplaceFunction {
    signature: Signature,
}

impl ScalarUDFImpl for RegexpReplaceFunction {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn name(&self) -> &str {
        REGEXP_REPLACE
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, arg_types: &[DataType]) -> Result<DataType> {
        Ok(arg_types.first().cloned().unwrap_or(DataType::Utf8))
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> Result<ColumnarValue> {
        use datafusion::common::exec_err;
        let literal = |i: usize| match args.args.get(i) {
            Some(ColumnarValue::Scalar(s)) => Some(s.clone()),
            _ => None,
        };
        let (Some(ScalarValue::Utf8(Some(pattern))), Some(replacement), Some(max_count)) =
            (literal(1), literal(2), literal(3))
        else {
            return exec_err!("{REGEXP_REPLACE} takes literal parameters");
        };
        // Back to the written form: cuDF's `\Z` is RE2's (and Rust's) `$`; an escaped backslash
        // before a final `Z` is not the anchor (Codex F21a r1).
        let written = match ends_with_end_anchor(&pattern) {
            true => format!("{}$", &pattern[..pattern.len() - 2]),
            false => pattern,
        };
        let mut arguments = vec![
            args.args[0].clone(),
            ColumnarValue::Scalar(ScalarValue::Utf8(Some(written))),
            ColumnarValue::Scalar(replacement),
        ];
        if max_count == ScalarValue::Int64(Some(-1)) {
            arguments.push(ColumnarValue::Scalar(ScalarValue::Utf8(Some("g".into()))));
        }
        let function = datafusion::functions::regex::regexp_replace();
        let arg_fields = arguments
            .iter()
            .enumerate()
            .map(|(i, a)| {
                Arc::new(datafusion::arrow::datatypes::Field::new(
                    format!("a{i}"),
                    a.data_type(),
                    true,
                ))
            })
            .collect();
        function.invoke_with_args(ScalarFunctionArgs {
            args: arguments,
            arg_fields,
            number_rows: args.number_rows,
            return_field: args.return_field,
            config_options: args.config_options,
        })
    }
}

/// The function, for `functions::register_gqe_functions` and the lowering.
pub fn regexp_replace_udf() -> ScalarUDF {
    ScalarUDF::new_from_impl(RegexpReplaceFunction {
        signature: Signature::any(4, Volatility::Immutable),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ok(pattern: &str, replacement: &str, flags: Option<&str>) -> Translation {
        translate(pattern, replacement, flags)
            .unwrap_or_else(|| panic!("{pattern:?} {replacement:?} {flags:?} refused"))
    }

    #[test]
    fn the_targets_are_in_the_grammar() {
        // Prod-DS query_24, query_60, query_94.
        assert_eq!(
            ok("[^0-9-]", "", Some("g")),
            Translation {
                pattern: "[^0-9-]".into(),
                replacement: "".into(),
                max_count: -1
            }
        );
        // A back-reference with `$`, which becomes cuDF's `\Z`.
        assert_eq!(
            ok(r"^https?://([^/]+)/[a-z]*$", r"\1", None),
            Translation {
                pattern: r"^https?://([^/]+)/[a-z]*\Z".into(),
                replacement: r"\1".into(),
                max_count: 1
            }
        );
        assert_eq!(ok(r"^C:\\Z", "_", None).pattern, r"^C:\\Z");
        assert_eq!(ok("a+b", "", Some("g")).pattern, "a+b");
        assert_eq!(ok("[0-9]+[a-w]?x", "", Some("g")).pattern, "[0-9]+[a-w]?x");
        // MLFE uc03.
        assert_eq!(ok("[^a-z0-9_]+", "_", Some("g")).max_count, -1);
        assert_eq!(ok(r"a\$", "", Some("g")).pattern, r"a\$");
        assert_eq!(ok("[-a]b", "x", Some("g")).pattern, "[-a]b");
    }

    /// F43a: a pattern anchored at both ends matches the whole string or nothing, so it needs no
    /// determinism, and a non-capturing group with a non-empty body may be optional (`?`).
    #[test]
    fn patterns_anchored_at_both_ends() {
        // ClickBench q28.
        assert_eq!(
            ok(r"^https?://(?:www\.)?([^/]+)/.*$", r"\1", None),
            Translation {
                pattern: r"^https?://(?:www\.)?([^/]+)/.*\Z".into(),
                replacement: r"\1".into(),
                max_count: 1
            }
        );
        // A greedy capture whose `.` overlaps what follows it.
        assert_eq!(ok("^(.+)/.*$", r"\1", None).pattern, r"^(.+)/.*\Z");
        assert_eq!(ok("^a?a$", "", None).pattern, r"^a?a\Z");
        assert_eq!(ok("^[0-9]*[0-9]$", "x", Some("g")).max_count, -1);
        assert_eq!(ok("^(?:ab)?c$", "", Some("g")).pattern, r"^(?:ab)?c\Z");
        assert_eq!(ok("^(?:a?b)?(c)$", r"\1", None).pattern, r"^(?:a?b)?(c)\Z");
        // F43a review: a greedy capture before an optional group (DuckDB: `xab` of `xabb`).
        assert_eq!(
            ok("^(.+)(?:ab)?b$", r"\1", None).pattern,
            r"^(.+)(?:ab)?b\Z"
        );
    }

    #[test]
    fn the_end_anchor_is_an_unescaped_backslash_z() {
        assert!(ends_with_end_anchor(r"a\Z"));
        assert!(ends_with_end_anchor(r"a\\\Z"));
        assert!(!ends_with_end_anchor(r"^C:\\Z"));
        assert!(!ends_with_end_anchor("aZ"));
        assert!(!ends_with_end_anchor(r"a\Zb"));
    }

    #[test]
    fn everything_else_is_refused() {
        for (pattern, replacement, flags) in [
            // Flags other than g; no g without ^.
            ("a", "", Some("i")),
            ("a", "", Some("gi")),
            ("a", "", None),
            // Patterns that can match the empty string.
            ("a*", "", Some("g")),
            ("^", "", Some("g")),
            ("(?:a?)", "", Some("g")),
            ("^a?$", "", Some("g")),
            // Features outside the grammar.
            ("a|b", "", Some("g")),
            (r"\d", "", Some("g")),
            (r"\w+", "", Some("g")),
            ("a*?", "", Some("g")),
            ("a{2}", "", Some("g")),
            ("((a))", "", Some("g")),
            ("()", "", Some("g")),
            ("[[:alpha:]]", "", Some("g")),
            ("[a-]b]", "", Some("g")),
            ("[z-a]", "", Some("g")),
            ("[a-z-0]", "", Some("g")),
            ("[]", "", Some("g")),
            (r"[\]]", "", Some("g")),
            ("a$b", "", Some("g")),
            ("(a$)", "", Some("g")),
            ("a^", "", Some("g")),
            ("ä", "", Some("g")),
            ("a\tb", "", Some("g")),
            ("<a>", "", Some("g")),
            ("a]", "", Some("g")),
            ("", "", Some("g")),
            // Replacements: only a literal or \n of an unquantified group.
            ("(a)", r"\2", Some("g")),
            ("(a)?b", r"\1", Some("g")),
            ("(a)+", r"\1", Some("g")),
            ("(?:a)", r"\1", Some("g")),
            ("(a)", r"\0", Some("g")),
            ("(a)", r"x\1", Some("g")),
            ("(a)", "$1", Some("g")),
            ("a", r"\\", Some("g")),
            // Codex F21a r1: quantified groups, quantified atoms that overlap what follows them,
            // nullable referenced groups and overlong patterns.
            // F43a: only patterns anchored at both ends skip the determinism condition and may
            // have an optional group: not one anchored at one end only, an escaped final `$`, a
            // repeated group, a quantified capture group, a nullable optional body, a lazy `??`.
            (r"^https?://(?:www\.)?([^/]+)/", r"\1", None),
            (r"https?://(?:www\.)?([^/]+)/.*$", r"\1", Some("g")),
            (r"^a?a\$", "", None),
            ("^(?:ab)+c$", "", None),
            ("^(?:ab)*c$", "", None),
            ("^(ab)?c$", "", None),
            ("^(?:a?)?b$", "", None),
            ("^(?:ab)?$", "", None),
            ("^(?:ab)??c$", "", None),
            ("^(?:ab)?(c)?$", r"\1", None),
            ("^(?:(a)b)?c$", "", None),
            // F43a review: still no nullable referenced group, also anchored at both ends.
            ("^(.*)(?:ab)?b$", r"\1", None),
            ("24?(?:[0-9][0-9])+", "0", Some("g")),
            ("-?(?:[0-9]*,?)+[0-9]", "9", Some("g")),
            ("(?:ab)+", "", Some("g")),
            ("(?:ab)?c", "", Some("g")),
            ("[0-9]*[0-9]", "", Some("g")),
            ("a?a", "", Some("g")),
            ("a?b?a", "", Some("g")),
            ("x+.", "", Some("g")),
            ("[^/]+w", "", Some("g")),
            ("a*(a)", "", Some("g")),
            ("a*(?:b?a)", "", Some("g")),
            ("^(x?)y", r"\1", None),
            (&"a".repeat(129), "", Some("g")),
        ] {
            assert!(
                translate(pattern, replacement, flags).is_none(),
                "{pattern:?} {replacement:?} {flags:?} admitted"
            );
        }
    }
}
