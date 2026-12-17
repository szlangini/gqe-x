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
//! The closed grammar (design note `F21-MLFE-REGEXP.md`):
//! - the pattern, the replacement and the flags are literals; the flags are absent or exactly `g`;
//! - the pattern is printable ASCII and a sequence of items, each an atom with at most one greedy
//!   quantifier `*`, `+` or `?`; an atom is a literal character (not one of
//!   `\ . ^ $ | ? * + ( ) [ ] { } < >`), an escaped character of `. \ ^ $ | ? * + ( ) [ ] { } / -`,
//!   `.`, a class `[...]` or `[^...]` of literal characters and ranges (no `[`, `]` or `\` inside,
//!   `-` only first or last, a non-empty range), or a group `(...)` / `(?:...)` of such atoms (one
//!   level, no alternation, not empty);
//! - `^` only first, `$` only last; GQE passes `$` as cuDF's `\Z` (cuDF's `$` also matches before
//!   a final newline, RE2's only at the end of the text);
//! - the pattern cannot match the empty string (DuckDB inserts at every position then);
//! - without `g` the pattern starts with `^`, so it matches at most once (DuckDB replaces the first
//!   match, `replace_with_backrefs` every match);
//! - the replacement is a literal without `\` and `$`, or exactly `\n` for a capture group
//!   1 <= n <= 9 of the pattern that has no quantifier (an unmatched or repeated group).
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

struct Parser<'a> {
    pattern: &'a [u8],
    position: usize,
    /// Per capture group: whether it has a quantifier.
    groups: Vec<bool>,
}

impl Parser<'_> {
    fn peek(&self) -> Option<u8> {
        self.pattern.get(self.position).copied()
    }

    /// A sequence of items up to the end (or a `)` in a group); whether it can match empty.
    fn sequence(&mut self, in_group: bool) -> Option<bool> {
        let mut nullable = true;
        let mut items = 0;
        while let Some(c) = self.peek() {
            if c == b')' {
                if !in_group {
                    return None;
                }
                break;
            }
            if c == b'$' {
                // Only the last character of the pattern, outside a group.
                if in_group || self.position + 1 != self.pattern.len() {
                    return None;
                }
                break;
            }
            let (atom_nullable, group) = self.atom(in_group)?;
            let quantifier = match self.peek() {
                Some(q @ (b'*' | b'+' | b'?')) => {
                    self.position += 1;
                    if matches!(self.peek(), Some(b'*' | b'+' | b'?' | b'{')) {
                        return None;
                    }
                    Some(q)
                }
                Some(b'{') => return None,
                _ => None,
            };
            if let (Some(index), Some(_)) = (group, quantifier) {
                self.groups[index] = true;
            }
            nullable &= atom_nullable || matches!(quantifier, Some(b'*' | b'?'));
            items += 1;
        }
        if in_group && items == 0 {
            return None;
        }
        Some(nullable)
    }

    /// One atom; whether it can match empty, and its capture group.
    fn atom(&mut self, in_group: bool) -> Option<(bool, Option<usize>)> {
        let c = self.peek()?;
        self.position += 1;
        match c {
            b'(' => {
                if in_group {
                    return None;
                }
                let capture = if self.pattern[self.position..].starts_with(b"?:") {
                    self.position += 2;
                    None
                } else {
                    self.groups.push(false);
                    Some(self.groups.len() - 1)
                };
                let nullable = self.sequence(true)?;
                if self.peek() != Some(b')') {
                    return None;
                }
                self.position += 1;
                Some((nullable, capture))
            }
            b'[' => {
                self.class()?;
                Some((false, None))
            }
            b'.' => Some((false, None)),
            b'\\' => {
                let escaped = self.peek()?;
                self.position += 1;
                ESCAPABLE.contains(&escaped).then_some((false, None))
            }
            c if SPECIAL.contains(&c) => None,
            _ => Some((false, None)),
        }
    }

    /// A class after its `[`, up to and including its `]`.
    fn class(&mut self) -> Option<()> {
        if self.peek() == Some(b'^') {
            self.position += 1;
        }
        let mut members = 0;
        loop {
            let c = self.peek()?;
            self.position += 1;
            match c {
                b']' if members > 0 => return Some(()),
                b'[' | b']' | b'\\' => return None,
                b'-' => {
                    // A literal only first or last.
                    if members > 0 && self.peek() != Some(b']') {
                        return None;
                    }
                }
                _ => {
                    if self.peek() == Some(b'-')
                        && self.pattern.get(self.position + 1) != Some(&b']')
                    {
                        let high = *self.pattern.get(self.position + 1)?;
                        if matches!(high, b'[' | b']' | b'\\' | b'-') || high < c {
                            return None;
                        }
                        self.position += 2;
                    }
                }
            }
            members += 1;
        }
    }
}

/// The translation of a call with these literals, if it is in the grammar.
pub fn translate(pattern: &str, replacement: &str, flags: Option<&str>) -> Option<Translation> {
    let bytes = pattern.as_bytes();
    if bytes.is_empty() || !bytes.iter().all(|b| (0x20..=0x7e).contains(b)) {
        return None;
    }
    let anchored = bytes[0] == b'^';
    let mut parser = Parser {
        pattern: bytes,
        position: usize::from(anchored),
        groups: vec![],
    };
    if parser.sequence(false)? {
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
        if parser.groups.get(group - 1) != Some(&false) {
            return None;
        }
    }
    let pattern = match pattern.strip_suffix('$') {
        // The parser admits `$` only as the last character, unescaped.
        Some(body) if parser.position == bytes.len() - 1 => format!("{body}\\Z"),
        _ => pattern.to_string(),
    };
    Some(Translation {
        pattern,
        replacement: replacement.to_string(),
        max_count,
    })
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
        // Back to the written form: cuDF's `\Z` is RE2's (and Rust's) `$`.
        let written = match pattern.strip_suffix("\\Z") {
            Some(body) => format!("{body}$"),
            None => pattern,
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
        // ClickBench q28: `$` becomes cuDF's `\Z`.
        assert_eq!(
            ok(r"^https?://(?:www\.)?([^/]+)/.*$", r"\1", None),
            Translation {
                pattern: r"^https?://(?:www\.)?([^/]+)/.*\Z".into(),
                replacement: r"\1".into(),
                max_count: 1
            }
        );
        // MLFE uc03.
        assert_eq!(ok("[^a-z0-9_]+", "_", Some("g")).max_count, -1);
        assert_eq!(ok(r"a\$", "", Some("g")).pattern, r"a\$");
        assert_eq!(ok("[-a]b", "x", Some("g")).pattern, "[-a]b");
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
        ] {
            assert!(
                translate(pattern, replacement, flags).is_none(),
                "{pattern:?} {replacement:?} {flags:?} admitted"
            );
        }
    }
}
