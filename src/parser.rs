// SPDX-License-Identifier: AGPL-3.0-only
use crate::ast::*;
use crate::error::{HarmonyDisruption, Result};
use std::cell::RefCell;
use std::collections::{BTreeMap, HashSet};

/// The functions a program has defined so far, by name.
pub type Functions = BTreeMap<String, Function>;

thread_local! {
    /// The functions in scope while a program is being parsed. `parse_expr`
    /// is recursive and called from many places, so the table travels here
    /// rather than through every signature; it is set for the length of one
    /// `parse_rho_program` and holds, while a definition is being read, only
    /// the definitions before it — which is what rules recursion out.
    static FUNCTIONS: RefCell<Functions> = const { RefCell::new(BTreeMap::new()) };
}

fn with_functions<T>(functions: Functions, f: impl FnOnce() -> T) -> T {
    let previous = FUNCTIONS.with(|cell| cell.replace(functions));
    let result = f();
    FUNCTIONS.with(|cell| cell.replace(previous));
    result
}

fn function_named(name: &str) -> Option<Function> {
    FUNCTIONS.with(|cell| cell.borrow().get(name).cloned())
}

/// Validate allowed RHO symbols and character set
pub fn validate_symbols(input: &str) -> Result<()> {
    let code_only = remove_comments(input);

    let allowed_unicode: HashSet<char> = [
        '◯', '□', '▷', '▽', '△', '◇', '◈', '⍳', '⍋', '⍒', '⍀', '◐', '⌽', '⍴', '⍉', '↑', '↓', '⌷', '~', '?', '+', '-', '×', '*', '/', '^', '⌈', '⌊', '|', '→', '⇒', '<', '>', '=', ':', '{', '}', '$', '&', '!',
        '(', ')', '[', ']', ';', ',', '.', ' ', '\t', '\r', '\n', '_', '𝜏', 'τ'
    ].iter().cloned().collect();

    for (line_idx, line) in code_only.lines().enumerate() {
        let line_num = line_idx + 1;
        // The column counts characters, not bytes: a glyph before the fault
        // took three bytes and pushed the caret off by two.
        for (col_idx, ch) in line.chars().enumerate() {
            let col_num = col_idx + 1;

            if ch.is_ascii_alphanumeric() {
                continue;
            }

            if !allowed_unicode.contains(&ch) {
                return Err(HarmonyDisruption::GlyphErr {
                    symbol: ch.to_string(),
                    line: line_num,
                    column: col_num,
                });
            }
        }
    }
    Ok(())
}

/// Check for forbidden control flow keywords (for, while, if, etc.)
pub fn check_forbidden_keywords(input: &str) -> Result<()> {
    let forbidden = ["for", "while", "if", "else", "function", "fn", "var", "let", "const", "class", "return"];
    let code_only = remove_comments(input);

    // Whole names only: trimming the letters out of a word refused `for2`
    // and `if_x` as though they were `for` and `if`.
    for (line_idx, line) in code_only.lines().enumerate() {
        let chars: Vec<char> = line.chars().collect();
        let mut k = 0;
        while k < chars.len() {
            if !(chars[k].is_ascii_alphanumeric() || chars[k] == '_') {
                k += 1;
                continue;
            }
            let start = k;
            while k < chars.len() && (chars[k].is_ascii_alphanumeric() || chars[k] == '_') {
                k += 1;
            }
            let word: String = chars[start..k].iter().collect();
            if forbidden.contains(&word.as_str()) {
                return Err(HarmonyDisruption::GlyphErr {
                    symbol: word,
                    line: line_idx + 1,
                    column: start + 1,
                });
            }
        }
    }
    Ok(())
}

/// Normalize ASCII symbol aliases to Unicode RHO topological symbols
pub fn normalize_ascii_aliases(input: &str) -> String {
    input
        // <.> before <>, and both before << and >>, so a scan is not read as a
        // fold and neither is read as two shifts.
        .replace("<.>", "◈")
        // The choice, `<?> C A B`. `?` is a prefix roll, so no `>` can
        // follow it in a program written before: the spelling meant nothing.
        .replace("<?>", "◐")
        // The greater and the lesser of two, spelled after the fold glyphs
        // `◇>` and `◇<` that mean the same thing.
        .replace(">.", "⌈")
        .replace("<.", "⌊")
        .replace("<>", "◇")
        // Grade up and down, and the walk: `<|X`, `>|X`, `\.0 XS → X {`.
        // Before `\` becomes ⍴ and before `<<`/`>>` become shifts.
        .replace("<|", "⍋")
        .replace(">|", "⍒")
        .replace("\\.", "⍀")
        // [] never appears in an address binding, which is always &[0x...].
        .replace("[]", "□")
        .replace("->", "→")
        .replace("=>", "⇒")
        .replace(">>", "▷")
        .replace("<<", "▽")
        .replace("#", "⍳")
        .replace("%", "⌽")
        .replace("~", "⌷")
        .replace("\\", "⍴")
        .replace("'", "⍉")
        // Take and drop; a literal therefore needs a digit before its point,
        // as `X ^ .5` would otherwise read as a take.
        .replace("^.", "↑")
        .replace("_.", "↓")
        .replace("@", "&")
        // A declaration in words, as the syntax reference has always listed
        // it: `NAME:matrix shape 4 4`. Only right after a declaration's
        // colon, so a space may still be called `matrix` or `shape`.
        .replace(":matrix shape", ":◯ □")
        .replace(":matrix □", ":◯ □")
}

/// The program block's statements, each with its line, calls not expanded.
fn parse_program_lines(program_lines: &ProgramLines, functions: &Functions) -> Result<(Vec<Statement>, Vec<usize>)> {
    with_functions(functions.clone(), || {
        let mut statements = Vec::new();
        let mut lines = Vec::new();
        // Every name declared or written so far: what a walk's body carries
        // rather than keeps per item.
        let mut known: HashSet<String> = HashSet::new();
        let mut rows = program_lines.iter();
        while let Some((line_no, raw)) = rows.next() {
            // The topos braces may share a line with a statement.
            let text = raw.trim().trim_start_matches('{').trim_end_matches('}').trim();
            if text.is_empty() {
                continue;
            }
            if text.starts_with('⍀') {
                let walk = parse_walk(*line_no, raw.trim().trim_start_matches('{').trim(), &mut rows, &known)?;
                if let Statement::Walk { kept, body, .. } = &walk {
                    for flow in body {
                        if let Statement::Flow { target: FlowTarget::Var(t), .. } = flow {
                            known.insert(t.clone());
                        }
                    }
                    known.extend(kept.iter().map(|(_, history)| history.clone()));
                }
                statements.push(walk);
                lines.push(*line_no);
                continue;
            }
            let parsed = parse_line(text).map_err(|e| match e {
                HarmonyDisruption::IterateErr { detail, line: 0 } => {
                    HarmonyDisruption::IterateErr {
                        detail,
                        line: *line_no,
                    }
                }
                HarmonyDisruption::LoweringErr { detail, line: 0 } => {
                    HarmonyDisruption::LoweringErr {
                        detail,
                        line: *line_no,
                    }
                }
                // A glyph refused inside an expression (`◇- X`, an empty
                // side of an arrow) came back as line 0, with no caret and
                // no hint under it.
                HarmonyDisruption::GlyphErr { symbol, line: 0, .. } => {
                    let column = raw
                        .find(symbol.as_str())
                        .filter(|_| !symbol.is_empty())
                        .map(|at| raw[..at].chars().count() + 1)
                        .unwrap_or_else(|| raw.chars().take_while(|c| c.is_whitespace()).count() + 1);
                    HarmonyDisruption::GlyphErr {
                        symbol,
                        line: *line_no,
                        column,
                    }
                }
                other => other,
            })?;
            if let Some(stmt) = parsed {
                match &stmt {
                    Statement::SpaceDef(d) => {
                        known.insert(d.name.clone());
                    }
                    Statement::ExtBind(b) => {
                        known.insert(b.space.name.clone());
                    }
                    Statement::Flow { target: FlowTarget::Var(t), .. } | Statement::Iterate { target: t, .. } => {
                        known.insert(t.clone());
                    }
                    _ => {}
                }
                statements.push(stmt);
                lines.push(*line_no);
            }
        }
        Ok::<_, HarmonyDisruption>((statements, lines))
    })
}

/// Every space a statement reads when it runs.
fn statement_reads(stmt: &Statement, out: &mut Vec<String>) {
    match stmt {
        Statement::Flow { src, .. } | Statement::Constraint(src) | Statement::AuditTrace(src) => expr_reads(src, out),
        Statement::Iterate { prelude, src, .. } => {
            prelude.iter().for_each(|p| statement_reads(p, out));
            expr_reads(src, out);
        }
        Statement::Walk { source, body, .. } => {
            out.push(source.clone());
            body.iter().for_each(|b| statement_reads(b, out));
        }
        Statement::SpaceDef(_) | Statement::ExtBind(_) => {}
    }
}

/// A walk keeps an item's own space for every item only where the program
/// reads it after the walk; one read nowhere after is the item's alone and
/// is gone when the walk ends, so a body may name its steps freely without
/// paying a space as long as the walk for each.
fn keep_read_histories(statements: &mut [Statement]) {
    for i in 0..statements.len() {
        let mut later = Vec::new();
        statements[i + 1..].iter().for_each(|s| statement_reads(s, &mut later));
        if let Statement::Walk { kept, .. } = &mut statements[i] {
            kept.retain(|(_, history)| later.contains(history));
        }
    }
}

/// `⍀0 XS → X {`, the body's lines, and the `}` that closes it. The body
/// may begin on the header's line, after the brace, and end on the line of
/// the closing brace, before it.
fn parse_walk<'a>(
    line: usize,
    header: &str,
    rows: &mut impl Iterator<Item = &'a (usize, String)>,
    known: &HashSet<String>,
) -> Result<Statement> {
    let at = |detail: String, line: usize| HarmonyDisruption::LoweringErr { detail, line };
    let shape_of_header = "a walk is written `⍀0 XS → X {`, its flows, and `}`: XS is walked along axis 0 and each item is X";
    let Some((head, first)) = header.split_once('{') else {
        return Err(at(shape_of_header.to_string(), line));
    };
    let head = head.trim().strip_prefix('⍀').unwrap_or_default();
    let digits: String = head.chars().take_while(char::is_ascii_digit).collect();
    let axis = if digits.is_empty() { None } else { digits.parse().ok() };
    let Some((source, item)) = head[digits.len()..].split_once('→') else {
        return Err(at(shape_of_header.to_string(), line));
    };
    let (source, item) = (source.trim(), item.trim());
    if !is_identifier(source) || !is_identifier(item) {
        return Err(at(shape_of_header.to_string(), line));
    }
    if !known.contains(source) {
        return Err(HarmonyDisruption::SpaceErr { space_name: source.to_string(), line });
    }
    if known.contains(item) {
        return Err(at(
            format!("the item of a walk is a name of its own; `{item}` is a space already"),
            line,
        ));
    }

    // The body's lines, up to the closing brace.
    let mut body_lines: Vec<(usize, String)> = Vec::new();
    let mut closed = false;
    let take = |text: &str, line: usize, body_lines: &mut Vec<(usize, String)>| -> Result<bool> {
        match text.find('}') {
            Some(pos) => {
                if !text[pos + 1..].trim().trim_end_matches('}').trim().is_empty() {
                    return Err(at("nothing may follow a walk's closing brace on its line".to_string(), line));
                }
                let before = text[..pos].trim();
                if !before.is_empty() {
                    body_lines.push((line, before.to_string()));
                }
                Ok(true)
            }
            None => {
                if !text.trim().is_empty() {
                    body_lines.push((line, text.trim().to_string()));
                }
                Ok(false)
            }
        }
    };
    if take(first, line, &mut body_lines)? {
        closed = true;
    }
    while !closed {
        let Some((n, raw)) = rows.next() else {
            return Err(at("the walk has no closing brace".to_string(), line));
        };
        closed = take(raw, *n, &mut body_lines)?;
    }
    if body_lines.is_empty() {
        return Err(at("a walk needs a body of flows".to_string(), line));
    }

    // Each flow in order. A name written first here is the item's own; one
    // that was there before is carried from item to item.
    let mut own: Vec<String> = vec![item.to_string()];
    let mut parsed: Vec<(Expr, String, usize)> = Vec::new();
    for (n, text) in &body_lines {
        let stmt = parse_line(text).map_err(|e| relined(e, *n))?;
        match stmt {
            Some(Statement::Flow { src, target: FlowTarget::Var(t) }) => {
                if t == item {
                    return Err(at(format!("the walk writes its item `{item}`; an item is read, not written"), *n));
                }
                if t == source {
                    return Err(at(
                        format!("the walk writes `{source}`, the space it walks; each item is read from it as it was before the walk, so write a space of its own"),
                        *n,
                    ));
                }
                if !known.contains(&t) && !own.contains(&t) {
                    own.push(t.clone());
                }
                parsed.push((src, t, *n));
            }
            Some(Statement::Flow { target: FlowTarget::Equilibrium, .. }) => {
                return Err(at(
                    "a walk's body does not end the program: write OUTPUT after the walk".to_string(),
                    *n,
                ))
            }
            Some(Statement::Iterate { .. }) => {
                return Err(at("a `⇒` inside a walk is not allowed".to_string(), *n))
            }
            _ => return Err(at("only flows may appear in a walk's body".to_string(), *n)),
        }
    }
    let renamed: BTreeMap<String, String> =
        own.iter().map(|n| (n.clone(), crate::ast::walk_step_name(n))).collect();

    // An item's own space is this item's value: read before this item
    // writes it, it would have to be last item's, which is what carrying is.
    let mut written: HashSet<String> = [item.to_string()].into_iter().collect();
    let mut body = Vec::new();
    let mut lines = Vec::new();
    for (src, t, n) in parsed {
        let mut reads = Vec::new();
        crate::ast::expr_reads(&src, &mut reads);
        if let Some(early) = reads.iter().find(|r| own.contains(r) && !written.contains(*r)) {
            return Err(at(
                format!(
                    "`{early}` is read before this item writes it: a space carried from one item to the next is written before the walk"
                ),
                n,
            ));
        }
        written.insert(t.clone());
        body.push(Statement::Flow {
            src: crate::ast::rename_reads(&src, &renamed),
            target: FlowTarget::Var(renamed.get(&t).cloned().unwrap_or(t)),
        });
        lines.push(n);
    }
    Ok(Statement::Walk {
        source: source.to_string(),
        axis,
        item: crate::ast::walk_step_name(item),
        body,
        lines,
        kept: own.iter().map(|n| (crate::ast::walk_step_name(n), n.clone())).collect(),
    })
}

/// The functions a source defines, in order, as written (calls inside
/// them not expanded): what `--emit-lean` reads. A source of definitions
/// alone, with no program block, is accepted.
pub fn parse_definitions(input: &str) -> Result<Vec<Function>> {
    Ok(parse_unexpanded(input)?.0)
}

/// The functions a source defines, in order, and its program block's
/// statements, calls not expanded: what `--emit-lean` reads. The block may
/// be empty.
pub fn parse_unexpanded(input: &str) -> Result<(Vec<Function>, Vec<Statement>)> {
    let normalized_input = normalize_ascii_aliases(input);
    validate_symbols(&normalized_input)?;
    check_forbidden_keywords(&normalized_input)?;
    let clean_code = remove_comments(&normalized_input);
    let (raw_definitions, program_lines) = split_definitions(&clean_code)?;
    let mut functions = Functions::new();
    let mut ordered = Vec::new();
    for raw in raw_definitions {
        let function = with_functions(functions.clone(), || parse_definition(&raw))?;
        functions.insert(function.name.clone(), function.clone());
        ordered.push(function);
    }
    let (statements, _) = parse_program_lines(&program_lines, &functions)?;
    Ok((ordered, statements))
}

/// Top-level parser for ρ (RHO) Language source code
pub fn parse_rho_program(input: &str) -> Result<ToposBlock> {
    let normalized_input = normalize_ascii_aliases(input);
    validate_symbols(&normalized_input)?;
    check_forbidden_keywords(&normalized_input)?;
    let clean_code = remove_comments(&normalized_input);

    // Definitions come first and each sees only the ones before it.
    let (raw_definitions, program_lines) = split_definitions(&clean_code)?;
    let mut functions = Functions::new();
    for raw in raw_definitions {
        let function = with_functions(functions.clone(), || parse_definition(&raw))?;
        functions.insert(function.name.clone(), function);
    }

    let (statements, lines) = parse_program_lines(&program_lines, &functions)?;

    // A space may not take a function's name: `smooth` alone would then be
    // a space in one place and a function in another.
    for (stmt, line) in statements.iter().zip(&lines) {
        let named = match stmt {
            Statement::SpaceDef(d) => Some(&d.name),
            Statement::ExtBind(b) => Some(&b.space.name),
            Statement::Flow {
                target: FlowTarget::Var(n),
                ..
            } => Some(n),
            _ => None,
        };
        if let Some(name) = named {
            if functions.contains_key(name) {
                return Err(HarmonyDisruption::LoweringErr {
                    detail: format!("`{name}` is a function defined above and cannot also be a space"),
                    line: *line,
                });
            }
        }
    }

    let (mut statements, lines, origins) = expand_calls(statements, lines, &functions)?;
    keep_read_histories(&mut statements);
    let block = ToposBlock {
        statements,
        lines,
        origins,
    };
    let checked = validate_space_declarations(&block)
        .and_then(|_| validate_dimension_shapes(&block))
        .and_then(|_| validate_flow_equilibrium(&block));
    checked.map_err(|e| block.attribute(e))?;

    Ok(block)
}

/// A definition's text before it is parsed: its name, header line, what
/// followed the brace on that line, and the lines of its body.
struct RawDefinition {
    name: String,
    line: usize,
    header_rest: String,
    body: Vec<(usize, String)>,
}

/// `NAME:{ rest`, or None for a line that is not a definition header.
fn definition_header(text: &str, line: usize) -> Option<RawDefinition> {
    let (name, rest) = text.split_once(':')?;
    let name = name.trim();
    if name.is_empty()
        || !name.chars().all(|c| c.is_alphanumeric() || c == '_')
        || name.starts_with(|c: char| c.is_ascii_digit())
    {
        return None;
    }
    let rest = rest.trim_start().strip_prefix('{')?;
    Some(RawDefinition {
        name: name.to_string(),
        line,
        header_rest: rest.to_string(),
        body: Vec::new(),
    })
}

/// The program's lines with their numbers, once the definitions are out.
type ProgramLines = Vec<(usize, String)>;

/// Separate the function definitions from the program that follows them,
/// keeping every line's number for diagnostics.
fn split_definitions(code: &str) -> Result<(Vec<RawDefinition>, ProgramLines)> {
    let mut definitions = Vec::new();
    let mut program = Vec::new();
    let mut current: Option<RawDefinition> = None;

    for (index, raw) in code.lines().enumerate() {
        let line_no = index + 1;
        let text = raw.trim();

        if let Some(def) = current.as_mut() {
            if let Some(pos) = text.find('}') {
                let before = text[..pos].trim();
                if !before.is_empty() {
                    def.body.push((line_no, before.to_string()));
                }
                if !text[pos + 1..].trim().is_empty() {
                    return Err(HarmonyDisruption::LoweringErr {
                        detail: "nothing may follow a definition's closing brace on its line"
                            .to_string(),
                        line: line_no,
                    });
                }
                definitions.push(current.take().unwrap());
            } else if !text.is_empty() {
                def.body.push((line_no, text.to_string()));
            }
            continue;
        }

        if let Some(mut def) = definition_header(text, line_no) {
            // Definitions come before the program, and each before its use.
            if program.iter().any(|(_, l): &(usize, String)| !l.trim().is_empty()) {
                return Err(HarmonyDisruption::LoweringErr {
                    detail: format!(
                        "`{}` is defined after the program began; definitions come first",
                        def.name
                    ),
                    line: line_no,
                });
            }
            if let Some(pos) = def.header_rest.find('}') {
                if !def.header_rest[pos + 1..].trim().is_empty() {
                    return Err(HarmonyDisruption::LoweringErr {
                        detail: "nothing may follow a definition's closing brace on its line"
                            .to_string(),
                        line: line_no,
                    });
                }
                def.header_rest = def.header_rest[..pos].to_string();
                definitions.push(def);
            } else {
                current = Some(def);
            }
            continue;
        }

        program.push((line_no, raw.to_string()));
    }

    if let Some(def) = current {
        return Err(HarmonyDisruption::LoweringErr {
            detail: format!("the definition of `{}` has no closing brace", def.name),
            line: def.line,
        });
    }
    Ok((definitions, program))
}

fn is_identifier(token: &str) -> bool {
    !token.is_empty()
        && !token.starts_with(|c: char| c.is_ascii_digit())
        && token.chars().all(|c| c.is_alphanumeric() || c == '_')
}

/// Parse one definition. The parameters are the names at the start; what
/// follows on the header line, and the lines below, are the body. A body
/// without a `→` is one expression; otherwise it is flows ending in `→ =`.
fn parse_definition(raw: &RawDefinition) -> Result<Function> {
    let at = |detail: String| HarmonyDisruption::LoweringErr {
        detail,
        line: raw.line,
    };
    if BuiltinOp::ALL.contains(&raw.name.as_str()) || is_tau(&raw.name) {
        return Err(at(format!("`{}` is a function of the language already", raw.name)));
    }
    if function_named(&raw.name).is_some() {
        return Err(at(format!("`{}` is defined twice", raw.name)));
    }

    // Parameters: the leading new names. The list ends at the first token
    // that is not a name, or names a parameter again — so `id:{ X X }` is
    // the identity — and a one-line body that begins with a name nobody has
    // seen would be read as one more parameter, so it needs parentheses.
    let mut rest = raw.header_rest.trim_start();
    let mut params: Vec<String> = Vec::new();
    loop {
        let end = rest.find(char::is_whitespace).unwrap_or(rest.len());
        let token = &rest[..end];
        if !is_identifier(token) || params.contains(&token.to_string()) {
            break;
        }
        if BuiltinOp::ALL.contains(&token) || is_tau(token) || function_named(token).is_some() {
            return Err(at(format!("a parameter cannot be called `{token}`")));
        }
        params.push(token.to_string());
        rest = rest[end..].trim_start();
    }
    if params.is_empty() {
        return Err(at(format!("`{}` needs at least one parameter", raw.name)));
    }

    let mut body_lines: Vec<(usize, String)> = Vec::new();
    if !rest.is_empty() {
        body_lines.push((raw.line, rest.to_string()));
    }
    body_lines.extend(raw.body.iter().cloned());
    if body_lines.is_empty() {
        return Err(at(format!(
            "`{}` has no body; a one-line body that begins with a name must be parenthesised",
            raw.name
        )));
    }

    let mut visible: HashSet<String> = params.iter().cloned().collect();
    visible.insert("𝜏".to_string());
    visible.insert("τ".to_string());

    let flows = body_lines.iter().any(|(_, text)| text.contains('→') || text.contains('⇒'));
    if !flows {
        if body_lines.len() != 1 {
            return Err(at(format!(
                "`{}` has several lines but no `→`: a body is one expression or flows ending in `→ =`",
                raw.name
            )));
        }
        let (line, text) = &body_lines[0];
        let expr = parse_expr(text).map_err(|e| relined(e, *line))?;
        check_expr_spaces(&expr, &visible, *line).map_err(|e| scoped(e, &raw.name))?;
        return Ok(Function {
            name: raw.name.clone(),
            params,
            body: FunctionBody::Expression(expr, *line),
            line: raw.line,
        });
    }

    let mut statements: Vec<(Statement, usize)> = Vec::new();
    for (line, text) in &body_lines {
        let parsed = parse_line(text).map_err(|e| relined(e, *line))?;
        let Some(stmt) = parsed else {
            return Err(HarmonyDisruption::LoweringErr {
                detail: format!("`{}`: this line is not a flow", raw.name),
                line: *line,
            });
        };
        match &stmt {
            Statement::Flow { src, target } => {
                check_expr_spaces(src, &visible, *line).map_err(|e| scoped(e, &raw.name))?;
                if let FlowTarget::Var(t) = target {
                    if params.contains(t) {
                        return Err(HarmonyDisruption::LoweringErr {
                            detail: format!("`{}` writes to its parameter `{t}`; a function leaves its arguments as they were", raw.name),
                            line: *line,
                        });
                    }
                    visible.insert(t.clone());
                }
            }
            Statement::Iterate { .. } => {
                return Err(HarmonyDisruption::LoweringErr {
                    detail: format!("`{}`: a `⇒` inside a function is not allowed yet", raw.name),
                    line: *line,
                })
            }
            _ => {
                return Err(HarmonyDisruption::LoweringErr {
                    detail: format!("`{}`: only flows may appear in a function's body", raw.name),
                    line: *line,
                })
            }
        }
        statements.push((stmt, *line));
    }
    let ends_well = matches!(
        statements.last(),
        Some((Statement::Flow { target: FlowTarget::Equilibrium, .. }, _))
    );
    let early_end = statements[..statements.len().saturating_sub(1)]
        .iter()
        .any(|(s, _)| matches!(s, Statement::Flow { target: FlowTarget::Equilibrium, .. }));
    if !ends_well || early_end {
        return Err(at(format!(
            "`{}`: a body of flows ends with `→ =`, once, naming its result",
            raw.name
        )));
    }
    Ok(Function {
        name: raw.name.clone(),
        params,
        body: FunctionBody::Flows(statements),
        line: raw.line,
    })
}

/// Give a line to an error raised before one was known.
fn relined(error: HarmonyDisruption, line: usize) -> HarmonyDisruption {
    match error {
        HarmonyDisruption::LoweringErr { detail, line: 0 } => HarmonyDisruption::LoweringErr { detail, line },
        HarmonyDisruption::IterateErr { detail, line: 0 } => HarmonyDisruption::IterateErr { detail, line },
        HarmonyDisruption::GlyphErr { symbol, line: 0, column } => HarmonyDisruption::GlyphErr { symbol, line, column },
        other => other,
    }
}

/// Say why a name is unknown inside a function: it sees nothing of the caller.
fn scoped(error: HarmonyDisruption, function: &str) -> HarmonyDisruption {
    match error {
        HarmonyDisruption::SpaceErr { space_name, line } => HarmonyDisruption::LoweringErr {
            detail: format!(
                "`{space_name}` is not visible inside `{function}`: a function sees its parameters, 𝜏 and constants, nothing of the caller's"
            ),
            line,
        },
        other => other,
    }
}

// ---------------------------------------------------------------- expansion

/// Replace every call with the function's body, the arguments bound. An
/// argument that is not a name or a number is flowed into a space of its own
/// first, so the body may shift it; a body of flows is copied out with its
/// locals renamed apart, its `=` becoming the value of the call. Each copied
/// statement remembers its origin for diagnostics.
struct Expander<'a> {
    functions: &'a Functions,
    calls: usize,
    /// Set when an expression body was inlined into the statement being
    /// expanded, so that statement can carry the origin.
    inlined: Option<Origin>,
}

type Expanded = (Vec<Statement>, Vec<usize>, Vec<Option<Origin>>);

fn expand_calls(statements: Vec<Statement>, lines: Vec<usize>, functions: &Functions) -> Result<Expanded> {
    let mut expander = Expander {
        functions,
        calls: 0,
        inlined: None,
    };
    let mut out: Vec<(Statement, usize, Option<Origin>)> = Vec::new();
    for (stmt, line) in statements.into_iter().zip(lines) {
        expander.inlined = None;
        let rewritten = match stmt {
            Statement::Flow { src, target } => Statement::Flow {
                src: expander.expression(&src, line, &mut out)?,
                target,
            },
            Statement::Constraint(expr) => Statement::Constraint(expander.expression(&expr, line, &mut out)?),
            Statement::AuditTrace(expr) => Statement::AuditTrace(expander.expression(&expr, line, &mut out)?),
            Statement::Iterate { prelude, src, target } => {
                // What a call hoists — an argument's binding, a body of flows
                // — has to run on every round, so it goes into the loop's
                // prelude rather than before the loop.
                // The call's origin, which the expansion records, serves the
                // whole statement, prelude included.
                let mut hoisted: Vec<(Statement, usize, Option<Origin>)> = Vec::new();
                let src = expander.expression(&src, line, &mut hoisted)?;
                let mut prelude = prelude;
                prelude.extend(hoisted.into_iter().map(|(stmt, _, _)| stmt));
                Statement::Iterate { prelude, src, target }
            }
            // What a call in the body hoists runs for every item, so it
            // goes into the body, before the flow that made the call.
            Statement::Walk { source, axis, item, body, lines: body_lines, kept } => {
                let mut expanded = Vec::new();
                let mut expanded_lines = Vec::new();
                for (flow, body_line) in body.into_iter().zip(body_lines) {
                    let Statement::Flow { src, target } = flow else {
                        continue;
                    };
                    let mut hoisted: Vec<(Statement, usize, Option<Origin>)> = Vec::new();
                    let src = expander.expression(&src, body_line, &mut hoisted)?;
                    for (stmt, l, _) in hoisted {
                        expanded.push(stmt);
                        expanded_lines.push(l);
                    }
                    expanded.push(Statement::Flow { src, target });
                    expanded_lines.push(body_line);
                }
                Statement::Walk { source, axis, item, body: expanded, lines: expanded_lines, kept }
            }
            other => other,
        };
        let origin = expander.inlined.take();
        out.push((rewritten, line, origin));
    }
    let mut statements = Vec::new();
    let mut lines = Vec::new();
    let mut origins = Vec::new();
    for (s, l, o) in out {
        statements.push(s);
        lines.push(l);
        origins.push(o);
    }
    Ok((statements, lines, origins))
}

impl Expander<'_> {
    fn expression(
        &mut self,
        expr: &Expr,
        call_line: usize,
        out: &mut Vec<(Statement, usize, Option<Origin>)>,
    ) -> Result<Expr> {
        Ok(match expr {
            Expr::Call { name, args } => {
                let function = self.functions.get(name).cloned().ok_or_else(|| {
                    HarmonyDisruption::LoweringErr {
                        detail: format!("`{name}` is not a function defined above this point"),
                        line: call_line,
                    }
                })?;
                if args.len() != function.params.len() {
                    return Err(HarmonyDisruption::LoweringErr {
                        detail: format!(
                            "`{name}` takes {} argument(s), not {}; an argument that is a sum or a product needs parentheses",
                            function.params.len(),
                            args.len()
                        ),
                        line: call_line,
                    });
                }
                self.calls += 1;
                let call = self.calls;

                let mut binding: BTreeMap<String, Expr> = BTreeMap::new();
                for (param, arg) in function.params.iter().zip(args) {
                    let arg = self.expression(arg, call_line, out)?;
                    match arg {
                        Expr::Var(_) | Expr::Number(_) => {
                            binding.insert(param.clone(), arg);
                        }
                        other => {
                            let bound = format!("{name}·{call}·{param}");
                            out.push((
                                Statement::Flow {
                                    src: other,
                                    target: FlowTarget::Var(bound.clone()),
                                },
                                call_line,
                                Some(Origin {
                                    function: name.clone(),
                                    body_line: function.line,
                                }),
                            ));
                            binding.insert(param.clone(), Expr::Var(bound));
                        }
                    }
                }

                match &function.body {
                    FunctionBody::Expression(body, body_line) => {
                        let substituted = substitute(body, &binding, &BTreeMap::new());
                        self.inlined = Some(Origin {
                            function: name.clone(),
                            body_line: *body_line,
                        });
                        self.expression(&substituted, call_line, out)?
                    }
                    FunctionBody::Flows(flows) => {
                        let result = format!("{name}·{call}·=");
                        let mut locals: BTreeMap<String, String> = BTreeMap::new();
                        for (stmt, body_line) in flows {
                            let Statement::Flow { src, target } = stmt else {
                                continue;
                            };
                            let src = substitute(src, &binding, &locals);
                            let src = self.expression(&src, call_line, out)?;
                            let renamed = match target {
                                FlowTarget::Var(t) => {
                                    let fresh = format!("{name}·{call}·{t}");
                                    locals.insert(t.clone(), fresh.clone());
                                    fresh
                                }
                                FlowTarget::Equilibrium => result.clone(),
                            };
                            out.push((
                                Statement::Flow {
                                    src,
                                    target: FlowTarget::Var(renamed),
                                },
                                call_line,
                                Some(Origin {
                                    function: name.clone(),
                                    body_line: *body_line,
                                }),
                            ));
                        }
                        Expr::Var(result)
                    }
                }
            }
            Expr::Var(_) | Expr::Number(_) => expr.clone(),
            Expr::Shift { dir, axis, operand } => Expr::Shift {
                dir: *dir,
                axis: *axis,
                operand: Box::new(self.expression(operand, call_line, out)?),
            },
            Expr::BinaryOp { op, lhs, rhs } => Expr::BinaryOp {
                op: op.clone(),
                lhs: Box::new(self.expression(lhs, call_line, out)?),
                rhs: Box::new(self.expression(rhs, call_line, out)?),
            },
            Expr::Gather { index, operand } => Expr::Gather {
                index: Box::new(self.expression(index, call_line, out)?),
                operand: Box::new(self.expression(operand, call_line, out)?),
            },
            Expr::Pick { mask, then, other } => Expr::Pick {
                mask: Box::new(self.expression(mask, call_line, out)?),
                then: Box::new(self.expression(then, call_line, out)?),
                other: Box::new(self.expression(other, call_line, out)?),
            },
            Expr::Builtin { op, operand } => Expr::Builtin {
                op: *op,
                operand: Box::new(self.expression(operand, call_line, out)?),
            },
            Expr::Lift { axis, operand } => Expr::Lift {
                axis: *axis,
                operand: Box::new(self.expression(operand, call_line, out)?),
            },
            Expr::Scan { op, axis, operand } => Expr::Scan {
                op: *op,
                axis: *axis,
                operand: Box::new(self.expression(operand, call_line, out)?),
            },
            Expr::Reduce { op, axis, operand } => Expr::Reduce {
                op: *op,
                axis: *axis,
                operand: Box::new(self.expression(operand, call_line, out)?),
            },
            Expr::Rotate { by, axis, operand } => Expr::Rotate {
                by: *by,
                axis: *axis,
                operand: Box::new(self.expression(operand, call_line, out)?),
            },
            Expr::Reverse { axis, operand } => Expr::Reverse {
                axis: *axis,
                operand: Box::new(self.expression(operand, call_line, out)?),
            },
            Expr::Reshape { shape, operand } => Expr::Reshape {
                shape: shape.clone(),
                operand: Box::new(self.expression(operand, call_line, out)?),
            },
            Expr::Transpose { axes, operand } => Expr::Transpose {
                axes: axes.clone(),
                operand: Box::new(self.expression(operand, call_line, out)?),
            },
            Expr::Take { count, axis, operand } => Expr::Take {
                count: *count,
                axis: *axis,
                operand: Box::new(self.expression(operand, call_line, out)?),
            },
            Expr::Drop { count, axis, operand } => Expr::Drop {
                count: *count,
                axis: *axis,
                operand: Box::new(self.expression(operand, call_line, out)?),
            },
            Expr::Index { axis, operand } => Expr::Index {
                axis: *axis,
                operand: Box::new(self.expression(operand, call_line, out)?),
            },
            Expr::Grade { down, axis, operand } => Expr::Grade {
                down: *down,
                axis: *axis,
                operand: Box::new(self.expression(operand, call_line, out)?),
            },
            Expr::AuditTrace(inner) => {
                Expr::AuditTrace(Box::new(self.expression(inner, call_line, out)?))
            }
        })
    }
}

/// A body with its parameters replaced by what they were bound to and its
/// locals by their renamed selves. Nothing else in a body is a name of the
/// caller's, since the definition was checked to see only its own.
fn substitute(expr: &Expr, binding: &BTreeMap<String, Expr>, locals: &BTreeMap<String, String>) -> Expr {
    let sub = |e: &Expr| Box::new(substitute(e, binding, locals));
    match expr {
        Expr::Var(name) => {
            if let Some(bound) = binding.get(name) {
                bound.clone()
            } else if let Some(renamed) = locals.get(name) {
                Expr::Var(renamed.clone())
            } else {
                expr.clone()
            }
        }
        Expr::Number(_) => expr.clone(),
        Expr::Call { name, args } => Expr::Call {
            name: name.clone(),
            args: args.iter().map(|a| substitute(a, binding, locals)).collect(),
        },
        Expr::Shift { dir, axis, operand } => Expr::Shift { dir: *dir, axis: *axis, operand: sub(operand) },
        Expr::BinaryOp { op, lhs, rhs } => Expr::BinaryOp { op: op.clone(), lhs: sub(lhs), rhs: sub(rhs) },
        Expr::Builtin { op, operand } => Expr::Builtin { op: *op, operand: sub(operand) },
        Expr::Lift { axis, operand } => Expr::Lift { axis: *axis, operand: sub(operand) },
        Expr::Scan { op, axis, operand } => Expr::Scan { op: *op, axis: *axis, operand: sub(operand) },
        Expr::Reduce { op, axis, operand } => Expr::Reduce { op: *op, axis: *axis, operand: sub(operand) },
        Expr::Rotate { by, axis, operand } => Expr::Rotate { by: *by, axis: *axis, operand: sub(operand) },
        Expr::Reverse { axis, operand } => Expr::Reverse { axis: *axis, operand: sub(operand) },
        Expr::Reshape { shape, operand } => Expr::Reshape { shape: shape.clone(), operand: sub(operand) },
        Expr::Transpose { axes, operand } => Expr::Transpose { axes: axes.clone(), operand: sub(operand) },
        Expr::Take { count, axis, operand } => Expr::Take { count: *count, axis: *axis, operand: sub(operand) },
        Expr::Drop { count, axis, operand } => Expr::Drop { count: *count, axis: *axis, operand: sub(operand) },
        Expr::Index { axis, operand } => Expr::Index { axis: *axis, operand: sub(operand) },
        Expr::Grade { down, axis, operand } => Expr::Grade { down: *down, axis: *axis, operand: sub(operand) },
        Expr::Gather { index, operand } => Expr::Gather { index: sub(index), operand: sub(operand) },
        Expr::Pick { mask, then, other } => Expr::Pick { mask: sub(mask), then: sub(then), other: sub(other) },
        Expr::AuditTrace(inner) => Expr::AuditTrace(sub(inner)),
    }
}

/// Split a call's arguments: names, numbers and parenthesised expressions,
/// one after another.
fn split_operands(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut current = String::new();
    for c in text.chars() {
        match c {
            '(' => {
                depth += 1;
                current.push(c);
            }
            ')' => {
                depth -= 1;
                current.push(c);
            }
            c if c.is_whitespace() && depth == 0 => {
                if !current.is_empty() {
                    out.push(std::mem::take(&mut current));
                }
            }
            _ => current.push(c),
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

fn is_tau(name: &str) -> bool {
    name == "𝜏" || name == "τ"
}

/// The rightmost function name at the top level with an operand on each
/// side of it, as its byte range: `A f B g C` splits at `g`. A word is
/// between arguments when what precedes it can end an operand — a name, a
/// number, a closing bracket; a word at the start, or after an operator, is
/// a prefix call and is left alone.
fn find_infix_call(text: &str) -> Option<(usize, usize, String)> {
    let mut words: Vec<(usize, usize)> = Vec::new();
    let mut depth = 0i32;
    let mut start: Option<usize> = None;
    for (i, c) in text.char_indices() {
        if depth == 0 && (c.is_alphanumeric() || c == '_') {
            start.get_or_insert(i);
            continue;
        }
        if let Some(begin) = start.take() {
            words.push((begin, i));
        }
        match c {
            '(' => depth += 1,
            ')' => depth -= 1,
            _ => {}
        }
    }
    if let Some(begin) = start {
        words.push((begin, text.len()));
    }
    words.into_iter().rev().find_map(|(begin, end)| {
        let word = &text[begin..end];
        let before = text[..begin].trim_end();
        let ends_operand = before
            .chars()
            .next_back()
            .is_some_and(|c| c.is_alphanumeric() || c == '_' || c == ')');
        let followed = !text[end..].trim().is_empty();
        (is_identifier(word) && !is_tau(word) && ends_operand && followed && function_named(word).is_some())
            .then(|| (begin, end, word.to_string()))
    })
}

/// The word an expression starts with, and what follows it.
fn leading_word(text: &str) -> Option<(&str, &str)> {
    let end = text
        .char_indices()
        .find(|(_, c)| !(c.is_alphanumeric() || *c == '_'))
        .map(|(i, _)| i)
        .unwrap_or(text.len());
    let word = &text[..end];
    if !is_identifier(word) {
        return None;
    }
    Some((word, &text[end..]))
}

pub(crate) fn remove_comments(input: &str) -> String {
    let mut result = String::new();
    let mut in_block_comment = false;
    let mut chars = input.chars().peekable();

    while let Some(c) = chars.next() {
        if in_block_comment {
            if c == '*' && chars.peek() == Some(&'/') {
                chars.next();
                in_block_comment = false;
            } else if c == '\n' {
                // Keep the line structure intact for diagnostics.
                result.push(c);
            }
            continue;
        }

        if c == '/' && chars.peek() == Some(&'*') {
            chars.next();
            in_block_comment = true;
            continue;
        }

        if c == '/' && chars.peek() == Some(&'/') {
            while let Some(&nc) = chars.peek() {
                if nc == '\n' {
                    break;
                }
                chars.next();
            }
            continue;
        }

        result.push(c);
    }
    result
}

fn parse_line(line: &str) -> Result<Option<Statement>> {
    // A walk spans lines and is read by the program block; one met here is
    // in a function's body or a walk's.
    if line.starts_with('⍀') {
        return Err(HarmonyDisruption::LoweringErr {
            detail: "a walk is a statement of the program block, written `⍀0 XS → X {`, its flows and `}`; not inside a function or another walk".to_string(),
            line: 0,
        });
    }
    let line = line.trim();
    if line.is_empty() {
        return Ok(None);
    }

    // 1. External Binding: &[0x7A4F]:INPUT:◯ □ 1024 1024
    if line.starts_with('&') {
        return Ok(Some(Statement::ExtBind(parse_ext_binding(line)?)));
    }

    // 2. Constraint Solver: ! (OUTPUT >= 0)
    if let Some(rest) = line.strip_prefix('!') {
        // parse_expr takes off the parentheses that enclose the whole
        // claim. Trimming every bracket at both ends turned
        // `! (Y + 1) > (X)` into `Y + 1) > (X`.
        let expr = parse_expr(rest.trim())?;
        return Ok(Some(Statement::Constraint(expr)));
    }

    // 3. Audit Trace: $ Expr
    if let Some(rest) = line.strip_prefix('$') {
        let expr_str = rest.trim();
        let expr = parse_expr(expr_str)?;
        return Ok(Some(Statement::AuditTrace(expr)));
    }

    // 4. Space Declaration: [Name]:◯ □ 1024 1024
    if line.contains(":◯ □") || line.contains(":◯□") {
        return Ok(Some(Statement::SpaceDef(parse_space_decl(line)?)));
    }

    // 5. Fixed point: Expr ⇒ Name. The target is a space, never `=`: the
    // equilibrium point is where a program ends, and an iteration has to be
    // read from afterwards.
    if line.contains('⇒') {
        let parts: Vec<&str> = line.split('⇒').collect();
        if parts.len() != 2 {
            return Err(HarmonyDisruption::IterateErr {
                detail: "a line iterates one expression into one space: `expr ⇒ NAME`"
                    .to_string(),
                line: 0,
            });
        }
        let src = parse_expr(parts[0].trim())?;
        let target = parts[1].trim();
        if target == "=" {
            return Err(HarmonyDisruption::IterateErr {
                detail: "`⇒` cannot flow into `=`; iterate into a space and then send it on with `NAME → =`"
                    .to_string(),
                line: 0,
            });
        }
        if target.is_empty() || !target.chars().all(|c| c.is_alphanumeric() || c == '_') {
            return Err(HarmonyDisruption::IterateErr {
                detail: format!("`⇒` needs a space to iterate, not '{target}'"),
                line: 0,
            });
        }
        return Ok(Some(Statement::Iterate {
            prelude: Vec::new(),
            src,
            target: target.to_string(),
        }));
    }

    // 6. Flow Statement: Expr → Target
    if line.contains('→') {
        let parts: Vec<&str> = line.split('→').collect();
        if parts.len() == 2 {
            let src_expr = parse_expr(parts[0].trim())?;
            let target_str = parts[1].trim();
            let target = if target_str == "=" {
                FlowTarget::Equilibrium
            } else if target_str.is_empty() || target_str.chars().any(char::is_whitespace) {
                // `X → A B` once made a space called "A B".
                return Err(HarmonyDisruption::LoweringErr {
                    detail: format!("a flow goes into one space, not '{target_str}'"),
                    line: 0,
                });
            } else {
                FlowTarget::Var(target_str.to_string())
            };
            return Ok(Some(Statement::Flow {
                src: src_expr,
                target,
            }));
        }
        return Err(HarmonyDisruption::LoweringErr {
            detail: "a flow has one arrow: `expr → NAME`; write a chain as one line per flow".to_string(),
            line: 0,
        });
    }

    // Anything else was once dropped without a word, which let `S = expr`
    // or `X:◯ 8` pass as though they meant something.
    Err(HarmonyDisruption::LoweringErr {
        detail: "this line is not a statement of ρ: a declaration `NAME:◯ □ dims`, a flow `expr → NAME`, a fixed point `expr ⇒ NAME`, a constraint `! expr` or a trace `$ expr`".to_string(),
        line: 0,
    })
}

fn parse_ext_binding(line: &str) -> Result<ExternalBinding> {
    let parts: Vec<&str> = line.split(':').collect();
    if parts.len() < 3 {
        return Err(HarmonyDisruption::LoweringErr {
            detail: "a bound space is written `&[0xADDRESS]:NAME:◯ □ dims`".to_string(),
            line: 0,
        });
    }

    let addr_part = parts[0].trim().trim_start_matches("&[").trim_end_matches(']').trim();
    let digits = addr_part.trim_start_matches("0x").trim_start_matches("0X");
    let addr = u64::from_str_radix(digits, 16).map_err(|_| HarmonyDisruption::LoweringErr {
        detail: format!("`{addr_part}` is not an address: write it in hexadecimal, `&[0x7A4F]`"),
        line: 0,
    })?;

    let space_name = parts[1].trim().to_string();
    let dimensions = parse_shape(&parts[2..].join(":"), &space_name)?;

    Ok(ExternalBinding {
        address: addr,
        space: SpaceDecl {
            name: space_name,
            dimensions,
        },
    })
}

/// `◯ □ d0 d1 …`: the shape of a declaration, every dimension a whole
/// number of at least one. Anything else is refused with what was meant,
/// rather than read around: a dimension that did not parse used to vanish.
fn parse_shape(text: &str, name: &str) -> Result<Vec<usize>> {
    let t = text.trim();
    let rest = t
        .strip_prefix("◯ □")
        .or_else(|| t.strip_prefix("◯□"))
        .ok_or_else(|| HarmonyDisruption::LoweringErr {
            detail: format!("`{name}` is declared `{name}:◯ □ dims`: the circle, then the square, then the dimensions"),
            line: 0,
        })?;
    let mut dims = Vec::new();
    for word in rest.split_whitespace() {
        match word.parse::<usize>() {
            Ok(d) if d >= 1 => dims.push(d),
            _ => {
                return Err(HarmonyDisruption::LoweringErr {
                    detail: format!("`{word}` is not a dimension of `{name}`: dimensions are whole numbers of at least 1, separated by spaces"),
                    line: 0,
                })
            }
        }
    }
    if dims.is_empty() {
        return Err(HarmonyDisruption::LoweringErr {
            detail: format!("`{name}` has no dimensions: write them after `◯ □`"),
            line: 0,
        });
    }
    Ok(dims)
}

fn parse_space_decl(line: &str) -> Result<SpaceDecl> {
    let (name, rest) = line.split_once(':').unwrap_or((line, ""));
    let name = name.trim().to_string();
    let dimensions = parse_shape(rest, &name)?;
    Ok(SpaceDecl { name, dimensions })
}

/// Topological Expression Parser
pub fn parse_expr(expr_str: &str) -> Result<Expr> {
    let expr_str = expr_str.trim();

    if is_enclosed_by_outer_parens(expr_str) {
        let inner = &expr_str[1..expr_str.len() - 1];
        return parse_expr(inner);
    }

    let comparisons = [
        (">=", BinaryOpKind::Gte),
        ("<=", BinaryOpKind::Lte),
        ("==", BinaryOpKind::Eq),
        (">", BinaryOpKind::Gt),
        ("<", BinaryOpKind::Lt),
    ];
    let operators = [
        ("+", BinaryOpKind::Add),
        ("-", BinaryOpKind::Sub),
        // Tighter than a sum, looser than a product: `A + B ⌈ C × D` is
        // `A + (B ⌈ (C × D))`.
        ("⌈", BinaryOpKind::Max),
        ("⌊", BinaryOpKind::Min),
        ("|", BinaryOpKind::Residue),
        ("×", BinaryOpKind::Mul),
        ("*", BinaryOpKind::Mul),
        ("/", BinaryOpKind::Div),
        ("^", BinaryOpKind::Pow),
    ];

    let split_at = |op_str: &str, op_kind: &BinaryOpKind, pos: usize| -> Result<Expr> {
        let lhs = parse_expr(expr_str[..pos].trim())?;
        let rhs = parse_expr(expr_str[pos + op_str.len()..].trim())?;
        Ok(Expr::BinaryOp {
            op: op_kind.clone(),
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
        })
    };

    for (op_str, op_kind) in &comparisons {
        if let Some(pos) = find_binary_op_position(expr_str, op_str) {
            return split_at(op_str, op_kind, pos);
        }
    }

    // A function of two written between its arguments: `A mix B` is
    // `mix A B`. Every such spelling is one level — looser than all the
    // arithmetic, tighter than a comparison, and to the left — so
    // `X + 1.0 mix Y × 2.0` is `(X + 1.0) mix (Y × 2.0)` and `A f B g C` is
    // `(A f B) g C`. No function declares a precedence of its own.
    if let Some((start, end, name)) = find_infix_call(expr_str) {
        let params = function_named(&name).map(|f| f.params.len()).unwrap_or(0);
        if params != 2 {
            return Err(HarmonyDisruption::LoweringErr {
                detail: format!(
                    "`{name}` takes {params} argument(s); only a function of two can be written between its arguments, as `A {name} B`"
                ),
                line: 0,
            });
        }
        let lhs = parse_expr(expr_str[..start].trim())?;
        let rhs = parse_expr(expr_str[end..].trim())?;
        return Ok(Expr::Call {
            name,
            args: vec![lhs, rhs],
        });
    }

    for (op_str, op_kind) in &operators {
        if let Some(pos) = find_binary_op_position(expr_str, op_str) {
            return split_at(op_str, op_kind, pos);
        }
    }

    // Index by value: `I ⌷ X` reads X at the position each cell of I names.
    // It binds as tightly as the other glyphs, so `A + I ⌷ X` is
    // `A + (I ⌷ X)`, and the right side is a space's name: the position is
    // a place in memory, and only a space has one.
    if let Some(pos) = find_binary_op_position(expr_str, "⌷") {
        let index = parse_expr(expr_str[..pos].trim())?;
        let name = expr_str[pos + '⌷'.len_utf8()..].trim();
        if !is_identifier(name) {
            return Err(HarmonyDisruption::LoweringErr {
                detail: format!(
                    "`⌷` reads a declared space, so its right side is the space's name, not `{name}`"
                ),
                line: 0,
            });
        }
        return Ok(Expr::Gather {
            index: Box::new(index),
            operand: Box::new(Expr::Var(name.to_string())),
        });
    }

    // Rotate: `k ⌽ X`, `k ⌽0 X`. Binds tighter than every arithmetic operator,
    // as the prefix glyphs do, so `A + 1 ⌽ X` is `A + (1 ⌽ X)`. The amount is
    // a whole number written as a literal: a rotation is fixed at compile
    // time, like a shift's direction.
    if let Some(pos) = find_binary_op_position(expr_str, "⌽") {
        let amount = parse_expr(expr_str[..pos].trim())?;
        let by = match amount {
            Expr::Number(v) if v == v.trunc() && v.abs() <= 1e9 => v as i64,
            _ => {
                return Err(HarmonyDisruption::LoweringErr {
                    detail: format!(
                        "`⌽` rotates by a whole number written as a literal, not by `{}`",
                        expr_str[..pos].trim()
                    ),
                    line: 0,
                })
            }
        };
        let after = &expr_str[pos + '⌽'.len_utf8()..];
        let digits: String = after.chars().take_while(char::is_ascii_digit).collect();
        let operand_str = after[digits.len()..].trim();
        if operand_str.is_empty() {
            return Err(HarmonyDisruption::LoweringErr {
                detail: "`⌽` needs a space to rotate".to_string(),
                line: 0,
            });
        }
        return Ok(Expr::Rotate {
            by,
            axis: if digits.is_empty() { None } else { digits.parse().ok() },
            operand: Box::new(parse_expr(operand_str)?),
        });
    }

    // The choice, `◐ C A B`: the one glyph written as a call is, its three
    // arguments after it — names, numbers or bracketed expressions — since
    // the operators take two and a choice takes three. It binds as a
    // prefix call does.
    if let Some(rest) = expr_str.strip_prefix('◐') {
        let operands = split_operands(rest);
        if operands.len() != 3 {
            return Err(HarmonyDisruption::LoweringErr {
                detail: format!(
                    "`◐` takes 3 arguments, a mask and the two values it chooses between, not {}; an argument that is a sum or a product needs parentheses",
                    operands.len()
                ),
                line: 0,
            });
        }
        let mut parts = operands.iter().map(|o| parse_expr(o).map(Box::new));
        let (mask, then, other) = (parts.next().unwrap()?, parts.next().unwrap()?, parts.next().unwrap()?);
        return Ok(Expr::Pick { mask, then, other });
    }

    // A named function: `exp X`, `ind (A > B)`. The name has to be followed by
    // whitespace or a bracket, so a space called `expansion` stays a space.
    for name in BuiltinOp::ALL {
        let Some(rest) = expr_str.strip_prefix(name) else {
            continue;
        };
        if !rest.starts_with(|c: char| c.is_whitespace() || c == '(') {
            continue;
        }
        let operand = rest.trim();
        if operand.is_empty() {
            continue;
        }
        return Ok(Expr::Builtin {
            op: BuiltinOp::from_name(name).unwrap(),
            operand: Box::new(parse_expr(operand)?),
        });
    }

    // A function of the program's own: `smooth X`, `blend A (B + C)`. The
    // arguments are names, numbers or parenthesised expressions, one after
    // another; an unbracketed sum would have no end the parser could find.
    if let Some((word, rest)) = leading_word(expr_str) {
        if let Some(function) = function_named(word) {
            let operands = split_operands(rest);
            if operands.len() != function.params.len() {
                return Err(HarmonyDisruption::LoweringErr {
                    detail: format!(
                        "`{word}` takes {} argument(s), not {}; an argument that is a sum or a product needs parentheses",
                        function.params.len(),
                        operands.len()
                    ),
                    line: 0,
                });
            }
            let args = operands
                .iter()
                .map(|o| parse_expr(o))
                .collect::<Result<Vec<Expr>>>()?;
            return Ok(Expr::Call {
                name: word.to_string(),
                args,
            });
        }
        // A word applied to something is a call, and this one is to nothing
        // defined above: say so, rather than reporting a space named `f X`.
        if !rest.trim().is_empty()
            && !BuiltinOp::ALL.contains(&word)
            && !is_tau(word)
            && rest.starts_with(|c: char| c.is_whitespace() || c == '(')
        {
            return Err(HarmonyDisruption::LoweringErr {
                detail: format!(
                    "`{word}` is not a function defined above this point (definitions come before their use)"
                ),
                line: 0,
            });
        }
    }

    // Lift: □2X views X with a length-1 axis inserted at position 2.
    if expr_str.starts_with('□') && expr_str.chars().count() > 1 {
        let rest = &expr_str['□'.len_utf8()..];
        let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
        let operand_str = rest[digits.len()..].trim();
        if !digits.is_empty() && !operand_str.is_empty() {
            return Ok(Expr::Lift {
                axis: digits.parse().unwrap_or(0),
                operand: Box::new(parse_expr(operand_str)?),
            });
        }
    }

    // Fold and scan share a shape: glyph, operator, optional axis, operand.
    for (glyph, scanning) in [('◇', false), ('◈', true)] {
        if !expr_str.starts_with(glyph) || expr_str.chars().count() <= 2 {
            continue;
        }
        let rest = &expr_str[glyph.len_utf8()..];
        let mut chars = rest.chars();
        let op_char = chars.next().unwrap();
        let op = match op_char {
            '+' => BinaryOpKind::Add,
            '×' | '*' => BinaryOpKind::Mul,
            '>' => BinaryOpKind::Gt,
            '<' => BinaryOpKind::Lt,
            other => {
                return Err(HarmonyDisruption::GlyphErr {
                    symbol: format!("◇{other}"),
                    line: 0,
                    column: 0,
                })
            }
        };
        let fold = FoldOp::from_op(&op).ok_or_else(|| HarmonyDisruption::GlyphErr {
            symbol: format!("◇{op_char}"),
            line: 0,
            column: 0,
        })?;
        let after_op = &rest[op_char.len_utf8()..];
        let digits: String = after_op.chars().take_while(char::is_ascii_digit).collect();
        let operand_str = after_op[digits.len()..].trim();
        if !operand_str.is_empty() {
            let axis = if digits.is_empty() { None } else { digits.parse().ok() };
            let operand = Box::new(parse_expr(operand_str)?);
            return Ok(if scanning {
                Expr::Scan { op: fold, axis, operand }
            } else {
                Expr::Reduce { op: fold, axis, operand }
            });
        }
    }

    // Unary shift operators ▷, ▽, optionally pinned to an axis: ▷0X, ▽1X.
    // Bare ▷X shifts along the last (contiguous) axis.
    for (glyph, dir) in [('▷', ShiftDir::Positive), ('▽', ShiftDir::Negative)] {
        if !expr_str.starts_with(glyph) || expr_str.chars().count() <= 1 {
            continue;
        }
        let rest = &expr_str[glyph.len_utf8()..];
        let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
        let operand_str = rest[digits.len()..].trim();
        if operand_str.is_empty() {
            break;
        }
        return Ok(Expr::Shift {
            dir,
            axis: if digits.is_empty() { None } else { digits.parse().ok() },
            operand: Box::new(parse_expr(operand_str)?),
        });
    }

    // Take and drop: `2 ↑ X`, `-1 ↓0 X`. The count is a whole number written
    // as a literal, so the shape that results is known where every shape is.
    for (glyph, dropping) in [('↑', false), ('↓', true)] {
        let Some(pos) = find_binary_op_position(expr_str, &glyph.to_string()) else {
            continue;
        };
        let written = expr_str[..pos].trim();
        let count = match parse_expr(written)? {
            Expr::Number(v) if v == v.trunc() && v != 0.0 && v.abs() <= 1e9 => v as i64,
            _ => {
                return Err(HarmonyDisruption::LoweringErr {
                    detail: format!(
                        "`{glyph}` takes a whole number of cells written as a literal, not `{written}`"
                    ),
                    line: 0,
                })
            }
        };
        let after = &expr_str[pos + glyph.len_utf8()..];
        let digits: String = after.chars().take_while(char::is_ascii_digit).collect();
        let operand_str = after[digits.len()..].trim();
        if operand_str.is_empty() {
            return Err(HarmonyDisruption::LoweringErr {
                detail: format!("`{glyph}` needs a space on its right"),
                line: 0,
            });
        }
        let axis = if digits.is_empty() { None } else { digits.parse().ok() };
        let operand = Box::new(parse_expr(operand_str)?);
        return Ok(if dropping {
            Expr::Drop { count, axis, operand }
        } else {
            Expr::Take { count, axis, operand }
        });
    }
    if expr_str.starts_with('↑') || expr_str.starts_with('↓') {
        return Err(HarmonyDisruption::LoweringErr {
            detail: "`↑` and `↓` take a count on their left: `2 ↑ X`, `-1 ↓ X`".to_string(),
            line: 0,
        });
    }

    // Reshape: `2 3 ⍴ X`. The shape is a list of whole numbers written as
    // literals, so the result's shape is known where every shape is: at
    // compile time. Binds as tightly as the prefix glyphs.
    if let Some(pos) = find_binary_op_position(expr_str, "⍴") {
        let written = expr_str[..pos].trim();
        let dims: Option<Vec<usize>> = written
            .split_whitespace()
            .map(|t| t.parse::<usize>().ok().filter(|d| *d >= 1))
            .collect();
        let Some(shape) = dims.filter(|d| !d.is_empty()) else {
            return Err(HarmonyDisruption::LoweringErr {
                detail: format!(
                    "`⍴` reshapes to a list of whole numbers written as literals, not to `{written}`"
                ),
                line: 0,
            });
        };
        let operand_str = expr_str[pos + '⍴'.len_utf8()..].trim();
        if operand_str.is_empty() {
            return Err(HarmonyDisruption::LoweringErr {
                detail: "`⍴` needs a space to reshape".to_string(),
                line: 0,
            });
        }
        return Ok(Expr::Reshape {
            shape,
            operand: Box::new(parse_expr(operand_str)?),
        });
    }

    // Transpose with a permutation: `1 0 ⍉ X`, source axis k to result axis
    // P[k]. Checked against the operand's rank once shapes are known.
    if let Some(pos) = find_binary_op_position(expr_str, "⍉") {
        let written = expr_str[..pos].trim();
        let axes: Option<Vec<usize>> = written
            .split_whitespace()
            .map(|t| t.parse::<usize>().ok())
            .collect();
        let Some(axes) = axes.filter(|a| !a.is_empty()) else {
            return Err(HarmonyDisruption::LoweringErr {
                detail: format!(
                    "`⍉` takes a permutation of the axes written as literals, not `{written}`"
                ),
                line: 0,
            });
        };
        let operand_str = expr_str[pos + '⍉'.len_utf8()..].trim();
        if operand_str.is_empty() {
            return Err(HarmonyDisruption::LoweringErr {
                detail: "`⍉` needs a space to transpose".to_string(),
                line: 0,
            });
        }
        return Ok(Expr::Transpose {
            axes: Some(axes),
            operand: Box::new(parse_expr(operand_str)?),
        });
    }

    // Transpose alone: ⍉X reverses the axes.
    if expr_str.starts_with('⍉') && expr_str.chars().count() > 1 {
        let operand_str = expr_str['⍉'.len_utf8()..].trim();
        if !operand_str.is_empty() {
            return Ok(Expr::Transpose {
                axes: None,
                operand: Box::new(parse_expr(operand_str)?),
            });
        }
    }

    // Roll, floor and ceiling as prefixes: `?X`, `⌊X`, `⌈X`. A `⌊` or `⌈`
    // with nothing on its left is monadic, as in APL; with something it is
    // the lesser or the greater, split off above.
    for (glyph, op) in [('?', BuiltinOp::Roll), ('⌊', BuiltinOp::Floor), ('⌈', BuiltinOp::Ceil)] {
        if let Some(rest) = expr_str.strip_prefix(glyph) {
            let operand = rest.trim();
            if !operand.is_empty() {
                return Ok(Expr::Builtin {
                    op,
                    operand: Box::new(parse_expr(operand)?),
                });
            }
        }
    }

    // Reverse: ⌽X reads the cell at the other end of the axis; ⌽0X names it.
    if expr_str.starts_with('⌽') && expr_str.chars().count() > 1 {
        let rest = &expr_str['⌽'.len_utf8()..];
        let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
        let operand_str = rest[digits.len()..].trim();
        if !operand_str.is_empty() {
            return Ok(Expr::Reverse {
                axis: if digits.is_empty() { None } else { digits.parse().ok() },
                operand: Box::new(parse_expr(operand_str)?),
            });
        }
    }

    // Grade: ⍋X and ⍒X, the positions that put each line along an axis in
    // order; ⍋0X names the axis.
    for (glyph, down) in [('⍋', false), ('⍒', true)] {
        if let Some(rest) = expr_str.strip_prefix(glyph) {
            let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
            let operand_str = rest[digits.len()..].trim();
            if !operand_str.is_empty() {
                return Ok(Expr::Grade {
                    down,
                    axis: if digits.is_empty() { None } else { digits.parse().ok() },
                    operand: Box::new(parse_expr(operand_str)?),
                });
            }
        }
    }

    // Index: ⍳X is the coordinate of each cell of X along an axis, from
    // zero; ⍳0X names the axis.
    if expr_str.starts_with('⍳') && expr_str.chars().count() > 1 {
        let rest = &expr_str['⍳'.len_utf8()..];
        let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
        let operand_str = rest[digits.len()..].trim();
        if !operand_str.is_empty() {
            return Ok(Expr::Index {
                axis: if digits.is_empty() { None } else { digits.parse().ok() },
                operand: Box::new(parse_expr(operand_str)?),
            });
        }
    }

    // Unary audit tracer $
    if expr_str.starts_with('$') {
        let sub = parse_expr(expr_str['$'.len_utf8()..].trim())?;
        return Ok(Expr::AuditTrace(Box::new(sub)));
    }

    // Numeric literals
    if let Ok(num) = expr_str.parse::<f64>() {
        return Ok(Expr::Number(num));
    }

    // Variable / Space identifier
    if !expr_str.is_empty() {
        return Ok(Expr::Var(expr_str.to_string()));
    }

    // Line 0: the caller knows which line this was.
    Err(HarmonyDisruption::GlyphErr {
        symbol: expr_str.to_string(),
        line: 0,
        column: 0,
    })
}

fn find_binary_op_position(s: &str, op: &str) -> Option<usize> {
    let mut depth = 0;
    let op_bytes = op.as_bytes();

    for (i, c) in s.char_indices().rev() {
        if c == ')' {
            depth += 1;
        } else if c == '(' {
            depth -= 1;
        } else if depth == 0 && s.as_bytes()[i..].starts_with(op_bytes) {
            // The operator right after ◇ or ◈ names the fold, so it is part of
            // the glyph rather than a binary operator splitting the expression.
            if s[..i].ends_with('◇') || s[..i].ends_with('◈') {
                continue;
            }
            // A + or - that follows another operator is a sign on the number to
            // its right, not a split point. Without this, `A × -3.0` breaks at
            // the minus and leaves `A ×` behind as if it were a name.
            if matches!(op, "+" | "-" | "⌽" | "⍉" | "⌊" | "⌈") && is_sign_position(&s[..i]) {
                continue;
            }
            let lhs = s[..i].trim();
            let rhs = s[i + op_bytes.len()..].trim();
            if !lhs.is_empty() && !rhs.is_empty() {
                return Some(i);
            }
        }
    }
    None
}

/// Whether a `+` or `-` at the end of `before` would be a sign rather than a
/// binary operator: nothing precedes it, or what does is itself an operator.
fn is_sign_position(before: &str) -> bool {
    // An exponent's sign belongs to its number: `1e-3`, `2.5E+4`. Without
    // this the minus split `1e-3` into a space `1e` and a 3.
    if let Some(stem) = before.strip_suffix(['e', 'E']) {
        let start = stem
            .char_indices()
            .rev()
            .take_while(|(_, c)| c.is_ascii_digit() || *c == '.')
            .last()
            .map(|(i, _)| i);
        if let Some(start) = start {
            let mantissa = &stem[start..];
            let lead = stem[..start].chars().next_back();
            if mantissa.chars().any(|c| c.is_ascii_digit())
                && mantissa.parse::<f64>().is_ok()
                && !lead.is_some_and(|c| c.is_alphanumeric() || c == '_')
            {
                return true;
            }
        }
    }

    let trimmed = before.trim_end();

    // An axis index can sit between a glyph and the sign, as in `◈×0 -3.0`.
    // Digits only follow a glyph there, so stepping over them and finding one
    // settles it.
    let stripped = trimmed.trim_end_matches(|c: char| c.is_ascii_digit());
    if stripped.len() < trimmed.len() {
        let mut tail = stripped.chars();
        let last = tail.next_back();
        let before_last = tail.next_back();
        if matches!(last, Some('▷' | '▽' | '□' | '⍳' | '⌽' | '↑' | '↓' | '⍋' | '⍒'))
            || (matches!(last, Some('+' | '-' | '×' | '*' | '>' | '<'))
                && matches!(before_last, Some('◇' | '◈')))
        {
            return true;
        }
    }

    // A function's name is not an operand, so a `-` right after one is a
    // sign on its argument: `exp -3.0`, `A mix -1.0`. Without this the name
    // was left standing alone as a space nobody declared.
    let word_start = trimmed
        .char_indices()
        .rev()
        .take_while(|(_, c)| c.is_alphanumeric() || *c == '_')
        .last()
        .map(|(i, _)| i);
    if let Some(start) = word_start {
        let word = &trimmed[start..];
        if BuiltinOp::ALL.contains(&word) || function_named(word).is_some() {
            return true;
        }
    }

    match trimmed.chars().next_back() {
        None => true,
        Some(c) => matches!(
            c,
            '+' | '-' | '×' | '*' | '/' | '^' | '⌈' | '⌊' | '|' | '>' | '<' | '=' | '('
                | ':' | '→' | '◇' | '◈' | '▷' | '▽' | '□' | '⍳' | '⌽' | '⍴' | '⍉' | '↑' | '↓' | '⌷'
                | '⍋' | '⍒' | '◐' | '?'
                | '!' | '$'
        ),
    }
}

fn is_enclosed_by_outer_parens(s: &str) -> bool {
    if !s.starts_with('(') || !s.ends_with(')') {
        return false;
    }
    let mut depth = 0;
    let char_count = s.chars().count();
    for (i, c) in s.chars().enumerate() {
        if c == '(' {
            depth += 1;
        } else if c == ')' {
            depth -= 1;
            if depth == 0 && i < char_count - 1 {
                return false;
            }
        }
    }
    depth == 0
}

/// Static space declaration validation (Undeclared space throws HarmonyDisruption::SpaceErr)
pub fn validate_space_declarations(block: &ToposBlock) -> Result<()> {
    let mut declared_spaces = HashSet::new();

    // A space that shadowed a function name would make `exp X` ambiguous.
    for (index, stmt) in block.statements.iter().enumerate() {
        let name = match stmt {
            Statement::SpaceDef(d) => Some(&d.name),
            Statement::ExtBind(b) => Some(&b.space.name),
            Statement::Flow {
                target: FlowTarget::Var(n),
                ..
            }
            | Statement::Iterate { target: n, .. } => Some(n),
            _ => None,
        };
        if let Some(name) = name {
            if BuiltinOp::ALL.contains(&name.as_str()) {
                return Err(HarmonyDisruption::GlyphErr {
                    symbol: name.clone(),
                    line: block.line_of(index),
                    column: 1,
                });
            }
        }
    }

    for stmt in &block.statements {
        match stmt {
            Statement::SpaceDef(decl) => {
                declared_spaces.insert(decl.name.clone());
            }
            Statement::ExtBind(bind) => {
                declared_spaces.insert(bind.space.name.clone());
            }
            _ => {}
        }
    }

    // Spaces some flow has written so far. A `⇒` may only iterate one of
    // these: its starting value is part of what it computes, so the program
    // has to have spelled that value out.
    let mut written: HashSet<String> = HashSet::new();

    for (index, stmt) in block.statements.iter().enumerate() {
        let line = block.line_of(index);
        match stmt {
            Statement::Flow { src, target } => {
                check_expr_spaces(src, &declared_spaces, line)?;
                match target {
                    FlowTarget::Var(var_name) => {
                        declared_spaces.insert(var_name.clone());
                        written.insert(var_name.clone());
                    }
                    FlowTarget::Equilibrium => {
                        written.insert("OUTPUT".to_string());
                    }
                }
            }
            Statement::Iterate { prelude, src, target } => {
                for flow in prelude {
                    if let Statement::Flow {
                        src,
                        target: FlowTarget::Var(t),
                    } = flow
                    {
                        check_expr_spaces(src, &declared_spaces, line)?;
                        declared_spaces.insert(t.clone());
                        written.insert(t.clone());
                    }
                }
                check_expr_spaces(src, &declared_spaces, line)?;
                if !written.contains(target) {
                    return Err(HarmonyDisruption::IterateErr {
                        detail: format!(
                            "`⇒ {target}` needs a starting value: write {target} with a flow first, \
                             e.g. `INPUT → {target}`"
                        ),
                        line,
                    });
                }
            }
            Statement::Constraint(expr) | Statement::AuditTrace(expr) => {
                check_expr_spaces(expr, &declared_spaces, line)?;
            }
            Statement::Walk { source, item, body, lines, kept, .. } => {
                if !declared_spaces.contains(source) {
                    return Err(HarmonyDisruption::SpaceErr { space_name: source.clone(), line });
                }
                declared_spaces.insert(item.clone());
                for (flow, body_line) in body.iter().zip(lines) {
                    if let Statement::Flow { src, target: FlowTarget::Var(t) } = flow {
                        check_expr_spaces(src, &declared_spaces, *body_line)?;
                        declared_spaces.insert(t.clone());
                        written.insert(t.clone());
                    }
                }
                for (_, history) in kept {
                    if BuiltinOp::ALL.contains(&history.as_str()) {
                        return Err(HarmonyDisruption::GlyphErr { symbol: history.clone(), line, column: 1 });
                    }
                    declared_spaces.insert(history.clone());
                    written.insert(history.clone());
                }
            }
            _ => {}
        }
    }

    Ok(())
}

fn check_expr_spaces(expr: &Expr, declared: &HashSet<String>, line: usize) -> Result<()> {
    match expr {
        Expr::Var(name) => {
            if name != "𝜏" && name != "τ" && !declared.contains(name) {
                return Err(HarmonyDisruption::SpaceErr {
                    space_name: name.clone(),
                    line,
                });
            }
        }
        Expr::Shift { operand: inner, .. }
        | Expr::Reduce { operand: inner, .. }
        | Expr::Scan { operand: inner, .. }
        | Expr::Builtin { operand: inner, .. }
        | Expr::Lift { operand: inner, .. }
        | Expr::Index { operand: inner, .. }
        | Expr::Rotate { operand: inner, .. }
        | Expr::Reverse { operand: inner, .. }
        | Expr::Reshape { operand: inner, .. }
        | Expr::Transpose { operand: inner, .. }
        | Expr::Take { operand: inner, .. }
        | Expr::Drop { operand: inner, .. }
        | Expr::Grade { operand: inner, .. }
        | Expr::AuditTrace(inner) => {
            check_expr_spaces(inner, declared, line)?;
        }
        Expr::BinaryOp { lhs, rhs, .. } | Expr::Gather { index: lhs, operand: rhs } => {
            check_expr_spaces(lhs, declared, line)?;
            check_expr_spaces(rhs, declared, line)?;
        }
        Expr::Pick { mask, then, other } => {
            for part in [mask, then, other] {
                check_expr_spaces(part, declared, line)?;
            }
        }
        Expr::Call { args, .. } => {
            for arg in args {
                check_expr_spaces(arg, declared, line)?;
            }
        }
        Expr::Number(_) => {}
    }
    Ok(())
}

/// Static equilibrium point validation (Missing = throws HarmonyDisruption::FlowErr)
pub fn validate_flow_equilibrium(block: &ToposBlock) -> Result<()> {
    let has_eq = block.statements.iter().any(|stmt| match stmt {
        Statement::Flow { target, .. } => *target == FlowTarget::Equilibrium,
        _ => false,
    });

    if !has_eq {
        // The line of the last flow, where the `=` would go.
        let line = block.lines.last().copied().unwrap_or(1).max(1);
        return Err(HarmonyDisruption::FlowErr { line });
    }
    Ok(())
}

/// Static shape and dimension mismatch check
pub fn validate_dimension_shapes(block: &ToposBlock) -> Result<()> {
    use std::collections::BTreeMap;

    let mut space_shapes = BTreeMap::new();

    // 1. Gather initial declared shapes
    for stmt in &block.statements {
        match stmt {
            Statement::SpaceDef(decl) => {
                space_shapes.insert(decl.name.clone(), decl.dimensions.clone());
            }
            Statement::ExtBind(bind) => {
                space_shapes.insert(bind.space.name.clone(), bind.space.dimensions.clone());
            }
            _ => {}
        }
    }

    // The one shape inference, shared with the compiler and the analysis.
    fn get_expr_shape(expr: &Expr, shapes: &BTreeMap<String, Vec<usize>>) -> Option<Vec<usize>> {
        expr_shape(expr, shapes)
    }

    // 2. Operands that cannot stretch against one another are an error, not an
    // unknown shape. Reporting it here names the line rather than letting the
    // mismatch surface as a silently skipped check.
    fn check_broadcast(
        expr: &Expr,
        shapes: &BTreeMap<String, Vec<usize>>,
        line: usize,
    ) -> Result<()> {
        match expr {
            Expr::BinaryOp { lhs, rhs, .. } => {
                check_broadcast(lhs, shapes, line)?;
                check_broadcast(rhs, shapes, line)?;
                if let (Some(l), Some(r)) =
                    (get_expr_shape(lhs, shapes), get_expr_shape(rhs, shapes))
                {
                    if broadcast_shapes(&l, &r).is_none() {
                        return Err(HarmonyDisruption::DimensionErr {
                            space_a: format!("{}", crate::symbolic::ExprGlyphs(lhs)),
                            shape_a: l,
                            space_b: format!("{}", crate::symbolic::ExprGlyphs(rhs)),
                            shape_b: r,
                            line,
                        });
                    }
                }
            }
            Expr::Shift { operand: inner, .. }
            | Expr::Reduce { operand: inner, .. }
            | Expr::Scan { operand: inner, .. }
            | Expr::Builtin { operand: inner, .. }
            | Expr::Lift { operand: inner, .. }
            | Expr::Index { operand: inner, .. }
            | Expr::Rotate { operand: inner, .. }
            | Expr::Reverse { operand: inner, .. }
            | Expr::Reshape { operand: inner, .. }
            | Expr::AuditTrace(inner) => check_broadcast(inner, shapes, line)?,
            // A grade names an axis its operand has to have.
            Expr::Grade { axis, operand, .. } => {
                check_broadcast(operand, shapes, line)?;
                if let (Some(a), Some(inner)) = (axis, get_expr_shape(operand, shapes)) {
                    if *a >= inner.len() {
                        return Err(HarmonyDisruption::LoweringErr {
                            detail: format!("a grade along axis {a} of {inner:?}, which has no such axis"),
                            line,
                        });
                    }
                }
            }
            // The three stretch against each other as two operands do; the
            // first pair that cannot is the one named.
            Expr::Pick { mask, then, other } => {
                let parts = [mask, then, other];
                for part in parts {
                    check_broadcast(part, shapes, line)?;
                }
                for (i, a) in parts.iter().enumerate() {
                    for b in &parts[i + 1..] {
                        if let (Some(l), Some(r)) = (get_expr_shape(a, shapes), get_expr_shape(b, shapes)) {
                            if broadcast_shapes(&l, &r).is_none() {
                                return Err(HarmonyDisruption::DimensionErr {
                                    space_a: format!("{}", crate::symbolic::ExprGlyphs(a)),
                                    shape_a: l,
                                    space_b: format!("{}", crate::symbolic::ExprGlyphs(b)),
                                    shape_b: r,
                                    line,
                                });
                            }
                        }
                    }
                }
            }
            // The positions are checked like any expression; the space read
            // is addressed absolutely and need not match them in shape.
            Expr::Gather { index, .. } => check_broadcast(index, shapes, line)?,
            Expr::Call { args, .. } => {
                for arg in args {
                    check_broadcast(arg, shapes, line)?;
                }
            }
            // A take or drop that leaves nothing, or names an axis the
            // operand has not got, is an error here with a line.
            Expr::Take { count, axis, operand } | Expr::Drop { count, axis, operand } => {
                check_broadcast(operand, shapes, line)?;
                let dropping = matches!(expr, Expr::Drop { .. });
                if let Some(inner) = get_expr_shape(operand, shapes) {
                    if taken_shape(&inner, *axis, *count, dropping).is_none() {
                        return Err(HarmonyDisruption::LoweringErr {
                            detail: format!(
                                "`{} {}` of {inner:?} leaves nothing, or names an axis it has not got",
                                count,
                                if dropping { "↓" } else { "↑" }
                            ),
                            line,
                        });
                    }
                }
            }
            // A permutation that does not fit the operand is an error here,
            // with a line, rather than an unknown shape later.
            Expr::Transpose { axes, operand } => {
                check_broadcast(operand, shapes, line)?;
                if let Some(inner) = get_expr_shape(operand, shapes) {
                    if transpose_axes(inner.len(), axes.as_deref()).is_none() {
                        return Err(HarmonyDisruption::LoweringErr {
                            detail: format!(
                                "`⍉` needs a permutation of the {} axes of {:?}, not {:?}",
                                inner.len(),
                                inner,
                                axes.clone().unwrap_or_default()
                            ),
                            line,
                        });
                    }
                }
            }
            Expr::Var(_) | Expr::Number(_) => {}
        }
        Ok(())
    }

    // Whether every space `expr` reads has a shape known by now: if so, a
    // shape `expr_shape` cannot give is absent, not unknown.
    fn knows_every_space(expr: &Expr, shapes: &BTreeMap<String, Vec<usize>>) -> bool {
        match expr {
            Expr::Var(name) => shapes.contains_key(name),
            Expr::Number(_) => true,
            Expr::BinaryOp { lhs, rhs, .. } => {
                knows_every_space(lhs, shapes) && knows_every_space(rhs, shapes)
            }
            Expr::Gather { index, operand } => {
                knows_every_space(index, shapes) && knows_every_space(operand, shapes)
            }
            Expr::Pick { mask, then, other } => [mask, then, other].iter().all(|p| knows_every_space(p, shapes)),
            Expr::Call { args, .. } => args.iter().all(|a| knows_every_space(a, shapes)),
            Expr::Shift { operand, .. }
            | Expr::Builtin { operand, .. }
            | Expr::Rotate { operand, .. }
            | Expr::Reverse { operand, .. }
            | Expr::Reshape { operand, .. }
            | Expr::Transpose { operand, .. }
            | Expr::Take { operand, .. }
            | Expr::Drop { operand, .. }
            | Expr::Index { operand, .. }
            | Expr::Lift { operand, .. }
            | Expr::Scan { operand, .. }
            | Expr::Reduce { operand, .. }
            | Expr::Grade { operand, .. }
            | Expr::AuditTrace(operand) => knows_every_space(operand, shapes),
        }
    }

    // A flow of literals alone has no shape, and neither has a fold or a scan
    // of them: the reference interpreter refuses both when it runs, so they
    // are refused here, before any target is made from them.
    fn check_has_shape(expr: &Expr, shapes: &BTreeMap<String, Vec<usize>>, line: usize) -> Result<()> {
        if !knows_every_space(expr, shapes) {
            return Ok(());
        }
        if get_expr_shape(expr, shapes).is_none() {
            return Err(HarmonyDisruption::LoweringErr {
                detail: "an expression with no space in it has no shape".to_string(),
                line,
            });
        }
        fn shapeless_fold(expr: &Expr, shapes: &BTreeMap<String, Vec<usize>>) -> Option<&'static str> {
            match expr {
                Expr::Reduce { operand, .. } if get_expr_shape(operand, shapes).is_none() => {
                    Some("a fold needs an operand with a shape")
                }
                Expr::Scan { operand, .. } if get_expr_shape(operand, shapes).is_none() => {
                    Some("a scan needs an operand with a shape")
                }
                Expr::BinaryOp { lhs, rhs, .. } => {
                    shapeless_fold(lhs, shapes).or_else(|| shapeless_fold(rhs, shapes))
                }
                Expr::Gather { index, operand } => {
                    shapeless_fold(index, shapes).or_else(|| shapeless_fold(operand, shapes))
                }
                Expr::Pick { mask, then, other } => {
                    [mask, then, other].iter().find_map(|p| shapeless_fold(p, shapes))
                }
                Expr::Call { args, .. } => args.iter().find_map(|a| shapeless_fold(a, shapes)),
                Expr::Shift { operand, .. }
                | Expr::Builtin { operand, .. }
                | Expr::Rotate { operand, .. }
                | Expr::Reverse { operand, .. }
                | Expr::Reshape { operand, .. }
                | Expr::Transpose { operand, .. }
                | Expr::Take { operand, .. }
                | Expr::Drop { operand, .. }
                | Expr::Index { operand, .. }
                | Expr::Lift { operand, .. }
                | Expr::Scan { operand, .. }
                | Expr::Reduce { operand, .. }
                | Expr::Grade { operand, .. }
                | Expr::AuditTrace(operand) => shapeless_fold(operand, shapes),
                Expr::Var(_) | Expr::Number(_) => None,
            }
        }
        match shapeless_fold(expr, shapes) {
            Some(detail) => Err(HarmonyDisruption::LoweringErr {
                detail: detail.to_string(),
                line,
            }),
            None => Ok(()),
        }
    }

    // In the order the flows run, each target taking the shape its flow
    // produces before the next is checked: an intermediate's shape is known
    // to the flows after it, as it is to the interpreter, so a mismatch of
    // ranks between it and another (a fold's one cell against a lifted grid)
    // is an error with its line, not a kernel that reads past the cell.
    fn check_flow(
        src: &Expr,
        target: Option<&String>,
        shapes: &mut BTreeMap<String, Vec<usize>>,
        line: usize,
    ) -> Result<()> {
        check_broadcast(src, shapes, line)?;
        check_has_shape(src, shapes, line)?;
        if let (Some(target), Some(shape)) = (target, get_expr_shape(src, shapes)) {
            shapes.entry(target.clone()).or_insert(shape);
        }
        Ok(())
    }

    {
        let mut shapes = space_shapes.clone();
        for (index, stmt) in block.statements.iter().enumerate() {
            let line = block.line_of(index);
            match stmt {
                Statement::Flow { src, target } => {
                    let target = match target {
                        FlowTarget::Var(t) => Some(t),
                        FlowTarget::Equilibrium => None,
                    };
                    check_flow(src, target, &mut shapes, line)?
                }
                Statement::Constraint(src) => check_broadcast(src, &shapes, line)?,
                Statement::Iterate { prelude, src, .. } => {
                    for flow in prelude {
                        if let Statement::Flow { src, target } = flow {
                            let target = match target {
                                FlowTarget::Var(t) => Some(t),
                                FlowTarget::Equilibrium => None,
                            };
                            check_flow(src, target, &mut shapes, line)?;
                        }
                    }
                    check_flow(src, None, &mut shapes, line)?
                }
                Statement::Walk { source, axis, item, body, lines, kept } => {
                    let mut local = shapes.clone();
                    if let Some(source_shape) = shapes.get(source) {
                        if let Some((a, _)) = walk_axis(source_shape, *axis) {
                            local.insert(item.clone(), walk_item_shape(source_shape, a));
                        }
                    }
                    for (flow, body_line) in body.iter().zip(lines) {
                        if let Statement::Flow { src, target: FlowTarget::Var(t) } = flow {
                            let held = local.get(t).cloned();
                            check_flow(src, Some(t), &mut local, *body_line)?;
                            // A carried space is read by the next item as
                            // it was: the body keeps its shape.
                            if let (Some(held), Some(made)) = (held, get_expr_shape(src, &local)) {
                                if held != made {
                                    return Err(HarmonyDisruption::DimensionErr {
                                        space_a: format!("{}", crate::symbolic::ExprGlyphs(src)),
                                        shape_a: made,
                                        space_b: t.clone(),
                                        shape_b: held,
                                        line: *body_line,
                                    });
                                }
                            }
                        }
                    }
                    let made = walk_shapes(source, *axis, item, body, kept, &shapes)
                        .map_err(|detail| HarmonyDisruption::LoweringErr { detail, line })?;
                    for (name, shape) in made {
                        shapes.insert(name, shape);
                    }
                }
                _ => {}
            }
        }
    }

    // 3. Validate shapes across flows
    for (index, stmt) in block.statements.iter().enumerate() {
        // An iteration writes back into the space it reads, so the body has
        // to produce exactly that space's shape — nothing to infer here.
        if let Statement::Iterate { prelude, src, target } = stmt {
            // The prelude's targets take the shapes their flows produce.
            for flow in prelude {
                if let Statement::Flow {
                    src,
                    target: FlowTarget::Var(t),
                } = flow
                {
                    if let Some(shape) = get_expr_shape(src, &space_shapes) {
                        space_shapes.entry(t.clone()).or_insert(shape);
                    }
                }
            }
            let body = get_expr_shape(src, &space_shapes);
            let held = space_shapes.get(target).cloned();
            if let (Some(body), Some(held)) = (body, held) {
                if body != held {
                    return Err(HarmonyDisruption::DimensionErr {
                        space_a: format!("{} ⇒", crate::symbolic::ExprGlyphs(src)),
                        shape_a: body,
                        space_b: target.clone(),
                        shape_b: held,
                        line: block.line_of(index),
                    });
                }
            }
            continue;
        }
        if let Statement::Walk { source, axis, item, body, kept, .. } = stmt {
            if let Ok(made) = walk_shapes(source, *axis, item, body, kept, &space_shapes) {
                for (name, shape) in made {
                    space_shapes.insert(name, shape);
                }
            }
            continue;
        }
        if let Statement::Flow { src, target } = stmt {
            let src_shape = get_expr_shape(src, &space_shapes);
            match target {
                FlowTarget::Var(var_name) => {
                    if let Some(target_shape) = space_shapes.get(var_name).cloned() {
                        if let Some(ref s_shape) = src_shape {
                            if *s_shape != target_shape {
                                return Err(HarmonyDisruption::DimensionErr {
                                    space_a: format!("{}", crate::symbolic::ExprGlyphs(src)),
                                    shape_a: s_shape.clone(),
                                    space_b: var_name.clone(),
                                    shape_b: target_shape,
                                    line: block.line_of(index),
                                });
                            }
                        }
                    } else if let Some(ref s_shape) = src_shape {
                        space_shapes.insert(var_name.clone(), s_shape.clone());
                    }
                }
                FlowTarget::Equilibrium => {
                    // Output verification if needed
                }
            }
        }
    }

    Ok(())
}

