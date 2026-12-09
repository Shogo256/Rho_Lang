// SPDX-License-Identifier: AGPL-3.0-only
//! Symbolic expansion of a ρ program, shared by every constraint backend.
//!
//! A constraint talks about one cell, but that cell's value is defined by the
//! flows that ran before it, and a shift reaches into neighbouring cells. This
//! module inlines those definitions into a single expression tree whose only
//! free terms are cells of spaces nobody writes — that is, the caller's input —
//! and boundary flags. Both are genuinely free, so a counterexample found over
//! this tree corresponds to a real input.

use crate::ast::*;
use std::collections::BTreeMap;
use std::fmt;

/// Comparison used by a masking operator or a constraint.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cmp {
    Gt,
    Lt,
    Gte,
    Lte,
    Eq,
}

impl Cmp {
    pub fn from_op(op: &BinaryOpKind) -> Option<Cmp> {
        match op {
            BinaryOpKind::Gt => Some(Cmp::Gt),
            BinaryOpKind::Lt => Some(Cmp::Lt),
            BinaryOpKind::Gte => Some(Cmp::Gte),
            BinaryOpKind::Lte => Some(Cmp::Lte),
            BinaryOpKind::Eq => Some(Cmp::Eq),
            _ => None,
        }
    }
}

impl fmt::Display for Cmp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match self {
            Cmp::Gt => ">",
            Cmp::Lt => "<",
            Cmp::Gte => ">=",
            Cmp::Lte => "<=",
            Cmp::Eq => "==",
        };
        write!(f, "{s}")
    }
}

/// A fully expanded scalar value at one cell.
///
/// `PartialEq` is structural, which is what lets the interval backend notice
/// that both operands of a product are the same expression.
#[derive(Debug, Clone, PartialEq)]
pub enum Sym {
    /// A cell of an unwritten space, named `SPACE@offset`. Ranges over all reals.
    Free(String),
    /// A coordinate along an axis: which cell this is, the analysis does not
    /// know, but it lies between 0 and the extent less one.
    Coordinate { name: String, extent: usize },
    Const(f64),
    Add(Box<Sym>, Box<Sym>),
    Sub(Box<Sym>, Box<Sym>),
    Mul(Box<Sym>, Box<Sym>),
    Div(Box<Sym>, Box<Sym>),
    Pow(Box<Sym>, Box<Sym>),
    /// The greater and the lesser of two values.
    Max(Box<Sym>, Box<Sym>),
    Min(Box<Sym>, Box<Sym>),
    /// APL's residue of the right by the left: the sign of the left, or the
    /// right itself when the left is zero.
    Residue(Box<Sym>, Box<Sym>),
    /// `lhs` where the comparison holds, `0` elsewhere.
    Mask {
        cmp: Cmp,
        lhs: Box<Sym>,
        rhs: Box<Sym>,
    },
    /// A shift that may or may not sit on a boundary; `flag` names the choice.
    Boundary {
        flag: String,
        interior: Box<Sym>,
    },
    /// The same space read at some other cell — a reversal, a rotation, a
    /// reshape, a transpose. Which cell is not known, and its range is the
    /// space's; what it is not is this cell, so `⌽X × X` is not a square.
    /// difftest found the analysis calling it one: `X > (⌽X × X)` was
    /// claimed non-negative and produced -6.17.
    Elsewhere {
        what: String,
        inner: Box<Sym>,
    },
    /// `◐`: one of two values, which one the mask decides cell by cell.
    Either(Box<Sym>, Box<Sym>),
    /// A named function applied to a value.
    Named {
        op: BuiltinOp,
        operand: Box<Sym>,
    },
    /// The result of folding an axis away. A constraint speaks about one cell,
    /// and a fold's cell is a function of many, so it is modelled by what the
    /// fold's operator can produce rather than expanded term by term.
    Fold {
        op: FoldOp,
        id: usize,
    },
}

/// What a named function needs of its argument.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Domain {
    /// `log` is undefined at zero and below.
    Positive,
    /// `sqrt` of a negative is not a real number.
    NonNegative,
}

impl fmt::Display for Domain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Domain::Positive => write!(f, "must be positive"),
            Domain::NonNegative => write!(f, "must not be negative"),
        }
    }
}

/// A constraint lifted to `lhs cmp rhs` over expanded values.
pub struct Obligation {
    pub source: String,
    pub cmp: Cmp,
    pub lhs: Sym,
    pub rhs: Sym,
    pub line: usize,
}

pub struct Expansion {
    pub obligations: Vec<Obligation>,
    /// Every division that appears in a lowered flow: text, denominator, line.
    pub divisions: Vec<(String, Sym, usize)>,
    /// Every argument that has to stay inside a function's domain: the call as
    /// written, the argument, the bound it must respect, and the line.
    pub domains: Vec<(String, Sym, Domain, usize)>,
    /// The value written at the equilibrium point, expanded through every flow
    /// that produced it. This is what a caller of the kernel actually receives.
    pub output: Option<Sym>,
}

struct Builder<'a> {
    /// Flow definitions in source order: (target, source expression).
    defs: &'a [(String, Expr)],
    /// Which definitions are a `⇒` rather than a `→`.
    looped: &'a [bool],
    /// For a definition evaluated inside a loop — the `⇒` itself, or a flow
    /// of its prelude — the loop's target, which it reads as the iterate.
    iterate_target: &'a [Option<String>],
    shapes: &'a BTreeMap<String, Vec<usize>>,
    fallback_shape: Vec<usize>,
    tau: f64,
    folds: usize,
    /// Nodes built, counted to measure a definition's expansion.
    nodes: usize,
    /// The definitions read as free values rather than substituted.
    cut: Vec<bool>,
}

/// The most nodes a definition may expand to and still be substituted.
/// Substitution copies a definition into every place that reads it, so a
/// chain of flows that each read the previous one more than once — the seven
/// layers of an NTT, say — grows by that factor per flow, and expanding it
/// whole exhausted memory. A definition past the limit is read as a free
/// value named for it and the cell: any real, which keeps every bound sound
/// and loses only the precision that looking further back would have given.
/// The choice belongs to the definition, not to the order of reading, so
/// both operands of `X × X` are still the same value and still a square.
const EXPANSION_LIMIT: usize = 1 << 14;

impl Builder<'_> {
    /// Decide, in source order, which definitions are too large to
    /// substitute. Each is measured with the earlier decisions in force, so
    /// a measurement costs at most its reads times the limit.
    fn decide_cuts(&mut self) {
        let defs = self.defs;
        for (idx, (_, def)) in defs.iter().enumerate() {
            if self.looped[idx] {
                continue;
            }
            self.nodes = 0;
            let _ = self.build(def, idx, 0);
            self.cut[idx] = self.nodes > EXPANSION_LIMIT;
        }
    }

    /// Whether `name`, read while expanding definition `at`, is that
    /// definition's own iterate rather than an earlier flow's value.
    fn is_iterate_of(&self, at: usize, name: &str) -> bool {
        matches!(self.iterate_target.get(at), Some(Some(t)) if t == name)
    }

    /// What a `⇒` leaves in its target. Nothing is assumed about it: the
    /// iterate is a free value, which is sound and is all the intervals need.
    fn iterate_value(&self, idx: usize, name: &str, offset: i64) -> Sym {
        Sym::Free(format!("{name}⇒{idx}@{}", offset_tag(offset)))
    }

    fn shape_of(&self, name: &str) -> Vec<usize> {
        self.shapes
            .get(name)
            .cloned()
            .unwrap_or_else(|| self.fallback_shape.clone())
    }

    /// Expand `expr` as it would be evaluated by flow `before` at cell offset
    /// `offset`. Substituting a space always moves to an earlier flow, so the
    /// recursion is bounded by the number of flows.
    fn build(&mut self, expr: &Expr, before: usize, offset: i64) -> Sym {
        self.nodes += 1;
        match expr {
            Expr::Number(v) => Sym::Const(*v),
            Expr::Var(name) if is_tau(name) => Sym::Const(self.tau),
            Expr::Var(name) => {
                // Inside the body of a `⇒`, its own target is the iterate,
                // not the starting value the previous flow wrote.
                if self.is_iterate_of(before, name) {
                    return self.iterate_value(before, name, offset);
                }
                match self.definition(name, before) {
                    Some((idx, _)) if self.looped[idx] => self.iterate_value(idx, name, offset),
                    // The definition's index is in the name, so two
                    // definitions of one space are never taken for the same
                    // value; the same cell of one definition is, rightly.
                    Some((idx, _)) if self.cut[idx] => {
                        Sym::Free(format!("{name}#{idx}@{}", offset_tag(offset)))
                    }
                    Some((idx, def)) => self.build(&def, idx, offset),
                    None => Sym::Free(format!("{name}@{offset}")),
                }
            }
            Expr::AuditTrace(inner) | Expr::Lift { operand: inner, .. } => {
                self.build(inner, before, offset)
            }
            // Expanded away before the analysis; an unknown value if not.
            Expr::Call { .. } => Sym::Free(format!("call@{}", offset_tag(offset))),
            // A rotation reads the same space `by` cells along; which cell
            // that is after the wrap is not known for "any cell", but every
            // cell's expansion has the same range, so the relative offset
            // serves. A reversal's partner is likewise some cell of the same
            // space, and is given this cell's own expansion for its range.
            Expr::Rotate { by, axis, operand } => match place_name(operand) {
                Some(name) => {
                    let stride = axis_geometry(&self.shape_of(&name), *axis)
                        .map(|(stride, _)| stride as i64)
                        .unwrap_or(1);
                    Sym::Elsewhere {
                        what: format!("rotate{by}_{}", offset_tag(offset)),
                        inner: Box::new(self.build(&Expr::Var(name), before, offset + by * stride)),
                    }
                }
                None => Sym::Free(format!("rotate@{}", offset_tag(offset))),
            },
            Expr::Reverse { operand, .. } => match place_name(operand) {
                Some(name) => Sym::Elsewhere {
                    what: format!("reverse{}", offset_tag(offset)),
                    inner: Box::new(self.build(&Expr::Var(name), before, offset)),
                },
                None => Sym::Free(format!("reverse@{}", offset_tag(offset))),
            },
            // A read at a position the data decides: some cell of the space,
            // or zero where the position is none of its cells — a boundary
            // the flag names. The position's own expansion is built for what
            // it obliges (a division in it, say) and then dropped.
            Expr::Gather { index, operand } => {
                let _ = self.build(index, before, offset);
                match place_name(operand) {
                    Some(name) => Sym::Boundary {
                        flag: format!("gather{}", offset_tag(offset)),
                        interior: Box::new(self.build(&Expr::Var(name), before, offset)),
                    },
                    None => Sym::Free(format!("gather@{}", offset_tag(offset))),
                }
            }
            // A reshaped or transposed read is some cell of the same space too.
            Expr::Reshape { operand, .. } | Expr::Transpose { operand, .. } => {
                match place_name(operand) {
                    Some(name) => Sym::Elsewhere {
                        what: format!("rearranged{}", offset_tag(offset)),
                        inner: Box::new(self.build(&Expr::Var(name), before, offset)),
                    },
                    None => Sym::Free(format!("rearranged@{}", offset_tag(offset))),
                }
            }
            // A take or drop reads the same space `offset` cells along; a take
            // longer than its axis may read past it and get zero, which is a
            // boundary the flag names.
            Expr::Take { count, axis, operand } | Expr::Drop { count, axis, operand } => {
                let dropping = matches!(expr, Expr::Drop { .. });
                let Some(name) = place_name(operand) else {
                    return Sym::Free(format!("taken@{}", offset_tag(offset)));
                };
                let shape = self.shape_of(&name);
                let Some((stride, extent)) = axis_geometry(&shape, *axis) else {
                    return Sym::Const(0.0);
                };
                let along = taken_offset(extent, *count, dropping);
                let interior = self.build(&Expr::Var(name), before, offset + along * stride as i64);
                if !dropping && count.unsigned_abs() as usize > extent {
                    Sym::Boundary {
                        flag: format!("pad_o{}_s{stride}_e{extent}", offset_tag(offset)),
                        interior: Box::new(interior),
                    }
                } else {
                    interior
                }
            }
            // A constraint speaks about any cell, so its coordinate is a free
            // value within the axis; the operand is only measured.
            // A grade's cell is a position along its axis: a whole number
            // below the axis's length, as an index's is.
            Expr::Grade { down, axis, operand } => {
                let extent = place_name(operand)
                    .and_then(|name| axis_geometry(&self.shape_of(&name), *axis))
                    .map(|(_, extent)| extent);
                let glyph = if *down { "⍒" } else { "⍋" };
                match extent {
                    Some(extent) => Sym::Coordinate {
                        name: format!(
                            "{glyph}{}{}@{}",
                            place_name(operand).unwrap_or_default(),
                            axis.map(|a| a.to_string()).unwrap_or_default(),
                            offset_tag(offset)
                        ),
                        extent,
                    },
                    None => Sym::Free(format!("{glyph}@{}", offset_tag(offset))),
                }
            }
            Expr::Index { axis, operand } => {
                let extent = place_name(operand)
                    .and_then(|name| axis_geometry(&self.shape_of(&name), *axis))
                    .map(|(_, extent)| extent);
                match extent {
                    Some(extent) => Sym::Coordinate {
                        name: format!("⍳{}@{}", axis.map(|a| a.to_string()).unwrap_or_default(), offset_tag(offset)),
                        extent,
                    },
                    None => Sym::Free(format!("⍳@{}", offset_tag(offset))),
                }
            }

            // A named function keeps the cell it was applied to, so it can be
            // reasoned about pointwise. `ind` is bounded on both ends.
            Expr::Builtin { op, operand } => {
                let inner = self.build(operand, before, offset);
                Sym::Named {
                    op: *op,
                    operand: Box::new(inner),
                }
            }
            Expr::Shift { dir, axis, operand } => {
                let Some(name) = place_name(operand) else {
                    return Sym::Free(format!("shift@{offset}"));
                };
                let shape = self.shape_of(&name);
                let Some((stride, extent)) = axis_geometry(&shape, *axis) else {
                    return Sym::Const(0.0);
                };
                if extent <= 1 {
                    return Sym::Const(0.0);
                }
                let next = match dir {
                    ShiftDir::Positive => offset - stride as i64,
                    ShiftDir::Negative => offset + stride as i64,
                };
                // The flag names a boundary *condition*, not an occurrence. Two
                // reads of the same neighbour in one expression — `GX × GX`, say
                // — sit on the boundary together or not at all, so they must
                // share a flag. Giving each occurrence its own let the solver
                // pick different answers for the same cell and reject valid
                // programs.
                let flag = format!(
                    "edge_o{}_s{stride}_e{extent}_{}",
                    offset_tag(offset),
                    match dir {
                        ShiftDir::Positive => "p",
                        ShiftDir::Negative => "n",
                    }
                );
                let interior = self.build(&Expr::Var(name), before, next);
                Sym::Boundary {
                    flag,
                    interior: Box::new(interior),
                }
            }
            // A fold collapses many cells into one, so a single-cell view of
            // the program cannot expand it. It becomes an opaque value whose
            // range the interval backend still bounds.
            Expr::Scan { op, operand, .. } | Expr::Reduce { op, operand, .. } => {
                let _ = self.build(operand, before, offset);
                self.folds += 1;
                Sym::Fold {
                    op: *op,
                    id: self.folds,
                }
            }

            // Either value, whole: the one not chosen goes nowhere. The mask
            // is built for what it obliges, as a gather's position is.
            Expr::Pick { mask, then, other } => {
                let _ = self.build(mask, before, offset);
                Sym::Either(
                    Box::new(self.build(then, before, offset)),
                    Box::new(self.build(other, before, offset)),
                )
            }
            Expr::BinaryOp { op, lhs, rhs } => {
                let l = self.build(lhs, before, offset);
                let r = self.build(rhs, before, offset);
                match op {
                    BinaryOpKind::Add => Sym::Add(Box::new(l), Box::new(r)),
                    BinaryOpKind::Sub => Sym::Sub(Box::new(l), Box::new(r)),
                    BinaryOpKind::Mul => Sym::Mul(Box::new(l), Box::new(r)),
                    BinaryOpKind::Div => Sym::Div(Box::new(l), Box::new(r)),
                    BinaryOpKind::Pow => Sym::Pow(Box::new(l), Box::new(r)),
                    BinaryOpKind::Max => Sym::Max(Box::new(l), Box::new(r)),
                    BinaryOpKind::Min => Sym::Min(Box::new(l), Box::new(r)),
                    BinaryOpKind::Residue => Sym::Residue(Box::new(l), Box::new(r)),
                    other => Sym::Mask {
                        cmp: Cmp::from_op(other).unwrap_or(Cmp::Eq),
                        lhs: Box::new(l),
                        rhs: Box::new(r),
                    },
                }
            }
        }
    }

    /// The definition of `name` in force just before flow `before`.
    fn definition(&self, name: &str, before: usize) -> Option<(usize, Expr)> {
        self.defs[..before.min(self.defs.len())]
            .iter()
            .enumerate()
            .rev()
            .find(|(_, (target, _))| target == name)
            .map(|(idx, (_, expr))| (idx, expr.clone()))
    }
}

/// Expand every `!` constraint and collect the divisions the program performs.
pub fn expand(block: &ToposBlock, tau: f64) -> Expansion {
    let mut shapes: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for stmt in &block.statements {
        match stmt {
            Statement::SpaceDef(d) => {
                shapes.insert(d.name.clone(), d.dimensions.clone());
            }
            Statement::ExtBind(b) => {
                shapes.insert(b.space.name.clone(), b.space.dimensions.clone());
            }
            _ => {}
        }
    }
    let fallback_shape = shapes
        .get("INPUT")
        .cloned()
        .or_else(|| shapes.values().next().cloned())
        .unwrap_or_else(|| vec![4]);

    // Flow definitions in order, and where each constraint sits among them.
    let mut defs: Vec<(String, Expr)> = Vec::new();
    let mut looped: Vec<bool> = Vec::new();
    let mut iterate_target: Vec<Option<String>> = Vec::new();
    let mut def_lines: Vec<usize> = Vec::new();
    let mut constraints: Vec<(usize, Expr, usize)> = Vec::new();
    for (index, stmt) in block.statements.iter().enumerate() {
        match stmt {
            Statement::Flow { src, target } => {
                let name = match target {
                    FlowTarget::Var(n) => n.clone(),
                    FlowTarget::Equilibrium => "OUTPUT".to_string(),
                };
                // The shape a flow writes is the shape of what it flows; the
                // grid's is only a last resort. A shift's boundary flag is
                // free either way, but an index's extent is not.
                let inferred = expr_shape(src, &shapes).unwrap_or_else(|| fallback_shape.clone());
                shapes.entry(name.clone()).or_insert(inferred);
                defs.push((name, src.clone()));
                looped.push(false);
                iterate_target.push(None);
                def_lines.push(block.line_of(index));
            }
            Statement::Iterate { prelude, src, target } => {
                // The prelude's flows are evaluated every round, reading the
                // iterate; they are definitions in their own right, tied to
                // the loop.
                for flow in prelude {
                    if let Statement::Flow {
                        src,
                        target: FlowTarget::Var(t),
                    } = flow
                    {
                        let inferred = expr_shape(src, &shapes).unwrap_or_else(|| fallback_shape.clone());
                        shapes.entry(t.clone()).or_insert(inferred);
                        defs.push((t.clone(), src.clone()));
                        looped.push(false);
                        iterate_target.push(Some(target.clone()));
                        def_lines.push(block.line_of(index));
                    }
                }
                let inferred = expr_shape(src, &shapes).unwrap_or_else(|| fallback_shape.clone());
                shapes.entry(target.clone()).or_insert(inferred);
                defs.push((target.clone(), src.clone()));
                looped.push(true);
                iterate_target.push(Some(target.clone()));
                def_lines.push(block.line_of(index));
            }
            // A walk carries values from item to item, which a one-cell
            // view of the program cannot follow: every space it writes is a
            // free value, read as a loop's iterate is, before its body as
            // after. Its flows are definitions too, so what they divide by
            // and take roots of is still looked at.
            Statement::Walk { source, axis, item, body, kept, .. } => {
                let line = block.line_of(index);
                if let Ok(made) = walk_shapes(source, *axis, item, body, kept, &shapes) {
                    for (name, shape) in made {
                        shapes.entry(name).or_insert(shape);
                    }
                }
                let mut written: Vec<String> = vec![item.clone()];
                for flow in body {
                    if let Statement::Flow { target: FlowTarget::Var(t), .. } = flow {
                        written.push(t.clone());
                    }
                }
                written.extend(kept.iter().map(|(_, h)| h.clone()));
                for name in &written {
                    defs.push((name.clone(), Expr::Var(name.clone())));
                    looped.push(true);
                    iterate_target.push(None);
                    def_lines.push(line);
                }
                for flow in body {
                    if let Statement::Flow { src, target: FlowTarget::Var(t) } = flow {
                        defs.push((t.clone(), src.clone()));
                        looped.push(true);
                        iterate_target.push(None);
                        def_lines.push(line);
                    }
                }
                for name in kept.iter().map(|(_, h)| h) {
                    defs.push((name.clone(), Expr::Var(name.clone())));
                    looped.push(true);
                    iterate_target.push(None);
                    def_lines.push(line);
                }
            }
            Statement::Constraint(expr) => {
                constraints.push((defs.len(), expr.clone(), block.line_of(index)))
            }
            _ => {}
        }
    }

    let defs_snapshot = defs.clone();
    let mut builder = Builder {
        defs: &defs_snapshot,
        looped: &looped,
        iterate_target: &iterate_target,
        shapes: &shapes,
        fallback_shape,
        tau,
        folds: 0,
        nodes: 0,
        cut: vec![false; defs_snapshot.len()],
    };
    builder.decide_cuts();

    // One entry per division written in the source, with its denominator
    // expanded in the context of the flow that performs it.
    let mut divisions = Vec::new();
    let mut domains = Vec::new();
    for (idx, (_, expr)) in defs_snapshot.iter().enumerate() {
        let line = def_lines.get(idx).copied().unwrap_or(0);
        collect_divisions(expr, idx, line, &mut builder, &mut divisions);
        collect_domains(expr, idx, line, &mut builder, &mut domains);
    }

    let mut obligations = Vec::new();
    for (at, expr, line) in &constraints {
        let source = format!("{}", ExprGlyphs(expr));
        let (cmp, lhs, rhs) = match expr {
            Expr::BinaryOp { op, lhs, rhs } if Cmp::from_op(op).is_some() => (
                Cmp::from_op(op).unwrap(),
                builder.build(lhs, *at, 0),
                builder.build(rhs, *at, 0),
            ),
            other => (Cmp::Eq, builder.build(other, *at, 0), Sym::Const(0.0)),
        };
        obligations.push(Obligation {
            source,
            cmp,
            lhs,
            rhs,
            line: *line,
        });
    }

    // The last flow is what the caller sees; expand it so its range can be
    // stated as part of the kernel's contract.
    let output = defs_snapshot
        .len()
        .checked_sub(1)
        .map(|last| builder.build(&defs_snapshot[last].1, last, 0));

    Expansion {
        obligations,
        divisions,
        domains,
        output,
    }
}

/// Record every division written in `expr`, expanding each denominator as flow
/// `at` would evaluate it.
fn collect_divisions(
    expr: &Expr,
    at: usize,
    line: usize,
    builder: &mut Builder,
    out: &mut Vec<(String, Sym, usize)>,
) {
    match expr {
        Expr::BinaryOp { op, lhs, rhs } => {
            if matches!(op, BinaryOpKind::Div) {
                let denom = builder.build(rhs, at, 0);
                out.push((format!("{}", ExprGlyphs(expr)), denom, line));
            }
            collect_divisions(lhs, at, line, builder, out);
            collect_divisions(rhs, at, line, builder, out);
        }
        Expr::Gather { index, operand } => {
            collect_divisions(index, at, line, builder, out);
            collect_divisions(operand, at, line, builder, out);
        }
        // Both values are computed whichever is chosen, so a division in
        // either is one the program performs.
        Expr::Pick { mask, then, other } => {
            for part in [mask, then, other] {
                collect_divisions(part, at, line, builder, out);
            }
        }
        Expr::Shift { operand: inner, .. }
        | Expr::Reduce { operand: inner, .. }
        | Expr::Scan { operand: inner, .. }
        | Expr::Builtin { operand: inner, .. }
        | Expr::Lift { operand: inner, .. }
        | Expr::Rotate { operand: inner, .. }
        | Expr::Reverse { operand: inner, .. }
        | Expr::Reshape { operand: inner, .. }
        | Expr::Transpose { operand: inner, .. }
        | Expr::Take { operand: inner, .. }
        | Expr::Drop { operand: inner, .. }
        | Expr::AuditTrace(inner) => {
            collect_divisions(inner, at, line, builder, out)
        }
        Expr::Call { args, .. } => {
            for arg in args {
                collect_divisions(arg, at, line, builder, out);
            }
        }
        // An index measures its operand and never evaluates it; a grade
        // reads a space and divides nothing.
        Expr::Var(_) | Expr::Number(_) | Expr::Index { .. } | Expr::Grade { .. } => {}
    }
}

/// Render a signed offset as an identifier fragment.
fn offset_tag(offset: i64) -> String {
    if offset < 0 {
        format!("m{}", offset.unsigned_abs())
    } else {
        offset.to_string()
    }
}

/// Record every argument a named function constrains.
fn collect_domains(
    expr: &Expr,
    at: usize,
    line: usize,
    builder: &mut Builder,
    out: &mut Vec<(String, Sym, Domain, usize)>,
) {
    match expr {
        Expr::Builtin { op, operand } => {
            let needs = match op {
                BuiltinOp::Log => Some(Domain::Positive),
                BuiltinOp::Sqrt => Some(Domain::NonNegative),
                _ => None,
            };
            if let Some(domain) = needs {
                let argument = builder.build(operand, at, 0);
                out.push((format!("{}", ExprGlyphs(expr)), argument, domain, line));
            }
            collect_domains(operand, at, line, builder, out);
        }
        Expr::BinaryOp { lhs, rhs, .. } | Expr::Gather { index: lhs, operand: rhs } => {
            collect_domains(lhs, at, line, builder, out);
            collect_domains(rhs, at, line, builder, out);
        }
        Expr::Pick { mask, then, other } => {
            for part in [mask, then, other] {
                collect_domains(part, at, line, builder, out);
            }
        }
        Expr::Shift { operand: inner, .. }
        | Expr::Reduce { operand: inner, .. }
        | Expr::Scan { operand: inner, .. }
        | Expr::Lift { operand: inner, .. }
        | Expr::Rotate { operand: inner, .. }
        | Expr::Reverse { operand: inner, .. }
        | Expr::Reshape { operand: inner, .. }
        | Expr::Transpose { operand: inner, .. }
        | Expr::Take { operand: inner, .. }
        | Expr::Drop { operand: inner, .. }
        | Expr::AuditTrace(inner) => collect_domains(inner, at, line, builder, out),
        Expr::Call { args, .. } => {
            for arg in args {
                collect_domains(arg, at, line, builder, out);
            }
        }
        Expr::Var(_) | Expr::Number(_) | Expr::Index { .. } | Expr::Grade { .. } => {}
    }
}

fn is_tau(name: &str) -> bool {
    name == "𝜏" || name == "τ"
}

fn place_name(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Var(name) => Some(name.clone()),
        Expr::AuditTrace(inner) => place_name(inner),
        _ => None,
    }
}

/// Render an expression back in RHO glyphs for diagnostics.
pub struct ExprGlyphs<'a>(pub &'a Expr);

impl fmt::Display for ExprGlyphs<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            Expr::Number(v) => write!(f, "{v}"),
            Expr::Var(name) => write!(f, "{name}"),
            Expr::AuditTrace(inner) => write!(f, "$ {}", ExprGlyphs(inner)),
            Expr::Lift { axis, operand } => write!(f, "□{axis}{}", ExprGlyphs(operand)),
            Expr::Index { axis, operand } => match axis {
                Some(a) => write!(f, "⍳{a}{}", ExprGlyphs(operand)),
                None => write!(f, "⍳{}", ExprGlyphs(operand)),
            },
            Expr::Grade { down, axis, operand } => {
                let glyph = if *down { "⍒" } else { "⍋" };
                match axis {
                    Some(a) => write!(f, "{glyph}{a}{}", ExprGlyphs(operand)),
                    None => write!(f, "{glyph}{}", ExprGlyphs(operand)),
                }
            }
            Expr::Rotate { by, axis, operand } => match axis {
                Some(a) => write!(f, "({by} ⌽{a} {})", ExprGlyphs(operand)),
                None => write!(f, "({by} ⌽ {})", ExprGlyphs(operand)),
            },
            Expr::Reverse { axis, operand } => match axis {
                Some(a) => write!(f, "⌽{a}{}", ExprGlyphs(operand)),
                None => write!(f, "⌽{}", ExprGlyphs(operand)),
            },
            Expr::Gather { index, operand } => {
                write!(f, "({} ⌷ {})", ExprGlyphs(index), ExprGlyphs(operand))
            }
            Expr::Reshape { shape, operand } => {
                let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
                write!(f, "({} ⍴ {})", dims.join(" "), ExprGlyphs(operand))
            }
            Expr::Transpose { axes, operand } => match axes {
                Some(perm) => {
                    let dims: Vec<String> = perm.iter().map(|d| d.to_string()).collect();
                    write!(f, "({} ⍉ {})", dims.join(" "), ExprGlyphs(operand))
                }
                None => write!(f, "⍉{}", ExprGlyphs(operand)),
            },
            Expr::Call { name, args } => {
                write!(f, "{name}")?;
                for arg in args {
                    write!(f, " {}", ExprGlyphs(arg))?;
                }
                Ok(())
            }
            Expr::Take { count, axis, operand } | Expr::Drop { count, axis, operand } => {
                let glyph = if matches!(self.0, Expr::Drop { .. }) { "↓" } else { "↑" };
                match axis {
                    Some(a) => write!(f, "({count} {glyph}{a} {})", ExprGlyphs(operand)),
                    None => write!(f, "({count} {glyph} {})", ExprGlyphs(operand)),
                }
            }
            Expr::Shift { dir, axis, operand } => match axis {
                Some(a) => write!(f, "{dir}{a}{}", ExprGlyphs(operand)),
                None => write!(f, "{dir}{}", ExprGlyphs(operand)),
            },
            Expr::Builtin { op, operand } => write!(f, "{op} {}", ExprGlyphs(operand)),
            Expr::Reduce { op, axis, operand } => match axis {
                Some(a) => write!(f, "{op}{a}{}", ExprGlyphs(operand)),
                None => write!(f, "{op}{}", ExprGlyphs(operand)),
            },
            Expr::Scan { op, axis, operand } => {
                let running = format!("{op}").replace('◇', "◈");
                match axis {
                    Some(a) => write!(f, "{running}{a}{}", ExprGlyphs(operand)),
                    None => write!(f, "{running}{}", ExprGlyphs(operand)),
                }
            }
            Expr::BinaryOp { op, lhs, rhs } => {
                write!(f, "({} {} {})", ExprGlyphs(lhs), op, ExprGlyphs(rhs))
            }
            Expr::Pick { mask, then, other } => write!(
                f,
                "(◐ {} {} {})",
                ExprGlyphs(mask),
                ExprGlyphs(then),
                ExprGlyphs(other)
            ),
        }
    }
}
