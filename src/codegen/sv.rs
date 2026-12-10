// SPDX-License-Identifier: AGPL-3.0-only
//! A program as a circuit: SystemVerilog for a streaming pipeline that takes
//! one cell per clock, in row-major order, and gives one cell per clock back.
//!
//! A ρ program is a static dataflow: every `→` is a function of a cell and
//! its neighbours, and nothing depends on data for its shape or its control.
//! That is what a pipeline is. Each flow becomes a stage: its sources pass
//! through delay lines long enough to hold the furthest neighbour on either
//! side, the stage reads the taps, and the target is one more register. A
//! shift along the innermost axis is a tap one cell away; along an outer
//! axis it is a tap one line away — the line buffer of every stencil
//! accelerator, here because the language said so. Boundary cells read zero,
//! decided by the cell's coordinates, which a counter carries along.
//!
//! Every stream carries a valid bit. A stage's lines advance only on a valid
//! cell, and when a source's cells have all arrived the stage pushes zeros
//! through for one cell more than its reach, so the last cells come out. A
//! fold is a stage with one accumulator per line across the folded axis; it
//! emits a cell whenever a line completes, so its stream is sparse, and what
//! reads it follows its valids. A scan emits on every cell. Streams of one
//! origin — the dense inputs, or one fold's output — are aligned by clocks;
//! a flow that mixes origins, or broadcasts, is a replay (below).
//!
//! The cells are SystemVerilog `real`: IEEE double in simulation, with the
//! same libm the interpreter and the kernel call, so Verilator's run is held
//! to the interpreter bit for bit. `real` does not synthesise; this is the
//! structure and the timing of the circuit, one cell per cycle, with the
//! arithmetic units left to a later step (fixed point, or floating-point
//! cores). What is in the subset so far: `→`, arithmetic, comparisons as
//! masks, the greater and the lesser, the residue, the named functions,
//! `?`, `⌊` `⌈`, `⍳`, shifts along any axis, chains of flows, folds and
//! scans along any axis, folds of folds, and `⇒`: the spaces a fixed point
//! reads are captured into memories, streamed out again every round through
//! an update stage into a second buffer while the largest move is taken,
//! until the move is within 𝜏 or the cap is reached, and the result is
//! streamed out for what follows. A flow whose sources do not share one
//! timing, or that broadcasts a smaller space (`□`, a length-1 axis), is a
//! replay: its sources are captured into memories and the result's cells
//! are streamed out of them, the broadcast ones read at the mapped place —
//! which is what makes a matrix product a circuit. Inside a `⇒` a fold or
//! a broadcast makes the round two passes: the first streams the grid
//! through the folds, the second replays it with their results. A turn —
//! `⌽ ⍉ ⍴ ↑ ↓` — and `⌷` read their space out of a replay's memory at a
//! place computed from the cell's coordinates, or from the data. A body of
//! flows inside `⇒` becomes stages of the round. `◐` (a choice) is a multiplexer.
//! A grade is a stage of its own whose replay ranks each line between the
//! capture and the read-out, one comparison a clock, and streams the
//! positions. A walk (`⍀`) is a loop of one round per item: the item, the
//! carried spaces and what the body reads from outside stream through the
//! body's stages, what the body leaves in a carried space is written into
//! its other buffer, and a kept space's cells into its history; after the
//! last item the carried spaces and the histories stream out. Not yet: a
//! shift of a lifted value, a flow with no space in it, and in fixed point
//! the transcendental functions.

use crate::ast::*;
use crate::error::{HarmonyDisruption, Result};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

/// What the cells are made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Numbers {
    /// SystemVerilog `real`: a double in simulation, not synthesisable.
    /// The structure and timing of the circuit, with the arithmetic units
    /// left for later.
    Real,
    /// Two's complement of `width` bits with `frac` fraction bits — a
    /// datapath Yosys synthesises. The reference is `numeric::Fixed`: sums
    /// wrap, products floor, quotients truncate toward zero, a division by
    /// zero is zero. exp, log, sqrt, sin, cos and a fractional power are
    /// refused.
    Fixed { width: u32, frac: u32 },
}

impl Numbers {
    /// The SystemVerilog type of a cell.
    fn ty(self) -> String {
        match self {
            Numbers::Real => "real".to_string(),
            Numbers::Fixed { width, .. } => format!("logic signed [{}:0]", width - 1),
        }
    }

    /// A literal cell.
    fn lit(self, v: f64) -> String {
        match self {
            Numbers::Real => format!("rho_lit(64'h{:016X})", v.to_bits()),
            Numbers::Fixed { width, frac } => {
                let raw = fixed_raw(v, width, frac);
                format!("{width}'sh{:0w$X}", raw as u64 & mask(width), w = width.div_ceil(4) as usize)
            }
        }
    }
}

/// Bits enough to count from 0 to `n`.
fn bits(n: usize) -> usize {
    (usize::BITS - n.leading_zeros()).max(1) as usize
}

fn mask(width: u32) -> u64 {
    if width >= 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    }
}

/// `numeric::Fixed::from_f64` for a width and fraction known at run time.
fn fixed_raw(v: f64, width: u32, frac: u32) -> i64 {
    let max = (1i128 << (width - 1)) - 1;
    let min = -(1i128 << (width - 1));
    let wrap = |x: i128| -> i64 {
        let shift = 128 - width;
        ((x << shift) >> shift) as i64
    };
    if v.is_nan() {
        0
    } else if v == f64::INFINITY {
        max as i64
    } else if v == f64::NEG_INFINITY {
        min as i64
    } else {
        wrap((v * (1u64 << frac) as f64).round() as i128)
    }
}

/// What the emitter produced: the module, a Verilator harness for it, and
/// the numbers a caller needs to drive it.
#[derive(Debug)]
pub struct Circuit {
    pub module: String,
    pub harness: String,
    /// Input spaces in port order, with their cell counts.
    pub inputs: Vec<(String, usize)>,
    /// Cells of OUTPUT.
    pub output_cells: usize,
    /// Clocks from a cell entering to its output cell leaving.
    pub latency: usize,
    pub numbers: Numbers,
    /// What the circuit is made of, stage by stage, for `rhoc --explain`.
    pub explain: String,
}

/// What a simulation produced.
#[derive(Debug)]
pub struct Run {
    pub output: Vec<f64>,
    pub cycles: u64,
    /// Sweeps the `⇒` loops took, in all, and whether every one settled.
    pub sweeps: u64,
    pub converged: bool,
}

/// What a stage does with the cell it computes.
enum Kind {
    /// The cell is the target's cell.
    Flow,
    /// The cell joins an accumulator; a cell of the target leaves when a
    /// line along the axis completes.
    Fold { op: FoldOp, axis: usize, running: bool },
}

struct Stage {
    /// Position in the program: signal names carry it, since a space may be
    /// written by more than one flow (`T → OUTPUT` and then `OUTPUT → =`).
    index: usize,
    /// Target space (a fold's is a name of its own) and the shape the stage
    /// sweeps — the operand's, for a fold.
    target: String,
    shape: Vec<usize>,
    /// Clocks from a source cell of the stage's origin to the stage's cell.
    latency: usize,
    /// How far the furthest neighbour is, in cells.
    reach: usize,
    /// Source space -> (value signal, valid signal, its latency, chain length, centre tap).
    chains: BTreeMap<String, (String, String, usize, usize, usize)>,
    /// The expression, as SystemVerilog over the chains and `lets`.
    expr: String,
    /// The expression as lowered, with marks where its `parts` go.
    marked: String,
    parts: Vec<String>,
    /// In a fused circuit, the parts the expression reads more than once,
    /// each computed once per cell into a local before `expr`: a fused
    /// intermediate read by two terms, say, is one piece of logic.
    lets: Vec<(String, String)>,
    kind: Kind,
    /// For the update stage of a `⇒`: the signal that starts a round afresh.
    round_reset: Option<String>,
    /// For a stage with no streamed source: the valid that paces it.
    timing: Option<String>,
}

/// A space read at a mapped place rather than streamed: its memory, its own
/// shape, and which axes of the view a lift put there.
#[derive(Clone, Debug)]
struct BroadcastRead {
    memory: String,
    source_shape: Vec<usize>,
    lifted: Vec<bool>,
}

/// A stage whose sources are captured and streamed back in the result's
/// order: the main ones as streams, the broadcast ones read by place.
struct Replay {
    id: usize,
    cells: usize,
    main: Vec<(String, Stream)>,
    broadcast: Vec<(String, Stream)>,
    /// Inside a `⇒`: the signal that starts a round, at which the captures
    /// of the round's own streams begin again. A source from outside the
    /// loop is captured once and kept.
    round_reset: Option<String>,
    /// Origins made inside the loop, whose captures restart every round.
    per_round: BTreeSet<Origin>,
    /// For a grade's stage: the one main source is ranked, line by line,
    /// between its capture and the read-out, and the positions are what is
    /// read out.
    sort: Option<Sort>,
}

/// A grade's lines: `outer` of them before the axis, `extent` cells along
/// it, `inner` between two neighbours on it.
#[derive(Clone, Copy, Debug)]
struct Sort {
    outer: usize,
    extent: usize,
    inner: usize,
    down: bool,
}

impl Replay {
    /// Clocks from the first capture to the last cell read out: the
    /// capture, the read-out, and a sort's ranking, `extent` clocks for
    /// every cell.
    fn clocks(&self) -> usize {
        2 * self.cells + 8 + self.sort.map_or(0, |s| self.cells * s.extent)
    }
}

/// A `⇒`: which stage updates, what it reads, and where the result goes.
struct Loop {
    id: usize,
    target: String,
    /// Sources of the update, with the streams they are captured from.
    sources: Vec<(String, Stream)>,
    cells: usize,
    /// The stages of a round: the body's, the folds', the update's (last).
    first_stage: usize,
    update: usize,
    cap: usize,
    tau: f64,
}

/// A `⍀`: a loop of exactly as many rounds as the walk has items. A round
/// streams the item, the carried spaces and what the body reads from
/// outside through the body's stages; what the body leaves in a carried
/// space is written into its other buffer, and a kept space's cells into
/// its history at the item's place. After the last item the carried
/// spaces and the histories stream out.
struct Walk {
    id: usize,
    items: usize,
    /// The walked space: its stream, shape and axis.
    source: (String, Stream, Vec<usize>, usize),
    item_cells: usize,
    /// The shapes the round streams come in, each with its own valid.
    groups: Vec<Vec<usize>>,
    /// Carried spaces: name, the stream its first value comes on, cells,
    /// group, and the stream the body leaves its value on.
    carried: Vec<Carried>,
    /// Spaces from outside the walk the body reads: name, stream, cells, group.
    outside: Vec<(String, Stream, usize, usize)>,
    /// Kept spaces: the history's name, the value's shape, and the stream
    /// the body leaves each item's value on.
    kept: Vec<(String, Vec<usize>, (String, String))>,
    /// The body's stages, `first_stage..end_stage`.
    first_stage: usize,
    end_stage: usize,
}

/// A walk's carried space: name, the stream its first value comes on,
/// cells, group, and the (value, valid) the body leaves its value on.
type Carried = (String, Stream, usize, usize, (String, String));

impl Walk {
    fn group_cells(&self, g: usize) -> usize {
        self.groups[g].iter().product::<usize>().max(1)
    }

    /// Clocks a round streams for: the largest group.
    fn round_cells(&self) -> usize {
        (0..self.groups.len()).map(|g| self.group_cells(g)).max().unwrap_or(1)
    }

    /// Cells the walk streams out after its last item.
    fn out_cells(&self) -> usize {
        let carried = self.carried.iter().map(|c| c.2);
        let kept = self.kept.iter().map(|(_, shape, _)| shape.iter().product::<usize>().max(1) * self.items);
        carried.chain(kept).max().unwrap_or(1)
    }
}

/// Where a stream's timing comes from: the dense inputs of one shape, or
/// one fold's completions. Streams of one origin differ by whole clocks.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
struct Origin(String);

/// A stream: the signal, its valid, its latency, its origin, and the cells it carries.
#[derive(Clone, Debug)]
struct Stream {
    value: String,
    valid: String,
    latency: usize,
    origin: Origin,
    cells: usize,
}

fn unsupported(what: &str, line: usize) -> HarmonyDisruption {
    HarmonyDisruption::LoweringErr {
        detail: format!("{what} is not yet in the SystemVerilog subset (--emit-sv)"),
        line,
    }
}


/// The spaces an expression reads, and the furthest a shift reaches along
/// the buffer (in cells): the delay lines have to hold that much either side.
fn sources(expr: &Expr, shapes: &BTreeMap<String, Vec<usize>>, line: usize) -> Result<(BTreeSet<String>, usize)> {
    let mut out = BTreeSet::new();
    let mut reach = 0usize;
    fn walk(
        expr: &Expr,
        shapes: &BTreeMap<String, Vec<usize>>,
        line: usize,
        out: &mut BTreeSet<String>,
        reach: &mut usize,
    ) -> Result<()> {
        match expr {
            Expr::Number(_) => {}
            Expr::Var(name) => {
                if !is_tau(name) {
                    out.insert(name.clone());
                }
            }
            Expr::AuditTrace(inner) | Expr::Builtin { operand: inner, .. } => walk(inner, shapes, line, out, reach)?,
            Expr::BinaryOp { lhs, rhs, .. } => {
                walk(lhs, shapes, line, out, reach)?;
                walk(rhs, shapes, line, out, reach)?;
            }
            Expr::Pick { mask, then, other } => {
                for part in [mask, then, other] {
                    walk(part, shapes, line, out, reach)?;
                }
            }
            Expr::Shift { axis, operand, .. } => {
                let Expr::Var(name) = &**operand else {
                    return Err(unsupported("a shift of a computed value", line));
                };
                let shape = shapes.get(name).ok_or_else(|| unsupported(&format!("the shape of `{name}`"), line))?;
                let (stride, extent) = axis_geometry(shape, *axis).ok_or_else(|| unsupported("an axis past the shape", line))?;
                if extent > 1 {
                    *reach = (*reach).max(stride);
                }
                out.insert(name.clone());
            }
            Expr::Index { operand, .. } => {
                // A coordinate reads no cell, but it takes the space's
                // timing: the stage counts the space's cells to know where
                // it is, so the space is a source of the stage all the same.
                let Expr::Var(name) = &**operand else {
                    return Err(unsupported("`⍳` of a computed value", line));
                };
                out.insert(name.clone());
            }
            // A fold or scan was made a stage of its own before this walk;
            // only its name is left in the expression.
            Expr::Reduce { .. } | Expr::Scan { .. } => return Err(unsupported("a fold inside a fold's own line", line)),
            // A grade was made a stage of its own, which reads its space.
            Expr::Grade { operand, .. } => {
                let Expr::Var(name) = &**operand else {
                    return Err(unsupported("a grade of a computed value", line));
                };
                out.insert(name.clone());
            }
            // A lift reads its space at a mapped place; the place is the
            // stage's business (see `usage`), the space is a source.
            Expr::Lift { operand, .. } => walk(operand, shapes, line, out, reach)?,
            // A turn reads its space at a computed place, out of memory.
            Expr::Rotate { operand, .. }
            | Expr::Reverse { operand, .. }
            | Expr::Reshape { operand, .. }
            | Expr::Transpose { operand, .. }
            | Expr::Take { operand, .. }
            | Expr::Drop { operand, .. } => {
                let Expr::Var(name) = &**operand else {
                    return Err(unsupported("a turn of a computed value", line));
                };
                out.insert(name.clone());
            }
            Expr::Gather { index, operand } => {
                let Expr::Var(name) = &**operand else {
                    return Err(unsupported("`⌷` of a computed value", line));
                };
                out.insert(name.clone());
                walk(index, shapes, line, out, reach)?;
            }
            Expr::Call { name, .. } => return Err(unsupported(&format!("the call to `{name}`, which was not expanded"), line)),
        }
        Ok(())
    }
    walk(expr, shapes, line, &mut out, &mut reach)?;
    Ok((out, reach))
}

fn is_tau(name: &str) -> bool {
    name == "𝜏" || name == "τ"
}

/// How each space is read: every set of lifts around a read of it, one
/// read of the replay's memory each; a shift or `⍳` cannot read a lifted
/// space.
fn usage(expr: &Expr, line: usize, lifts: &mut Vec<usize>, out: &mut BTreeMap<String, BTreeSet<Vec<usize>>>) -> Result<()> {
    match expr {
        Expr::Var(name) => {
            if is_tau(name) {
                return Ok(());
            }
            out.entry(name.clone()).or_default().insert(lifts.clone());
        }
        Expr::Lift { axis, operand } => {
            lifts.push(*axis);
            usage(operand, line, lifts, out)?;
            lifts.pop();
        }
        Expr::Shift { operand, .. } | Expr::Index { operand, .. } => {
            if !lifts.is_empty() {
                return Err(unsupported("a shift or `⍳` of a lifted space", line));
            }
            usage(operand, line, lifts, out)?;
        }
        Expr::AuditTrace(inner) | Expr::Builtin { operand: inner, .. } => usage(inner, line, lifts, out)?,
        Expr::Gather { index, .. } => {
            if !lifts.is_empty() {
                return Err(unsupported("a lift of an index by value", line));
            }
            usage(index, line, lifts, out)?;
        }
        Expr::Rotate { .. } | Expr::Reverse { .. } | Expr::Reshape { .. } | Expr::Transpose { .. } | Expr::Take { .. } | Expr::Drop { .. } => {
            if !lifts.is_empty() {
                return Err(unsupported("a lift of a turn", line));
            }
        }
        // A lift around a fold applies to the fold's result, not to what
        // the fold reads.
        Expr::Reduce { operand: inner, .. } | Expr::Scan { operand: inner, .. } => {
            let mut none = Vec::new();
            usage(inner, line, &mut none, out)?;
        }
        Expr::BinaryOp { lhs, rhs, .. } => {
            usage(lhs, line, lifts, out)?;
            usage(rhs, line, lifts, out)?;
        }
        Expr::Pick { mask, then, other } => {
            for part in [mask, then, other] {
                usage(part, line, lifts, out)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// The spaces a turn or `⌷` reads by place: captured whole, never streamed.
fn turned(expr: &Expr, out: &mut BTreeSet<String>) {
    match expr {
        Expr::Rotate { operand, .. }
        | Expr::Reverse { operand, .. }
        | Expr::Reshape { operand, .. }
        | Expr::Transpose { operand, .. }
        | Expr::Take { operand, .. }
        | Expr::Drop { operand, .. } => {
            if let Expr::Var(name) = &**operand {
                out.insert(name.clone());
            }
        }
        Expr::Gather { index, operand } => {
            if let Expr::Var(name) = &**operand {
                out.insert(name.clone());
            }
            turned(index, out);
        }
        Expr::AuditTrace(inner)
        | Expr::Builtin { operand: inner, .. }
        | Expr::Lift { operand: inner, .. }
        | Expr::Shift { operand: inner, .. }
        | Expr::Reduce { operand: inner, .. }
        | Expr::Scan { operand: inner, .. } => turned(inner, out),
        Expr::BinaryOp { lhs, rhs, .. } => {
            turned(lhs, out);
            turned(rhs, out);
        }
        Expr::Pick { mask, then, other } => {
            for part in [mask, then, other] {
                turned(part, out);
            }
        }
        _ => {}
    }
}

/// The shape a space is viewed at under `lifts`, and which of the view's
/// axes the lifts put there.
fn lifted_view(shape: &[usize], lifts: &[usize]) -> Option<(Vec<usize>, Vec<bool>)> {
    let mut view = shape.to_vec();
    let mut marks = vec![false; shape.len()];
    for &axis in lifts.iter().rev() {
        if axis > view.len() {
            return None;
        }
        view.insert(axis, 1);
        marks.insert(axis, true);
    }
    Some((view, marks))
}

/// One stage's expression over its chains, as SystemVerilog `real`.
struct Lowering<'a> {
    shapes: &'a BTreeMap<String, Vec<usize>>,
    chains: &'a BTreeMap<String, (String, String, usize, usize, usize)>,
    /// The result shape, whose coordinates `pos` holds.
    shape: &'a [usize],
    /// The stage's number: its delay lines are `c<stage>_<source>`.
    stage: usize,
    tau: f64,
    line: usize,
    numbers: Numbers,
    /// Spaces read by place out of a memory rather than from a stream.
    broadcast: &'a BTreeMap<(String, Vec<usize>), BroadcastRead>,
    /// The parts that compute something, in the order lowered, each once,
    /// and where each is in that list.
    parts: RefCell<Vec<String>>,
    seen: RefCell<BTreeMap<String, usize>>,
}

impl Lowering<'_> {
    fn lower(&self, expr: &Expr) -> Result<String> {
        self.lower_with(expr, &[])
    }

    /// A part that computes something is set aside, and a mark stands for
    /// it in the text that reads it; the same part met again (the same
    /// text, so the same value at this cell) is the same mark. Parts are
    /// lowered children first, so a part's marks are of parts before it.
    /// `locals` puts the parts back.
    fn share(&self, text: String) -> String {
        if !text.contains('(') {
            return text;
        }
        let mut seen = self.seen.borrow_mut();
        let at = match seen.get(&text) {
            Some(&at) => at,
            None => {
                let mut parts = self.parts.borrow_mut();
                parts.push(text.clone());
                seen.insert(text, parts.len() - 1);
                parts.len() - 1
            }
        };
        format!("{MARK}{at}{MARK_END}")
    }

    /// The place in a broadcast source's memory that this cell reads: its
    /// coordinates along the axes the source has, zero where the source is
    /// one wide, nothing for an axis a lift put there.
    fn place(&self, read: &BroadcastRead) -> String {
        let mut terms: Vec<String> = Vec::new();
        let mut j = 0usize;
        for (a, lifted) in read.lifted.iter().enumerate() {
            if *lifted {
                continue;
            }
            let extent = read.source_shape.get(j).copied().unwrap_or(1);
            let stride: usize = read.source_shape[j + 1..].iter().product::<usize>().max(1);
            if extent > 1 && a < self.shape.len() {
                terms.push(if stride == 1 {
                    format!("pos[{a}]")
                } else {
                    format!("(pos[{a}] * {stride})")
                });
            }
            j += 1;
        }
        if terms.is_empty() {
            "0".to_string()
        } else {
            terms.join(" + ")
        }
    }

    fn lower_with(&self, expr: &Expr, lifts: &[usize]) -> Result<String> {
        let text = self.lower_part(expr, lifts)?;
        Ok(self.share(text))
    }

    fn lower_part(&self, expr: &Expr, lifts: &[usize]) -> Result<String> {
        Ok(match expr {
            Expr::Number(v) => self.numbers.lit(*v),
            Expr::Var(name) if is_tau(name) => self.numbers.lit(self.tau),
            Expr::Var(name) => match self.broadcast.get(&(name.clone(), lifts.to_vec())) {
                Some(read) => format!("{}[{}]", read.memory, self.place(read)),
                None => {
                    let (_, _, _, _, centre) = &self.chains[name];
                    format!("c{}_{}[{centre}]", self.stage, ident(name))
                }
            },
            Expr::Lift { axis, operand } => {
                let mut nested = lifts.to_vec();
                nested.push(*axis);
                self.lower_with(operand, &nested)?
            }
            // A turn: the space read out of the replay's memory at a place
            // computed from this cell's coordinates, as the interpreter
            // computes it.
            Expr::Rotate { axis, operand, .. } | Expr::Reverse { axis, operand } if matches!(**operand, Expr::Var(_)) => {
                let name = match &**operand { Expr::Var(n) => n.clone(), _ => unreachable!() };
                let shape = self.shapes[&name].clone();
                let a = axis.unwrap_or_else(|| default_axis(&shape));
                let (stride, extent) = axis_geometry(&shape, Some(a)).ok_or_else(|| unsupported("an axis past the shape", self.line))?;
                let along = match expr {
                    Expr::Rotate { by, .. } => {
                        let k = by.rem_euclid(extent as i64);
                        format!("(((pos[{a}] + {k}) % {extent}) * {stride})")
                    }
                    _ => format!("(({} - pos[{a}]) * {stride})", extent - 1),
                };
                let mut terms = vec![along];
                for (i, _) in shape.iter().enumerate() {
                    if i != a {
                        let (st, _) = axis_geometry(&shape, Some(i)).unwrap_or((1, 1));
                        terms.push(format!("(pos[{i}] * {st})"));
                    }
                }
                format!("rpm{}_{}[{}]", self.stage, ident(&name), terms.join(" + "))
            }
            Expr::Transpose { axes, operand } if matches!(**operand, Expr::Var(_)) => {
                let name = match &**operand { Expr::Var(n) => n.clone(), _ => unreachable!() };
                let shape = self.shapes[&name].clone();
                let perm = transpose_axes(shape.len(), axes.as_deref())
                    .ok_or_else(|| unsupported("a transpose that is not a permutation of the axes", self.line))?;
                let terms: Vec<String> = (0..shape.len())
                    .map(|k| {
                        let (st, _) = axis_geometry(&shape, Some(k)).unwrap_or((1, 1));
                        format!("(pos[{}] * {st})", perm[k])
                    })
                    .collect();
                format!("rpm{}_{}[{}]", self.stage, ident(&name), terms.join(" + "))
            }
            Expr::Reshape { shape: target, operand } if matches!(**operand, Expr::Var(_)) => {
                let name = match &**operand { Expr::Var(n) => n.clone(), _ => unreachable!() };
                let count = self.shapes[&name].iter().product::<usize>().max(1);
                let wanted = target.iter().product::<usize>().max(1);
                // The cell's flat index reads round the source when short.
                if wanted <= count {
                    format!("rpm{}_{}[nc{}]", self.stage, ident(&name), self.stage)
                } else {
                    format!("rpm{}_{}[nc{} % {count}]", self.stage, ident(&name), self.stage)
                }
            }
            Expr::Take { count, axis, operand } | Expr::Drop { count, axis, operand } if matches!(**operand, Expr::Var(_)) => {
                let name = match &**operand { Expr::Var(n) => n.clone(), _ => unreachable!() };
                let dropping = matches!(expr, Expr::Drop { .. });
                let shape = self.shapes[&name].clone();
                let a = axis.unwrap_or_else(|| default_axis(&shape));
                let extent = shape[a];
                let offset = taken_offset(extent, *count, dropping);
                let mut terms: Vec<String> = Vec::new();
                for (b, _) in shape.iter().enumerate() {
                    let (st, _) = axis_geometry(&shape, Some(b)).unwrap_or((1, 1));
                    if b == a {
                        terms.push(format!("((pos[{a}] + ({offset})) * {st})"));
                    } else {
                        terms.push(format!("(pos[{b}] * {st})"));
                    }
                }
                format!(
                    "(((pos[{a}] + ({offset}) >= 0) && (pos[{a}] + ({offset}) < {extent})) ? rpm{}_{}[{}] : {})",
                    self.stage,
                    ident(&name),
                    terms.join(" + "),
                    self.numbers.lit(0.0)
                )
            }
            // Index by value: the place is the data's, floored; zero where it
            // is no place of the space.
            Expr::Gather { index, operand } if matches!(**operand, Expr::Var(_)) => {
                let name = match &**operand { Expr::Var(n) => n.clone(), _ => unreachable!() };
                let count = self.shapes[&name].iter().product::<usize>().max(1);
                let v = self.lower_with(index, &[])?;
                let mem = format!("rpm{}_{}", self.stage, ident(&name));
                match self.numbers {
                    Numbers::Real => format!(
                        "((($floor({v}) >= 0.0) && ($floor({v}) < {count}.0)) ? {mem}[$rtoi($floor({v}))] : {})",
                        self.numbers.lit(0.0)
                    ),
                    Numbers::Fixed { frac, .. } => format!(
                        "(((({v}) >= {z}) && ((({v}) >>> {frac}) < {count})) ? {mem}[(({v}) >>> {frac})] : {z})",
                        z = self.numbers.lit(0.0)
                    ),
                }
            }
            Expr::AuditTrace(inner) => self.lower_with(inner, lifts)?,
            Expr::Shift { dir, axis, operand } => {
                let Expr::Var(name) = &**operand else {
                    return Err(unsupported("a shift of a computed value", self.line));
                };
                let shape = &self.shapes[name];
                let (stride, extent) = axis_geometry(shape, *axis).ok_or_else(|| unsupported("an axis past the shape", self.line))?;
                if extent <= 1 {
                    return Ok(self.numbers.lit(0.0));
                }
                let a = axis.unwrap_or_else(|| default_axis(shape));
                let (_, _, _, _, centre) = &self.chains[name];
                let (tap, edge) = match dir {
                    ShiftDir::Positive => (centre + stride, 0),
                    ShiftDir::Negative => (centre - stride, extent - 1),
                };
                format!(
                    "((pos[{a}] == {edge}) ? {} : c{}_{}[{tap}])",
                    self.numbers.lit(0.0),
                    self.stage,
                    ident(name)
                )
            }
            Expr::Index { axis, operand } => {
                let Expr::Var(name) = &**operand else {
                    return Err(unsupported("`⍳` of a computed value", self.line));
                };
                let shape = &self.shapes[name];
                let a = axis.unwrap_or_else(|| default_axis(shape));
                match self.numbers {
                    Numbers::Real => format!("real'(pos[{a}])"),
                    Numbers::Fixed { .. } => format!("fx_int(pos[{a}])"),
                }
            }
            // `ind` of a comparison is that comparison's truth, as in the
            // interpreter: the mask it would otherwise read gives 0 for a
            // cell that passed a zero through.
            Expr::Builtin {
                op: BuiltinOp::Indicator,
                operand,
            } if comparison(operand).is_some() => {
                let (sym, lhs, rhs) = comparison(operand).unwrap();
                let (l, r) = (self.lower_with(lhs, lifts)?, self.lower_with(rhs, lifts)?);
                format!("(({l} {sym} {r}) ? {} : {})", self.numbers.lit(1.0), self.numbers.lit(0.0))
            }
            // A multiplexer: the value chosen passes through as it was.
            Expr::Pick { mask, then, other } => {
                let holds = match comparison(mask) {
                    Some((sym, lhs, rhs)) => format!("({} {sym} {})", self.lower_with(lhs, lifts)?, self.lower_with(rhs, lifts)?),
                    None => format!("({} != {})", self.lower_with(mask, lifts)?, self.numbers.lit(0.0)),
                };
                let (t, o) = (self.lower_with(then, lifts)?, self.lower_with(other, lifts)?);
                format!("({holds} ? {t} : {o})")
            }
            Expr::Builtin { op, operand } => {
                let x = self.lower_with(operand, lifts)?;
                let fixed = matches!(self.numbers, Numbers::Fixed { .. });
                match op {
                    BuiltinOp::Exp | BuiltinOp::Log | BuiltinOp::Sqrt | BuiltinOp::Sin | BuiltinOp::Cos if fixed => {
                        return Err(unsupported(&format!("`{op}` in fixed point"), self.line))
                    }
                    BuiltinOp::Exp => format!("$exp({x})"),
                    BuiltinOp::Log => format!("$ln({x})"),
                    BuiltinOp::Sqrt => format!("$sqrt({x})"),
                    BuiltinOp::Sin => format!("$sin({x})"),
                    BuiltinOp::Cos => format!("$cos({x})"),
                    BuiltinOp::Abs => format!("rho_abs({x})"),
                    BuiltinOp::Indicator => format!("rho_ind({x})"),
                    BuiltinOp::Roll => format!("rho_roll({x})"),
                    BuiltinOp::Floor if fixed => format!("fx_floor({x})"),
                    BuiltinOp::Ceil if fixed => format!("fx_ceil({x})"),
                    BuiltinOp::Floor => format!("$floor({x})"),
                    BuiltinOp::Ceil => format!("$ceil({x})"),
                }
            }
            Expr::BinaryOp { op, lhs, rhs } => {
                let l = self.lower_with(lhs, lifts)?;
                let r = self.lower_with(rhs, lifts)?;
                let fixed = matches!(self.numbers, Numbers::Fixed { .. });
                let bin = |f: &str, sym: &str, a: &str, b: &str| {
                    if fixed {
                        format!("{f}({a}, {b})")
                    } else {
                        format!("({a} {sym} {b})")
                    }
                };
                // In fixed point a constant that is a power of two is a shift,
                // not a multiplier or a divider: the same bits, since a
                // product floors as an arithmetic shift does, and a quotient
                // truncates toward zero, which `fx_div_pow2` biases for.
                let pow2 = |e: &Expr| -> Option<(u32, bool)> {
                    let Numbers::Fixed { width, frac } = self.numbers else { return None };
                    let Expr::Number(v) = e else { return None };
                    let raw = fixed_raw(*v, width, frac);
                    (raw > 0 && (raw as u64).is_power_of_two()).then(|| {
                        let m = raw.trailing_zeros();
                        if m >= frac { (m - frac, true) } else { (frac - m, false) }
                    })
                };
                match op {
                    BinaryOpKind::Add => bin("fx_add", "+", &l, &r),
                    BinaryOpKind::Sub => bin("fx_sub", "-", &l, &r),
                    BinaryOpKind::Mul => match (pow2(rhs), pow2(lhs)) {
                        (Some((k, up)), _) => format!("{}({l}, {k})", if up { "fx_shl" } else { "fx_shr" }),
                        (None, Some((k, up))) => format!("{}({r}, {k})", if up { "fx_shl" } else { "fx_shr" }),
                        _ => bin("fx_mul", "*", &l, &r),
                    },
                    BinaryOpKind::Div => match pow2(rhs) {
                        Some((k, true)) => format!("fx_div_pow2({l}, {k})"),
                        Some((k, false)) => format!("fx_shl({l}, {k})"),
                        None => match constant_divisor(rhs, self.numbers) {
                            Some((m, shift, pre, negative, mbits)) => {
                                format!("fx_div_const({l}, {mbits}'h{m:x}, {shift}, {pre}, 1'b{})", u8::from(negative))
                            }
                            None => bin("fx_div", "/", &l, &r),
                        },
                    },
                    BinaryOpKind::Pow => match whole_exponent(rhs) {
                        // Repeated multiplication, as the kernel and the
                        // interpreter do it, from the same rule.
                        Some(n) => {
                            let steps = n.unsigned_abs();
                            let mut acc = self.numbers.lit(1.0);
                            for _ in 0..steps {
                                acc = bin("fx_mul", "*", &acc, &l);
                            }
                            if n < 0 {
                                bin("fx_div", "/", &self.numbers.lit(1.0), &acc)
                            } else {
                                acc
                            }
                        }
                        None if fixed => return Err(unsupported("a fractional power in fixed point", self.line)),
                        None => format!("$pow({l}, {r})"),
                    },
                    BinaryOpKind::Gt => format!("rho_mask({l} > {r}, {l})"),
                    BinaryOpKind::Lt => format!("rho_mask({l} < {r}, {l})"),
                    BinaryOpKind::Gte => format!("rho_mask({l} >= {r}, {l})"),
                    BinaryOpKind::Lte => format!("rho_mask({l} <= {r}, {l})"),
                    BinaryOpKind::Eq => format!("rho_mask({l} == {r}, {l})"),
                    BinaryOpKind::Max => format!("rho_extreme({l}, {r}, 1'b1)"),
                    BinaryOpKind::Min => format!("rho_extreme({l}, {r}, 1'b0)"),
                    BinaryOpKind::Residue => format!("rho_residue({l}, {r})"),
                }
            }
            // A grade's own stage: its replay reads the positions out.
            Expr::Grade { operand, .. } if matches!(**operand, Expr::Var(_)) => self.lower(operand)?,
            other => {
                let (_, _) = sources(other, self.shapes, self.line)?;
                return Err(unsupported("this expression", self.line));
            }
        })
    }
}

/// Around the number of a part in a lowered text, until `locals`.
const MARK: char = '\u{1}';
const MARK_END: char = '\u{2}';

/// `text` with each mark replaced by what `fill` gives for its part.
fn unmark(text: &str, fill: &mut dyn FnMut(usize) -> String) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(at) = rest.find(MARK) {
        out.push_str(&rest[..at]);
        let after = &rest[at + MARK.len_utf8()..];
        let end = after.find(MARK_END).expect("a mark is closed");
        out.push_str(&fill(after[..end].parse().expect("a mark holds a number")));
        rest = &after[end + MARK_END.len_utf8()..];
    }
    out.push_str(rest);
    out
}

/// Put the parts set aside by `Lowering::share` back. With `share`, a part
/// read more than once (by two terms, or twice by one, as a gather reads
/// its place) becomes a local of stage `k`, computed once per cell; every
/// other part goes back where it is read, so without `share`, or in a
/// stage that repeats nothing, the expression is written whole as it
/// always was. Gives the locals in order and the expression.
fn locals(parts: &[String], expr: &str, k: usize, share: bool) -> (Vec<(String, String)>, String) {
    let mut reads = vec![0usize; parts.len()];
    let count = |text: &str, reads: &mut Vec<usize>| {
        unmark(text, &mut |j| {
            reads[j] += 1;
            String::new()
        });
    };
    count(expr, &mut reads);
    // A part's readers come after it, so its reads are all known when it
    // is reached from the end; a part nothing reads is not written.
    for i in (0..parts.len()).rev() {
        if reads[i] > 0 {
            count(&parts[i], &mut reads);
        }
    }
    let mut text: Vec<String> = Vec::with_capacity(parts.len());
    let mut lets = Vec::new();
    for (i, part) in parts.iter().enumerate() {
        let filled = if reads[i] > 0 { unmark(part, &mut |j| text[j].clone()) } else { String::new() };
        if share && reads[i] > 1 {
            let local = format!("e{k}_{}", lets.len());
            lets.push((local.clone(), filled));
            text.push(local);
        } else {
            text.push(filled);
        }
    }
    let expr = unmark(expr, &mut |j| text[j].clone());
    (lets, expr)
}

fn ident(name: &str) -> String {
    name.chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
        .collect()
}

/// Emit the circuit for `block`, or say what in it is not yet a circuit:
/// a stage for every flow.
pub fn emit(block: &ToposBlock, tau: f64, cap: Option<usize>, numbers: Numbers) -> Result<Circuit> {
    emit_block(block, tau, cap, numbers, false)
}

/// The circuit with every intermediate that one flow reads cell for cell
/// fused into that flow, as in the kernel (see `fuse`): its stage goes, and
/// the reader's stage computes it, once. The circuit's only output is
/// OUTPUT, so nothing reads a fused space from outside. Fewer stages carry
/// fewer counters, registers and replay memories; a stage that computes
/// more has a longer path through it, so until a stage is pipelined the
/// clock is slower. A part a stage reads twice (a fused intermediate read
/// by two terms) is computed once, into a local. A program whose fused
/// form the emitter refuses is emitted as written.
pub fn emit_fused(block: &ToposBlock, tau: f64, cap: Option<usize>, numbers: Numbers) -> Result<Circuit> {
    let (fused_block, fused) = super::fuse::fuse(block);
    if !fused.is_empty() {
        if let Ok(mut circuit) = emit_block(&without(&fused_block, &fused), tau, cap, numbers, true) {
            circuit.explain.push_str(&format!(
                "  fused: {} computed inside the stage that reads {}\n",
                if fused.len() == 1 { "1 intermediate".to_string() } else { format!("{} intermediates", fused.len()) },
                if fused.len() == 1 { "it" } else { "each" }
            ));
            return Ok(circuit);
        }
    }
    emit_block(block, tau, cap, numbers, true)
}

/// The block without the flows (and declarations) of the fused spaces:
/// their readers compute them, and nothing else reads them.
fn without(block: &ToposBlock, fused: &BTreeMap<String, String>) -> ToposBlock {
    let gone = |stmt: &Statement| match stmt {
        Statement::Flow { target: FlowTarget::Var(t), .. } => fused.contains_key(t),
        Statement::SpaceDef(decl) => fused.contains_key(&decl.name),
        _ => false,
    };
    let mut out = ToposBlock { statements: Vec::new(), lines: Vec::new(), origins: Vec::new() };
    for (i, stmt) in block.statements.iter().enumerate() {
        if gone(stmt) {
            continue;
        }
        let stmt = match stmt {
            Statement::Iterate { prelude, src, target } => Statement::Iterate {
                prelude: prelude.iter().filter(|p| !gone(p)).cloned().collect(),
                src: src.clone(),
                target: target.clone(),
            },
            other => other.clone(),
        };
        out.statements.push(stmt);
        out.lines.push(block.line_of(i));
        out.origins.push(block.origins.get(i).cloned().flatten());
    }
    out
}

fn emit_block(block: &ToposBlock, tau: f64, cap: Option<usize>, numbers: Numbers, share: bool) -> Result<Circuit> {
    if let Numbers::Fixed { width, frac } = numbers {
        if !(2..=64).contains(&width) || frac >= width {
            return Err(unsupported(&format!("a fixed format of {width} bits with {frac} fraction bits"), 0));
        }
    }
    let ty = numbers.ty();
    let mut shapes: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut inputs: Vec<String> = Vec::new();
    for stmt in &block.statements {
        match stmt {
            Statement::SpaceDef(decl) => {
                shapes.insert(decl.name.clone(), decl.dimensions.clone());
                inputs.push(decl.name.clone());
            }
            // A bound address is the kernel's; the circuit streams the
            // space in like any input.
            Statement::ExtBind(binding) => {
                shapes.insert(binding.space.name.clone(), binding.space.dimensions.clone());
                inputs.push(binding.space.name.clone());
            }
            _ => {}
        }
    }
    // The stream each space is on right now.
    let mut streams: BTreeMap<String, Stream> = inputs
        .iter()
        .map(|n| {
            let cells = shapes[n].iter().product::<usize>().max(1);
            (
                n.clone(),
                Stream {
                    value: format!("s_in_{}", ident(n)),
                    valid: format!("v_in_{}", ident(n)),
                    latency: 1,
                    origin: Origin(format!("dense{:?}", shapes[n])),
                    cells,
                },
            )
        })
        .collect();
    let mut stages: Vec<Stage> = Vec::new();
    let mut loops: Vec<Loop> = Vec::new();
    let mut replays: Vec<Replay> = Vec::new();
    let mut written: BTreeSet<String> = BTreeSet::new();
    let mut folds_made = 0usize;
    let mut walks: Vec<Walk> = Vec::new();

    for (index, stmt) in block.statements.iter().enumerate() {
        let line = block.line_of(index);
        match stmt {
            Statement::SpaceDef(_) | Statement::Constraint(_) | Statement::AuditTrace(_) | Statement::ExtBind(_) => {}
            Statement::Walk { source, axis, item, body, lines: body_lines, kept } => {
                let k = walks.len();
                let source_shape = shapes.get(source).cloned().ok_or_else(|| HarmonyDisruption::SpaceErr {
                    space_name: source.clone(),
                    line,
                })?;
                let (a, items) = walk_axis(&source_shape, *axis).ok_or_else(|| unsupported("a walk along an axis past the shape", line))?;
                let item_shape = walk_item_shape(&source_shape, a);
                let source_stream = streams.get(source).cloned().ok_or_else(|| HarmonyDisruption::SpaceErr {
                    space_name: source.clone(),
                    line,
                })?;
                let flows: Vec<(&Expr, &String, usize)> = body
                    .iter()
                    .zip(body_lines)
                    .filter_map(|(stmt, l)| match stmt {
                        Statement::Flow { src, target: FlowTarget::Var(t) } => Some((src, t, *l)),
                        _ => None,
                    })
                    .collect();
                // Carried: written by the body, there before it. Outside:
                // read by the body and written nowhere in it.
                let mut carried_names: Vec<String> = Vec::new();
                for (_, t, _) in &flows {
                    if !t.ends_with(WALK_STEP) && !carried_names.contains(t) {
                        carried_names.push((*t).clone());
                    }
                }
                let mut read: BTreeSet<String> = BTreeSet::new();
                for (e, _, _) in &flows {
                    all_spaces(e, &mut read);
                }
                let outside_names: Vec<String> = read
                    .into_iter()
                    .filter(|n| n != item && !n.ends_with(WALK_STEP) && !carried_names.contains(n))
                    .collect();
                let mut groups: Vec<Vec<usize>> = Vec::new();
                let mut group_of = |shape: &Vec<usize>| -> usize {
                    match groups.iter().position(|g| g == shape) {
                        Some(g) => g,
                        None => {
                            groups.push(shape.clone());
                            groups.len() - 1
                        }
                    }
                };
                let item_group = group_of(&item_shape);
                let round_stream = |value: String, g: usize, shape: &Vec<usize>| Stream {
                    value,
                    valid: format!("wv{k}_{g}"),
                    latency: 1,
                    origin: Origin(format!("walk{k}g{g}")),
                    cells: shape.iter().product::<usize>().max(1),
                };
                let mut renamed: BTreeMap<String, String> = BTreeMap::new();
                let alias = format!("{item}⟳wi{k}");
                streams.insert(alias.clone(), round_stream(format!("wr{k}_item"), item_group, &item_shape));
                shapes.insert(alias.clone(), item_shape.clone());
                renamed.insert(item.clone(), alias);
                let mut carried: Vec<(String, Stream, usize, usize)> = Vec::new();
                for c in &carried_names {
                    let stream = streams.get(c).cloned().ok_or_else(|| HarmonyDisruption::SpaceErr { space_name: c.clone(), line })?;
                    let shape = shapes[c].clone();
                    let g = group_of(&shape);
                    let alias = format!("{c}⟳wc{k}");
                    streams.insert(alias.clone(), round_stream(format!("wr{k}_c_{}", ident(c)), g, &shape));
                    shapes.insert(alias.clone(), shape.clone());
                    renamed.insert(c.clone(), alias);
                    carried.push((c.clone(), stream, shape.iter().product::<usize>().max(1), g));
                }
                let mut outside: Vec<(String, Stream, usize, usize)> = Vec::new();
                for o in &outside_names {
                    let stream = streams.get(o).cloned().ok_or_else(|| HarmonyDisruption::SpaceErr { space_name: o.clone(), line })?;
                    let shape = shapes[o].clone();
                    let g = group_of(&shape);
                    let alias = format!("{o}⟳wo{k}");
                    streams.insert(alias.clone(), round_stream(format!("wr{k}_o_{}", ident(o)), g, &shape));
                    shapes.insert(alias.clone(), shape.clone());
                    renamed.insert(o.clone(), alias);
                    outside.push((o.clone(), stream, shape.iter().product::<usize>().max(1), g));
                }
                // The body, on the round's streams: a copy is a name for
                // what it copies, anything else a stage of the round.
                let first_stage = stages.len();
                for (j, (e, t, body_line)) in flows.iter().enumerate() {
                    let e = rename(e, &|name: &str| renamed.get(name).cloned().unwrap_or_else(|| name.to_string()));
                    if let Expr::Var(v) = &e {
                        if !is_tau(v) {
                            shapes.insert((*t).clone(), shapes[v].clone());
                            renamed.insert((*t).clone(), v.clone());
                            continue;
                        }
                    }
                    let fresh = format!("{t}⟳wb{k}s{j}");
                    flow_stage(&e, &fresh, *body_line, tau, numbers, &mut shapes, &mut streams, &mut stages, &mut folds_made, &mut replays)?;
                    shapes.insert((*t).clone(), shapes[&fresh].clone());
                    renamed.insert((*t).clone(), fresh);
                }
                let end_stage = stages.len();
                let left = |name: &str| -> (String, String) {
                    let st = &streams[&renamed[name]];
                    (st.value.clone(), st.valid.clone())
                };
                let carried: Vec<Carried> =
                    carried.into_iter().map(|(c, st, cells, g)| { let at = left(&c); (c, st, cells, g, at) }).collect();
                let kept: Vec<(String, Vec<usize>, (String, String))> = kept
                    .iter()
                    .map(|(step, history)| (history.clone(), shapes[step].clone(), left(step)))
                    .collect();
                // The round's stages and replays start afresh every round.
                let ws = format!("ws{k}");
                let mut per_round: BTreeSet<Origin> = (0..groups.len()).map(|g| Origin(format!("walk{k}g{g}"))).collect();
                for st in stages.iter_mut().skip(first_stage) {
                    st.round_reset = Some(ws.clone());
                    per_round.insert(Origin(format!("fold{}", st.index)));
                    per_round.insert(Origin(format!("replay{}", st.index)));
                }
                for r in replays.iter_mut().filter(|r| r.id >= first_stage) {
                    r.round_reset = Some(ws.clone());
                    r.per_round = per_round.clone();
                }
                // After the walk: each carried space, and each history, on
                // a stream of its own.
                for (c, _, cells, _, _) in &carried {
                    streams.insert(
                        c.clone(),
                        Stream {
                            value: format!("wx{k}_{}", ident(c)),
                            valid: format!("wxv{k}_{}", ident(c)),
                            latency: 1,
                            origin: Origin(format!("walked{k}_{}", ident(c))),
                            cells: *cells,
                        },
                    );
                    written.insert(c.clone());
                }
                for (history, value_shape, _) in &kept {
                    let shape = walk_history_shape(&source_shape, a, value_shape).unwrap_or_else(|| vec![items]);
                    let cells = shape.iter().product::<usize>().max(1);
                    streams.insert(
                        history.clone(),
                        Stream {
                            value: format!("wy{k}_{}", ident(history)),
                            valid: format!("wyv{k}_{}", ident(history)),
                            latency: 1,
                            origin: Origin(format!("walked{k}_{}", ident(history))),
                            cells,
                        },
                    );
                    shapes.insert(history.clone(), shape);
                    written.insert(history.clone());
                }
                walks.push(Walk {
                    id: k,
                    items,
                    source: (source.clone(), source_stream, source_shape.clone(), a),
                    item_cells: item_shape.iter().product::<usize>().max(1),
                    groups,
                    carried,
                    outside,
                    kept,
                    first_stage,
                    end_stage,
                });
            }
            Statement::Iterate { prelude, src, target } => {
                let cap = cap.ok_or_else(|| HarmonyDisruption::LoweringErr {
                    detail: "this program iterates (⇒); say how many sweeps it may take with --max-iter".to_string(),
                    line,
                })?;
                let shape = shapes.get(target).cloned().ok_or_else(|| HarmonyDisruption::SpaceErr {
                    space_name: target.clone(),
                    line,
                })?;
                let cells = shape.iter().product::<usize>().max(1);
                // The flows a call's body expands into, run on every round
                // before the update. One that reads nothing the loop
                // changes is the same every round: a stage before the loop,
                // once, like any flow, or a name for an outside space when
                // it only binds an argument. The rest are stages of the
                // round, and a fold in them or in the update over what the
                // loop leaves alone is a stage before the loop as well —
                // its stream comes once, so a stage of the round could not
                // read it twice.
                let mut variant: BTreeSet<String> = BTreeSet::new();
                variant.insert(target.clone());
                let mut outside: BTreeMap<String, String> = BTreeMap::new();
                let mut body: Vec<(Expr, String)> = Vec::new();
                for stmt in prelude {
                    let Statement::Flow {
                        src: e,
                        target: FlowTarget::Var(t),
                    } = stmt
                    else {
                        continue;
                    };
                    let e = rename(e, &|name: &str| outside.get(name).cloned().unwrap_or_else(|| name.to_string()));
                    let mut read: BTreeSet<String> = BTreeSet::new();
                    all_spaces(&e, &mut read);
                    if read.iter().any(|n| variant.contains(n)) {
                        variant.insert(t.clone());
                        body.push((e, t.clone()));
                    } else if let Expr::Var(v) = &e {
                        if !shapes.contains_key(v) {
                            return Err(HarmonyDisruption::SpaceErr {
                                space_name: v.clone(),
                                line,
                            });
                        }
                        outside.insert(t.clone(), v.clone());
                    } else {
                        flow_stage(&e, t, line, tau, numbers, &mut shapes, &mut streams, &mut stages, &mut folds_made, &mut replays)?;
                    }
                }
                let src = rename(src, &|name: &str| outside.get(name).cloned().unwrap_or_else(|| name.to_string()));
                let src = hoist_folds(&src, &variant, line, tau, numbers, &mut shapes, &mut streams, &mut stages, &mut folds_made, &mut replays)?;
                let body: Vec<(Expr, String)> = body
                    .into_iter()
                    .map(|(e, t)| {
                        hoist_folds(&e, &variant, line, tau, numbers, &mut shapes, &mut streams, &mut stages, &mut folds_made, &mut replays)
                            .map(|e| (e, t))
                    })
                    .collect::<Result<_>>()?;
                let src = &src;
                let made_inside: BTreeSet<String> = body.iter().map(|(_, t)| t.clone()).collect();
                // Every space the round reads, the body's and the update's,
                // folds' operands included, less what the body writes: what
                // the round has to stream.
                let mut srcs: BTreeSet<String> = BTreeSet::new();
                all_spaces(src, &mut srcs);
                for (e, _) in &body {
                    all_spaces(e, &mut srcs);
                }
                srcs.retain(|s| !made_inside.contains(s));
                let mut lifts_of: BTreeMap<String, BTreeSet<Vec<usize>>> = BTreeMap::new();
                usage(src, line, &mut Vec::new(), &mut lifts_of)?;
                for (e, _) in &body {
                    usage(e, line, &mut Vec::new(), &mut lifts_of)?;
                }
                let id = loops.len();
                let first_stage = stages.len();
                // The round streams: the sources of the grid's own shape,
                // read out of their memories one cell per clock each round.
                // A smaller space stretched against the grid is not streamed;
                // it is captured once by the replay that reads it by place.
                let mut captured: Vec<(String, Stream)> = Vec::new();
                let mut renamed: BTreeMap<String, String> = BTreeMap::new();
                for s in srcs.iter().chain(std::iter::once(target)) {
                    if renamed.contains_key(s) {
                        continue;
                    }
                    let streamed = shapes.get(s) == Some(&shape) && lifts_of.get(s).is_none_or(|ls| ls.contains(&Vec::new()));
                    if !streamed && s != target {
                        continue;
                    }
                    let stream = streams.get(s).cloned().ok_or_else(|| HarmonyDisruption::SpaceErr {
                        space_name: s.clone(),
                        line,
                    })?;
                    let alias = format!("{s}⟳{id}");
                    shapes.insert(alias.clone(), shapes[s].clone());
                    streams.insert(
                        alias.clone(),
                        Stream {
                            value: format!("rr{id}_{}", ident(s)),
                            valid: format!("rv{id}"),
                            latency: 1,
                            origin: Origin(format!("round{id}")),
                            cells,
                        },
                    );
                    captured.push((s.clone(), stream));
                    renamed.insert(s.clone(), alias);
                }
                // The round's flows, in order, on the round's streams. One
                // that only copies a space is a name for it; any other is a
                // stage, its target a stream of the round that what follows
                // reads.
                for (e, t) in &body {
                    let e = rename(e, &|name: &str| renamed.get(name).cloned().unwrap_or_else(|| name.to_string()));
                    if let Expr::Var(v) = &e {
                        if !is_tau(v) {
                            shapes.insert(t.clone(), shapes[v].clone());
                            renamed.insert(t.clone(), v.clone());
                            continue;
                        }
                    }
                    flow_stage(&e, t, line, tau, numbers, &mut shapes, &mut streams, &mut stages, &mut folds_made, &mut replays)?;
                }
                let renamed_src = rename(src, &|name: &str| renamed.get(name).cloned().unwrap_or_else(|| name.to_string()));
                // A fold in the update is a stage on the round stream: the
                // first pass of the round. The update then replays the grid
                // with the fold's result, which is the second pass.
                let renamed_src = extract_folds(
                    &renamed_src, line, tau, numbers, &mut shapes, &mut streams, &mut stages, &mut folds_made, &mut replays,
                )?;
                let mut stage = plan_stage(
                    &renamed_src,
                    &format!("{target}⟳{id}"),
                    shape.clone(),
                    Kind::Flow,
                    line,
                    tau,
                    numbers,
                    &mut shapes,
                    &mut streams,
                    stages.len(),
                    &mut replays,
                )?;
                let rs = format!("rs{id}");
                stage.round_reset = Some(rs.clone());
                let update = stage.index;
                stages.push(stage);
                // Everything made inside the loop starts afresh each round:
                // the fold stages, the update, and the replays' captures of
                // the round's own streams.
                let mut per_round: BTreeSet<Origin> = BTreeSet::new();
                per_round.insert(Origin(format!("round{id}")));
                for st in stages.iter_mut().skip(first_stage) {
                    st.round_reset = Some(rs.clone());
                    per_round.insert(Origin(format!("fold{}", st.index)));
                    per_round.insert(Origin(format!("replay{}", st.index)));
                }
                for r in replays.iter_mut().filter(|r| r.id >= first_stage) {
                    r.round_reset = Some(rs.clone());
                    r.per_round = per_round.clone();
                }
                loops.push(Loop {
                    id,
                    target: target.clone(),
                    sources: captured,
                    cells,
                    first_stage,
                    update,
                    cap,
                    tau,
                });
                // After the loop, the target is streamed out of its memory.
                streams.insert(
                    target.clone(),
                    Stream {
                        value: format!("px{id}"),
                        valid: format!("pv{id}"),
                        latency: 1,
                        origin: Origin(format!("after{id}")),
                        cells,
                    },
                );
                written.insert(target.clone());
            }
            Statement::Flow { src, target } => {
                let target = match target {
                    FlowTarget::Var(n) => n.clone(),
                    FlowTarget::Equilibrium => "OUTPUT".to_string(),
                };
                flow_stage(src, &target, line, tau, numbers, &mut shapes, &mut streams, &mut stages, &mut folds_made, &mut replays)?;
                written.insert(target.clone());
                if matches!(stmt, Statement::Flow { target: FlowTarget::Equilibrium, .. }) {
                    break;
                }
            }
        }
    }
    for stage in &mut stages {
        (stage.lets, stage.expr) = locals(&stage.parts, &stage.marked, stage.index, share);
    }
    let out_stream = streams
        .get("OUTPUT")
        .cloned()
        .ok_or_else(|| unsupported("a program with no `→ =`", 0))?;
    let out_latency = out_stream.latency;
    let out_cells = out_stream.cells;
    let inputs: Vec<(String, usize)> = inputs
        .into_iter()
        .filter(|n| !written.contains(n))
        .map(|n| {
            let cells = shapes[&n].iter().product::<usize>().max(1);
            (n, cells)
        })
        .collect();
    // Clocks the harness allows: the input, every stage's drain, every
    // replay's capture and read-out, every loop's rounds, and slack.
    let budget: usize = inputs.iter().map(|(_, c)| *c).max().unwrap_or(0)
        + out_cells
        + stages.iter().map(|s| s.reach + 3).sum::<usize>()
        + replays.iter().map(Replay::clocks).sum::<usize>()
        + loops
            .iter()
            .map(|l| {
                let round: usize = stages[l.first_stage..=l.update].iter().map(|s| s.reach + 3).sum::<usize>()
                    + replays.iter().filter(|r| (l.first_stage..=l.update).contains(&r.id)).map(Replay::clocks).sum::<usize>();
                (l.cap + 1) * (3 * l.cells + round + 32) + 2 * l.cells
            })
            .sum::<usize>()
        + walks
            .iter()
            .map(|w| {
                let round: usize = stages[w.first_stage..w.end_stage].iter().map(|s| s.reach + 3).sum::<usize>()
                    + replays.iter().filter(|r| (w.first_stage..w.end_stage).contains(&r.id)).map(Replay::clocks).sum::<usize>();
                w.source.1.cells + w.items * (w.round_cells() + round + 32) + w.out_cells() + 16
            })
            .sum::<usize>()
        + 16;

    // ------------------------------------------------------------ module
    let mut sv = String::new();
    let _ = writeln!(sv, "// ρ kernel as a streaming pipeline: one cell per clock, row-major order.");
    let _ = writeln!(sv, "// Latency {out_latency} clocks from a cell entering to its output cell leaving.");
    match numbers {
        Numbers::Real => {
            let _ = writeln!(sv, "// Cells are `real` (double), for simulation; --fixed W.F makes them integers");
            let _ = writeln!(sv, "// that Yosys synthesises. Generated by rhoc --emit-sv.");
        }
        Numbers::Fixed { width, frac } => {
            let _ = writeln!(sv, "// Cells are {width}-bit two's complement with {frac} fraction bits, the arithmetic of");
            let _ = writeln!(sv, "// the interpreter's numeric::Fixed<{width}, {frac}>. Generated by rhoc --emit-sv --fixed {width}.{frac}.");
        }
    }
    let _ = writeln!(sv, "`timescale 1ns/1ps");
    let _ = writeln!(sv, "module rho_kernel (");
    let _ = writeln!(sv, "  input  logic clk,");
    let _ = writeln!(sv, "  input  logic rst,");
    let _ = writeln!(sv, "  input  logic in_valid,");
    for (name, _) in &inputs {
        let _ = writeln!(sv, "  input  {ty} in_{},", ident(name));
    }
    let _ = writeln!(sv, "  output logic out_valid,");
    let _ = writeln!(sv, "  output {ty} out_OUTPUT,");
    let _ = writeln!(sv, "  output longint out_sweeps,");
    let _ = writeln!(sv, "  output logic out_converged");
    let _ = writeln!(sv, ");");
    sv.push_str(&functions(numbers));
    for (name, cells) in &inputs {
        let id = ident(name);
        let _ = writeln!(sv, "  // the stream of {name}: {cells} cells, latency 1");
        let _ = writeln!(sv, "  {ty} s_in_{id};");
        let _ = writeln!(sv, "  logic v_in_{id};");
        let _ = writeln!(sv, "  logic [{}:0] n_in_{id};", bits(*cells) - 1);
        let _ = writeln!(sv, "  always_ff @(posedge clk) begin");
        let _ = writeln!(sv, "    if (rst) begin n_in_{id} <= 0; v_in_{id} <= 1'b0; s_in_{id} <= {}; end", numbers.lit(0.0));
        let _ = writeln!(sv, "    else begin");
        let _ = writeln!(sv, "      v_in_{id} <= in_valid && (n_in_{id} < {cells});");
        let _ = writeln!(sv, "      s_in_{id} <= in_valid ? in_{id} : {};", numbers.lit(0.0));
        let _ = writeln!(sv, "      if (in_valid) n_in_{id} <= n_in_{id} + 1;");
        let _ = writeln!(sv, "    end");
        let _ = writeln!(sv, "  end");
    }
    for w in &walks {
        emit_walk_declarations(&mut sv, w, numbers);
    }
    for stage in &stages {
        if let Some(r) = replays.iter().find(|r| r.id == stage.index) {
            emit_replay(&mut sv, r, numbers);
        }
        if let Some(l) = loops.iter().find(|l| l.update == stage.index) {
            emit_loop_declarations(&mut sv, l, numbers);
        }
        emit_stage(&mut sv, stage, &streams, numbers);
        if let Some(l) = loops.iter().find(|l| l.update == stage.index) {
            emit_loop_logic(&mut sv, l, stage, numbers);
        }
    }
    for w in &walks {
        emit_walk_logic(&mut sv, w);
    }
    let _ = writeln!(sv);
    let _ = writeln!(sv, "  assign out_OUTPUT = {};", out_stream.value);
    let _ = writeln!(sv, "  assign out_valid = {};", out_stream.valid);
    if loops.is_empty() {
        let _ = writeln!(sv, "  assign out_sweeps = 0;");
        let _ = writeln!(sv, "  assign out_converged = 1'b1;");
    } else {
        let sw: Vec<String> = loops.iter().map(|l| format!("sw{}", l.id)).collect();
        let cv: Vec<String> = loops.iter().map(|l| format!("cv{}", l.id)).collect();
        let _ = writeln!(sv, "  assign out_sweeps = {};", sw.join(" + "));
        let _ = writeln!(sv, "  assign out_converged = {};", cv.join(" && "));
    }
    let _ = writeln!(sv, "endmodule");

    // ------------------------------------------------------------ harness
    let mut h = String::new();
    let _ = writeln!(h, "// Drives rho_kernel through Verilator: reads the input spaces from a file of");
    let _ = writeln!(h, "// doubles (in port order), streams them in, writes OUTPUT's cells to a file.");
    let _ = writeln!(h, "#include \"Vrho_kernel.h\"");
    let _ = writeln!(h, "#include \"verilated.h\"");
    let _ = writeln!(h, "#include <cstdio>");
    let _ = writeln!(h, "#include <cstdlib>");
    let _ = writeln!(h, "#include <cmath>");
    let _ = writeln!(h, "#include <vector>");
    let _ = writeln!(h, "int main(int argc, char** argv) {{");
    let _ = writeln!(h, "  Verilated::commandArgs(argc, argv);");
    let _ = writeln!(h, "  if (argc < 3) {{ std::fprintf(stderr, \"usage: %s inputs.bin output.bin\\n\", argv[0]); return 2; }}");
    let total_in: usize = inputs.iter().map(|(_, c)| c).sum();
    let _ = writeln!(h, "  std::vector<double> in({total_in});");
    let _ = writeln!(h, "  if ({total_in} > 0) {{ FILE* f = std::fopen(argv[1], \"rb\"); if (!f || std::fread(in.data(), sizeof(double), {total_in}, f) != {total_in}) {{ std::fprintf(stderr, \"short input\\n\"); return 3; }} std::fclose(f); }}");
    let _ = writeln!(h, "  Vrho_kernel m;");
    match numbers {
        Numbers::Real => {
            let _ = writeln!(h, "  auto to_cell = [](double v) {{ return v; }};");
            let _ = writeln!(h, "  auto from_cell = [](double v) {{ return v; }};");
        }
        Numbers::Fixed { width, frac } => {
            // The same rounding as numeric::Fixed::from_f64, and the sign
            // extension of a W-bit port read back as an unsigned word.
            let _ = writeln!(h, "  const double scale = (double)(1ULL << {frac});");
            let _ = writeln!(h, "  auto to_cell = [&](double v) -> unsigned long long {{");
            let _ = writeln!(h, "    long long raw;");
            let _ = writeln!(h, "    if (v != v) raw = 0; else if (v == 1.0/0.0) raw = (long long)(((unsigned long long)1 << ({width} - 1)) - 1); else if (v == -1.0/0.0) raw = -(long long)((unsigned long long)1 << ({width} - 1)); else raw = (long long)std::llround(v * scale);");
            let _ = writeln!(h, "    return (unsigned long long)raw & {}ULL;", mask(width));
            let _ = writeln!(h, "  }};");
            let _ = writeln!(h, "  auto from_cell = [&](unsigned long long w) -> double {{");
            let _ = writeln!(h, "    long long raw = (long long)(w << (64 - {width})) >> (64 - {width});");
            let _ = writeln!(h, "    return (double)raw / scale;");
            let _ = writeln!(h, "  }};");
        }
    }
    let _ = writeln!(h, "  auto tick = [&]() {{ m.clk = 0; m.eval(); m.clk = 1; m.eval(); }};");
    let _ = writeln!(h, "  m.rst = 1; m.in_valid = 0; tick(); m.rst = 0;");
    let _ = writeln!(h, "  std::vector<double> out; out.reserve({out_cells});");
    let _ = writeln!(h, "  long cycles = 0;");
    let feed_cells = inputs.iter().map(|(_, c)| *c).max().unwrap_or(0);
    let _ = writeln!(h, "  for (long t = 0; out.size() < {out_cells} && t < {budget}; t++) {{");
    let _ = writeln!(h, "    m.in_valid = t < {feed_cells};");
    let mut offset = 0usize;
    for (name, cells) in &inputs {
        let _ = writeln!(h, "    m.in_{} = to_cell((t < {cells}) ? in[{offset} + t] : 0.0);", ident(name));
        offset += cells;
    }
    let _ = writeln!(h, "    tick(); cycles++;");
    let _ = writeln!(h, "    if (m.out_valid) out.push_back(from_cell(m.out_OUTPUT));");
    let _ = writeln!(h, "  }}");
    let _ = writeln!(h, "  m.final();");
    let _ = writeln!(h, "  FILE* o = std::fopen(argv[2], \"wb\"); if (!o) return 4;");
    let _ = writeln!(h, "  std::fwrite(out.data(), sizeof(double), out.size(), o); std::fclose(o);");
    let _ = writeln!(h, "  std::printf(\"cells %zu cycles %ld latency {out_latency} sweeps %ld converged %d\\n\", out.size(), cycles, (long)m.out_sweeps, (int)m.out_converged);");
    let _ = writeln!(h, "  return out.size() == {out_cells} ? 0 : 5;");
    let _ = writeln!(h, "}}");

    let explain = explain_circuit(&stages, &replays, &loops, numbers, out_latency);
    Ok(Circuit {
        module: sv,
        harness: h,
        inputs,
        output_cells: out_cells,
        latency: out_latency,
        numbers,
        explain,
    })
}

/// The products and quotients of a stage, read from its SystemVerilog in
/// fixed point: of two variables, by a literal (a power of two is a shift
/// and is not one), by one bit (`ind` of a comparison: an AND), and
/// quotients by a constant (a product by its magic number) or a variable.
/// Which of them become DSP blocks is the synthesiser's choice: Yosys puts
/// both kinds of product on an ECP5's.
#[derive(Default)]
struct Arithmetic {
    multipliers: usize,
    by_bit: usize,
    by_constant: usize,
    constant_divisions: usize,
    divisions: usize,
}

/// The arguments of the call whose `(` ends just before `rest`, split at
/// the commas of its own level.
fn call_args(rest: &str) -> Vec<&str> {
    let (mut depth, mut from, mut args) = (0usize, 0usize, Vec::new());
    for (i, c) in rest.char_indices() {
        match c {
            '(' => depth += 1,
            ')' if depth == 0 => {
                args.push(rest[from..i].trim());
                break;
            }
            ')' => depth -= 1,
            ',' if depth == 0 => {
                args.push(rest[from..i].trim());
                from = i + 1;
            }
            _ => {}
        }
    }
    args
}

fn literal(arg: &str) -> bool {
    arg.contains("'sh") && arg.chars().all(|c| c.is_ascii_hexdigit() || matches!(c, '\'' | 's' | 'h'))
}

/// `((l > r) ? ONE : ZERO)` or `rho_ind(x)`: a value of one bit.
fn one_bit(arg: &str) -> bool {
    if arg.starts_with("rho_ind(") {
        return true;
    }
    match (arg.starts_with("(("), arg.rfind(" ? ")) {
        (true, Some(q)) if arg.ends_with(')') => {
            let tail = &arg[q + 3..arg.len() - 1];
            tail.split_once(" : ").is_some_and(|(a, b)| literal(a) && literal(b))
        }
        _ => false,
    }
}

/// A stage's products and quotients, each part of its expression counted
/// once however often the text repeats it (a gather writes its place three
/// times; Yosys merges the copies, and a fused circuit computes it once).
fn arithmetic(stage: &Stage) -> Arithmetic {
    let (lets, expr) = locals(&stage.parts, &stage.marked, stage.index, true);
    let named: BTreeMap<&str, &str> = lets.iter().map(|(n, e)| (n.as_str(), e.as_str())).collect();
    let bit = |arg: &str| one_bit(arg) || named.get(arg).is_some_and(|e| one_bit(e));
    let mut a = Arithmetic::default();
    let parts = lets.iter().map(|(_, e)| e.as_str()).chain(std::iter::once(expr.as_str()));
    for expr in parts {
        let mut at = 0;
        while let Some(off) = expr[at..].find("fx_mul(") {
            let start = at + off + "fx_mul(".len();
            let args = call_args(&expr[start..]);
            if args.len() == 2 {
                if args.iter().any(|x| literal(x)) {
                    a.by_constant += 1;
                } else if args.iter().any(|x| bit(x)) {
                    a.by_bit += 1;
                } else {
                    a.multipliers += 1;
                }
            }
            at = start;
        }
        a.constant_divisions += expr.matches("fx_div_const(").count();
        a.divisions += expr.matches("fx_div(").count();
    }
    a
}

fn explain_circuit(stages: &[Stage], replays: &[Replay], loops: &[Loop], numbers: Numbers, latency: usize) -> String {
    let fixed = matches!(numbers, Numbers::Fixed { .. });
    let cell_bits = match numbers {
        Numbers::Fixed { width, .. } => width as usize,
        Numbers::Real => 64,
    };
    let width = stages.iter().map(|s| s.target.chars().count()).max().unwrap_or(0).max(6);
    let mut out = format!("  stage  {:<width$}  {:>7}  {:>5}  arithmetic\n", "target", "cells", "reach");
    let mut total = Arithmetic::default();
    for (i, stage) in stages.iter().enumerate() {
        let cells: usize = stage.shape.iter().product::<usize>().max(1);
        let what = match stage.kind {
            Kind::Flow => "",
            Kind::Fold { running: false, .. } => "fold; ",
            Kind::Fold { running: true, .. } => "scan; ",
        };
        let arith = if fixed {
            let a = arithmetic(stage);
            let mut parts = Vec::new();
            for (n, name) in [
                (a.multipliers, "variable × variable"),
                (a.by_bit, "× one bit"),
                (a.by_constant, "× constant"),
                (a.constant_divisions, "÷ constant"),
                (a.divisions, "÷ variable"),
            ] {
                if n > 0 {
                    parts.push(format!("{n} {name}"));
                }
            }
            total.multipliers += a.multipliers;
            total.by_bit += a.by_bit;
            total.by_constant += a.by_constant;
            total.constant_divisions += a.constant_divisions;
            total.divisions += a.divisions;
            if parts.is_empty() { "no products".to_string() } else { parts.join(", ") }
        } else {
            "counted in fixed point (--fixed)".to_string()
        };
        out.push_str(&format!(
            "  {:>5}  {:<width$}  {:>7}  {:>5}  {what}{arith}\n",
            i + 1,
            stage.target,
            cells,
            stage.reach
        ));
    }
    if fixed {
        out.push_str(&format!(
            "  {}-bit cells; products: {} of two variables, {} by a constant, {} by one bit (an AND); divisions: {} by a constant (a product by its magic number), {} by a variable (a divider)\n",
            cell_bits, total.multipliers, total.by_constant, total.by_bit, total.constant_divisions, total.divisions
        ));
    }
    if !replays.is_empty() {
        let cells: usize = replays.iter().map(|r| r.cells).sum();
        out.push_str(&format!(
            "  replay memories: {}, {} cells ({} kbit at {} bits a cell): a stage that reads by place (`⌷`, a turn, a broadcast) captures its sources and reads them back\n",
            replays.len(),
            cells,
            (cells * cell_bits).div_ceil(1024),
            cell_bits
        ));
    }
    for l in loops {
        out.push_str(&format!(
            "  ⇒ {}: stages {}..{} every round over {} cells, at most {} rounds\n",
            l.target,
            l.first_stage + 1,
            l.update + 1,
            l.cells,
            l.cap
        ));
    }
    out.push_str(&format!("  one cell a clock; latency {latency} clocks\n"));
    out
}

/// One flow as a stage: every fold or scan in the expression becomes a
/// stage first, innermost first, and its name stands in the expression;
/// then the flow's own stage, whose stream the target is on from here.
#[allow(clippy::too_many_arguments)]
fn flow_stage(
    src: &Expr,
    target: &str,
    line: usize,
    tau: f64,
    numbers: Numbers,
    shapes: &mut BTreeMap<String, Vec<usize>>,
    streams: &mut BTreeMap<String, Stream>,
    stages: &mut Vec<Stage>,
    made: &mut usize,
    replays: &mut Vec<Replay>,
) -> Result<()> {
    let src = extract_folds(src, line, tau, numbers, shapes, streams, stages, made, replays)?;
    let shape = expr_shape(&src, shapes)
        .or_else(|| shapes.get(target).cloned())
        .ok_or_else(|| unsupported("a flow with no shape", line))?;
    let stage = plan_stage(&src, target, shape.clone(), Kind::Flow, line, tau, numbers, shapes, streams, stages.len(), replays)?;
    let cells = shape.iter().product::<usize>().max(1);
    let origin = stage_origin(&stage, streams);
    streams.insert(
        target.to_string(),
        Stream {
            value: format!("st{}_{}", stage.index, ident(target)),
            valid: format!("v{}_out", stage.index),
            latency: stage.latency,
            origin,
            cells,
        },
    );
    shapes.insert(target.to_string(), shape);
    stages.push(stage);
    Ok(())
}

/// Inside a `⇒`: every fold or scan over spaces the loop does not change
/// becomes a stage before the loop, once, and its name stands in the
/// expression; a fold over what changes stays for the round.
#[allow(clippy::too_many_arguments)]
fn hoist_folds(
    expr: &Expr,
    variant: &BTreeSet<String>,
    line: usize,
    tau: f64,
    numbers: Numbers,
    shapes: &mut BTreeMap<String, Vec<usize>>,
    streams: &mut BTreeMap<String, Stream>,
    stages: &mut Vec<Stage>,
    made: &mut usize,
    replays: &mut Vec<Replay>,
) -> Result<Expr> {
    let sub = |e: &Expr, shapes: &mut BTreeMap<String, Vec<usize>>, streams: &mut BTreeMap<String, Stream>, stages: &mut Vec<Stage>, made: &mut usize, replays: &mut Vec<Replay>| -> Result<Box<Expr>> {
        Ok(Box::new(hoist_folds(e, variant, line, tau, numbers, shapes, streams, stages, made, replays)?))
    };
    Ok(match expr {
        Expr::Reduce { op, axis, operand } | Expr::Scan { op, axis, operand } => {
            let mut read: BTreeSet<String> = BTreeSet::new();
            all_spaces(operand, &mut read);
            if read.iter().any(|n| variant.contains(n)) {
                let operand = sub(operand, shapes, streams, stages, made, replays)?;
                if matches!(expr, Expr::Scan { .. }) {
                    Expr::Scan { op: *op, axis: *axis, operand }
                } else {
                    Expr::Reduce { op: *op, axis: *axis, operand }
                }
            } else {
                extract_folds(expr, line, tau, numbers, shapes, streams, stages, made, replays)?
            }
        }
        Expr::Number(_) | Expr::Var(_) | Expr::Call { .. } => expr.clone(),
        // A grade of what the loop leaves alone is ranked once, before it;
        // one of what changes, every round.
        Expr::Grade { operand, .. } => {
            let mut read: BTreeSet<String> = BTreeSet::new();
            all_spaces(operand, &mut read);
            if read.iter().any(|n| variant.contains(n)) {
                expr.clone()
            } else {
                extract_folds(expr, line, tau, numbers, shapes, streams, stages, made, replays)?
            }
        }
        Expr::AuditTrace(inner) => Expr::AuditTrace(sub(inner, shapes, streams, stages, made, replays)?),
        Expr::Builtin { op, operand } => Expr::Builtin { op: *op, operand: sub(operand, shapes, streams, stages, made, replays)? },
        Expr::Shift { dir, axis, operand } => Expr::Shift { dir: *dir, axis: *axis, operand: sub(operand, shapes, streams, stages, made, replays)? },
        Expr::Index { axis, operand } => Expr::Index { axis: *axis, operand: sub(operand, shapes, streams, stages, made, replays)? },
        Expr::Lift { axis, operand } => Expr::Lift { axis: *axis, operand: sub(operand, shapes, streams, stages, made, replays)? },
        Expr::BinaryOp { op, lhs, rhs } => Expr::BinaryOp {
            op: op.clone(),
            lhs: sub(lhs, shapes, streams, stages, made, replays)?,
            rhs: sub(rhs, shapes, streams, stages, made, replays)?,
        },
        Expr::Pick { mask, then, other } => Expr::Pick {
            mask: sub(mask, shapes, streams, stages, made, replays)?,
            then: sub(then, shapes, streams, stages, made, replays)?,
            other: sub(other, shapes, streams, stages, made, replays)?,
        },
        Expr::Rotate { by, axis, operand } => Expr::Rotate { by: *by, axis: *axis, operand: sub(operand, shapes, streams, stages, made, replays)? },
        Expr::Reverse { axis, operand } => Expr::Reverse { axis: *axis, operand: sub(operand, shapes, streams, stages, made, replays)? },
        Expr::Reshape { shape, operand } => Expr::Reshape { shape: shape.clone(), operand: sub(operand, shapes, streams, stages, made, replays)? },
        Expr::Transpose { axes, operand } => Expr::Transpose { axes: axes.clone(), operand: sub(operand, shapes, streams, stages, made, replays)? },
        Expr::Take { count, axis, operand } => Expr::Take { count: *count, axis: *axis, operand: sub(operand, shapes, streams, stages, made, replays)? },
        Expr::Drop { count, axis, operand } => Expr::Drop { count: *count, axis: *axis, operand: sub(operand, shapes, streams, stages, made, replays)? },
        Expr::Gather { index, operand } => Expr::Gather {
            index: sub(index, shapes, streams, stages, made, replays)?,
            operand: sub(operand, shapes, streams, stages, made, replays)?,
        },
    })
}

/// Replace every fold and scan in `expr` by a name, making a stage for each,
/// innermost first.
#[allow(clippy::too_many_arguments)]
fn extract_folds(
    expr: &Expr,
    line: usize,
    tau: f64,
    numbers: Numbers,
    shapes: &mut BTreeMap<String, Vec<usize>>,
    streams: &mut BTreeMap<String, Stream>,
    stages: &mut Vec<Stage>,
    made: &mut usize,
    replays: &mut Vec<Replay>,
) -> Result<Expr> {
    let sub = |e: &Expr, shapes: &mut BTreeMap<String, Vec<usize>>, streams: &mut BTreeMap<String, Stream>, stages: &mut Vec<Stage>, made: &mut usize, replays: &mut Vec<Replay>| -> Result<Box<Expr>> {
        Ok(Box::new(extract_folds(e, line, tau, numbers, shapes, streams, stages, made, replays)?))
    };
    Ok(match expr {
        Expr::Reduce { op, axis, operand } | Expr::Scan { op, axis, operand } => {
            let running = matches!(expr, Expr::Scan { .. });
            let operand = extract_folds(operand, line, tau, numbers, shapes, streams, stages, made, replays)?;
            let in_shape = expr_shape(&operand, shapes).ok_or_else(|| unsupported("a fold with no shape", line))?;
            let a = axis.unwrap_or_else(|| default_axis(&in_shape));
            if a >= in_shape.len() {
                return Err(unsupported(&format!("axis {a} of {in_shape:?}"), line));
            }
            *made += 1;
            let name = format!("{}{}{}", if running { "◈" } else { "◇" }, op, made);
            let stage = plan_stage(
                &operand,
                &name,
                in_shape.clone(),
                Kind::Fold { op: *op, axis: a, running },
                line,
                tau,
                numbers,
                shapes,
                streams,
                stages.len(),
                replays,
            )?;
            let out_shape = if running { in_shape.clone() } else { shape_without_axis(&in_shape, a) };
            let cells = out_shape.iter().product::<usize>().max(1);
            let origin = if running {
                stage_origin(&stage, streams)
            } else {
                Origin(format!("fold{}", stage.index))
            };
            streams.insert(
                name.clone(),
                Stream {
                    value: format!("st{}_{}", stage.index, ident(&name)),
                    valid: format!("v{}_out", stage.index),
                    latency: stage.latency,
                    origin,
                    cells,
                },
            );
            shapes.insert(name.clone(), out_shape);
            stages.push(stage);
            Expr::Var(name)
        }
        // A grade is a stage of its own too: it captures its space, ranks
        // each line, and streams the positions out.
        Expr::Grade { down, operand, .. } => {
            let Expr::Var(source) = &**operand else {
                return Err(unsupported("a grade of a computed value", line));
            };
            let shape = shapes.get(source).cloned().ok_or_else(|| HarmonyDisruption::SpaceErr {
                space_name: source.clone(),
                line,
            })?;
            *made += 1;
            let name = format!("{}{}", if *down { "⍒" } else { "⍋" }, made);
            let stage = plan_stage(expr, &name, shape.clone(), Kind::Flow, line, tau, numbers, shapes, streams, stages.len(), replays)?;
            let origin = stage_origin(&stage, streams);
            streams.insert(
                name.clone(),
                Stream {
                    value: format!("st{}_{}", stage.index, ident(&name)),
                    valid: format!("v{}_out", stage.index),
                    latency: stage.latency,
                    origin,
                    cells: shape.iter().product::<usize>().max(1),
                },
            );
            shapes.insert(name.clone(), shape);
            stages.push(stage);
            Expr::Var(name)
        }
        Expr::Number(_) | Expr::Var(_) => expr.clone(),
        Expr::AuditTrace(inner) => Expr::AuditTrace(sub(inner, shapes, streams, stages, made, replays)?),
        Expr::Builtin { op, operand } => Expr::Builtin { op: *op, operand: sub(operand, shapes, streams, stages, made, replays)? },
        Expr::Lift { axis, operand } => Expr::Lift { axis: *axis, operand: sub(operand, shapes, streams, stages, made, replays)? },
        Expr::BinaryOp { op, lhs, rhs } => Expr::BinaryOp {
            op: op.clone(),
            lhs: sub(lhs, shapes, streams, stages, made, replays)?,
            rhs: sub(rhs, shapes, streams, stages, made, replays)?,
        },
        Expr::Pick { mask, then, other } => Expr::Pick {
            mask: sub(mask, shapes, streams, stages, made, replays)?,
            then: sub(then, shapes, streams, stages, made, replays)?,
            other: sub(other, shapes, streams, stages, made, replays)?,
        },
        // The positions of a `⌷` are an expression like any other; what it
        // reads is a space's name.
        Expr::Gather { index, operand } => Expr::Gather {
            index: sub(index, shapes, streams, stages, made, replays)?,
            operand: operand.clone(),
        },
        // Anything else keeps its shape here and is judged by `sources`.
        other => other.clone(),
    })
}

/// The origin a stage's cells have: its sources' (they share one), or its
/// replay's when nothing is streamed and the replay paces it — inside a
/// `⇒` that origin is the round's, so what captures the stage's cells
/// takes them afresh each round.
fn stage_origin(stage: &Stage, streams: &BTreeMap<String, Stream>) -> Origin {
    match stage.chains.keys().next() {
        Some(s) => streams[s].origin.clone(),
        None if stage.timing.is_some() => Origin(format!("replay{}", stage.index)),
        None => Origin("constant".to_string()),
    }
}

/// Lay out one stage: which streams it reads, how deep its lines are, what
/// it computes.
#[allow(clippy::too_many_arguments)]
fn plan_stage(
    src: &Expr,
    target: &str,
    shape: Vec<usize>,
    kind: Kind,
    line: usize,
    tau: f64,
    numbers: Numbers,
    shapes: &mut BTreeMap<String, Vec<usize>>,
    streams: &mut BTreeMap<String, Stream>,
    index: usize,
    replays: &mut Vec<Replay>,
) -> Result<Stage> {
    let (srcs, reach) = sources(src, shapes, line)?;
    if srcs.is_empty() {
        return Err(unsupported("a flow with no space in it", line));
    }
    let mut lifts_of: BTreeMap<String, BTreeSet<Vec<usize>>> = BTreeMap::new();
    usage(src, line, &mut Vec::new(), &mut lifts_of)?;
    let mut by_place: BTreeSet<String> = BTreeSet::new();
    turned(src, &mut by_place);
    // Main sources have the result's shape and stream; broadcast ones are
    // read by place; a space a turn reads is captured whole.
    let mut main: Vec<String> = Vec::new();
    let mut broadcast: BTreeMap<(String, Vec<usize>), BroadcastRead> = BTreeMap::new();
    let mut whole: Vec<String> = Vec::new();
    for s in &srcs {
        if by_place.contains(s) && !lifts_of.contains_key(s) {
            if !streams.contains_key(s) {
                return Err(HarmonyDisruption::SpaceErr {
                    space_name: s.clone(),
                    line,
                });
            }
            whole.push(s.clone());
            continue;
        }
        let source_shape = shapes.get(s).cloned().ok_or_else(|| HarmonyDisruption::SpaceErr {
            space_name: s.clone(),
            line,
        })?;
        if !streams.contains_key(s) {
            return Err(HarmonyDisruption::SpaceErr {
                space_name: s.clone(),
                line,
            });
        }
        // A space read under several lifts is captured once and read at
        // as many places a cell, one for each.
        let every = lifts_of.get(s).cloned().unwrap_or_else(|| BTreeSet::from([Vec::new()]));
        for lifts in every {
            if lifts.is_empty() && source_shape == shape {
                main.push(s.clone());
                continue;
            }
            let (view, lifted) = lifted_view(&source_shape, &lifts)
                .ok_or_else(|| unsupported(&format!("the lift of `{s}`"), line))?;
            let stretches = view.len() == shape.len()
                && view.iter().zip(&shape).all(|(v, r)| v == r || *v == 1);
            if !stretches {
                return Err(unsupported(
                    &format!("`{s}` viewed as {view:?} against a flow of {shape:?}"),
                    line,
                ));
            }
            broadcast.insert(
                (s.clone(), lifts),
                BroadcastRead {
                    memory: format!("rpm{index}_{}", ident(s)),
                    source_shape: source_shape.clone(),
                    lifted,
                },
            );
        }
    }
    let origins: BTreeSet<Origin> = main.iter().map(|s| streams[s].origin.clone()).collect();
    let base = main.iter().map(|s| streams[s].latency).max().unwrap_or(1);
    let sparse = origins.iter().any(|o| o.0.starts_with("fold"));
    let uneven = sparse && main.iter().any(|s| streams[s].latency != base);
    // A grade's stage ranks its source between capturing it and reading it
    // back, so it is always a replay.
    let sort = match src {
        Expr::Grade { down, axis, .. } => {
            let (stride, extent) = axis_geometry(&shape, *axis).ok_or_else(|| unsupported("a grade along an axis past the shape", line))?;
            let cells = shape.iter().product::<usize>().max(1);
            Some(Sort { outer: cells / (stride * extent).max(1), extent, inner: stride, down: *down })
        }
        _ => None,
    };
    let replay = sort.is_some()
        || !broadcast.is_empty()
        || !whole.is_empty()
        || !by_place.is_empty()
        || origins.len() > 1
        || uneven;

    // A replay captures every source and streams the main ones back under
    // aliases; the expression reads the aliases.
    type Chains = BTreeMap<String, (String, String, usize, usize, usize)>;
    let (src, chains, timing, base): (Expr, Chains, Option<String>, usize) = if replay {
        let mut captured_main: Vec<(String, Stream)> = Vec::new();
        let mut renamed: BTreeMap<String, String> = BTreeMap::new();
        let cells = shape.iter().product::<usize>().max(1);
        // The captured copy goes by the alias, so a turn that reads the
        // alias by place finds its memory: m<stage>_<alias>.
        for s in &main {
            let alias = format!("{s}⟳r{index}");
            shapes.insert(alias.clone(), shapes[s].clone());
            let original = streams[s].clone();
            streams.insert(
                alias.clone(),
                Stream {
                    value: format!("rpr{index}_{}", ident(&alias)),
                    valid: format!("rpv{index}"),
                    latency: 1,
                    origin: Origin(format!("replay{index}")),
                    cells,
                },
            );
            captured_main.push((alias.clone(), original));
            renamed.insert(s.clone(), alias);
        }
        let read_by_place: BTreeSet<&String> = broadcast.keys().map(|(s, _)| s).collect();
        let captured_broadcast: Vec<(String, Stream)> = read_by_place
            .into_iter()
            .chain(whole.iter())
            .map(|s| (s.clone(), streams[s].clone()))
            .collect();
        replays.push(Replay {
            id: index,
            cells,
            main: captured_main,
            broadcast: captured_broadcast,
            round_reset: None,
            per_round: BTreeSet::new(),
            sort,
        });
        let src = rename(src, &|name: &str| renamed.get(name).cloned().unwrap_or_else(|| name.to_string()));
        let chains: Chains = renamed
            .values()
            .map(|alias| {
                let st = &streams[alias];
                (alias.clone(), (st.value.clone(), st.valid.clone(), st.latency, 2 * reach + 1, reach))
            })
            .collect();
        let timing = if renamed.is_empty() { Some(format!("rpv{index}")) } else { None };
        // A space both streamed and read under a lift goes by its alias in
        // the expression; its reads by place are still of its own memory.
        broadcast = broadcast
            .into_iter()
            .map(|((s, lifts), read)| ((renamed.get(&s).cloned().unwrap_or(s), lifts), read))
            .collect();
        (src, chains, timing, 1)
    } else {
        let chains: Chains = main
            .iter()
            .map(|s| {
                let st = &streams[s];
                (s.clone(), (st.value.clone(), st.valid.clone(), st.latency, 2 * reach + 1, reach))
            })
            .collect();
        (src.clone(), chains, None, base)
    };
    let stage_latency = base + reach + 2;
    let lowering = Lowering {
        shapes,
        chains: &chains,
        shape: &shape,
        stage: index,
        tau,
        line,
        numbers,
        broadcast: &broadcast,
        parts: RefCell::new(Vec::new()),
        seen: RefCell::new(BTreeMap::new()),
    };
    let marked = lowering.lower(&src)?;
    let parts = lowering.parts.into_inner();
    Ok(Stage {
        index,
        target: target.to_string(),
        shape,
        latency: stage_latency,
        reach,
        chains,
        expr: String::new(),
        marked,
        parts,
        lets: Vec::new(),
        kind,
        round_reset: None,
        timing,
    })
}

/// A replay's memories, capture and read-out, ahead of its stage.
fn emit_replay(sv: &mut String, r: &Replay, numbers: Numbers) {
    let k = r.id;
    let ty = numbers.ty();
    let round = |stream: &Stream| -> String {
        match &r.round_reset {
            Some(rs) if r.per_round.contains(&stream.origin) => format!("(rst || {rs})"),
            _ => "rst".to_string(),
        }
    };
    let restart = match &r.round_reset {
        Some(rs) => format!("(rst || {rs})"),
        None => "rst".to_string(),
    };
    let _ = writeln!(sv);
    let _ = writeln!(sv, "  // ---- replay for stage {k}: {} cells streamed back out of memory", r.cells);
    let all: Vec<&(String, Stream)> = r.main.iter().chain(r.broadcast.iter()).collect();
    for (name, stream) in &all {
        let sid = ident(name);
        let _ = writeln!(sv, "  {ty} rpm{k}_{sid} [0:{}];  // {name}, captured", stream.cells - 1);
        let _ = writeln!(sv, "  logic [{}:0] rpc{k}_{sid};", bits(stream.cells) - 1);
    }
    for (name, _) in &r.main {
        let _ = writeln!(sv, "  {ty} rpr{k}_{};  // {name} streamed back", ident(name));
    }
    let _ = writeln!(sv, "  logic rpv{k};");
    let _ = writeln!(sv, "  logic [1:0] rps{k};  // 0 capture, 1 read, 2 done, 3 rank");
    let _ = writeln!(sv, "  logic [{}:0] rpi{k};", bits(r.cells) - 1);
    // A grade ranks each line of its source: cell i of a line goes to
    // place n, where n counts the cells before it in the grade's order and
    // the equal ones before it in the line — the stable order. One
    // comparison a clock: `extent` clocks for every cell.
    if let Some(sort) = r.sort {
        let _ = writeln!(sv, "  {ty} rpo{k} [0:{}];  // the positions, ranked", r.cells - 1);
        let _ = writeln!(sv, "  logic [{}:0] rqo{k};  // the line: before the axis", bits(sort.outer) - 1);
        let _ = writeln!(sv, "  logic [{}:0] rqt{k};  // the line: after the axis", bits(sort.inner) - 1);
        let _ = writeln!(sv, "  logic [{}:0] rqa{k}, rqb{k}, rqn{k};  // the cell ranked, the one it is held to, the count", bits(sort.extent) - 1);
    }
    // Each capture restarts on its own terms: a stream of the round's own
    // making every round, one from outside the loop only on reset.
    for (name, stream) in &all {
        let sid = ident(name);
        let _ = writeln!(sv, "  always_ff @(posedge clk) begin");
        let _ = writeln!(sv, "    if ({}) rpc{k}_{sid} <= 0;", round(stream));
        let _ = writeln!(
            sv,
            "    else if (rps{k} == 0 && {} && rpc{k}_{sid} < {}) begin rpm{k}_{sid}[rpc{k}_{sid}] <= {}; rpc{k}_{sid} <= rpc{k}_{sid} + 1; end",
            stream.valid, stream.cells, stream.value
        );
        let _ = writeln!(sv, "  end");
    }
    // Inside a loop, the reading waits for a round to have begun. A source
    // from outside the loop is captured as soon as it streams past, which
    // can be before the loop has its starting grid; read back then, the
    // stage behind it handed the loop a cell in the very clock the first
    // round's start was clearing the stage, the loop's writer counted it,
    // and the round never reached its count (found by difftest: a starting
    // grid made of two folds, replayed, arrived late).
    let begun = match &r.round_reset {
        Some(rs) => {
            let _ = writeln!(sv, "  logic rpg{k};  // a round has begun");
            let _ = writeln!(sv, "  always_ff @(posedge clk) if (rst) rpg{k} <= 1'b0; else if ({rs}) rpg{k} <= 1'b1;");
            format!(" && rpg{k}")
        }
        None => String::new(),
    };
    let _ = writeln!(sv, "  always_ff @(posedge clk) begin : replay{k}");
    let _ = writeln!(sv, "    logic all_captured;");
    if r.sort.is_some() {
        let _ = writeln!(sv, "    {ty} xa, xb;");
        let _ = writeln!(sv, "    logic ahead;");
        let _ = writeln!(sv, "    logic [{}:0] place;", bits(r.cells) - 1);
    }
    let _ = writeln!(sv, "    if ({restart}) begin");
    let _ = writeln!(sv, "      rpv{k} <= 1'b0; rps{k} <= 0; rpi{k} <= 0;");
    if r.sort.is_some() {
        let _ = writeln!(sv, "      rqo{k} <= 0; rqt{k} <= 0; rqa{k} <= 0; rqb{k} <= 0; rqn{k} <= 0;");
    }
    let _ = writeln!(sv, "    end else begin");
    let _ = writeln!(sv, "      rpv{k} <= 1'b0;");
    let done: Vec<String> = all.iter().map(|(n, st)| format!("(rpc{k}_{} == {})", ident(n), st.cells)).collect();
    let _ = writeln!(sv, "      all_captured = {};", done.join(" && "));
    let _ = writeln!(sv, "      case (rps{k})");
    let first = if r.sort.is_some() { 3 } else { 1 };
    let _ = writeln!(sv, "        0: if (all_captured{begun}) begin rps{k} <= {first}; rpi{k} <= 0; end");
    if let Some(sort) = r.sort {
        let (sid, _) = &r.main[0];
        let sid = ident(sid);
        let Sort { outer, extent, inner, down } = sort;
        let line_base = format!("(rqo{k} * {} + rqt{k})", extent * inner);
        let position = match numbers {
            Numbers::Real => format!("real'(rqa{k})"),
            Numbers::Fixed { .. } => format!("fx_int(rqa{k})"),
        };
        let _ = writeln!(sv, "        3: begin");
        let _ = writeln!(sv, "          xa = rpm{k}_{sid}[{line_base} + rqa{k} * {inner}];");
        let _ = writeln!(sv, "          xb = rpm{k}_{sid}[{line_base} + rqb{k} * {inner}];");
        let _ = writeln!(sv, "          ahead = rho_before(xb, xa, 1'b{}) || (!rho_before(xa, xb, 1'b{}) && rqb{k} < rqa{k});", u8::from(down), u8::from(down));
        let _ = writeln!(sv, "          if (rqb{k} == {}) begin", extent - 1);
        let _ = writeln!(sv, "            place = {line_base} + (rqn{k} + ahead) * {inner};");
        let _ = writeln!(sv, "            rpo{k}[place] <= {position};");
        let _ = writeln!(sv, "            rqb{k} <= 0; rqn{k} <= 0;");
        let _ = writeln!(sv, "            if (rqa{k} != {}) rqa{k} <= rqa{k} + 1;", extent - 1);
        let _ = writeln!(sv, "            else begin");
        let _ = writeln!(sv, "              rqa{k} <= 0;");
        let _ = writeln!(sv, "              if (rqt{k} != {}) rqt{k} <= rqt{k} + 1;", inner - 1);
        let _ = writeln!(sv, "              else begin");
        let _ = writeln!(sv, "                rqt{k} <= 0;");
        let _ = writeln!(sv, "                if (rqo{k} != {}) rqo{k} <= rqo{k} + 1;", outer - 1);
        let _ = writeln!(sv, "                else begin rqo{k} <= 0; rps{k} <= 1; rpi{k} <= 0; end");
        let _ = writeln!(sv, "              end");
        let _ = writeln!(sv, "            end");
        let _ = writeln!(sv, "          end else begin rqb{k} <= rqb{k} + 1; rqn{k} <= rqn{k} + ahead; end");
        let _ = writeln!(sv, "        end");
    }
    let _ = writeln!(sv, "        1: begin");
    for (name, _) in &r.main {
        let sid = ident(name);
        let from = if r.sort.is_some() { format!("rpo{k}") } else { format!("rpm{k}_{sid}") };
        let _ = writeln!(sv, "          rpr{k}_{sid} <= {from}[rpi{k}];");
    }
    let _ = writeln!(sv, "          rpv{k} <= 1'b1;");
    let _ = writeln!(sv, "          if (rpi{k} == {}) rps{k} <= 2; else rpi{k} <= rpi{k} + 1;", r.cells - 1);
    let _ = writeln!(sv, "        end");
    let _ = writeln!(sv, "        default: ;");
    let _ = writeln!(sv, "      endcase");
    let _ = writeln!(sv, "    end");
    let _ = writeln!(sv, "  end");
}

/// For an unsigned dividend of `n` bits and a divisor `d`: the multiplier
/// `m` of `n + 1` bits and the shift such that `(x * m) >> shift` is
/// `x / d` for every `x` below `2^n` (Granlund and Montgomery: `m` is
/// `2^(n + l) / d + 1` with `l = ceil(log2 d)`, so `m * d` lies within
/// `2^l` above `2^(n + l)`). None when the powers do not fit in 128 bits.
fn magic(d: u128, n: u32) -> Option<(u128, u32)> {
    if d == 0 {
        return None;
    }
    let l = 128 - (d - 1).leading_zeros();
    let shift = n + l;
    if shift >= 128 {
        return None;
    }
    Some(((1u128 << shift) / d + 1, shift))
}

/// A fixed-point division by a constant that is not a power of two: the
/// constant's even part comes off the dividend as a shift (a quotient by
/// `2^t` then by the odd part is the quotient by the product), and the odd
/// part is a magic multiplier over what is left of the `w + f`-bit
/// dividend. Returns the multiplier, its shift, the pre-shift `t`, whether
/// the constant is negative, and the multiplier's width in bits.
fn constant_divisor(e: &Expr, numbers: Numbers) -> Option<(u128, u32, u32, bool, u32)> {
    let Numbers::Fixed { width, frac } = numbers else { return None };
    let Expr::Number(v) = e else { return None };
    let raw = fixed_raw(*v, width, frac);
    if raw == 0 {
        return None;
    }
    let d = raw.unsigned_abs() as u128;
    let t = d.trailing_zeros();
    let n = width + frac - t;
    let (m, shift) = magic(d >> t, n)?;
    Some((m, shift, t, raw < 0, n + 1))
}

/// Every space named anywhere in the expression, folds and lifts included.
fn all_spaces(expr: &Expr, out: &mut BTreeSet<String>) {
    match expr {
        Expr::Var(name) => {
            if !is_tau(name) {
                out.insert(name.clone());
            }
        }
        Expr::Number(_) => {}
        Expr::AuditTrace(inner)
        | Expr::Builtin { operand: inner, .. }
        | Expr::Shift { operand: inner, .. }
        | Expr::Index { operand: inner, .. }
        | Expr::Lift { operand: inner, .. }
        | Expr::Reduce { operand: inner, .. }
        | Expr::Scan { operand: inner, .. }
        | Expr::Rotate { operand: inner, .. }
        | Expr::Reverse { operand: inner, .. }
        | Expr::Reshape { operand: inner, .. }
        | Expr::Transpose { operand: inner, .. }
        | Expr::Take { operand: inner, .. }
        | Expr::Drop { operand: inner, .. }
        | Expr::Grade { operand: inner, .. } => all_spaces(inner, out),
        Expr::BinaryOp { lhs, rhs, .. } | Expr::Gather { index: lhs, operand: rhs } => {
            all_spaces(lhs, out);
            all_spaces(rhs, out);
        }
        Expr::Pick { mask, then, other } => {
            for part in [mask, then, other] {
                all_spaces(part, out);
            }
        }
        Expr::Call { args, .. } => {
            for a in args {
                all_spaces(a, out);
            }
        }
    }
}

/// The expression with every space name mapped through `f`.
fn rename(expr: &Expr, f: &dyn Fn(&str) -> String) -> Expr {
    let sub = |e: &Expr| Box::new(rename(e, f));
    match expr {
        Expr::Var(name) if !is_tau(name) => Expr::Var(f(name)),
        Expr::Var(_) | Expr::Number(_) => expr.clone(),
        Expr::AuditTrace(inner) => Expr::AuditTrace(sub(inner)),
        Expr::Builtin { op, operand } => Expr::Builtin { op: *op, operand: sub(operand) },
        Expr::Shift { dir, axis, operand } => Expr::Shift { dir: *dir, axis: *axis, operand: sub(operand) },
        Expr::Index { axis, operand } => Expr::Index { axis: *axis, operand: sub(operand) },
        Expr::Lift { axis, operand } => Expr::Lift { axis: *axis, operand: sub(operand) },
        Expr::Reduce { op, axis, operand } => Expr::Reduce { op: *op, axis: *axis, operand: sub(operand) },
        Expr::Scan { op, axis, operand } => Expr::Scan { op: *op, axis: *axis, operand: sub(operand) },
        Expr::BinaryOp { op, lhs, rhs } => Expr::BinaryOp { op: op.clone(), lhs: sub(lhs), rhs: sub(rhs) },
        Expr::Rotate { by, axis, operand } => Expr::Rotate { by: *by, axis: *axis, operand: sub(operand) },
        Expr::Reverse { axis, operand } => Expr::Reverse { axis: *axis, operand: sub(operand) },
        Expr::Reshape { shape, operand } => Expr::Reshape { shape: shape.clone(), operand: sub(operand) },
        Expr::Transpose { axes, operand } => Expr::Transpose { axes: axes.clone(), operand: sub(operand) },
        Expr::Take { count, axis, operand } => Expr::Take { count: *count, axis: *axis, operand: sub(operand) },
        Expr::Drop { count, axis, operand } => Expr::Drop { count: *count, axis: *axis, operand: sub(operand) },
        Expr::Gather { index, operand } => Expr::Gather { index: sub(index), operand: sub(operand) },
        Expr::Pick { mask, then, other } => Expr::Pick { mask: sub(mask), then: sub(then), other: sub(other) },
        Expr::Grade { down, axis, operand } => Expr::Grade { down: *down, axis: *axis, operand: sub(operand) },
        other => other.clone(),
    }
}

/// A loop's memories and the signals its update stage reads, declared ahead
/// of the stage.
fn emit_loop_declarations(sv: &mut String, l: &Loop, numbers: Numbers) {
    let k = l.id;
    let n = l.cells;
    let ty = numbers.ty();
    let _ = writeln!(sv);
    let _ = writeln!(sv, "  // ---- loop {k}: ... ⇒ {} ({n} cells, at most {} sweeps)", l.target, l.cap);
    for (name, _) in &l.sources {
        let sid = ident(name);
        if *name == l.target {
            let _ = writeln!(sv, "  {ty} m{k}_{sid}_a [0:{}];  // {name}: the round's grid", n - 1);
            let _ = writeln!(sv, "  {ty} m{k}_{sid}_b [0:{}];  // {name}: the grid being written", n - 1);
        } else {
            let _ = writeln!(sv, "  {ty} m{k}_{sid} [0:{}];  // {name}, captured", n - 1);
        }
        let _ = writeln!(sv, "  logic [{}:0] cap{k}_{sid};  // cells captured", bits(n) - 1);
        let _ = writeln!(sv, "  {ty} rr{k}_{sid};  // the round stream of {name}");
    }
    let _ = writeln!(sv, "  logic rv{k};  // the round streams' valid");
    let _ = writeln!(sv, "  logic rs{k};  // a round starts: the update stage begins afresh");
    let _ = writeln!(sv, "  logic cur{k};  // which buffer of {} the round reads", l.target);
    let _ = writeln!(sv, "  logic [{}:0] i{k}, w{k};", bits(n) - 1);
    let _ = writeln!(sv, "  logic [{}:0] round{k}, sw{k};", bits(l.cap + 1) - 1);
    let _ = writeln!(sv, "  logic cv{k};");
    let _ = writeln!(sv, "  {ty} d{k};  // the largest move this round");
    let _ = writeln!(sv, "  {ty} wa{k}_a, wa{k}_b, wo{k}, wu{k}, wu{k}_2, wd{k};  // the writer's pipeline: the old cell read, then registered, the new one, their distance");
    let _ = writeln!(sv, "  logic wp{k}_1, wp{k}_2, wp{k}_3;");
    let _ = writeln!(sv, "  logic [2:0] ls{k};  // 0 capture, 1 read, 2 drain, 3 emit, 4 done");
    let _ = writeln!(sv, "  {ty} px{k};  // {} after the loop, streamed out", l.target);
    let _ = writeln!(sv, "  logic pv{k};");
}

/// The loop's controller: capture, rounds, the decision, the read-out.
fn emit_loop_logic(sv: &mut String, l: &Loop, update: &Stage, numbers: Numbers) {
    let k = l.id;
    let n = l.cells;
    let tid = ident(&l.target);
    let upd_value = format!("st{}_{}", update.index, ident(&update.target));
    let upd_valid = format!("v{}_out", update.index);
    let _ = writeln!(sv, "  always_ff @(posedge clk) begin : loop{k}");

    let _ = writeln!(sv, "    logic all_captured, settled, capped;");
    let _ = writeln!(sv, "    if (rst) begin");
    for (name, _) in &l.sources {
        let _ = writeln!(sv, "      cap{k}_{} <= 0;", ident(name));
    }
    let _ = writeln!(
        sv,
        "      rv{k} <= 1'b0; rs{k} <= 1'b0; cur{k} <= 1'b0; i{k} <= 0; w{k} <= 0; round{k} <= 0; sw{k} <= 0; cv{k} <= 1'b1; d{k} <= {}; ls{k} <= 0; pv{k} <= 1'b0; wp{k}_1 <= 1'b0; wp{k}_2 <= 1'b0; wp{k}_3 <= 1'b0;",
        numbers.lit(0.0)
    );
    let _ = writeln!(sv, "    end else begin");
    let _ = writeln!(sv, "      rv{k} <= 1'b0; rs{k} <= 1'b0; pv{k} <= 1'b0; wp{k}_1 <= 1'b0; wp{k}_2 <= 1'b0; wp{k}_3 <= 1'b0;");
    // Capture, always on: a source's cells land in its memory as they come.
    for (name, stream) in &l.sources {
        let sid = ident(name);
        let mem = if *name == l.target { format!("m{k}_{sid}_a") } else { format!("m{k}_{sid}") };
        let _ = writeln!(sv, "      if (ls{k} == 0 && {} && cap{k}_{sid} < {n}) begin {mem}[cap{k}_{sid}] <= {}; cap{k}_{sid} <= cap{k}_{sid} + 1; end", stream.valid, stream.value);
    }
    let all: Vec<String> = l.sources.iter().map(|(name, _)| format!("(cap{k}_{} == {n})", ident(name))).collect();
    let _ = writeln!(sv, "      all_captured = {};", all.join(" && "));
    let _ = writeln!(sv, "      case (ls{k})");
    let _ = writeln!(sv, "        0: if (all_captured) begin ls{k} <= 1; i{k} <= 0; w{k} <= 0; d{k} <= {}; rs{k} <= 1'b1; end", numbers.lit(0.0));
    // Read: one cell per clock from every source's memory.
    let _ = writeln!(sv, "        1: begin");
    for (name, _) in &l.sources {
        let sid = ident(name);
        if *name == l.target {
            let _ = writeln!(sv, "          rr{k}_{sid} <= cur{k} ? m{k}_{sid}_b[i{k}] : m{k}_{sid}_a[i{k}];");
        } else {
            let _ = writeln!(sv, "          rr{k}_{sid} <= m{k}_{sid}[i{k}];");
        }
    }
    let _ = writeln!(sv, "          rv{k} <= 1'b1;");
    let _ = writeln!(sv, "          if (i{k} == {}) ls{k} <= 2; else i{k} <= i{k} + 1;", n - 1);
    let _ = writeln!(sv, "        end");
    // Drain: the update stage finishes; when every cell is written and the
    // writer's pipeline has measured the last, decide.
    let _ = writeln!(sv, "        2: if (w{k} == {n} && !wp{k}_1 && !wp{k}_2 && !wp{k}_3) begin");
    let _ = writeln!(sv, "          settled = (d{k} <= {});", numbers.lit(l.tau));
    let _ = writeln!(sv, "          capped = (round{k} + 1 >= {});", l.cap);
    let _ = writeln!(sv, "          sw{k} <= sw{k} + 1;");
    let _ = writeln!(sv, "          if (settled || capped) begin");
    let _ = writeln!(sv, "            if (capped) cv{k} <= 1'b0;");
    let _ = writeln!(sv, "            cur{k} <= ~cur{k}; ls{k} <= 3; i{k} <= 0;");
    let _ = writeln!(sv, "          end else begin");
    let _ = writeln!(sv, "            cur{k} <= ~cur{k}; round{k} <= round{k} + 1; i{k} <= 0; w{k} <= 0; d{k} <= {}; rs{k} <= 1'b1; ls{k} <= 1;", numbers.lit(0.0));
    let _ = writeln!(sv, "          end");
    let _ = writeln!(sv, "        end");
    // Emit: the settled grid streamed out for what follows.
    let _ = writeln!(sv, "        3: begin");
    let _ = writeln!(sv, "          px{k} <= cur{k} ? m{k}_{tid}_b[i{k}] : m{k}_{tid}_a[i{k}];");
    let _ = writeln!(sv, "          pv{k} <= 1'b1;");
    let _ = writeln!(sv, "          if (i{k} == {}) ls{k} <= 4; else i{k} <= i{k} + 1;", n - 1);
    let _ = writeln!(sv, "        end");
    let _ = writeln!(sv, "        default: ;");
    let _ = writeln!(sv, "      endcase");
    // The writer: the update's cells into the other buffer, and the move
    // measured in four steps so that no step is longer than one carry
    // chain: the old cell read out of memory (a synchronous read), taken
    // into a register (block RAM's own output register), its distance to
    // the new one, the largest kept.
    let _ = writeln!(sv, "      if ((ls{k} == 1 || ls{k} == 2) && {upd_valid}) begin");
    let _ = writeln!(sv, "        wa{k}_a <= m{k}_{tid}_a[w{k}]; wa{k}_b <= m{k}_{tid}_b[w{k}]; wu{k} <= {upd_value}; wp{k}_1 <= 1'b1;");
    let _ = writeln!(sv, "        if (cur{k}) m{k}_{tid}_a[w{k}] <= {upd_value}; else m{k}_{tid}_b[w{k}] <= {upd_value};");
    let _ = writeln!(sv, "        w{k} <= w{k} + 1;");
    let _ = writeln!(sv, "      end");
    let _ = writeln!(sv, "      if (wp{k}_1) begin wo{k} <= cur{k} ? wa{k}_b : wa{k}_a; wu{k}_2 <= wu{k}; wp{k}_2 <= 1'b1; end");
    let _ = writeln!(sv, "      if (wp{k}_2) begin");
    match numbers {
        Numbers::Real => {
            let _ = writeln!(sv, "        wd{k} <= rho_abs(wu{k}_2 - wo{k});");
        }
        Numbers::Fixed { .. } => {
            let _ = writeln!(sv, "        wd{k} <= rho_abs(fx_sub(wu{k}_2, wo{k}));");
        }
    }
    let _ = writeln!(sv, "        wp{k}_3 <= 1'b1;");
    let _ = writeln!(sv, "      end");
    let _ = writeln!(sv, "      if (wp{k}_3 && wd{k} > d{k}) d{k} <= wd{k};");
    let _ = writeln!(sv, "    end");
    let _ = writeln!(sv, "  end");
}

/// A walk's memories and streams, ahead of the stages that read them.
fn emit_walk_declarations(sv: &mut String, w: &Walk, numbers: Numbers) {
    let k = w.id;
    let ty = numbers.ty();
    let (source, _, _, _) = &w.source;
    let source_cells = w.source.1.cells;
    let _ = writeln!(sv);
    let _ = writeln!(sv, "  // ---- walk {k}: ⍀ {source}, {} items of {} cells", w.items, w.item_cells);
    let _ = writeln!(sv, "  {ty} wm{k}_src [0:{}];  // {source}, captured", source_cells - 1);
    let _ = writeln!(sv, "  logic [{}:0] wcap{k}_src;", bits(source_cells) - 1);
    let _ = writeln!(sv, "  {ty} wr{k}_item;  // the item, streamed each round");
    for (c, _, cells, _, _) in &w.carried {
        let sid = ident(c);
        let _ = writeln!(sv, "  {ty} wm{k}_c_{sid}_a [0:{}], wm{k}_c_{sid}_b [0:{}];  // {c}, carried: read one, written the other", cells - 1, cells - 1);
        let _ = writeln!(sv, "  logic [{}:0] wcap{k}_c_{sid}, ww{k}_c_{sid};", bits(*cells) - 1);
        let _ = writeln!(sv, "  {ty} wr{k}_c_{sid};");
        let _ = writeln!(sv, "  {ty} wx{k}_{sid};  // {c} after the walk");
        let _ = writeln!(sv, "  logic wxv{k}_{sid};");
    }
    for (o, _, cells, _) in &w.outside {
        let sid = ident(o);
        let _ = writeln!(sv, "  {ty} wm{k}_o_{sid} [0:{}];  // {o}, read by the body", cells - 1);
        let _ = writeln!(sv, "  logic [{}:0] wcap{k}_o_{sid};", bits(*cells) - 1);
        let _ = writeln!(sv, "  {ty} wr{k}_o_{sid};");
    }
    for (h, shape, _) in &w.kept {
        let hid = ident(h);
        let cells = shape.iter().product::<usize>().max(1);
        let _ = writeln!(sv, "  {ty} wh{k}_{hid} [0:{}];  // {h}: every item's value", cells * w.items - 1);
        let _ = writeln!(sv, "  logic [{}:0] ww{k}_h_{hid};", bits(cells) - 1);
        let _ = writeln!(sv, "  {ty} wy{k}_{hid};  // {h} after the walk");
        let _ = writeln!(sv, "  logic wyv{k}_{hid};");
    }
    for (g, shape) in w.groups.iter().enumerate() {
        let _ = writeln!(sv, "  logic wv{k}_{g};  // the round's streams of {shape:?}");
    }
    let _ = writeln!(sv, "  logic ws{k};  // a round starts: the body's stages begin afresh");
    let _ = writeln!(sv, "  logic wcur{k};  // which buffer of the carried spaces the round reads");
    let _ = writeln!(sv, "  logic [{}:0] wi{k};", bits(w.round_cells()) - 1);
    let _ = writeln!(sv, "  logic [{}:0] wj{k};", bits(w.out_cells()) - 1);
    let _ = writeln!(sv, "  logic [{}:0] wround{k};  // the item", bits(w.items) - 1);
    let _ = writeln!(sv, "  logic [2:0] wls{k};  // 0 capture, 1 read, 2 drain, 3 emit, 4 done");
}

/// A walk's controller: capture, one round an item, the write-back of the
/// carried spaces and the histories, the read-out.
fn emit_walk_logic(sv: &mut String, w: &Walk) {
    let k = w.id;
    let n = w.items;
    let (_, source_stream, source_shape, a) = &w.source;
    let source_cells = source_stream.cells;
    let inner = source_shape[a + 1..].iter().product::<usize>().max(1);
    let round_cells = w.round_cells();
    let out_cells = w.out_cells();
    let _ = writeln!(sv);
    let _ = writeln!(sv, "  always_ff @(posedge clk) begin : walk{k}");
    let _ = writeln!(sv, "    logic all_captured, all_written;");
    let _ = writeln!(sv, "    if (rst) begin");
    let _ = writeln!(sv, "      wcap{k}_src <= 0;");
    for (c, ..) in &w.carried {
        let sid = ident(c);
        let _ = writeln!(sv, "      wcap{k}_c_{sid} <= 0; ww{k}_c_{sid} <= 0; wxv{k}_{sid} <= 1'b0;");
    }
    for (o, ..) in &w.outside {
        let _ = writeln!(sv, "      wcap{k}_o_{} <= 0;", ident(o));
    }
    for (h, ..) in &w.kept {
        let hid = ident(h);
        let _ = writeln!(sv, "      ww{k}_h_{hid} <= 0; wyv{k}_{hid} <= 1'b0;");
    }
    for g in 0..w.groups.len() {
        let _ = writeln!(sv, "      wv{k}_{g} <= 1'b0;");
    }
    let _ = writeln!(sv, "      ws{k} <= 1'b0; wcur{k} <= 1'b0; wi{k} <= 0; wj{k} <= 0; wround{k} <= 0; wls{k} <= 0;");
    let _ = writeln!(sv, "    end else begin");
    let mut pulses = vec![format!("ws{k} <= 1'b0;")];
    for g in 0..w.groups.len() {
        pulses.push(format!("wv{k}_{g} <= 1'b0;"));
    }
    for (c, ..) in &w.carried {
        pulses.push(format!("wxv{k}_{} <= 1'b0;", ident(c)));
    }
    for (h, ..) in &w.kept {
        pulses.push(format!("wyv{k}_{} <= 1'b0;", ident(h)));
    }
    let _ = writeln!(sv, "      {}", pulses.join(" "));
    // Capture: the walked space, the carried spaces' first values and what
    // the body reads from outside, as they stream past.
    let mut captured = vec![format!("(wcap{k}_src == {source_cells})")];
    let _ = writeln!(
        sv,
        "      if (wls{k} == 0 && {} && wcap{k}_src < {source_cells}) begin wm{k}_src[wcap{k}_src] <= {}; wcap{k}_src <= wcap{k}_src + 1; end",
        source_stream.valid, source_stream.value
    );
    for (c, stream, cells, _, _) in &w.carried {
        let sid = ident(c);
        let _ = writeln!(
            sv,
            "      if (wls{k} == 0 && {} && wcap{k}_c_{sid} < {cells}) begin wm{k}_c_{sid}_a[wcap{k}_c_{sid}] <= {}; wcap{k}_c_{sid} <= wcap{k}_c_{sid} + 1; end",
            stream.valid, stream.value
        );
        captured.push(format!("(wcap{k}_c_{sid} == {cells})"));
    }
    for (o, stream, cells, _) in &w.outside {
        let sid = ident(o);
        let _ = writeln!(
            sv,
            "      if (wls{k} == 0 && {} && wcap{k}_o_{sid} < {cells}) begin wm{k}_o_{sid}[wcap{k}_o_{sid}] <= {}; wcap{k}_o_{sid} <= wcap{k}_o_{sid} + 1; end",
            stream.valid, stream.value
        );
        captured.push(format!("(wcap{k}_o_{sid} == {cells})"));
    }
    let _ = writeln!(sv, "      all_captured = {};", captured.join(" && "));
    let mut written = vec!["1'b1".to_string()];
    for (c, _, cells, _, _) in &w.carried {
        written.push(format!("(ww{k}_c_{} == {cells})", ident(c)));
    }
    for (h, shape, _) in &w.kept {
        written.push(format!("(ww{k}_h_{} == {})", ident(h), shape.iter().product::<usize>().max(1)));
    }
    let _ = writeln!(sv, "      all_written = {};", written.join(" && "));
    let _ = writeln!(sv, "      case (wls{k})");
    let _ = writeln!(sv, "        0: if (all_captured) begin wls{k} <= 1; wi{k} <= 0; ws{k} <= 1'b1; end");
    // Read: the item's cells out of the walked space, the carried spaces
    // out of the buffer the round reads, the outside ones as they are.
    let _ = writeln!(sv, "        1: begin");
    let _ = writeln!(
        sv,
        "          if (wi{k} < {}) wr{k}_item <= wm{k}_src[(wi{k} / {inner}) * {} + wround{k} * {inner} + (wi{k} % {inner})];",
        w.item_cells,
        n * inner
    );
    for (c, _, cells, _, _) in &w.carried {
        let sid = ident(c);
        let _ = writeln!(sv, "          if (wi{k} < {cells}) wr{k}_c_{sid} <= wcur{k} ? wm{k}_c_{sid}_b[wi{k}] : wm{k}_c_{sid}_a[wi{k}];");
    }
    for (o, _, cells, _) in &w.outside {
        let sid = ident(o);
        let _ = writeln!(sv, "          if (wi{k} < {cells}) wr{k}_o_{sid} <= wm{k}_o_{sid}[wi{k}];");
    }
    for g in 0..w.groups.len() {
        let _ = writeln!(sv, "          wv{k}_{g} <= (wi{k} < {});", w.group_cells(g));
    }
    let _ = writeln!(sv, "          if (wi{k} == {}) wls{k} <= 2; else wi{k} <= wi{k} + 1;", round_cells - 1);
    let _ = writeln!(sv, "        end");
    // Drain: when every carried space and every history has its cells,
    // the next item, or the read-out after the last.
    let _ = writeln!(sv, "        2: if (all_written) begin");
    let _ = writeln!(sv, "          wcur{k} <= ~wcur{k};");
    let _ = writeln!(sv, "          if (wround{k} == {}) begin wls{k} <= 3; wj{k} <= 0; end", n - 1);
    let mut again: Vec<String> = Vec::new();
    for (c, ..) in &w.carried {
        again.push(format!("ww{k}_c_{} <= 0;", ident(c)));
    }
    for (h, ..) in &w.kept {
        again.push(format!("ww{k}_h_{} <= 0;", ident(h)));
    }
    let _ = writeln!(
        sv,
        "          else begin wround{k} <= wround{k} + 1; wi{k} <= 0; ws{k} <= 1'b1; wls{k} <= 1; {} end",
        again.join(" ")
    );
    let _ = writeln!(sv, "        end");
    // Emit: the carried spaces and the histories, each on its own stream.
    let _ = writeln!(sv, "        3: begin");
    for (c, _, cells, _, _) in &w.carried {
        let sid = ident(c);
        let _ = writeln!(
            sv,
            "          if (wj{k} < {cells}) begin wx{k}_{sid} <= wcur{k} ? wm{k}_c_{sid}_b[wj{k}] : wm{k}_c_{sid}_a[wj{k}]; wxv{k}_{sid} <= 1'b1; end"
        );
    }
    for (h, shape, _) in &w.kept {
        let hid = ident(h);
        let cells = shape.iter().product::<usize>().max(1) * n;
        let _ = writeln!(sv, "          if (wj{k} < {cells}) begin wy{k}_{hid} <= wh{k}_{hid}[wj{k}]; wyv{k}_{hid} <= 1'b1; end");
    }
    let _ = writeln!(sv, "          if (wj{k} == {}) wls{k} <= 4; else wj{k} <= wj{k} + 1;", out_cells - 1);
    let _ = writeln!(sv, "        end");
    let _ = writeln!(sv, "        default: ;");
    let _ = writeln!(sv, "      endcase");
    // The writers: what the body leaves in a carried space into the buffer
    // the next round reads; a kept space's cells into its history at this
    // item's place along the walked axis.
    for (c, _, cells, _, (value, valid)) in &w.carried {
        let sid = ident(c);
        let _ = writeln!(sv, "      if ((wls{k} == 1 || wls{k} == 2) && {valid} && ww{k}_c_{sid} < {cells}) begin");
        let _ = writeln!(sv, "        if (wcur{k}) wm{k}_c_{sid}_a[ww{k}_c_{sid}] <= {value}; else wm{k}_c_{sid}_b[ww{k}_c_{sid}] <= {value};");
        let _ = writeln!(sv, "        ww{k}_c_{sid} <= ww{k}_c_{sid} + 1;");
        let _ = writeln!(sv, "      end");
    }
    for (h, shape, (value, valid)) in &w.kept {
        let hid = ident(h);
        let cells = shape.iter().product::<usize>().max(1);
        let v_inner = shape[(*a).min(shape.len())..].iter().product::<usize>().max(1);
        let _ = writeln!(sv, "      if ((wls{k} == 1 || wls{k} == 2) && {valid} && ww{k}_h_{hid} < {cells}) begin");
        let _ = writeln!(
            sv,
            "        wh{k}_{hid}[(ww{k}_h_{hid} / {v_inner}) * {} + wround{k} * {v_inner} + (ww{k}_h_{hid} % {v_inner})] <= {value};",
            n * v_inner
        );
        let _ = writeln!(sv, "        ww{k}_h_{hid} <= ww{k}_h_{hid} + 1;");
        let _ = writeln!(sv, "      end");
    }
    let _ = writeln!(sv, "    end");
    let _ = writeln!(sv, "  end");
}

/// The SystemVerilog of one stage: alignment, lines, counters, flush, the
/// computation, and for a fold the accumulators.
fn emit_stage(sv: &mut String, stage: &Stage, streams: &BTreeMap<String, Stream>, numbers: Numbers) {
    let ty = numbers.ty();
    let k = stage.index;
    let tid = ident(&stage.target);
    let r = stage.reach;
    let cells = stage.shape.iter().product::<usize>().max(1);
    let base = stage.chains.values().map(|c| c.2).max().unwrap_or(1);
    // What starts the stage afresh: reset, and for a loop's update stage
    // every round.
    let clear = match &stage.round_reset {
        Some(rs) => format!("(rst || {rs})"),
        None => "rst".to_string(),
    };
    let _ = writeln!(sv);
    let _ = writeln!(
        sv,
        "  // ---- stage {k}: {} (sweeps {:?}, reach {r}), latency {}",
        match stage.kind {
            Kind::Flow => format!("-> {}", stage.target),
            Kind::Fold { running, .. } => format!("{} {}", if running { "scan" } else { "fold" }, stage.target),
        },
        stage.shape,
        stage.latency
    );
    // Sources aligned to the latest of them, value and valid together.
    let first_src = stage.chains.keys().next().cloned();
    for (src, (value, valid, latency, _, _)) in &stage.chains {
        let sid = ident(src);
        let delay = base - latency;
        if delay == 0 {
            let _ = writeln!(sv, "  {ty} a{k}_{sid};  always_comb a{k}_{sid} = {value};");
            let _ = writeln!(sv, "  logic av{k}_{sid}; assign av{k}_{sid} = {valid};");
        } else {
            let _ = writeln!(sv, "  {ty} ad{k}_{sid} [0:{}];", delay - 1);
            let _ = writeln!(sv, "  logic adv{k}_{sid} [0:{}];", delay - 1);
            let _ = writeln!(sv, "  always_ff @(posedge clk) begin");
            let _ = writeln!(sv, "    ad{k}_{sid}[0] <= {value}; adv{k}_{sid}[0] <= {clear} ? 1'b0 : {valid};");
            let _ = writeln!(sv, "    for (int i = 1; i < {delay}; i++) begin ad{k}_{sid}[i] <= ad{k}_{sid}[i - 1]; adv{k}_{sid}[i] <= {clear} ? 1'b0 : adv{k}_{sid}[i - 1]; end");
            let _ = writeln!(sv, "  end");
            let _ = writeln!(sv, "  {ty} a{k}_{sid};  always_comb a{k}_{sid} = ad{k}_{sid}[{}];", delay - 1);
            let _ = writeln!(sv, "  logic av{k}_{sid}; assign av{k}_{sid} = adv{k}_{sid}[{}];", delay - 1);
        }
    }
    // A stage with no streamed source is paced by its replay's valid.
    let (src_cells, pace) = match &first_src {
        Some(name) => (streams[name].cells, format!("av{k}_{}", ident(name))),
        None => (cells, stage.timing.clone().unwrap_or_else(|| "1'b0".to_string())),
    };
    // Counters as wide as what they count, and the cell's coordinates kept
    // as counters with a carry rather than divided out of an index: what
    // sets the clock rate once the arithmetic is narrow.
    let cw = bits(src_cells + r + 3);
    let _ = writeln!(sv, "  // cells entered, real cells entered, zeros pushed through after the last, cells computed");
    let _ = writeln!(sv, "  logic [{}:0] n{k}_in, n{k}_real, n{k}_flushed, nc{k};", cw - 1);
    let _ = writeln!(sv, "  logic v{k}_src, fl{k}, en{k};");
    let _ = writeln!(sv, "  assign v{k}_src = {pace};");
    let _ = writeln!(
        sv,
        "  assign fl{k} = (n{k}_real == {src_cells}) && (n{k}_flushed < {}) && !v{k}_src;",
        r + 1
    );
    let _ = writeln!(sv, "  assign en{k} = v{k}_src || fl{k};");
    for (src, (_, _, _, length, centre)) in &stage.chains {
        let sid = ident(src);
        let l = format!("c{k}_{sid}");
        let _ = writeln!(sv, "  {ty} {l} [0:{}];  // {src}; centre tap {centre}", length - 1);
        let _ = writeln!(sv, "  always_ff @(posedge clk) if (en{k}) begin");
        let _ = writeln!(sv, "    {l}[0] <= v{k}_src ? a{k}_{sid} : {};", numbers.lit(0.0));
        let _ = writeln!(sv, "    for (int i = 1; i < {length}; i++) {l}[i] <= {l}[i - 1];");
        let _ = writeln!(sv, "  end");
    }
    let rank = stage.shape.len();
    let geometry: Vec<(usize, usize)> = (0..rank)
        .map(|a| axis_geometry(&stage.shape, Some(a)).unwrap_or((1, 1)))
        .collect();
    for (a, (_, extent)) in geometry.iter().enumerate() {
        let _ = writeln!(sv, "  logic [{}:0] pc{k}_{a};  // coordinate along axis {a}, 0..{}", bits(extent.max(&1) - 1) - 1, extent - 1);
    }
    let _ = writeln!(sv, "  {ty} st{k}_{tid};");
    let _ = writeln!(sv, "  logic v{k}_out;");
    if let Kind::Fold { axis, .. } = stage.kind {
        let (stride, _) = geometry[axis];
        let _ = writeln!(sv, "  {ty} acc{k} [0:{}];  // one accumulator per line across axis {axis}", stride - 1);
        let _ = writeln!(sv, "  logic [{}:0] tc{k};  // which line, 0..{}", bits(stride.max(1) - 1) - 1, stride - 1);
    }
    let _ = writeln!(sv, "  always_ff @(posedge clk) begin : stage{k}");
    let _ = writeln!(sv, "    longint pos [0:{}];", rank.max(1) - 1);
    let _ = writeln!(sv, "    {ty} x;");
    if !stage.lets.is_empty() {
        let names: Vec<&str> = stage.lets.iter().map(|(n, _)| n.as_str()).collect();
        let _ = writeln!(sv, "    {ty} {};", names.join(", "));
    }
    let _ = writeln!(sv, "    if ({clear}) begin");
    let mut zeroed: Vec<String> = vec![
        format!("n{k}_in <= 0"),
        format!("n{k}_real <= 0"),
        format!("n{k}_flushed <= 0"),
        format!("nc{k} <= 0"),
        format!("v{k}_out <= 1'b0"),
        format!("st{k}_{tid} <= {}", numbers.lit(0.0)),
    ];
    for a in 0..rank {
        zeroed.push(format!("pc{k}_{a} <= 0"));
    }
    if matches!(stage.kind, Kind::Fold { .. }) {
        zeroed.push(format!("tc{k} <= 0"));
    }
    let _ = writeln!(sv, "      {};", zeroed.join("; "));
    let _ = writeln!(sv, "    end else begin");
    let _ = writeln!(sv, "      v{k}_out <= 1'b0;");
    let _ = writeln!(sv, "      if (v{k}_src) n{k}_real <= n{k}_real + 1;");
    let _ = writeln!(sv, "      if (fl{k}) n{k}_flushed <= n{k}_flushed + 1;");
    let _ = writeln!(sv, "      if (en{k}) begin");
    let _ = writeln!(sv, "        n{k}_in <= n{k}_in + 1;");
    for a in 0..rank {
        let _ = writeln!(sv, "        pos[{a}] = pc{k}_{a};");
    }
    let _ = writeln!(sv, "        if (n{k}_in >= {} && nc{k} < {cells}) begin", r + 1);
    for (local, part) in &stage.lets {
        let _ = writeln!(sv, "          {local} = {part};");
    }
    let _ = writeln!(sv, "          x = {};", stage.expr);
    match stage.kind {
        Kind::Flow => {
            let _ = writeln!(sv, "          st{k}_{tid} <= x;");
            let _ = writeln!(sv, "          v{k}_out <= 1'b1;");
        }
        Kind::Fold { op, axis, running } => {
            let (stride, extent) = geometry[axis];
            let fixed = matches!(numbers, Numbers::Fixed { .. });
            let step = match (op, fixed) {
                (FoldOp::Sum, false) => "(a + x)",
                (FoldOp::Product, false) => "(a * x)",
                (FoldOp::Sum, true) => "fx_add(a, x)",
                (FoldOp::Product, true) => "fx_mul(a, x)",
                (FoldOp::Max, _) => "((x > a) ? x : a)",
                (FoldOp::Min, _) => "((x < a) ? x : a)",
            };
            let _ = writeln!(sv, "          begin : accumulate");
            let _ = writeln!(sv, "            {ty} a, next;");
            let _ = writeln!(sv, "            a = (pc{k}_{axis} == 0) ? {} : acc{k}[tc{k}];", numbers.lit(op.identity()));
            let _ = writeln!(sv, "            next = {step};");
            let _ = writeln!(sv, "            acc{k}[tc{k}] <= next;");
            if running {
                let _ = writeln!(sv, "            st{k}_{tid} <= next;");
                let _ = writeln!(sv, "            v{k}_out <= 1'b1;");
            } else {
                let _ = writeln!(sv, "            if (pc{k}_{axis} == {}) begin st{k}_{tid} <= next; v{k}_out <= 1'b1; end", extent - 1);
            }
            let _ = writeln!(sv, "            tc{k} <= (tc{k} == {}) ? 0 : tc{k} + 1;", stride - 1);
            let _ = writeln!(sv, "          end");
        }
    }
    let _ = writeln!(sv, "          nc{k} <= nc{k} + 1;");
    // The coordinates advance with a carry from the innermost axis out.
    if rank > 0 {
        let mut text = String::new();
        let mut indent = "          ".to_string();
        for a in (0..rank).rev() {
            let extent = geometry[a].1;
            let _ = writeln!(text, "{indent}if (pc{k}_{a} != {}) pc{k}_{a} <= pc{k}_{a} + 1;", extent.max(1) - 1);
            let _ = writeln!(text, "{indent}else begin");
            let _ = writeln!(text, "{indent}  pc{k}_{a} <= 0;");
            indent.push_str("  ");
        }
        for _ in 0..rank {
            indent.truncate(indent.len() - 2);
            let _ = writeln!(text, "{indent}end");
        }
        sv.push_str(&text);
    }
    let _ = writeln!(sv, "        end");
    let _ = writeln!(sv, "      end");
    let _ = writeln!(sv, "    end");
    let _ = writeln!(sv, "  end");
}

/// The helpers every module carries: the language's operations that are not
/// one SystemVerilog operator, written to give the reference's bits.
fn functions(numbers: Numbers) -> String {
    match numbers {
        Numbers::Real => REAL_FUNCTIONS.to_string(),
        Numbers::Fixed { width, frac } => {
            let w = width;
            let f = frac;
            let one = numbers.lit(1.0);
            let zero = numbers.lit(0.0);
            let step_mask = format!("{w}'sh{:0wd$X}", ((1u128 << f) - 1) as u64 & mask(w), wd = w.div_ceil(4) as usize);
            // No casts: Yosys and Verilator agree on assignments, which
            // sign-extend into a wider variable and truncate into a narrower.
            format!(
                r#"
  // Fixed point Q{w}.{f}: what an integer datapath does. The reference is
  // numeric::Fixed in the compiler: sums wrap, products floor, quotients
  // truncate toward zero, a division by zero is zero.
  typedef logic signed [{wm}:0] cell_t;
  typedef logic signed [{w2m}:0] wide_t;
  function automatic cell_t fx_add(input cell_t a, input cell_t b);
    fx_add = a + b;
  endfunction
  function automatic cell_t fx_sub(input cell_t a, input cell_t b);
    fx_sub = a - b;
  endfunction
  function automatic cell_t fx_mul(input cell_t a, input cell_t b);
    wide_t x, y, p;
    x = a;
    y = b;
    p = x * y;
    fx_mul = p >>> {f};
  endfunction
  function automatic cell_t fx_div(input cell_t a, input cell_t b);
    wide_t n, d, q;
    if (b == {zero}) fx_div = {zero};
    else begin
      n = a;
      n = n <<< {f};
      d = b;
      q = n / d;
      fx_div = q;
    end
  endfunction
  // a / d for a constant d that is no power of two: the magnitude of a << f,
  // less the constant's even part as a shift by t, times m, shifted down,
  // is its quotient by |d| exactly for every a (m is 2^(n + l) / odd + 1 in
  // n + 1 bits for the n-bit dividend left, l = ceil(log2 odd)); the sign
  // goes back on after. The reference's quotient, truncated toward zero,
  // as a multiplier by a constant rather than a divider.
  function automatic cell_t fx_div_const(input cell_t a, input logic [{n}:0] m, input integer sh, input integer t, input logic dneg);
    logic signed [{nm}:0] num, qs;
    logic [{nm}:0] mag, q;
    logic [{n2}:0] prod;
    num = a;
    num = num <<< {f};
    mag = (num < 0) ? -num : num;
    mag = mag >> t;
    prod = mag * m;
    q = prod >> sh;
    qs = q;
    fx_div_const = ((a < {zero}) != dneg) ? -qs : qs;
  endfunction
  function automatic cell_t fx_shl(input cell_t a, input integer k);
    fx_shl = a <<< k;
  endfunction
  function automatic cell_t fx_shr(input cell_t a, input integer k);
    fx_shr = a >>> k;
  endfunction
  // a / 2^k truncated toward zero: a negative value is biased up first.
  function automatic cell_t fx_div_pow2(input cell_t a, input integer k);
    cell_t bias, biased;
    bias = ({w}'sh1 <<< k) - {w}'sh1;
    biased = (a < {zero}) ? a + bias : a;
    fx_div_pow2 = biased >>> k;
  endfunction
  function automatic cell_t fx_floor(input cell_t a);
    fx_floor = a & ~{step_mask};
  endfunction
  function automatic cell_t fx_ceil(input cell_t a);
    cell_t r;
    r = a + {step_mask};
    fx_ceil = r & ~{step_mask};
  endfunction
  // A whole number as a cell: the coordinate `⍳` reads.
  function automatic cell_t fx_int(input longint i);
    wide_t x;
    x = i;
    x = x <<< {f};
    fx_int = x;
  endfunction
  function automatic cell_t rho_mask(input logic holds, input cell_t l);
    rho_mask = holds ? l : {zero};
  endfunction
  function automatic cell_t rho_abs(input cell_t x);
    cell_t r;
    r = -x;
    rho_abs = (x < {zero}) ? r : x;
  endfunction
  function automatic cell_t rho_ind(input cell_t x);
    rho_ind = (x != {zero}) ? {one} : {zero};
  endfunction
  // A grade's order: rising or falling by value.
  function automatic logic rho_before(input cell_t x, input cell_t y, input logic down);
    rho_before = down ? (x > y) : (x < y);
  endfunction
  function automatic cell_t rho_extreme(input cell_t l, input cell_t r, input logic greater);
    rho_extreme = greater ? ((l > r) ? l : r) : ((l < r) ? l : r);
  endfunction
  // APL's residue: B - A * floor(B / A); 0 | B is B. Both cells carry the
  // same 2^F, so it is the residue of the raw integers, exact: the
  // remainder toward zero, moved by A when its sign is not A's.
  function automatic cell_t rho_residue(input cell_t a, input cell_t b);
    wide_t x, y, r;
    x = b;
    y = a;
    if (a == {zero}) y = 1;
    r = x % y;
    if (r != 0 && ((r < 0) != (y < 0))) r = r + y;
    if (a == {zero}) rho_residue = b;
    else rho_residue = r;
  endfunction
  // The roll over the cell's bits, sign-extended to 64: the top {f} bits of
  // the hash are the fraction of a number in [0, 1).
  function automatic cell_t rho_roll(input cell_t x);
    longint signed xs;
    longint unsigned z;
    xs = x;
    z = xs;
    z = z + 64'h9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) * 64'hBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) * 64'h94D049BB133111EB;
    z = z ^ (z >> 31);
    rho_roll = z >> {shift};
  endfunction
"#,
                wm = w - 1,
                w2m = 2 * w - 1,
                n = w + f,
                nm = w + f - 1,
                n2 = 2 * (w + f),
                shift = 64 - f
            )
        }
    }
}

const REAL_FUNCTIONS: &str = r#"
  // A literal, kept apart from the arithmetic around it. Verilator gathers
  // the constants of a sum of reals to the front — `(a + 49) + b` became
  // `49 + (a + b)`, which rounds otherwise — even with its optimiser off.
  // A call it does not inline is not a constant to it.
  function automatic real rho_lit(input logic [63:0] bits);
    /*verilator no_inline_task*/
    return $bitstoreal(bits);
  endfunction
  // NaN read from the bits: an all-ones exponent with a fraction. `x != x`
  // says the same in IEEE arithmetic, but Verilator 5.02x folds it to false.
  function automatic logic rho_is_nan(input real x);
    logic [63:0] b;
    b = $realtobits(x);
    return (b[62:52] == 11'h7FF) && (b[51:0] != 52'h0);
  endfunction
  // A comparison masks: the left value where it holds, zero elsewhere.
  function automatic real rho_mask(input logic holds, input real l);
    return holds ? l : $bitstoreal(64'h0);
  endfunction
  // |x| by clearing the sign, so -0 becomes +0 as fabs has it.
  function automatic real rho_abs(input real x);
    return $bitstoreal($realtobits(x) & 64'h7FFFFFFFFFFFFFFF);
  endfunction
  // 1 where the value is not zero (a NaN is not zero), 0 at zero.
  function automatic real rho_ind(input real x);
    return (x != $bitstoreal(64'h0)) ? $bitstoreal(64'h3FF0000000000000) : $bitstoreal(64'h0);
  endfunction
  // A grade's order: by value, -0 equal to +0, a NaN after every number
  // whichever way the grade runs.
  function automatic logic rho_before(input real x, input real y, input logic down);
    rho_before = !rho_is_nan(x) && (rho_is_nan(y) || (down ? (x > y) : (x < y)));
  endfunction
  // IEEE 754-2019 maximum / minimum: a NaN propagates, -0 orders below +0.
  function automatic real rho_extreme(input real l, input real r, input logic greater);
    real by_value, by_sign, ordered;
    if (rho_is_nan(l)) return l;
    if (rho_is_nan(r)) return r;
    by_value = greater ? ((l > r) ? l : r) : ((l < r) ? l : r);
    by_sign = greater ? ((1.0 / l > 1.0 / r) ? l : r) : ((1.0 / l < 1.0 / r) ? l : r);
    ordered = (l == r) ? by_sign : by_value;
    return ordered;
  endfunction
  // APL's residue: B - A * floor(B / A); 0 | B is B.
  function automatic real rho_residue(input real a, input real b);
    real q, rem;
    q = $floor(b / a);
    rem = b - a * q;
    return (a == $bitstoreal(64'h0)) ? b : rem;
  endfunction
  // The roll: splitmix64's finaliser over the bits, the top 53 scaled into [0, 1).
  function automatic real rho_roll(input real x);
    longint unsigned z;
    z = rho_is_nan(x) ? 64'd0 : $realtobits(x);
    z = z + 64'h9E3779B97F4A7C15;
    z = (z ^ (z >> 30)) * 64'hBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) * 64'h94D049BB133111EB;
    z = z ^ (z >> 31);
    return real'(z >> 11) * $bitstoreal(64'h3CA0000000000000);
  endfunction
"#;

/// Write the circuit to `dir` as rho_kernel.sv and rho_harness.cpp.
pub fn write(circuit: &Circuit, dir: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("rho_kernel.sv"), &circuit.module)?;
    std::fs::write(dir.join("rho_harness.cpp"), &circuit.harness)?;
    Ok(())
}

/// The verilator to run: $VERILATOR, else `verilator` on the path.
pub fn verilator() -> String {
    std::env::var("VERILATOR").unwrap_or_else(|_| "verilator".to_string())
}

/// What synthesis and place-and-route reported for a circuit.
#[derive(Debug, Default, Clone)]
pub struct Synthesis {
    /// Cell counts from Yosys `stat`, by cell type.
    pub cells: BTreeMap<String, u64>,
    /// nextpnr's maximum clock frequency in MHz, when it ran.
    pub fmax_mhz: Option<f64>,
    pub log: String,
}

/// Synthesise the circuit in `dir` for an FPGA family with Yosys ($YOSYS
/// or `yosys`), and place and route it with nextpnr when that is found
/// ($NEXTPNR_ICE40 / $NEXTPNR_ECP5 or on the path) to get a clock rate.
/// `family` is "ice40" (hx8k) or "ecp5" (85k). Only a fixed-point circuit
/// synthesises; `real` cells stop at Yosys with an error.
pub fn synthesize(dir: &Path, family: &str) -> std::io::Result<Synthesis> {
    let yosys = std::env::var("YOSYS").unwrap_or_else(|_| "yosys".to_string());
    let json = dir.join("rho_kernel.json");
    let script = format!(
        "read_verilog -sv {}; synth_{family} -top rho_kernel -json {}; stat",
        dir.join("rho_kernel.sv").display(),
        json.display()
    );
    // Not quiet: `stat` writes to the log, which is what is parsed.
    let out = Command::new(&yosys).args(["-Q", "-T", "-p", &script]).output()?;
    let mut log = String::from_utf8_lossy(&out.stdout).to_string();
    log.push_str(&String::from_utf8_lossy(&out.stderr));
    if !out.status.success() {
        return Err(std::io::Error::other(format!("yosys failed:\n{log}")));
    }
    // `stat` lines read `     567   SB_LUT4` (or `TRELLIS_FF`, `$_...`).
    let mut cells = BTreeMap::new();
    for line in log.lines() {
        let mut words = line.split_whitespace();
        if let (Some(count), Some(kind), None) = (words.next(), words.next(), words.next()) {
            if let Ok(n) = count.parse::<u64>() {
                if kind.chars().next().is_some_and(|c| c.is_ascii_uppercase() || c == '$') {
                    *cells.entry(kind.to_string()).or_insert(0) = n;
                }
            }
        }
    }
    let (tool_env, tool, device_args): (&str, &str, Vec<&str>) = match family {
        "ecp5" => ("NEXTPNR_ECP5", "nextpnr-ecp5", vec!["--85k", "--lpf-allow-unconstrained"]),
        _ => ("NEXTPNR_ICE40", "nextpnr-ice40", vec!["--hx8k", "--package", "ct256", "--pcf-allow-unconstrained"]),
    };
    let nextpnr = std::env::var(tool_env).unwrap_or_else(|_| tool.to_string());
    let mut fmax_mhz = None;
    if let Ok(pnr) = Command::new(&nextpnr)
        .args(&device_args)
        .args(["--json", &json.display().to_string(), "--freq", "1"])
        .output()
    {
        let text = format!("{}{}", String::from_utf8_lossy(&pnr.stdout), String::from_utf8_lossy(&pnr.stderr));
        // "Max frequency for clock 'clk...': 61.23 MHz (PASS at 1.00 MHz)"
        for line in text.lines().rev() {
            if line.contains("Max frequency for clock") {
                if let Some((_, rest)) = line.rsplit_once(':') {
                    if let Some(num) = rest.split_whitespace().next() {
                        fmax_mhz = num.parse().ok();
                        break;
                    }
                }
            }
        }
        log.push_str(&text);
    }
    Ok(Synthesis { cells, fmax_mhz, log })
}

/// Build the circuit in `dir` with Verilator and run it over `inputs` (in
/// port order). Returns OUTPUT's cells and the clocks the run took.
/// Contraction is off in the generated C++ as it is in the kernel, so a
/// multiply-add rounds twice here too.
pub fn simulate(circuit: &Circuit, dir: &Path, inputs: &[Vec<f64>]) -> std::io::Result<Run> {
    write(circuit, dir)?;
    // Absolute paths: Verilator's makefile runs inside --Mdir, and older
    // Verilators (5.02x) keep the source paths as given, so a relative
    // path to the harness is not found from there.
    let dir = &std::fs::canonicalize(dir)?;
    let obj = dir.join("obj");
    let status = Command::new(verilator())
        .args([
            "--cc", "--exe", "--build", "-Wno-fatal", "-O2", "-CFLAGS", "-O2 -ffp-contract=off", "--Mdir",
        ])
        .arg(&obj)
        .arg(dir.join("rho_kernel.sv"))
        .arg(dir.join("rho_harness.cpp"))
        .output()?;
    if !status.status.success() {
        return Err(std::io::Error::other(format!(
            "verilator failed:\n{}\n{}",
            String::from_utf8_lossy(&status.stdout),
            String::from_utf8_lossy(&status.stderr)
        )));
    }
    let mut bytes: Vec<u8> = Vec::new();
    for space in inputs {
        for v in space {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    let in_path = dir.join("inputs.bin");
    let out_path = dir.join("output.bin");
    std::fs::write(&in_path, bytes)?;
    let run = Command::new(obj.join("Vrho_kernel")).arg(&in_path).arg(&out_path).output()?;
    if !run.status.success() {
        return Err(std::io::Error::other(format!(
            "the simulation failed:\n{}\n{}",
            String::from_utf8_lossy(&run.stdout),
            String::from_utf8_lossy(&run.stderr)
        )));
    }
    let stdout = String::from_utf8_lossy(&run.stdout);
    let field = |name: &str| -> u64 {
        stdout
            .split_whitespace()
            .skip_while(|w| *w != name)
            .nth(1)
            .and_then(|w| w.parse().ok())
            .unwrap_or(0)
    };
    let raw = std::fs::read(&out_path)?;
    let output = raw.as_chunks::<8>().0.iter().map(|c| f64::from_le_bytes(*c)).collect();
    Ok(Run {
        output,
        cycles: field("cycles"),
        sweeps: field("sweeps"),
        converged: field("converged") != 0,
    })
}

/// A comparison's operator, as SystemVerilog writes it, and its operands.
fn comparison(expr: &Expr) -> Option<(&'static str, &Expr, &Expr)> {
    let Expr::BinaryOp { op, lhs, rhs } = expr else { return None };
    let sym = match op {
        BinaryOpKind::Gt => ">",
        BinaryOpKind::Lt => "<",
        BinaryOpKind::Gte => ">=",
        BinaryOpKind::Lte => "<=",
        BinaryOpKind::Eq => "==",
        _ => return None,
    };
    Some((sym, lhs, rhs))
}

#[cfg(test)]
mod tests {
    use super::magic;

    #[test]
    fn the_magic_multiplier_divides_every_dividend_of_the_width() {
        // Every dividend of 12 bits by every divisor up to 2^12, and the
        // edges of 48 bits (Q32.16's dividend) by divisors around powers
        // of two and primes.
        for d in 1u128..=4096 {
            let (m, shift) = magic(d, 12).unwrap();
            assert!(m < (1u128 << 13));
            for x in 0u128..4096 {
                assert_eq!((x * m) >> shift, x / d, "{x} / {d}");
            }
        }
        let edges: Vec<u128> = (0..48).flat_map(|b| [(1u128 << b) - 1, 1u128 << b, (1u128 << b) + 1]).collect();
        for d in [3u128, 5, 7, 10, 100, 65535, 65537, 1_000_003, (1 << 31) - 1, (1 << 31) + 1, (1 << 47) - 1, (1 << 47) + 5] {
            let (m, shift) = magic(d, 48).unwrap();
            assert!(m < (1u128 << 49));
            for &x in &edges {
                let x = x & ((1u128 << 48) - 1);
                assert_eq!((x * m) >> shift, x / d, "{x} / {d}");
            }
        }
    }
}
