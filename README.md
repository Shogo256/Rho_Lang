# ρ (RHO)

[![CI](https://github.com/Shogo256/Rho_Lang/actions/workflows/ci.yml/badge.svg)](https://github.com/Shogo256/Rho_Lang/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/License-AGPL%203.0%20%2F%20commercial-blue.svg)](NOTICE)

```
   _ __
  | '_ \      ρ (RHO) 1.7.0
  | |_) |     an array language in the line of APL
  | .__/      one source → a native kernel, a JAX module, a circuit
  |_|
```

**Write a computation once. Run it on a PC, in JAX, or as an FPGA circuit — and get the same bits.**

ρ is an array language in the line of APL. You write what each cell is, over
whole arrays, with no indices and no loops, and `rhoc` turns it into a native
kernel, a JAX module or a SystemVerilog circuit.

## What it gives you

- **One source, the same answer on every target.** The native kernel, the
  JAX module and the circuit are generated from the same program and held
  bit for bit to one reference interpreter. There is no hand translation
  into an HDL: the circuit *is* the program.
- **Verified on every push.** Over two thousand random programs are
  generated, compiled and compared with the interpreter cell for cell on
  each commit — kernels at f64 and f32, threaded and single, and circuits
  simulated in Verilator — and an aarch64 kernel is checked under QEMU.
  Mismatches: zero.
- **Memory and time fixed before it runs.** Every buffer, in the kernel and
  in the circuit, has a size the declared shapes decide at compile time. A
  flow is one sweep, a walk runs once per item, a fixed point `⇒` stops at
  a cap you give: the longest a call can take is known in advance.
- **Every program finishes.** There is no way to write one that hangs.
- **Fast where it counts.** A chain of flows is one sweep at the memory
  bus's speed, threads give 3–4x in cache with identical bits, a million
  doubles grade in 56 ms, and a 48-cell Jacobi loop synthesises to 642 LUT4
  at 89 MHz on an ECP5.

| Target | How | Held to the reference interpreter |
|---|---|---|
| A native kernel (`.so`, C ABI, Python) | `rhoc program.rho` | bit for bit, at f64 and f32, threaded |
| A static library for aarch64 (`.a`, C ABI) | `rhoc program.rho --target aarch64-linux-gnu --emit-static libk.a` | bit for bit, at f64 and f32; `exp` `log` `sin` `cos` are the target's C library |
| A JAX module for CPU, GPU, TPU | `rhoc program.rho --emit-jax m.py` | bit for bit where XLA allows, within one ulp elsewhere |
| A SystemVerilog pipeline, one cell per clock | `rhoc program.rho --emit-sv dir --fixed 32.16` | bit for bit, in `real` and in fixed point; synthesised by Yosys and nextpnr |

```rho
{
    /* Jacobi: relax X until no cell moves by more than 𝜏 */
    INPUT:◯ □ 64 64
    INPUT → X
    ((INPUT / 4.0) + ((▷X + ▽X + ▷0X + ▽0X) / 4.0)) ⇒ X
    X → =
}
```

```bash
rhoc jacobi.rho --tau 1e-12 --max-iter 200 --run INPUT=field.bin --write OUTPUT=out.bin
```

## Why it holds

These guarantees come from a deliberately small language.

- **Shapes are fixed at compile time** — so every buffer's size is known
  before running, and no read can leave its buffer.
- **No branches** — every cell evaluates the same expression (a choice is
  `◐`, a multiplexer), so a vector unit and a pipeline run the program
  exactly as written.
- **No recursion, no unbounded loop** — so every program finishes.
- **No input or output** — a program is a pure function from its inputs to
  its results, which is why one source means the same thing as a kernel, a
  JAX module and a circuit.

Scatter, strings, nested arrays, data-dependent branching beyond `⇒`, an
integer type and FFT are left out for the same reason: each would break the
rule that a cell is one expression of other cells, with a shape known in
advance.

## What it is for

**Built for** signal processing in sensors and instruments, anomaly and
change detection, statistics over a stream — data that keeps arriving and
goes through the same computation each time. It also writes image filters,
stencil and diffusion solvers, cellular automata, Monte Carlo, small linear
algebra (products, norms, softmax), lookup tables, FIR filters, distance
fields and top-K selection, and runs the same programs as FPGA datapaths.

**Not for** web services, applications, file handling or dynamic data
structures. ρ computes; the caller talks to the world — C, Python or JAX
around a kernel, and an HDL such as Bluespec around a circuit, deciding
when to call it and where its results go.

## What it does not do yet

- **A circuit has one output port**, `OUTPUT`. A program with several
  results becomes several circuits side by side; the kernel and the JAX
  module already return every result.
- **A circuit has no backpressure.** It takes one frame per call, cells on
  consecutive clocks; the HDL around it holds input back.
- **A grade in a circuit is slow on long lines** (one comparison a clock).
  Correct, and bit for bit; short lines are where it fits today.
- **JAX is not bit for bit everywhere**: within one ulp where XLA reorders a
  fold or uses its own `exp`. The native kernel is exact.
- **The checks are tests and interval arithmetic, not proofs.** They run on
  every push and have found real bugs; a machine-checked proof is limited to
  the integer subset emitted to Lean.

## What you can do with it

### Write the computation

**Grids.** A program declares spaces with shapes of any rank and writes flows
over them, whole. Several inputs, several intermediates; a caller may read any
intermediate or leave it to the kernel. Shapes are fixed at compile time, so
every read has a known place and every buffer a known size.

**Neighbourhoods.** `▷` and `▽` read the cell before and after along any axis,
zero at the edge; `⌽` rotates, so a periodic boundary is one glyph; `↑` `↓`
take a window or a tail; `⍳` is each cell's coordinate, so masks, windows,
distances from a centre and Vandermonde matrices are one expression.

**Reductions.** `◇+ ◇× ◇> ◇<` collapse an axis, `◈` runs along it. Any fold
over any operation is an inner product: `◇+1 (A × B)` is a matrix product,
`◇<1 (D + E)` a min-plus product (one step of shortest paths). `□` lifts an
array against another: outer products, broadcasting, row and column
normalisation.

**Reads the data decides.** `I ⌷ X` reads X at the positions the cells of I
name: lookup tables, colour maps, resampling, permutations. `?X` hashes each
cell to a number in [0, 1) with no state, so a coordinate is a seed and a
Monte Carlo run gives the same numbers on any thread count.

**Iteration.** `expr ⇒ X` sweeps until no cell moves by more than `𝜏` or the
cap is reached, and the kernel reports which: Jacobi relaxation, diffusion,
distance fields, cellular automata, power iteration. Every round reads a
finished grid.

**State carried along an axis.** `⍀0 XS → X { flows }` runs the flows once
for each item of XS, in order: a filter's state, a detector's alarm, a
running estimate that is not a sum. A space the body writes that was there
before is carried from item to item and left with the last item's value; a
space it writes first is the item's own, and when the program reads it
after the walk it holds every item's value, laid along the walked axis.
`◈` is the walk whose step is `+ × ⌈ ⌊`; `⍀` takes any flows, so a state
machine, a decay that stops while an alarm is up, or a sum capped from both
sides is written as it is meant ([examples/cusum.rho](examples/cusum.rho)).

**Order.** `⍋X` and `⍒X` grade each line along an axis: the positions that
put it in rising or falling order, stably, a NaN after every number either
way. With `⌷` a grade sorts — `(⍒X) ⌷ X` — and with `↑` it selects: the K
largest of a line are `K ↑` that.

**Choice.** `◐ C A B` (ASCII `<?>`) is A's cell where C holds and B's where it does
not, each passed through untouched, so an infinity or a NaN on the side not
taken goes nowhere — where `(C × A) + ((1 - C) × B)` would make it a NaN.
C is read as `ind` reads it: a comparison written there is its truth, also
where the left side is zero; any other value holds where it is not zero. A
comparison stored in a space first is its mask, not its truth: store
`ind (A > B)` to keep the truth.

**Functions.** `name:{ params body }` with an expression or a body of flows,
called prefix (`smooth INPUT`) or, for two arguments, infix (`A mix B`).
Expanded at compile time and usable at any shape; a body inside `⇒` runs
every round.

**Numbers.** f64, f32, and fixed point `W.F` for circuits. Integers below
2^53 are exact in f64, so modular arithmetic (`q | X`) and counting are exact.

**Checks before running.** Undeclared spaces, shape mismatches and a missing
output are refused with a line. `! (expr)` is checked by interval arithmetic
that models binary64 rounding, so a claim that only holds over the reals is
not accepted.

**Exact integers.** Whole numbers below 2^53 are exact in f64, so counting,
histograms and modular arithmetic (`q | X`) give exact results; the
differential test runs integer programs modulo a prime on every push.

**Repeatable randomness.** `?X` is a hash of the cell, not a generator with
state: the same program gives the same random numbers on one thread or
sixteen, on a PC or in a circuit.

### Run it as a native kernel

- **One command to a shared library** with a C ABI: `rhoc program.rho`.
  Every space has a pointer slot (`rho_kernel_exec_spaces`), and the
  kernel's metadata lists each space's name, shape and role in JSON.
- **Run from the command line** without writing any C: `--run INPUT=in.bin`
  reads inputs from raw doubles or text, and `--write` saves any space,
  intermediates included.
- **Call from Python.** `rho.Kernel("(▷INPUT + ▽INPUT) / 2.0 → =")` is a
  kernel written once and compiled for each shape it is called with,
  cached on disk; `RhoEngine` wraps any compiled kernel and checks buffer
  lengths; `@rho.compile` turns a docstring into a kernel.
- **Fast by construction.** Flows that read each other cell for cell are
  fused into one sweep; every sweep is vectorised to the target's width and
  split across threads, and the bits are the same at any thread count and
  any vector width.
- **Safe to call from anywhere.** A kernel sets the floating-point mode it
  needs on entry and restores the caller's on exit, so the bits do not
  depend on a rounding mode or flush-to-zero the caller left set. The
  metadata says whether two threads may call it at once.
- **Zero-copy.** `&[0x…]` or `--bind` binds a space to a fixed address for
  memory-mapped data: `rho_kernel_exec` runs against it with no copy.
- **For other machines.** `--target aarch64-linux-gnu --emit-static` builds a
  static library for 64-bit ARM, and `--symbol-prefix` renames its symbols
  so several kernels link into one program.

### Put it in JAX

`--emit-jax m.py` writes a module for CPU, GPU and TPU through XLA: `jit` and
`vmap` apply, `grad` works through programs without `⇒`, a `⇒` is a
`while_loop` and a walk a `lax.scan`. It returns every space the program
writes, with the sweeps a `⇒` took and whether it settled.

### Make it a circuit

- **A streaming pipeline, one cell per clock,** in SystemVerilog, with a
  Verilator harness written next to it: `--emit-sv dir`.
- **Synthesisable fixed point.** `--fixed 32.16` makes every cell a
  two's-complement number that Yosys and nextpnr build: a 16×16 stencil is
  401 LUT4 at 75.8 MHz on an iCE40, a 48-cell Jacobi loop 642 LUT4 and 3
  block RAMs at 89 MHz on an ECP5.
- **The whole language, as hardware.** Shifts become line buffers, folds
  accumulators, a `⇒` a loop over block RAM, a broadcast or a `⌷` a memory
  read back at the computed place, a walk one round per item, a grade a
  ranking stage, `◐` a multiplexer — and a space read under two lifts, the
  table of every pair, one memory with two read ports.
- **See what it costs before synthesis.** `--explain` lists the stages, the
  products and dividers (a division by a constant becomes a multiplication
  by its magic number), and the replay memories in bits; `--fuse` trades
  stages for a longer path.
- **Plug it into a system.** The interface is clock, reset, `in_valid`, the
  inputs, `out_valid`, `OUTPUT`: an HDL such as Bluespec calls it per frame
  and decides when and where.

### Check it

- **Claims proved at compile time.** `! (OUTPUT >= 0)` is checked by
  interval arithmetic that models binary64 rounding: proved, refuted with
  the range it found, or reported as open.
- **Secrets kept out of timing.** `--constant-time` refuses any division by
  a variable, transcendental, `⇒`, or `⌷` at a secret position; `--public`
  names the tables that may be indexed; `rho_kernel_zeroize` wipes what a
  call leaves behind.
- **Errors that tell you how to write it.** A refused line gets a hint when
  it looks like another notation's habit — APL's `+/`, NumPy's `np.sum(X)`,
  an index `X[i+1]`, an assignment — and every hint shown has already been
  parsed and shape-checked by the compiler. In English or Japanese
  (`--lang ja`).
- **Proofs in Lean.** `--emit-lean` writes the integer functions of a
  program as Lean 4 definitions, to prove things about them.
- **Reproducible builds.** The same source gives the same LLVM IR, byte for
  byte, checked on every push.

## Quick start

### Install

The Python package ships the compiler; clang (LLVM 15 or newer) must be on
the machine, since `rhoc` asks it to build the shared library.

```bash
pip install rho-lang                         # once a release is on PyPI
maturin build --release && pip install target/wheels/rho_lang-*.whl   # your own build
```

The compiler depends on no crate: its command line, errors, dataflow graph
and library loading are written in `src/`, so building it fetches nothing
but Rust's standard library. To work on the compiler itself (Rust 1.88+
and clang):

```bash
git clone https://github.com/Shogo256/Rho_Lang.git && cd Rho_Lang
cargo build --release && cargo test
```

### Show `.rho` files with ρ's icon

```bash
sh editors/linux/install.sh            # GNOME Files, Dolphin and other freedesktop file managers
```

### Compile and run

```bash
rhoc examples/matrix_add.rho                       # writes libkernel.so
printf '1 2 3 4\n5 6 7 8\n' > in.txt
rhoc examples/matrix_add.rho --run INPUT=in.txt    # runs it: prints OUTPUT, one row per line
```

| Flag | Effect |
|---|---|
| `--run SPACE=FILE` | Run the kernel once with this input read from a file: raw doubles for `.bin`, whitespace-separated numbers otherwise. Repeat per input |
| `--write SPACE=FILE` | After `--run`, write a space to a file; intermediates may be named too |
| `--tau <v>` | Bind the threshold `𝜏` (default `0.0`) |
| `--max-iter <N>` | Cap every `⇒` at `N` sweeps; required by a program that iterates |
| `--f32` | Compute at single precision |
| `--threads <N>` | Split every sweep across `N` threads; `0` (default) is one per CPU. `RHO_THREADS` overrides at run time |
| `--portable` | Build for any x86-64 rather than this machine |
| `--target <TRIPLE>`, `--sysroot <PATH>` | Build for another machine, e.g. `aarch64-linux-gnu`: clang is given the triple, and the sysroot when one is named, and never `-march=native`. `x86_64` and `aarch64` are supported; 32-bit ARM is refused. A kernel for a machine other than this one is a static library alone, so `--emit-static` is required, no `.so` is written, and `--run` is refused |
| `--vector-bytes <16\|32\|64>` | Bytes per vector step in place of the target's own, 32 on x86-64 and 16 on aarch64. The cells are the same at every width |
| `--bind NAME=0x…` | Point a space at an address the caller owns |
| `--emit-lean <FILE.lean>`, `--lean-namespace <NAME>`, `--lean-program-only` | Write the source's functions as Lean 4 definitions over the integers, for proofs about them, and stop: sums, products, `⌊` of a quotient by a whole constant, `ind`, `abs`, calls; a function outside that subset is named in a comment and left out, and a program block of such flows becomes `kernel`, one cell of OUTPUT from the same cell of each input (alone with `--lean-program-only`). A source of definitions alone is accepted |
| `--emit-jax <FILE.py>` | Also write the program as a JAX module (`rho`, `rho_jit`) |
| `--emit-static <LIB.a>`, `--symbol-prefix <P>` | Also write the kernel as a static library whose symbols are `P_exec_spaces`, `P_metadata`, ... in place of `rho_kernel_*`, so that several kernels link into one program |
| `--emit-sv <DIR>` | Also write the program as a SystemVerilog pipeline with a Verilator harness |
| `--fixed <W.F>` | Make the circuit's cells fixed point, e.g. `32.16` |
| `--fuse` | With `--emit-sv`, compute each intermediate that one flow reads cell for cell inside that flow's stage, as the kernel does, and a part a stage reads twice once: fewer stages, registers and replay memories, and a longer path through a stage, so a slower clock |
| `--constant-time`, `--public NAME,…` | Refuse the program unless its cells may be secrets: no division or residue by a non-constant, no `sqrt` `exp` `log` `sin` `cos` or fractional power, no `⇒`, and `⌷` only at positions made of `⍳`, constants and the `--public` spaces |
| `--explain` | Say what each flow became: the width of a vector step and the machine it was built for, the sweeps a call runs, vector or one cell at a time and why, the folds computed first, what fused into what, a `⇒`'s rounds; with `--emit-sv`, the circuit's stages, products and memories |
| `--dump-llvm`, `--dump-dag`, `--no-simd` | Print the IR, print the dataflow, emit scalar loops only |
| `--lang <en\|ja>` | The language of the hints under a refusal (`RHO_LANG` too; default English) |

### When a line is refused

A refusal names its line and, when the line looks like another notation's
way of writing it — a fold after its operand, APL's `+/`, NumPy's
`np.sum(X)`, an index `X[i+1]`, `S = expr`, a parenthesis left open, a
misspelt name, a space one axis short — says how ρ writes it:

```
3 |     X ◇+1 → =
  |     ^
  = hint: a fold or a scan comes before what it walks: `◇+1 X`, not `X ◇+1`
  = try (3): (◇+1 X) → =
```

Every `try` line has been parsed and shape-checked with the rest of the
program before it is printed, and when two readings both pass, both are
shown. The differential test rewrites the programs it generates in those
habits and holds every hint to giving back a program that computes the
same cells, bit for bit. `--lang ja` prints the hints in Japanese.

### From Python

Write the flows once, without declarations; each shape you call with is
compiled once and cached (`~/.cache/rho-lang`, or `RHO_CACHE_DIR`).

```python
from rho import Kernel

blur = Kernel("((▷0INPUT + ▽0INPUT + ▷1INPUT + ▽1INPUT + INPUT) / 5.0) → =")
out = blur(INPUT=image)                       # nested lists or numpy arrays
mix = Kernel("((A × W) + (B × (1.0 - W))) → =")
out = mix(A=a, B=b, W=w)                      # every named argument is a space

relax = Kernel("INPUT → X\n((INPUT / 4.0) + ((▷X + ▽X) / 4.0)) ⇒ X\nX → =", tau=1e-12, max_iter=200)
x = relax(INPUT=b); relax.sweeps(), relax.converged()
```

Against a compiled `.so` by hand, `rho.RhoEngine` wraps the C ABI and checks
buffer lengths:

```python
from rho import RhoEngine
engine = RhoEngine()
engine.compile_rho_file("examples/matmul.rho")
engine.spaces()      # [('A', [2,3,1], 'input'), ('B', [1,3,4], 'input'), ('OUTPUT', [2,4], 'output')]
engine.execute_spaces({"A": a, "B": b, "OUTPUT": c})
```

## The language, by example

```rho
{
    /* a softmax */
    INPUT:◯ □ 1024
    exp INPUT → E
    (E / (□0 (◇+ E))) → =
}
```

```rho
{
    /* a matrix product: APL's +.× — any fold over any operation is an inner product */
    A:◯ □ 2 3 1
    B:◯ □ 1 3 4
    ◇+1 (A × B) → =
}
```

```rho
{
    /* the 32 largest of a million, and their positions */
    INPUT:◯ □ 1048576
    (⍒INPUT) → BY
    (BY ⌷ INPUT) → SORTED
    (32 ↑ SORTED) → TOP
    (32 ↑ BY) → WHERE
    TOP → =
}
```

```rho
{
    /* an exponentially weighted mean and variance, and a flag where a sample
       is four deviations out: a state carried from sample to sample */
    XS:◯ □ 4096 1
    M0:◯ □ 1
    V0:◯ □ 1
    M0 → MEAN
    V0 → VAR
    ⍀0 XS → X {
        (X - MEAN) → D
        (ind ((D × D) > (16.0 × VAR))) → FLAG
        (MEAN + (0.05 × D)) → MEAN
        (0.95 × (VAR + (0.05 × (D × D)))) → VAR
    }
    FLAG → =
}
```

MEAN and VAR were written before the walk, so each sample reads what the one
before left in them, and the caller reads the last; D and FLAG are each
sample's own, and since FLAG is read after the walk it is kept for every
sample, `[4096, 1]` like XS. D is read nowhere after and ends with the walk.

```rho
step:{ U
    (▷U + ▽U) → S
    (S / 4.0) → =
}
{
    /* a function with a body of flows, run every round of the loop */
    INPUT:◯ □ 1024
    INPUT → X
    ((INPUT / 4.0) + (step X)) ⇒ X
    X → =
}
```

```rho
{
    INPUT:◯ □ 1024 1024
    (▷INPUT - INPUT) → △
    (▽INPUT - INPUT) → ▽
    ((△ - ▽) / (△ + ▽)) ^ 2 → OUTPUT
    ! (OUTPUT >= 0)
    OUTPUT > 𝜏 → =
}
```

`▷` and `▽` read the neighbours along the last axis (`▷0` steps between rows),
zero at the boundary. A comparison passes the left value through where it
holds and gives 0 elsewhere. `!` is checked at compile time by interval
arithmetic that models binary64 rounding; here it proves `OUTPUT >= 0` and
says the denominator ranges over `[-inf, +inf]`, which includes zero — that is
the formula, not a compiler fault.

The glyphs: shifts `▷ ▽`, folds `◇+ ◇× ◇> ◇<`, scans `◈`, lift `□`, fixed
point `⇒`, walk `⍀`, coordinates `⍳`, the greater, lesser and residue `⌈ ⌊
|`, rotate `⌽`, reshape `⍴`, transpose `⍉`, take and drop `↑ ↓`, index by
value `⌷`, grade `⍋ ⍒`, roll `?`, `exp log sqrt sin cos abs ind`, the
choice `◐ C A B` (the one glyph written as a call: it takes three), and
functions `name:{ params body }` called prefix or, for two, infix (`A mix
B`). Every glyph has an ASCII alias;
the wiki's Syntax Reference lists them all.

## C ABI

| Symbol | Signature | Purpose |
|---|---|---|
| `rho_kernel_exec_spaces` | `void (void **spaces)` | One pointer per space, in the order `rho_kernel_metadata()` lists them. Inputs must be given; a null intermediate is the kernel's own, and a null fused one is never stored |
| `rho_kernel_exec_with_args` | `void (const double *in, double *out)` | The two-pointer form; buffers hold `rho_kernel_element_count()` values |
| `rho_kernel_exec_bounded` | `void (const double *in, double *out, int64_t n)` | Same, clamped to `n` cells |
| `rho_kernel_metadata` | `const char * (void)` | JSON: every space's name, shape and role, the loop's cap and tolerance, and `reentrant`: whether two threads may call the kernel at once (true unless it keeps scratch between calls) |
| `rho_kernel_sweeps`, `rho_kernel_converged` | `int64_t (void)` | Sweeps the last call's `⇒` took, and whether every one settled (with calls at once, one of them) |
| `rho_kernel_element_count` | `int64_t (void)` | The larger of the input's and the output's cell counts |
| `rho_kernel_exec` | `void (void)` | Zero-copy: runs against the addresses bound with `&[0x…]` or `--bind` |
| `rho_kernel_zeroize` | `void (void)` | Overwrite the scratch kept between calls and the stack an entrypoint's frame used; call it from where the kernel was called, before letting secrets go |

## Numbers

Measured on an i7-8550U, best of 20, one thread, with a C harness calling
the kernel; the circuit numbers come from Yosys 0.67 and nextpnr 0.11.

| | |
|---|---|
| Three flows over a million cells | 1.4 ms (was 11.6 before fusion and kept scratch) |
| Jacobi through a `step` body, four rounds, a million cells | 11 ms (was 51) |
| A 321-tap FIR over 160 samples as a `⌷` window and a fold | 13 µs (was 95; a sliding dot product in plain Rust: 10–11) |
| Threads on cache-resident grids | 3–4x, bit-identical to one thread; a million cells is memory-bound |
| A grade of a million random doubles | 56 ms (was 70; `qsort` of the positions: 201) |
| A 16×16 stencil as a circuit, Q16.16 | 401 LUT4 at 75.8 MHz on an iCE40 HX8K |
| A 48-cell Jacobi loop as a circuit, Q16.16 | 642 LUT4, 3 block RAMs at 89 MHz on an ECP5 (104 MHz through the `step` body) |

Past the cache, a sweep runs at the memory bus's speed.

## What ρ claims — and how each claim is checked

1. **One meaning, three targets.** The compiled kernel gives the reference
   interpreter's bits, at f64 and f32, through both entrypoints, with every
   sweep split across threads. The circuit gives them too, in `real` and in
   fixed point. The JAX module gives them where XLA allows, and stays within
   one ulp at the scale of the space where XLA reorders a fold or uses its own
   `exp` — unless a later operation magnifies that ulp: a product fold under
   `sin` of a large argument, or under a residue, comes out further apart
   (the differential test's JAX leg found 2 such programs in 97 at seed 7). A NaN is the one cell held as a value rather than as bits: where
   the interpreter gives a NaN the kernel gives a NaN, and its sign, its
   payload and whether it is quiet are the machine's (x86-64 makes a negative
   one, aarch64 a positive one). *Checked by:* a differential test that compiles random programs on
   every push and compares them with the interpreter bit for bit; a circuit
   leg through Verilator; a JAX test with measured tolerances.

2. **Determinism.** The result does not depend on the number of threads, the
   grain or the run, nor — with `--portable` and the same C library, whose
   `exp`, `log`, `sin` and `cos` the kernel calls — on the machine. A kernel
   built for aarch64 gives the bits one built for x86-64 gives, those four
   functions and a NaN's sign and payload apart, and so does a vector step of
   any width. Nor does it depend on the floating-point control of the program
   the kernel is linked into: every entrypoint saves the caller's control,
   computes under round-to-nearest with subnormals kept and every exception
   masked, and puts the caller's back, so a program built with `-ffast-math`,
   one that changed the rounding, or one that traps on an invalid operation
   gets the same cells and its own control back. The register is written only
   when it is not already the default. The caller's exception flags stay
   raised; whether the kernel adds its own is not specified. The roll is
   a hash of the cell's value, so randomness is reproducible. The same source produces
   byte-identical IR. *Checked by:* the threads test (1, 4, 7 and all threads
   give the same bits), the determinism step in CI, the differential test's
   split sweeps, the vector-width test (16, 32 and 64 bytes), an aarch64
   kernel held to the interpreter under `qemu-aarch64` on every push, and the
   control test, which calls kernels on both machines under flush-to-zero,
   each rounding mode and trapping exceptions, over cells that include NaN
   and both infinities.

3. **No data-dependent control flow.** Every cell evaluates the same
   expression; there are no branches, so no instruction sequence depends on
   the values. What still can: the address a `⌷` reads (a memory access), the
   number of rounds a `⇒` takes, which cells a grade compares and moves (a
   sort), and the latency of division and square root on processors where it
   varies. A walk runs as many items as its shape says. A program that must
   hide its data keeps `⌷`'s positions and a grade's operand public, has no
   `⇒`, and divides only by constants. *Checked by:* the language itself,
   which has no branch to test, and `rhoc --constant-time`, which refuses a
   program that does any of these (`--public` names the tables a position may
   come from and the spaces a grade may order).
   `rho_kernel_zeroize` overwrites what a call leaves in memory.

4. **No out-of-bounds access.** Shapes are static, shifts pad zero, `⌷` reads
   zero past the end, and the metadata states every buffer's size — given
   buffers of those sizes, no read or write leaves them. *Checked
   by:* the shape checks at compile time and the differential test at run
   time.

5. **The `!` check does not lie about rounding.** Its intervals model
   round-to-nearest binary64 (or binary32 under `--f32`), so it refuses
   claims that hold only over the reals. It assumes no overflow, subnormals or
   NaN. *Checked by:* the differential test, which holds every claim to what
   the kernel produced (refutation, not proof).

6. **Termination.** A flow is a finite sweep, a walk a finite run of them;
   a `⇒` stops on the tolerance or the cap, and the kernel says which.
   *Checked by:* the cap is required at compile time.

7. **Performance is the memory bus.** On grids past the cache a sweep runs at
   the machine's bandwidth; a chain of flows is one sweep, a `⇒` round is one
   sweep, threads give 3–4x in cache. *Checked by:* the numbers above,
   measured with a C harness.

What it does not do yet is listed near the top, under *What it does not do yet*.

## Read on

- [Wiki](https://github.com/Shogo256/Rho_Lang/wiki) — getting started, the syntax reference, how it is verified
- [CHANGELOG.md](CHANGELOG.md)
- Bugs go to Issues, with the `.rho` that shows them

## License

AGPL-3.0, with an exception that leaves what `rhoc` generates — kernels,
JAX modules, circuits — under whatever terms you choose; see
[NOTICE](NOTICE). A commercial license is available for products and
services that cannot meet the AGPL; see [COMMERCIAL.md](COMMERCIAL.md).
Contributions are taken on the terms in [CONTRIBUTING.md](CONTRIBUTING.md).
Versions up to 1.1.0 remain under Apache 2.0.
