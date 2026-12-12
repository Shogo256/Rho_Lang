# Changelog

## 1.7.1 — 2026-12-12

The residue in fixed point. `A | B` was computed as written,
B - A × ⌊B ÷ A⌋, with the quotient truncated toward zero at F bits; when
the quotient was negative and its fraction below 2^-F, the truncation lost
the fraction the floor needed, and the residue came out negative:
`65536 | -196615` gave -7 at `--fixed 34.0` instead of 65529. The
reference interpreter used the same formula, so the circuit agreed with it
and the random programs did not show it; found by BPU. Both now take the
residue of the raw integers, which is exact because the two values carry
the same 2^F: the remainder toward zero, moved by A when its sign is not
A's. In the circuit that is one divider and no
multiplier. Floating point is unchanged. The test holds the reference and
the circuit to answers written out by hand.

Every kernel is reentrant. A kernel that keeps scratch between calls (a
large intermediate, as a box filter's) said `"reentrant": false`, and two
threads calling it at once overwrote each other's values without a word.
The kept scratch is now lent to one call at a time: an entrypoint takes it
when it starts and gives it back when it returns, and a call that overlaps
it gets scratch of its own, wiped and freed when it ends. A call alone pays
one atomic exchange. Eight threads through two entrypoints get what a call
alone gets.

The interpreter sorts a grade's line once. Every cell of a line asked for
the order, and the line was sorted again for each of them, n² log n a
line: a grade of 262144 cells did not finish. The order is now kept for
the length of one flow; the same grade takes under a second.

Hints leave comments alone. A refusal after parsing (a reshape of a
computed value) let any change that still parsed pass as a fix, and a
comment's prose — `[LO, HI)`, `exp(t)` — was offered as one under the real
reason. A change that leaves the code as it was is no longer a hint.

## 1.7.0 — 2026-12-10

A space read under two lifts at once in the circuit. `(□1 X) - (□0 X)`,
the table of every pair, was refused by `--emit-sv`: a read by place was
looked up by the space's name, so a space had one lift in a stage. It is now
looked up by the name and its lifts together: the replay captures the space
once and reads its memory at one place a cell for each lift, two read ports
for the pair, which a block RAM has; the same under a lift of a computed
value, `□1 (X × 2.0)` against `□0 X`. Pair tables, counts of
comparisons (a rank as `◇+1 (ind ((□1 X) > (□0 X)))`) and kernels built on
the differences are held to the interpreter bit for bit, in `real` and in
fixed point.

## 1.6.0 — 2026-12-10

A choice. `◐ C A B` (ASCII `<?> C A B`) is A's cell where C holds and B's
where it does not, the chosen value passed through untouched, so an infinity
or a NaN on the side not taken goes nowhere; `(C × A) + ((1 - C) × B)`
turned it into a NaN. C is read as `ind` reads it: a comparison written
there is its truth, any other value holds where it is not zero, a NaN
included. The three stretch against each other as two operands do. The
kernel makes it a `select`, lane by lane; the JAX module `jnp.where`; the
circuit a multiplexer; the `!` analysis takes the hull of the two.

Why a glyph, and why written as a call. A name would have taken one from
programs: a program's own `pick` would have been refused, or, had the
program's definition been allowed to win, a `pick` of three parameters would
have been called where the choice was meant, with no error and a different
result. A glyph is no name, so nothing a program defined changes meaning.
The other words of the language (`exp log sqrt sin cos abs ind`) are each a
function of one number; a choice is an operation on the program's
structure, as the glyphs are. `◐` is from the geometric shapes ρ's glyphs
come from, and is no primitive of Dyalog APL or BQN (checked against BQN's
primitive table and keymap and Dyalog's language-bar symbol table; the body
of Dyalog's Glyphs page was not read). The other free shapes of the block
are squares or triangles that read as ρ's own `□ △ ▷ ▽`, or circles no
further from BQN's `◶`. The operators of ρ take two values and a choice
takes three, so `◐` is written as a call is — its arguments after it, names,
numbers or bracketed expressions — and binds as a prefix call does. It is
the first glyph written that way, and a decision: an operation that takes
more than two values is a glyph in the call's form, not a new kind of
syntax. `<?>` meant nothing before, since `?` is a prefix roll and no `>`
can follow it.

`⌷` was considered and does not serve. With no catenation the two values
have to be laid side by side by hand, and keeping -0 then takes two changes
of sign; it does not stretch; it is a gather, a read the data places, where
a choice is a select; and `--constant-time` refuses a `⌷` at positions
computed from a secret, which a select is not.

examples/cusum.rho chooses with `◐`, and its test now also starts from a
state that is not zero and hands a block's state on to the next, which
caught a version of the example whose first sample did not reset the state.
The differential test makes a choice in about one program in three, one
side a quotient or a log as often as not.

Walks and grades in the circuit. A grade is a stage of its own: its replay
captures the space, ranks each line one comparison a clock (`extent` clocks
a cell; stable, NaN last, read from the bits, since Verilator folds
`x != x` to false), and streams the positions out. A walk is a loop of one
round per item: the item, the carried spaces and what the body reads from
outside stream through the body's stages, what the body leaves in a carried
space is written into its other buffer and a kept space's cells into its
history at the item's place, and after the last item both stream out.
examples/cusum.rho runs as a circuit, held to the interpreter bit for bit.
A grade inside a `⌷`'s positions is now made a stage like any other; before,
it was left in the expression and the circuit's emitter panicked.

A faster grade. The runtime's radix sort moves each key with its position,
eleven bits at a time, with every digit's counts from one read of the line:
a million random doubles grade in 56 ms on an i7-8550U, from 70 (`qsort` of
the positions: 201).

The CI's actions run on Node 24: checkout v7, upload-artifact v7,
download-artifact v8.

## 1.5.0 — 2026-12-09

A state carried along an axis. `⍀0 XS → X { flows }` runs the flows once for
each item of XS, in order: what `◈` does for `+ × ⌈ ⌊`, for any flows — a
state machine, a decay that stops while an alarm is up, a sum capped from
both sides. A space the body writes that was there before the walk is
carried from item to item and holds the last item's value after it; a space
the body writes first is the item's own, and where the program reads it
after the walk it holds every item's value, laid along the walked axis. The
body may shift, fold, grade and call functions; it may not end the program,
iterate, or change a carried space's shape, and it may not read an item's
own space before the item writes it. The kernel runs the items one after
another on the calling thread, every buffer made before the loop; the JAX
module makes the walk a `lax.scan`; the circuit refuses it with the line.
examples/cusum.rho is BPU's change detector — an EWMA baseline that learns
only from what it calls normal, two capped one-sided sums, an alarm with
hysteresis — and a test holds it to the same detector in Rust, alarm for
alarm and bit for bit. `--explain` says how many sweeps an item takes.

Order. `⍋X` and `⍒X` grade each line of a space along an axis: the positions
that put it in rising or falling order, stably, -0 equal to +0 and a NaN
after every number whichever way. With `⌷` a grade sorts a line, and with
`↑` it keeps its K largest. The kernel's runtime merge-sorts a short line
and radix-sorts a long one by a key whose order is the grade's; both are
held to the interpreter over ties, NaNs and both zeros. `--constant-time`
refuses a grade of a space that is not public; the circuit refuses a grade.
ASCII: `<|` `>|` for `⍋` `⍒`, `\.` for `⍀`.

A miscompiled shift. A shift of a space larger than every input and the
output — a comparison stretched to `[4, 6]` from `[4, 1]` and `[1, 6]`, an
outer product — read zero past the first `element_count()` cells, since the
test for a read past the end measured against the kernel's element count
rather than the space's own length: `◇+0 (GE - ▽1 GE)` gave the sum of GE
alone. The interpreter was right. Found by BPU, whose zscreen worked round
it; a bounded call now fills such a space whole as well. The differential
test builds a space larger than the grid in one rank-2 program in four and
reads it shifted along either axis, and with the fix taken out it finds the
fault within 150 programs; it also walks INPUT in one program in four, and
grades in its expressions.

Two faults of the circuit, there since 1.3, that the changed programs of
the differential test brought out. A `⇒` whose starting grid was made of
two folds — captured and replayed, so late to the loop — and whose round
read a turn of a space from outside the loop never finished a round: that
turn's replay began streaming before the loop had its grid, and in the
clock the first round's start cleared the stage behind it the loop counted
one cell too many. A replay inside a loop now waits for a round to have
begun. And Verilator gathers the constants of a sum of reals to the front,
even with its optimiser off, so `(a + 49) + b` was simulated as
`49 + (a + b)` and rounded otherwise; a literal in a `real` circuit now
reaches the arithmetic through a function Verilator does not inline. A
fixed-point circuit was not affected by the second: its sums are of
integers.

## 1.3.1 — 2026-12-04

A kernel no longer computes under its caller's floating-point control. Linked
into a program built with `-ffast-math`, a kernel had its subnormals flushed
to zero, on x86-64 and on aarch64 alike; under another rounding mode it gave
other bits; and where the caller trapped on an invalid operation it died
making a NaN. Every entrypoint now saves the control register (MXCSR, FPCR),
sets round-to-nearest with subnormals kept and every exception masked, runs,
and puts the caller's control back; the pool's threads are set the same. The
register is read first and written only when it is not already the default.
The caller's exception flags stay raised, and whether the kernel adds its own
is not specified.

The guarantee says what it always meant about NaN: every cell but a NaN is
held bit for bit, and a NaN is held as a NaN — its sign, its payload and
whether it is quiet are the machine's. Measured: a NaN made by arithmetic is
`fff8…` on x86-64 and `7ff8…` on aarch64.

A new test calls kernels for this machine and for aarch64 under
flush-to-zero, each rounding mode and trapping exceptions, over cells that
include NaN and both infinities and through `⌈` and `⌊`, and checks that the
caller's control comes back.

## 1.3.0 — 2026-12-04

Fixes found while writing a handbook of the compiler. The kernel: a bounded
call wrote past a smaller intermediate — a fold's result — because its sweep
was clamped to the call's limit alone, and a fold or gather over a short
input read past the caller's buffer; a short input is now copied into a
zeroed buffer of element_count() cells. A whole power named its result with
a sum with +0, so -0 ^ 1 was +0 and 1 / it +inf. Kept scratch is sized by
the real width, its first allocation is one exchange, and running out of
memory stops with a reason. The parser: `! (Y + 1) > (X)` lost its
brackets, `1e-3` split at its sign, a glyph refused inside an expression
had line 0 and no hint, `for2` was refused as `for`, columns counted bytes,
`X → A B` made a space "A B", a shape mismatch always named INPUT, and the
syntax reference's `NAME:matrix shape dims` was not read at all. `rhoc`
refuses --fixed, --fuse, --public and --symbol-prefix without the flag they
need, where they were ignored. The `!` analysis rounds a whole power once
per multiplication, a library power twice, and a literal to the working
width. The JAX module's max and min folds and scans, and a round's largest
move, skip a NaN as the interpreter does. The output and start-value hints
see more cases, `--dump-dag` tells a shared node from a loop, and difftest
fails when it compared nothing.

Kernels for aarch64. `--target <triple>` and `--sysroot <path>` build for
another machine: clang is given the triple and never `-march=native`, a
kernel for a machine other than this one is written by `--emit-static` alone,
with no `.so`, and `--run` is refused with the reason. x86_64 and aarch64 are
supported, and 32-bit ARM is refused, since its NEON flushes subnormals to
zero. A vector step is the target's own width — 32 bytes on x86-64, 16 on
aarch64, where it was 32 everywhere and clang split each step in two — or
`--vector-bytes 16|32|64`, and `--explain` says which. The cells are the same
at every width, at f64 and f32, which a test holds; another builds a kernel
for aarch64, links it into a C program and holds it to the interpreter bit
for bit under `qemu-aarch64`, skipped where qemu or the cross toolchain is
missing. `exp`, `log`, `sin` and `cos` are the target C library's and are
measured, not held: with glibc 2.43 on both sides, 0 of 65 cells differed at
f64 and at f32.

## 1.2.0 — 2026-11-09

ρ is now offered under the AGPL-3.0 or a commercial license, in place of
Apache 2.0. An output exception (in NOTICE) leaves the kernels, JAX modules
and circuits that `rhoc` generates under whatever terms their author
chooses. COMMERCIAL.md says who needs the commercial license and what it
can include; CONTRIBUTING.md asks contributors for the right to license
their work both ways. 1.1.0 and earlier stay under Apache 2.0.

A tag `vX.Y.Z` now runs CI and attaches the Linux and Windows wheels to the
GitHub release; the PyPI job is gone, since ρ is not published there.

## 1.1.0 — 2026-11-03

What changed since 1.0, in one paragraph: a refused line now says how ρ
writes it (in English or Japanese), and every habit the hints cover is a
leg of the differential test; lines that were dropped without a word are
refused; the kernel folds several lines at once and reads an affine `⌷`
without a gather (a 321-tap FIR 95 → 13 µs); single precision runs eight
lanes; `rhoc` gains `--emit-static`, `--emit-lean`, `--explain`,
`--constant-time` and `--fuse`; the build depends on no crate; and the
JAX module and the circuit were brought into line with the interpreter
wherever the differential test found them apart (NaN in folds, constant
division, `ind`, Verilator 5.02x). The details follow.

- **A refusal says how ρ writes the line.** Under the caret, a hint for a
  line written the way another notation writes it: a fold or a scan after
  its operand, APL's `+/` `+\` `∘.×`, NumPy's or Python's `np.sum(X)`
  `exp(X)` `max(A, B)` `X.T` `reduce(+, X)` `Σ X`, an index `X[i+1]`, an
  assignment `S = expr` or `S ← expr`, `**`, `mod`, a parenthesis left open
  or one too many, a misspelt name (a space, a built-in or a function), a
  space one axis short (`□k`, with the axis), a `⇒` into a space with no
  starting value, no output, a shift of an expression, a declaration out
  of order. Each proposed line is applied and the program parsed and
  shape-checked before it is shown; a line can carry two habits at once;
  when two readings pass, both are shown. A loop keyword gets a word on
  how ρ says it instead. `--lang ja` or `RHO_LANG=ja` prints the hints in
  Japanese; the text of every hint is one table, `rho_lang::hint`.
- **The habits are a leg of the differential test.** Every generated
  program is rewritten line by line in those habits
  (`rho_lang::hint::mutations`), and each rewrite the compiler refuses must
  get a hint whose change gives back a program computing the same cells,
  bit for bit; a test does the same over the examples. A habit added to
  the rewrites is a habit the hints are held to.
- **A line that is not a statement is refused.** It was dropped without a
  word, so `S = expr`, `X:◯ 8` or `a → b → c` passed as though they meant
  something and failed lines later, if at all. A declaration's shape is
  now read strictly too: `◯ □` in that order, then whole numbers of at
  least one (a dimension that did not parse used to vanish), and a bound
  space's address must be hexadecimal. Every `.rho` file of the projects
  that use ρ compiles as before.

Found by a program outside ρ (an echo canceller's learning step) whose
results differed from the same arithmetic in Rust: `(W + (STEP × (□0 G)))`,
STEP a fold's one cell of shape [1] and `□0 G` of shape [1, 2048]. The
compiled kernel multiplied the first weight only and read zero past the
cell; the reference interpreter refuses the program (the ranks differ);
the JAX module stretched it, as numpy does. Three targets, three answers,
and nothing of ρ's own noticed:

- **The shape check knows the intermediates.** It ran over the flows with
  only the declared spaces' shapes, so an operand that was an intermediate
  had no shape and every pairing with it passed. The flows are now checked
  in the order they run, each target taking the shape its flow produces
  before the next is checked: a mismatch of ranks with an intermediate is
  an error with its line, as with a declared space. Lift the one cell
  (`□0 STEP`) and it stretches.
- **A flow of literals alone is refused**, and a fold or a scan of them:
  "an expression with no space in it has no shape", as the interpreter
  says when it runs one. The kernel used to compile `3.0 → T` and give T
  a shape of its own choosing.
- **The differential test counts a program the interpreter refuses as a
  finding**, where it used to skip it: the checks let it through, so a
  target would have compiled it. Against the compiler before these fixes
  it finds 71 in 300 rounds (10 of them ranks that differ, 61 literals).
  It now writes stretching through a lift (`□a X`, a space an axis short),
  and one time in four leaves the lift out, which every target must refuse
  alike. And with `DIFFTEST_JAX` it runs each program compared as the JAX
  module too, held to the interpreter within 2^10 units in the last place
  of the largest cell: XLA's numpy rules are a reading of the program of
  their own, which is how this one showed.

Six programs among ρ's own tests had shapes that did not agree, all in
tests of something else (parsing, the order of loads, kept scratch); they
now agree, and the tests check what they did.

The JAX leg's first run (seed 20260909, 120 rounds) held 85 programs to the
interpreter and found 3 that differ, of two kinds left for after this:

- **XLA divides by a constant as a multiplication by its reciprocal**: -2.5 /
  -6.0 is 0x1.aaaaaaaaaaaaap-2 under JAX, 0x1.aaaaaaaaaaaabp-2 divided. One
  ulp, which a roll (`?` hashes the bits) turns into another number, and a
  division by a cosine near zero into 4e-13 of the result.
- **A NaN in a min or max fold or scan**: the interpreter's step keeps the
  cell it has when the comparison fails, so a NaN is passed over; XLA's
  `cummin` and `cummax` carry it on. One program came out inf in the
  interpreter and NaN in JAX.

Found while timing a 321-tap FIR written as a window read by `⌷`
(`◇+1 (((⍳0N + ⍳1H) ⌷ X) × H)` over 160 samples), which took 95 µs where a
sliding dot product in plain Rust took 11:

- **A fold walks several lines at once.** The lines of a fold are
  independent, and one line's chain of additions was what bounded its
  speed. The kernel now folds W lines together (four at f64, eight at
  f32), each with its own accumulator, in the same step order per line —
  so the bits are unchanged — with W chains in flight instead of one.
  Scans too; lines past the last whole group are walked one at a time.
- **A `⌷` at a whole-number combination of coordinates is a plain read.**
  `⍳0N + ⍳1H`, `2 × ⍳0X - 1`: the position is an integer the interpreter
  computes exactly in f64 and floors to itself, so it is computed in
  integers, and its range is known from the axes' extents, so when it
  cannot leave the space the read carries no bounds test and no select.
  When it can, the test is an integer compare. A position the data
  decides (`I ⌷ X`) is still a gather.
- **A fold's line knows its coordinates.** Inside the fold's innermost
  loop every read used to divide the cell's index back into coordinates
  (a `udiv` and `urem` per axis per read); the loops that reach the cell
  now hand its coordinates down, and the outermost coordinate of each run
  carries no remainder, which is what lets the lanes' reads be seen as
  consecutive.

The FIR: 95 → 13 µs (the plain-Rust sliding dot product: 10–11). The
differential test generates the scaled and moved positions as well.

- **No dependencies.** `rhoc` and the library are built from this
  repository and Rust's standard library alone: the command line is read
  by hand in place of clap (the same flags, `--flag VALUE` and
  `--flag=VALUE`, `--help`, `--version`), errors are plain `Box<dyn Error>`
  and a hand-written `Display` in place of anyhow and thiserror, the audit
  DAG is a small graph of its own in place of petgraph (its trace in the
  same order), kernels are loaded with dlopen (`rho_lang::dl`) in place of
  libloading, and nom, declared but unused, is gone. Every kernel source
  of Basis compiles to the same bytes as before.

Found while writing the arithmetic of ML-KEM in ρ (the Rhodium project):
seven NTT layers, a matrix-vector product mod q, and the tools that work
needs.

- **The analysis no longer expands a deep chain whole.** A definition whose
  expansion passes 2^14 nodes is read as a free value named for it and the
  cell; seven NTT layers had run `rhoc` out of memory.
- **A row stretched over rows keeps the vector path.** A stretched read
  whose shared innermost axes span a multiple of the vector width now gets
  vector loads, the body aligned to the width; such flows had run one cell
  at a time (an NTT layer's arithmetic: 9.3 → 2.4 us).
- **A fold is not copied into a reader that names it twice.** Each copy had
  run the fold again as a pass of its own (a matrix-vector product: 4.7 ms
  → 82 us, 60 s → 3 s to compile).
- **`ind` of a comparison is its truth in the circuit and in JAX**, as it
  was in the interpreter and the kernel; both had read the comparison's
  mask, which is 0 where it passed a zero. A formal proof of an ML-KEM
  butterfly found it; the integer mode of the differential test now makes
  such comparisons often.
- **`rho_kernel_zeroize`** overwrites the scratch kept between calls and the
  stack an entrypoint's frame used.
- **`rhoc --constant-time`** (with `--public` for tables) refuses division
  and residue by a non-constant, `sqrt` `exp` `log` `sin` `cos` and
  fractional powers, `⇒`, and `⌷` at positions not made of `⍳`, constants
  and public spaces.
- **`DIFFTEST_MODQ=1`**: random integer programs mod q, the kernel against
  the interpreter, 32-bit fixed point against binary64, the constant-time
  rules, and with `DIFFTEST_SV=1` the circuit at `--fixed 32.0`.
- A fixed-point circuit's header says its cells are fixed point.
- **`rhoc --explain`** prints what each flow became: the sweeps a call runs,
  vector or one cell at a time and why, the folds computed as passes of their
  own, which intermediates fused into which sweep, what a `⇒` runs every
  round, and what `rho_kernel_zeroize` overwrites; with `--emit-sv`, the
  circuit's stages, its products (of two variables, by a constant, by one
  bit) and its replay memories. Nothing it prints changes the code.
- **A part's loads come in slot order.** The pointers an outlined sweep loads
  at its entry followed the addresses of the fold nodes they came from, so a
  build that allocated differently could emit other IR for the same source.
- **`--explain` counts a part a circuit's text repeats once.** A gather
  writes its place three times and Yosys merges the copies (a gather at
  `X × 3` maps to two DSP blocks, one product); a matrix-vector product's
  circuit had been said to have 35 products by a constant, where it has 33.
- **`rhoc --emit-sv --fuse`** fuses the circuit as the kernel is fused:
  each intermediate that one flow reads cell for cell is computed inside
  that flow's stage, and a part the stage reads more than once is computed
  once, into a local. Seven NTT layers over three polynomials go from 63
  stages and 21 replay memories to 14 and 14; on an ECP5, from 17,211 LUT4,
  9,815 registers and 98 block RAMs to 14,242, 3,795 and 49, the 112 DSP
  blocks unchanged. The clock falls from 21.9 to 7.3 MHz, a stage now
  computing a whole layer's arithmetic in one clock, so fusing is asked for
  until stages are pipelined. Without `--fuse` the circuit is the same,
  byte for byte.
- **The differential test runs the fused circuit too** (`DIFFTEST_SV=1`,
  in both modes), whenever fusing changes the circuit.
- **Two threads may call a kernel at once.** An entrypoint stored the
  spaces' pointers in a table of the library's own, from which its sweeps
  read them, and kept its parts' partial results and its record of passed
  spaces there too; two calls at once read each other's (eight threads on
  one iterating kernel: 988 of 1,600 calls wrong). The table and the rest
  are now on the call's stack and handed down; a sweep split across the
  pool takes the pool for itself until it is done. The metadata says
  `"reentrant"`, true unless the kernel keeps scratch between calls.
- **A fused space takes no memory unless passed.** Every entrypoint gave
  every intermediate a buffer, fused ones included, which are computed
  inside their reader and never stored: ML-KEM's matrix-vector product for
  k = 4 used 2.1 MB of stack, more than a thread is given by default, and
  uses 222 KB.
- **A single-precision kernel runs eight lanes to a vector step**, where
  it ran four, as a double-precision one does: a step is one 32-byte AVX
  register either way. Rhodium's ML-KEM NTT, written to stay exact in
  single precision, takes 17.0 us against 27.5 in double (same machine,
  same conditions). Double-precision kernels are compiled as before, byte
  for byte.
- **`rhoc --emit-lean FILE.lean`** writes a source's functions as Lean 4
  definitions over the integers, for proofs about them, and compiles
  nothing; a file of definitions alone is accepted. The subset is the
  arithmetic of whole numbers a kernel computes exactly: sums, products,
  `⌊` of a quotient by a positive whole constant (Lean's `/`), `ind` of a
  comparison, `abs`, the greater and the lesser, calls. A function outside
  it is named in a comment, with the reason, and left out. Rhodium's proofs
  are now of what this writes from its kernels' sources, not of a
  transcription by hand. A program block whose flows are all in the subset
  becomes `kernel` too: one cell of OUTPUT from the same cell of each space
  no flow writes, a lifted space read as it is; `--lean-program-only`
  writes it alone, below the namespace its functions are in.
- **A flow that reads the space it writes reads it as it was.** The
  interpreter, which is the meaning, computes a flow whole and then stores
  it. The kernel wrote the target as it swept it, so a flow that read its
  target at another cell (shifted, rotated, reversed, gathered, stretched)
  read cells already overwritten, differently on one thread and on several:
  `(▷Y + Y) → Y` gave another Y. Such a flow now reads a copy of its target
  taken before the sweep. So does a flow into OUTPUT that reads INPUT at
  another cell, when the two are one buffer at run time (the two-pointer
  form with a null output, an unbound OUTPUT beside a bound INPUT): the
  pointers are compared and the copy taken only then. A flow that reads its
  target only at the cell it writes, and every other, is compiled as before,
  byte for byte. difftest now writes an intermediate again from itself, one
  in four; on the old compiler its first seed found four disagreements in
  fifteen programs.
- **A gather runs a vector at a time.** A flow with `⌷` in it ran one cell
  at a time, the whole flow, though only the read is out of order. Its
  positions are now computed four lanes at once like anything else, each
  lane loads its own cell, and the rest of the flow stays vector: Rhodium's
  NTT (seven of its fourteen sweeps gather a partner) went from 30 to 24 us,
  its inverse from 29.5 to 22. The positions are
  converted to 32-bit integers, which x86-64 does four at once without
  AVX-512.
- **`rhoc --emit-static LIB.a --symbol-prefix P`** writes the kernel as a
  static library, its entrypoints `P_exec_spaces`, `P_metadata`, ... and
  its runtime `P_rt_*`: every kernel exports the same names, so a program
  could load several only one shared library at a time, by dlopen. Rhodium's
  Rust crate links its 86 kernels this way.
- **A 64-bit fixed format can be used.** The circuit emitter took
  `--fixed 64.F`, but the fixed-point interpreter's `Fixed<64, F>` could not
  be instantiated: the ends of its range, computed in i64, overflowed. They
  are computed in i128. Rhodium's ML-DSA, whose products reach 2^46, is held
  to `Fixed<64, 0>` this way.
- **A roll with no fraction bits is 0** in the interpreter, as in the
  circuit: `?` in a format like `32.0` shifted its hash by 64, a panic in a
  debug build and the whole hash in a release one.

## 1.0.0 — 2026-09-14

The first release: the language, three things a program becomes, each held
to the reference interpreter, and the wiki that describes them.

- **Language.** Spaces and shapes, flows, zero-padded shifts along any axis,
  folds and scans, lifts and broadcasts (outer products, matrix products), the
  fixed point `⇒` with a sweep cap, the interval check `!`, coordinates `⍳`,
  the greater and lesser `⌈ ⌊`, the residue `|`, the turns `⌽ ⍴ ⍉ ↑ ↓`, the
  gather `⌷`, the roll `?`, floor and ceiling, and functions with expression
  or flow bodies (a body of flows inside `⇒` runs every round), called prefix
  or, for two arguments, between them.
- **Kernel.** LLVM to a shared library with a C ABI: two-pointer, bounded and
  every-space entrypoints, metadata, sweeps and convergence. Four-lane
  vectors with per-lane boundaries, sweeps split across a thread pool
  (bit-identical to one thread), intermediates fused into their one reader,
  scratch kept between calls, one sweep per `⇒` round.
- **Python.** `RhoEngine`, `Kernel` (compiled and cached per shape),
  `@rho.compile`; wheels built for Linux, macOS and Windows.
- **Command line.** `rhoc` compiles; `--run` and `--write` feed files in and
  out; `--emit-jax` writes a JAX module; `--emit-sv` a SystemVerilog
  pipeline, `--fixed W.F` in fixed point, which Yosys synthesises.
- **Checks.** A reference interpreter generic over the number type; a
  differential test that compiles random programs at f64 and f32, with every
  sweep split, and compares them bit for bit — and holds the interval check's
  claims to the runs; a circuit leg through Verilator; 158 tests.

Numbers are in the README and the wiki and were measured, not estimated.
