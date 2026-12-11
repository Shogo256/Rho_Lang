// SPDX-License-Identifier: AGPL-3.0-only
use rho_lang::codegen::LlvmCodeGen;
use rho_lang::error::HarmonyDisruption;
use rho_lang::parser::parse_rho_program;

#[test]
fn test_parse_teichmuller() {
    let source = r#"{
        &[0x7A4F]:INPUT:◯ □ 1024 1024 
        (▷INPUT - INPUT) → △
        (▽INPUT - INPUT) → ▽
        ((△ - ▽) / (△ + ▽)) ^ 2 → OUTPUT
        ! (OUTPUT >= 0)
        OUTPUT > 𝜏 → =
    }"#;

    let res = parse_rho_program(source);
    assert!(res.is_ok(), "Teichmuller script should parse successfully");

    let block = res.unwrap();
    assert_eq!(block.statements.len(), 6);
}

#[test]
fn test_glyph_disruption_err() {
    let source = r#"{
        for i in 0..10 { }
        OUTPUT → =
    }"#;

    let res = parse_rho_program(source);
    assert!(res.is_err());
    match res.err().unwrap() {
        HarmonyDisruption::GlyphErr { symbol, .. } => {
            assert_eq!(symbol, "for");
        }
        err => panic!("Unexpected error: {:?}", err),
    }
}

#[test]
fn test_space_disruption_err() {
    let source = r#"{
        UNDECLARED_SPACE → OUTPUT
        OUTPUT → =
    }"#;

    let res = parse_rho_program(source);
    assert!(res.is_err());
    match res.err().unwrap() {
        HarmonyDisruption::SpaceErr { space_name, line } => {
            assert_eq!(space_name, "UNDECLARED_SPACE");
            assert_eq!(line, 2, "the diagnostic should point at the offending flow");
        }
        err => panic!("Unexpected error: {:?}", err),
    }
}

#[test]
fn test_flow_disruption_err() {
    let source = r#"{
        INPUT:◯ □ 10 10
        INPUT → OUTPUT
    }"#;

    let res = parse_rho_program(source);
    assert!(res.is_err());
    match res.err().unwrap() {
        HarmonyDisruption::FlowErr { .. } => {}
        err => panic!("Unexpected error: {:?}", err),
    }
}

#[test]
fn test_parse_ascii_aliases() {
    let source = r#"{
        @[0x7A4F]:INPUT:◯ □ 1024 1024 
        (>>INPUT - INPUT) -> △
        (<<INPUT - INPUT) -> ▽
        ((△ - ▽) / (△ + ▽)) ^ 2 -> OUTPUT
        ! (OUTPUT >= 0)
        OUTPUT > 𝜏 -> =
    }"#;

    let res = parse_rho_program(source);
    assert!(res.is_ok(), "ASCII alias script should parse successfully");
}

#[test]
fn test_end_to_end_kernel_codegen() {
    let source = r#"{
        &[0x7A4F]:INPUT:◯ □ 4 4
        (INPUT + INPUT) → OUTPUT
        OUTPUT → =
    }"#;

    let block = parse_rho_program(source).unwrap();
    let mut codegen = LlvmCodeGen::new("test_kernel");
    let ir = codegen.generate_llvm_ir(&block).unwrap();

    assert!(ir.contains("define void @rho_kernel_exec()"));
    assert!(ir.contains("define void @rho_kernel_exec_with_args"));
    assert!(ir.contains("define ptr @rho_kernel_metadata()"));
    assert!(ir.contains("fadd double"));
    assert!(ir.contains("icmp eq ptr %in_ptr, null"));

    let so_result = codegen.compile_to_so(&ir, "target/test_kernel.so");
    assert!(so_result.is_ok(), "LLVM to Native .so compilation should succeed");
}

#[test]
fn test_generated_kernel_writes_output_values() {
    let source = r#"{
        &[0x7A4F]:INPUT:◯ □ 4 1
        (INPUT + 1.0) → OUTPUT
        OUTPUT → =
    }"#;

    let block = parse_rho_program(source).unwrap();
    let mut codegen = LlvmCodeGen::new("runtime_kernel");
    let ir = codegen.generate_llvm_ir(&block).unwrap();
    let so_path = "target/runtime_kernel.so";
    assert!(codegen.compile_to_so(&ir, so_path).is_ok());

    let lib = rho_lang::dl::Library::open(std::path::Path::new(so_path)).unwrap();
    let func: unsafe extern "C" fn(*const f64, *mut f64) = unsafe { lib.get("rho_kernel_exec_with_args").unwrap() };
    let input = [1.0, 2.0, 3.0, 4.0];
    let mut output = [0.0; 4];
    unsafe { func(input.as_ptr(), output.as_mut_ptr()) };

    assert_eq!(output, [2.0, 3.0, 4.0, 5.0]);
}

#[test]
fn test_dimension_disruption_for_shape_mismatch() {
    let source = r#"{
        INPUT:◯ □ 2 2
        TEMP:◯ □ 3 3
        INPUT → TEMP
        TEMP → =
    }"#;

    let res = parse_rho_program(source);
    assert!(res.is_err());
    if let Err(e) = res {
        assert!(matches!(e, HarmonyDisruption::DimensionErr { .. }));
    }
}

#[test]
fn test_codegen_uses_declared_shape_for_loop_bound() {
    let source = r#"{
        INPUT:◯ □ 8 1
        (INPUT + 1.0) → OUTPUT
        OUTPUT → =
    }"#;

    let block = parse_rho_program(source).unwrap();
    let mut codegen = LlvmCodeGen::new("dynamic_bound_kernel");
    let ir = codegen.generate_llvm_ir(&block).unwrap();

    // The primary space has shape [8, 1], so the sweep is 8 cells — taken from
    // the declaration rather than a fixed guess.
    assert_eq!(codegen.element_count(), 8);
    assert!(ir.contains("sweep 8 cells"), "{ir}");
}


// --------------------------------------------------------------------------
// Regression tests for the lowering rewrite.
// --------------------------------------------------------------------------

/// Compile a block and run it over `input`, returning the output buffer.
fn run_kernel(name: &str, source: &str, input: &[f64]) -> Vec<f64> {
    let block = parse_rho_program(source).unwrap();
    let mut codegen = LlvmCodeGen::new(name);
    let ir = codegen.generate_llvm_ir(&block).unwrap();
    let so_path = format!("target/{name}.so");
    assert!(codegen.compile_to_so(&ir, &so_path).is_ok(), "{name} should link");

    let lib = rho_lang::dl::Library::open(std::path::Path::new(&so_path)).unwrap();
    let func: unsafe extern "C" fn(*const f64, *mut f64) =
        unsafe { lib.get("rho_kernel_exec_with_args").unwrap() };
    // The buffers hold what the kernel says it needs, which covers an output
    // larger than the input.
    let count: unsafe extern "C" fn() -> i64 =
        unsafe { lib.get("rho_kernel_element_count").unwrap() };
    let needed = (unsafe { count() } as usize).max(input.len());
    let mut padded_input = input.to_vec();
    padded_input.resize(needed, 0.0);
    let mut output = vec![0.0; needed];
    unsafe { func(padded_input.as_ptr(), output.as_mut_ptr()) };
    output
}

#[test]
fn test_shift_right_reads_the_previous_cell() {
    // ▷ used to lower to `fmul x, 1.0`, i.e. the identity.
    let source = r#"{
        INPUT:◯ □ 8 1
        (▷INPUT) → OUTPUT
        OUTPUT → =
    }"#;
    let out = run_kernel("shift_right_kernel", source, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    assert_eq!(out, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
}

#[test]
fn test_shift_left_reads_the_next_cell() {
    let source = r#"{
        INPUT:◯ □ 8 1
        (▽INPUT) → OUTPUT
        OUTPUT → =
    }"#;
    let out = run_kernel("shift_left_kernel", source, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    assert_eq!(out, vec![2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 0.0]);
}

#[test]
fn test_each_flow_reads_its_own_source() {
    // Statements used to share one running scalar, so INPUT in the second flow
    // silently meant "whatever the first flow produced".
    let source = r#"{
        INPUT:◯ □ 4 1
        (INPUT + 10.0) → A
        (INPUT + 100.0) → OUTPUT
        OUTPUT → =
    }"#;
    let out = run_kernel("flow_isolation_kernel", source, &[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(out, vec![101.0, 102.0, 103.0, 104.0]);
}

#[test]
fn test_comparison_masks_instead_of_adding() {
    // >=, <= and == fell through to a catch-all that emitted fadd.
    let source = r#"{
        INPUT:◯ □ 4 1
        (INPUT >= 3.0) → OUTPUT
        OUTPUT → =
    }"#;
    let out = run_kernel("compare_kernel", source, &[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(out, vec![0.0, 0.0, 3.0, 4.0]);
}

#[test]
fn test_codegen_is_deterministic() {
    // Shapes lived in a HashMap, so allocation order — and which buffer became
    // OUTPUT — changed between runs of the same source.
    let source = r#"{
        &[0x7A4F]:INPUT:◯ □ 4 4
        (▷INPUT - INPUT) → △
        (▽INPUT - INPUT) → ▽
        ((△ - ▽) / (△ + ▽)) → OUTPUT
        OUTPUT → =
    }"#;
    let block = parse_rho_program(source).unwrap();

    let first = LlvmCodeGen::new("determinism").generate_llvm_ir(&block).unwrap();
    for _ in 0..8 {
        let again = LlvmCodeGen::new("determinism").generate_llvm_ir(&block).unwrap();
        assert_eq!(first, again, "identical source must produce identical IR");
    }
}

#[test]
fn test_shift_of_a_computed_value_is_rejected() {
    let source = r#"{
        INPUT:◯ □ 4 1
        (▷(INPUT + 1.0)) → OUTPUT
        OUTPUT → =
    }"#;
    let block = parse_rho_program(source).unwrap();
    let err = LlvmCodeGen::new("bad_shift").generate_llvm_ir(&block).unwrap_err();
    assert!(
        matches!(err, HarmonyDisruption::LoweringErr { .. }),
        "expected a lowering failure, got {err:?}"
    );
}

#[test]
fn test_temporaries_are_sized_for_the_whole_sweep() {
    // Flow targets used to default to a 4x4 shape regardless of the grid, so a
    // 1024-cell sweep wrote a long way past a 16-element allocation.
    let source = r#"{
        INPUT:◯ □ 1024 1
        (INPUT + 1.0) → SCRATCH
        (SCRATCH + 1.0) → OUTPUT
        OUTPUT → =
    }"#;
    let block = parse_rho_program(source).unwrap();
    let mut codegen = LlvmCodeGen::new("sizing");
    let ir = codegen.generate_llvm_ir(&block).unwrap();

    assert_eq!(codegen.element_count(), 1024);
    assert!(
        !ir.contains("alloca [16 x double]"),
        "temporary must cover the sweep, not a fixed guess:\n{ir}"
    );

    let input: Vec<f64> = (0..1024).map(|i| i as f64).collect();
    let out = run_kernel("sizing_kernel", source, &input);
    assert_eq!(out[0], 2.0);
    assert_eq!(out[1023], 1025.0);
}

#[test]
fn test_bounded_entrypoint_clamps_the_sweep() {
    let source = r#"{
        INPUT:◯ □ 8 1
        (INPUT + 1.0) → OUTPUT
        OUTPUT → =
    }"#;
    let block = parse_rho_program(source).unwrap();
    let mut codegen = LlvmCodeGen::new("bounded");
    let ir = codegen.generate_llvm_ir(&block).unwrap();
    let so_path = "target/bounded_kernel.so";
    assert!(codegen.compile_to_so(&ir, so_path).is_ok());

    let lib = rho_lang::dl::Library::open(std::path::Path::new(so_path)).unwrap();
    let func: unsafe extern "C" fn(*const f64, *mut f64, i64) =
        unsafe { lib.get("rho_kernel_exec_bounded").unwrap() };

    // The kernel declares 8 cells; the caller owns 4 and says so.
    let input = [1.0, 2.0, 3.0, 4.0];
    let mut output = [0.0; 4];
    unsafe { func(input.as_ptr(), output.as_mut_ptr(), 4) };
    assert_eq!(output, [2.0, 3.0, 4.0, 5.0]);
}

#[test]
fn test_metadata_reports_element_count_and_shapes() {
    let source = r#"{
        INPUT:◯ □ 4 4
        (INPUT + 1.0) → OUTPUT
        OUTPUT → =
    }"#;
    let block = parse_rho_program(source).unwrap();
    let mut codegen = LlvmCodeGen::new("metadata");
    let ir = codegen.generate_llvm_ir(&block).unwrap();

    assert_eq!(codegen.element_count(), 16);
    assert!(ir.contains("\\22elements\\22:16"), "metadata must carry the sweep length");
    assert!(ir.contains("define i64 @rho_kernel_element_count()"));
}

#[test]
fn test_shift_respects_row_boundaries_on_a_2d_grid() {
    // A 3x4 grid: a bare ▷ shifts within each row and zeroes the first column,
    // rather than wrapping into the tail of the previous row.
    let source = r#"{
        INPUT:◯ □ 3 4
        (▷INPUT) → OUTPUT
        OUTPUT → =
    }"#;
    let input: Vec<f64> = (1..=12).map(|i| i as f64).collect();
    let out = run_kernel("grid_row_shift", source, &input);
    assert_eq!(
        out,
        vec![0.0, 1.0, 2.0, 3.0, 0.0, 5.0, 6.0, 7.0, 0.0, 9.0, 10.0, 11.0]
    );
}

#[test]
fn test_explicit_axis_shifts_across_rows() {
    // ▷0 pins the shift to axis 0, so each cell reads the row above it.
    let source = r#"{
        INPUT:◯ □ 3 4
        (▷0INPUT) → OUTPUT
        OUTPUT → =
    }"#;
    let input: Vec<f64> = (1..=12).map(|i| i as f64).collect();
    let out = run_kernel("grid_col_shift", source, &input);
    assert_eq!(
        out,
        vec![0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    );
}

#[test]
fn test_negative_axis_shift_zeroes_the_far_edge() {
    let source = r#"{
        INPUT:◯ □ 3 4
        (▽0INPUT) → OUTPUT
        OUTPUT → =
    }"#;
    let input: Vec<f64> = (1..=12).map(|i| i as f64).collect();
    let out = run_kernel("grid_col_shift_neg", source, &input);
    assert_eq!(
        out,
        vec![5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 0.0, 0.0, 0.0, 0.0]
    );
}

#[test]
fn test_axis_out_of_range_is_rejected() {
    let source = r#"{
        INPUT:◯ □ 3 4
        (▷7INPUT) → OUTPUT
        OUTPUT → =
    }"#;
    let block = parse_rho_program(source).unwrap();
    let err = LlvmCodeGen::new("bad_axis").generate_llvm_ir(&block).unwrap_err();
    assert!(matches!(err, HarmonyDisruption::LoweringErr { .. }), "got {err:?}");
}



// --------------------------------------------------------------------------
// Constraint solver. These assertions hold for both backends: the interval
// analysis by default, Z3 under --features z3-solver.
// --------------------------------------------------------------------------

use rho_lang::solver::{ConstraintSolver, Verdict};

fn analyze(source: &str) -> rho_lang::solver::Report {
    let block = parse_rho_program(source).unwrap();
    ConstraintSolver::analyze(&block, 0.0)
}

#[test]
fn test_constraint_over_a_square_is_proved() {
    // The old solver accepted this without looking at it.
    let report = analyze(
        r#"{
        INPUT:◯ □ 4 1
        (INPUT ^ 2) → OUTPUT
        ! (OUTPUT >= 0)
        OUTPUT → =
    }"#,
    );
    assert_eq!(report.constraints.len(), 1);
    assert_eq!(
        report.constraints[0].verdict,
        Verdict::Proved,
        "backend {} left it open",
        report.backend
    );
}

#[test]
fn test_unsatisfiable_constraint_is_rejected() {
    let block = parse_rho_program(
        r#"{
        INPUT:◯ □ 4 1
        ((INPUT ^ 2) + 1.0) → OUTPUT
        ! (OUTPUT < 0)
        OUTPUT → =
    }"#,
    )
    .unwrap();
    let err = ConstraintSolver::verify(&block, 0.0).unwrap_err();
    assert!(matches!(err, HarmonyDisruption::LogicErr { .. }), "got {err:?}");
}

#[test]
fn test_constraint_reads_through_earlier_flows() {
    // OUTPUT is defined two flows back; the solver has to inline both to know
    // its sign.
    let report = analyze(
        r#"{
        INPUT:◯ □ 4 1
        (INPUT ^ 2) → A
        (A + 1.0) → OUTPUT
        ! (OUTPUT > 0)
        OUTPUT → =
    }"#,
    );
    assert_eq!(report.constraints[0].verdict, Verdict::Proved);
}

#[test]
fn test_certain_division_by_zero_is_rejected() {
    let block = parse_rho_program(
        r#"{
        INPUT:◯ □ 4 1
        (INPUT / 0.0) → OUTPUT
        OUTPUT → =
    }"#,
    )
    .unwrap();
    let err = ConstraintSolver::verify(&block, 0.0).unwrap_err();
    assert!(matches!(err, HarmonyDisruption::LogicErr { .. }), "got {err:?}");
}

#[test]
fn test_possible_division_by_zero_is_reported_once() {
    // This is why examples/teichmuller.rho returns infinities on smooth input:
    // the denominator is the discrete Laplacian and it can vanish.
    let report = analyze(
        r#"{
        INPUT:◯ □ 8 1
        (▷INPUT - INPUT) → △
        (▽INPUT - INPUT) → ▽
        ((△ - ▽) / (△ + ▽)) → OUTPUT
        OUTPUT → =
    }"#,
    );
    assert_eq!(
        report.divisions.len(),
        1,
        "one division in the source, one finding: {:?}",
        report.divisions
    );
    assert!(
        matches!(report.divisions[0].verdict, Verdict::Unproven(_)),
        "expected an open question, got {:?}",
        report.divisions[0].verdict
    );
}

#[test]
fn test_safe_denominator_is_proved() {
    let report = analyze(
        r#"{
        INPUT:◯ □ 4 1
        (INPUT / ((INPUT ^ 2) + 1.0)) → OUTPUT
        OUTPUT → =
    }"#,
    );
    assert_eq!(report.divisions.len(), 1);
    assert_eq!(
        report.divisions[0].verdict,
        Verdict::Proved,
        "x^2+1 is never zero; backend {} disagreed",
        report.backend
    );
}

// --------------------------------------------------------------------------
// Vector lowering. The scalar path is the reference: SIMD must agree with it
// bit for bit, since both compute the same IEEE operations in the same order.
// --------------------------------------------------------------------------

fn run_variant(name: &str, source: &str, input: &[f64], simd: bool) -> Vec<f64> {
    let block = parse_rho_program(source).unwrap();
    let mut codegen = LlvmCodeGen::new(name);
    if !simd {
        codegen = codegen.without_simd();
    }
    let ir = codegen.generate_llvm_ir(&block).unwrap();
    let so_path = format!("target/{name}.so");
    assert!(codegen.compile_to_so(&ir, &so_path).is_ok(), "{name} should link");

    let lib = rho_lang::dl::Library::open(std::path::Path::new(&so_path)).unwrap();
    let func: unsafe extern "C" fn(*const f64, *mut f64) =
        unsafe { lib.get("rho_kernel_exec_with_args").unwrap() };
    // The buffers hold what the kernel says it needs, which covers an output
    // larger than the input.
    let count: unsafe extern "C" fn() -> i64 =
        unsafe { lib.get("rho_kernel_element_count").unwrap() };
    let needed = (unsafe { count() } as usize).max(input.len());
    let mut padded_input = input.to_vec();
    padded_input.resize(needed, 0.0);
    let mut output = vec![0.0; needed];
    unsafe { func(padded_input.as_ptr(), output.as_mut_ptr()) };
    output
}

#[test]
fn test_vector_and_scalar_lowering_agree() {
    let programs = [
        ("v_shift", "(▷INPUT) → OUTPUT\n        OUTPUT → ="),
        ("v_neg", "(▽INPUT) → OUTPUT\n        OUTPUT → ="),
        ("v_axis0", "(▷0INPUT - INPUT) → OUTPUT\n        OUTPUT → ="),
        (
            "v_grad",
            "(▷INPUT - INPUT) → GX\n        (▽INPUT - INPUT) → GY\n        \
             ((GX × GX) + (GY × GY)) → OUTPUT\n        OUTPUT → =",
        ),
        (
            "v_mask",
            "(INPUT > 0.5) → A\n        ((A ^ 2) + 1.0) → OUTPUT\n        OUTPUT → =",
        ),
        (
            "v_pick",
            "(◐ (INPUT > 0.5) (1.0 / INPUT) (◐ INPUT (▷INPUT) (0.0 - INPUT))) → OUTPUT\n        OUTPUT → =",
        ),
    ];
    let shapes: [&[usize]; 4] = [&[8, 1], &[33, 1], &[5, 7], &[16, 16]];

    for (name, body) in programs {
        for (si, shape) in shapes.iter().enumerate() {
            let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            let n: usize = shape.iter().product();
            let source = format!(
                "{{\n        INPUT:◯ □ {}\n        {body}\n    }}",
                dims.join(" ")
            );

            // A ramp with a couple of awkward values mixed in.
            let input: Vec<f64> = (0..n)
                .map(|i| match i % 5 {
                    0 => i as f64 * 0.5 - 3.0,
                    1 => 0.0,
                    2 => -(i as f64),
                    3 => 1e-9,
                    _ => i as f64 * 1.25,
                })
                .collect();

            let scalar = run_variant(&format!("{name}_s{si}_scalar"), &source, &input, false);
            let vector = run_variant(&format!("{name}_s{si}_simd"), &source, &input, true);

            assert_eq!(
                scalar.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                vector.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{name} on shape {shape:?}: SIMD disagrees with the scalar reference"
            );
        }
    }
}

#[test]
fn test_vector_loop_is_actually_emitted() {
    // A grid with room for whole vector chunks must produce vector IR, not just
    // a scalar loop clang might or might not widen.
    let source = r#"{
        INPUT:◯ □ 64 64
        (▷INPUT - INPUT) → GX
        (GX × GX) → OUTPUT
        OUTPUT → =
    }"#;
    let block = parse_rho_program(source).unwrap();
    let ir = LlvmCodeGen::new("vector_shape")
        .generate_llvm_ir(&block)
        .unwrap();

    assert!(ir.contains("<4 x double>"), "expected vector types:\n{ir}");
    assert!(ir.contains("shufflevector"), "expected a lane-index splat");
    assert!(
        ir.contains("icmp eq <4 x i64>"),
        "boundary test should be per lane"
    );
}

#[test]
fn test_bounded_entrypoint_stays_scalar() {
    // The bounded call may sweep fewer cells than the grid declares, so a vector
    // window could read past what the caller owns. It is deliberately scalar.
    let source = r#"{
        INPUT:◯ □ 64 64
        (▽INPUT) → OUTPUT
        OUTPUT → =
    }"#;
    let block = parse_rho_program(source).unwrap();
    let ir = LlvmCodeGen::new("bounded_scalar")
        .generate_llvm_ir(&block)
        .unwrap();

    let bounded = ir
        .split("define internal void @rho_bounded_body")
        .nth(1)
        .expect("bounded entrypoint");
    let body = bounded.split("\n}").next().unwrap();
    assert!(
        !body.contains("<4 x double>"),
        "bounded entrypoint must not vectorise:\n{body}"
    );
}

#[test]
fn test_no_simd_flag_produces_only_scalar_loops() {
    let source = r#"{
        INPUT:◯ □ 64 64
        (INPUT + 1.0) → OUTPUT
        OUTPUT → =
    }"#;
    let block = parse_rho_program(source).unwrap();
    let ir = LlvmCodeGen::new("scalar_only")
        .without_simd()
        .generate_llvm_ir(&block)
        .unwrap();
    assert!(!ir.contains("<4 x double>"), "--no-simd must stay scalar:\n{ir}");
}

// --------------------------------------------------------------------------
// Solver soundness. The dangerous failure is a proof that is not true, so every
// obligation the solver calls Proved is also checked against the kernel running
// on real inputs. A violation found here must never come from a Proved verdict.
// --------------------------------------------------------------------------

/// Deterministic xorshift, so a failure is reproducible without a dependency.
struct Rng(u64);

impl Rng {
    fn next_f64(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        // Spread over a range wide enough to reach overflow and cancellation.
        let unit = (self.0 >> 11) as f64 / (1u64 << 53) as f64;
        (unit - 0.5) * 2.0e3
    }
}

/// Inputs worth trying beyond random ones: zeros, ramps, and awkward magnitudes.
fn sample_inputs(n: usize, rng: &mut Rng) -> Vec<Vec<f64>> {
    let mut sets = vec![
        vec![0.0; n],
        (0..n).map(|i| i as f64).collect(),
        (0..n).map(|i| -(i as f64)).collect(),
        (0..n)
            .map(|i| match i % 4 {
                0 => 1e-300,
                1 => 1e300,
                2 => -1e-300,
                _ => 0.0,
            })
            .collect(),
    ];
    for _ in 0..24 {
        sets.push((0..n).map(|_| rng.next_f64()).collect());
    }
    sets
}

#[test]
fn test_proved_constraints_survive_real_inputs() {
    // Each program constrains OUTPUT, so the equilibrium buffer is exactly what
    // the obligation talks about and can be checked cell by cell.
    // (name, program body, the property OUTPUT must satisfy)
    type ConstraintCase = (&'static str, &'static str, fn(f64) -> bool);
    let cases: [ConstraintCase; 6] = [
        (
            "sound_square",
            "(INPUT ^ 2) → OUTPUT\n        ! (OUTPUT >= 0)\n        OUTPUT → =",
            |v| v >= 0.0,
        ),
        (
            "sound_shifted_square",
            "(▷INPUT - INPUT) → D\n        (D ^ 2) → OUTPUT\n        \
             ! (OUTPUT >= 0)\n        OUTPUT → =",
            |v| v >= 0.0,
        ),
        (
            "sound_positive",
            "((INPUT × INPUT) + 1.0) → OUTPUT\n        ! (OUTPUT > 0)\n        OUTPUT → =",
            |v| v > 0.0,
        ),
        (
            "sound_chained",
            "(INPUT ^ 2) → A\n        (A + 1.0) → OUTPUT\n        \
             ! (OUTPUT > 0)\n        OUTPUT → =",
            |v| v > 0.0,
        ),
        (
            "sound_mask",
            "(INPUT > 0.0) → OUTPUT\n        ! (OUTPUT >= 0)\n        OUTPUT → =",
            |v| v >= 0.0,
        ),
        (
            "sound_open",
            // Deliberately not provable: the solver must not claim otherwise.
            "(▷INPUT - INPUT) → OUTPUT\n        ! (OUTPUT >= 0)\n        OUTPUT → =",
            |v| v >= 0.0,
        ),
    ];

    let mut rng = Rng(0x9E3779B97F4A7C15);
    let n = 32;

    for (name, body, holds) in cases {
        let source = format!("{{\n        INPUT:◯ □ 32 1\n        {body}\n    }}");
        let block = parse_rho_program(&source).unwrap();
        let report = ConstraintSolver::analyze(&block, 0.0);
        assert_eq!(report.constraints.len(), 1, "{name}");
        let verdict = report.constraints[0].verdict.clone();

        let mut counterexample = None;
        for input in sample_inputs(n, &mut rng) {
            let out = run_kernel(name, &source, &input);
            if let Some(bad) = out.iter().copied().find(|v| !holds(*v) && !v.is_nan()) {
                counterexample = Some(bad);
                break;
            }
        }

        match (&verdict, counterexample) {
            // The whole point: a proof must never be contradicted by a run.
            (Verdict::Proved, Some(bad)) => panic!(
                "{name}: backend {} proved the constraint, but the kernel produced {bad}",
                report.backend
            ),
            (Verdict::Proved, None) => {}
            (other, _) => {
                // Everything else is allowed to be imprecise, but the five cases
                // above the last one are simple enough that both backends settle.
                if name != "sound_open" {
                    panic!("{name}: expected a proof from backend {}, got {other:?}", report.backend);
                }
            }
        }
    }
}

#[test]
fn test_proved_denominator_never_divides_by_zero() {
    let source = r#"{
        INPUT:◯ □ 32 1
        (INPUT / ((INPUT ^ 2) + 1.0)) → OUTPUT
        OUTPUT → =
    }"#;
    let block = parse_rho_program(source).unwrap();
    let report = ConstraintSolver::analyze(&block, 0.0);
    assert_eq!(report.divisions.len(), 1);
    assert_eq!(
        report.divisions[0].verdict,
        Verdict::Proved,
        "x^2+1 is never zero; backend {}",
        report.backend
    );

    // x / (x^2 + 1) is bounded by 1/2, so a proof here means finite output.
    let mut rng = Rng(0xDEADBEEFCAFEF00D);
    for input in sample_inputs(32, &mut rng) {
        let out = run_kernel("sound_denominator", source, &input);
        for (i, v) in out.iter().enumerate() {
            assert!(
                v.is_finite(),
                "denominator was proved non-zero but cell {i} came out {v} for input {:?}",
                input[i]
            );
        }
    }
}

#[test]
fn test_solver_models_binary64_rounding_not_real_arithmetic() {
    // Found by fuzzing the solver against real runs. Over ℝ, (x*x)/x is exactly
    // x, so `(T0 / INPUT) > INPUT` is never true, the mask always yields 0, and
    // `OUTPUT >= 0` looks provable. In binary64 (x*x)/x can exceed x by an ulp,
    // the mask fires, and cubing a negative x breaks the constraint.
    //
    // Both backends now carry a rounding term per operation, so neither may
    // claim this holds.
    let source = r#"{
        INPUT:◯ □ 6 4
        (INPUT × INPUT) → T0
        (((T0 / INPUT) > INPUT) ^ 3.0) → OUTPUT
        ! (OUTPUT >= 0)
        OUTPUT → =
    }"#;
    let block = parse_rho_program(source).unwrap();
    let report = ConstraintSolver::analyze(&block, 0.0);
    assert_ne!(
        report.constraints[0].verdict,
        Verdict::Proved,
        "backend {} proved a constraint that binary64 rounding breaks",
        report.backend
    );
}

#[test]
fn test_rounding_model_still_admits_the_obvious_proofs() {
    // The rounding term must not be so pessimistic that nothing is provable:
    // a squared value stays non-negative through rounding, and x^2 + 1 stays
    // clear of zero.
    for (name, body) in [
        ("round_square", "(INPUT ^ 2) → OUTPUT\n        ! (OUTPUT >= 0)"),
        (
            "round_product",
            "(INPUT × INPUT) → OUTPUT\n        ! (OUTPUT >= 0)",
        ),
        (
            "round_offset",
            "((INPUT ^ 2) + 1.0) → OUTPUT\n        ! (OUTPUT > 0)",
        ),
    ] {
        let source = format!("{{\n        INPUT:◯ □ 4 1\n        {body}\n        OUTPUT → =\n    }}");
        let block = parse_rho_program(&source).unwrap();
        let report = ConstraintSolver::analyze(&block, 0.0);
        assert_eq!(
            report.constraints[0].verdict,
            Verdict::Proved,
            "{name}: backend {} lost a proof it should keep",
            report.backend
        );
    }
}

#[test]
fn test_repeated_shift_shares_one_boundary_condition() {
    // Both reads of GX are the same cell of the same space, so they sit on the
    // row boundary together or not at all. Giving each occurrence its own
    // boundary flag let the solver pick `edge = false` for one and `true` for
    // the other, invent a negative square, and reject a valid program.
    let source = r#"{
        INPUT:◯ □ 2 3
        (▷INPUT - INPUT) → GX
        (GX × GX) → OUTPUT
        ! (OUTPUT >= 0)
        OUTPUT → =
    }"#;
    let block = parse_rho_program(source).unwrap();
    let report = ConstraintSolver::analyze(&block, 0.0);
    assert_eq!(
        report.constraints[0].verdict,
        Verdict::Proved,
        "a square is non-negative; backend {} disagreed",
        report.backend
    );

    // And the program must still compile.
    assert!(ConstraintSolver::verify(&block, 0.0).is_ok());
}

#[test]
fn test_distinct_shifts_keep_distinct_boundaries() {
    // The flags are keyed by the boundary condition, so a forward and a backward
    // shift must not collapse onto the same flag: at the first column ▷ is on a
    // boundary and ▽ is not.
    let source = r#"{
        INPUT:◯ □ 8 1
        (▷INPUT) → A
        (▽INPUT) → B
        (A - B) → OUTPUT
        OUTPUT → =
    }"#;
    let out = run_kernel("distinct_boundaries", source, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    // A = [0,1,2,3,4,5,6,7], B = [2,3,4,5,6,7,8,0]
    assert_eq!(out, vec![-2.0, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0, 7.0]);
}

#[test]
fn test_zero_copy_binding_writes_the_supplied_address() {
    // --bind bakes a caller's address into the kernel, which is what makes
    // rho_kernel_exec() — the no-argument entrypoint — reachable at all.
    let source = r#"{
        INPUT:◯ □ 4 1
        (INPUT + 100.0) → OUTPUT
        OUTPUT → =
    }"#;
    let block = parse_rho_program(source).unwrap();

    let mut grid: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0];
    // as_mut_ptr, not as_ptr: the kernel writes through this address, so the
    // borrow that hands it out has to be the mutable one.
    let address = grid.as_mut_ptr() as u64;

    let mut codegen = LlvmCodeGen::new("zero_copy").bind("INPUT", address);
    let ir = codegen.generate_llvm_ir(&block).unwrap();
    let so_path = "target/zero_copy.so";
    assert!(codegen.compile_to_so(&ir, so_path).is_ok());

    let lib = rho_lang::dl::Library::open(std::path::Path::new(so_path)).unwrap();
    let func: unsafe extern "C" fn() =
        unsafe { lib.get("rho_kernel_exec").unwrap() };
    unsafe { func() };

    // No pointer was passed, yet the caller's buffer changed in place.
    assert_eq!(grid, vec![101.0, 102.0, 103.0, 104.0]);
}

#[test]
fn test_unbound_input_makes_the_zero_copy_entrypoint_inert() {
    // Without an address there is nothing to read, so the entrypoint must
    // return rather than dereference whatever the source literal happened to be.
    let source = r#"{
        &[0x7A4F]:INPUT:◯ □ 4 1
        (INPUT + 1.0) → OUTPUT
        OUTPUT → =
    }"#;
    let block = parse_rho_program(source).unwrap();
    let ir = LlvmCodeGen::new("literal_addr")
        .generate_llvm_ir(&block)
        .unwrap();

    // The literal from the source is still honoured; only an unbound INPUT is inert.
    assert!(ir.contains("inttoptr i64 31311"), "{ir}");

    let no_binding = r#"{
        INPUT:◯ □ 4 1
        (INPUT + 1.0) → OUTPUT
        OUTPUT → =
    }"#;
    let block = parse_rho_program(no_binding).unwrap();
    let ir = LlvmCodeGen::new("no_addr").generate_llvm_ir(&block).unwrap();
    let exec = ir
        .split("define void @rho_kernel_exec()")
        .nth(1)
        .and_then(|s| s.split("\n}").next())
        .expect("exec entrypoint");
    assert!(
        exec.contains("[INPUT] is unbound"),
        "an unbound source space should make the entrypoint inert:\n{exec}"
    );
}

#[test]
fn test_tau_binds_the_threshold_symbol() {
    // 𝜏 defaults to 0.0; --tau moves the threshold the mask compares against.
    let source = r#"{
        INPUT:◯ □ 4 1
        INPUT > 𝜏 → =
    }"#;
    let block = parse_rho_program(source).unwrap();
    let input = [1.0, 2.0, 3.0, 4.0];

    for (tau, expected) in [
        (0.0, vec![1.0, 2.0, 3.0, 4.0]),
        (2.0, vec![0.0, 0.0, 3.0, 4.0]),
        (10.0, vec![0.0, 0.0, 0.0, 0.0]),
    ] {
        let name = format!("tau_{}", tau as i64);
        let mut codegen = LlvmCodeGen::new(&name).with_tau(tau);
        let ir = codegen.generate_llvm_ir(&block).unwrap();
        let so_path = format!("target/{name}.so");
        assert!(codegen.compile_to_so(&ir, &so_path).is_ok());

        let lib = rho_lang::dl::Library::open(std::path::Path::new(&so_path)).unwrap();
        let func: unsafe extern "C" fn(*const f64, *mut f64) =
            unsafe { lib.get("rho_kernel_exec_with_args").unwrap() };
        let mut out = vec![0.0; 4];
        unsafe { func(input.as_ptr(), out.as_mut_ptr()) };
        assert_eq!(out, expected, "tau = {tau}");
    }
}

// --------------------------------------------------------------------------
// Diagnostics. An error that cannot say where it happened is hard to act on.
// --------------------------------------------------------------------------

#[test]
fn test_diagnostics_point_at_the_offending_line() {
    // The block comment spans two lines: line numbering has to survive it.
    let source = "{\n    INPUT:◯ □ 4 1\n\n    /* a comment\n       over two lines */\n    (INPUT + 1.0) → A\n    (UNDECLARD + A) → OUTPUT\n    OUTPUT → =\n}";
    let err = parse_rho_program(source).unwrap_err();
    assert_eq!(err.line(), Some(7), "got {err:?}");

    let rendered = err.render(source);
    assert!(rendered.contains("7 |     (UNDECLARD + A) → OUTPUT"), "{rendered}");
    assert!(rendered.contains('^'), "{rendered}");
}

#[test]
fn test_shape_mismatch_names_its_line() {
    let source = "{\n    INPUT:◯ □ 2 2\n    TEMP:◯ □ 3 3\n    INPUT → TEMP\n    TEMP → =\n}";
    let err = parse_rho_program(source).unwrap_err();
    assert!(matches!(err, HarmonyDisruption::DimensionErr { .. }), "{err:?}");
    assert_eq!(err.line(), Some(4));
}

#[test]
fn test_lowering_failure_names_its_line() {
    let source = "{\n    INPUT:◯ □ 8 1\n    (INPUT + 1.0) → A\n    (▷(A + INPUT)) → OUTPUT\n    OUTPUT → =\n}";
    let block = parse_rho_program(source).unwrap();
    let err = LlvmCodeGen::new("span_lowering")
        .generate_llvm_ir(&block)
        .unwrap_err();
    assert!(matches!(err, HarmonyDisruption::LoweringErr { .. }), "{err:?}");
    assert_eq!(err.line(), Some(4));
}

#[test]
fn test_constraint_failure_names_its_line() {
    let source = "{\n    INPUT:◯ □ 4 1\n    ((INPUT ^ 2) + 1.0) → OUTPUT\n    ! (OUTPUT < 0)\n    OUTPUT → =\n}";
    let block = parse_rho_program(source).unwrap();
    let err = ConstraintSolver::verify(&block, 0.0).unwrap_err();
    assert!(matches!(err, HarmonyDisruption::LogicErr { .. }), "{err:?}");
    assert_eq!(err.line(), Some(4));
}

#[test]
fn test_statements_record_their_source_line() {
    let source = "{\n    INPUT:◯ □ 4 1\n\n    (INPUT + 1.0) → OUTPUT\n\n    OUTPUT → =\n}";
    let block = parse_rho_program(source).unwrap();
    assert_eq!(block.lines, vec![2, 4, 6]);
}

// --------------------------------------------------------------------------
// The output range. What the intervals conclude about the last flow,
// not just whoever watched the build.
// --------------------------------------------------------------------------

#[test]
fn test_the_analysis_states_the_output_range() {
    let source = r#"{
        INPUT:◯ □ 4 1
        (INPUT ^ 2) → OUTPUT
        OUTPUT → =
    }"#;
    let block = parse_rho_program(source).unwrap();
    let report = ConstraintSolver::analyze(&block, 0.0);

    assert_eq!(report.output_range.lo, 0.0, "a square is never negative");
    assert!(report.output_range.hi.is_infinite());
    assert!(report.divisions.is_empty(), "there are no divisions to fail");
}

#[test]
fn test_a_deep_chain_of_flows_is_analysed_within_a_limit() {
    // Each flow reads the last one four times, so substituting definitions
    // whole builds 4^24 nodes; seven NTT layers ran out of memory that way.
    // Past the limit a space is read as a free value named for its
    // definition and cell, so the same cell is still the same value: a sum
    // of squares stays provably non-negative however deep the chain.
    let mut source = String::from("{\n    INPUT:◯ □ 8\n    INPUT → X0\n");
    for i in 1..=24 {
        let p = i - 1;
        source.push_str(&format!("    ((X{p} × X{p}) + (X{p} × X{p})) → X{i}\n"));
    }
    source.push_str("    ! (X24 >= 0)\n    X24 → =\n}\n");
    let block = parse_rho_program(&source).unwrap();
    let report = ConstraintSolver::analyze(&block, 0.0);
    assert_eq!(report.constraints[0].verdict, Verdict::Proved);
    assert_eq!(report.output_range.lo, 0.0);
}

#[test]
fn test_division_by_a_square_plus_one_is_proved_safe() {
    // inf / inf is NaN, so endpoint arithmetic alone gave up here and reported
    // an unbounded range. The sign of the quotient is still known.
    let source = r#"{
        INPUT:◯ □ 4 1
        ((INPUT ^ 2) / ((INPUT ^ 2) + 1.0)) → OUTPUT
        ! (OUTPUT >= 0)
        OUTPUT → =
    }"#;
    let block = parse_rho_program(source).unwrap();
    let report = ConstraintSolver::analyze(&block, 0.0);
    assert_eq!(report.constraints[0].verdict, Verdict::Proved);
    assert_eq!(report.output_range.lo, 0.0);
}

// --------------------------------------------------------------------------
// Reduction. A fold collapses an axis, so for the first time a flow's output
// has a different shape from its input.
// --------------------------------------------------------------------------

#[test]
fn test_fold_sums_an_axis() {
    let source = r#"{
        INPUT:◯ □ 8 1
        ◇+ INPUT → OUTPUT
        OUTPUT → =
    }"#;
    let out = run_kernel("fold_sum", source, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    assert_eq!(out[0], 36.0);
}

#[test]
fn test_fold_over_a_product_is_a_dot_product() {
    // Not expressible before: it needs the fold to see a computed operand.
    let source = r#"{
        INPUT:◯ □ 4 1
        ◇+ (INPUT × INPUT) → OUTPUT
        OUTPUT → =
    }"#;
    let out = run_kernel("fold_dot", source, &[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(out[0], 30.0);
}

#[test]
fn test_fold_collapses_the_chosen_axis() {
    // A 3x4 grid: axis 1 sums each row, axis 0 sums each column.
    let grid: Vec<f64> = vec![
        1.0, 2.0, 3.0, 4.0, //
        10.0, 20.0, 30.0, 40.0, //
        100.0, 200.0, 300.0, 400.0,
    ];

    let rows = run_kernel(
        "fold_rows",
        "{\n        INPUT:◯ □ 3 4\n        ◇+1 INPUT → OUTPUT\n        OUTPUT → =\n    }",
        &grid,
    );
    assert_eq!(&rows[..3], &[10.0, 100.0, 1000.0]);

    let cols = run_kernel(
        "fold_cols",
        "{\n        INPUT:◯ □ 3 4\n        ◇+0 INPUT → OUTPUT\n        OUTPUT → =\n    }",
        &grid,
    );
    assert_eq!(&cols[..4], &[111.0, 222.0, 333.0, 444.0]);
}

#[test]
fn test_fold_operators_max_min_and_product() {
    let data = [5.0, 3.0, -2.0, 8.0, 1.0, 4.0];
    for (name, glyph, expected) in [
        ("fold_max", "◇>", 8.0),
        ("fold_min", "◇<", -2.0),
        ("fold_prod", "◇×", -960.0),
    ] {
        let source = format!(
            "{{\n        INPUT:◯ □ 6 1\n        {glyph} INPUT → OUTPUT\n        OUTPUT → =\n    }}"
        );
        let out = run_kernel(name, &source, &data);
        assert_eq!(out[0], expected, "{name}");
    }
}

#[test]
fn test_nested_folds_reduce_the_whole_grid() {
    // The inner fold must be lowered before the outer one reads it.
    let source = r#"{
        INPUT:◯ □ 3 4
        ◇+0 (◇+1 INPUT) → OUTPUT
        OUTPUT → =
    }"#;
    let grid: Vec<f64> = (1..=12).map(|i| i as f64).collect();
    let out = run_kernel("fold_nested", source, &grid);
    assert_eq!(out[0], 78.0, "1..12 sums to 78");
}

#[test]
fn test_fold_composes_with_arithmetic_and_shifts() {
    // Mean of the forward differences.
    let source = r#"{
        INPUT:◯ □ 8 1
        (▽INPUT - INPUT) → D
        ((◇+ D) / 8.0) → OUTPUT
        OUTPUT → =
    }"#;
    let input: Vec<f64> = (0..8).map(|i| i as f64).collect();
    let out = run_kernel("fold_with_shift", source, &input);
    // D = [1,1,1,1,1,1,1,-7]; the sum is 0, so the mean is 0.
    assert_eq!(out[0], 0.0);
}

#[test]
fn test_ascii_alias_for_the_fold_glyph() {
    let source = r#"{
        INPUT:◯ □ 4 1
        <>+ INPUT -> OUTPUT
        OUTPUT -> =
    }"#;
    let out = run_kernel("fold_ascii", source, &[10.0, 20.0, 30.0, 40.0]);
    assert_eq!(out[0], 100.0);
}

#[test]
fn test_a_non_associative_fold_is_rejected() {
    // Folding with - or / has no order-independent meaning.
    for glyph in ["◇-", "◇/"] {
        let source = format!(
            "{{\n        INPUT:◯ □ 4 1\n        {glyph} INPUT → OUTPUT\n        OUTPUT → =\n    }}"
        );
        assert!(
            parse_rho_program(&source).is_err(),
            "{glyph} should not parse as a fold"
        );
    }
}

#[test]
fn test_fold_shrinks_the_declared_shape() {
    let source = r#"{
        INPUT:◯ □ 3 4
        ◇+1 INPUT → OUTPUT
        OUTPUT → =
    }"#;
    let block = parse_rho_program(source).unwrap();
    let mut codegen = LlvmCodeGen::new("fold_shape");
    let ir = codegen.generate_llvm_ir(&block).unwrap();

    // The sweep that writes OUTPUT covers 3 cells, not 12.
    assert!(ir.contains("sweep 3 cells"), "{ir}");
    assert!(ir.contains("over axis 1 of [3, 4] -> 3 cells"), "{ir}");
}

// --------------------------------------------------------------------------
// Lifting and broadcasting. `□aX` inserts a length-1 axis; an element-wise
// operation stretches such an axis against a longer one. Together with a fold
// this is what makes a contraction — and so a matrix product — expressible.
// --------------------------------------------------------------------------

/// Run a kernel whose spaces are bound to caller memory, and return OUTPUT.
fn run_bound(name: &str, source: &str, inputs: &[(&str, &[f64])], out_len: usize) -> Vec<f64> {
    let block = parse_rho_program(source).unwrap();
    let mut buffers: Vec<Vec<f64>> = inputs.iter().map(|(_, data)| data.to_vec()).collect();
    let mut output = vec![0.0f64; out_len];

    let mut codegen = LlvmCodeGen::new(name);
    for ((space, _), buffer) in inputs.iter().zip(buffers.iter_mut()) {
        codegen = codegen.bind(space, buffer.as_mut_ptr() as u64);
    }
    codegen = codegen.bind("OUTPUT", output.as_mut_ptr() as u64);

    let ir = codegen.generate_llvm_ir(&block).unwrap();
    let so_path = format!("target/{name}.so");
    assert!(codegen.compile_to_so(&ir, &so_path).is_ok(), "{name} should link:\n{ir}");

    let lib = rho_lang::dl::Library::open(std::path::Path::new(&so_path)).unwrap();
    let func: unsafe extern "C" fn() =
        unsafe { lib.get("rho_kernel_exec").unwrap() };
    unsafe { func() };
    output
}

#[test]
fn test_matrix_multiply_in_one_flow() {
    // A is [2,3] viewed as [2,3,1] and B is [3,4] viewed as [1,3,4]; they
    // stretch to [2,3,4], and folding the shared axis contracts them to [2,4].
    let source = r#"{
        A:◯ □ 2 3 1
        B:◯ □ 1 3 4
        ◇+1 (A × B) → OUTPUT
        OUTPUT → =
    }"#;
    let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b = [1.0, 0.0, 2.0, 1.0, 0.0, 1.0, 1.0, 2.0, 3.0, 1.0, 0.0, 1.0];

    let out = run_bound("matmul", source, &[("A", &a), ("B", &b)], 8);
    assert_eq!(out, vec![10.0, 5.0, 4.0, 8.0, 22.0, 11.0, 13.0, 20.0]);
}

#[test]
fn test_matrix_multiply_agrees_with_a_reference() {
    for (m, k, n) in [(1, 1, 1), (3, 3, 3), (4, 2, 5), (5, 7, 3)] {
        let source = format!(
            "{{\n    A:◯ □ {m} {k} 1\n    B:◯ □ 1 {k} {n}\n    ◇+1 (A × B) → OUTPUT\n    OUTPUT → =\n}}"
        );
        let a: Vec<f64> = (0..m * k).map(|i| (i as f64 * 0.75) - 2.0).collect();
        let b: Vec<f64> = (0..k * n).map(|i| 1.5 - (i as f64 * 0.25)).collect();

        let out = run_bound(&format!("matmul_{m}_{k}_{n}"), &source, &[("A", &a), ("B", &b)], m * n);

        let mut expected = Vec::with_capacity(m * n);
        for i in 0..m {
            for j in 0..n {
                expected.push((0..k).map(|p| a[i * k + p] * b[p * n + j]).sum::<f64>());
            }
        }
        assert_eq!(out, expected, "{m}x{k} times {k}x{n}");
    }
}

#[test]
fn test_lift_makes_an_outer_product() {
    // [4] and [3] lifted to [4,1] and [1,3] stretch to [4,3].
    let source = r#"{
        A:◯ □ 4
        B:◯ □ 3
        ((□1A) × (□0B)) → OUTPUT
        OUTPUT → =
    }"#;
    let a = [1.0, 2.0, 3.0, 4.0];
    let b = [10.0, 20.0, 30.0];

    let out = run_bound("outer", source, &[("A", &a), ("B", &b)], 12);
    assert_eq!(
        out,
        vec![
            10.0, 20.0, 30.0, //
            20.0, 40.0, 60.0, //
            30.0, 60.0, 90.0, //
            40.0, 80.0, 120.0,
        ]
    );
}

#[test]
fn test_broadcast_stretches_a_unit_axis() {
    // A column [3,1] plus a row [1,4] fills a [3,4] grid.
    let source = r#"{
        COL:◯ □ 3 1
        ROW:◯ □ 1 4
        (COL + ROW) → OUTPUT
        OUTPUT → =
    }"#;
    let col = [1.0, 2.0, 3.0];
    let row = [10.0, 20.0, 30.0, 40.0];

    let out = run_bound("broadcast", source, &[("COL", &col), ("ROW", &row)], 12);
    assert_eq!(
        out,
        vec![
            11.0, 21.0, 31.0, 41.0, //
            12.0, 22.0, 32.0, 42.0, //
            13.0, 23.0, 33.0, 43.0,
        ]
    );
}

#[test]
fn test_shapes_that_cannot_broadcast_are_rejected() {
    // Ranks must match, and a mismatched axis must be 1 on one side.
    for (a, b) in [("3 4", "5 4"), ("3 4", "4")] {
        let source = format!(
            "{{\n    A:◯ □ {a}\n    B:◯ □ {b}\n    (A + B) → OUTPUT\n    OUTPUT → =\n}}"
        );
        assert!(
            parse_rho_program(&source).is_err(),
            "shapes [{a}] and [{b}] should not broadcast"
        );
    }
}

#[test]
fn test_zero_copy_entrypoint_needs_every_source_bound() {
    // Two inputs and no INPUT space at all: the gate is whether the spaces the
    // kernel reads are bound, not whether one of them happens to be called
    // INPUT.
    let source = r#"{
        A:◯ □ 4
        B:◯ □ 4
        (A + B) → OUTPUT
        OUTPUT → =
    }"#;
    let block = parse_rho_program(source).unwrap();

    let ir = LlvmCodeGen::new("half_bound")
        .bind("A", 0x1000)
        .generate_llvm_ir(&block)
        .unwrap();
    let exec = ir
        .split("define void @rho_kernel_exec()")
        .nth(1)
        .and_then(|s| s.split("\n}").next())
        .unwrap();
    assert!(exec.contains("[B] is unbound"), "{exec}");

    let ir = LlvmCodeGen::new("all_bound")
        .bind("A", 0x1000)
        .bind("B", 0x2000)
        .generate_llvm_ir(&block)
        .unwrap();
    let exec = ir
        .split("define void @rho_kernel_exec()")
        .nth(1)
        .and_then(|s| s.split("\n}").next())
        .unwrap();
    assert!(!exec.contains("is unbound"), "{exec}");
    assert!(exec.contains("inttoptr i64 8192"), "B should be read from its binding");
}

// --------------------------------------------------------------------------
// Scan. Where a fold answers "what is the total", a scan answers "what is the
// total so far" for every cell, and so keeps the shape it walks.
// --------------------------------------------------------------------------

#[test]
fn test_scan_accumulates_along_an_axis() {
    let source = r#"{
        INPUT:◯ □ 6 1
        ◈+ INPUT → OUTPUT
        OUTPUT → =
    }"#;
    let out = run_kernel("scan_sum", source, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(out, vec![1.0, 3.0, 6.0, 10.0, 15.0, 21.0]);
}

#[test]
fn test_scan_operators_product_max_and_min() {
    for (name, glyph, data, expected) in [
        (
            "scan_prod",
            "◈×",
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 1.0],
            vec![1.0, 2.0, 6.0, 24.0, 120.0, 120.0],
        ),
        (
            "scan_max",
            "◈>",
            vec![3.0, 1.0, 4.0, 1.0, 5.0, 2.0],
            vec![3.0, 3.0, 4.0, 4.0, 5.0, 5.0],
        ),
        (
            "scan_min",
            "◈<",
            vec![3.0, 1.0, 4.0, 1.0, 5.0, 2.0],
            vec![3.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        ),
    ] {
        let source = format!(
            "{{\n        INPUT:◯ □ 6 1\n        {glyph} INPUT → OUTPUT\n        OUTPUT → =\n    }}"
        );
        assert_eq!(run_kernel(name, &source, &data), expected, "{name}");
    }
}

#[test]
fn test_scan_keeps_its_shape_and_respects_the_axis() {
    let grid: Vec<f64> = vec![
        1.0, 2.0, 3.0, 4.0, //
        10.0, 20.0, 30.0, 40.0, //
        100.0, 200.0, 300.0, 400.0,
    ];

    // Along a row: each row accumulates on its own.
    let rows = run_kernel(
        "scan_rows",
        "{\n        INPUT:◯ □ 3 4\n        ◈+1 INPUT → OUTPUT\n        OUTPUT → =\n    }",
        &grid,
    );
    assert_eq!(
        rows,
        vec![1.0, 3.0, 6.0, 10.0, 10.0, 30.0, 60.0, 100.0, 100.0, 300.0, 600.0, 1000.0]
    );

    // Down a column: the totals run between rows instead.
    let cols = run_kernel(
        "scan_cols",
        "{\n        INPUT:◯ □ 3 4\n        ◈+0 INPUT → OUTPUT\n        OUTPUT → =\n    }",
        &grid,
    );
    assert_eq!(
        cols,
        vec![1.0, 2.0, 3.0, 4.0, 11.0, 22.0, 33.0, 44.0, 111.0, 222.0, 333.0, 444.0]
    );
}

#[test]
fn test_scan_composes_with_a_fold() {
    // A cumulative distribution: the running total over the total. The fold
    // drops an axis, so `□` puts one back before the division.
    let source = r#"{
        INPUT:◯ □ 4 1
        ((◈+ INPUT) / (□0 (◇+ INPUT))) → OUTPUT
        OUTPUT → =
    }"#;
    let out = run_kernel("scan_cdf", source, &[1.0, 1.0, 1.0, 1.0]);
    assert_eq!(out, vec![0.25, 0.5, 0.75, 1.0]);
}

#[test]
fn test_ascii_alias_for_the_scan_glyph() {
    let source = r#"{
        INPUT:◯ □ 4 1
        <.>+ INPUT -> OUTPUT
        OUTPUT -> =
    }"#;
    let out = run_kernel("scan_ascii", source, &[5.0, 5.0, 5.0, 5.0]);
    assert_eq!(out, vec![5.0, 10.0, 15.0, 20.0]);
}

#[test]
fn test_scan_and_fold_write_different_amounts() {
    // The same expression under each glyph: one keeps the grid, one collapses it.
    let scan = LlvmCodeGen::new("scan_extent")
        .generate_llvm_ir(
            &parse_rho_program(
                "{\n    INPUT:◯ □ 3 4\n    ◈+1 INPUT → OUTPUT\n    OUTPUT → =\n}",
            )
            .unwrap(),
        )
        .unwrap();
    assert!(scan.contains("(running) over axis 1 of [3, 4] -> 12 cells"), "{scan}");
    assert!(scan.contains("sweep 12 cells"), "{scan}");

    let fold = LlvmCodeGen::new("fold_extent")
        .generate_llvm_ir(
            &parse_rho_program(
                "{\n    INPUT:◯ □ 3 4\n    ◇+1 INPUT → OUTPUT\n    OUTPUT → =\n}",
            )
            .unwrap(),
        )
        .unwrap();
    assert!(fold.contains("(total) over axis 1 of [3, 4] -> 3 cells"), "{fold}");
    assert!(fold.contains("sweep 3 cells"), "{fold}");
}

#[test]
fn test_a_non_associative_scan_is_rejected() {
    for glyph in ["◈-", "◈/"] {
        let source = format!(
            "{{\n        INPUT:◯ □ 4 1\n        {glyph} INPUT → OUTPUT\n        OUTPUT → =\n    }}"
        );
        assert!(parse_rho_program(&source).is_err(), "{glyph} should not parse");
    }
}

// --------------------------------------------------------------------------
// The reference interpreter. It is written from the semantics rather than from
// the code generator, so a disagreement between the two means one of them is
// wrong — and says where to look.
// --------------------------------------------------------------------------

use rho_lang::interp::{interpret, Env, Grid};

/// Run a program both ways and require the compiled kernel to match the
/// interpreter cell for cell.
fn agree(name: &str, source: &str, shape: &[usize], input: &[f64]) {
    let block = parse_rho_program(source).unwrap();

    let mut env: Env = Env::new();
    env.insert("INPUT".to_string(), Grid::from(shape.to_vec(), input.to_vec()));
    let interpreted = interpret(&block, &env, 0.0).unwrap();
    let expected = &interpreted.get("OUTPUT").expect("OUTPUT").cells;

    let compiled = run_kernel(name, source, input);

    assert_eq!(
        compiled[..expected.len()]
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        expected.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "{name}: the compiler and the interpreter disagree\n  compiled    {:?}\n  interpreted {:?}",
        &compiled[..expected.len()],
        expected
    );
}

#[test]
fn test_compiler_agrees_with_the_reference_interpreter() {
    let ramp: Vec<f64> = (0..12).map(|i| i as f64 - 5.0).collect();
    let mixed = vec![
        2.0, -4.0, 4.0, 0.5, 5.0, -5.0, 7.0, 9.0, -1.0, 3.0, 0.0, 6.0,
    ];

    let cases: [(&str, &str, &[usize]); 12] = [
        ("ref_add", "(INPUT + 1.0) → OUTPUT\n        OUTPUT → =", &[12, 1]),
        ("ref_shift", "(▷INPUT) → OUTPUT\n        OUTPUT → =", &[12, 1]),
        ("ref_shift_neg", "(▽INPUT) → OUTPUT\n        OUTPUT → =", &[12, 1]),
        ("ref_grid_shift", "(▷INPUT - INPUT) → OUTPUT\n        OUTPUT → =", &[3, 4]),
        ("ref_axis0", "(▽0INPUT + INPUT) → OUTPUT\n        OUTPUT → =", &[3, 4]),
        ("ref_mask", "(INPUT > 1.0) → OUTPUT\n        OUTPUT → =", &[12, 1]),
        ("ref_pow", "((INPUT ^ 2) + 1.0) → OUTPUT\n        OUTPUT → =", &[12, 1]),
        ("ref_fold", "◇+ INPUT → OUTPUT\n        OUTPUT → =", &[12, 1]),
        ("ref_fold_axis", "◇>1 INPUT → OUTPUT\n        OUTPUT → =", &[3, 4]),
        ("ref_scan", "◈+ INPUT → OUTPUT\n        OUTPUT → =", &[12, 1]),
        ("ref_scan_axis", "◈+0 INPUT → OUTPUT\n        OUTPUT → =", &[3, 4]),
        (
            "ref_chain",
            "(▷INPUT - INPUT) → D\n        (◈+ (D × D)) → S\n        (S / 2.0) → OUTPUT\n        OUTPUT → =",
            &[12, 1],
        ),
    ];

    for (name, body, shape) in cases {
        let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        let source = format!(
            "{{\n        INPUT:◯ □ {}\n        {body}\n    }}",
            dims.join(" ")
        );
        agree(name, &source, shape, &ramp);
        agree(&format!("{name}_b"), &source, shape, &mixed);
    }
}

#[test]
fn test_a_sign_is_not_a_binary_operator() {
    // Found by differential testing. The expression parser split at the
    // rightmost operator without asking whether a + or - was a sign, so
    // `A × -3.0` broke at the minus and left `A ×` behind as if it were a name.
    for (index, (body, expected)) in [
        ("(INPUT × -3.0)", vec![-3.0, -6.0, -9.0, -12.0]),
        ("(INPUT - -2.0)", vec![3.0, 4.0, 5.0, 6.0]),
        ("(INPUT + -1.0)", vec![0.0, 1.0, 2.0, 3.0]),
        ("(INPUT / -2.0)", vec![-0.5, -1.0, -1.5, -2.0]),
        ("((-2.0) × INPUT)", vec![-2.0, -4.0, -6.0, -8.0]),
        ("(INPUT ^ -1.0)", vec![1.0, 0.5, 1.0 / 3.0, 0.25]),
    ]
    .into_iter()
    .enumerate()
    {
        let source = format!(
            "{{\n        INPUT:◯ □ 4 1\n        {body} → OUTPUT\n        OUTPUT → =\n    }}"
        );
        let name = format!("sign_case_{index}");
        let out = run_kernel(&name, &source, &[1.0, 2.0, 3.0, 4.0]);
        assert_eq!(out, expected, "{body}");
    }
}

#[test]
fn test_interpreter_folds_the_right_line() {
    // Also found by differential testing: the interpreter treated the index of
    // a surviving cell as if it were the start of the line that cell
    // summarises, so every row after the first folded the wrong values.
    let source = r#"{
        INPUT:◯ □ 3 4
        ◇>1 INPUT → OUTPUT
        OUTPUT → =
    }"#;
    let block = parse_rho_program(source).unwrap();
    let grid: Vec<f64> = (0..12).map(|i| i as f64 - 5.0).collect();

    let mut env = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![3, 4], grid));
    let out = interpret(&block, &env, 0.0).unwrap();

    // Row maxima of [-5..-2], [-1..2], [3..6].
    assert_eq!(out["OUTPUT"].cells, vec![-2.0, 2.0, 6.0]);
}

#[test]
fn test_a_whole_exponent_is_repeated_multiplication() {
    // Found by differential testing. Leaving `^` to a maths library made the
    // compiler and the interpreter disagree by an ulp, because the two round a
    // square differently. Pinning whole exponents to repeated multiplication
    // makes the result exact and the same everywhere.
    let x = 3.6295812865328214f64;
    let source = r#"{
        INPUT:◯ □ 4 1
        (INPUT ^ 2.0) → OUTPUT
        OUTPUT → =
    }"#;
    let out = run_kernel("whole_power", source, &[x, 2.0, -3.0, 0.5]);

    assert_eq!(out[0], x * x, "a square must be exactly the product");
    assert_ne!(out[0], x.powf(2.0), "and not what powf returns for it");
    assert_eq!(out[1], 4.0);
    assert_eq!(out[2], 9.0);
    assert_eq!(out[3], 0.25);

    // Zero and negative exponents keep the same definition.
    let zero = run_kernel(
        "whole_power_zero",
        "{\n        INPUT:◯ □ 4 1\n        (INPUT ^ 0.0) → OUTPUT\n        OUTPUT → =\n    }",
        &[5.0, -2.0, 0.0, 1.0],
    );
    assert_eq!(zero, vec![1.0, 1.0, 1.0, 1.0]);
}

// --------------------------------------------------------------------------
// Named functions. The board operations are glyphs because they describe a
// shape; these are named because they describe a quantity.
// --------------------------------------------------------------------------

#[test]
fn test_named_functions_compute_what_they_say() {
    for (name, body, input, expected) in [
        (
            "fn_exp",
            "exp INPUT",
            vec![0.0, 1.0, 2.0, -1.0],
            vec![1.0, std::f64::consts::E, std::f64::consts::E.powi(2), 1.0 / std::f64::consts::E],
        ),
        (
            "fn_log",
            "log INPUT",
            vec![1.0, std::f64::consts::E, 10.0, 0.5],
            vec![0.0, 1.0, 10f64.ln(), 0.5f64.ln()],
        ),
        ("fn_sqrt", "sqrt INPUT", vec![0.0, 1.0, 4.0, 9.0], vec![0.0, 1.0, 2.0, 3.0]),
        ("fn_abs", "abs INPUT", vec![-3.0, 2.0, -1.0, 0.0], vec![3.0, 2.0, 1.0, 0.0]),
    ] {
        let source = format!(
            "{{\n        INPUT:◯ □ 4 1\n        {body} → OUTPUT\n        OUTPUT → =\n    }}"
        );
        let out = run_kernel(name, &source, &input);
        for (got, want) in out.iter().zip(&expected) {
            assert!((got - want).abs() < 1e-12, "{name}: {got} vs {want}");
        }
    }
}

#[test]
fn test_the_indicator_of_nan_is_one_in_the_kernel_as_in_the_interpreter() {
    // 0/0 is NaN, and NaN is not zero: C's `!=`, Python and the reference
    // interpreter all say 1. The compiler emitted an ordered comparison,
    // which is false for NaN, and differential testing caught the 0.
    let source = r#"{
        INPUT:◯ □ 4 1
        (ind (INPUT / INPUT)) → OUTPUT
        OUTPUT → =
    }"#;
    let input = vec![0.0, 2.0, -3.0, 0.0];
    let block = parse_rho_program(source).unwrap();

    let mut env = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![4, 1], input.clone()));
    let meant = interpret(&block, &env, 0.0).unwrap()["OUTPUT"].cells.clone();
    assert_eq!(meant, vec![1.0, 1.0, 1.0, 1.0]);

    // The shared object.
    let mut codegen = LlvmCodeGen::new("ind_nan");
    let ir = codegen.generate_llvm_ir(&block).unwrap();
    assert!(ir.contains("fcmp une"), "the indicator needs an unordered comparison:\n{ir}");
    let so_path = "target/ind_nan.so";
    assert!(codegen.compile_to_so(&ir, so_path).is_ok());
    let lib = rho_lang::dl::Library::open(std::path::Path::new(so_path)).unwrap();
    let func: unsafe extern "C" fn(*const f64, *mut f64) =
        unsafe { lib.get("rho_kernel_exec_with_args").unwrap() };
    let mut output = vec![0.0f64; 4];
    unsafe { func(input.as_ptr(), output.as_mut_ptr()) };
    assert_eq!(output, meant);
}

#[test]
fn test_the_indicator_makes_counting_possible() {
    // A mask cannot count: one that passes a value which happens to be zero is
    // indistinguishable from one that blocked it. `ind` answers the predicate.
    let source = r#"{
        INPUT:◯ □ 8 1
        (ind (INPUT > 5.0)) → M
        ◇+ M → OUTPUT
        OUTPUT → =
    }"#;
    let out = run_kernel("count_above", source, &[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]);
    assert_eq!(out[0], 2.0, "two cells are above five");

    // The case a mask gets wrong: a value of zero that passes the test.
    let source = r#"{
        INPUT:◯ □ 4 1
        (ind (INPUT > -1.0)) → OUTPUT
        OUTPUT → =
    }"#;
    let out = run_kernel("count_zero_passes", source, &[0.0, -2.0, 0.0, 3.0]);
    assert_eq!(out, vec![1.0, 0.0, 1.0, 1.0], "zero is greater than minus one");
}

#[test]
fn test_softmax_is_expressible() {
    // Needs exp, a fold, and a lift to line the total up with the vector.
    let source = r#"{
        INPUT:◯ □ 4 1
        exp INPUT → E
        (E / (□0 (◇+ E))) → OUTPUT
        OUTPUT → =
    }"#;
    let out = run_kernel("softmax", source, &[1.0, 2.0, 3.0, 4.0]);
    let total: f64 = out.iter().sum();
    assert!((total - 1.0).abs() < 1e-12, "a softmax sums to one, got {total}");
    assert!(out.windows(2).all(|w| w[0] < w[1]), "and preserves the order");
}

#[test]
fn test_the_solver_learned_what_these_functions_do() {
    // A sine is bounded whatever it was given, which is exactly the kind of
    // fact interval arithmetic can carry and an SMT solver cannot.
    let bounded = analyze(
        r#"{
        INPUT:◯ □ 4 1
        ((sin INPUT) + 2.0) → OUTPUT
        ! (OUTPUT > 0.0)
        OUTPUT → =
    }"#,
    );
    assert_eq!(bounded.constraints[0].verdict, Verdict::Proved);

    // An indicator is zero or one.
    let indicator = analyze(
        r#"{
        INPUT:◯ □ 4 1
        (ind (INPUT > 0.0)) → OUTPUT
        ! (OUTPUT >= 0.0)
        OUTPUT → =
    }"#,
    );
    assert_eq!(indicator.constraints[0].verdict, Verdict::Proved);
    assert_eq!(indicator.output_range.hi, 1.0);
}

#[test]
fn test_a_functions_domain_is_an_obligation() {
    // log of an unknown value is an open question...
    let open = analyze(
        r#"{
        INPUT:◯ □ 4 1
        (log INPUT) → OUTPUT
        OUTPUT → =
    }"#,
    );
    assert_eq!(open.domains.len(), 1);
    assert!(matches!(open.domains[0].verdict, Verdict::Unproven(_)));

    // ...and log of something provably positive is not.
    let settled = analyze(
        r#"{
        INPUT:◯ □ 4 1
        (log ((INPUT ^ 2) + 1.0)) → OUTPUT
        OUTPUT → =
    }"#,
    );
    assert_eq!(settled.domains[0].verdict, Verdict::Proved);
}

#[test]
fn test_a_function_name_cannot_also_be_a_space() {
    // `exp X` would be ambiguous if a space could be called `exp`.
    for name in ["exp", "log", "ind"] {
        let source = format!(
            "{{\n        {name}:◯ □ 4 1\n        {name} → OUTPUT\n        OUTPUT → =\n    }}"
        );
        assert!(parse_rho_program(&source).is_err(), "a space named {name}");
    }

    // A name that merely starts with one is fine.
    let source = r#"{
        exposure:◯ □ 4 1
        (exposure + 1.0) → OUTPUT
        OUTPUT → =
    }"#;
    assert!(parse_rho_program(source).is_ok());
}

// --------------------------------------------------------------------------
// Single precision. Narrower numbers halve the memory traffic these kernels
// are bound by, and widen the doubt every proof has to carry.
// --------------------------------------------------------------------------

use rho_lang::numeric::Precision;

/// Compile at the given width and run it, returning the cells widened to f64.
fn run_at(name: &str, source: &str, input: &[f64], precision: Precision) -> Vec<f64> {
    let block = parse_rho_program(source).unwrap();
    let mut codegen = LlvmCodeGen::new(name).with_precision(precision);
    let ir = codegen.generate_llvm_ir(&block).unwrap();
    let so_path = format!("target/{name}.so");
    assert!(codegen.compile_to_so(&ir, &so_path).is_ok(), "{name} should link");

    let lib = rho_lang::dl::Library::open(std::path::Path::new(&so_path)).unwrap();
    match precision {
        Precision::F64 => {
            let func: unsafe extern "C" fn(*const f64, *mut f64) =
                unsafe { lib.get("rho_kernel_exec_with_args").unwrap() };
            let mut out = vec![0.0f64; input.len()];
            unsafe { func(input.as_ptr(), out.as_mut_ptr()) };
            out
        }
        Precision::F32 => {
            let narrow: Vec<f32> = input.iter().map(|v| *v as f32).collect();
            let func: unsafe extern "C" fn(*const f32, *mut f32) =
                unsafe { lib.get("rho_kernel_exec_with_args").unwrap() };
            let mut out = vec![0.0f32; narrow.len()];
            unsafe { func(narrow.as_ptr(), out.as_mut_ptr()) };
            out.iter().map(|v| *v as f64).collect()
        }
    }
}

#[test]
fn test_a_narrow_kernel_computes_in_narrow_arithmetic() {
    let source = r#"{
        INPUT:◯ □ 8 1
        (▷INPUT - INPUT) → D
        ((D × D) + 1.0) → OUTPUT
        OUTPUT → =
    }"#;
    // Values single precision holds exactly, so both widths must agree.
    let exact = [1.5, 2.25, 3.125, 4.0, 5.5, 6.75, 7.0, 8.5];
    assert_eq!(
        run_at("prec_exact_64", source, &exact, Precision::F64),
        run_at("prec_exact_32", source, &exact, Precision::F32),
    );

    // And the emitted IR really is single precision, not a double one rounded.
    let block = parse_rho_program(source).unwrap();
    let ir = LlvmCodeGen::new("prec_ir")
        .with_precision(Precision::F32)
        .generate_llvm_ir(&block)
        .unwrap();
    assert!(ir.contains("load float"), "{ir}");
    assert!(ir.contains("<8 x float>"), "eight singles to a vector step:\n{ir}");
    assert!(!ir.contains("double"), "no double should survive:\n{ir}");
    assert!(
        ir.contains("precision\\22:\\22f32"),
        "the metadata should record the width"
    );
}

#[test]
fn test_the_interpreter_follows_the_kernel_into_single_precision() {
    // A value f32 cannot hold exactly: the two widths must now differ, and the
    // compiled kernel must match the narrow interpreter rather than the wide one.
    let source = r#"{
        INPUT:◯ □ 4 1
        ((INPUT × INPUT) + INPUT) → OUTPUT
        OUTPUT → =
    }"#;
    let awkward = [0.1, 1.0 / 3.0, 1e-8, 12345.678];

    let compiled = run_at("prec_narrow", source, &awkward, Precision::F32);

    let block = parse_rho_program(source).unwrap();
    let narrow: Vec<f32> = awkward.iter().map(|v| *v as f32).collect();
    let mut env: rho_lang::interp::Env<f32> = rho_lang::interp::Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![4, 1], narrow));
    let meant = interpret(&block, &env, 0.0).unwrap()["OUTPUT"].cells.clone();

    assert_eq!(
        compiled.iter().map(|v| *v as f32).collect::<Vec<_>>(),
        meant,
        "a narrow kernel is checked against narrow arithmetic"
    );
}

#[test]
fn test_the_analysis_follows_the_width_it_was_made_at() {
    // The rounding model follows the precision: 2^-24 instead of 2^-53. A
    // bound found at f64 is not the same bound at f32, and the report says
    // which one it is.
    let source = r#"{
        INPUT:◯ □ 4 1
        ((INPUT ^ 2) + 1.0) → OUTPUT
        OUTPUT → =
    }"#;
    let block = parse_rho_program(source).unwrap();

    let wide = ConstraintSolver::analyze_at(&block, 0.0, Precision::F64);
    let narrow = ConstraintSolver::analyze_at(&block, 0.0, Precision::F32);

    assert_eq!(wide.precision, Precision::F64);
    assert_eq!(narrow.precision, Precision::F32);
    assert!(
        narrow.output_range.lo < wide.output_range.lo,
        "narrower numbers admit a wider range: {} vs {}",
        narrow.output_range.lo,
        wide.output_range.lo
    );

    // A library function's result is not the real number: at f32 `expf(-7)`
    // lands above `exp(-7)`, which difftest caught as a bound the kernel
    // stepped over. The range of `exp` is widened at the width it is made at.
    let source = r#"{
        INPUT:◯ □ 4 1
        ((exp -7.0) ⌊ INPUT) → OUTPUT
        OUTPUT → =
    }"#;
    let block = parse_rho_program(source).unwrap();
    let narrow = ConstraintSolver::analyze_at(&block, 0.0, Precision::F32);
    let wide = ConstraintSolver::analyze_at(&block, 0.0, Precision::F64);
    let at_f32 = f64::from((-7.0f32).exp());
    assert!(narrow.output_range.hi >= at_f32, "{} < {at_f32}", narrow.output_range.hi);
    assert!(wide.output_range.hi >= (-7.0f64).exp());
    assert!(wide.output_range.hi < at_f32, "the f64 bound stays the tighter one");
}

// --------------------------------------------------------------------------
// Every space at call time. `rho_kernel_exec_spaces` takes one pointer per
// space in metadata order, so a kernel with two inputs runs without any
// address baked in at compile time.
// --------------------------------------------------------------------------

/// The spaces a kernel lists in its metadata, in table order: (name, cells, role).
fn kernel_spaces(lib: &rho_lang::dl::Library) -> Vec<(String, usize, String)> {
    let meta: unsafe extern "C" fn() -> *const std::os::raw::c_char =
        unsafe { lib.get("rho_kernel_metadata").unwrap() };
    let json = unsafe { std::ffi::CStr::from_ptr(meta()) }
        .to_str()
        .unwrap()
        .to_string();
    let spaces = json
        .split("\"spaces\":[")
        .nth(1)
        .and_then(|s| s.split("],\"bindings\"").next())
        .unwrap_or_else(|| panic!("no spaces array in {json}"));
    spaces
        .split("{\"name\":\"")
        .skip(1)
        .map(|entry| {
            let name = entry.split('"').next().unwrap().to_string();
            let shape = entry.split("\"shape\":[").nth(1).unwrap().split(']').next().unwrap();
            let cells: usize = shape
                .split(',')
                .map(|d| d.trim().parse::<usize>().unwrap())
                .product();
            let role = entry.split("\"role\":\"").nth(1).unwrap().split('"').next().unwrap();
            (name, cells, role.to_string())
        })
        .collect()
}

/// Compile `source` and run it through `rho_kernel_exec_spaces` with the
/// buffers named in `supplied`; every other space is left to the kernel.
/// Returns each supplied buffer after the call.
fn run_spaces(
    name: &str,
    source: &str,
    supplied: &[(&str, Vec<f64>)],
) -> std::collections::BTreeMap<String, Vec<f64>> {
    let block = parse_rho_program(source).unwrap();
    let mut codegen = LlvmCodeGen::new(name);
    let ir = codegen.generate_llvm_ir(&block).unwrap();
    let so_path = format!("target/{name}.so");
    assert!(codegen.compile_to_so(&ir, &so_path).is_ok(), "{name} should link:\n{ir}");

    let lib = rho_lang::dl::Library::open(std::path::Path::new(&so_path)).unwrap();
    let spaces = kernel_spaces(&lib);
    let mut buffers: std::collections::BTreeMap<String, Vec<f64>> = supplied
        .iter()
        .map(|(n, data)| (n.to_string(), data.clone()))
        .collect();
    for supplied_name in buffers.keys() {
        assert!(
            spaces.iter().any(|(n, _, _)| n == supplied_name),
            "{supplied_name} is not a space of this kernel: {spaces:?}"
        );
    }
    let table: Vec<*mut f64> = spaces
        .iter()
        .map(|(n, _, _)| {
            buffers
                .get_mut(n)
                .map(|b| b.as_mut_ptr())
                .unwrap_or(std::ptr::null_mut())
        })
        .collect();

    let func: unsafe extern "C" fn(*const *mut f64) =
        unsafe { lib.get("rho_kernel_exec_spaces").unwrap() };
    unsafe { func(table.as_ptr()) };
    buffers
}

const MATMUL_2_3_4: &str = r#"{
    A:◯ □ 2 3 1
    B:◯ □ 1 3 4
    ◇+1 (A × B) → OUTPUT
    OUTPUT → =
}"#;

const GRADIENT_4_4: &str = r#"{
    INPUT:◯ □ 4 4
    (▷INPUT - INPUT) → GX
    (▽0INPUT - INPUT) → GY
    ((GX × GX) + (GY × GY)) → OUTPUT
    OUTPUT → =
}"#;

#[test]
fn test_exec_spaces_runs_a_matrix_product_without_bindings() {
    let a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b = vec![1.0, 0.0, 2.0, 1.0, 0.0, 1.0, 1.0, 2.0, 3.0, 1.0, 0.0, 1.0];
    let out = run_spaces(
        "spaces_matmul",
        MATMUL_2_3_4,
        &[("A", a), ("B", b), ("OUTPUT", vec![0.0; 8])],
    );
    assert_eq!(out["OUTPUT"], vec![10.0, 5.0, 4.0, 8.0, 22.0, 11.0, 13.0, 20.0]);
}

#[test]
fn test_metadata_lists_every_space_with_its_role_in_table_order() {
    let block = parse_rho_program(GRADIENT_4_4).unwrap();
    let mut codegen = LlvmCodeGen::new("spaces_roles");
    let ir = codegen.generate_llvm_ir(&block).unwrap();
    let so_path = "target/spaces_roles.so";
    assert!(codegen.compile_to_so(&ir, so_path).is_ok());
    let lib = rho_lang::dl::Library::open(std::path::Path::new(so_path)).unwrap();

    // The order is the table order, and the role says what a caller does
    // with each entry: supply it, read it back, or leave it to the kernel.
    let spaces = kernel_spaces(&lib);
    let expected: Vec<(String, usize, String)> = [
        ("GX", 16, "internal"),
        ("GY", 16, "internal"),
        ("INPUT", 16, "input"),
        ("OUTPUT", 16, "output"),
    ]
    .iter()
    .map(|(n, c, r)| (n.to_string(), *c, r.to_string()))
    .collect();
    assert_eq!(spaces, expected);

    // The IR says the same thing next to each load.
    assert!(ir.contains("; [GX] is spaces[0]"), "{ir}");
    assert!(ir.contains("; [OUTPUT] is spaces[3]"), "{ir}");
}

#[test]
fn test_exec_spaces_leaves_an_unsupplied_intermediate_to_the_kernel() {
    let input: Vec<f64> = (0..16).map(|i| (i as f64 * 0.7).sin() * 3.0).collect();

    // What the two-pointer entrypoint computes.
    let block = parse_rho_program(GRADIENT_4_4).unwrap();
    let mut codegen = LlvmCodeGen::new("spaces_gradient_ref");
    let ir = codegen.generate_llvm_ir(&block).unwrap();
    let so_path = "target/spaces_gradient_ref.so";
    assert!(codegen.compile_to_so(&ir, so_path).is_ok());
    let lib = rho_lang::dl::Library::open(std::path::Path::new(so_path)).unwrap();
    let with_args: unsafe extern "C" fn(*const f64, *mut f64) =
        unsafe { lib.get("rho_kernel_exec_with_args").unwrap() };
    let mut reference = vec![0.0f64; 16];
    unsafe { with_args(input.as_ptr(), reference.as_mut_ptr()) };

    // GX and GY are not supplied: the kernel owns them for the call.
    let out = run_spaces(
        "spaces_gradient",
        GRADIENT_4_4,
        &[("INPUT", input.clone()), ("OUTPUT", vec![0.0; 16])],
    );
    assert_eq!(out["OUTPUT"], reference);

    // Supplied, an intermediate becomes visible to the caller.
    let out = run_spaces(
        "spaces_gradient_gx",
        GRADIENT_4_4,
        &[
            ("INPUT", input.clone()),
            ("GX", vec![0.0; 16]),
            ("OUTPUT", vec![0.0; 16]),
        ],
    );
    assert_eq!(out["OUTPUT"], reference);
    // ▷ reads the preceding cell along the axis, zero past the boundary.
    let gx: Vec<f64> = (0..16)
        .map(|i| {
            let previous = if i % 4 == 0 { 0.0 } else { input[i - 1] };
            previous - input[i]
        })
        .collect();
    assert_eq!(out["GX"], gx);
}

#[test]
fn test_exec_spaces_returns_without_writing_when_an_input_is_null() {
    let a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let sentinel = vec![-1.0; 8];

    // B is missing, so the kernel must not run at all.
    let out = run_spaces(
        "spaces_missing_input",
        MATMUL_2_3_4,
        &[("A", a), ("OUTPUT", sentinel.clone())],
    );
    assert_eq!(out["OUTPUT"], sentinel);

    // A null table is refused the same way.
    let lib = rho_lang::dl::Library::open(std::path::Path::new("target/spaces_missing_input.so")).unwrap();
    let func: unsafe extern "C" fn(*const *mut f64) =
        unsafe { lib.get("rho_kernel_exec_spaces").unwrap() };
    unsafe { func(std::ptr::null()) };
}

#[test]
fn test_exec_spaces_and_exec_with_args_agree_bit_for_bit() {
    // A shift, a fold and a scan, so the head, the vector body, the tail and
    // the prepasses all run through the new entrypoint's buffers.
    let source = r#"{
        INPUT:◯ □ 3 4
        (▷INPUT - INPUT) → D
        (◈+ D) → S
        ((S × S) + (□1 (◇+1 INPUT))) → OUTPUT
        OUTPUT → =
    }"#;
    let block = parse_rho_program(source).unwrap();
    let input: Vec<f64> = (0..12).map(|i| (i as f64 * 1.3).cos() * 5.0).collect();

    let mut codegen = LlvmCodeGen::new("spaces_agree");
    let ir = codegen.generate_llvm_ir(&block).unwrap();
    let so_path = "target/spaces_agree.so";
    assert!(codegen.compile_to_so(&ir, so_path).is_ok(), "{ir}");
    let lib = rho_lang::dl::Library::open(std::path::Path::new(so_path)).unwrap();

    let with_args: unsafe extern "C" fn(*const f64, *mut f64) =
        unsafe { lib.get("rho_kernel_exec_with_args").unwrap() };
    let mut expected = vec![0.0f64; 12];
    unsafe { with_args(input.as_ptr(), expected.as_mut_ptr()) };

    let spaces = kernel_spaces(&lib);
    assert_eq!(
        spaces.iter().map(|(n, _, _)| n.as_str()).collect::<Vec<_>>(),
        vec!["D", "INPUT", "OUTPUT", "S"]
    );
    let mut input_copy = input.clone();
    let mut actual = vec![0.0f64; 12];
    let table: Vec<*mut f64> = vec![
        std::ptr::null_mut(),
        input_copy.as_mut_ptr(),
        actual.as_mut_ptr(),
        std::ptr::null_mut(),
    ];
    let exec_spaces: unsafe extern "C" fn(*const *mut f64) =
        unsafe { lib.get("rho_kernel_exec_spaces").unwrap() };
    unsafe { exec_spaces(table.as_ptr()) };

    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&actual), bits(&expected));

    // The same holds at single precision: the table is of float buffers then.
    let mut codegen = LlvmCodeGen::new("spaces_agree_f32")
        .with_precision(rho_lang::numeric::Precision::F32);
    let ir = codegen.generate_llvm_ir(&block).unwrap();
    let so_path = "target/spaces_agree_f32.so";
    assert!(codegen.compile_to_so(&ir, so_path).is_ok(), "{ir}");
    let lib = rho_lang::dl::Library::open(std::path::Path::new(so_path)).unwrap();

    let narrow: Vec<f32> = input.iter().map(|x| *x as f32).collect();
    let with_args: unsafe extern "C" fn(*const f32, *mut f32) =
        unsafe { lib.get("rho_kernel_exec_with_args").unwrap() };
    let mut expected = vec![0.0f32; 12];
    unsafe { with_args(narrow.as_ptr(), expected.as_mut_ptr()) };

    let mut narrow_copy = narrow.clone();
    let mut actual = vec![0.0f32; 12];
    let table: Vec<*mut f32> = vec![
        std::ptr::null_mut(),
        narrow_copy.as_mut_ptr(),
        actual.as_mut_ptr(),
        std::ptr::null_mut(),
    ];
    let exec_spaces: unsafe extern "C" fn(*const *mut f32) =
        unsafe { lib.get("rho_kernel_exec_spaces").unwrap() };
    unsafe { exec_spaces(table.as_ptr()) };
    let bits32 = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits32(&actual), bits32(&expected));
}

#[test]
fn test_equilibrium_target_declares_output_in_the_metadata() {
    // `X → =` writes OUTPUT without ever naming it, and a caller that supplies
    // every buffer has to be told that space exists and how large it is.
    let source = r#"{
        INPUT:◯ □ 2 3
        ◇+1 INPUT → =
    }"#;
    let out = run_spaces(
        "spaces_equilibrium",
        source,
        &[
            ("INPUT", vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
            ("OUTPUT", vec![0.0; 2]),
        ],
    );
    assert_eq!(out["OUTPUT"], vec![6.0, 15.0]);

    let lib = rho_lang::dl::Library::open(std::path::Path::new("target/spaces_equilibrium.so")).unwrap();
    let spaces = kernel_spaces(&lib);
    assert_eq!(
        spaces,
        vec![
            ("INPUT".to_string(), 6, "input".to_string()),
            ("OUTPUT".to_string(), 2, "output".to_string()),
        ]
    );
}

// --------------------------------------------------------------------------
// Fixed points. `expr ⇒ U` sweeps `expr` into U until no cell moves by more
// than 𝜏 or the cap on sweeps is reached. `=` stays what it was — the end of
// the program — and an iteration is read from afterwards.
// --------------------------------------------------------------------------

use rho_lang::interp::{interpret_with, Options};

/// Jacobi for the tridiagonal system 4·x[i] + x[i-1] + x[i+1] = b[i], with
/// x = 0 outside the grid. The update's coefficients on x sum to 1/2, so the
/// iteration contracts in the ∞-norm and settles from any start.
const JACOBI_1D: &str = r#"{
    INPUT:◯ □ 6 1
    INPUT → X
    ((INPUT - (▷X + ▽X)) / 4.0) ⇒ X
    X → =
}"#;

#[test]
fn test_fixed_point_parses_and_ascii_arrow_equals_is_its_alias() {
    let block = parse_rho_program(JACOBI_1D).unwrap();
    assert!(matches!(
        &block.statements[2],
        rho_lang::ast::Statement::Iterate { target, .. } if target == "X"
    ));

    let ascii = JACOBI_1D.replace('⇒', "=>").replace('→', "->");
    assert_eq!(parse_rho_program(&ascii).unwrap(), block);
}

#[test]
fn test_fixed_point_needs_a_starting_value() {
    // The starting point is part of what an iteration computes, so a program
    // has to spell it out before iterating. Declared but never written is not
    // a start: the loop would read whatever the caller left there.
    let source = "{\n    INPUT:◯ □ 6 1\n    X:◯ □ 6 1\n    (INPUT - X) ⇒ X\n    X → =\n}";
    let err = parse_rho_program(source).unwrap_err();
    assert!(
        matches!(&err, HarmonyDisruption::IterateErr { line: 4, .. }),
        "{err}"
    );
    assert!(err.to_string().contains("starting value"), "{err}");

    // A target that was never even declared is caught as an unknown space.
    let undeclared = "{\n    INPUT:◯ □ 6 1\n    (INPUT - X) ⇒ X\n    X → =\n}";
    assert!(matches!(
        parse_rho_program(undeclared).unwrap_err(),
        HarmonyDisruption::SpaceErr { line: 3, .. }
    ));
}

#[test]
fn test_fixed_point_cannot_iterate_the_equilibrium() {
    let source = "{\n    INPUT:◯ □ 6 1\n    INPUT → X\n    (X / 2.0) ⇒ =\n}";
    let err = parse_rho_program(source).unwrap_err();
    assert!(
        matches!(&err, HarmonyDisruption::IterateErr { line: 4, .. }),
        "{err}"
    );
}

#[test]
fn test_fixed_point_body_must_keep_the_shape() {
    // The body writes back into the space it reads, so it cannot change shape.
    let source = "{\n    INPUT:◯ □ 3 4\n    INPUT → X\n    (◇+1 X) ⇒ X\n    X → =\n}";
    let err = parse_rho_program(source).unwrap_err();
    assert!(
        matches!(&err, HarmonyDisruption::DimensionErr { line: 4, .. }),
        "{err}"
    );
}

#[test]
fn test_the_interpreter_iterates_jacobi_to_the_solution() {
    let block = parse_rho_program(JACOBI_1D).unwrap();
    let b: Vec<f64> = vec![1.0, -2.0, 3.0, 0.5, -1.5, 2.0];
    let mut env: Env<f64> = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![6, 1], b.clone()));

    // Run to a tight tolerance: the residual of the system is then tiny.
    let settled = interpret_with(
        &block,
        &env,
        &Options {
            tau: 1e-13,
            max_sweeps: 10_000,
        })
    .unwrap();
    let x = &settled["OUTPUT"].cells;
    for i in 0..6 {
        let left = if i == 0 { 0.0 } else { x[i - 1] };
        let right = if i == 5 { 0.0 } else { x[i + 1] };
        let residual = 4.0 * x[i] + left + right - b[i];
        assert!(residual.abs() < 1e-11, "cell {i}: residual {residual}");
    }

    // The cap is a cap: three sweeps is exactly three Jacobi steps.
    let capped = interpret_with(
        &block,
        &env,
        &Options {
            tau: 0.0,
            max_sweeps: 3,
        })
    .unwrap();
    let mut expected = b.clone();
    for _ in 0..3 {
        let previous = expected.clone();
        for i in 0..6 {
            let left = if i == 0 { 0.0 } else { previous[i - 1] };
            let right = if i == 5 { 0.0 } else { previous[i + 1] };
            expected[i] = (b[i] - (left + right)) / 4.0;
        }
    }
    assert_eq!(capped["OUTPUT"].cells, expected);

    // A tolerance the first sweep already meets stops it after one sweep.
    let one = interpret_with(
        &block,
        &env,
        &Options {
            tau: 100.0,
            max_sweeps: 50,
        })
    .unwrap();
    let mut after_one = b.clone();
    for i in 0..6 {
        let left = if i == 0 { 0.0 } else { b[i - 1] };
        let right = if i == 5 { 0.0 } else { b[i + 1] };
        after_one[i] = (b[i] - (left + right)) / 4.0;
    }
    assert_eq!(one["OUTPUT"].cells, after_one);
}

/// Compile `source` with a cap on sweeps and return the .so path.
fn compile_iterating(name: &str, source: &str, tau: f64, cap: usize, simd: bool) -> String {
    let block = parse_rho_program(source).unwrap();
    let mut codegen = LlvmCodeGen::new(name).with_tau(tau).with_max_sweeps(cap);
    if !simd {
        codegen = codegen.without_simd();
    }
    let ir = codegen.generate_llvm_ir(&block).unwrap();
    let so_path = format!("target/{name}.so");
    assert!(codegen.compile_to_so(&ir, &so_path).is_ok(), "{name} should link:\n{ir}");
    so_path
}

/// Run a compiled kernel over `input` and return (output, sweeps, converged).
fn run_iterating(so_path: &str, input: &[f64], out_cells: usize) -> (Vec<f64>, i64, bool) {
    let lib = rho_lang::dl::Library::open(std::path::Path::new(so_path)).unwrap();
    let func: unsafe extern "C" fn(*const f64, *mut f64) =
        unsafe { lib.get("rho_kernel_exec_with_args").unwrap() };
    let sweeps: unsafe extern "C" fn() -> i64 =
        unsafe { lib.get("rho_kernel_sweeps").unwrap() };
    let converged: unsafe extern "C" fn() -> i64 =
        unsafe { lib.get("rho_kernel_converged").unwrap() };
    let mut output = vec![0.0f64; out_cells];
    unsafe { func(input.as_ptr(), output.as_mut_ptr()) };
    let (s, c) = unsafe { (sweeps(), converged()) };
    (output, s, c != 0)
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn test_the_kernel_iterates_exactly_as_the_interpreter_does() {
    let b: Vec<f64> = (0..6).map(|i| (i as f64 * 1.7).sin() * 3.0).collect();
    let block = parse_rho_program(JACOBI_1D).unwrap();
    let mut env: Env<f64> = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![6, 1], b.clone()));

    // Settles well inside the cap: the kernel says so, and agrees on the bits.
    let (tau, cap) = (1e-10, 500);
    let meant = interpret_with(&block, &env, &Options { tau, max_sweeps: cap })
        .unwrap()["OUTPUT"]
        .cells
        .clone();
    let so = compile_iterating("iter_jacobi", JACOBI_1D, tau, cap, true);
    let (out, sweeps, converged) = run_iterating(&so, &b, 6);
    assert_eq!(bits(&out), bits(&meant));
    assert!(converged, "Jacobi contracts by 1/2 a sweep; it must settle");
    assert!(sweeps > 1 && (sweeps as usize) < cap, "sweeps {sweeps}");

    // Capped at three: three Jacobi steps, and the kernel says it did not settle.
    let meant = interpret_with(&block, &env, &Options { tau: 0.0, max_sweeps: 3 })
        .unwrap()["OUTPUT"]
        .cells
        .clone();
    let so = compile_iterating("iter_jacobi_capped", JACOBI_1D, 0.0, 3, true);
    let (out, sweeps, converged) = run_iterating(&so, &b, 6);
    assert_eq!(bits(&out), bits(&meant));
    assert_eq!(sweeps, 3);
    assert!(!converged);

    // The scalar lowering computes the same bits as the vector one.
    let so = compile_iterating("iter_jacobi_scalar", JACOBI_1D, tau, cap, false);
    let (scalar, _, _) = run_iterating(&so, &b, 6);
    let so = compile_iterating("iter_jacobi_vector", JACOBI_1D, tau, cap, true);
    let (vector, _, _) = run_iterating(&so, &b, 6);
    assert_eq!(bits(&scalar), bits(&vector));
}

#[test]
fn test_a_relaxation_with_a_vector_body_and_a_fold_inside_the_loop() {
    // Laplace on 8x8: long enough rows for the vector path, and a boundary
    // held at zero by the shifts' padding.
    let laplace = r#"{
        INPUT:◯ □ 8 8
        INPUT → U
        ((▷0U + ▽0U + ▷1U + ▽1U) / 4.0) ⇒ U
        U → =
    }"#;
    let input: Vec<f64> = (0..64).map(|i| ((i * 7) % 11) as f64 - 5.0).collect();
    let block = parse_rho_program(laplace).unwrap();
    let mut env: Env<f64> = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![8, 8], input.clone()));
    let (tau, cap) = (1e-9, 5000);
    let meant = interpret_with(&block, &env, &Options { tau, max_sweeps: cap })
        .unwrap()["OUTPUT"]
        .cells
        .clone();
    let so = compile_iterating("iter_laplace", laplace, tau, cap, true);
    let (out, sweeps, converged) = run_iterating(&so, &input, 64);
    assert_eq!(bits(&out), bits(&meant));
    assert!(converged && sweeps > 10, "sweeps {sweeps}, converged {converged}");
    // Everything relaxes towards the zero boundary.
    assert!(out.iter().all(|v| v.abs() < 1e-6), "{out:?}");

    // A fold inside the body: normalise by the total magnitude each round.
    // The buffer for the fold is reserved once, ahead of the loop.
    let normalise = r#"{
        INPUT:◯ □ 6 1
        INPUT → X
        (X / (□0 (◇+ (abs X)))) ⇒ X
        X → =
    }"#;
    let input = vec![3.0, -1.0, 4.0, -1.0, 5.0, -9.0];
    let block = parse_rho_program(normalise).unwrap();
    let mut env: Env<f64> = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![6, 1], input.clone()));
    let meant = interpret_with(&block, &env, &Options { tau: 1e-15, max_sweeps: 20 })
        .unwrap()["OUTPUT"]
        .cells
        .clone();
    let ir = LlvmCodeGen::new("iter_normalise_ir")
        .with_tau(1e-15)
        .with_max_sweeps(20)
        .generate_llvm_ir(&block)
        .unwrap();
    // One fold buffer in the body, reserved ahead of the loop rather than
    // allocated afresh on every round. (The body is emitted once and shared
    // by the entrypoints.)
    let with_args = ir
        .split("define internal void @rho_body")
        .nth(1)
        .and_then(|s| s.split("\n}\n").next())
        .unwrap();
    let fold_buffers = with_args
        .lines()
        .filter(|l| l.contains("fold") && l.contains("alloca"))
        .count();
    assert_eq!(fold_buffers, 1, "{with_args}");
    let loop_start = with_args.find("; Iterate").unwrap();
    let last_alloca = with_args.rfind("alloca").unwrap();
    assert!(last_alloca < loop_start, "every allocation precedes the loop:\n{with_args}");
    let so = compile_iterating("iter_normalise", normalise, 1e-15, 20, true);
    let (out, sweeps, converged) = run_iterating(&so, &input, 6);
    assert_eq!(bits(&out), bits(&meant));
    assert!(converged && sweeps <= 3, "sweeps {sweeps}");
    let total: f64 = out.iter().map(|v| v.abs()).sum();
    assert!((total - 1.0).abs() < 1e-12);
}

#[test]
fn test_iteration_at_single_precision_agrees_with_the_interpreter() {
    let b: Vec<f32> = vec![1.0, -2.0, 3.0, 0.5, -1.5, 2.0];
    let block = parse_rho_program(JACOBI_1D).unwrap();
    let mut env: Env<f32> = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![6, 1], b.clone()));
    let options = Options { tau: 1e-5, max_sweeps: 100 };
    let meant = interpret_with(&block, &env, &options).unwrap()["OUTPUT"]
        .cells
        .clone();

    let mut codegen = LlvmCodeGen::new("iter_f32")
        .with_tau(options.tau)
        .with_max_sweeps(options.max_sweeps)
        .with_precision(rho_lang::numeric::Precision::F32);
    let ir = codegen.generate_llvm_ir(&block).unwrap();
    let so_path = "target/iter_f32.so";
    assert!(codegen.compile_to_so(&ir, so_path).is_ok(), "{ir}");
    let lib = rho_lang::dl::Library::open(std::path::Path::new(so_path)).unwrap();
    let func: unsafe extern "C" fn(*const f32, *mut f32) =
        unsafe { lib.get("rho_kernel_exec_with_args").unwrap() };
    let mut out = vec![0.0f32; 6];
    unsafe { func(b.as_ptr(), out.as_mut_ptr()) };
    assert_eq!(
        out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        meant.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}

#[test]
fn test_a_program_that_iterates_needs_a_cap() {
    let block = parse_rho_program(JACOBI_1D).unwrap();
    let err = LlvmCodeGen::new("iter_no_cap").generate_llvm_ir(&block).unwrap_err();
    assert!(matches!(&err, HarmonyDisruption::LoweringErr { line: 4, .. }), "{err}");
    assert!(err.to_string().contains("--max-iter"), "{err}");

    // The cap and the tolerance are part of what the kernel computes, so the
    // artifact says what they were.
    let mut codegen = LlvmCodeGen::new("iter_meta").with_tau(0.001).with_max_sweeps(42);
    let ir = codegen.generate_llvm_ir(&block).unwrap();
    assert!(ir.contains("\\22iteration\\22:{\\22max_sweeps\\22:42,\\22tolerance\\22:0.001}"), "{ir}");
}

#[test]
fn test_a_kernel_without_iteration_reports_none() {
    let source = "{\n    INPUT:◯ □ 4 1\n    (INPUT + 1.0) → OUTPUT\n    OUTPUT → =\n}";
    let so = compile_iterating("iter_none", source, 0.0, 10, true);
    let (out, sweeps, converged) = run_iterating(&so, &[1.0, 2.0, 3.0, 4.0], 4);
    assert_eq!(out, vec![2.0, 3.0, 4.0, 5.0]);
    assert_eq!(sweeps, 0);
    assert!(converged);
}

// --------------------------------------------------------------------------
// Inner products of any fold over any operation, outer products of any
// operation, and an index generated by a scan: all of them expressible today
// with what lifting, broadcasting, folds and scans already give.
// --------------------------------------------------------------------------

#[test]
fn test_a_min_plus_product_is_a_shortest_path_step() {
    // D holds edge lengths (a large number where there is no edge) and one
    // min-plus square gives the shortest paths of at most two edges.
    let source = r#"{
        D:◯ □ 4 4 1
        E:◯ □ 1 4 4
        ◇<1 (D + E) → OUTPUT
        OUTPUT → =
    }"#;
    let big = 1000.0;
    #[rustfmt::skip]
    let d = vec![
        0.0, 3.0, big, 7.0,
        8.0, 0.0, 2.0, big,
        5.0, big, 0.0, 1.0,
        2.0, big, big, 0.0,
    ];
    let out = run_spaces(
        "min_plus",
        source,
        &[("D", d.clone()), ("E", d.clone()), ("OUTPUT", vec![0.0; 16])],
    );
    let mut expected = vec![0.0; 16];
    for i in 0..4 {
        for j in 0..4 {
            expected[i * 4 + j] = (0..4)
                .map(|k| d[i * 4 + k] + d[k * 4 + j])
                .fold(f64::INFINITY, f64::min);
        }
    }
    assert_eq!(out["OUTPUT"], expected);
    // 0 → 2 is 3 + 2 = 5 via node 1, where there was no direct edge.
    assert_eq!(out["OUTPUT"][2], 5.0);

    // And the fold over the same shape with × and > is max-times.
    let max_times = r#"{
        D:◯ □ 2 2 1
        E:◯ □ 1 2 2
        ◇>1 (D × E) → OUTPUT
        OUTPUT → =
    }"#;
    let out = run_spaces(
        "max_times",
        max_times,
        &[("D", vec![1.0, 2.0, 3.0, 4.0]), ("E", vec![5.0, 6.0, 7.0, 8.0]), ("OUTPUT", vec![0.0; 4])],
    );
    assert_eq!(out["OUTPUT"], vec![14.0, 16.0, 28.0, 32.0]);
}

#[test]
fn test_an_outer_product_takes_any_operation() {
    // □1A stretches A down the columns and □0B across the rows; whatever
    // operation joins them is applied to every pair.
    let source = r#"{
        A:◯ □ 3
        B:◯ □ 4
        (□1A - □0B) → OUTPUT
        OUTPUT → =
    }"#;
    let out = run_spaces(
        "outer_minus",
        source,
        &[("A", vec![10.0, 20.0, 30.0]), ("B", vec![1.0, 2.0, 3.0, 4.0]), ("OUTPUT", vec![0.0; 12])],
    );
    let expected: Vec<f64> = (0..3)
        .flat_map(|i| (0..4).map(move |j| [10.0, 20.0, 30.0][i] - [1.0, 2.0, 3.0, 4.0][j]))
        .collect();
    assert_eq!(out["OUTPUT"], expected);
}

#[test]
fn test_a_running_sum_of_ones_is_an_index() {
    // A scan over a grid of ones counts 1, 2, …, n along the axis it walks —
    // how an index was written before `⍳`, at the cost of a sweep.
    let source = r#"{
        INPUT:◯ □ 3 4
        (◈+ ((INPUT × 0.0) + 1.0)) → OUTPUT
        OUTPUT → =
    }"#;
    let out = run_spaces("iota_by_scan", source, &[("INPUT", vec![7.0; 12]), ("OUTPUT", vec![0.0; 12])]);
    assert_eq!(
        out["OUTPUT"],
        vec![1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0]
    );
    // Along axis 0 instead: the row number, counted from one.
    let rows = r#"{
        INPUT:◯ □ 3 4
        (◈+0 ((INPUT × 0.0) + 1.0)) → OUTPUT
        OUTPUT → =
    }"#;
    let out = run_spaces("iota_rows_by_scan", rows, &[("INPUT", vec![7.0; 12]), ("OUTPUT", vec![0.0; 12])]);
    assert_eq!(
        out["OUTPUT"],
        vec![1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0]
    );
}

// --------------------------------------------------------------------------
// The greater, the lesser and the residue: APL's dyadic ⌈ ⌊ |, element-wise.
// --------------------------------------------------------------------------

use rho_lang::ast::{BinaryOpKind, Expr};
use rho_lang::parser::parse_expr;

#[test]
fn test_max_min_and_residue_parse_with_their_aliases_and_precedence() {
    // `>.` and `<.` spell the greater and the lesser, after the fold glyphs
    // `◇>` and `◇<` that mean the same thing; `|` is itself.
    let block = parse_rho_program(
        "{\n    INPUT:◯ □ 4 1\n    ((INPUT >. 0.0) <. 1.0) → C\n    (3.0 | C) → =\n}",
    )
    .unwrap();
    let rho_lang::ast::Statement::Flow { src, .. } = &block.statements[1] else {
        panic!("a flow")
    };
    assert!(matches!(src, Expr::BinaryOp { op: BinaryOpKind::Min, .. }));
    let rho_lang::ast::Statement::Flow { src, .. } = &block.statements[2] else {
        panic!("a flow")
    };
    assert!(matches!(src, Expr::BinaryOp { op: BinaryOpKind::Residue, .. }));

    // Tighter than a sum, looser than a product.
    let e = parse_expr("A + B ⌈ C × D").unwrap();
    let Expr::BinaryOp { op: BinaryOpKind::Add, rhs, .. } = e else {
        panic!("{e:?}")
    };
    let Expr::BinaryOp { op: BinaryOpKind::Max, rhs, .. } = *rhs else {
        panic!("{rhs:?}")
    };
    assert!(matches!(*rhs, Expr::BinaryOp { op: BinaryOpKind::Mul, .. }));

    // A sign after any of them is a sign.
    let e = parse_expr("A ⌈ -1.0").unwrap();
    assert!(matches!(e, Expr::BinaryOp { op: BinaryOpKind::Max, .. }));
}

#[test]
fn test_max_min_and_residue_compute_as_apl_says_in_kernel_and_interpreter() {
    let input: Vec<f64> = vec![-7.5, -3.0, -0.5, 0.0, 0.5, 2.0, 7.0, 9.25];
    type Case = (&'static str, &'static str, fn(f64) -> f64);
    let cases: [Case; 6] = [
        ("relu", "(INPUT ⌈ 0.0) → =", |x| if x > 0.0 { x } else { 0.0 }),
        ("clamp", "((INPUT ⌊ 1.0) ⌈ -1.0) → =", |x| x.clamp(-1.0, 1.0)),
        // B modulo A, with the sign of A: 3 | -7.5 is 1.5, -3 | 7 is -2.
        ("residue", "(3.0 | INPUT) → =", |x| x - 3.0 * (x / 3.0).floor()),
        ("negative_modulus", "(-3.0 | INPUT) → =", |x| x - (-3.0) * (x / -3.0).floor()),
        // A zero modulus hands the right side through.
        ("zero_modulus", "((INPUT × 0.0) | INPUT) → =", |x| x),
        // The modulus taken from the grid, including 0.
        ("grid_modulus", "(INPUT | 5.0) → =", |x| if x == 0.0 { 5.0 } else { 5.0 - x * (5.0 / x).floor() }),
    ];
    for (name, body, expected) in cases {
        let source = format!("{{\n    INPUT:◯ □ 8 1\n    {body}\n}}");
        let block = parse_rho_program(&source).unwrap();
        let mut env: Env<f64> = Env::new();
        env.insert("INPUT".to_string(), Grid::from(vec![8, 1], input.clone()));
        let meant = interpret(&block, &env, 0.0).unwrap()["OUTPUT"].cells.clone();
        let want: Vec<f64> = input.iter().map(|x| expected(*x)).collect();
        assert_eq!(meant, want, "{name}: the interpreter");

        let out = run_kernel(&format!("apl_{name}"), &source, &input);
        assert_eq!(bits(&out[..8]), bits(&meant), "{name}: the kernel against the interpreter");
    }
}

#[test]
fn test_max_and_min_propagate_nan_and_order_the_zeros() {
    // IEEE maximum and minimum: a NaN on either side is the answer, and -0
    // orders below +0. The kernel and the interpreter agree bit for bit.
    let input = vec![f64::NAN, 1.0, -2.0, 0.0, -0.0, f64::NAN, 0.0, -0.0];
    let cases: [(&str, &str); 4] = [
        ("nan_left", "(INPUT ⌈ 0.0) → ="),
        ("nan_right", "(0.0 ⌊ INPUT) → ="),
        ("zero_max", "(INPUT ⌈ -0.0) → ="),
        ("zero_min", "(0.0 ⌊ INPUT) → ="),
    ];
    for (name, body) in cases {
        let source = format!("{{\n    INPUT:◯ □ 8 1\n    {body}\n}}");
        let block = parse_rho_program(&source).unwrap();
        let mut env: Env<f64> = Env::new();
        env.insert("INPUT".to_string(), Grid::from(vec![8, 1], input.clone()));
        let meant = interpret(&block, &env, 0.0).unwrap()["OUTPUT"].cells.clone();
        let out = run_kernel(&format!("apl_{name}"), &source, &input);
        for (i, (a, b)) in out[..8].iter().zip(&meant).enumerate() {
            assert!(
                (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits(),
                "{name} cell {i}: kernel {a:?} interpreter {b:?}"
            );
        }
        match name {
            "nan_left" | "nan_right" => assert!(meant[0].is_nan() && meant[5].is_nan()),
            "zero_max" => {
                // 0 ⌈ -0 and -0 ⌈ -0: +0 wins wherever it appears.
                assert_eq!(meant[3].to_bits(), 0.0f64.to_bits());
                assert_eq!(meant[4].to_bits(), (-0.0f64).to_bits());
            }
            _ => {
                // 0 ⌊ 0 is +0, 0 ⌊ -0 is -0.
                assert_eq!(meant[3].to_bits(), 0.0f64.to_bits());
                assert_eq!(meant[4].to_bits(), (-0.0f64).to_bits());
            }
        }
    }

    // The case the optimiser once folded wrong: a NaN through a minimum with
    // a boundary zero, then a mask.
    let source = "{\n    INPUT:◯ □ 4 1\n    INPUT → T1\n    (((▽T1) ⌊ T1) < (▽T1)) → =\n}";
    let nan = vec![f64::NAN; 4];
    let out = run_kernel("apl_folded_nan", source, &nan);
    assert!(out[..4].iter().all(|v| *v == 0.0), "{out:?}");
}

#[test]
fn test_the_intervals_know_max_min_and_residue() {
    // ReLU is never negative; a residue by a positive modulus is never
    // negative and never reaches the modulus.
    let report = analyze("{\n    INPUT:◯ □ 4 1\n    (INPUT ⌈ 0.0) → OUTPUT\n    ! (OUTPUT >= 0)\n    OUTPUT → =\n}");
    assert_eq!(report.constraints[0].verdict, rho_lang::solver::Verdict::Proved);
    assert_eq!(report.output_range.lo, 0.0);

    let report = analyze("{\n    INPUT:◯ □ 4 1\n    (2.0 | INPUT) → OUTPUT\n    ! (OUTPUT >= 0)\n    ! (OUTPUT <= 3.0)\n    OUTPUT → =\n}");
    assert_eq!(report.constraints[0].verdict, rho_lang::solver::Verdict::Proved);
    assert_eq!(report.constraints[1].verdict, rho_lang::solver::Verdict::Proved);

    // A clamp bounds both ends.
    let report = analyze("{\n    INPUT:◯ □ 4 1\n    ((INPUT ⌊ 1.0) ⌈ -1.0) → OUTPUT\n    OUTPUT → =\n}");
    assert_eq!((report.output_range.lo, report.output_range.hi), (-1.0, 1.0));
}

// --------------------------------------------------------------------------
// ⍳: the coordinate of each cell along an axis, from zero. What a program
// reaches for whenever a value depends on where its cell is.
// --------------------------------------------------------------------------

#[test]
fn test_index_counts_from_zero_along_an_axis() {
    let input: Vec<f64> = (0..12).map(|i| i as f64 * 10.0).collect();
    // Along the innermost axis with more than one cell, as ▷ and ◇ default.
    let out = run_kernel("iota_cols", "{\n    INPUT:◯ □ 3 4\n    (⍳INPUT) → =\n}", &input);
    assert_eq!(&out[..12], &[0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 2.0, 3.0, 0.0, 1.0, 2.0, 3.0]);
    // Along a named axis.
    let out = run_kernel("iota_rows", "{\n    INPUT:◯ □ 3 4\n    (⍳0INPUT) → =\n}", &input);
    assert_eq!(&out[..12], &[0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0]);
    // On a column, the trailing axis of length 1 is skipped.
    let out = run_kernel("iota_column", "{\n    INPUT:◯ □ 8 1\n    (⍳INPUT) → =\n}", &input[..8]);
    assert_eq!(&out[..8], &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
    // `#` spells it in ASCII, and a sign after it is a sign.
    let block = parse_rho_program("{\n    INPUT:◯ □ 3 4\n    (#0INPUT - -1.0) → =\n}").unwrap();
    let rho_lang::ast::Statement::Flow { src, .. } = &block.statements[1] else { panic!() };
    assert!(matches!(src, Expr::BinaryOp { op: BinaryOpKind::Sub, .. }));
    // Its operand is measured, not read: an expression's shape will do.
    let out = run_kernel("iota_expr", "{\n    INPUT:◯ □ 3 4\n    (⍳(INPUT + INPUT)) → =\n}", &input);
    assert_eq!(&out[..4], &[0.0, 1.0, 2.0, 3.0]);
}

#[test]
fn test_index_agrees_on_the_vector_path_and_under_broadcasting() {
    // Sixteen cells in a row: a vector body of four lanes, whose indices are
    // built per lane.
    let input: Vec<f64> = (0..16).map(|i| (i as f64 * 0.37).sin()).collect();
    let source = "{\n    INPUT:◯ □ 16 1\n    ((⍳INPUT × 2.0) - INPUT) → =\n}";
    let block = parse_rho_program(source).unwrap();
    let mut env: Env<f64> = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![16, 1], input.clone()));
    let meant = interpret(&block, &env, 0.0).unwrap()["OUTPUT"].cells.clone();
    let out = run_kernel("iota_vector", source, &input);
    assert_eq!(bits(&out[..16]), bits(&meant));
    assert_eq!(out[5], 10.0 - input[5]);

    // A column of row numbers stretched across a grid: the index follows the
    // operand's layout, so every cell of a row gets that row's number.
    let source = r#"{
        X:◯ □ 3 4
        Y:◯ □ 3 1
        (X + ⍳Y) → OUTPUT
        OUTPUT → =
    }"#;
    let x: Vec<f64> = (0..12).map(|i| i as f64).collect();
    let out = run_spaces("iota_broadcast", source, &[("X", x.clone()), ("Y", vec![0.0; 3]), ("OUTPUT", vec![0.0; 12])]);
    let expected: Vec<f64> = (0..12).map(|i| i as f64 + (i / 4) as f64).collect();
    assert_eq!(out["OUTPUT"], expected);
}

#[test]
fn test_index_writes_a_window_a_distance_and_a_vandermonde_matrix() {
    // A Hann window: symmetric, zero at the start, one in the middle.
    let source = "{\n    INPUT:◯ □ 16 1\n    (0.5 - (0.5 × (cos (0.39269908169872414 × ⍳INPUT)))) → =\n}";
    let block = parse_rho_program(source).unwrap();
    let mut env: Env<f64> = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![16, 1], vec![0.0; 16]));
    let meant = interpret(&block, &env, 0.0).unwrap()["OUTPUT"].cells.clone();
    let out = run_kernel("iota_hann", source, &[0.0; 16]);
    assert_eq!(bits(&out[..16]), bits(&meant));
    assert_eq!(out[0], 0.0);
    assert!((out[8] - 1.0).abs() < 1e-15);
    for k in 1..8 {
        assert!((out[k] - out[16 - k]).abs() < 1e-15, "k = {k}");
    }

    // The squared distance from the centre of a row of four.
    let out = run_kernel("iota_distance", "{\n    INPUT:◯ □ 4 1\n    ((⍳INPUT - 1.5) ^ 2) → =\n}", &[0.0; 4]);
    assert_eq!(&out[..4], &[2.25, 0.25, 0.25, 2.25]);

    // A Vandermonde matrix: each x raised to each column's power.
    let source = r#"{
        X:◯ □ 3
        K:◯ □ 4
        ((□1 X) ^ (□0 (⍳K))) → OUTPUT
        OUTPUT → =
    }"#;
    let out = run_spaces("iota_vandermonde", source, &[("X", vec![2.0, 3.0, 0.5]), ("K", vec![0.0; 4]), ("OUTPUT", vec![0.0; 12])]);
    assert_eq!(
        out["OUTPUT"],
        vec![1.0, 2.0, 4.0, 8.0, 1.0, 3.0, 9.0, 27.0, 1.0, 0.5, 0.25, 0.125]
    );
}

#[test]
fn test_a_whole_exponent_is_decided_by_spelling_not_by_value() {
    // `X ^ 2.0` is X × X. `X ^ Y` is a library power even where Y's cells
    // happen to be 2, in the kernel and in the interpreter alike; the
    // interpreter once decided by the value and could differ by an ulp.
    let x: Vec<f64> = vec![1.1, 2.3, -0.7, 9.9];
    let source = r#"{
        X:◯ □ 4
        Y:◯ □ 4
        (X ^ Y) → OUTPUT
        OUTPUT → =
    }"#;
    let block = parse_rho_program(source).unwrap();
    let mut env: Env<f64> = Env::new();
    env.insert("X".to_string(), Grid::from(vec![4], x.clone()));
    env.insert("Y".to_string(), Grid::from(vec![4], vec![2.0; 4]));
    let meant = interpret(&block, &env, 0.0).unwrap()["OUTPUT"].cells.clone();
    let out = run_spaces("pow_by_value", source, &[("X", x.clone()), ("Y", vec![2.0; 4]), ("OUTPUT", vec![0.0; 4])]);
    assert_eq!(bits(&out["OUTPUT"]), bits(&meant));

    let squared = run_kernel("pow_by_spelling", "{\n    INPUT:◯ □ 4 1\n    (INPUT ^ 2.0) → =\n}", &x);
    let by_multiplication: Vec<f64> = x.iter().map(|v| v * v).collect();
    assert_eq!(bits(&squared[..4]), bits(&by_multiplication));
}

#[test]
fn test_the_intervals_bound_an_index_by_its_axis() {
    let report = analyze("{\n    INPUT:◯ □ 3 4\n    (⍳INPUT) → OUTPUT\n    ! (OUTPUT >= 0)\n    ! (OUTPUT <= 3.0)\n    OUTPUT → =\n}");
    assert_eq!(report.constraints[0].verdict, rho_lang::solver::Verdict::Proved);
    assert_eq!(report.constraints[1].verdict, rho_lang::solver::Verdict::Proved);
    assert_eq!((report.output_range.lo, report.output_range.hi), (0.0, 3.0));

    let report = analyze("{\n    INPUT:◯ □ 3 4\n    (⍳0INPUT) → OUTPUT\n    OUTPUT → =\n}");
    assert_eq!((report.output_range.lo, report.output_range.hi), (0.0, 2.0));
}

// --------------------------------------------------------------------------
// ⌽: APL's rotate and reverse. Where a shift pads with zero at the end of an
// axis, a rotation wraps — a periodic boundary — and a reversal reads from
// the other end.
// --------------------------------------------------------------------------

#[test]
fn test_rotate_and_reverse_parse_with_their_axis_and_alias() {
    let block = parse_rho_program(
        "{\n    INPUT:◯ □ 3 4\n    (1 ⌽ INPUT) → A\n    (-2 ⌽0 INPUT) → B\n    (⌽INPUT) → C\n    (A + ⌽0C) → D\n    (D + 1 % INPUT) → =\n}",
    )
    .unwrap();
    let flows: Vec<&Expr> = block
        .statements
        .iter()
        .filter_map(|s| match s {
            rho_lang::ast::Statement::Flow { src, .. } => Some(src),
            _ => None,
        })
        .collect();
    assert!(matches!(flows[0], Expr::Rotate { by: 1, axis: None, .. }));
    assert!(matches!(flows[1], Expr::Rotate { by: -2, axis: Some(0), .. }));
    assert!(matches!(flows[2], Expr::Reverse { axis: None, .. }));
    // After an operator, ⌽ is the prefix reverse, not a rotation by `A +`.
    let Expr::BinaryOp { rhs, .. } = flows[3] else { panic!() };
    assert!(matches!(**rhs, Expr::Reverse { axis: Some(0), .. }));
    // And it binds tighter than the sum: D + (1 ⌽ INPUT). `%` spells it.
    let Expr::BinaryOp { op: BinaryOpKind::Add, rhs, .. } = flows[4] else { panic!() };
    assert!(matches!(**rhs, Expr::Rotate { by: 1, .. }));

    // The amount has to be a whole number written down.
    let err = parse_rho_program("{\n    INPUT:◯ □ 4 1\n    (INPUT ⌽ INPUT) → =\n}").unwrap_err();
    assert!(matches!(err, HarmonyDisruption::LoweringErr { line: 3, .. }), "{err}");
    let err = parse_rho_program("{\n    INPUT:◯ □ 4 1\n    (1.5 ⌽ INPUT) → =\n}").unwrap_err();
    assert!(matches!(err, HarmonyDisruption::LoweringErr { line: 3, .. }), "{err}");
}

#[test]
fn test_rotate_wraps_and_reverse_flips_in_kernel_and_interpreter() {
    let row: Vec<f64> = (0..8).map(|i| i as f64).collect();
    let cases: [(&str, &str, Vec<f64>); 5] = [
        ("rot_one", "(1 ⌽ INPUT) → =", vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 0.0]),
        ("rot_back", "(-1 ⌽ INPUT) → =", vec![7.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        // Ten around eight is two.
        ("rot_far", "(10 ⌽ INPUT) → =", vec![2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 0.0, 1.0]),
        ("rev", "(⌽INPUT) → =", vec![7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0, 0.0]),
        // A periodic second difference: zero everywhere on a ramp but where
        // the ring closes.
        ("ring", "(((1 ⌽ INPUT) + (-1 ⌽ INPUT)) - (2.0 × INPUT)) → =", vec![8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -8.0]),
    ];
    for (name, body, expected) in cases {
        let source = format!("{{\n    INPUT:◯ □ 8 1\n    {body}\n}}");
        let block = parse_rho_program(&source).unwrap();
        let mut env: Env<f64> = Env::new();
        env.insert("INPUT".to_string(), Grid::from(vec![8, 1], row.clone()));
        let meant = interpret(&block, &env, 0.0).unwrap()["OUTPUT"].cells.clone();
        assert_eq!(meant, expected, "{name}: the interpreter");
        let out = run_kernel(&format!("turn_{name}"), &source, &row);
        assert_eq!(&out[..8], &expected[..], "{name}: the kernel");
    }

    // Along a named axis of a grid: rows move, and reverse flips the rows.
    let grid: Vec<f64> = (0..12).map(|i| i as f64).collect();
    let out = run_kernel("turn_rows", "{\n    INPUT:◯ □ 3 4\n    (1 ⌽0 INPUT) → =\n}", &grid);
    assert_eq!(&out[..12], &[4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 0.0, 1.0, 2.0, 3.0]);
    let out = run_kernel("turn_rev_rows", "{\n    INPUT:◯ □ 3 4\n    (⌽0INPUT) → =\n}", &grid);
    assert_eq!(&out[..12], &[8.0, 9.0, 10.0, 11.0, 4.0, 5.0, 6.0, 7.0, 0.0, 1.0, 2.0, 3.0]);
    // The default axis of a grid is the innermost: each row rotates on its own.
    let out = run_kernel("turn_cols", "{\n    INPUT:◯ □ 3 4\n    (-1 ⌽ INPUT) → =\n}", &grid);
    assert_eq!(&out[..12], &[3.0, 0.0, 1.0, 2.0, 7.0, 4.0, 5.0, 6.0, 11.0, 8.0, 9.0, 10.0]);

    // Sixteen cells: the sweep would take the vector path, and a turn keeps
    // it scalar; the answer must not depend on that.
    let long: Vec<f64> = (0..16).map(|i| (i as f64 * 0.9).cos()).collect();
    let source = "{\n    INPUT:◯ □ 16 1\n    ((3 ⌽ INPUT) - (⌽INPUT)) → =\n}";
    let block = parse_rho_program(source).unwrap();
    let mut env: Env<f64> = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![16, 1], long.clone()));
    let meant = interpret(&block, &env, 0.0).unwrap()["OUTPUT"].cells.clone();
    let out = run_kernel("turn_long", source, &long);
    assert_eq!(bits(&out[..16]), bits(&meant));
    let ir = LlvmCodeGen::new("turn_plan").generate_llvm_ir(&block).unwrap();
    assert!(ir.contains("sweep 16 cells (scalar)"), "{ir}");
}

#[test]
fn test_a_turn_reads_a_declared_space_and_keeps_its_range() {
    // Like a shift, a turn addresses a space's own buffer.
    let block = parse_rho_program("{\n    INPUT:◯ □ 4 1\n    (1 ⌽ (INPUT + 1.0)) → =\n}").unwrap();
    let err = LlvmCodeGen::new("turn_computed").generate_llvm_ir(&block).unwrap_err();
    assert!(matches!(err, HarmonyDisruption::LoweringErr { line: 3, .. }), "{err}");

    // Whatever cell a turn reads is a cell of the same space, so its range
    // is the space's.
    let report = analyze("{\n    INPUT:◯ □ 4 1\n    (ind (INPUT > 0.0)) → M\n    ((2 ⌽ M) + (⌽M)) → OUTPUT\n    ! (OUTPUT >= 0)\n    ! (OUTPUT <= 2.0)\n    OUTPUT → =\n}");
    assert_eq!(report.constraints[0].verdict, rho_lang::solver::Verdict::Proved);
    assert_eq!(report.constraints[1].verdict, rho_lang::solver::Verdict::Proved);
}

#[test]
fn test_diffusion_on_a_ring_relaxes_to_the_mean() {
    let source = std::fs::read_to_string("examples/periodic.rho").unwrap();
    let block = parse_rho_program(&source).unwrap();
    let input: Vec<f64> = (0..256).map(|i| if i % 64 == 0 { 64.0 } else { 0.0 }).collect();
    let mean = input.iter().sum::<f64>() / 256.0;
    let mut env: Env<f64> = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![256, 1], input.clone()));
    let options = Options { tau: 1e-9, max_sweeps: 20_000 };
    let meant = interpret_with(&block, &env, &options).unwrap()["OUTPUT"].cells.clone();

    let so = compile_iterating("ring_diffusion", &source, options.tau, options.max_sweeps, true);
    let (out, sweeps, converged) = run_iterating(&so, &input, 256);
    assert_eq!(bits(&out), bits(&meant));
    assert!(converged, "sweeps {sweeps}");
    // A ring has no edge to lose heat through: everything ends at the mean.
    assert!(out.iter().all(|v| (v - mean).abs() < 1e-6), "{out:?}");
}

// --------------------------------------------------------------------------
// ⍴: APL's reshape. The cells in row-major order, read into a shape written
// down; a reinterpretation when the counts agree, and read round when not.
// --------------------------------------------------------------------------

#[test]
fn test_reshape_parses_a_literal_shape_and_binds_tightly() {
    let block = parse_rho_program(
        "{\n    INPUT:◯ □ 3 4\n    (4 3 ⍴ INPUT) → A\n    (2 2 3 \\ INPUT) → B\n    ((12 1 ⍴ A) + 12 1 ⍴ INPUT) → =\n}",
    )
    .unwrap();
    let flows: Vec<&Expr> = block
        .statements
        .iter()
        .filter_map(|s| match s {
            rho_lang::ast::Statement::Flow { src, .. } => Some(src),
            _ => None,
        })
        .collect();
    assert!(matches!(flows[0], Expr::Reshape { shape, .. } if shape == &[4, 3]));
    assert!(matches!(flows[1], Expr::Reshape { shape, .. } if shape == &[2, 2, 3]));
    let Expr::BinaryOp { op: BinaryOpKind::Add, rhs, .. } = flows[2] else { panic!() };
    assert!(matches!(&**rhs, Expr::Reshape { shape, .. } if shape == &[12, 1]));

    for bad in ["(INPUT ⍴ INPUT) → =", "(0 3 ⍴ INPUT) → =", "(2.5 ⍴ INPUT) → ="] {
        let err = parse_rho_program(&format!("{{\n    INPUT:◯ □ 3 4\n    {bad}\n}}")).unwrap_err();
        assert!(matches!(err, HarmonyDisruption::LoweringErr { line: 3, .. }), "{bad}: {err}");
    }
}

#[test]
fn test_reshape_reinterprets_or_reads_round_in_kernel_and_interpreter() {
    let grid: Vec<f64> = (0..12).map(|i| i as f64).collect();
    // The same twelve cells as a column: nothing moves.
    let out = run_kernel("reshape_flat", "{\n    INPUT:◯ □ 3 4\n    (12 1 ⍴ INPUT) → =\n}", &grid);
    assert_eq!(&out[..12], &grid[..]);
    // As 4x3, the new shape shows in what a shift along the last axis reads:
    // it stops every three cells, not every four.
    let block = parse_rho_program("{\n    INPUT:◯ □ 3 4\n    (4 3 ⍴ INPUT) → V\n    (▷V) → =\n}").unwrap();
    let mut env: Env<f64> = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![3, 4], grid.clone()));
    let meant = interpret(&block, &env, 0.0).unwrap()["OUTPUT"].cells.clone();
    assert_eq!(meant, vec![0.0, 0.0, 1.0, 0.0, 3.0, 4.0, 0.0, 6.0, 7.0, 0.0, 9.0, 10.0]);
    let out = run_kernel("reshape_shift", "{\n    INPUT:◯ □ 3 4\n    (4 3 ⍴ INPUT) → V\n    (▷V) → =\n}", &grid);
    assert_eq!(&out[..12], &meant[..]);

    // Reading round: two cells tiled six times; and a longer source cut short.
    let pair = vec![7.0, 9.0];
    let source = r#"{
        P:◯ □ 2
        (3 4 ⍴ P) → OUTPUT
        OUTPUT → =
    }"#;
    let out = run_spaces("reshape_round", source, &[("P", pair), ("OUTPUT", vec![0.0; 12])]);
    assert_eq!(out["OUTPUT"], vec![7.0, 9.0, 7.0, 9.0, 7.0, 9.0, 7.0, 9.0, 7.0, 9.0, 7.0, 9.0]);
    let source = r#"{
        G:◯ □ 3 4
        (5 ⍴ G) → OUTPUT
        OUTPUT → =
    }"#;
    let out = run_spaces("reshape_cut", source, &[("G", grid.clone()), ("OUTPUT", vec![0.0; 5])]);
    assert_eq!(out["OUTPUT"], vec![0.0, 1.0, 2.0, 3.0, 4.0]);

    // Sixteen cells reinterpreted: the vector path applies and agrees.
    let long: Vec<f64> = (0..16).map(|i| (i as f64 * 0.3).sin()).collect();
    let source = "{\n    INPUT:◯ □ 16 1\n    ((4 4 ⍴ INPUT) × 2.0) → =\n}";
    let block = parse_rho_program(source).unwrap();
    let mut env: Env<f64> = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![16, 1], long.clone()));
    let meant = interpret(&block, &env, 0.0).unwrap()["OUTPUT"].cells.clone();
    let out = run_kernel("reshape_vector", source, &long);
    assert_eq!(bits(&out[..16]), bits(&meant));
    let ir = LlvmCodeGen::new("reshape_plan").generate_llvm_ir(&block).unwrap();
    assert!(ir.contains("sweep 16 cells (scalar 0..0, 4-wide vector"), "a same-count reshape keeps the vector path:\n{ir}");
}

#[test]
fn test_reshape_makes_a_matrix_of_a_vector_and_keeps_the_range() {
    // A vector of twelve becomes the 3x4 matrix a fold can work on.
    let source = r#"{
        V:◯ □ 12
        (3 4 ⍴ V) → M
        (◇+1 M) → OUTPUT
        OUTPUT → =
    }"#;
    let v: Vec<f64> = (1..=12).map(|i| i as f64).collect();
    let out = run_spaces("reshape_rows", source, &[("V", v), ("OUTPUT", vec![0.0; 3])]);
    assert_eq!(out["OUTPUT"], vec![10.0, 26.0, 42.0]);

    // Whatever cell a reshape reads is a cell of the same space.
    let report = analyze("{\n    INPUT:◯ □ 4 1\n    (ind (INPUT > 0.0)) → M\n    (2 2 ⍴ M) → OUTPUT\n    ! (OUTPUT <= 1.0)\n    OUTPUT → =\n}");
    assert_eq!(report.constraints[0].verdict, rho_lang::solver::Verdict::Proved);
    assert_eq!((report.output_range.lo, report.output_range.hi), (0.0, 1.0));
}

// --------------------------------------------------------------------------
// ⍉: APL's transpose. Alone it reverses the axes; with a permutation written
// on the left, source axis k becomes result axis P[k].
// --------------------------------------------------------------------------

#[test]
fn test_transpose_parses_alone_or_with_a_permutation() {
    let block = parse_rho_program(
        "{\n    INPUT:◯ □ 3 4\n    (⍉INPUT) → A\n    (1 0 ⍉ INPUT) → B\n    (INPUT + 'B) → =\n}",
    )
    .unwrap();
    let flows: Vec<&Expr> = block
        .statements
        .iter()
        .filter_map(|s| match s {
            rho_lang::ast::Statement::Flow { src, .. } => Some(src),
            _ => None,
        })
        .collect();
    assert!(matches!(flows[0], Expr::Transpose { axes: None, .. }));
    assert!(matches!(flows[1], Expr::Transpose { axes: Some(p), .. } if p == &[1, 0]));
    let Expr::BinaryOp { op: BinaryOpKind::Add, rhs, .. } = flows[2] else { panic!() };
    assert!(matches!(**rhs, Expr::Transpose { axes: None, .. }));

    // Not a permutation of the operand's axes: an error with a line.
    for bad in ["(0 0 ⍉ INPUT) → =", "(0 ⍉ INPUT) → =", "(2 0 ⍉ INPUT) → =", "(INPUT ⍉ INPUT) → ="] {
        let err = parse_rho_program(&format!("{{\n    INPUT:◯ □ 3 4\n    {bad}\n}}")).unwrap_err();
        assert!(matches!(err, HarmonyDisruption::LoweringErr { line: 3, .. }), "{bad}: {err}");
    }
}

#[test]
fn test_transpose_moves_the_cells_in_kernel_and_interpreter() {
    let grid: Vec<f64> = (0..12).map(|i| i as f64).collect();
    // 3x4 becomes 4x3: column j of the source is row j of the result.
    let expected_t = vec![0.0, 4.0, 8.0, 1.0, 5.0, 9.0, 2.0, 6.0, 10.0, 3.0, 7.0, 11.0];
    for (name, body) in [("transpose", "(⍉INPUT) → ="), ("transpose_perm", "(1 0 ⍉ INPUT) → =")] {
        let source = format!("{{\n    INPUT:◯ □ 3 4\n    {body}\n}}");
        let block = parse_rho_program(&source).unwrap();
        let mut env: Env<f64> = Env::new();
        env.insert("INPUT".to_string(), Grid::from(vec![3, 4], grid.clone()));
        let meant = interpret(&block, &env, 0.0).unwrap();
        assert_eq!(meant["OUTPUT"].shape, vec![4, 3]);
        assert_eq!(meant["OUTPUT"].cells, expected_t, "{name}: interpreter");
        let out = run_kernel(name, &source, &grid);
        assert_eq!(&out[..12], &expected_t[..], "{name}: kernel");
    }

    // Rank 3: alone reverses every axis; `0 2 1` swaps the last two.
    let cube: Vec<f64> = (0..24).map(|i| i as f64).collect();
    let source = r#"{
        C:◯ □ 2 3 4
        (⍉C) → OUTPUT
        OUTPUT → =
    }"#;
    let out = run_spaces("transpose_cube", source, &[("C", cube.clone()), ("OUTPUT", vec![0.0; 24])]);
    // result[k][j][i] = C[i][j][k]: result shape 4 3 2.
    let mut expected = vec![0.0; 24];
    for i in 0..2 {
        for j in 0..3 {
            for k in 0..4 {
                expected[k * 6 + j * 2 + i] = cube[i * 12 + j * 4 + k];
            }
        }
    }
    assert_eq!(out["OUTPUT"], expected);
    let source = r#"{
        C:◯ □ 2 3 4
        (0 2 1 ⍉ C) → OUTPUT
        OUTPUT → =
    }"#;
    let out = run_spaces("transpose_swap", source, &[("C", cube.clone()), ("OUTPUT", vec![0.0; 24])]);
    // result[i][k][j] = C[i][j][k]: result shape 2 4 3.
    let mut expected = vec![0.0; 24];
    for i in 0..2 {
        for j in 0..3 {
            for k in 0..4 {
                expected[i * 12 + k * 3 + j] = cube[i * 12 + j * 4 + k];
            }
        }
    }
    assert_eq!(out["OUTPUT"], expected);
    let block = parse_rho_program(source).unwrap();
    let mut env: Env<f64> = Env::new();
    env.insert("C".to_string(), Grid::from(vec![2, 3, 4], cube.clone()));
    let meant = interpret(&block, &env, 0.0).unwrap()["OUTPUT"].clone();
    assert_eq!(meant.shape, vec![2, 4, 3]);
    assert_eq!(meant.cells, expected);

    // Sixteen cells: the sweep would vectorise; a transpose keeps it scalar
    // and the bits agree.
    let long: Vec<f64> = (0..16).map(|i| (i as f64 * 0.7).cos()).collect();
    let source = "{\n    INPUT:◯ □ 4 4\n    ((⍉INPUT) - INPUT) → =\n}";
    let block = parse_rho_program(source).unwrap();
    let mut env: Env<f64> = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![4, 4], long.clone()));
    let meant = interpret(&block, &env, 0.0).unwrap()["OUTPUT"].cells.clone();
    let out = run_kernel("transpose_long", source, &long);
    assert_eq!(bits(&out[..16]), bits(&meant));
    // Antisymmetric, as A - Aᵀ is.
    for i in 0..4 {
        for j in 0..4 {
            assert_eq!(out[i * 4 + j], -out[j * 4 + i]);
        }
    }
}

#[test]
fn test_transpose_writes_a_product_with_a_transposed_factor() {
    // A · Bᵀ for A of 2x3 and B of 4x3: the shared axis of A and ⍉B lined up
    // by lifts, then folded away.
    let source = r#"{
        A:◯ □ 2 3
        B:◯ □ 4 3
        (◇+1 ((□2 A) × (□0 (⍉B)))) → OUTPUT
        OUTPUT → =
    }"#;
    let a = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b: Vec<f64> = (0..12).map(|i| (i % 5) as f64 - 2.0).collect();
    let out = run_spaces("transpose_product", source, &[("A", a.clone()), ("B", b.clone()), ("OUTPUT", vec![0.0; 8])]);
    let mut expected = vec![0.0; 8];
    for i in 0..2 {
        for j in 0..4 {
            expected[i * 4 + j] = (0..3).map(|k| a[i * 3 + k] * b[j * 3 + k]).sum();
        }
    }
    assert_eq!(out["OUTPUT"], expected);

    // Whatever cell a transpose reads is a cell of the same space.
    let report = analyze("{\n    INPUT:◯ □ 3 4\n    (ind (INPUT > 0.0)) → M\n    (⍉M) → OUTPUT\n    ! (OUTPUT <= 1.0)\n    OUTPUT → =\n}");
    assert_eq!(report.constraints[0].verdict, rho_lang::solver::Verdict::Proved);
    assert_eq!((report.output_range.lo, report.output_range.hi), (0.0, 1.0));
}

// --------------------------------------------------------------------------
// ↑ and ↓: APL's take and drop along an axis. The count is written down, so
// the shape that results is known at compile time like every other shape.
// --------------------------------------------------------------------------

#[test]
fn test_take_and_drop_parse_with_a_literal_count_and_an_axis() {
    let block = parse_rho_program(
        "{\n    INPUT:◯ □ 3 4\n    (2 ↑ INPUT) → A\n    (-1 ↓0 INPUT) → B\n    (1 ^. INPUT) → C\n    (1 _.0 INPUT) → D\n    (C + 3 ↑ INPUT) → =\n}",
    )
    .unwrap();
    let flows: Vec<&Expr> = block
        .statements
        .iter()
        .filter_map(|s| match s {
            rho_lang::ast::Statement::Flow { src, .. } => Some(src),
            _ => None,
        })
        .collect();
    assert!(matches!(flows[0], Expr::Take { count: 2, axis: None, .. }));
    assert!(matches!(flows[1], Expr::Drop { count: -1, axis: Some(0), .. }));
    assert!(matches!(flows[2], Expr::Take { count: 1, axis: None, .. }));
    assert!(matches!(flows[3], Expr::Drop { count: 1, axis: Some(0), .. }));
    let Expr::BinaryOp { op: BinaryOpKind::Add, rhs, .. } = flows[4] else { panic!() };
    assert!(matches!(**rhs, Expr::Take { count: 3, .. }));

    // Nothing left, an axis it has not got, a count that is not a literal,
    // or no count at all: errors with a line.
    for bad in [
        "(4 ↓ INPUT) → =",
        "(-3 ↓0 INPUT) → =",
        "(2 ↑2 INPUT) → =",
        "(INPUT ↑ INPUT) → =",
        "(0 ↑ INPUT) → =",
        "(↑INPUT) → =",
    ] {
        let err = parse_rho_program(&format!("{{\n    INPUT:◯ □ 3 4\n    {bad}\n}}")).unwrap_err();
        assert!(matches!(err, HarmonyDisruption::LoweringErr { line: 3, .. }), "{bad}: {err}");
    }
}

#[test]
fn test_take_and_drop_keep_the_right_cells_in_kernel_and_interpreter() {
    let grid: Vec<f64> = (0..12).map(|i| i as f64).collect();
    let cases: [(&str, &str, Vec<usize>, Vec<f64>); 7] = [
        // Along the innermost axis: the first two, the last two of every row.
        ("take_two", "(2 ↑ INPUT) → =", vec![3, 2], vec![0.0, 1.0, 4.0, 5.0, 8.0, 9.0]),
        ("take_last", "(-2 ↑ INPUT) → =", vec![3, 2], vec![2.0, 3.0, 6.0, 7.0, 10.0, 11.0]),
        ("drop_one", "(1 ↓ INPUT) → =", vec![3, 3], vec![1.0, 2.0, 3.0, 5.0, 6.0, 7.0, 9.0, 10.0, 11.0]),
        ("drop_last", "(-1 ↓ INPUT) → =", vec![3, 3], vec![0.0, 1.0, 2.0, 4.0, 5.0, 6.0, 8.0, 9.0, 10.0]),
        // Along the rows.
        ("take_rows", "(2 ↑0 INPUT) → =", vec![2, 4], vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]),
        ("drop_rows", "(-2 ↓0 INPUT) → =", vec![1, 4], vec![0.0, 1.0, 2.0, 3.0]),
        // A take longer than the axis pads with zero, at the far end for a
        // positive count and at the near end for a negative one.
        ("overtake", "(6 ↑ INPUT) → =", vec![3, 6], vec![0.0, 1.0, 2.0, 3.0, 0.0, 0.0, 4.0, 5.0, 6.0, 7.0, 0.0, 0.0, 8.0, 9.0, 10.0, 11.0, 0.0, 0.0]),
    ];
    for (name, body, shape, expected) in cases {
        let source = format!("{{\n    INPUT:◯ □ 3 4\n    {body}\n}}");
        let block = parse_rho_program(&source).unwrap();
        let mut env: Env<f64> = Env::new();
        env.insert("INPUT".to_string(), Grid::from(vec![3, 4], grid.clone()));
        let meant = interpret(&block, &env, 0.0).unwrap()["OUTPUT"].clone();
        assert_eq!(meant.shape, shape, "{name}: shape");
        assert_eq!(meant.cells, expected, "{name}: interpreter");
        let out = run_spaces(&format!("td_{name}"), &source, &[("INPUT", grid.clone()), ("OUTPUT", vec![9.0; expected.len()])]);
        assert_eq!(out["OUTPUT"], expected, "{name}: kernel");
    }
    let out = run_kernel("td_undertake", "{\n    INPUT:◯ □ 4 1\n    (-6 ↑ INPUT) → =\n}", &[1.0, 2.0, 3.0, 4.0]);
    assert_eq!(&out[..6], &[0.0, 0.0, 1.0, 2.0, 3.0, 4.0]);

    // A forward difference without the boundary zero: a row of n gives n-1.
    let source = "{\n    INPUT:◯ □ 16 1\n    ((1 ↓ INPUT) - (-1 ↓ INPUT)) → =\n}";
    let long: Vec<f64> = (0..16).map(|i| (i as f64 * 0.5).sin()).collect();
    let block = parse_rho_program(source).unwrap();
    let mut env: Env<f64> = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![16, 1], long.clone()));
    let meant = interpret(&block, &env, 0.0).unwrap()["OUTPUT"].clone();
    assert_eq!(meant.shape, vec![15, 1]);
    let out = run_spaces("td_diff", source, &[("INPUT", long.clone()), ("OUTPUT", vec![0.0; 15])]);
    assert_eq!(bits(&out["OUTPUT"]), bits(&meant.cells));
    for i in 0..15 {
        assert_eq!(out["OUTPUT"][i], long[i + 1] - long[i]);
    }
}

#[test]
fn test_element_count_covers_an_output_larger_than_the_input() {
    // A take past the end, a reshape that reads round: the output has more
    // cells than the input, and a buffer sized to the input would be overrun.
    for (name, source, expected) in [
        ("count_overtake", "{\n    INPUT:◯ □ 4 1\n    (-6 ↑ INPUT) → =\n}", 6),
        ("count_reshape", "{\n    INPUT:◯ □ 2\n    (3 4 ⍴ INPUT) → =\n}", 12),
        ("count_plain", "{\n    INPUT:◯ □ 4 1\n    (INPUT + 1.0) → =\n}", 4),
        ("count_fold", "{\n    INPUT:◯ □ 3 4\n    (◇+1 INPUT) → =\n}", 12),
    ] {
        let block = parse_rho_program(source).unwrap();
        let mut codegen = LlvmCodeGen::new(name);
        let ir = codegen.generate_llvm_ir(&block).unwrap();
        assert_eq!(codegen.element_count(), expected, "{name}");
        assert!(ir.contains(&format!("ret i64 {expected}")), "{name}:\n{ir}");
    }
}

#[test]
fn test_take_keeps_a_range_and_an_overtake_admits_zero() {
    // Cells taken from a [0,1] space stay in [0,1]; a take past the end can
    // read a padding zero, which is inside that range anyway.
    let report = analyze("{\n    INPUT:◯ □ 4 1\n    (ind (INPUT > 0.0)) → M\n    ((2 ↑ M) + 1.0) → OUTPUT\n    ! (OUTPUT > 0.5)\n    OUTPUT → =\n}");
    assert_eq!(report.constraints[0].verdict, rho_lang::solver::Verdict::Proved);
    // [1, 2], widened by the rounding of the sum.
    assert!((report.output_range.lo - 1.0).abs() < 1e-12 && (report.output_range.hi - 2.0).abs() < 1e-12, "{:?}", report.output_range);

    // A padded take of a space bounded away from zero cannot be: the range
    // grows to include the zero.
    let report = analyze("{\n    INPUT:◯ □ 4 1\n    ((ind (INPUT > 0.0)) + 1.0) → M\n    (6 ↑ M) → OUTPUT\n    ! (OUTPUT >= 1.0)\n    OUTPUT → =\n}");
    assert_ne!(report.constraints[0].verdict, rho_lang::solver::Verdict::Proved);
    assert_eq!(report.output_range.lo, 0.0);
}

// --------------------------------------------------------------------------
// Functions: a named block with parameters, expanded at each call. A body
// is one expression or flows ending in `→ =`; it sees its parameters, 𝜏 and
// constants; definitions come before their use.
// --------------------------------------------------------------------------

fn kernel_and_interpreter(name: &str, source: &str, inputs: &[(&str, Vec<usize>, Vec<f64>)]) -> (Vec<f64>, Vec<f64>) {
    let block = parse_rho_program(source).unwrap();
    let mut env: Env<f64> = Env::new();
    for (space, shape, data) in inputs {
        env.insert(space.to_string(), Grid::from(shape.clone(), data.clone()));
    }
    let meant = interpret(&block, &env, 0.0).unwrap()["OUTPUT"].cells.clone();
    let supplied: Vec<(&str, Vec<f64>)> = inputs.iter().map(|(s, _, d)| (*s, d.clone())).collect();
    let mut all = supplied;
    all.push(("OUTPUT", vec![0.0; meant.len()]));
    let out = run_spaces(name, source, &all);
    (out["OUTPUT"].clone(), meant)
}

#[test]
fn test_a_function_with_an_expression_body_expands_at_the_call() {
    let source = r#"
smooth:{ X ((▷X + X + ▽X) / 3.0) }
{
    INPUT:◯ □ 8 1
    ((smooth INPUT) + (smooth (INPUT × 2.0))) → =
}"#;
    let input: Vec<f64> = (0..8).map(|i| (i as f64 * 0.9).sin()).collect();
    let (out, meant) = kernel_and_interpreter("fn_expr", source, &[("INPUT", vec![8, 1], input.clone())]);
    assert_eq!(bits(&out), bits(&meant));
    // By hand: the three-point mean of X plus that of 2X, zero past the ends.
    let at = |v: &[f64], i: i64| if !(0..8).contains(&i) { 0.0 } else { v[i as usize] };
    let doubled: Vec<f64> = input.iter().map(|v| v * 2.0).collect();
    for i in 0..8 {
        let s = |v: &[f64]| (at(v, i - 1) + at(v, i) + at(v, i + 1)) / 3.0;
        assert_eq!(out[i as usize], s(&input) + s(&doubled), "cell {i}");
    }

    // A function may use one defined above it, and a call takes several
    // arguments one after another.
    let source = r#"
smooth:{ X ((▷X + X + ▽X) / 3.0) }
twice:{ X (smooth (smooth X)) }
blend:{ A B W ((A × W) + (B × (1.0 - W))) }
{
    INPUT:◯ □ 8 1
    (blend (twice INPUT) INPUT 0.25) → =
}"#;
    let (out, meant) = kernel_and_interpreter("fn_nested", source, &[("INPUT", vec![8, 1], input.clone())]);
    assert_eq!(bits(&out), bits(&meant));
}

#[test]
fn test_a_function_with_flows_keeps_each_calls_locals_apart() {
    let source = r#"
norm:{ V
    (V × V) → SQ
    (◇+ SQ) → S
    (S ^ 0.5) → =
}
{
    INPUT:◯ □ 4 1
    ((norm INPUT) + (norm (INPUT × 2.0))) → =
}"#;
    let input = vec![1.0, 2.0, 3.0, 4.0];
    let (out, meant) = kernel_and_interpreter("fn_flows", source, &[("INPUT", vec![4, 1], input)]);
    assert_eq!(bits(&out), bits(&meant));
    assert!((out[0] - 3.0 * 30f64.sqrt()).abs() < 1e-12, "{out:?}");

    // The two calls' locals are distinct spaces, internal to the kernel.
    let block = parse_rho_program(source).unwrap();
    let mut codegen = LlvmCodeGen::new("fn_flows_meta");
    codegen.generate_llvm_ir(&block).unwrap();
    let names: Vec<&String> = codegen.space_shapes.keys().collect();
    assert!(names.iter().any(|n| n.as_str() == "norm·1·SQ"), "{names:?}");
    assert!(names.iter().any(|n| n.as_str() == "norm·2·SQ"), "{names:?}");
    assert_eq!(codegen.role_of("norm·1·S"), "internal");
    // The expanded statements remember where they came from.
    assert!(block.origins.iter().flatten().any(|o| o.function == "norm" && o.body_line == 3));
}

#[test]
fn test_a_function_body_sees_only_its_parameters() {
    let source = "\nleak:{ X (X + INPUT) }\n{\n    INPUT:◯ □ 4 1\n    (leak INPUT) → =\n}";
    let err = parse_rho_program(source).unwrap_err();
    assert!(matches!(err, HarmonyDisruption::LoweringErr { line: 2, .. }), "{err}");
    assert!(err.to_string().contains("not visible inside `leak`"), "{err}");

    // Nor may it write to a parameter or reach for the loop glyph.
    let source = "\nbad:{ X\n    (X + 1.0) → X\n    X → =\n}\n{\n    INPUT:◯ □ 4 1\n    (bad INPUT) → =\n}";
    let err = parse_rho_program(source).unwrap_err();
    assert!(err.to_string().contains("writes to its parameter"), "{err}");
    let source = "\nloopy:{ X\n    X → T\n    (T / 2.0) ⇒ T\n    T → =\n}\n{\n    INPUT:◯ □ 4 1\n    (loopy INPUT) → =\n}";
    let err = parse_rho_program(source).unwrap_err();
    assert!(err.to_string().contains("not allowed yet"), "{err}");
}

#[test]
fn test_definitions_come_first_which_rules_out_recursion() {
    // Calling itself: the name is not defined while its body is read.
    let source = "\nagain:{ X (again X) }\n{\n    INPUT:◯ □ 4 1\n    (again INPUT) → =\n}";
    let err = parse_rho_program(source).unwrap_err();
    assert!(err.to_string().contains("not a function defined above"), "{err}");
    // Mutual recursion needs a forward reference, which there is not.
    let source = "\nping:{ X (pong X) }\npong:{ X (ping X) }\n{\n    INPUT:◯ □ 4 1\n    (ping INPUT) → =\n}";
    let err = parse_rho_program(source).unwrap_err();
    assert!(err.to_string().contains("`pong` is not a function defined above"), "{err}");
    // And a definition after the program began is refused.
    let source = "{\n    INPUT:◯ □ 4 1\n    (late INPUT) → =\n}\nlate:{ X (X + 1.0) }";
    let err = parse_rho_program(source).unwrap_err();
    assert!(err.to_string().contains("defined after the program began"), "{err}");
    // An unknown word applied to something says what it is.
    let source = "{\n    INPUT:◯ □ 4 1\n    (smoothe INPUT) → =\n}";
    let err = parse_rho_program(source).unwrap_err();
    assert!(matches!(err, HarmonyDisruption::LoweringErr { line: 3, .. }), "{err}");
    assert!(err.to_string().contains("`smoothe` is not a function"), "{err}");
}

#[test]
fn test_a_call_takes_its_arguments_one_after_another() {
    let two = "\nblend:{ A B ((A + B) / 2.0) }\n";
    // The wrong number of arguments, and the hint about parentheses.
    let err = parse_rho_program(&format!("{two}{{\n    INPUT:◯ □ 4 1\n    (blend INPUT) → =\n}}")).unwrap_err();
    assert!(err.to_string().contains("takes 2 argument(s), not 1"), "{err}");
    let err = parse_rho_program(&format!("{two}{{\n    INPUT:◯ □ 4 1\n    (blend INPUT INPUT INPUT) → =\n}}")).unwrap_err();
    assert!(err.to_string().contains("parentheses"), "{err}");
    // A sum after the arguments is added to the call, not passed to it.
    let block = parse_rho_program(&format!("{two}{{\n    INPUT:◯ □ 4 1\n    (blend INPUT INPUT + 1.0) → =\n}}")).unwrap();
    let rho_lang::ast::Statement::Flow { src, .. } = &block.statements[1] else { panic!() };
    assert!(matches!(src, Expr::BinaryOp { op: BinaryOpKind::Add, .. }), "{src:?}");
    // A call binds tighter than the arithmetic around it.
    let block = parse_rho_program(&format!("{two}{{\n    INPUT:◯ □ 4 1\n    (1.0 + blend INPUT (INPUT × 2.0)) → =\n}}")).unwrap();
    let mut env: Env<f64> = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![4, 1], vec![2.0, 4.0, 6.0, 8.0]));
    let meant = interpret(&block, &env, 0.0).unwrap()["OUTPUT"].cells.clone();
    assert_eq!(meant, vec![4.0, 7.0, 10.0, 13.0]);

    // The parameters end where a name repeats, so `id:{ X X }` is the
    // identity; a one-line body that begins with a name nobody has seen is
    // read as one more parameter and leaves no body.
    let block = parse_rho_program("\nid:{ X X }\n{\n    INPUT:◯ □ 4 1\n    (id INPUT) → =\n}").unwrap();
    assert_eq!(block.statements.len(), 2);
    let err = parse_rho_program("\nid:{ X Y }\n{\n    INPUT:◯ □ 4 1\n    (id INPUT) → =\n}").unwrap_err();
    assert!(err.to_string().contains("parenthesised"), "{err}");
}

#[test]
fn test_an_error_inside_a_function_names_the_body_and_the_call() {
    // Shapes that cannot meet, inside `pair`, reached from line 6.
    let source = "\npair:{ X Y (X + Y) }\n{\n    INPUT:◯ □ 4 1\n    AUX:◯ □ 3 1\n    (pair INPUT AUX) → =\n}";
    let err = parse_rho_program(source).unwrap_err();
    let HarmonyDisruption::InFunction { function, defined, line, inner } = &err else {
        panic!("{err}")
    };
    assert_eq!((function.as_str(), *defined, *line), ("pair", 2, 6));
    assert!(matches!(**inner, HarmonyDisruption::DimensionErr { .. }), "{inner}");
    let rendered = err.render(source);
    assert!(rendered.contains("pair:{ X Y (X + Y) }"), "{rendered}");
    assert!(rendered.contains("(pair INPUT AUX) → ="), "{rendered}");
    assert!(rendered.contains("expanded from the call to `pair` at line 6"), "{rendered}");
    assert_eq!(err.line(), Some(6));
}

#[test]
fn test_a_function_can_be_the_body_of_a_fixed_point() {
    // An expression body with names as arguments inlines into the loop.
    let source = r#"
relax:{ U ((▷U + ▽U) / 4.0) }
{
    INPUT:◯ □ 6 1
    INPUT → X
    ((INPUT - (relax X)) + (relax X)) → Y
    ((INPUT / 4.0) - (relax X)) ⇒ X
    X → =
}"#;
    let block = parse_rho_program(source).unwrap();
    let b: Vec<f64> = vec![1.0, -2.0, 3.0, 0.5, -1.5, 2.0];
    let mut env: Env<f64> = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![6, 1], b.clone()));
    let options = Options { tau: 1e-12, max_sweeps: 500 };
    let meant = interpret_with(&block, &env, &options).unwrap()["OUTPUT"].cells.clone();
    let so = compile_iterating("fn_fixed_point", source, options.tau, options.max_sweeps, true);
    let (out, _, converged) = run_iterating(&so, &b, 6);
    assert!(converged);
    assert_eq!(bits(&out), bits(&meant));
    // It is Jacobi again: 4x + x[i-1] + x[i+1] = b.
    for i in 0..6 {
        let left = if i == 0 { 0.0 } else { out[i - 1] };
        let right = if i == 5 { 0.0 } else { out[i + 1] };
        assert!((4.0 * out[i] + left + right - b[i]).abs() < 1e-10);
    }

    // The same step as a body of flows: its flows become the loop's prelude,
    // run on every round before the update, and the bits are the same.
    let source = r#"
step:{ U
    (▷U + ▽U) → S
    (S / 4.0) → =
}
{
    INPUT:◯ □ 6 1
    INPUT → X
    ((INPUT / 4.0) - (step X)) ⇒ X
    X → =
}"#;
    let block = parse_rho_program(source).unwrap();
    let as_flows = interpret_with(&block, &env, &options).unwrap()["OUTPUT"].cells.clone();
    assert_eq!(bits(&as_flows), bits(&meant));
    let so = compile_iterating("fn_fixed_point_flows", source, options.tau, options.max_sweeps, true);
    let (out, _, converged) = run_iterating(&so, &b, 6);
    assert!(converged);
    assert_eq!(bits(&out), bits(&meant));
}

#[test]
fn test_a_read_of_another_cell_is_not_the_other_factor_of_a_square() {
    // difftest, seed 424242: `X > (⌽X × X)` was claimed non-negative, because
    // the reversed read expanded to the very same symbol as X and the
    // product was taken for a square. A reversal, a rotation, a reshape or
    // a transpose is some other cell: its range is X's, its identity is not.
    let not_a_square = analyze(
        r#"{
        INPUT:◯ □ 3 4
        INPUT → T
        (INPUT > ((⌽T) × T)) → OUTPUT
        ! (OUTPUT >= 0)
        OUTPUT → =
    }"#,
    );
    assert!(!matches!(not_a_square.constraints[0].verdict, Verdict::Proved), "{:?}", not_a_square.constraints[0]);
    let rotated = analyze(
        r#"{
        INPUT:◯ □ 12
        INPUT → T
        ((1 ⌽ T) × T) → OUTPUT
        ! (OUTPUT >= 0)
        OUTPUT → =
    }"#,
    );
    assert!(!matches!(rotated.constraints[0].verdict, Verdict::Proved), "{:?}", rotated.constraints[0]);
    // The same other cell twice is a square.
    let square = analyze(
        r#"{
        INPUT:◯ □ 3 4
        INPUT → T
        ((⌽T) × (⌽T)) → OUTPUT
        ! (OUTPUT >= 0)
        OUTPUT → =
    }"#,
    );
    assert_eq!(square.constraints[0].verdict, Verdict::Proved, "{:?}", square.constraints[0]);
    // And the run agrees with the interpreter either way.
    let source = r#"{
        INPUT:◯ □ 3 4
        INPUT → T
        (INPUT > ((⌽T) × T)) → =
    }"#;
    let input: Vec<f64> = vec![1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0, 9.0, -1.5, 2.5, -3.5];
    let (out, meant) = kernel_and_interpreter("not_square", source, &[("INPUT", vec![3, 4], input)]);
    assert_eq!(bits(&out), bits(&meant));
    assert!(out.iter().any(|v| *v < 0.0), "{out:?}");
}

#[test]
fn test_index_by_value_reads_the_cell_the_data_names() {
    // `I ⌷ X`: the cell of X at the position each cell of I names, floored;
    // zero for a position X has not got — negative, past the end, NaN, inf.
    let source = r#"{
        INPUT:◯ □ 8 1
        TABLE:◯ □ 4
        (INPUT ⌷ TABLE) → =
    }"#;
    let positions = vec![0.0, 1.5, 3.0, 4.0, -1.0, f64::NAN, 2.9999, 1e300];
    let table = vec![10.0, 20.0, 30.0, 40.0];
    let (out, meant) = kernel_and_interpreter(
        "gather_basic",
        source,
        &[("INPUT", vec![8, 1], positions.clone()), ("TABLE", vec![4], table.clone())],
    );
    assert_eq!(bits(&out), bits(&meant));
    assert_eq!(out, vec![10.0, 20.0, 40.0, 0.0, 0.0, 0.0, 30.0, 0.0]);

    // A position built from the coordinates: the transpose of a 3x3, cell
    // (i, j) reading cell (j, i), against `⍉`. The ASCII spelling is `~`.
    let source = r#"{
        INPUT:◯ □ 3 3
        (((⍳1 INPUT) × 3.0) + (⍳0 INPUT)) → POS
        (POS ~ INPUT) → BY_INDEX
        (BY_INDEX - (⍉INPUT)) → =
    }"#;
    let grid: Vec<f64> = (0..9).map(|i| (i as f64 * 1.7).cos()).collect();
    let (out, meant) = kernel_and_interpreter("gather_transpose", source, &[("INPUT", vec![3, 3], grid)]);
    assert_eq!(bits(&out), bits(&meant));
    assert!(out.iter().all(|v| *v == 0.0), "{out:?}");

    // A lookup table applied to a grid: the positions come from the data,
    // the table from a second input, and the result has the grid's shape.
    let source = r#"{
        INPUT:◯ □ 4 4
        TABLE:◯ □ 16
        ((INPUT × 16.0) ⌷ TABLE) → =
    }"#;
    let values: Vec<f64> = (0..16).map(|i| i as f64 / 16.0 + 0.01).collect();
    let curve: Vec<f64> = (0..16).map(|i| (i as f64 / 15.0).powf(2.2)).collect();
    let (out, meant) = kernel_and_interpreter(
        "gather_lut",
        source,
        &[("INPUT", vec![4, 4], values.clone()), ("TABLE", vec![16], curve.clone())],
    );
    assert_eq!(bits(&out), bits(&meant));
    for i in 0..16 {
        assert_eq!(out[i], curve[i], "cell {i}");
    }

    // The right side is a space's name; a computed value has no place.
    let err = parse_rho_program("{\n    INPUT:◯ □ 4\n    (INPUT ⌷ (INPUT + 1.0)) → =\n}").unwrap_err();
    assert!(err.to_string().contains("space's name"), "{err}");

    // The analysis: the value is some cell of the space or zero, so a claim
    // that holds of the space and of zero is proved, and one zero breaks is
    // not.
    let report = analyze(
        r#"{
        INPUT:◯ □ 4
        (INPUT × INPUT) → SQ
        ((INPUT × 2.0) ⌷ SQ) → OUTPUT
        ! (OUTPUT >= 0)
        OUTPUT → =
    }"#,
    );
    assert_eq!(report.constraints[0].verdict, Verdict::Proved, "{:?}", report.constraints[0]);
    let report = analyze(
        r#"{
        INPUT:◯ □ 4
        ((INPUT × INPUT) + 1.0) → SQ
        ((INPUT × 2.0) ⌷ SQ) → OUTPUT
        ! (OUTPUT >= 1)
        OUTPUT → =
    }"#,
    );
    assert!(!matches!(report.constraints[0].verdict, Verdict::Proved), "{:?}", report.constraints[0]);
}

#[test]
fn test_roll_is_a_hash_of_the_cell_in_the_unit_interval() {
    // `?X` is a number in [0, 1) from X's bits: the same on the kernel, the
    // interpreter, the vector and the scalar path; different where X is.
    let source = r#"{
        INPUT:◯ □ 4096
        (?INPUT) → =
    }"#;
    let seeds: Vec<f64> = (0..4096).map(|i| i as f64).collect();
    let (out, meant) = kernel_and_interpreter("roll_basic", source, &[("INPUT", vec![4096], seeds.clone())]);
    assert_eq!(bits(&out), bits(&meant));
    assert!(out.iter().all(|v| (0.0..1.0).contains(v)), "not in [0, 1)");
    let mean = out.iter().sum::<f64>() / 4096.0;
    assert!((mean - 0.5).abs() < 0.03, "mean {mean}");
    let mut sorted = out.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    sorted.dedup();
    assert_eq!(sorted.len(), 4096, "the rolls of 4096 different seeds all differ");
    // Seeds a whole apart are unrelated: no run of rising values.
    let rising = out.windows(2).filter(|w| w[1] > w[0]).count();
    assert!((1800..2300).contains(&rising), "{rising} rising pairs of 4095");
    // Scalar and vector lowering agree bit for bit.
    let scalar = run_variant("roll_scalar", source, &seeds, false);
    let vector = run_variant("roll_simd", source, &seeds, true);
    assert_eq!(bits(&scalar), bits(&vector));
    assert_eq!(bits(&scalar), bits(&meant));

    // A NaN hashes as one value however it was made; a seed an input moves
    // gives a different field for every value of the input.
    let source = r#"{
        INPUT:◯ □ 8
        ((INPUT / INPUT) + 0.0) → Q
        ((?Q) + (?((⍳0 INPUT) + INPUT))) → =
    }"#;
    let input = vec![0.0, 0.0, 1.0, 2.0, 3.0, 0.0, 4.0, 5.0];
    let (out, meant) = kernel_and_interpreter("roll_nan", source, &[("INPUT", vec![8], input)]);
    assert_eq!(bits(&out), bits(&meant));

    // The analysis knows the range: a roll is in [0, 1].
    let report = analyze(
        r#"{
        INPUT:◯ □ 4
        ((?INPUT) × 2.0) → OUTPUT
        ! (OUTPUT >= 0)
        ! (OUTPUT <= 2)
        OUTPUT → =
    }"#,
    );
    assert!(report.constraints.iter().all(|c| c.verdict == Verdict::Proved), "{:?}", report.constraints);
}

#[test]
fn test_monadic_floor_and_ceiling() {
    // `⌊X` and `⌈X` with nothing on the left, as in APL; with something on
    // the left they are still the lesser and the greater.
    let source = r#"{
        INPUT:◯ □ 6
        AUX:◯ □ 6
        ((⌊INPUT) + (⌈INPUT) + (INPUT ⌊ ⌈AUX) + (⌊(INPUT + AUX))) → =
    }"#;
    let a = vec![1.5, -1.5, 2.0, -0.25, 1e10, 0.999];
    let b = vec![0.2, 0.7, -3.1, 4.0, -1e10, 0.0];
    let (out, meant) = kernel_and_interpreter(
        "floor_ceil",
        source,
        &[("INPUT", vec![6], a.clone()), ("AUX", vec![6], b.clone())],
    );
    assert_eq!(bits(&out), bits(&meant));
    for i in 0..6 {
        let expect = a[i].floor() + a[i].ceil() + a[i].min(b[i].ceil()) + (a[i] + b[i]).floor();
        assert_eq!(out[i], expect, "cell {i}");
    }
    // The ASCII spellings of the glyphs serve as prefixes too.
    let ascii = "{\n    INPUT:◯ □ 6\n    ((<.INPUT) + (>.INPUT)) → =\n}";
    let (out, meant) = kernel_and_interpreter("floor_ceil_ascii", ascii, &[("INPUT", vec![6], a.clone())]);
    assert_eq!(bits(&out), bits(&meant));
    assert_eq!(out[0], 1.0 + 2.0);
    // Their intervals are exact.
    let report = analyze(
        r#"{
        INPUT:◯ □ 4
        ((INPUT × INPUT) + 0.5) → SQ
        (⌊SQ) → OUTPUT
        ! (OUTPUT >= 0)
        OUTPUT → =
    }"#,
    );
    assert_eq!(report.constraints[0].verdict, Verdict::Proved, "{:?}", report.constraints[0]);
}

// --------------------------------------------------------------------------
// The program as a circuit: a SystemVerilog streaming pipeline, one cell per
// clock, simulated with Verilator and held to the interpreter bit for bit.
// Needs `verilator` on the path or in $VERILATOR; skipped without it.
// --------------------------------------------------------------------------

fn verilator_available() -> bool {
    std::process::Command::new(rho_lang::codegen::sv::verilator())
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

#[test]
fn test_the_circuit_takes_a_comparisons_truth_for_ind() {
    if !verilator_available() {
        eprintln!("verilator not found: circuit test skipped");
        return;
    }
    // A comparison that holds where its left side is 0: its mask is 0 there,
    // its truth 1. `ind` must give the truth, in `real` and in fixed point.
    let source = "{\n    INPUT:◯ □ 3 4\n    ((ind (INPUT < 1.0)) + (ind (INPUT <= 0.0)) + (ind (INPUT == 0.0)) + (ind (INPUT >= 0.0)) + (ind (INPUT > 1.0))) → =\n}";
    let block = parse_rho_program(source).unwrap();
    let input: Vec<f64> = (0..12).map(|i| (i % 3) as f64).collect();
    let mut env: Env<f64> = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![3, 4], input.clone()));
    let meant = interpret(&block, &env, 0.0).unwrap()["OUTPUT"].cells.clone();
    assert_eq!(meant[0], 4.0, "a zero: < 1, <= 0, == 0 and >= 0 hold");
    use rho_lang::codegen::sv::{emit, simulate, Numbers};
    for (name, numbers) in [("real", Numbers::Real), ("fixed", Numbers::Fixed { width: 32, frac: 16 })] {
        let circuit = emit(&block, 0.0, None, numbers).unwrap();
        let dir = format!("target/sv_truth_{name}");
        let run = simulate(&circuit, std::path::Path::new(&dir), std::slice::from_ref(&input)).unwrap();
        assert_eq!(bits(&run.output), bits(&meant), "{name}");
    }
}

#[test]
fn test_the_circuit_gives_the_interpreters_bits_one_cell_per_clock() {
    if !verilator_available() {
        eprintln!("verilator not found: circuit test skipped");
        return;
    }
    // Shifts along both axes (a tap one cell and one line away), coordinates,
    // masks, the greater, the residue, a whole power, named functions, the
    // roll and the floor, through two chained flows.
    let source = r#"{
        INPUT:◯ □ 6 8
        ((▷0INPUT + ▽0INPUT + ▷1INPUT + ▽1INPUT) / 4.0) → M
        ((M - INPUT) ^ 2) → D
        ((D > 0.01) + ((⍳1 INPUT) ⌈ (3.0 | (⍳0 INPUT))) + (⌊((?INPUT) × 4.0)) + (abs (sin M)) + (ind (D < M))) → =
    }"#;
    let block = parse_rho_program(source).unwrap();
    let input: Vec<f64> = (0..48).map(|i| ((i as f64) * 0.7).sin() * 3.0).collect();
    let mut env: Env<f64> = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![6, 8], input.clone()));
    let meant = interpret(&block, &env, 0.0).unwrap()["OUTPUT"].cells.clone();

    let circuit = rho_lang::codegen::sv::emit(&block, 0.0, None, rho_lang::codegen::sv::Numbers::Real).unwrap();
    assert_eq!(circuit.inputs, vec![("INPUT".to_string(), 48)]);
    assert_eq!(circuit.output_cells, 48);
    assert!(circuit.module.contains("module rho_kernel"), "{}", circuit.module);
    // A shift along axis 0 of a 6x8 grid reaches a line (8 cells) away, so
    // the first stage's line is 2 * 8 + 1 taps deep.
    assert!(circuit.module.contains("c0_INPUT [0:16]"), "{}", circuit.module);

    let dir = std::path::Path::new("target/sv_stencil");
    let run = rho_lang::codegen::sv::simulate(&circuit, dir, std::slice::from_ref(&input)).unwrap();
    let (out, cycles) = (run.output, run.cycles);
    assert_eq!(out.len(), 48);
    assert_eq!(bits(&out), bits(&meant), "circuit vs interpreter\n{}", circuit.module);
    // One cell per clock: the run is the cells plus the pipeline's latency.
    assert!(cycles as usize <= 48 + circuit.latency + 2, "cycles {cycles}, latency {}", circuit.latency);
    assert!(cycles as usize >= 48 + circuit.latency - 2, "cycles {cycles}, latency {}", circuit.latency);

    // Two inputs, flowing through a mix with a mask.
    let source = r#"{
        A:◯ □ 16
        B:◯ □ 16
        ((A × 0.25) + (B × 0.75) + (▷A > B)) → =
    }"#;
    let block = parse_rho_program(source).unwrap();
    let a: Vec<f64> = (0..16).map(|i| (i as f64 * 0.3).cos()).collect();
    let b: Vec<f64> = (0..16).map(|i| (i as f64 * 0.5).sin()).collect();
    let mut env: Env<f64> = Env::new();
    env.insert("A".to_string(), Grid::from(vec![16], a.clone()));
    env.insert("B".to_string(), Grid::from(vec![16], b.clone()));
    let meant = interpret(&block, &env, 0.0).unwrap()["OUTPUT"].cells.clone();
    let circuit = rho_lang::codegen::sv::emit(&block, 0.0, None, rho_lang::codegen::sv::Numbers::Real).unwrap();
    let run = rho_lang::codegen::sv::simulate(&circuit, std::path::Path::new("target/sv_mix"), &[a, b]).unwrap();
    assert_eq!(bits(&run.output), bits(&meant));
}

#[test]
fn test_folds_and_scans_are_stages_of_the_circuit() {
    if !verilator_available() {
        eprintln!("verilator not found: circuit test skipped");
        return;
    }
    let grid: Vec<f64> = (0..64).map(|i| ((i as f64) * 0.37).sin() * 2.0 + (i % 5) as f64 * 0.25).collect();
    let cases: [(&str, &str); 6] = [
        // Row sums: one accumulator, a cell out every 16 in.
        ("fold_rows", "{\n    INPUT:◯ □ 4 16\n    ((◇+1 INPUT) / 16.0) → =\n}"),
        // Column products: 16 accumulators across the lines, out in the last row.
        ("fold_cols", "{\n    INPUT:◯ □ 4 16\n    (◇×0 (INPUT × 0.5)) → =\n}"),
        // The fold of a stencil, with the line buffer inside the fold.
        ("fold_stencil", "{\n    INPUT:◯ □ 4 16\n    (◇>1 (▷0INPUT - ▽1INPUT)) → =\n}"),
        // A scan: every cell out, the running sum along each row.
        ("scan_rows", "{\n    INPUT:◯ □ 4 16\n    ((◈+1 INPUT) - INPUT) → =\n}"),
        // A fold of a fold: a single cell.
        ("fold_total", "{\n    INPUT:◯ □ 4 16\n    (◇<0 (◇+1 INPUT)) → =\n}"),
        // A fold's stream shifted: its cells have neighbours of their own.
        ("fold_shifted", "{\n    INPUT:◯ □ 4 16\n    (◇+1 INPUT) → ROW\n    ((▷ROW + ROW) × 0.5) → =\n}"),
    ];
    for (name, source) in cases {
        let block = parse_rho_program(source).unwrap();
        let mut env: Env<f64> = Env::new();
        env.insert("INPUT".to_string(), Grid::from(vec![4, 16], grid.clone()));
        let meant = interpret(&block, &env, 0.0).unwrap()["OUTPUT"].cells.clone();
        let circuit = rho_lang::codegen::sv::emit(&block, 0.0, None, rho_lang::codegen::sv::Numbers::Real).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(circuit.output_cells, meant.len(), "{name}");
        let dir_name = format!("target/sv_{name}");
        let run = rho_lang::codegen::sv::simulate(&circuit, std::path::Path::new(&dir_name), std::slice::from_ref(&grid))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let (out, cycles) = (run.output, run.cycles);
        assert_eq!(bits(&out), bits(&meant), "{name}: circuit vs interpreter\n{}", circuit.module);
        // The input is 64 cells and the pipeline shallow: no cell waits long.
        assert!(cycles <= 64 + 40, "{name}: {cycles} cycles");
    }
}

#[test]
fn test_a_fixed_point_is_a_loop_in_the_circuit() {
    if !verilator_available() {
        eprintln!("verilator not found: circuit test skipped");
        return;
    }
    // Jacobi in one dimension: the loop captures INPUT and X, streams them
    // out every round through the update, writes the other buffer while
    // taking the largest move, and stops on the tolerance. The bits, the
    // sweep count and the settled flag are the kernel's.
    let source = r#"{
        INPUT:◯ □ 64
        INPUT → X
        ((INPUT - (▷X + ▽X)) / 4.0) ⇒ X
        X → =
    }"#;
    let b: Vec<f64> = (0..64).map(|i| ((i as f64) * 0.3).sin()).collect();
    let block = parse_rho_program(source).unwrap();
    let mut env: Env<f64> = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![64], b.clone()));
    let options = Options { tau: 1e-12, max_sweeps: 200 };
    let meant = interpret_with(&block, &env, &options).unwrap()["OUTPUT"].cells.clone();
    let so = compile_iterating("sv_jacobi_ref", source, options.tau, options.max_sweeps, true);
    let (_, kernel_sweeps, kernel_converged) = run_iterating(&so, &b, 64);
    let circuit = rho_lang::codegen::sv::emit(&block, options.tau, Some(options.max_sweeps), rho_lang::codegen::sv::Numbers::Real).unwrap();
    let run = rho_lang::codegen::sv::simulate(&circuit, std::path::Path::new("target/sv_jacobi"), std::slice::from_ref(&b)).unwrap();
    assert_eq!(bits(&run.output), bits(&meant), "{}", circuit.module);
    assert!(run.converged && kernel_converged);
    assert_eq!(run.sweeps as i64, kernel_sweeps, "sweeps: circuit {} kernel {kernel_sweeps}", run.sweeps);
    // Each round streams the 64 cells once and drains the pipeline.
    assert!(run.cycles as i64 <= (kernel_sweeps + 2) * (64 + 12) + 64, "{} cycles for {kernel_sweeps} sweeps", run.cycles);

    // Two dimensions, a cap that is reached: not converged, the cap's count.
    let source = r#"{
        INPUT:◯ □ 6 8
        INPUT → U
        ((▷0U + ▽0U + ▷1U + ▽1U) / 4.0) ⇒ U
        (U × 2.0) → =
    }"#;
    let grid: Vec<f64> = (0..48).map(|i| ((i as f64) * 0.7).cos()).collect();
    let block = parse_rho_program(source).unwrap();
    let mut env: Env<f64> = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![6, 8], grid.clone()));
    let options = Options { tau: 1e-300, max_sweeps: 5 };
    let meant = interpret_with(&block, &env, &options).unwrap()["OUTPUT"].cells.clone();
    let circuit = rho_lang::codegen::sv::emit(&block, options.tau, Some(options.max_sweeps), rho_lang::codegen::sv::Numbers::Real).unwrap();
    let run = rho_lang::codegen::sv::simulate(&circuit, std::path::Path::new("target/sv_laplace"), std::slice::from_ref(&grid)).unwrap();
    assert_eq!(bits(&run.output), bits(&meant), "{}", circuit.module);
    assert_eq!(run.sweeps, 5);
    assert!(!run.converged);
}

#[test]
fn test_a_fixed_point_circuit_gives_the_fixed_point_interpreters_bits() {
    if !verilator_available() {
        eprintln!("verilator not found: circuit test skipped");
        return;
    }
    use rho_lang::codegen::sv::Numbers;
    use rho_lang::numeric::Fixed;
    type Q = Fixed<32, 16>;
    let q = Numbers::Fixed { width: 32, frac: 16 };
    // The interpreter on Q16.16 numbers is the reference: the same program,
    // the same rounding, the same wrapping.
    let cases: [(&str, &str, Option<usize>); 4] = [
        ("fx_stencil", "{\n    INPUT:◯ □ 6 8\n    ((▷0INPUT + ▽0INPUT + ▷1INPUT + ▽1INPUT) / 4.0) → M\n    (((M - INPUT) ^ 2) + (M > 0.25) + ((⍳1 INPUT) ⌈ (3.0 | (⍳0 INPUT))) + (⌊((?INPUT) × 4.0)) + (abs M) + (ind (M < INPUT))) → =\n}", None),
        ("fx_fold", "{\n    INPUT:◯ □ 6 8\n    ((◇+1 (INPUT × 0.5)) / 8.0) → ROW\n    ((▷ROW + ROW) × 0.5) → =\n}", None),
        ("fx_scan", "{\n    INPUT:◯ □ 6 8\n    ((◈+1 INPUT) - (INPUT × 0.5)) → =\n}", None),
        ("fx_jacobi", "{\n    INPUT:◯ □ 48\n    INPUT → X\n    ((INPUT - (▷X + ▽X)) / 4.0) ⇒ X\n    X → =\n}", Some(200)),
    ];
    let values: Vec<f64> = (0..48).map(|i| ((i as f64) * 0.7).sin() * 3.0 + (i % 7) as f64 * 0.125).collect();
    for (name, source, cap) in cases {
        let block = parse_rho_program(source).unwrap();
        let shape: Vec<usize> = if name == "fx_jacobi" { vec![48] } else { vec![6, 8] };
        let cells: Vec<Q> = values.iter().map(|v| Q::from_f64(*v)).collect();
        let mut env: Env<Q> = Env::new();
        env.insert("INPUT".to_string(), Grid::from(shape, cells));
        let options = Options { tau: 1e-3, max_sweeps: cap.unwrap_or(1) };
        let meant: Vec<f64> = interpret_with(&block, &env, &options).unwrap()["OUTPUT"]
            .cells
            .iter()
            .map(|c| c.to_f64())
            .collect();
        let circuit = rho_lang::codegen::sv::emit(&block, options.tau, cap, q).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(circuit.module.contains("logic signed [31:0]"), "{name}");
        let dir = format!("target/sv_{name}");
        let run = rho_lang::codegen::sv::simulate(&circuit, std::path::Path::new(&dir), std::slice::from_ref(&values))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(bits(&run.output), bits(&meant), "{name}: fixed circuit vs fixed interpreter\n{}", circuit.module);
        if name == "fx_jacobi" {
            assert!(run.converged, "{} sweeps", run.sweeps);
        }
    }

    // What fixed point cannot do is refused with the reason.
    let block = parse_rho_program("{\n    INPUT:◯ □ 4\n    (exp INPUT) → =\n}").unwrap();
    let err = rho_lang::codegen::sv::emit(&block, 0.0, None, q).unwrap_err().to_string();
    assert!(err.contains("`exp` in fixed point"), "{err}");
}

#[test]
fn test_a_fixed_point_circuit_synthesises() {
    // Yosys turns the fixed-point stencil into cells; nextpnr, when it is
    // there, gives a clock rate. The numbers are printed for the record; the
    // test asserts that synthesis succeeds and that the datapath is real
    // logic rather than nothing. Skipped without yosys.
    let yosys = std::env::var("YOSYS").unwrap_or_else(|_| "yosys".to_string());
    if !std::process::Command::new(&yosys).arg("-V").output().map(|o| o.status.success()).unwrap_or(false) {
        eprintln!("yosys not found: synthesis test skipped");
        return;
    }
    use rho_lang::codegen::sv::Numbers;
    let q = Numbers::Fixed { width: 32, frac: 16 };
    let source = "{\n    INPUT:◯ □ 16 16\n    ((▷0INPUT + ▽0INPUT + ▷1INPUT + ▽1INPUT) / 4.0) → M\n    ((M × 0.5) + (INPUT × 0.5)) → =\n}";
    let block = parse_rho_program(source).unwrap();
    let circuit = rho_lang::codegen::sv::emit(&block, 0.0, None, q).unwrap();
    let dir = std::path::Path::new("target/sv_synth_stencil");
    rho_lang::codegen::sv::write(&circuit, dir).unwrap();
    let synth = rho_lang::codegen::sv::synthesize(dir, "ice40").unwrap_or_else(|e| panic!("{e}"));
    let luts = synth.cells.get("SB_LUT4").copied().unwrap_or(0);
    let ffs: u64 = synth.cells.iter().filter(|(k, _)| k.starts_with("SB_DFF")).map(|(_, v)| *v).sum();
    eprintln!("ice40 stencil 16x16 Q16.16: {luts} LUT4, {ffs} FF, fmax {:?} MHz", synth.fmax_mhz);
    assert!(luts > 100, "{:?}", synth.cells);
    assert!(ffs > 100, "{:?}", synth.cells);
}

#[test]
fn test_a_broadcast_is_a_replay_out_of_memory() {
    if !verilator_available() {
        eprintln!("verilator not found: circuit test skipped");
        return;
    }
    use rho_lang::codegen::sv::Numbers;
    use rho_lang::numeric::Fixed;
    type Q = Fixed<32, 16>;
    // A matrix product: two inputs of different shapes stretched against
    // [2, 3, 4], the fold's operand a replay with no streamed source at all,
    // the two spaces read out of memory at the mapped place.
    let matmul = "{\n    A:◯ □ 2 3 1\n    B:◯ □ 1 3 4\n    ◇+1 (A × B) → OUTPUT\n    OUTPUT → =\n}";
    let a: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b: Vec<f64> = vec![1.0, 0.0, 2.0, 1.0, 0.0, 1.0, 1.0, 2.0, 3.0, 1.0, 0.0, 1.0];
    // Each row's mean subtracted from it: the fold's sparse stream lifted
    // back against the dense input, so both are captured and replayed.
    let centre = "{\n    INPUT:◯ □ 4 16\n    (INPUT - (□1 ((◇+1 INPUT) / 16.0))) → =\n}";
    // A declared space one wide along an axis, stretched.
    let stretch = "{\n    INPUT:◯ □ 4 16\n    ROW:◯ □ 4 1\n    ((INPUT × ROW) + (▷1INPUT)) → =\n}";
    let grid: Vec<f64> = (0..64).map(|i| ((i as f64) * 0.37).sin() * 2.0 + (i % 5) as f64 * 0.25).collect();
    let row: Vec<f64> = vec![0.5, -1.0, 2.0, 0.25];
    type Spaces = Vec<(&'static str, Vec<usize>, Vec<f64>)>;
    let cases: [(&str, &str, Spaces); 3] = [
        ("matmul", matmul, vec![("A", vec![2, 3, 1], a.clone()), ("B", vec![1, 3, 4], b.clone())]),
        ("centre", centre, vec![("INPUT", vec![4, 16], grid.clone())]),
        ("stretch", stretch, vec![("INPUT", vec![4, 16], grid.clone()), ("ROW", vec![4, 1], row.clone())]),
    ];
    for (name, source, inputs) in &cases {
        let block = parse_rho_program(source).unwrap();
        for numbers in [Numbers::Real, Numbers::Fixed { width: 32, frac: 16 }] {
            let meant: Vec<f64> = match numbers {
                Numbers::Real => {
                    let mut env: Env<f64> = Env::new();
                    for (n, shape, data) in inputs {
                        env.insert(n.to_string(), Grid::from(shape.clone(), data.clone()));
                    }
                    interpret(&block, &env, 0.0).unwrap()["OUTPUT"].cells.clone()
                }
                Numbers::Fixed { .. } => {
                    let mut env: Env<Q> = Env::new();
                    for (n, shape, data) in inputs {
                        env.insert(n.to_string(), Grid::from(shape.clone(), data.iter().map(|v| Q::from_f64(*v)).collect()));
                    }
                    interpret(&block, &env, 0.0).unwrap()["OUTPUT"].cells.iter().map(|c| c.to_f64()).collect()
                }
            };
            let circuit = rho_lang::codegen::sv::emit(&block, 0.0, None, numbers).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(circuit.module.contains("replay for stage"), "{name}: {}", circuit.module);
            let dir = format!("target/sv_bc_{name}_{}", if matches!(numbers, Numbers::Real) { "real" } else { "fixed" });
            let feed: Vec<Vec<f64>> = circuit.inputs.iter().map(|(n, _)| inputs.iter().find(|(m, _, _)| m == n).unwrap().2.clone()).collect();
            let run = rho_lang::codegen::sv::simulate(&circuit, std::path::Path::new(&dir), &feed).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(bits(&run.output), bits(&meant), "{name} {numbers:?}: circuit vs interpreter\n{}", circuit.module);
        }
    }
    // By hand: the product's first row is A[0] · B = [10, 5, 4, 8].
    let block = parse_rho_program(matmul).unwrap();
    let circuit = rho_lang::codegen::sv::emit(&block, 0.0, None, Numbers::Real).unwrap();
    let run = rho_lang::codegen::sv::simulate(&circuit, std::path::Path::new("target/sv_bc_matmul_real"), &[a, b]).unwrap();
    assert_eq!(&run.output[..4], &[10.0, 5.0, 4.0, 8.0]);
}

#[test]
fn test_a_fold_or_a_broadcast_inside_a_loop_makes_the_round_two_passes() {
    if !verilator_available() {
        eprintln!("verilator not found: circuit test skipped");
        return;
    }
    use rho_lang::codegen::sv::Numbers;
    use rho_lang::numeric::Fixed;
    type Q = Fixed<32, 16>;
    // Each round subtracts the row's mean and halves: the fold runs on the
    // round's stream, its result is captured, and the update replays the
    // grid against it. The grid contracts to zero.
    let centring = "{\n    INPUT:◯ □ 4 16\n    INPUT → X\n    ((X - (□1 ((◇+1 X) / 16.0))) × 0.5) ⇒ X\n    X → =\n}";
    // A space one wide along an axis, from outside the loop, read by place
    // every round: X settles at twice ROW.
    let stretched = "{\n    INPUT:◯ □ 4 16\n    ROW:◯ □ 4 1\n    INPUT → X\n    ((X × 0.5) + ROW) ⇒ X\n    X → =\n}";
    let grid: Vec<f64> = (0..64).map(|i| ((i as f64) * 0.37).sin() * 2.0 + (i % 5) as f64 * 0.25).collect();
    let row: Vec<f64> = vec![0.5, -1.0, 2.0, 0.25];
    for (name, source, inputs, tau) in [
        ("centring", centring, vec![("INPUT", vec![4, 16], grid.clone())], 1e-9),
        ("stretched", stretched, vec![("INPUT", vec![4, 16], grid.clone()), ("ROW", vec![4, 1], row.clone())], 1e-9),
    ] {
        let block = parse_rho_program(source).unwrap();
        let options = Options { tau, max_sweeps: 100 };
        for numbers in [Numbers::Real, Numbers::Fixed { width: 32, frac: 16 }] {
            let meant: Vec<f64> = match numbers {
                Numbers::Real => {
                    let mut env: Env<f64> = Env::new();
                    for (n, shape, data) in &inputs {
                        env.insert(n.to_string(), Grid::from(shape.clone(), data.clone()));
                    }
                    interpret_with(&block, &env, &options).unwrap()["OUTPUT"].cells.clone()
                }
                Numbers::Fixed { .. } => {
                    let mut env: Env<Q> = Env::new();
                    for (n, shape, data) in &inputs {
                        env.insert(n.to_string(), Grid::from(shape.clone(), data.iter().map(|v| Q::from_f64(*v)).collect()));
                    }
                    interpret_with(&block, &env, &options).unwrap()["OUTPUT"].cells.iter().map(|c| c.to_f64()).collect()
                }
            };
            let circuit = rho_lang::codegen::sv::emit(&block, tau, Some(100), numbers).unwrap_or_else(|e| panic!("{name}: {e}"));
            let dir = format!("target/sv_loop_{name}_{}", if matches!(numbers, Numbers::Real) { "real" } else { "fixed" });
            let feed: Vec<Vec<f64>> = circuit.inputs.iter().map(|(n, _)| inputs.iter().find(|(m, _, _)| m == n).unwrap().2.clone()).collect();
            let run = rho_lang::codegen::sv::simulate(&circuit, std::path::Path::new(&dir), &feed).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(bits(&run.output), bits(&meant), "{name} {numbers:?}: circuit vs interpreter\n{}", circuit.module);
            assert!(run.converged, "{name} {numbers:?}: {} sweeps", run.sweeps);
        }
        // The sweep count is the kernel's.
        let so = compile_iterating(&format!("sv_loop_{name}_ref"), source, tau, 100, true);
        let lib = rho_lang::dl::Library::open(std::path::Path::new(&so)).unwrap();
        let spaces: unsafe extern "C" fn(*const *mut f64) = unsafe { lib.get("rho_kernel_exec_spaces").unwrap() };
        let sweeps: unsafe extern "C" fn() -> i64 = unsafe { lib.get("rho_kernel_sweeps").unwrap() };
        let mut bufs: Vec<Vec<f64>> = Vec::new();
        let order = kernel_spaces(&lib);
        for (space, cells, _) in &order {
            let data = inputs.iter().find(|(m, _, _)| m == space).map(|(_, _, d)| d.clone()).unwrap_or_else(|| vec![0.0; *cells]);
            bufs.push(data);
        }
        let ptrs: Vec<*mut f64> = bufs.iter_mut().map(|b| b.as_mut_ptr()).collect();
        unsafe { spaces(ptrs.as_ptr()) };
        let kernel_sweeps = unsafe { sweeps() };
        let circuit = rho_lang::codegen::sv::emit(&block, tau, Some(100), Numbers::Real).unwrap();
        let feed: Vec<Vec<f64>> = circuit.inputs.iter().map(|(n, _)| inputs.iter().find(|(m, _, _)| m == n).unwrap().2.clone()).collect();
        let run = rho_lang::codegen::sv::simulate(&circuit, std::path::Path::new(&format!("target/sv_loop_{name}_real")), &feed).unwrap();
        assert_eq!(run.sweeps as i64, kernel_sweeps, "{name}: sweeps");
    }
}

#[test]
fn test_the_turns_and_index_by_value_read_a_replays_memory_by_place() {
    if !verilator_available() {
        eprintln!("verilator not found: circuit test skipped");
        return;
    }
    use rho_lang::codegen::sv::Numbers;
    use rho_lang::numeric::Fixed;
    type Q = Fixed<32, 16>;
    // Every turn on one grid, each a place computed from the cell's
    // coordinates: rotations on both axes, a reversal, a transpose, a
    // reshape that reads round, a take past the end and a drop.
    let turns = "{\n    INPUT:◯ □ 4 6\n    ((1 ⌽1 INPUT) + (-1 ⌽0 INPUT) + (⌽INPUT) + (INPUT × 0.5)) → T\n    (⍉T) → U\n    (4 6 ⍴ U) → V\n    (8 ↑1 V) → W\n    ((2 ↓1 W) - (-6 ↑1 W)) → =\n}";
    // A lookup table read at places the data names, out of range giving zero.
    let lookup = "{\n    INPUT:◯ □ 4 6\n    TABLE:◯ □ 8\n    ((INPUT × 3.0) ⌷ TABLE) → =\n}";
    // A ring: rotation inside a fixed point, the round replayed each time.
    let ring = "{\n    INPUT:◯ □ 16\n    INPUT → U\n    (((1 ⌽ U) + U + (-1 ⌽ U)) / 3.0) ⇒ U\n    U → =\n}";
    let grid: Vec<f64> = (0..24).map(|i| ((i as f64) * 0.7).sin() * 2.0 + (i % 5) as f64 * 0.25).collect();
    let table: Vec<f64> = (0..8).map(|i| (i as f64) * 1.5 - 2.0).collect();
    let line: Vec<f64> = (0..16).map(|i| if i == 5 { 8.0 } else { 0.0 }).collect();
    type Spaces = Vec<(&'static str, Vec<usize>, Vec<f64>)>;
    let cases: [(&str, &str, Spaces, Option<usize>); 3] = [
        ("turns", turns, vec![("INPUT", vec![4, 6], grid.clone())], None),
        ("lookup", lookup, vec![("INPUT", vec![4, 6], grid.clone()), ("TABLE", vec![8], table.clone())], None),
        ("ring", ring, vec![("INPUT", vec![16], line.clone())], Some(200)),
    ];
    for (name, source, inputs, cap) in &cases {
        let block = parse_rho_program(source).unwrap();
        let options = Options { tau: 1e-6, max_sweeps: cap.unwrap_or(1) };
        for numbers in [Numbers::Real, Numbers::Fixed { width: 32, frac: 16 }] {
            let meant: Vec<f64> = match numbers {
                Numbers::Real => {
                    let mut env: Env<f64> = Env::new();
                    for (n, shape, data) in inputs {
                        env.insert(n.to_string(), Grid::from(shape.clone(), data.clone()));
                    }
                    interpret_with(&block, &env, &options).unwrap()["OUTPUT"].cells.clone()
                }
                Numbers::Fixed { .. } => {
                    let mut env: Env<Q> = Env::new();
                    for (n, shape, data) in inputs {
                        env.insert(n.to_string(), Grid::from(shape.clone(), data.iter().map(|v| Q::from_f64(*v)).collect()));
                    }
                    interpret_with(&block, &env, &options).unwrap()["OUTPUT"].cells.iter().map(|c| c.to_f64()).collect()
                }
            };
            let circuit = rho_lang::codegen::sv::emit(&block, options.tau, *cap, numbers).unwrap_or_else(|e| panic!("{name}: {e}"));
            let dir = format!("target/sv_turn_{name}_{}", if matches!(numbers, Numbers::Real) { "real" } else { "fixed" });
            let feed: Vec<Vec<f64>> = circuit.inputs.iter().map(|(n, _)| inputs.iter().find(|(m, _, _)| m == n).unwrap().2.clone()).collect();
            let run = rho_lang::codegen::sv::simulate(&circuit, std::path::Path::new(&dir), &feed).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(bits(&run.output), bits(&meant), "{name} {numbers:?}: circuit vs interpreter\n{}", circuit.module);
            // The ring relaxes slowly: at this tolerance it runs into its
            // cap, as the interpreter did, and says so.
            if let Some(cap) = cap {
                assert_eq!(run.sweeps as usize, *cap, "{name} {numbers:?}");
                assert!(!run.converged, "{name} {numbers:?}");
            }
        }
    }
    // By hand, the lookup: 0.25 * 3 = 0.75 floors to place 0, the table's -2.
    let block = parse_rho_program(lookup).unwrap();
    let circuit = rho_lang::codegen::sv::emit(&block, 0.0, None, Numbers::Real).unwrap();
    let run = rho_lang::codegen::sv::simulate(&circuit, std::path::Path::new("target/sv_turn_lookup_real"), &[grid.clone(), table.clone()]).unwrap();
    assert_eq!(run.output[0], -2.0);
}

/// A grade in the circuit: its stage captures the space, ranks each line
/// one comparison a clock, and streams the positions out, held to the
/// interpreter's order (stable, NaN last) in `real` and in fixed point —
/// on both axes, as the start of a top-k, and inside a `⇒`, over what the
/// loop changes and over what it does not.
#[test]
fn test_a_grade_is_a_ranking_stage_of_the_circuit() {
    if !verilator_available() {
        eprintln!("verilator not found: circuit test skipped");
        return;
    }
    use rho_lang::codegen::sv::Numbers;
    use rho_lang::numeric::Fixed;
    type Q = Fixed<32, 16>;
    let both = "{\n    INPUT:◯ □ 4 6\n    (⌊ INPUT) → F\n    ((⍋1F) + (10.0 × (⍒0F)) + (100.0 × (⍒INPUT))) → =\n}";
    let topk = "{\n    INPUT:◯ □ 4 6\n    (⍒1INPUT) → G\n    ((G + (6.0 × (⍳0 INPUT))) ⌷ INPUT) → S\n    (3 ↑1 S) → =\n}";
    let changing = "{\n    INPUT:◯ □ 12\n    INPUT → U\n    (((⍋U) + U) / 2.0) ⇒ U\n    U → =\n}";
    let still = "{\n    INPUT:◯ □ 12\n    INPUT → U\n    (((⍒INPUT) + U) / 2.0) ⇒ U\n    U → =\n}";
    let grid: Vec<f64> = (0..24).map(|i| ((i as f64) * 0.7).sin() * 2.0 + (i % 5) as f64 * 0.25).collect();
    let line: Vec<f64> = (0..12).map(|i| ((i * 5) % 7) as f64 - 3.0).collect();
    type Spaces = Vec<(&'static str, Vec<usize>, Vec<f64>)>;
    let cases: [(&str, &str, Spaces, Option<usize>); 4] = [
        ("both", both, vec![("INPUT", vec![4, 6], grid.clone())], None),
        ("topk", topk, vec![("INPUT", vec![4, 6], grid.clone())], None),
        ("changing", changing, vec![("INPUT", vec![12], line.clone())], Some(6)),
        ("still", still, vec![("INPUT", vec![12], line.clone())], Some(6)),
    ];
    for (name, source, inputs, cap) in &cases {
        let block = parse_rho_program(source).unwrap();
        let options = Options { tau: 1e-6, max_sweeps: cap.unwrap_or(1) };
        for numbers in [Numbers::Real, Numbers::Fixed { width: 32, frac: 16 }] {
            let meant: Vec<f64> = match numbers {
                Numbers::Real => {
                    let mut env: Env<f64> = Env::new();
                    for (n, shape, data) in inputs {
                        env.insert(n.to_string(), Grid::from(shape.clone(), data.clone()));
                    }
                    interpret_with(&block, &env, &options).unwrap()["OUTPUT"].cells.clone()
                }
                Numbers::Fixed { .. } => {
                    let mut env: Env<Q> = Env::new();
                    for (n, shape, data) in inputs {
                        env.insert(n.to_string(), Grid::from(shape.clone(), data.iter().map(|v| Q::from_f64(*v)).collect()));
                    }
                    interpret_with(&block, &env, &options).unwrap()["OUTPUT"].cells.iter().map(|c| c.to_f64()).collect()
                }
            };
            let circuit = rho_lang::codegen::sv::emit(&block, options.tau, *cap, numbers).unwrap_or_else(|e| panic!("{name}: {e}"));
            let dir = format!("target/sv_grade_{name}_{}", if matches!(numbers, Numbers::Real) { "real" } else { "fixed" });
            let feed: Vec<Vec<f64>> = circuit.inputs.iter().map(|(n, _)| inputs.iter().find(|(m, _, _)| m == n).unwrap().2.clone()).collect();
            let run = rho_lang::codegen::sv::simulate(&circuit, std::path::Path::new(&dir), &feed).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(bits(&run.output), bits(&meant), "{name} {numbers:?}: circuit vs interpreter\n{}", circuit.module);
        }
    }
    // NaN after every number both ways, and -0 equal to +0, in `real`.
    let source = "{\n    INPUT:◯ □ 7\n    ((⍋INPUT) + (10.0 × (⍒INPUT))) → =\n}";
    let input = vec![3.0, 1.0, f64::NAN, 1.0, -0.0, 0.0, 2.0];
    let block = parse_rho_program(source).unwrap();
    let circuit = rho_lang::codegen::sv::emit(&block, 0.0, None, Numbers::Real).unwrap();
    let run = rho_lang::codegen::sv::simulate(&circuit, std::path::Path::new("target/sv_grade_nan"), &[input]).unwrap();
    let up = [4.0, 5.0, 1.0, 3.0, 6.0, 0.0, 2.0];
    let down = [0.0, 6.0, 1.0, 3.0, 4.0, 5.0, 2.0];
    let expected: Vec<f64> = up.iter().zip(&down).map(|(u, d)| u + 10.0 * d).collect();
    assert_eq!(run.output, expected);
}

/// One space read under two lifts at once, the pairs table N×N: the
/// circuit captures it once and reads it at two places a cell.
#[test]
fn test_a_space_read_under_two_lifts_is_one_memory_read_twice_in_the_circuit() {
    if !verilator_available() {
        eprintln!("verilator not found: circuit test skipped");
        return;
    }
    use rho_lang::codegen::sv::Numbers;
    use rho_lang::numeric::Fixed;
    type Q = Fixed<32, 16>;
    let differences = "{\n    INPUT:◯ □ 7\n    ((□1 INPUT) - (□0 INPUT)) → =\n}";
    let ranks = "{\n    INPUT:◯ □ 7\n    (ind ((□1 INPUT) > (□0 INPUT))) → GT\n    (◇+1 GT) → =\n}";
    let kernel = "{\n    INPUT:◯ □ 7\n    (((□1 INPUT) - (□0 INPUT)) ^ 2.0) → D2\n    (◐ (D2 < 1.0) (1.0 - D2) 0.0) → =\n}";
    let computed = "{\n    INPUT:◯ □ 7\n    ((□1 (INPUT × 2.0)) + (□0 (abs INPUT))) → =\n}";
    let three = "{\n    INPUT:◯ □ 3 4\n    (◇+1 INPUT) → R\n    (((□1 R) × (□0 R)) - ((□1 R) ⌊ (□0 (R × R)))) → =\n}";
    let line: Vec<f64> = vec![0.5, -1.25, 2.0, 0.5, -0.75, 1.5, 0.0];
    let grid: Vec<f64> = (0..12).map(|i| ((i * 5) % 7) as f64 * 0.5 - 1.0).collect();
    type Spaces = Vec<(&'static str, Vec<usize>, Vec<f64>)>;
    let cases: [(&str, &str, Spaces); 5] = [
        ("differences", differences, vec![("INPUT", vec![7], line.clone())]),
        ("ranks", ranks, vec![("INPUT", vec![7], line.clone())]),
        ("kernel", kernel, vec![("INPUT", vec![7], line.clone())]),
        ("computed", computed, vec![("INPUT", vec![7], line.clone())]),
        ("three", three, vec![("INPUT", vec![3, 4], grid.clone())]),
    ];
    for (name, source, inputs) in &cases {
        let block = parse_rho_program(source).unwrap();
        let options = Options { tau: 1e-6, max_sweeps: 1 };
        for numbers in [Numbers::Real, Numbers::Fixed { width: 32, frac: 16 }] {
            let meant: Vec<f64> = match numbers {
                Numbers::Real => {
                    let mut env: Env<f64> = Env::new();
                    for (n, shape, data) in inputs {
                        env.insert(n.to_string(), Grid::from(shape.clone(), data.clone()));
                    }
                    interpret_with(&block, &env, &options).unwrap()["OUTPUT"].cells.clone()
                }
                Numbers::Fixed { .. } => {
                    let mut env: Env<Q> = Env::new();
                    for (n, shape, data) in inputs {
                        env.insert(n.to_string(), Grid::from(shape.clone(), data.iter().map(|v| Q::from_f64(*v)).collect()));
                    }
                    interpret_with(&block, &env, &options).unwrap()["OUTPUT"].cells.iter().map(|c| c.to_f64()).collect()
                }
            };
            let circuit = rho_lang::codegen::sv::emit(&block, options.tau, None, numbers).unwrap_or_else(|e| panic!("{name}: {e}"));
            let dir = format!("target/sv_lifts_{name}_{}", if matches!(numbers, Numbers::Real) { "real" } else { "fixed" });
            let feed: Vec<Vec<f64>> = circuit.inputs.iter().map(|(n, _)| inputs.iter().find(|(m, _, _)| m == n).unwrap().2.clone()).collect();
            let run = rho_lang::codegen::sv::simulate(&circuit, std::path::Path::new(&dir), &feed).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(bits(&run.output), bits(&meant), "{name} {numbers:?}: circuit vs interpreter\n{}", circuit.module);
        }
    }
    // The differences are the table itself: row i, column j is x_i - x_j.
    let block = parse_rho_program(differences).unwrap();
    let circuit = rho_lang::codegen::sv::emit(&block, 0.0, None, Numbers::Real).unwrap();
    let run = rho_lang::codegen::sv::simulate(&circuit, std::path::Path::new("target/sv_lifts_table"), std::slice::from_ref(&line)).unwrap();
    let table: Vec<f64> = line.iter().flat_map(|a| line.iter().map(move |b| a - b)).collect();
    assert_eq!(run.output, table);
}

/// A walk in the circuit: a loop of one round per item, the item and the
/// carried spaces streamed through the body's stages each round, what the
/// body leaves written back, a kept space's cells into its history. Held
/// to the interpreter bit for bit: BPU's change detector (examples/cusum.rho)
/// in `real`, and a walk along an inner axis whose body shifts, grades and
/// folds, keeping two histories, in `real` and in fixed point.
#[test]
fn test_a_walk_is_a_loop_of_one_round_an_item_in_the_circuit() {
    if !verilator_available() {
        eprintln!("verilator not found: circuit test skipped");
        return;
    }
    use rho_lang::codegen::sv::Numbers;
    use rho_lang::numeric::Fixed;
    type Q = Fixed<32, 16>;
    let inner = "{\n    INPUT:◯ □ 3 5\n    (◇<1 INPUT) → C\n    ⍀1 INPUT → X {\n        ((▷C) + (X × 0.5)) → C\n        ((⍋C) + X) → K\n        (◇+ K) → S\n    }\n    ((K × 2.0) + (□1 C)) → T\n    (T + (□1 (◇+ S))) → =\n}";
    let running = "{\n    INPUT:◯ □ 6 4\n    OFFSET:◯ □ 4\n    (◇+0 INPUT) → C\n    ⍀0 INPUT → X {\n        ((C × 0.5) + (X - OFFSET)) → C\n        (C ⌈ X) → M\n    }\n    (M + (□0 C)) → =\n}";
    let grid: Vec<f64> = (0..15).map(|i| ((i * 7) % 11) as f64 - 4.0).collect();
    let rows: Vec<f64> = (0..24).map(|i| ((i as f64) * 0.7).sin() * 2.0).collect();
    let offset = vec![0.5, -1.0, 0.25, 2.0];
    type Spaces = Vec<(&'static str, Vec<usize>, Vec<f64>)>;
    let cases: [(&str, &str, Spaces); 2] = [
        ("inner", inner, vec![("INPUT", vec![3, 5], grid.clone())]),
        ("running", running, vec![("INPUT", vec![6, 4], rows.clone()), ("OFFSET", vec![4], offset.clone())]),
    ];
    for (name, source, inputs) in &cases {
        let block = parse_rho_program(source).unwrap();
        let options = Options { tau: 0.0, max_sweeps: 1 };
        for numbers in [Numbers::Real, Numbers::Fixed { width: 32, frac: 16 }] {
            let meant: Vec<f64> = match numbers {
                Numbers::Real => {
                    let mut env: Env<f64> = Env::new();
                    for (n, shape, data) in inputs {
                        env.insert(n.to_string(), Grid::from(shape.clone(), data.clone()));
                    }
                    interpret_with(&block, &env, &options).unwrap()["OUTPUT"].cells.clone()
                }
                Numbers::Fixed { .. } => {
                    let mut env: Env<Q> = Env::new();
                    for (n, shape, data) in inputs {
                        env.insert(n.to_string(), Grid::from(shape.clone(), data.iter().map(|v| Q::from_f64(*v)).collect()));
                    }
                    interpret_with(&block, &env, &options).unwrap()["OUTPUT"].cells.iter().map(|c| c.to_f64()).collect()
                }
            };
            let circuit = rho_lang::codegen::sv::emit(&block, options.tau, None, numbers).unwrap_or_else(|e| panic!("{name}: {e}"));
            let dir = format!("target/sv_walk_{name}_{}", if matches!(numbers, Numbers::Real) { "real" } else { "fixed" });
            let feed: Vec<Vec<f64>> = circuit.inputs.iter().map(|(n, _)| inputs.iter().find(|(m, _, _)| m == n).unwrap().2.clone()).collect();
            let run = rho_lang::codegen::sv::simulate(&circuit, std::path::Path::new(&dir), &feed).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(bits(&run.output), bits(&meant), "{name} {numbers:?}: circuit vs interpreter\n{}", circuit.module);
        }
    }

    // The change detector, 512 samples with a shift, from a fresh state.
    let source = std::fs::read_to_string("examples/cusum.rho").unwrap().replace("XS:◯ □ 4096 1", "XS:◯ □ 512 1");
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let xs: Vec<f64> = (0..512)
        .map(|i| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let noise = ((state >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 2.0;
            noise + if (300..400).contains(&i) { 6.0 } else { 0.0 }
        })
        .collect();
    let block = parse_rho_program(&source).unwrap();
    let mut env: Env = Env::new();
    env.insert("XS".to_string(), Grid::from(vec![512, 1], xs.clone()));
    for q in ["MEAN0", "VAR0", "UP0", "DOWN0", "SEEN0", "ALARM0"] {
        env.insert(q.to_string(), Grid::from(vec![1], vec![0.0]));
    }
    let meant = interpret(&block, &env, 0.0).unwrap()["OUTPUT"].cells.clone();
    assert!(meant.contains(&1.0), "the shift should raise the alarm");
    let circuit = rho_lang::codegen::sv::emit(&block, 0.0, None, Numbers::Real).unwrap();
    let feed: Vec<Vec<f64>> = circuit
        .inputs
        .iter()
        .map(|(n, _)| if n == "XS" { xs.clone() } else { vec![0.0] })
        .collect();
    let run = rho_lang::codegen::sv::simulate(&circuit, std::path::Path::new("target/sv_walk_cusum"), &feed).unwrap();
    assert_eq!(bits(&run.output), bits(&meant));
}

// --------------------------------------------------------------------------
// The program as JAX: run on the CPU through XLA and held to the interpreter.
// Needs a python that imports jax ($RHO_JAX_PYTHON or python3); skipped
// without it.
// --------------------------------------------------------------------------

/// The largest distance in units in the last place between two runs, NaN
/// matching NaN.
fn worst_ulps(a: &[f64], b: &[f64]) -> u64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            if x.is_nan() && y.is_nan() {
                0
            } else {
                let (p, q) = (x.to_bits() as i64, y.to_bits() as i64);
                (p - q).unsigned_abs()
            }
        })
        .max()
        .unwrap_or(0)
}

/// The largest gap between the cells, in ulps of the largest cell of `b`:
/// a rounding difference is judged against the scale the numbers were
/// made at, not against a cell that cancellation left near zero.
fn worst_scaled_ulps(a: &[f64], b: &[f64]) -> u64 {
    let scale = b.iter().fold(0.0f64, |m, x| if x.is_finite() { m.max(x.abs()) } else { m });
    let ulp = f64::from_bits(scale.to_bits() + 1) - scale;
    a.iter()
        .zip(b)
        .map(|(x, y)| if x.is_nan() && y.is_nan() { 0.0 } else { ((x - y).abs() / ulp).ceil() })
        .fold(0.0f64, f64::max) as u64
}

#[test]
fn test_the_jax_module_gives_the_interpreters_cells() {
    if !rho_lang::codegen::jax::available() {
        eprintln!("jax not importable: JAX test skipped");
        return;
    }
    use rho_lang::numeric::Precision;
    type Spaces = Vec<(&'static str, Vec<usize>, Vec<f64>)>;
    let grid: Vec<f64> = (0..48).map(|i| ((i as f64) * 0.7).sin() * 3.0 + (i % 7) as f64 * 0.125).collect();
    let table: Vec<f64> = (0..8).map(|i| (i as f64) * 1.5 - 2.0).collect();
    let a: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b: Vec<f64> = vec![1.0, 0.0, 2.0, 1.0, 0.0, 1.0, 1.0, 2.0, 3.0, 1.0, 0.0, 1.0];
    // (name, program, inputs, cap, ulps allowed, measured at the scale of
    // the space's largest cell). Arithmetic, shifts, masks, turns and `⌷`
    // are bit-identical; a fold's order and XLA's own transcendentals
    // differ in the last place, which a cancelled cell magnifies against
    // itself (the mixed case: one ulp of 1.0 on a cell near 0.003).
    let small: Vec<f64> = (0..48).map(|i| (i % 3) as f64).collect();
    let cases: [(&str, &str, Spaces, Option<usize>, u64); 15] = [
        // A grade over ties (a floor) and NaNs (a root of a negative), both
        // ways and along both axes: positions, so exact.
        ("grade", "{\n    INPUT:◯ □ 6 8\n    (sqrt (⌊ INPUT)) → R\n    ((⍋1R) + (10.0 × (⍒0R))) → =\n}", vec![("INPUT", vec![6, 8], grid.clone())], None, 0),
        // A walk as a scan: a carried row and a kept history.
        ("walk", "{\n    INPUT:◯ □ 6 8\n    (◇+0 INPUT) → C\n    ⍀0 INPUT → X {\n        ((C × 0.5) + (X × X)) → C\n        (C - X) → K\n    }\n    (K + (□0 C)) → =\n}", vec![("INPUT", vec![6, 8], grid.clone())], None, 0),
        // `◐` passes the value it chooses untouched: an infinity (1/0)
        // and a NaN (a root of a negative) sit on the side not chosen.
        ("pick", "{\n    INPUT:◯ □ 6 8\n    ((◐ INPUT (1.0 / INPUT) 3.0) + (◐ (INPUT < 0.5) 4.0 (sqrt (INPUT - 0.5)))) → =\n}", vec![("INPUT", vec![6, 8], small.clone())], None, 0),
        // `ind` of a comparison is its truth, also where the left side is 0.
        ("truth", "{\n    INPUT:◯ □ 6 8\n    ((ind (INPUT < 1.0)) + (ind (INPUT <= 0.0)) + (ind (INPUT == 0.0)) + (ind (INPUT >= 0.0)) + (ind (INPUT > 1.0))) → =\n}", vec![("INPUT", vec![6, 8], small.clone())], None, 0),
        ("stencil", "{\n    INPUT:◯ □ 6 8\n    ((▷0INPUT + ▽0INPUT + ▷1INPUT + ▽1INPUT) / 4.0) → M\n    (((M - INPUT) ^ 2) + (M > 0.25) + ((⍳1 INPUT) ⌈ (3.0 | (⍳0 INPUT))) + (⌊((?INPUT) × 4.0)) + (abs M) + (ind (M < INPUT))) → =\n}", vec![("INPUT", vec![6, 8], grid.clone())], None, 0),
        ("turns", "{\n    INPUT:◯ □ 6 8\n    ((1 ⌽1 INPUT) + (-1 ⌽0 INPUT) + (⌽INPUT)) → T\n    (⍉T) → U\n    (6 8 ⍴ U) → V\n    (10 ↑1 V) → W\n    ((2 ↓1 W) - (-8 ↑1 W)) → =\n}", vec![("INPUT", vec![6, 8], grid.clone())], None, 0),
        ("bound", "{\n    &[0x7A4F]:INPUT:◯ □ 6 8\n    (INPUT + INPUT) → =\n}", vec![("INPUT", vec![6, 8], grid.clone())], None, 0),
        ("lookup", "{\n    INPUT:◯ □ 6 8\n    TABLE:◯ □ 8\n    ((INPUT × 3.0) ⌷ TABLE) → =\n}", vec![("INPUT", vec![6, 8], grid.clone()), ("TABLE", vec![8], table.clone())], None, 0),
        ("matmul", "{\n    A:◯ □ 2 3 1\n    B:◯ □ 1 3 4\n    ◇+1 (A × B) → OUTPUT\n    OUTPUT → =\n}", vec![("A", vec![2, 3, 1], a.clone()), ("B", vec![1, 3, 4], b.clone())], None, 0),
        ("fold", "{\n    INPUT:◯ □ 6 8\n    (INPUT - (□1 ((◇+1 INPUT) / 8.0))) → =\n}", vec![("INPUT", vec![6, 8], grid.clone())], None, 1),
        ("scan", "{\n    INPUT:◯ □ 6 8\n    (◈+1 INPUT) → =\n}", vec![("INPUT", vec![6, 8], grid.clone())], None, 1),
        ("exp", "{\n    INPUT:◯ □ 6 8\n    (exp (INPUT × 0.1)) → =\n}", vec![("INPUT", vec![6, 8], grid.clone())], None, 1),
        ("sin", "{\n    INPUT:◯ □ 6 8\n    (sin INPUT) → =\n}", vec![("INPUT", vec![6, 8], grid.clone())], None, 1),
        ("mixed", "{\n    INPUT:◯ □ 6 8\n    ((INPUT - (□1 ((◇+1 INPUT) / 8.0))) + (◈+1 INPUT) + (exp (INPUT × 0.1)) + (sin INPUT)) → =\n}", vec![("INPUT", vec![6, 8], grid.clone())], None, 1),
        ("jacobi", "\nstep:{ U\n    (▷U + ▽U) → S\n    (S / 4.0) → =\n}\n{\n    INPUT:◯ □ 48\n    INPUT → X\n    ((INPUT / 4.0) - (step X)) ⇒ X\n    X → =\n}", vec![("INPUT", vec![48], grid.clone())], Some(200), 0),
    ];
    for (name, source, inputs, cap, ulps) in &cases {
        let block = parse_rho_program(source).unwrap();
        let options = Options { tau: 1e-12, max_sweeps: cap.unwrap_or(1) };
        let mut env: Env<f64> = Env::new();
        for (n, shape, data) in inputs {
            env.insert(n.to_string(), Grid::from(shape.clone(), data.clone()));
        }
        let meant = interpret_with(&block, &env, &options).unwrap()["OUTPUT"].cells.clone();
        let module = rho_lang::codegen::jax::emit(&block, options.tau, *cap, Precision::F64).unwrap_or_else(|e| panic!("{name}: {e}"));
        let dir = format!("target/jax_{name}");
        let feed: Vec<Vec<f64>> = inputs.iter().map(|(_, _, d)| d.clone()).collect();
        let run = rho_lang::codegen::jax::run(&module, std::path::Path::new(&dir), &feed).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(run.output.len(), meant.len(), "{name}");
        let worst = worst_scaled_ulps(&run.output, &meant);
        assert!(worst <= *ulps, "{name}: {worst} ulps of the largest cell apart, {ulps} allowed ({} in the cells' own)\n{module}", worst_ulps(&run.output, &meant));
        if cap.is_some() {
            // The loop's sweeps and its settling are the kernel's.
            let so = compile_iterating(&format!("jax_{name}_ref"), source, options.tau, options.max_sweeps, true);
            let (_, kernel_sweeps, kernel_converged) = run_iterating(&so, &feed[0], 48);
            assert_eq!(run.sweeps as i64, kernel_sweeps, "{name}: sweeps");
            assert_eq!(run.converged, kernel_converged, "{name}: converged");
        }
    }
}

#[test]
fn test_a_body_of_flows_inside_a_loop_is_stages_of_the_round() {
    if !verilator_available() {
        eprintln!("verilator not found: circuit test skipped");
        return;
    }
    use rho_lang::codegen::sv::Numbers;
    use rho_lang::numeric::Fixed;
    type Q = Fixed<32, 16>;
    // A call whose body is flows expands into a prelude the loop runs every
    // round; in the circuit each of its flows is a stage on the round's
    // streams, the update reads them, and everything restarts each round.
    // Jacobi through a body with a shift, reading INPUT from outside.
    let stencil = "\nstep:{ U\n    (▷U + ▽U) → S\n    (S / 4.0) → =\n}\n{\n    INPUT:◯ □ 48\n    INPUT → X\n    ((INPUT / 4.0) + (step X)) ⇒ X\n    X → =\n}";
    // A body with a fold and a broadcast: two passes a round, made inside.
    let centring = "\ncentre:{ U\n    (◇+1 U) → S\n    ((U - (□1 (S / 16.0))) × 0.5) → =\n}\n{\n    INPUT:◯ □ 3 16\n    INPUT → X\n    (centre X) ⇒ X\n    X → =\n}";
    // A body of two called between its arguments, one bound to the grid and
    // one to an input: X settles at twice INPUT.
    let mixed = "\nmix:{ A B\n    (A × 0.5) → H\n    (H + B) → =\n}\n{\n    INPUT:◯ □ 4 12\n    INPUT → X\n    (X mix INPUT) ⇒ X\n    X → =\n}";
    // A body whose value is a turn of the grid (a replay-paced stage the
    // update captures afresh each round), an unused flow in the body, and
    // a fold over INPUT from outside the loop, which is a stage before it,
    // once: the grid grows by that fold every round into the cap.
    let turned = "\nstepB:{ U V\n    ((◈+ U) > (-9.0 | U)) → S\n    (⍉U) → =\n}\n{\n    INPUT:◯ □ 4 12\n    (◇>0 INPUT) → X\n    ((◇>0 INPUT) + (X stepB X)) ⇒ X\n    X → =\n}";
    let grid: Vec<f64> = (0..48).map(|i| ((i as f64) * 0.37).sin() * 2.0 + (i % 5) as f64 * 0.25).collect();
    for (name, source, shape) in [("stencil", stencil, vec![48]), ("centring", centring, vec![3, 16]), ("mixed", mixed, vec![4, 12]), ("turned", turned, vec![4, 12])] {
        let inputs = vec![("INPUT", shape, grid.clone())];
        let block = parse_rho_program(source).unwrap();
        let tau = 1e-9;
        let options = Options { tau, max_sweeps: 100 };
        for numbers in [Numbers::Real, Numbers::Fixed { width: 32, frac: 16 }] {
            let meant: Vec<f64> = match numbers {
                Numbers::Real => {
                    let mut env: Env<f64> = Env::new();
                    for (n, shape, data) in &inputs {
                        env.insert(n.to_string(), Grid::from(shape.clone(), data.clone()));
                    }
                    interpret_with(&block, &env, &options).unwrap()["OUTPUT"].cells.clone()
                }
                Numbers::Fixed { .. } => {
                    let mut env: Env<Q> = Env::new();
                    for (n, shape, data) in &inputs {
                        env.insert(n.to_string(), Grid::from(shape.clone(), data.iter().map(|v| Q::from_f64(*v)).collect()));
                    }
                    interpret_with(&block, &env, &options).unwrap()["OUTPUT"].cells.iter().map(|c| c.to_f64()).collect()
                }
            };
            let circuit = rho_lang::codegen::sv::emit(&block, tau, Some(100), numbers).unwrap_or_else(|e| panic!("{name}: {e}"));
            let dir = format!("target/sv_body_{name}_{}", if matches!(numbers, Numbers::Real) { "real" } else { "fixed" });
            let feed: Vec<Vec<f64>> = circuit.inputs.iter().map(|(n, _)| inputs.iter().find(|(m, _, _)| m == n).unwrap().2.clone()).collect();
            let run = rho_lang::codegen::sv::simulate(&circuit, std::path::Path::new(&dir), &feed).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(bits(&run.output), bits(&meant), "{name} {numbers:?}: circuit vs interpreter\n{}", circuit.module);
            assert_eq!(run.converged, name != "turned", "{name} {numbers:?}: {} sweeps", run.sweeps);
            assert!(run.sweeps > 1, "{name} {numbers:?}: {} sweeps", run.sweeps);
        }
        // The sweep count is the kernel's.
        let so = compile_iterating(&format!("sv_body_{name}_ref"), source, tau, 100, true);
        let (_, kernel_sweeps, _) = run_iterating(&so, &grid, if name == "turned" { 12 } else { 48 });
        let circuit = rho_lang::codegen::sv::emit(&block, tau, Some(100), Numbers::Real).unwrap();
        let run = rho_lang::codegen::sv::simulate(&circuit, std::path::Path::new(&format!("target/sv_body_{name}_real")), std::slice::from_ref(&grid)).unwrap();
        assert_eq!(run.sweeps as i64, kernel_sweeps, "{name}: sweeps");
    }
}

#[test]
fn test_a_fixed_point_division_by_a_constant_is_a_multiplier_with_the_references_bits() {
    if !verilator_available() {
        eprintln!("verilator not found: circuit test skipped");
        return;
    }
    use rho_lang::codegen::sv::Numbers;
    use rho_lang::numeric::Fixed;
    // Constants that are no power of two, positive and negative, large and
    // small, over cells that run up to the format's edges: the quotient
    // truncated toward zero, cell for cell, in two formats.
    let source = "{\n    INPUT:◯ □ 4 8\n    ((INPUT / 3.0) + (INPUT / -7.0) + (INPUT / 0.1) + (INPUT / 1000.5) + (INPUT / 0.03) + (INPUT / 2.5) + (INPUT / -0.02)) → =\n}";
    let block = parse_rho_program(source).unwrap();
    let grid: Vec<f64> = (0..32).map(|i| ((i as f64) * 0.61).sin() * 120.0 + (i % 3) as f64 * 0.37 - 20.0).collect();
    let circuit_for = |numbers: Numbers| rho_lang::codegen::sv::emit(&block, 0.0, None, numbers).unwrap();
    for (format, width, frac) in [("32.16", 32u32, 16u32), ("16.8", 16, 8)] {
        let numbers = Numbers::Fixed { width, frac };
        let circuit = circuit_for(numbers);
        assert!(circuit.module.contains("fx_div_const("), "{format}: no magic multiplier\n{}", circuit.module);
        assert!(circuit.module.lines().filter(|l| l.contains(" x = ")).all(|l| !l.contains("fx_div(")), "{format}: a divider remains\n{}", circuit.module);
        let meant: Vec<f64> = if width == 32 {
            type Q = Fixed<32, 16>;
            let mut env: Env<Q> = Env::new();
            env.insert("INPUT".to_string(), Grid::from(vec![4, 8], grid.iter().map(|v| Q::from_f64(*v)).collect()));
            interpret_with(&block, &env, &Options { tau: 0.0, max_sweeps: 1 }).unwrap()["OUTPUT"].cells.iter().map(|c| c.to_f64()).collect()
        } else {
            type Q = Fixed<16, 8>;
            let mut env: Env<Q> = Env::new();
            env.insert("INPUT".to_string(), Grid::from(vec![4, 8], grid.iter().map(|v| Q::from_f64(*v)).collect()));
            interpret_with(&block, &env, &Options { tau: 0.0, max_sweeps: 1 }).unwrap()["OUTPUT"].cells.iter().map(|c| c.to_f64()).collect()
        };
        let run = rho_lang::codegen::sv::simulate(&circuit, std::path::Path::new(&format!("target/sv_divconst_{width}")), std::slice::from_ref(&grid)).unwrap();
        assert_eq!(bits(&run.output), bits(&meant), "{format}: circuit vs fixed-point interpreter\n{}", circuit.module);
    }
}

#[test]
fn test_a_bound_space_streams_into_the_circuit_like_any_input() {
    if !verilator_available() {
        eprintln!("verilator not found: circuit test skipped");
        return;
    }
    let source = "{\n    &[0x7A4F]:INPUT:◯ □ 4 4\n    (▷INPUT + INPUT) → =\n}";
    let block = parse_rho_program(source).unwrap();
    let grid: Vec<f64> = (0..16).map(|i| (i as f64) * 0.5 - 3.0).collect();
    let mut env: Env<f64> = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![4, 4], grid.clone()));
    let meant = interpret_with(&block, &env, &Options { tau: 0.0, max_sweeps: 1 }).unwrap()["OUTPUT"].cells.clone();
    let circuit = rho_lang::codegen::sv::emit(&block, 0.0, None, rho_lang::codegen::sv::Numbers::Real).unwrap();
    assert_eq!(circuit.inputs, vec![("INPUT".to_string(), 16)]);
    let run = rho_lang::codegen::sv::simulate(&circuit, std::path::Path::new("target/sv_bound"), &[grid]).unwrap();
    assert_eq!(bits(&run.output), bits(&meant));
}

#[test]
fn test_what_is_not_yet_a_circuit_says_so() {
    // A flow of literals alone has no shape: refused before any target.
    let err = parse_rho_program("{\n    INPUT:◯ □ 4 4\n    (1.0 + 2.0) → OUTPUT\n    OUTPUT → =\n}").unwrap_err();
    assert!(err.to_string().contains("no shape"), "{err}");
    let (source, what) = ("{\n    INPUT:◯ □ 4 4\n    (▷1 (□1 INPUT)) → =\n}", "computed value");
    let block = parse_rho_program(source).unwrap();
    let err = rho_lang::codegen::sv::emit(&block, 0.0, Some(8), rho_lang::codegen::sv::Numbers::Real).unwrap_err();
    let text = err.to_string();
    assert!(text.contains("SystemVerilog subset") && text.contains(what), "{text}");
}

#[test]
fn test_a_sweep_split_across_threads_gives_the_same_bits() {
    // A grid large enough to be split (the grain is lowered so that even
    // the folds' few lines are), with a shift on each axis, a fold, a scan
    // and a `⇒` whose largest move is gathered from the parts: the bits
    // must not depend on how many threads ran it.
    let source = r#"{
        INPUT:◯ □ 64 80
        INPUT → X
        (◇+1 X) → ROW
        ((▷0X + ▽0X + ▷1X + ▽1X) / 4.0) → M
        ((M × 0.5) + (INPUT × 0.25) + ((□1 ROW) / 80.0)) ⇒ X
        (X + (◈+1 X)) → =
    }"#;
    let block = parse_rho_program(source).unwrap();
    let input: Vec<f64> = (0..64 * 80).map(|i| ((i as f64) * 0.37).sin()).collect();
    let mut env: Env<f64> = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![64, 80], input.clone()));
    let options = Options { tau: 1e-10, max_sweeps: 100 };
    let meant = interpret_with(&block, &env, &options).unwrap()["OUTPUT"].cells.clone();
    let mut seen: Vec<Vec<u64>> = Vec::new();
    for (threads, grain, portable) in [(1, 16384, false), (4, 64, false), (7, 1, true), (0, 1, false)] {
        let name = format!("threads_{threads}_{grain}_{portable}");
        let mut codegen = LlvmCodeGen::new(&name)
            .with_tau(options.tau)
            .with_max_sweeps(options.max_sweeps)
            .with_threads(threads)
            .with_grain(grain);
        if portable {
            codegen = codegen.portable();
        }
        let ir = codegen.generate_llvm_ir(&block).unwrap();
        assert!(ir.contains(&format!("i64 {threads}, i64 {grain})")), "{ir}");
        let so_path = format!("target/{name}.so");
        codegen.compile_to_so(&ir, &so_path).unwrap();
        let (out, sweeps, converged) = run_iterating(&so_path, &input, 64 * 80);
        assert!(converged, "{name}: {sweeps} sweeps");
        assert_eq!(bits(&out), bits(&meant), "{name}");
        seen.push(bits(&out));
    }
    assert!(seen.windows(2).all(|w| w[0] == w[1]));

    // The parts are what the pool runs: one function per sweep and per
    // fold, each over [lo, hi). Here: the copy into X, the fold and the
    // sweep of ROW, the sweep of M, the round of the `⇒` (which measures
    // its own largest move as it writes), the scan and the sweep of the
    // output — seven.
    let ir = LlvmCodeGen::new("threads_ir")
        .with_tau(1e-10)
        .with_max_sweeps(100)
        .generate_llvm_ir(&block)
        .unwrap();
    let parts = ir.matches("define internal void @rho_part").count();
    assert_eq!(parts, 7, "{ir}");
    // The parts' largest moves are kept in the call's own frame.
    assert!(ir.contains("%rho.partial.p = alloca"), "{ir}");
    assert!(!ir.contains("@rho_partial"), "{ir}");
    // The bounded entrypoint keeps its inline, single-thread loops.
    let bounded = ir
        .split("define internal void @rho_bounded_body")
        .nth(1)
        .and_then(|s| s.split("\n}").next())
        .unwrap();
    assert!(!bounded.contains("rho_rt_run"), "{bounded}");
}

#[test]
fn test_a_row_stretched_over_rows_keeps_the_vector_path() {
    // A table of one row against seven rows, and a block lifted against
    // five: each chunk of four result cells reads four consecutive source
    // cells, so the sweep is vectorised. The shift in P pushes the vector
    // body off zero; it must start at the next multiple of four, or a chunk
    // straddles a row and reads past the table. The bits must not depend on
    // the threads either. A column stretched along a row stays scalar.
    let source = r#"{
        X:◯ □ 7 12
        T:◯ □ 1 12
        C:◯ □ 7 1
        Y:◯ □ 5 3 4
        B:◯ □ 3 4
        (((X × T) + (X / (T + 2.0))) + ((⍳0 X) + ▷X)) → P
        (Y - (□0 B)) → R
        (P + (X × C)) → =
    }"#;
    let block = parse_rho_program(source).unwrap();
    // No zero among the cells: a read past a table must not land on the
    // value it should have read.
    let ramp = |n: usize, k: f64| -> Vec<f64> { (0..n).map(|i| 2.0 + ((i as f64) * k).sin()).collect() };
    let inputs = [
        ("X", vec![7, 12], ramp(84, 0.37)),
        ("T", vec![1, 12], ramp(12, 1.3)),
        ("C", vec![7, 1], ramp(7, 0.9)),
        ("Y", vec![5, 3, 4], ramp(60, 0.11)),
        ("B", vec![3, 4], ramp(12, 2.1)),
    ];
    let mut env: Env<f64> = Env::new();
    for (name, shape, cells) in &inputs {
        env.insert(name.to_string(), Grid::from(shape.clone(), cells.clone()));
    }
    let meant = interpret(&block, &env, 0.0).unwrap();
    for (threads, grain) in [(1, 16384), (3, 1), (5, 1), (7, 1)] {
        let name = format!("stretch_{threads}_{grain}");
        let mut codegen = LlvmCodeGen::new(&name).with_threads(threads).with_grain(grain);
        let ir = codegen.generate_llvm_ir(&block).unwrap();
        let so_path = format!("target/{name}.so");
        codegen.compile_to_so(&ir, &so_path).unwrap();
        let lib = rho_lang::dl::Library::open(std::path::Path::new(&so_path)).unwrap();
        let spaces = kernel_spaces(&lib);
        let mut buffers: std::collections::BTreeMap<String, Vec<f64>> = spaces
            .iter()
            .map(|(n, cells, _)| {
                let given = inputs.iter().find(|(i, _, _)| i == n).map(|(_, _, c)| c.clone());
                (n.clone(), given.unwrap_or_else(|| vec![0.0; (*cells).max(1)]))
            })
            .collect();
        let table: Vec<*mut f64> = spaces.iter().map(|(n, _, _)| buffers.get_mut(n).unwrap().as_mut_ptr()).collect();
        let exec: unsafe extern "C" fn(*const *mut f64) =
            unsafe { lib.get("rho_kernel_exec_spaces").unwrap() };
        unsafe { exec(table.as_ptr()) };
        for space in ["P", "R", "OUTPUT"] {
            assert_eq!(bits(&buffers[space]), bits(&meant[space].cells), "{name}: {space}");
        }
    }
    let ir = LlvmCodeGen::new("stretch_plan").generate_llvm_ir(&block).unwrap();
    assert!(ir.contains("; Flow 1: sweep 84 cells (scalar 0..4, 4-wide vector 4..80"), "{ir}");
    assert!(ir.contains("; Flow 2: sweep 60 cells (scalar 0..0, 4-wide vector 0..56"), "{ir}");
    // The output stretches a column of seven along rows of twelve: scalar.
    assert!(ir.contains("; Flow 3: sweep 84 cells (scalar)\n"), "{ir}");
}

#[test]
fn test_a_grid_transformed_in_place_reads_its_cells_as_they_were() {
    // A null output pointer makes the two-pointer form write over its
    // input. A flow into OUTPUT that reads INPUT at another cell read cells
    // already written: here every cell its left neighbour's new value.
    let source = r#"{
        INPUT:◯ □ 64 1
        ((▷INPUT) + (2.0 × INPUT) + (-1 ⌽ INPUT)) → =
    }"#;
    let block = parse_rho_program(source).unwrap();
    let input: Vec<f64> = (0..64).map(|i| 1.0 + (i as f64 * 0.7).sin()).collect();
    let mut env: Env<f64> = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![64, 1], input.clone()));
    let meant = interpret(&block, &env, 0.0).unwrap()["OUTPUT"].cells.clone();
    for threads in [1, 4] {
        let name = format!("in_place_{threads}");
        let mut codegen = LlvmCodeGen::new(&name).with_threads(threads).with_grain(1);
        let ir = codegen.generate_llvm_ir(&block).unwrap();
        let so_path = format!("target/{name}.so");
        codegen.compile_to_so(&ir, &so_path).unwrap();
        let lib = rho_lang::dl::Library::open(std::path::Path::new(&so_path)).unwrap();
        let func: unsafe extern "C" fn(*const f64, *mut f64) =
            unsafe { lib.get("rho_kernel_exec_with_args").unwrap() };
        // Apart, and then in place.
        let mut out = vec![0.0; 64];
        unsafe { func(input.as_ptr(), out.as_mut_ptr()) };
        assert_eq!(bits(&out), bits(&meant), "{name}, apart");
        let mut grid = input.clone();
        // The kernel writes the grid it reads: the pointer is a mutable one.
        unsafe { func(grid.as_mut_ptr().cast_const(), std::ptr::null_mut()) };
        assert_eq!(bits(&grid), bits(&meant), "{name}, in place");
    }
}

#[test]
fn test_a_flow_that_reads_its_own_space_reads_it_as_it_was() {
    // The interpreter computes a flow whole, then stores it: every cell
    // reads the values from before. The kernel wrote in place, so a shift,
    // a rotation, a reversal or a gather of the target read cells the sweep
    // had already overwritten, in an order that depended on the vectors and
    // the threads.
    let source = r#"{
        X:◯ □ 6 12
        P:◯ □ 1 12
        (X × 2.0) → Y
        (▷Y + Y) → Y
        (1 ⌽ Y) - (0.5 × Y) → Y
        (⌽Y + Y) → Y
        ((((⍳0 Y) × 12.0) + P) ⌷ Y) + Y → Y
        (Y × 3.0) → Y
        (Y + X) → OUTPUT
        OUTPUT → =
    }"#;
    let block = parse_rho_program(source).unwrap();
    let ramp = |n: usize, k: f64| -> Vec<f64> { (0..n).map(|i| 2.0 + ((i as f64) * k).sin()).collect() };
    // Each cell's partner in its row: 0 <-> 1, 2 <-> 3, ...
    let partners: Vec<f64> = (0..12).map(|j| (j ^ 1) as f64).collect();
    let inputs = [
        ("X", vec![6, 12], ramp(72, 0.37)),
        ("P", vec![1, 12], partners),
    ];
    let mut env: Env<f64> = Env::new();
    for (name, shape, cells) in &inputs {
        env.insert(name.to_string(), Grid::from(shape.clone(), cells.clone()));
    }
    let meant = interpret(&block, &env, 0.0).unwrap();
    for (threads, grain) in [(1, 16384), (3, 1), (5, 1)] {
        let name = format!("own_space_{threads}_{grain}");
        let mut codegen = LlvmCodeGen::new(&name).with_threads(threads).with_grain(grain);
        let ir = codegen.generate_llvm_ir(&block).unwrap();
        let so_path = format!("target/{name}.so");
        codegen.compile_to_so(&ir, &so_path).unwrap();
        let lib = rho_lang::dl::Library::open(std::path::Path::new(&so_path)).unwrap();
        let spaces = kernel_spaces(&lib);
        let mut buffers: std::collections::BTreeMap<String, Vec<f64>> = spaces
            .iter()
            .map(|(n, cells, _)| {
                let given = inputs.iter().find(|(i, _, _)| i == n).map(|(_, _, c)| c.clone());
                (n.clone(), given.unwrap_or_else(|| vec![0.0; (*cells).max(1)]))
            })
            .collect();
        let table: Vec<*mut f64> = spaces.iter().map(|(n, _, _)| buffers.get_mut(n).unwrap().as_mut_ptr()).collect();
        let exec: unsafe extern "C" fn(*const *mut f64) =
            unsafe { lib.get("rho_kernel_exec_spaces").unwrap() };
        unsafe { exec(table.as_ptr()) };
        assert_eq!(bits(&buffers["OUTPUT"]), bits(&meant["OUTPUT"].cells), "{name}");
    }
    // A copy for each flow that reads its target elsewhere, and none for
    // the one that reads it at the cell it writes: four in the pool's body
    // and four in the bounded entrypoint's.
    let ir = LlvmCodeGen::new("own_space_plan").generate_llvm_ir(&block).unwrap();
    assert_eq!(ir.matches("is read elsewhere than where it is written").count(), 8, "{ir}");
}

#[test]
fn test_a_function_of_two_can_be_written_between_its_arguments() {
    // `A mix B` is `mix A B`, bit for bit.
    let input: Vec<f64> = (0..8).map(|i| (i as f64 * 0.9).sin()).collect();
    let aux: Vec<f64> = (0..8).map(|i| (i as f64 * 0.7).cos()).collect();
    let inputs = [("INPUT", vec![8, 1], input.clone()), ("AUX", vec![8, 1], aux.clone())];
    let run = |name: &str, flow: &str| {
        let source = format!(
            "\nmix:{{ A B ((A × 0.25) + (B × 0.75)) }}\nsmooth:{{ X ((▷X + X + ▽X) / 3.0) }}\n{{\n    INPUT:◯ □ 8 1\n    AUX:◯ □ 8 1\n    {flow} → =\n}}"
        );
        let (out, meant) = kernel_and_interpreter(name, &source, &inputs);
        assert_eq!(bits(&out), bits(&meant), "{flow}");
        out
    };
    let prefix = run("infix_prefix", "(mix INPUT AUX)");
    assert_eq!(bits(&run("infix_plain", "INPUT mix AUX")), bits(&prefix));
    for i in 0..8 {
        assert_eq!(prefix[i], input[i] * 0.25 + aux[i] * 0.75);
    }

    // Looser than the arithmetic on either side, and to the left.
    assert_eq!(
        bits(&run("infix_loose", "INPUT + 1.0 mix AUX × 2.0")),
        bits(&run("infix_loose_explicit", "(INPUT + 1.0) mix (AUX × 2.0)"))
    );
    assert_eq!(
        bits(&run("infix_left", "INPUT mix AUX mix INPUT")),
        bits(&run("infix_left_explicit", "(INPUT mix AUX) mix INPUT"))
    );
    // Tighter than a comparison, so `ind (A mix B > C)` compares the mix.
    assert_eq!(
        bits(&run("infix_compare", "ind (INPUT mix AUX > 0.5)")),
        bits(&run("infix_compare_explicit", "ind ((INPUT mix AUX) > 0.5)"))
    );
    // A prefix call keeps binding tighter than the arithmetic around it.
    assert_eq!(
        bits(&run("infix_prefix_tight", "1.0 + mix INPUT AUX")),
        bits(&run("infix_prefix_tight_explicit", "1.0 + (mix INPUT AUX)"))
    );
    // Other operands: a shifted space, a fold, a literal.
    assert_eq!(
        bits(&run("infix_operands", "▷INPUT mix 2.0")),
        bits(&run("infix_operands_explicit", "(▷INPUT) mix 2.0"))
    );
    // A `-` right after a function's name is a sign on its argument, since
    // the name is not an operand: `INPUT mix -1.0` is not `(INPUT mix) - 1.0`,
    // and `exp -1.0` is not `exp - 1.0`.
    let signed = run("infix_signed", "INPUT mix -1.0");
    for i in 0..8 {
        assert_eq!(signed[i], input[i] * 0.25 - 0.75);
    }
    let scaled = run("builtin_signed", "INPUT × exp -1.0");
    for i in 0..8 {
        assert_eq!(scaled[i], input[i] * (-1.0f64).exp());
    }

    // Only a function of two goes between its arguments.
    let source = "\nsmooth:{ X ((▷X + X + ▽X) / 3.0) }\n{\n    INPUT:◯ □ 8 1\n    (INPUT smooth INPUT) → =\n}";
    let err = parse_rho_program(source).unwrap_err();
    assert!(err.to_string().contains("only a function of two"), "{err}");
    let source = "\nblend:{ A B W ((A × W) + (B × (1.0 - W))) }\n{\n    INPUT:◯ □ 8 1\n    (INPUT blend INPUT) → =\n}";
    let err = parse_rho_program(source).unwrap_err();
    assert!(err.to_string().contains("`blend` takes 3"), "{err}");

    // Inside a `⇒`, with a body of flows: the prelude again.
    let source = r#"
relax:{ U B
    (▷U + ▽U) → S
    ((B / 4.0) - (S / 4.0)) → =
}
{
    INPUT:◯ □ 6 1
    INPUT → X
    (X relax INPUT) ⇒ X
    X → =
}"#;
    let block = parse_rho_program(source).unwrap();
    let b: Vec<f64> = vec![1.0, -2.0, 3.0, 0.5, -1.5, 2.0];
    let mut env: Env<f64> = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![6, 1], b.clone()));
    let options = Options { tau: 1e-12, max_sweeps: 500 };
    let meant = interpret_with(&block, &env, &options).unwrap()["OUTPUT"].cells.clone();
    let so = compile_iterating("infix_fixed_point", source, options.tau, options.max_sweeps, true);
    let (out, _, converged) = run_iterating(&so, &b, 6);
    assert!(converged);
    assert_eq!(bits(&out), bits(&meant));
    for i in 0..6 {
        let left = if i == 0 { 0.0 } else { out[i - 1] };
        let right = if i == 5 { 0.0 } else { out[i + 1] };
        assert!((4.0 * out[i] + left + right - b[i]).abs() < 1e-10);
    }
}

#[test]
fn test_a_call_inside_a_fixed_point_runs_its_flows_every_round() {
    // A prelude that ran once, before the loop, would see only the starting
    // value: the mean of INPUT, not of the iterate. X = 0.5 (X - mean X)
    // then contracts to zero only if the mean is taken afresh each round.
    let source = r#"
center:{ U
    (◇+ U) → M
    (U - (M / 8.0)) → =
}
{
    INPUT:◯ □ 8
    INPUT → X
    ((center X) × 0.5) ⇒ X
    X → =
}"#;
    let block = parse_rho_program(source).unwrap();
    let b: Vec<f64> = vec![1.0, -2.0, 3.0, 0.5, -1.5, 2.0, 4.0, -0.5];
    let mut env: Env<f64> = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![8], b.clone()));
    let options = Options { tau: 1e-12, max_sweeps: 500 };
    let meant = interpret_with(&block, &env, &options).unwrap()["OUTPUT"].cells.clone();
    for simd in [true, false] {
        let so = compile_iterating(
            &format!("fn_prelude_fold_{}", if simd { "simd" } else { "scalar" }),
            source,
            options.tau,
            options.max_sweeps,
            simd,
        );
        let (out, sweeps, converged) = run_iterating(&so, &b, 8);
        assert!(converged, "sweeps {sweeps}");
        assert_eq!(bits(&out), bits(&meant));
        assert!(out.iter().all(|v| v.abs() < 1e-11), "{out:?}");
    }

    // The prelude is inside the loop in the IR, one sweep per flow, and an
    // argument that is an expression is bound there as well.
    let source = r#"
relax:{ U ((▷U + ▽U) / 4.0) }
{
    INPUT:◯ □ 6 1
    INPUT → X
    ((INPUT / 4.0) - (relax (X × 1.0))) ⇒ X
    X → =
}"#;
    let block = parse_rho_program(source).unwrap();
    let ir = LlvmCodeGen::new("fn_prelude_arg")
        .with_tau(1e-12)
        .with_max_sweeps(500)
        .generate_llvm_ir(&block)
        .unwrap();
    assert!(ir.contains("Iterate 2 prelude 0"), "{ir}");
    let prelude_at = ir.find("Iterate 2 prelude 0").unwrap();
    let round_at = ir.find("Iterate 2 round").unwrap();
    let header_at = ir.find("it2.header:").unwrap();
    assert!(header_at < prelude_at && prelude_at < round_at, "{ir}");
    let b: Vec<f64> = vec![1.0, -2.0, 3.0, 0.5, -1.5, 2.0];
    let mut env: Env<f64> = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![6, 1], b.clone()));
    let options = Options { tau: 1e-12, max_sweeps: 500 };
    let meant = interpret_with(&block, &env, &options).unwrap()["OUTPUT"].cells.clone();
    let so = compile_iterating("fn_prelude_arg", source, options.tau, options.max_sweeps, true);
    let (out, _, converged) = run_iterating(&so, &b, 6);
    assert!(converged);
    assert_eq!(bits(&out), bits(&meant));
    for i in 0..6 {
        let left = if i == 0 { 0.0 } else { out[i - 1] };
        let right = if i == 5 { 0.0 } else { out[i + 1] };
        assert!((4.0 * out[i] + left + right - b[i]).abs() < 1e-10);
    }

    // The analysis reads the prelude as part of the loop: the iterate is
    // unknown, so a claim on it after the loop is not proved, and not
    // wrongly refuted either.
    let report = analyze(
        r#"
step:{ U
    (U × 0.5) → S
    (S + 1.0) → =
}
{
    INPUT:◯ □ 4 1
    INPUT → X
    (step X) ⇒ X
    ! (X >= 0)
    X → =
}"#,
    );
    assert_eq!(report.constraints.len(), 1);
    assert!(
        matches!(report.constraints[0].verdict, Verdict::Unproven(_)),
        "{:?}",
        report.constraints[0].verdict
    );
}

#[test]
fn test_an_intermediate_read_once_cell_for_cell_is_computed_inside_its_reader() {
    // A and B are each read by one later flow, cell for cell: their sweeps
    // are folded into the reader's and run only for a caller who passes a
    // buffer for the space. D is read under a shift and stays a sweep of
    // its own; the fold's operand may be a fused space.
    let source = "{\n    INPUT:◯ □ 6 8\n    (INPUT × 0.5) → A\n    (A + 1.0) → B\n    ((B × B) - (□1 (◇+1 B))) → D\n    (▷1D + D) → =\n}";
    let block = parse_rho_program(source).unwrap();
    let mut codegen = LlvmCodeGen::new("fusion_chain");
    let ir = codegen.generate_llvm_ir(&block).unwrap();
    assert!(ir.contains("; [A] is fused into its reader"), "{ir}");
    assert!(ir.contains("; [B] is fused into its reader"), "{ir}");
    assert!(!ir.contains("; [D] is fused into its reader"), "{ir}");
    let so = "target/fusion_chain.so";
    codegen.compile_to_so(&ir, so).unwrap();
    let grid: Vec<f64> = (0..48).map(|i| ((i as f64) * 0.7).sin() * 3.0 + (i % 7) as f64 * 0.125).collect();
    let mut env: Env<f64> = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![6, 8], grid.clone()));
    let meant = interpret_with(&block, &env, &Options { tau: 0.0, max_sweeps: 1 }).unwrap();
    // The two-pointer entry: the intermediates are the kernel's.
    let (out, _, _) = run_iterating(so, &grid, 48);
    assert_eq!(bits(&out), bits(&meant["OUTPUT"].cells));
    // The spaces entry, with and without buffers for A and B: the output is
    // the same, and a buffer passed for a fused space is filled all the same.
    let lib = rho_lang::dl::Library::open(std::path::Path::new(so)).unwrap();
    let spaces: unsafe extern "C" fn(*const *mut f64) = unsafe { lib.get("rho_kernel_exec_spaces").unwrap() };
    let order = kernel_spaces(&lib);
    for pass_intermediates in [false, true] {
        let mut bufs: Vec<Vec<f64>> = order.iter().map(|(_, cells, _)| vec![0.0; *cells]).collect();
        let mut ptrs: Vec<*mut f64> = Vec::new();
        for (k, (name, _, _)) in order.iter().enumerate() {
            if name == "INPUT" {
                bufs[k] = grid.clone();
            }
            let give = name == "INPUT" || name == "OUTPUT" || pass_intermediates;
            ptrs.push(if give { bufs[k].as_mut_ptr() } else { std::ptr::null_mut() });
        }
        unsafe { spaces(ptrs.as_ptr()) };
        for (k, (name, _, _)) in order.iter().enumerate() {
            if name == "OUTPUT" || (pass_intermediates && name != "INPUT") {
                assert_eq!(bits(&bufs[k]), bits(&meant[name.as_str()].cells), "{name}, intermediates passed: {pass_intermediates}");
            }
        }
    }
}

#[test]
fn test_a_fold_is_not_copied_into_a_reader_that_names_it_twice() {
    // S is a fold the next flow names three times. Fused, each copy would
    // run the fold again as a pass of its own (a repeated cell expression is
    // merged by LLVM; a repeated loop is not), so S keeps its sweep. R is a
    // fold named once and still goes into its reader.
    let source = "{\n    X:◯ □ 4 8\n    (◇+1 X) → S\n    (◇+1 (X × 2.0)) → R\n    (((S × S) + S) + R) → =\n}";
    let block = parse_rho_program(source).unwrap();
    let mut codegen = LlvmCodeGen::new("fusion_fold");
    let ir = codegen.generate_llvm_ir(&block).unwrap();
    assert!(!ir.contains("; [S] is fused into its reader"), "{ir}");
    assert!(ir.contains("; [R] is fused into its reader"), "{ir}");
    let grid: Vec<f64> = (0..32).map(|i| ((i as f64) * 0.7).sin() * 3.0).collect();
    let mut env: Env<f64> = Env::new();
    env.insert("X".to_string(), Grid::from(vec![4, 8], grid.clone()));
    let meant = interpret(&block, &env, 0.0).unwrap()["OUTPUT"].cells.clone();
    let out = run_spaces("fusion_fold", source, &[("X", grid), ("OUTPUT", vec![0.0; 4])]);
    assert_eq!(bits(&out["OUTPUT"]), bits(&meant));
}

#[test]
fn test_a_bodys_flows_inside_a_loop_are_computed_inside_the_round() {
    // The body's S and its value are read once each: one sweep a round.
    let source = "\nstep:{ U\n    (▷U + ▽U) → S\n    (S / 4.0) → =\n}\n{\n    INPUT:◯ □ 48\n    INPUT → X\n    ((INPUT / 4.0) + (step X)) ⇒ X\n    X → =\n}";
    let block = parse_rho_program(source).unwrap();
    let mut codegen = LlvmCodeGen::new("fusion_body").with_tau(1e-9).with_max_sweeps(100);
    let ir = codegen.generate_llvm_ir(&block).unwrap();
    assert!(ir.contains("; [step·1·S] is fused into its reader"), "{ir}");
    assert!(ir.contains("; [step·1·=] is fused into its reader"), "{ir}");
    let so = "target/fusion_body.so";
    codegen.compile_to_so(&ir, so).unwrap();
    let grid: Vec<f64> = (0..48).map(|i| ((i as f64) * 0.37).sin() * 2.0 + (i % 5) as f64 * 0.25).collect();
    let mut env: Env<f64> = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![48], grid.clone()));
    let options = Options { tau: 1e-9, max_sweeps: 100 };
    let meant = interpret_with(&block, &env, &options).unwrap()["OUTPUT"].cells.clone();
    let (out, sweeps, converged) = run_iterating(so, &grid, 48);
    assert_eq!(bits(&out), bits(&meant));
    assert!(converged && sweeps > 1, "{sweeps} sweeps");
}

#[test]
fn test_scratch_is_kept_between_calls_and_the_bits_do_not_change() {
    // An intermediate no caller asked for, a fold's lines and a loop's next
    // grid are made once and kept; the second and third call reuse them.
    let source = "{\n    INPUT:◯ □ 64 1024\n    (INPUT × 0.5) → A\n    (A - (□1 ((◇+1 A) / 1024.0))) → X\n    ((X × 0.5) + (▷1X × 0.25)) ⇒ X\n    X → =\n}";
    let block = parse_rho_program(source).unwrap();
    let mut codegen = LlvmCodeGen::new("kept_scratch").with_tau(1e-9).with_max_sweeps(50);
    let ir = codegen.generate_llvm_ir(&block).unwrap();
    assert!(ir.contains("@rho_rt_scratch(ptr @rho_keep"), "{ir}");
    assert!(!ir.contains("call ptr @malloc("), "{ir}");
    let so = "target/kept_scratch.so";
    codegen.compile_to_so(&ir, so).unwrap();
    let grid: Vec<f64> = (0..65536).map(|i| ((i as f64) * 0.11).cos() * 4.0 + (i % 9) as f64 * 0.5).collect();
    let mut env: Env<f64> = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![64, 1024], grid.clone()));
    let meant = interpret_with(&block, &env, &Options { tau: 1e-9, max_sweeps: 50 }).unwrap()["OUTPUT"].cells.clone();
    let lib = rho_lang::dl::Library::open(std::path::Path::new(so)).unwrap();
    let func: unsafe extern "C" fn(*const f64, *mut f64) = unsafe { lib.get("rho_kernel_exec_with_args").unwrap() };
    for call in 0..3 {
        let mut out = vec![0.0f64; 65536];
        unsafe { func(grid.as_ptr(), out.as_mut_ptr()) };
        assert_eq!(bits(&out), bits(&meant), "call {call}");
    }
}

#[test]
fn test_rhoc_run_takes_files_in_and_gives_the_spaces_back() {
    // `--run SPACE=FILE` feeds an input from text or raw doubles and runs
    // the kernel; OUTPUT comes back on stdout, `--write` puts any written
    // space in a file, and a loop reports its sweeps.
    let dir = std::path::Path::new("target/rhoc_run");
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("p.rho"), "step:{ U\n    (▷U + ▽U) → S\n    (S / 4.0) → =\n}\n{\n    INPUT:◯ □ 2 4\n    (INPUT × 2.0) → A\n    A → X\n    ((INPUT / 4.0) + (step X)) ⇒ X\n    X → =\n}\n").unwrap();
    std::fs::write(dir.join("in.txt"), "1 2 3 4\n5 6 7 8\n").unwrap();
    let grid = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let block = parse_rho_program(&std::fs::read_to_string(dir.join("p.rho")).unwrap()).unwrap();
    let mut env: Env<f64> = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![2, 4], grid.clone()));
    let meant = interpret_with(&block, &env, &Options { tau: 1e-9, max_sweeps: 200 }).unwrap();
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_rhoc"))
        .current_dir(dir)
        .args(["p.rho", "-o", "p.so", "--tau", "1e-9", "--max-iter", "200", "--run", "INPUT=in.txt", "--write", "A=a.bin"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    let printed: Vec<f64> = stdout.lines().rev().take(2).collect::<Vec<_>>().into_iter().rev().flat_map(|l| l.split_whitespace().map(|w| w.parse::<f64>().unwrap()).collect::<Vec<_>>()).collect();
    assert_eq!(bits(&printed), bits(&meant["OUTPUT"].cells), "{stdout}");
    let a: Vec<f64> = std::fs::read(dir.join("a.bin")).unwrap().as_chunks::<8>().0.iter().map(|c| f64::from_le_bytes(*c)).collect();
    assert_eq!(bits(&a), bits(&meant["A"].cells));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("sweeps ") && stderr.contains("converged yes"), "{stderr}");
    // A missing input is named, with the flag to give it.
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_rhoc")).current_dir(dir).args(["p.rho", "-o", "p.so", "--max-iter", "200", "--write", "A=a.bin"]).output().unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("--run INPUT=FILE"));
}

#[test]
fn test_every_error_a_program_can_raise_names_its_line() {
    // Malformed programs of every kind the front end and the lowering can
    // refuse: each refusal carries the line it points at, never line 0.
    let cases: [(&str, &str); 14] = [
        ("unknown glyph", "{\n    INPUT:◯ □ 4\n    (INPUT ⊕ 1.0) → =\n}"),
        ("undeclared space", "{\n    INPUT:◯ □ 4\n    (INPUT + Y) → =\n}"),
        ("shape mismatch", "{\n    A:◯ □ 4\n    B:◯ □ 5\n    (A + B) → =\n}"),
        ("loop without a start", "{\n    INPUT:◯ □ 4\n    (X × 0.5) ⇒ X\n    X → =\n}"),
        ("loop changes the shape", "{\n    INPUT:◯ □ 4 4\n    INPUT → X\n    (◇+1 X) ⇒ X\n    X → =\n}"),
        ("unknown function", "{\n    INPUT:◯ □ 4\n    (blur INPUT) → =\n}"),
        ("wrong arity", "f:{ A B (A + B) }\n{\n    INPUT:◯ □ 4\n    (f INPUT) → =\n}"),
        ("caller's space inside a body", "f:{ A (A + INPUT) }\n{\n    INPUT:◯ □ 4\n    (f INPUT) → =\n}"),
        ("gather from a computed value", "{\n    INPUT:◯ □ 4\n    (INPUT ⌷ (INPUT × 2.0)) → =\n}"),
        ("unbalanced parenthesis", "{\n    INPUT:◯ □ 4\n    ((INPUT + 1.0) → =\n}"),
        ("no output", "{\n    INPUT:◯ □ 4\n    (INPUT + 1.0) → A\n}"),
        ("bad number", "{\n    INPUT:◯ □ 4\n    (INPUT + 1.0.0) → =\n}"),
        ("axis out of range", "{\n    INPUT:◯ □ 4\n    (▷3INPUT) → =\n}"),
        ("take of a computed value", "{\n    INPUT:◯ □ 4\n    (2 ↑ (INPUT + 1.0)) → =\n}"),
    ];
    for (what, source) in cases {
        let text = match parse_rho_program(source) {
            Err(e) => e.to_string(),
            Ok(block) => {
                let mut codegen = LlvmCodeGen::new("diag").with_max_sweeps(4);
                match rho_lang::solver::ConstraintSolver::verify_at(&block, 0.0, rho_lang::numeric::Precision::F64)
                    .map_err(|e| block.attribute(e))
                    .and_then(|_| codegen.generate_llvm_ir(&block).map_err(|e| block.attribute(e)))
                {
                    Err(e) => e.to_string(),
                    Ok(_) => panic!("{what}: accepted\n{source}"),
                }
            }
        };
        let line: Option<usize> = text
            .split("Line ")
            .nth(1)
            .and_then(|rest| rest.split(|c: char| !c.is_ascii_digit()).next())
            .and_then(|n| n.parse().ok());
        assert!(line.is_some_and(|l| l > 0), "{what}: no line in: {text}");
    }
}

#[test]
fn test_zeroize_overwrites_what_a_call_left_on_the_stack() {
    // The spaces of this kernel are small enough to live on the stack of
    // the entrypoint. After a call, the stack below the caller still holds
    // A's cells (3000 to 3300, a range garbage does not fall in); after
    // rho_kernel_zeroize it holds none, and the next call is unchanged.
    // The scanner reads memory it did not write, on purpose: it is C at
    // -O0, called from the same frame as the kernel and so at its depth.
    let source = "{\n    INPUT:◯ □ 4 64\n    (INPUT × 3.0) → A\n    ((▷A + A) + 0.5) → B\n    (B - (A × 0.25)) → =\n}";
    let block = parse_rho_program(source).unwrap();
    let mut codegen = LlvmCodeGen::new("zeroize");
    let ir = codegen.generate_llvm_ir(&block).unwrap();
    assert!(ir.contains("define void @rho_kernel_zeroize()"), "{ir}");
    let so = "target/zeroize.so";
    codegen.compile_to_so(&ir, so).unwrap();

    let scan_c = "target/zeroize_scan.c";
    let scan_so = "target/zeroize_scan.so";
    std::fs::write(
        scan_c,
        "#include <string.h>\nlong scan(long bytes, double lo, double hi) {\n    unsigned char buf[bytes];\n    long n = 0;\n    for (long i = 0; i + 8 <= bytes; i += 8) {\n        double d;\n        memcpy(&d, buf + i, 8);\n        if (d >= lo && d < hi) n++;\n    }\n    return n;\n}\n",
    )
    .unwrap();
    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let built = std::process::Command::new(&cc).args(["-O0", "-shared", "-fPIC", "-o", scan_so, scan_c]).status();
    if !built.is_ok_and(|s| s.success()) {
        eprintln!("skipping the stack scan: {cc} did not build it");
        return;
    }

    let input: Vec<f64> = (0..256).map(|i| 1000.0 + (i as f64) * 0.375).collect();
    let lib = rho_lang::dl::Library::open(std::path::Path::new(so)).unwrap();
    let scanner = rho_lang::dl::Library::open(std::path::Path::new(scan_so)).unwrap();
    let exec: unsafe extern "C" fn(*const f64, *mut f64) =
        unsafe { lib.get("rho_kernel_exec_with_args").unwrap() };
    let zeroize: unsafe extern "C" fn() = unsafe { lib.get("rho_kernel_zeroize").unwrap() };
    let scan: unsafe extern "C" fn(i64, f64, f64) -> i64 = unsafe { scanner.get("scan").unwrap() };
    let mut out = vec![0.0; 256];
    unsafe { exec(input.as_ptr(), out.as_mut_ptr()) };
    let first = bits(&out);
    let left = unsafe { scan(1 << 20, 3000.0, 3300.0) };
    unsafe { exec(input.as_ptr(), out.as_mut_ptr()) };
    unsafe { zeroize() };
    let after = unsafe { scan(1 << 20, 3000.0, 3300.0) };
    unsafe { exec(input.as_ptr(), out.as_mut_ptr()) };
    // Most of A's 256 cells: the calls in between overwrite a few.
    assert!(left > 128, "a call should leave A's cells below the caller, found {left}");
    assert_eq!(after, 0, "zeroize left {after} of them");
    assert_eq!(bits(&out), first);
}

#[test]
fn test_constant_time_refuses_what_could_follow_a_secret() {
    use rho_lang::consttime::check;
    let public: std::collections::BTreeSet<String> = ["T".to_string()].into_iter().collect();
    let breaches = |body: &str| -> Vec<String> {
        let block = parse_rho_program(&format!("{{\n    X:◯ □ 8\n    T:◯ □ 8\n{body}\n}}")).unwrap();
        check(&block, &public).into_iter().map(|b| format!("{}: {}", b.line, b.detail)).collect()
    };
    // Fine: positions from ⍳ and a public table, through an intermediate;
    // division and residue by constants; shifts, masks, a whole power.
    let fine = breaches(
        "    ((⍳0 X) + T) → P\n    (P ⌷ X) → Q\n    ((Q / 4.0) + (3.0 | Q) + ▷Q + (ind (Q > 1.0)) + (Q ^ 2)) → =",
    );
    assert!(fine.is_empty(), "{fine:?}");
    // A function's parameter bound to the table stays public through it.
    let block = parse_rho_program(
        "pick:{ F P ((((⍳0 F) × 8.0) + P) ⌷ F) }\n{\n    X:◯ □ 8\n    T:◯ □ 8\n    (pick X T) → =\n}",
    )
    .unwrap();
    assert!(check(&block, &public).is_empty());
    for (body, rule) in [
        ("    (X / (T + X)) → =", "`/`"),
        ("    (X | 3.0) → =", "`|`"),
        ("    (sqrt X) → =", "`sqrt`"),
        ("    (exp X) → =", "`exp`"),
        ("    (X ^ 0.5) → =", "`^`"),
        ("    (X ⌷ T) → =", "`⌷`"),
        ("    ((⍳0 X) + X) → P\n    (P ⌷ T) → =", "`⌷`"),
        ("    X → Y\n    (Y × 0.5) ⇒ Y\n    Y → =", "`⇒`"),
    ] {
        let found = breaches(body);
        assert!(found.len() == 1 && found[0].contains(rule), "{body}: {found:?}");
        assert!(!found[0].starts_with("0:"), "a breach names its line: {found:?}");
    }
}

#[test]
fn test_explain_says_what_each_flow_became() {
    // A gather (vector), a gather from the space it writes (vector, from a
    // copy of the space), a table row stretched over rows (vector), a column stretched
    // along rows (one cell at a time), an
    // intermediate fused into its reader, a fold computed first, a `⇒`.
    let source = r#"{
        X:◯ □ 4 8
        T:◯ □ 1 8
        P:◯ □ 4 8
        (P ⌷ X) → G
        (P ⌷ G) → G
        (X × T) → C
        (C + 1.0) → A
        ((A + G) + (□1 (◇+1 C))) → B
        (B × 2.0) → Y
        ((Y × 0.5) + (X × 0.25)) ⇒ Y
        (Y + B) → =
    }"#;
    let block = parse_rho_program(source).unwrap();
    let mut codegen = LlvmCodeGen::new("explain").with_max_sweeps(8);
    assert!(codegen.explain().is_empty(), "nothing to say before the IR");
    codegen.generate_llvm_ir(&block).unwrap();
    let text = codegen.explain();
    let row = |target: &str| -> String {
        text.lines()
            .find(|l| l.split_whitespace().nth(2) == Some(target))
            .unwrap_or_else(|| panic!("no row for {target}:\n{text}"))
            .to_string()
    };
    assert_eq!(text.matches("G            32  vector ×4").count(), 2, "{text}");
    assert!(row("C").contains("vector ×4, rows stretched over rows"), "{text}");
    assert!(row("B").contains("scalar: a stretched read is not contiguous"), "{text}");
    assert!(row("B").contains("1 fold pass first"), "{text}");
    assert!(text.contains("↳ fused into it: A\n"), "{text}");
    assert!(text.contains("every round of ⇒ Y"), "{text}");
    assert!(text.contains("  a call: 6 sweeps, 1 fold pass\n"), "{text}");
    assert!(text.contains("  ⇒ Y: 1 sweep and 0 fold passes a round, at most 8 rounds\n"), "{text}");
    assert!(text.contains("fused: 1 intermediate,"), "{text}");
    // The bounded entrypoint emits the flows again; they are said once.
    assert_eq!(text.matches("a stretched read is not contiguous").count(), 1, "{text}");
}

#[test]
fn test_explain_counts_a_circuits_products() {
    // Of two variables, by a constant, by one bit, and a division by a
    // constant; a power of two would be a shift and is not counted.
    let source = "{\n    X:◯ □ 1 8\n    Y:◯ □ 1 8\n    ((X × Y) + (X × 3.0) + (X × (ind (Y > 0.0))) + (X / 3.0) + (X × 2.0)) → =\n}";
    let block = parse_rho_program(source).unwrap();
    use rho_lang::codegen::sv::{emit, Numbers};
    let circuit = emit(&block, 0.0, None, Numbers::Fixed { width: 32, frac: 16 }).unwrap();
    assert!(
        circuit.explain.contains(
            "products: 1 of two variables, 1 by a constant, 1 by one bit (an AND); divisions: 1 by a constant"
        ),
        "{}",
        circuit.explain
    );
    assert!(circuit.explain.contains("1  OUTPUT"), "{}", circuit.explain);
    // In `real` the products are not counted: such a circuit is simulated, not built.
    let real = emit(&block, 0.0, None, Numbers::Real).unwrap();
    assert!(real.explain.contains("counted in fixed point"), "{}", real.explain);
}

#[test]
fn test_a_parts_loads_come_in_slot_order() {
    // A part loads the pointers it needs from the call's table at its
    // entry, `%cS` from slot S. The folds among them were keyed by their
    // node's address, so their order followed the allocator: the same
    // program could give other IR from a build that allocated differently.
    // The loads now come in slot order.
    let source = "{\n    INPUT:◯ □ 6 8\n    (exp INPUT) → E\n    (E / (□1 (◇+1 E))) → N\n    (N + (◈+0 N) + (□1 (◇>1 N))) → =\n}";
    let block = parse_rho_program(source).unwrap();
    let ir = LlvmCodeGen::new("slot_order").generate_llvm_ir(&block).unwrap();
    let mut parts = 0;
    for part in ir.split("define internal void @rho_part").skip(1) {
        let slots: Vec<usize> = part
            .lines()
            .skip(2)
            .take_while(|l| l.contains("getelementptr ptr, ptr %rho.ctx") || l.contains("= load ptr, ptr %ctx."))
            .filter_map(|l| l.trim().strip_prefix("%c")?.split(" = load").next()?.parse().ok())
            .collect();
        assert!(!slots.is_empty(), "{part}");
        assert!(slots.windows(2).all(|w| w[0] < w[1]), "{slots:?}\n{part}");
        parts += 1;
    }
    assert!(parts >= 3, "{ir}");
}

#[test]
fn test_the_circuit_fuses_intermediates_and_computes_a_part_once() {
    // A is read three times by B, and B once by the output: fused, the
    // circuit is one stage (as written, three). A's product is a part of
    // that stage, computed once and read three times: two multipliers, not
    // four.
    let source = "{\n    X:◯ □ 2 8\n    Y:◯ □ 2 8\n    (X × Y) → A\n    ((A × A) + A) → B\n    (B - X) → =\n}";
    let block = parse_rho_program(source).unwrap();
    use rho_lang::codegen::sv::{emit, emit_fused, simulate, Numbers};
    let staged = emit(&block, 0.0, None, Numbers::Fixed { width: 32, frac: 16 }).unwrap();
    assert_eq!(staged.module.matches("begin : stage").count(), 3, "{}", staged.module);
    let circuit = emit_fused(&block, 0.0, None, Numbers::Fixed { width: 32, frac: 16 }).unwrap();
    assert_eq!(circuit.module.matches("begin : stage").count(), 1, "{}", circuit.module);
    assert!(circuit.explain.contains("products: 2 of two variables"), "{}", circuit.explain);
    assert!(circuit.explain.contains("fused: 2 intermediates"), "{}", circuit.explain);
    if !verilator_available() {
        eprintln!("verilator not found: circuit run skipped");
        return;
    }
    let x: Vec<f64> = (0..16).map(|i| (i as f64) * 0.25 - 1.5).collect();
    let y: Vec<f64> = (0..16).map(|i| 2.0 - (i as f64) * 0.125).collect();
    let mut env: Env<f64> = Env::new();
    env.insert("X".to_string(), Grid::from(vec![2, 8], x.clone()));
    env.insert("Y".to_string(), Grid::from(vec![2, 8], y.clone()));
    let meant = interpret(&block, &env, 0.0).unwrap()["OUTPUT"].cells.clone();
    let real = emit_fused(&block, 0.0, None, Numbers::Real).unwrap();
    let run = simulate(&real, std::path::Path::new("target/sv_fused_real"), &[x.clone(), y.clone()]).unwrap();
    assert_eq!(bits(&run.output), bits(&meant), "real");
    let mut fenv: Env<rho_lang::numeric::Fixed<32, 16>> = Env::new();
    for (name, cells) in [("X", &x), ("Y", &y)] {
        let q = cells.iter().map(|&v| rho_lang::numeric::Fixed::<32, 16>::from_f64(v)).collect();
        fenv.insert(name.to_string(), Grid::from(vec![2, 8], q));
    }
    let fixed: Vec<f64> = interpret(&block, &fenv, 0.0).unwrap()["OUTPUT"].cells.iter().map(|q| q.to_f64()).collect();
    let run = simulate(&circuit, std::path::Path::new("target/sv_fused_fixed"), &[x, y]).unwrap();
    assert_eq!(bits(&run.output), bits(&fixed), "fixed");
}

#[test]
fn test_calls_at_once_each_have_their_own_table() {
    // The pointers a kernel's sweeps read, its parts' partial results and
    // its record of passed spaces are the call's own, on its stack: eight
    // threads calling one kernel at once, each on its own grid, get what a
    // call alone gets. Once with the sweeps on the caller, once split
    // across a pool of four (grain 64), which the calls then take in turn.
    let source = r#"{
        INPUT:◯ □ 64 80
        INPUT → X
        (◇+1 X) → ROW
        ((▷0X + ▽0X + ▷1X + ▽1X) / 4.0) → M
        ((M × 0.5) + (INPUT × 0.25) + ((□1 ROW) / 80.0)) ⇒ X
        (X + (◈+1 X)) → =
    }"#;
    let block = parse_rho_program(source).unwrap();
    let cells = 64 * 80;
    for (threads, grain) in [(1, 16384), (4, 64)] {
        let name = format!("reentrant_{threads}");
        let mut codegen = LlvmCodeGen::new(&name).with_tau(1e-10).with_max_sweeps(100).with_threads(threads).with_grain(grain);
        let ir = codegen.generate_llvm_ir(&block).unwrap();
        assert!(ir.contains("reentrant\\22:true"), "{ir}");
        assert!(!ir.contains("@rho_ctx"), "{ir}");
        let so_path = format!("target/{name}.so");
        codegen.compile_to_so(&ir, &so_path).unwrap();
        let grids: Vec<Vec<f64>> = (0..8).map(|t| (0..cells).map(|i| ((i as f64) * 0.37 + t as f64).sin()).collect()).collect();
        let alone: Vec<Vec<u64>> = grids.iter().map(|g| bits(&run_iterating(&so_path, g, cells).0)).collect();
        assert!(alone.windows(2).all(|w| w[0] != w[1]));
        let lib = rho_lang::dl::Library::open(std::path::Path::new(&so_path)).unwrap();
        let func: unsafe extern "C" fn(*const f64, *mut f64) =
            unsafe { lib.get("rho_kernel_exec_with_args").unwrap() };
        std::thread::scope(|s| {
            for (grid, want) in grids.iter().zip(&alone) {
                let (func, name) = (&func, &name);
                s.spawn(move || {
                    for _ in 0..20 {
                        let mut out = vec![0.0f64; cells];
                        unsafe { func(grid.as_ptr(), out.as_mut_ptr()) };
                        assert_eq!(&bits(&out), want, "{name}");
                    }
                });
            }
        });
    }

    // Scratch kept between calls is lent to one call at a time; a call
    // that overlaps it gets its own. A kernel with kept scratch, eight
    // threads at once through two entrypoints, gets what a call alone gets.
    let big = parse_rho_program("{\n    INPUT:◯ □ 128 128\n    (INPUT × 2.0) → A\n    ((▷0 A + ▽0 A + ▷1 A + ▽1 A) × 0.25) → B\n    ((▷0 B + ▽0 B) + (□1 (◇+1 B))) → =\n}").unwrap();
    let mut codegen = LlvmCodeGen::new("kept");
    let ir = codegen.generate_llvm_ir(&big).unwrap();
    assert!(ir.contains("[A_buf] 16384 cells -> scratch kept between calls"), "{ir}");
    assert!(ir.contains("reentrant\\22:true"), "{ir}");
    codegen.compile_to_so(&ir, "target/kept.so").unwrap();
    let lib = rho_lang::dl::Library::open(std::path::Path::new("target/kept.so")).unwrap();
    let with_args: unsafe extern "C" fn(*const f64, *mut f64) = unsafe { lib.get("rho_kernel_exec_with_args").unwrap() };
    let bounded: unsafe extern "C" fn(*const f64, *mut f64, i64) = unsafe { lib.get("rho_kernel_exec_bounded").unwrap() };
    let cells = 128 * 128;
    let grids: Vec<Vec<f64>> = (0..8).map(|t| (0..cells).map(|i| ((i as f64) * 0.11 + t as f64).cos()).collect()).collect();
    let alone: Vec<Vec<u64>> = grids
        .iter()
        .map(|g| {
            let mut out = vec![0.0f64; cells];
            unsafe { with_args(g.as_ptr(), out.as_mut_ptr()) };
            bits(&out)
        })
        .collect();
    assert!(alone.windows(2).all(|w| w[0] != w[1]));
    std::thread::scope(|s| {
        for (t, (grid, want)) in grids.iter().zip(&alone).enumerate() {
            let (with_args, bounded) = (&with_args, &bounded);
            s.spawn(move || {
                for _ in 0..200 {
                    let mut out = vec![0.0f64; cells];
                    if t % 2 == 0 {
                        unsafe { with_args(grid.as_ptr(), out.as_mut_ptr()) };
                    } else {
                        unsafe { bounded(grid.as_ptr(), out.as_mut_ptr(), cells as i64) };
                    }
                    assert_eq!(&bits(&out), want, "thread {t}");
                }
            });
        }
    });
}

#[test]
fn test_a_fused_space_takes_no_memory_unless_passed() {
    // A is fused into the output's sweep: computed there, never stored, so
    // no entrypoint gives it a buffer. Passed through exec_spaces, it is
    // computed into the caller's.
    let source = "{\n    X:◯ □ 4 64\n    (X × 2.0) → A\n    (A + 1.0) → =\n}";
    let block = parse_rho_program(source).unwrap();
    let mut codegen = LlvmCodeGen::new("fused_stack");
    let ir = codegen.generate_llvm_ir(&block).unwrap();
    assert!(!ir.contains("%A_own = alloca") && !ir.contains("%A_buf = alloca"), "{ir}");
    let x: Vec<f64> = (0..256).map(|i| i as f64 * 0.5).collect();
    let mut env: Env<f64> = Env::new();
    env.insert("X".to_string(), Grid::from(vec![4, 64], x.clone()));
    let meant = interpret(&block, &env, 0.0).unwrap();
    let so_path = "target/fused_stack.so";
    codegen.compile_to_so(&ir, so_path).unwrap();
    let lib = rho_lang::dl::Library::open(std::path::Path::new(so_path)).unwrap();
    let spaces: unsafe extern "C" fn(*const *mut f64) = unsafe { lib.get("rho_kernel_exec_spaces").unwrap() };
    // Spaces in metadata order: A, OUTPUT, X.
    for pass_a in [false, true] {
        let mut a = vec![0.0f64; 256];
        let mut out = vec![0.0f64; 256];
        let table = [if pass_a { a.as_mut_ptr() } else { std::ptr::null_mut() }, out.as_mut_ptr(), x.as_ptr() as *mut f64];
        unsafe { spaces(table.as_ptr()) };
        assert_eq!(bits(&out), bits(&meant["OUTPUT"].cells), "passed A: {pass_a}");
        if pass_a {
            assert_eq!(bits(&a), bits(&meant["A"].cells));
        }
    }
}

#[test]
fn test_two_kernels_link_into_one_program_as_static_libraries() {
    // Two kernels share every exported name; --emit-static with a prefix
    // renames them, so both link into one C program and each computes its
    // own cells.
    let add = parse_rho_program("{\n    A:◯ □ 2 4\n    B:◯ □ 2 4\n    (A + B) → =\n}").unwrap();
    let mul = parse_rho_program("{\n    A:◯ □ 2 4\n    B:◯ □ 2 4\n    (A × B) → =\n}").unwrap();
    let dir = std::path::Path::new("target/static_link");
    std::fs::create_dir_all(dir).unwrap();
    for (block, prefix) in [(&add, "k_add"), (&mul, "k_mul")] {
        let mut codegen = LlvmCodeGen::new(prefix);
        let ir = codegen.generate_llvm_ir(block).unwrap();
        codegen.compile_to_static(&ir, &dir.join(format!("lib{prefix}.a")).to_string_lossy(), prefix).unwrap();
    }
    let main = r#"
#include <stdio.h>
void k_add_exec_spaces(void **); void k_mul_exec_spaces(void **);
int main(void) {
    double a[8], b[8], s[8], p[8];
    for (int i = 0; i < 8; i++) { a[i] = i + 1; b[i] = 0.5 * i; }
    void *ts[3] = {a, b, s}, *tp[3] = {a, b, p};
    k_add_exec_spaces(ts); k_mul_exec_spaces(tp);
    for (int i = 0; i < 8; i++) printf("%.17g %.17g\n", s[i], p[i]);
    return 0;
}
"#;
    std::fs::write(dir.join("main.c"), main).unwrap();
    let built = std::process::Command::new("cc")
        .args(["-O2", "main.c", "-L.", "-lk_add", "-lk_mul", "-lpthread", "-o", "main"])
        .current_dir(dir)
        .status()
        .unwrap();
    assert!(built.success());
    let out = std::process::Command::new(dir.join("main")).output().unwrap();
    let lines: Vec<String> = String::from_utf8(out.stdout).unwrap().lines().map(String::from).collect();
    for (i, line) in lines.iter().enumerate() {
        let (a, b) = (i as f64 + 1.0, 0.5 * i as f64);
        assert_eq!(line, &format!("{} {}", a + b, a * b), "cell {i}");
    }
    assert_eq!(lines.len(), 8);
    // A prefix that is not a C identifier is refused.
    let codegen = LlvmCodeGen::new("bad");
    assert!(codegen.compile_to_static("", "target/static_link/libbad.a", "1bad").is_err());
}

#[test]
fn test_every_runtime_symbol_of_a_static_kernel_carries_its_prefix() {
    // Each kernel brings its own runtime, so every name it defines must
    // carry its prefix, or a second kernel in the same program defines it
    // twice. Three kernels — one keeping scratch between calls, so its
    // calls take and give back that scratch — are linked into one program,
    // each defines only names under its prefix, and each computes its own
    // cells: the interpreter's bits.
    let sources = [
        ("k_one", "{\n    A:◯ □ 128 128\n    (A × 2.0) → B\n    ((▷0 B + ▽0 B + ▷1 B + ▽1 B) × 0.25) → C\n    ((▷0 C + ▽0 C) + (□1 (◇+1 C))) → =\n}"),
        ("k_two", "{\n    A:◯ □ 128 128\n    ((⍋1 A) + (◈+1 A)) → =\n}"),
        ("k_three", "{\n    A:◯ □ 128 128\n    (A × A) → =\n}"),
    ];
    let dir = std::path::Path::new("target/static_link_many");
    std::fs::create_dir_all(dir).unwrap();
    let cells = 128 * 128;
    let a: Vec<f64> = (0..cells).map(|i| ((i as f64) * 0.013).sin()).collect();
    let mut wants = Vec::new();
    for (prefix, source) in sources {
        let block = parse_rho_program(source).unwrap();
        let mut codegen = LlvmCodeGen::new(prefix);
        let ir = codegen.generate_llvm_ir(&block).unwrap();
        let lib = dir.join(format!("lib{prefix}.a"));
        codegen.compile_to_static(&ir, &lib.to_string_lossy(), prefix).unwrap();
        let nm = std::process::Command::new("nm").args(["--defined-only", "-g"]).arg(&lib).output().unwrap();
        let listing = String::from_utf8(nm.stdout).unwrap();
        let names: Vec<&str> = listing.lines().filter_map(|l| l.split_whitespace().nth(2)).collect();
        assert!(names.iter().any(|n| n.starts_with(&format!("{prefix}_rt_call_enter"))), "{listing}");
        let stray: Vec<&&str> = names.iter().filter(|n| !n.starts_with(&format!("{prefix}_"))).collect();
        assert!(stray.is_empty(), "{prefix}: {stray:?}");
        let mut env: Env<f64> = Env::new();
        env.insert("A".to_string(), Grid::from(vec![128, 128], a.clone()));
        wants.push(bits(&interpret(&block, &env, 0.0).unwrap()["OUTPUT"].cells));
    }
    assert!(LlvmCodeGen::new("k_one").generate_llvm_ir(&parse_rho_program(sources[0].1).unwrap()).unwrap().contains("scratch kept between calls"));
    let main = r#"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
void k_one_exec_spaces(void **); void k_two_exec_spaces(void **); void k_three_exec_spaces(void **);
int main(void) {
    enum { N = 128 * 128 };
    static double a[N], o[3][N];
    for (int i = 0; i < N; i++) a[i] = sin(i * 0.013);
    void *t1[5] = {a, 0, 0, o[0]};
    void *t2[2] = {a, o[1]}, *t3[2] = {a, o[2]};
    for (int round = 0; round < 2; round++) { k_one_exec_spaces(t1); k_two_exec_spaces(t2); k_three_exec_spaces(t3); }
    for (int k = 0; k < 3; k++)
        for (int i = 0; i < N; i++) printf("%.17g\n", o[k][i]);
    return 0;
}
"#;
    std::fs::write(dir.join("main.c"), main).unwrap();
    let built = std::process::Command::new("cc")
        .args(["-O2", "main.c", "-L.", "-lk_one", "-lk_two", "-lk_three", "-lpthread", "-lm", "-o", "main"])
        .current_dir(dir)
        .output()
        .unwrap();
    assert!(built.status.success(), "{}", String::from_utf8_lossy(&built.stderr));
    let out = std::process::Command::new(dir.join("main")).output().unwrap();
    let got: Vec<f64> = String::from_utf8(out.stdout).unwrap().lines().map(|l| l.parse().unwrap()).collect();
    assert_eq!(got.len(), 3 * cells);
    for (k, want) in wants.iter().enumerate() {
        assert_eq!(&bits(&got[k * cells..(k + 1) * cells]), want, "{}", sources[k].0);
    }
}

#[test]
fn test_functions_are_written_as_lean_definitions_over_the_integers() {
    // The whole-number subset: sums, products, a floored quotient by a
    // constant, `ind` of a comparison, `abs`, calls, and a body of flows.
    let source = r#"
red:{ X (X - (7.0 × (ind (X >= 7.0)))) }
half:{ X (⌊(X / 2.0)) }
mix:{ A B
    (red (A + B)) → S
    (abs (S - (half B))) → =
}
next:{ X (▷X) }
frac:{ X (X × 0.5) }
uses:{ X (next X) }
"#;
    let functions = rho_lang::parser::parse_definitions(source).unwrap();
    assert_eq!(functions.len(), 6);
    let lean = rho_lang::codegen::lean::emit(&functions, "Test.Gen", "t.rho").unwrap();
    assert!(lean.contains("namespace Test.Gen\n"), "{lean}");
    assert!(lean.contains(
        "def «red» («X» : Int) : Int :=\n  («X» - ((7 : Int) * (if «X» ≥ (7 : Int) then (1 : Int) else 0)))\n"
    ), "{lean}");
    assert!(lean.contains("def «half» («X» : Int) : Int :=\n  («X» / (2 : Int))\n"), "{lean}");
    assert!(lean.contains(
        "def «mix» («A» : Int) («B» : Int) : Int :=\n  let «S» := («red» («A» + «B»))\n  (((«S» - («half» «B»))).natAbs : Int)\n"
    ), "{lean}");
    // Outside the subset: named, with the reason, and so is a caller.
    assert!(lean.contains("-- `next` (line 8) is not emitted: a shift."), "{lean}");
    assert!(lean.contains("-- `frac` (line 9) is not emitted: the literal 0.5 is not a whole number."), "{lean}");
    assert!(lean.contains("-- `uses` (line 10) is not emitted: a call of `next`, which is not emitted."), "{lean}");
    assert!(lean.trim_end().ends_with("end Test.Gen"), "{lean}");
    // A namespace Lean could not read is refused.
    assert!(rho_lang::codegen::lean::emit(&functions, "not a name", "t.rho").is_err());
    // A program block of cellwise flows becomes `kernel` over the spaces no
    // flow writes; a lifted space is read as it is; one with a shift is not.
    let program = format!("{source}{{\n    X:◯ □ 4 8\n    R:◯ □ 1 8\n    (red (X + (□0 R))) → S\n    (mix S X) → =\n}}\n");
    let (functions, statements) = rho_lang::parser::parse_unexpanded(&program).unwrap();
    assert_eq!(statements.len(), 4);
    let whole = rho_lang::codegen::lean::emit_with(&functions, &statements, "Test.Gen", "t.rho", false).unwrap();
    assert!(whole.contains(
        "def «kernel» («X» : Int) («R» : Int) : Int :=\n  let «S» := («red» («X» + «R»))\n  («mix» «S» «X»)\n"
    ), "{whole}");
    assert!(whole.contains("def «red»"), "{whole}");
    let alone = rho_lang::codegen::lean::emit_with(&functions, &statements, "Test.Gen.k", "t.rho", true).unwrap();
    assert!(!alone.contains("def «red»") && alone.contains("def «kernel»"), "{alone}");
    let shifted = format!("{source}{{\n    X:◯ □ 4 8\n    (▷X) → =\n}}\n");
    let (functions, statements) = rho_lang::parser::parse_unexpanded(&shifted).unwrap();
    let text = rho_lang::codegen::lean::emit_with(&functions, &statements, "Test.Gen", "t.rho", true).unwrap();
    assert!(text.contains("-- the program is not emitted: a shift."), "{text}");
    // With Lean at hand ($LEAN), the file is Lean.
    if let Ok(lean_bin) = std::env::var("LEAN") {
        let path = "target/emit_lean_test.lean";
        std::fs::write(path, &lean).unwrap();
        let status = std::process::Command::new(lean_bin).arg(path).status().unwrap();
        assert!(status.success(), "{lean}");
    }
}

#[test]
fn test_a_vector_step_is_one_register_at_either_precision() {
    // Four doubles or eight singles to a 32-byte step: a single-precision
    // kernel runs twice the lanes, and computes what the interpreter does.
    let source = "{\n    INPUT:◯ □ 64 1\n    ((INPUT × 3.0) + 1.0) → =\n}";
    let block = parse_rho_program(source).unwrap();
    let ir64 = LlvmCodeGen::new("lanes64").generate_llvm_ir(&block).unwrap();
    assert!(ir64.contains("<4 x double>") && !ir64.contains("<8 x double>"));
    let ir32 = LlvmCodeGen::new("lanes32").with_precision(Precision::F32).generate_llvm_ir(&block).unwrap();
    assert!(ir32.contains("<8 x float>") && !ir32.contains("<4 x float>"), "{ir32}");
}

/// The programs of a case, run through the compiled kernel on one thread
/// and split across three, and compared with the interpreter bit for bit.
fn kernel_matches_interpreter(name: &str, source: &str, inputs: &[(&str, Vec<usize>, Vec<f64>)], out_cells: usize) {
    let block = parse_rho_program(source).unwrap();
    for (threads, grain) in [(1usize, 16384usize), (3, 1)] {
        let mut env: Env<f64> = Env::new();
        for (n, shape, data) in inputs {
            env.insert(n.to_string(), Grid::from(shape.clone(), data.clone()));
        }
        let meant = interpret_with(&block, &env, &Options { tau: 0.0, max_sweeps: 1 }).unwrap()["OUTPUT"].cells.clone();
        let mut codegen = LlvmCodeGen::new(&format!("{name}_{threads}")).with_threads(threads).with_grain(grain);
        let ir = codegen.generate_llvm_ir(&block).unwrap();
        let so = format!("target/{name}_{threads}.so");
        codegen.compile_to_so(&ir, &so).unwrap();
        let lib = rho_lang::dl::Library::open(std::path::Path::new(&so)).unwrap();
        let spaces: unsafe extern "C" fn(*const *mut f64) = unsafe { lib.get("rho_kernel_exec_spaces").unwrap() };
        let order = kernel_spaces(&lib);
        let mut bufs: Vec<Vec<f64>> = order
            .iter()
            .map(|(space, cells, _)| inputs.iter().find(|(m, _, _)| m == space).map(|(_, _, d)| d.clone()).unwrap_or_else(|| vec![0.0; *cells]))
            .collect();
        let ptrs: Vec<*mut f64> = bufs.iter_mut().map(|b| b.as_mut_ptr()).collect();
        unsafe { spaces(ptrs.as_ptr()) };
        let out = order.iter().position(|(s, _, _)| s == "OUTPUT").unwrap();
        assert_eq!(bufs[out].len(), out_cells, "{name}");
        assert_eq!(bits(&bufs[out]), bits(&meant), "{name} with {threads} threads: kernel vs interpreter\n{ir}");
    }
}

#[test]
fn test_a_fold_walks_several_lines_at_once_with_the_same_bits() {
    // Lines are folded W at a time, each with its own chain; the order of
    // steps within a line is unchanged, so the bits are. Line counts that
    // are not a multiple of W leave a tail walked one at a time; the fold
    // axis is innermost, outermost and in the middle; every operation; a
    // scan; and the lines split across threads.
    let grid: Vec<f64> = (0..5 * 7 * 6).map(|i| ((i as f64) * 0.31).sin() * 3.0 + (i % 4) as f64 * 0.125).collect();
    let cases: [(&str, &str, usize); 7] = [
        ("fold_inner_sum", "{\n    INPUT:◯ □ 5 7 6\n    (◇+2 (INPUT × INPUT)) → =\n}", 35),
        ("fold_mid_prod", "{\n    INPUT:◯ □ 5 7 6\n    (◇×1 ((INPUT × 0.5) + 0.75)) → =\n}", 30),
        ("fold_outer_max", "{\n    INPUT:◯ □ 5 7 6\n    (◇>0 INPUT) → =\n}", 42),
        ("fold_inner_min", "{\n    INPUT:◯ □ 5 7 6\n    (◇<2 (▷2INPUT - INPUT)) → =\n}", 35),
        ("scan_inner", "{\n    INPUT:◯ □ 5 7 6\n    (◈+2 INPUT) → =\n}", 210),
        ("scan_mid", "{\n    INPUT:◯ □ 5 7 6\n    (◈>1 INPUT) → =\n}", 210),
        ("fold_lifted", "{\n    INPUT:◯ □ 5 7 6\n    ROW:◯ □ 1 7 1\n    (◇+1 (INPUT × ROW)) → =\n}", 30),
    ];
    let row: Vec<f64> = (0..7).map(|i| (i as f64) * 0.5 - 1.0).collect();
    for (name, source, cells) in cases {
        let mut inputs = vec![("INPUT", vec![5, 7, 6], grid.clone())];
        if source.contains("ROW:") {
            inputs.push(("ROW", vec![1, 7, 1], row.clone()));
        }
        kernel_matches_interpreter(name, source, &inputs, cells);
    }
}

#[test]
fn test_a_gather_at_a_whole_number_combination_of_coordinates_is_a_plain_read() {
    // `⌷` at a position that is a whole-number combination of coordinates
    // reads without a gather: the IR has no floor in it, and no bounds test
    // when the position cannot leave the space. The bits are the
    // interpreter's whether the position stays inside (a FIR window), runs
    // past an end (then zero), is scaled, negative, or sits under a lift,
    // and whether the read is in a fold's line or a vector sweep.
    let x: Vec<f64> = (0..48).map(|i| ((i as f64) * 0.7).sin() * 3.0 + (i % 7) as f64 * 0.125).collect();
    let h: Vec<f64> = (0..5).map(|i| 1.0 / (i as f64 + 1.0)).collect();
    let cases: [(&str, &str, usize, bool); 7] = [
        // the FIR: n + k over X[0..48) with n < 44, k < 5 stays inside
        ("fir", "{\n    X:◯ □ 48\n    H:◯ □ 1 5\n    N:◯ □ 44 1\n    ◇+1 (((⍳0N + ⍳1H) ⌷ X) × H) → =\n}", 44, false),
        // the same window past the end: n + k reaches 51, zero there
        ("fir_past", "{\n    X:◯ □ 48\n    H:◯ □ 1 5\n    N:◯ □ 47 1\n    ◇+1 (((⍳0N + ⍳1H) ⌷ X) × H) → =\n}", 47, true),
        // a vector sweep: the cell two before, zero at the start
        ("shift_by_gather", "{\n    X:◯ □ 48\n    ((⍳0X - 2.0) ⌷ X) → =\n}", 48, true),
        // scaled: every other cell, which runs past the end halfway
        ("stride_two", "{\n    X:◯ □ 48\n    (((2.0 × ⍳0X) + 1.0) ⌷ X) → =\n}", 48, true),
        // negative scale: the cells in reverse, inside throughout
        ("reversed", "{\n    X:◯ □ 48\n    ((47.0 - ⍳0X) ⌷ X) → =\n}", 48, false),
        // two coordinates of a grid: the row-major place, inside throughout
        ("grid", "{\n    X:◯ □ 48\n    G:◯ □ 6 8\n    (((⍳0G × 8.0) + ⍳1G) ⌷ X) → =\n}", 48, false),
        // the column from a one-row space stretched over the grid
        ("grid_stretched", "{\n    X:◯ □ 48\n    G:◯ □ 6 8\n    R:◯ □ 1 8\n    (((⍳0G × 8.0) + ⍳1R) ⌷ X) → =\n}", 48, false),
    ];
    for (name, source, cells, past) in cases {
        let block = parse_rho_program(source).unwrap();
        let ir = LlvmCodeGen::new(name).generate_llvm_ir(&block).unwrap();
        let floors = ir.lines().filter(|l| l.contains("@llvm.floor") && !l.starts_with("declare")).count();
        assert_eq!(floors, 0, "{name}: a floor remains\n{ir}");
        assert_eq!(ir.contains("icmp slt i64") || ir.contains("icmp slt <"), past, "{name}: bounds test\n{ir}");
        let mut inputs = vec![("X", vec![48], x.clone())];
        if source.contains("H:") {
            inputs.push(("H", vec![1, 5], h.clone()));
        }
        if source.contains("G:") {
            inputs.push(("G", vec![6, 8], x.clone()));
        }
        if source.contains("R:") {
            inputs.push(("R", vec![1, 8], x[..8].to_vec()));
        }
        kernel_matches_interpreter(name, source, &inputs, cells);
    }
}

/// The cells of OUTPUT for a program over fixed inputs, by the interpreter.
fn interpreted_output(source: &str) -> Option<Vec<u64>> {
    use rho_lang::ast::Statement;
    let block = parse_rho_program(source).ok()?;
    let mut env: Env<f64> = Env::new();
    let mut seed = 0.37f64;
    for stmt in &block.statements {
        let decl = match stmt {
            Statement::SpaceDef(d) => d,
            Statement::ExtBind(b) => &b.space,
            _ => continue,
        };
        let cells: usize = decl.dimensions.iter().product::<usize>().max(1);
        let data: Vec<f64> = (0..cells).map(|i| { seed += 0.11; ((i as f64) * seed).sin() * 2.0 + 0.5 }).collect();
        env.insert(decl.name.clone(), Grid::from(decl.dimensions.clone(), data));
    }
    let out = interpret_with(&block, &env, &Options { tau: 1e-9, max_sweeps: 40 }).ok()?;
    Some(bits(&out.get("OUTPUT")?.cells))
}

#[test]
fn test_a_habit_from_another_notation_gets_a_hint_that_gives_the_program_back() {
    // Programs that compile, each line rewritten the way APL, NumPy, Python
    // or a typo would write it (`rho_lang::hint::mutations`). Every such
    // program is either still a valid program of its own, or refused with
    // a hint whose change gives back a program computing the same cells as
    // the original, bit for bit. A hint that does not is a failure: a hint
    // never points somewhere the writer did not mean to go.
    let mut corpus: Vec<(String, String)> = Vec::new();
    for entry in std::fs::read_dir("examples").unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|e| e == "rho") {
            corpus.push((path.display().to_string(), std::fs::read_to_string(&path).unwrap()));
        }
    }
    let inline = [
        "{\n    X:◯ □ 4 8\n    (◇+1 (X × X)) → S\n    (S / 8.0) → =\n}\n",
        "{\n    INPUT:◯ □ 16\n    (▽INPUT - ▷INPUT) → D\n    (exp (D × 0.5)) → =\n}\n",
        "{\n    INPUT:◯ □ 6 8\n    ROW:◯ □ 6\n    (INPUT - (□1 ROW)) → CENTRED\n    (◇> CENTRED) → =\n}\n",
        "{\n    INPUT:◯ □ 32\n    INPUT → X\n    ((INPUT + ▷X + ▽X) / 4.0) ⇒ X\n    X → =\n}\n",
        "smooth:{ U ((▷U + U + ▽U) / 3.0) }\n{\n    SIGNAL:◯ □ 24\n    (smooth (smooth SIGNAL)) → =\n}\n",
        "{\n    A:◯ □ 5\n    B:◯ □ 7\n    ((□1 A) × (□0 B)) → =\n}\n",
        "{\n    VALUES:◯ □ 3 9\n    (◈+ (abs VALUES)) → =\n}\n",
    ];
    for (k, src) in inline.iter().enumerate() {
        corpus.push((format!("inline {k}"), src.to_string()));
    }
    let (mut refused, mut restored, mut still_valid) = (0usize, 0usize, 0usize);
    let mut failures: Vec<String> = Vec::new();
    let mut by_kind: std::collections::BTreeMap<&str, (usize, usize)> = Default::default();
    for (name, src) in &corpus {
        let Some(meant) = interpreted_output(src) else { continue };
        for (kind, mutated) in rho_lang::hint::mutations(src) {
            let err = match parse_rho_program(&mutated) {
                Ok(_) => {
                    still_valid += 1;
                    if std::env::var("RHO_SHOW_VALID").is_ok() {
                        eprintln!("still valid [{kind}] {name}:\n{mutated}");
                    }
                    continue;
                }
                Err(e) => e,
            };
            refused += 1;
            let entry = by_kind.entry(kind).or_default();
            entry.0 += 1;
            let hints = rho_lang::hint::suggest(&mutated, &err);
            let back = hints.iter().any(|h| h.apply(&mutated).and_then(|f| interpreted_output(&f)).as_ref() == Some(&meant));
            if back {
                restored += 1;
                entry.1 += 1;
            } else {
                let shown = rho_lang::hint::render(&hints, rho_lang::hint::Lang::En);
                failures.push(format!("{name} [{kind}]\n{mutated}\n{err}\n{shown}"));
            }
        }
    }
    eprintln!("habits: {refused} refused, {restored} given back by a hint, {still_valid} still valid programs");
    for (kind, (n, ok)) in &by_kind {
        eprintln!("  {kind:14} {ok}/{n}");
    }
    assert!(refused > 50, "too few mutations refused to mean anything: {refused}");
    assert!(failures.is_empty(), "{} habits without a hint that gives the program back:\n\n{}", failures.len(), failures.join("\n---\n"));
}

#[test]
fn test_a_bounded_call_stays_inside_every_buffer() {
    // A fold's result has three cells while the call's limit can be twelve:
    // the limit alone once swept the small intermediate past its end. And a
    // fold reads its whole operand, so a short input is read as zeros past
    // the cells the caller owns, never past the caller's buffer.
    let source = "{\n    INPUT:◯ □ 3 4\n    (◇+1 INPUT) → S\n    (S × S) → T\n    (□1 T + INPUT) → OUTPUT\n    OUTPUT → =\n}";
    let block = parse_rho_program(source).unwrap();
    let mut codegen = LlvmCodeGen::new("bounded_small");
    let ir = codegen.generate_llvm_ir(&block).unwrap();
    assert!(ir.contains("@llvm.umin.i64(i64 %sweep, i64 3)"), "{ir}");
    let so_path = "target/bounded_small.so";
    codegen.compile_to_so(&ir, so_path).unwrap();
    let lib = rho_lang::dl::Library::open(std::path::Path::new(so_path)).unwrap();
    let bounded: unsafe extern "C" fn(*const f64, *mut f64, i64) =
        unsafe { lib.get("rho_kernel_exec_bounded").unwrap() };

    let full: Vec<f64> = (1..=12).map(f64::from).collect();
    let mut out = vec![0.0; 12];
    unsafe { bounded(full.as_ptr(), out.as_mut_ptr(), 12) };
    let mut env = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![3, 4], full.clone()));
    let expected = interpret(&block, &env, 0.0).unwrap()["OUTPUT"].cells.clone();
    assert_eq!(out, expected);

    let short: Vec<f64> = (1..=5).map(f64::from).collect();
    let mut out = vec![0.0; 5];
    unsafe { bounded(short.as_ptr(), out.as_mut_ptr(), 5) };
    let mut padded = short.clone();
    padded.resize(12, 0.0);
    let mut env = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![3, 4], padded));
    let expected = interpret(&block, &env, 0.0).unwrap()["OUTPUT"].cells.clone();
    assert_eq!(out, expected[..5].to_vec());
}

#[test]
fn test_a_whole_power_keeps_the_sign_of_zero() {
    // The interpreter multiplies from 1, so -0 ^ 1 is -0 and 1 / it is -inf;
    // the kernel once named its result with a sum with +0, which made it +0.
    kernel_matches_interpreter(
        "power_of_negative_zero",
        "{\n    INPUT:◯ □ 8\n    (1.0 / (INPUT ^ 1)) → A\n    (1.0 / (INPUT ^ 3)) → B\n    (A + B) → =\n}",
        &[("INPUT", vec![8], vec![-0.0, 0.0, 2.0, -3.0, -0.0, 1.0, 0.5, -0.0])],
        8,
    );
}

#[test]
fn test_the_parser_reads_what_it_once_misread() {
    // A claim with brackets inside it: every bracket at both ends was trimmed.
    assert!(parse_rho_program("{\n    X:◯ □ 4\n    (X + 1.0) → Y\n    ! (Y + 1) > (X)\n    Y → =\n}").is_ok());
    // An exponent's sign belongs to its number.
    let block = parse_rho_program("{\n    X:◯ □ 4\n    (X × 1e-3) → =\n}").unwrap();
    let rho_lang::ast::Statement::Flow { src: Expr::BinaryOp { rhs, .. }, .. } = &block.statements[1] else { panic!() };
    assert!(matches!(rhs.as_ref(), Expr::Number(v) if *v == 1e-3));
    // A name that starts with a keyword is a name.
    assert!(parse_rho_program("{\n    for2:◯ □ 4\n    for2 → =\n}").is_ok());
    assert!(parse_rho_program("{\n    X:◯ □ 4\n    for → =\n}").is_err());
    // A declaration in words, as the syntax reference lists it.
    assert!(parse_rho_program("{\n    X:matrix shape 4\n    (X + 1.0) -> =\n}").is_ok());
    // A flow goes into one space.
    assert!(parse_rho_program("{\n    X:◯ □ 4\n    X → A B\n    X → =\n}").is_err());
    // A glyph refused inside an expression names its line.
    let err = parse_rho_program("{\n    X:◯ □ 4\n    (◇- X) → =\n}").unwrap_err();
    assert_eq!(err.line(), Some(3), "{err}");
    // A shape mismatch names what flowed, not INPUT.
    let err = parse_rho_program("{\n    X:◯ □ 4\n    Y:◯ □ 3\n    X → Y\n    Y → =\n}").unwrap_err();
    assert!(err.to_string().contains("'X'"), "{err}");
}

#[test]
fn test_rhoc_refuses_a_flag_it_would_ignore() {
    let rhoc = env!("CARGO_BIN_EXE_rhoc");
    for (flags, says) in [
        (&["--fixed", "32.16"][..], "--fixed needs --emit-sv"),
        (&["--fuse"][..], "--fuse needs --emit-sv"),
        (&["--public", "A"][..], "--public needs --constant-time"),
        (&["--symbol-prefix", "k"][..], "--symbol-prefix needs --emit-static"),
    ] {
        let out = std::process::Command::new(rhoc).arg("examples/matrix_add.rho").args(flags).output().unwrap();
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stderr).contains(says), "{flags:?}");
    }
}

// ------------------------------------------------- targets and vector widths

/// Arithmetic, both shifts, a fold lifted back over its rows, a square root
/// and a `⇒`: every cell is IEEE arithmetic alone, so every target and every
/// vector width owes the interpreter's bits.
const TARGET_ARITHMETIC: &str = "{\n    INPUT:◯ □ 5 13\n    ((INPUT × 1.1) + (▷1INPUT) - (▽0INPUT)) → A\n    (sqrt (abs A)) → S\n    ((S / ((abs INPUT) + 3.7)) + (□1 (◇+1 A))) → B\n    (B × 2.0) → Y\n    ((Y × 0.5) + (INPUT × 0.25)) ⇒ Y\n    (Y + B) → =\n}";
/// The C library's functions: the bits are the target libm's, not ours.
const TARGET_LIBRARY: &str = "{\n    INPUT:◯ □ 5 13\n    ((exp (INPUT × 0.1)) + (log ((abs INPUT) + 1.5)) + (sin INPUT) + (cos (INPUT × 3.0))) → =\n}";

/// 65 cells that leave a remainder at every lane count: ordinary values of
/// both signs, both zeros, and subnormals of both precisions.
fn target_cells() -> Vec<f64> {
    let mut cells: Vec<f64> = (0..65).map(|i| ((i * 37 % 101) as f64 - 50.0) * 0.173 + 1.0 / (i as f64 + 3.0)).collect();
    cells[7] = -0.0;
    cells[8] = 0.0;
    cells[20] = 5e-324;
    cells[21] = -1e-310;
    cells[40] = 1e-40;
    cells[41] = -3e-39;
    cells
}

/// What the interpreter makes of a program at a precision, as bit patterns.
fn target_meant(source: &str, precision: Precision) -> Vec<u64> {
    target_meant_of(source, precision, target_cells())
}

fn target_meant_of(source: &str, precision: Precision, cells: Vec<f64>) -> Vec<u64> {
    let block = parse_rho_program(source).unwrap();
    let options = rho_lang::interp::Options { tau: 0.0, max_sweeps: 8 };
    match precision {
        Precision::F64 => {
            let mut env: Env<f64> = Env::new();
            env.insert("INPUT".into(), Grid::from(vec![5, 13], cells));
            let out = rho_lang::interp::interpret_with(&block, &env, &options).unwrap();
            out["OUTPUT"].cells.iter().map(|v| v.to_bits()).collect()
        }
        Precision::F32 => {
            let mut env: Env<f32> = Env::new();
            env.insert("INPUT".into(), Grid::from(vec![5, 13], cells.iter().map(|v| *v as f32).collect()));
            let out = rho_lang::interp::interpret_with(&block, &env, &options).unwrap();
            out["OUTPUT"].cells.iter().map(|v| u64::from(v.to_bits())).collect()
        }
    }
}

#[test]
fn test_every_vector_width_gives_the_same_cells() {
    // A vector step of 16, 32 or 64 bytes is a matter of speed alone: the
    // cells are the interpreter's at each, at both precisions. That is what
    // lets a target choose its own width.
    for (program, source) in [("arith", TARGET_ARITHMETIC), ("lib", TARGET_LIBRARY)] {
        for precision in [Precision::F64, Precision::F32] {
            let meant = target_meant(source, precision);
            let block = parse_rho_program(source).unwrap();
            for bytes in [16usize, 32, 64] {
                let name = format!("width_{program}_{}_{bytes}", precision.llvm_type());
                let mut codegen = LlvmCodeGen::new(&name)
                    .with_precision(precision)
                    .with_max_sweeps(8)
                    .with_vector_bytes(bytes)
                    .unwrap();
                let ir = codegen.generate_llvm_ir(&block).unwrap();
                let lanes = bytes / precision.bytes();
                assert!(ir.contains(&format!("<{lanes} x {}>", precision.llvm_type())), "{name}: no step of {lanes} lanes");
                assert!(
                    codegen.explain().contains(&format!("a vector step is {bytes} bytes, {lanes} lanes of {}", precision.llvm_type())),
                    "{}",
                    codegen.explain()
                );
                let so_path = format!("target/{name}.so");
                codegen.compile_to_so(&ir, &so_path).unwrap();
                let lib = rho_lang::dl::Library::open(std::path::Path::new(&so_path)).unwrap();
                let got: Vec<u64> = match precision {
                    Precision::F64 => {
                        let run: unsafe extern "C" fn(*const f64, *mut f64) = unsafe { lib.get("rho_kernel_exec_with_args").unwrap() };
                        let (cells, mut out) = (target_cells(), vec![0.0f64; 65]);
                        unsafe { run(cells.as_ptr(), out.as_mut_ptr()) };
                        out.iter().map(|v| v.to_bits()).collect()
                    }
                    Precision::F32 => {
                        let run: unsafe extern "C" fn(*const f32, *mut f32) = unsafe { lib.get("rho_kernel_exec_with_args").unwrap() };
                        let cells: Vec<f32> = target_cells().iter().map(|v| *v as f32).collect();
                        let mut out = vec![0.0f32; 65];
                        unsafe { run(cells.as_ptr(), out.as_mut_ptr()) };
                        out.iter().map(|v| u64::from(v.to_bits())).collect()
                    }
                };
                assert_eq!(got, meant, "{name}");
            }
        }
    }
    // Any other width is refused, as is a machine the compiler does not know.
    assert!(LlvmCodeGen::new("w").with_vector_bytes(24).is_err());
    assert!(LlvmCodeGen::new("w").with_target("armv7-linux-gnueabihf").is_err_and(|why| why.contains("32-bit ARM")));
    assert!(LlvmCodeGen::new("w").with_target("riscv64-linux-gnu").is_err());
    // A target brings its own width: one NEON register on aarch64.
    assert_eq!(LlvmCodeGen::new("w").with_target("aarch64-linux-gnu").unwrap().vector_bytes(), 16);
    assert_eq!(LlvmCodeGen::new("w").with_target("x86_64-linux-gnu").unwrap().vector_bytes(), 32);
    assert_eq!(LlvmCodeGen::new("w").with_target("aarch64-linux-gnu").unwrap().with_vector_bytes(32).unwrap().vector_bytes(), 32);
}

/// The first of these programs that runs.
fn first_that_runs(names: &[&str]) -> Option<String> {
    names
        .iter()
        .find(|n| std::process::Command::new(n).arg("--version").output().is_ok_and(|o| o.status.success()))
        .map(|n| n.to_string())
}

// Needs `qemu-aarch64` and a clang that links for aarch64 (on Ubuntu:
// `apt install qemu-user gcc-aarch64-linux-gnu`); skipped without them.
// $RHO_AARCH64_TARGET names another triple, $RHO_AARCH64_SYSROOT a sysroot.
#[test]
fn test_an_aarch64_static_kernel_gives_the_interpreters_bits_under_qemu() {
    let triple = std::env::var("RHO_AARCH64_TARGET").unwrap_or_else(|_| "aarch64-linux-gnu".to_string());
    let sysroot = std::env::var("RHO_AARCH64_SYSROOT").ok();
    let Some(qemu) = first_that_runs(&["qemu-aarch64", "qemu-aarch64-static"]) else {
        eprintln!("qemu-aarch64 not found: aarch64 test skipped");
        return;
    };
    let Some(clang) = first_that_runs(&["clang-22", "clang"]) else {
        eprintln!("clang not found: aarch64 test skipped");
        return;
    };
    let dir = std::path::Path::new("target/aarch64_static");
    std::fs::create_dir_all(dir).unwrap();
    // Link a program against the kernel, statically so that qemu needs no
    // library path; what clang says when it cannot is the reason to skip.
    let link = |main: &str, libs: &[&str], out: &str| -> Result<(), String> {
        let mut command = std::process::Command::new(&clang);
        command.current_dir(dir).arg(format!("--target={triple}"));
        if let Some(root) = &sysroot {
            command.arg(format!("--sysroot={root}"));
        }
        let done = command.args(["-static", "-O1", main]).args(libs).args(["-lm", "-pthread", "-o", out]).output().map_err(|e| e.to_string())?;
        if done.status.success() {
            Ok(())
        } else {
            Err(String::from_utf8_lossy(&done.stderr).lines().find(|l| l.contains("error")).unwrap_or("clang failed").to_string())
        }
    };
    std::fs::write(dir.join("probe.c"), "#include <pthread.h>\n#include <stdio.h>\nint main(void) { puts(\"ok\"); return 0; }\n").unwrap();
    if let Err(why) = link("probe.c", &[], "probe") {
        eprintln!("{clang} cannot link for {triple} ({why}): aarch64 test skipped");
        return;
    }
    let ran = std::process::Command::new(&qemu).arg(dir.join("probe")).output();
    if !ran.as_ref().is_ok_and(|o| o.status.success() && o.stdout == b"ok\n") {
        eprintln!("{qemu} did not run a program built for {triple}: aarch64 test skipped");
        return;
    }

    for (program, source, held) in [("arith", TARGET_ARITHMETIC, true), ("lib", TARGET_LIBRARY, false)] {
        for precision in [Precision::F64, Precision::F32] {
            let meant = target_meant(source, precision);
            let block = parse_rho_program(source).unwrap();
            let name = format!("{program}_{}", precision.llvm_type());
            // Every sweep split across three threads, as the differential
            // test does, so the runtime is exercised on the target too.
            let mut codegen = LlvmCodeGen::new(&name)
                .with_precision(precision)
                .with_max_sweeps(8)
                .with_threads(3)
                .with_grain(1)
                .with_target(&triple)
                .unwrap();
            if let Some(root) = &sysroot {
                codegen = codegen.with_sysroot(root);
            }
            let ir = codegen.generate_llvm_ir(&block).unwrap();
            let lanes = 16 / precision.bytes();
            assert!(ir.contains(&format!("<{lanes} x {}>", precision.llvm_type())), "{name}: a NEON register holds {lanes} lanes");
            let lib = format!("lib{name}.a");
            codegen.compile_to_static(&ir, &dir.join(&lib).to_string_lossy(), "k").unwrap();

            let (cell, word, digits) = match precision {
                Precision::F64 => ("double", "uint64_t", 16),
                Precision::F32 => ("float", "uint32_t", 8),
            };
            let given: Vec<String> = target_cells()
                .iter()
                .map(|v| match precision {
                    Precision::F64 => format!("0x{:016x}ull", v.to_bits()),
                    Precision::F32 => format!("0x{:08x}u", (*v as f32).to_bits()),
                })
                .collect();
            let room = codegen.element_count().max(65);
            let main = format!(
                "#include <stdint.h>\n#include <stdio.h>\n#include <string.h>\nvoid k_exec_with_args(const {cell} *, {cell} *);\nstatic const {word} given[65] = {{{}}};\nstatic {cell} in[{room}], out[{room}];\nint main(void) {{\n    memcpy(in, given, sizeof given);\n    k_exec_with_args(in, out);\n    for (int i = 0; i < 65; i++) {{ {word} b; memcpy(&b, &out[i], sizeof b); printf(\"%0{digits}llx\\n\", (unsigned long long)b); }}\n    return 0;\n}}\n",
                given.join(", ")
            );
            std::fs::write(dir.join(format!("{name}.c")), main).unwrap();
            link(&format!("{name}.c"), &[&lib], &name).unwrap_or_else(|why| panic!("{name} did not link: {why}"));
            let out = std::process::Command::new(&qemu).arg(dir.join(&name)).output().unwrap();
            assert!(out.status.success(), "{name} under {qemu}: {}", String::from_utf8_lossy(&out.stderr));
            let got: Vec<u64> = String::from_utf8(out.stdout).unwrap().lines().map(|l| u64::from_str_radix(l, 16).unwrap()).collect();
            assert_eq!(got.len(), 65, "{name}");
            if held {
                assert_eq!(got, meant, "{name}: the aarch64 kernel and the interpreter differ");
            } else {
                // exp, log, sin and cos are the target C library's: measured
                // against this machine's, not held to it.
                let apart = got.iter().zip(&meant).filter(|(g, m)| g != m).count();
                let furthest = got.iter().zip(&meant).map(|(g, m)| g.abs_diff(*m)).max().unwrap_or(0);
                eprintln!("aarch64 {name}: {apart} of 65 cells differ from this machine's C library, the furthest by {furthest} ulp");
            }
        }
    }
    // And whatever floating-point control the program it is linked into
    // has set, over cells that include NaN and both infinities.
    any_control_gives_the_same_cells(&clang, Some((&triple, sysroot.as_deref())), Some(&qemu), dir);
}

/// What a kernel must not take from its caller: one program each for
/// rounding and subnormals, for the greater and the lesser, and for making
/// NaN out of numbers.
const CONTROL_PROGRAMS: [(&str, &str); 3] = [
    ("round", "{\n    INPUT:◯ □ 5 13\n    ((INPUT × 0.5) + (INPUT × INPUT) + (INPUT / 3.0)) → =\n}"),
    ("order", "{\n    INPUT:◯ □ 5 13\n    ((INPUT ⌈ -0.0) ⌊ (▷1INPUT)) → =\n}"),
    ("nan", "{\n    INPUT:◯ □ 5 13\n    ((INPUT - INPUT) + (INPUT / INPUT) + (sqrt INPUT)) → =\n}"),
];

/// The target cells, with a NaN of each sign and both infinities among them.
fn control_cells() -> Vec<f64> {
    let mut cells = target_cells();
    cells[2] = f64::NAN;
    cells[3] = -f64::NAN;
    cells[30] = f64::INFINITY;
    cells[31] = f64::NEG_INFINITY;
    cells
}

/// The program a kernel is linked into for `any_control_gives_the_same_cells`:
/// it sets the control register, calls the kernel, reads the register back
/// and prints both. The first call is under flush-to-zero, so that is what
/// the pool's threads are made under.
const CONTROL_HARNESS: &str = r#"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
void k_exec_with_args(const CELL *, CELL *);
static const WORD given[65] = {GIVEN};
static CELL in[ROOM], out[ROOM];
#if defined(__aarch64__)
static uint64_t get(void) { uint64_t v; __asm__ __volatile__("mrs %0, fpcr" : "=r"(v)); return v; }
static void set(uint64_t v) { __asm__ __volatile__("msr fpcr, %0" : : "r"(v)); }
#define USUAL 0ull
#define CONTROL 0xffffffffull
static const uint64_t states[] = {1ull << 24, 0, 1ull << 22, 2ull << 22, 3ull << 22, 0x700};
#else
static uint64_t get(void) { uint32_t v; __asm__ __volatile__("stmxcsr %0" : "=m"(v)); return v; }
static void set(uint64_t v) { uint32_t w = (uint32_t)v; __asm__ __volatile__("ldmxcsr %0" : : "m"(w)); }
#define USUAL 0x1f80ull
#define CONTROL 0xffc0ull
static const uint64_t states[] = {0x9fc0, 0x1f80, 0x5f80, 0x3f80, 0x7f80, 0x1900};
#endif
static const char *names[] = {"flush", "usual", "up", "down", "zero", "trap"};
int main(void) {
    memcpy(in, given, sizeof given);
    for (int s = 0; s < 6; s++) {
        set(states[s]);
        /* A machine may not have a control bit at all (traps, on most arm). */
        int held = (get() & CONTROL) == states[s];
        k_exec_with_args(in, out);
        int back = (get() & CONTROL) == (held ? states[s] : (get() & CONTROL));
        set(USUAL);
        printf("state %s %s %s\n", names[s], held ? "set" : "absent", back ? "restored" : "changed");
        for (int i = 0; i < 65; i++) { WORD b; memcpy(&b, &out[i], sizeof b); printf("%llx\n", (unsigned long long)b); }
    }
    return 0;
}
"#;

/// Build each control program as a static kernel for `target` (this machine
/// when none), link it into the harness, run it — under `runner` when the
/// target is not this machine — and hold every state's cells to the usual
/// state's, bit for bit, and the usual state's to the interpreter's, a NaN
/// being a NaN whatever its sign and payload.
fn any_control_gives_the_same_cells(clang: &str, target: Option<(&str, Option<&str>)>, runner: Option<&str>, dir: &std::path::Path) {
    let machine = target.map_or("host", |(triple, _)| triple);
    for (program, source) in CONTROL_PROGRAMS {
        for precision in [Precision::F64, Precision::F32] {
            let meant = target_meant_of(source, precision, control_cells());
            let block = parse_rho_program(source).unwrap();
            let name = format!("control_{program}_{}", precision.llvm_type());
            let mut codegen = LlvmCodeGen::new(&name).with_precision(precision).with_max_sweeps(8).with_threads(3).with_grain(1);
            if let Some((triple, sysroot)) = target {
                codegen = codegen.with_target(triple).unwrap();
                if let Some(root) = sysroot {
                    codegen = codegen.with_sysroot(root);
                }
            }
            let ir = codegen.generate_llvm_ir(&block).unwrap();
            let lib = format!("lib{name}.a");
            codegen.compile_to_static(&ir, &dir.join(&lib).to_string_lossy(), "k").unwrap();

            let (cell, word, nan): (&str, &str, fn(u64) -> bool) = match precision {
                Precision::F64 => ("double", "uint64_t", |b| f64::from_bits(b).is_nan()),
                Precision::F32 => ("float", "uint32_t", |b| f32::from_bits(b as u32).is_nan()),
            };
            let given: Vec<String> = control_cells()
                .iter()
                .map(|v| match precision {
                    Precision::F64 => format!("0x{:016x}ull", v.to_bits()),
                    Precision::F32 => format!("0x{:08x}u", (*v as f32).to_bits()),
                })
                .collect();
            let main = CONTROL_HARNESS
                .replace("CELL", cell)
                .replace("WORD", word)
                .replace("GIVEN", &given.join(", "))
                .replace("ROOM", &codegen.element_count().max(65).to_string());
            std::fs::write(dir.join(format!("{name}.c")), main).unwrap();
            let mut link = std::process::Command::new(clang);
            link.current_dir(dir);
            if let Some((triple, sysroot)) = target {
                link.arg(format!("--target={triple}")).arg("-static");
                if let Some(root) = sysroot {
                    link.arg(format!("--sysroot={root}"));
                }
            }
            let linked = link.args(["-O1", &format!("{name}.c"), &lib, "-lm", "-pthread", "-o", &name]).output().unwrap();
            assert!(linked.status.success(), "{machine} {name} did not link: {}", String::from_utf8_lossy(&linked.stderr));
            let binary = std::fs::canonicalize(dir.join(&name)).unwrap();
            let out = match runner {
                Some(runner) => std::process::Command::new(runner).arg(&binary).output().unwrap(),
                None => std::process::Command::new(&binary).output().unwrap(),
            };
            // A kernel that makes a NaN while the caller traps on one dies here.
            assert!(out.status.success(), "{machine} {name}: {:?} {}", out.status, String::from_utf8_lossy(&out.stderr));

            let text = String::from_utf8(out.stdout).unwrap();
            let mut states: Vec<(String, Vec<u64>)> = Vec::new();
            for line in text.lines() {
                if let Some(state) = line.strip_prefix("state ") {
                    let said: Vec<&str> = state.split(' ').collect();
                    assert_eq!(said[2], "restored", "{machine} {name}: the caller's control after a call under {}", said[0]);
                    if said[1] == "absent" {
                        eprintln!("{machine} {name}: this machine has no control for {}, so it ran as usual", said[0]);
                    }
                    states.push((said[0].to_string(), Vec::new()));
                } else {
                    states.last_mut().unwrap().1.push(u64::from_str_radix(line, 16).unwrap());
                }
            }
            assert_eq!(states.len(), 6, "{machine} {name}");
            let usual = states.iter().find(|(state, _)| state == "usual").unwrap().1.clone();
            assert_eq!(usual.len(), 65, "{machine} {name}");
            for (i, (got, want)) in usual.iter().zip(&meant).enumerate() {
                assert!(got == want || (nan(*got) && nan(*want)), "{machine} {name} cell {i}: kernel {got:x} interpreter {want:x}");
            }
            for (state, cells) in &states {
                assert_eq!(cells, &usual, "{machine} {name}: under {state} the kernel gave other bits");
            }
        }
    }
}

/// A kernel linked into a program computes under that program's
/// floating-point control unless it sets its own: flush-to-zero from
/// -ffast-math, another rounding mode, a trap on an invalid operation.
#[test]
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn test_a_kernel_gives_the_same_cells_under_any_fp_control() {
    // The program around the kernel is built by this environment's own C
    // compiler, as the static-library test's is: a clang from elsewhere on
    // the path can link against one C library and load another.
    let Some(cc) = first_that_runs(&["cc"]) else {
        eprintln!("cc not found: control test skipped");
        return;
    };
    let dir = std::path::Path::new("target/fp_control");
    std::fs::create_dir_all(dir).unwrap();
    any_control_gives_the_same_cells(&cc, None, None, dir);
}

#[test]
fn test_rhoc_refuses_what_a_target_cannot_do() {
    let rhoc = env!("CARGO_BIN_EXE_rhoc");
    let mut cases = vec![
        (&["--sysroot", "/nowhere"][..], "--sysroot needs --target"),
        (&["--vector-bytes", "24"][..], "16, 32 or 64"),
        (&["--target", "armv7-linux-gnueabihf"][..], "32-bit ARM is not supported"),
        (&["--target", "riscv64-linux-gnu"][..], "only x86_64 and aarch64"),
    ];
    if cfg!(target_arch = "x86_64") {
        // Another machine's kernel is a static library, and does not run here.
        cases.push((&["--target", "aarch64-linux-gnu"][..], "add --emit-static"));
        cases.push((
            &["--target", "aarch64-linux-gnu", "--emit-static", "target/never.a", "--symbol-prefix", "k", "--run", "A=in.txt"][..],
            "does not run on this machine",
        ));
    }
    for (flags, says) in cases {
        let out = std::process::Command::new(rhoc).arg("examples/matrix_add.rho").args(flags).output().unwrap();
        assert!(!out.status.success(), "{flags:?}");
        assert!(String::from_utf8_lossy(&out.stderr).contains(says), "{flags:?}: {}", String::from_utf8_lossy(&out.stderr));
    }
}

/// A space larger than every input and the output — here a comparison
/// stretched to [4, 6] from [4, 1] and [1, 6] — read shifted along axis 1.
/// The shift's past-the-end test measured against element_count() (6), so
/// every cell of GE after the sixth read as zero and the kernel gave the sum
/// of GE alone, 4 3 3 2 2 1. Found by BPU's zscreen against rhoc 1.3.1.
#[test]
fn test_a_shift_reads_a_space_larger_than_the_grid() {
    let source = r#"{
        D:◯ □ 4 1
        BD:◯ □ 1 6
        (ind (D >= BD)) → GE
        (◇+0 (GE - ▽1 GE)) → =
    }"#;
    let d = vec![0.0, 1.0, 2.0, 3.0];
    let bd = vec![0.0, 0.5, 1.0, 1.5, 2.0, 2.5];
    let block = parse_rho_program(source).unwrap();
    let mut env: Env = Env::new();
    env.insert("D".to_string(), Grid::from(vec![4, 1], d.clone()));
    env.insert("BD".to_string(), Grid::from(vec![1, 6], bd.clone()));
    let expected = interpret(&block, &env, 0.0).unwrap()["OUTPUT"].cells.clone();
    assert_eq!(expected, vec![1.0, 0.0, 1.0, 0.0, 1.0, 1.0]);

    let out = run_spaces(
        "shift_wide",
        source,
        &[("D", d), ("BD", bd), ("OUTPUT", vec![0.0; 6])],
    );
    assert_eq!(out["OUTPUT"], expected);

    // Through the bounded entrypoint too, given the whole grid: a space
    // larger than the grid is the kernel's own and is swept whole.
    let source = r#"{
        INPUT:◯ □ 5
        (ind ((□1 INPUT) >= (□0 INPUT))) → GE
        (◇+0 (GE - ▽1 GE)) → =
    }"#;
    let input = vec![3.0, 1.0, 4.0, 1.0, 5.0];
    let block = parse_rho_program(source).unwrap();
    let mut env: Env = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![5], input.clone()));
    let expected = interpret(&block, &env, 0.0).unwrap()["OUTPUT"].cells.clone();
    assert_eq!(run_kernel("shift_wide_args", source, &input), expected);

    let mut codegen = LlvmCodeGen::new("shift_wide_bounded");
    let ir = codegen.generate_llvm_ir(&block).unwrap();
    let so_path = "target/shift_wide_bounded.so";
    assert!(codegen.compile_to_so(&ir, so_path).is_ok());
    let lib = rho_lang::dl::Library::open(std::path::Path::new(so_path)).unwrap();
    let func: unsafe extern "C" fn(*const f64, *mut f64, i64) =
        unsafe { lib.get("rho_kernel_exec_bounded").unwrap() };
    let mut output = vec![0.0; 5];
    unsafe { func(input.as_ptr(), output.as_mut_ptr(), 5) };
    assert_eq!(output, expected);
}


/// `◐ C A B` passes the value it chooses untouched, so an infinity or a
/// NaN on the side not chosen goes nowhere — where the arithmetic choice
/// `(C × A) + ((1 - C) × B)` turns both into NaN. Its mask is read as `ind`
/// reads it: a comparison's truth, also where the left side is zero, and
/// otherwise not zero, which a NaN is not. The three stretch as two
/// operands do.
#[test]
fn test_the_choice_passes_its_value_untouched() {
    let source = r#"{
        INPUT:◯ □ 8
        (1.0 / INPUT) → R
        (◐ (INPUT >= 0.0) R (log INPUT)) → A
        (◐ INPUT 5.0 (0.0 - R)) → B
        ((ind (A == A)) + (10.0 × (◐ (INPUT == 0.0) A B))) → =
    }"#;
    let input = vec![2.0, 0.0, -0.0, -4.0, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 0.5];
    // A: 1/x where x >= 0 (both zeros give ±inf), log x elsewhere (NaN for
    // a negative, and for NaN, which is not >= 0).
    // B: 5 where x is not zero (NaN included), -(1/x) at the zeros.
    let a: Vec<f64> = input.iter().map(|x| if *x >= 0.0 { 1.0 / x } else { x.ln() }).collect();
    let b: Vec<f64> = input.iter().map(|x| if *x != 0.0 { 5.0 } else { -(1.0 / x) }).collect();
    let expected: Vec<f64> = (0..8)
        .map(|i| {
            let picked = if input[i] == 0.0 { a[i] } else { b[i] };
            f64::from(u8::from(a[i] == a[i])) + 10.0 * picked
        })
        .collect();
    assert_eq!(expected[1], 1.0 + 10.0 * f64::INFINITY);
    assert_eq!(expected[2], 1.0 + 10.0 * f64::NEG_INFINITY);
    let block = parse_rho_program(source).unwrap();
    let mut env: Env = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![8], input.clone()));
    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&interpret(&block, &env, 0.0).unwrap()["OUTPUT"].cells), bits(&expected));
    assert_eq!(bits(&run_kernel("pick_untouched", source, &input)), bits(&expected));
    let narrow: Vec<f64> = expected.iter().map(|v| *v as f32 as f64).collect();
    let got32 = run_at("pick_untouched_f32", source, &input, Precision::F32);
    assert_eq!(got32.len(), 8);
    for (g, n) in got32.iter().zip(&narrow) {
        assert!(g.to_bits() == n.to_bits() || (g.is_nan() && n.is_nan()), "{got32:?} vs {narrow:?}");
    }

    // The arithmetic choice it replaces loses the chosen value to the other.
    let arithmetic = r#"{
        INPUT:◯ □ 8
        (ind (INPUT > 0.0)) → C
        ((C × INPUT) + ((1.0 - C) × (1.0 / INPUT))) → =
    }"#;
    let out = run_kernel("pick_arithmetic", arithmetic, &input);
    // At -inf the choice is 1/-inf = -0, but 0 × -inf is NaN.
    assert!(out[5].is_nan(), "{out:?}");
    let picked = run_kernel(
        "pick_instead",
        "{\n    INPUT:◯ □ 8\n    (◐ (INPUT > 0.0) INPUT (1.0 / INPUT)) → =\n}",
        &input,
    );
    assert_eq!(picked[5].to_bits(), (-0.0f64).to_bits(), "{picked:?}");

    // Stretched: a column mask against a row of values and a grid.
    let source = r#"{
        INPUT:◯ □ 3 4
        ROW:◯ □ 1 4
        COL:◯ □ 3 1
        (◐ (COL > 0.0) ROW INPUT) → =
    }"#;
    let grid: Vec<f64> = (0..12).map(|i| i as f64).collect();
    let row = vec![-1.0, -2.0, -3.0, -4.0];
    let col = vec![1.0, 0.0, 1.0];
    let out = run_spaces(
        "pick_stretched",
        source,
        &[("INPUT", grid.clone()), ("ROW", row.clone()), ("COL", col.clone()), ("OUTPUT", vec![0.0; 12])],
    );
    let mut env: Env = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![3, 4], grid));
    env.insert("ROW".to_string(), Grid::from(vec![1, 4], row));
    env.insert("COL".to_string(), Grid::from(vec![3, 1], col));
    let block = parse_rho_program(source).unwrap();
    let meant = interpret(&block, &env, 0.0).unwrap()["OUTPUT"].cells.clone();
    assert_eq!(meant, vec![-1.0, -2.0, -3.0, -4.0, 4.0, 5.0, 6.0, 7.0, -1.0, -2.0, -3.0, -4.0]);
    assert_eq!(out["OUTPUT"], meant);

    // What it refuses, with the line.
    for (bad, needle) in [
        ("{\n    INPUT:◯ □ 4\n    (◐ INPUT 1.0) → =\n}", "takes 3 arguments"),
        ("{\n    INPUT:◯ □ 4\n    (◐ INPUT 1.0 2.0 3.0) → =\n}", "takes 3 arguments"),
        ("{\n    INPUT:◯ □ 4\n    ROW:◯ □ 3\n    (◐ INPUT ROW 0.0) → =\n}", ""),
    ] {
        let err = parse_rho_program(bad).map(|_| ()).expect_err(bad);
        let text = format!("{err}");
        assert!(text.contains(needle), "{bad}: {text}");
    }

    // A glyph is no name: a program's own `pick` — a function, a parameter,
    // a space — means what it meant before the choice was added.
    let mut env: Env = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![4], vec![1.0, -2.0, 0.0, 3.5]));
    for named in [
        "pick:{ A B C ((A × 2.0) + (B × C)) }\n{\n    INPUT:◯ □ 4\n    (pick INPUT 1.0 1.0) → =\n}",
        "twice:{ pick (pick × 2.0) }\n{\n    INPUT:◯ □ 4\n    ((twice INPUT) + 1.0) → =\n}",
        "{\n    INPUT:◯ □ 4\n    (INPUT × 2.0) → pick\n    (pick + 1.0) → =\n}",
    ] {
        let block = parse_rho_program(named).unwrap_or_else(|e| panic!("{named}: {e}"));
        assert_eq!(interpret(&block, &env, 0.0).unwrap()["OUTPUT"].cells, vec![3.0, -3.0, 1.0, 8.0], "{named}");
    }

    // `<?>` is `◐`, in every place it can stand.
    let ascii = "{\n    INPUT:◯ □ 8\n    (<?> (INPUT > 0.0) INPUT (1.0 / INPUT)) -> =\n}";
    let glyph = "{\n    INPUT:◯ □ 8\n    (◐ (INPUT > 0.0) INPUT (1.0 / INPUT)) → =\n}";
    assert_eq!(parse_rho_program(ascii).unwrap().statements, parse_rho_program(glyph).unwrap().statements);

}

/// The order a grade gives: stable, -0 equal to +0, a NaN after every
/// number whichever way the grade runs.
#[test]
fn test_a_grade_orders_stably_with_nan_last() {
    let source = r#"{
        INPUT:◯ □ 7
        ((⍋INPUT) + (10.0 × (⍒INPUT))) → =
    }"#;
    let input = vec![3.0, 1.0, f64::NAN, 1.0, -0.0, 0.0, 2.0];
    // ⍋: -0 0 (in order) 1 1 (in order) 2 3 NaN  → 4 5 1 3 6 0 2
    // ⍒: 3 2 1 1 0 -0 NaN                        → 0 6 1 3 4 5 2
    let up = [4.0, 5.0, 1.0, 3.0, 6.0, 0.0, 2.0];
    let down = [0.0, 6.0, 1.0, 3.0, 4.0, 5.0, 2.0];
    let expected: Vec<f64> = up.iter().zip(&down).map(|(u, d)| u + 10.0 * d).collect();
    let block = parse_rho_program(source).unwrap();
    let mut env: Env = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![7], input.clone()));
    assert_eq!(interpret(&block, &env, 0.0).unwrap()["OUTPUT"].cells, expected);
    assert_eq!(run_kernel("grade_order", source, &input), expected);
    assert_eq!(run_at("grade_order_f32", source, &input, Precision::F32), expected);
}

/// The K largest, as BPU's topk keeps them: grade falling, read in that
/// order, take K. Held to a sort in Rust, and along the last axis of a grid
/// a line at a time.
#[test]
fn test_the_k_largest_are_a_grade_a_read_and_a_take() {
    let source = r#"{
        INPUT:◯ □ 1000
        ((⍒INPUT) ⌷ INPUT) → SORTED
        (32 ↑ SORTED) → =
    }"#;
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let input: Vec<f64> = (0..1000)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            // Coarse values, so there are ties.
            ((state >> 11) % 400) as f64 / 4.0
        })
        .collect();
    let mut sorted = input.clone();
    sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let out = run_kernel("topk", source, &input);
    assert_eq!(&out[..32], &sorted[..32]);
    let block = parse_rho_program(source).unwrap();
    let mut env: Env = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![1000], input.clone()));
    assert_eq!(interpret(&block, &env, 0.0).unwrap()["OUTPUT"].cells, sorted[..32].to_vec());

    // A long line goes through the runtime's radix sort, a short one
    // through its merge sort: both are held to the interpreter's order
    // over ties, NaNs and both zeros, rising and falling, at f64 and f32.
    let source = r#"{
        INPUT:◯ □ 1000
        ((⍋INPUT) + (1000.0 × (⍒INPUT))) → =
    }"#;
    let mut long = input.clone();
    for (k, v) in long.iter_mut().enumerate() {
        match k % 37 {
            0 => *v = f64::NAN,
            1 => *v = -0.0,
            2 => *v = 0.0,
            3 => *v = -*v,
            4 => *v = f64::NEG_INFINITY,
            _ => {}
        }
    }
    let block = parse_rho_program(source).unwrap();
    let mut env: Env = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![1000], long.clone()));
    let meant = interpret(&block, &env, 0.0).unwrap()["OUTPUT"].cells.clone();
    assert_eq!(run_kernel("grade_long", source, &long), meant);
    let narrow: Vec<f64> = long.iter().map(|v| *v as f32 as f64).collect();
    let mut env32: Env<f32> = Env::new();
    env32.insert("INPUT".to_string(), Grid::from(vec![1000], narrow.iter().map(|v| *v as f32).collect()));
    let meant32: Vec<f64> = interpret(&block, &env32, 0.0).unwrap()["OUTPUT"].cells.iter().map(|v| *v as f64).collect();
    assert_eq!(run_at("grade_long_f32", source, &narrow, Precision::F32), meant32);

    // Each row of a grid graded along its own axis.
    let source = r#"{
        INPUT:◯ □ 4 50
        (⍒1INPUT) → G
        ((G + (50.0 × (⍳0 INPUT))) ⌷ INPUT) → =
    }"#;
    let grid: Vec<f64> = input[..200].to_vec();
    let out = run_kernel("topk_rows", source, &grid);
    for r in 0..4 {
        let mut row = grid[r * 50..(r + 1) * 50].to_vec();
        row.sort_by(|a, b| b.partial_cmp(a).unwrap());
        assert_eq!(&out[r * 50..(r + 1) * 50], &row[..], "row {r}");
    }
}

/// BPU's tsdetect `advance` — an EWMA baseline that learns only from what
/// it calls normal, two capped one-sided sums, an alarm with hysteresis —
/// written as a walk (examples/cusum.rho), against the same in Rust, item
/// by item, and against the interpreter.
#[test]
fn test_a_walk_carries_the_state_of_a_change_detector() {
    let source = std::fs::read_to_string("examples/cusum.rho").unwrap();
    let n = 4096;
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let xs: Vec<f64> = (0..n)
        .map(|i| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let noise = ((state >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 2.0;
            noise + if (2000..2300).contains(&i) { 6.0 } else { 0.0 }
        })
        .collect();

    // The detector, as tsdetect has it: the state is (mean, var, up, down,
    // seen, alarm), and the flags are the alarm after each sample.
    type State = (f64, f64, f64, f64, u64, bool);
    let detect = |xs: &[f64], start: State| -> (Vec<f64>, State) {
        let (mut mean, mut var, mut up, mut down, mut seen, mut alarm) = start;
        let mut flags = Vec::new();
        for &x in xs {
            if seen == 0 {
                mean = x;
                seen = 1;
            } else {
                let alpha = 1.0 / ((seen.min(255)) as f64 + 1.0);
                let d = x - mean;
                let sigma = var.sqrt();
                let slack = 0.5 * sigma;
                up = (up + d - slack).max(0.0).min(16.0 * sigma);
                down = (down - d - slack).max(0.0).min(16.0 * sigma);
                alarm = if alarm {
                    !(up < sigma && down < sigma)
                } else {
                    seen >= 256 && (up > 8.0 * sigma || down > 8.0 * sigma)
                };
                if !alarm {
                    mean += alpha * d;
                    var = (1.0 - alpha) * (var + alpha * d * d);
                }
                seen += 1;
            }
            flags.push(if alarm { 1.0 } else { 0.0 });
        }
        (flags, (mean, var, up, down, seen, alarm))
    };

    // The kernel and the interpreter from a state, each held to Rust: the
    // flags and every part of the state they hand on.
    let check = |label: &str, xs: &[f64], start: State| -> State {
        let (flags, end) = detect(xs, start);
        let (mean, var, up, down, seen, alarm) = start;
        let given = [
            ("MEAN0", mean),
            ("VAR0", var),
            ("UP0", up),
            ("DOWN0", down),
            ("SEEN0", seen as f64),
            ("ALARM0", f64::from(u8::from(alarm))),
        ];
        let mut supplied: Vec<(&str, Vec<f64>)> = vec![("XS", xs.to_vec()), ("OUTPUT", vec![0.0; n])];
        supplied.extend(given.iter().map(|(q, v)| (*q, vec![*v])));
        for q in ["MEAN", "VAR", "UP", "DOWN", "SEEN", "ALARM"] {
            supplied.push((q, vec![0.0]));
        }
        let out = run_spaces(&format!("cusum_{label}"), &source, &supplied);
        let wanted = [
            ("MEAN", end.0),
            ("VAR", end.1),
            ("UP", end.2),
            ("DOWN", end.3),
            ("SEEN", end.4 as f64),
            ("ALARM", f64::from(u8::from(end.5))),
        ];
        assert_eq!(out["OUTPUT"], flags, "{label}");
        for (q, v) in wanted {
            assert_eq!(out[q], vec![v], "{label}: {q}");
        }

        let block = parse_rho_program(&source).unwrap();
        let mut env: Env = Env::new();
        env.insert("XS".to_string(), Grid::from(vec![n, 1], xs.to_vec()));
        for (q, v) in given {
            env.insert(q.to_string(), Grid::from(vec![1], vec![v]));
        }
        let interpreted = interpret(&block, &env, 0.0).unwrap();
        assert_eq!(interpreted["OUTPUT"].cells, flags, "{label}");
        for (q, v) in wanted {
            assert_eq!(interpreted[q].cells, vec![v], "{label}: {q}");
        }
        end
    };

    let fresh: State = (0.0, 0.0, 0.0, 0.0, 0, false);
    let (flags, _) = detect(&xs, fresh);
    assert!(flags.contains(&1.0), "the shift should raise the alarm");
    let end = check("fresh", &xs, fresh);
    // A state nobody has fed yet but that is not zero: the first sample
    // sets the mean alone, and the rest stands until the second.
    check("stale", &xs, (7.0, 4.0, 3.0, 2.0, 0, true));
    // The next block, from where the first left off.
    let next: Vec<f64> = xs.iter().rev().map(|x| x * 0.5).collect();
    check("handed_on", &next, end);
}

/// A walk along the inner axis of a grid: each item is a column, a carried
/// column, and a kept history the grid's shape again; the kernel and the
/// interpreter agree, through the table entrypoint and the bounded one.
#[test]
fn test_a_walk_along_an_inner_axis_keeps_its_history_in_place() {
    let source = r#"{
        INPUT:◯ □ 3 5
        (◇<1 INPUT) → C
        ⍀1 INPUT → X {
            ((▷C) + (X × 0.5)) → C
            ((⍋C) + X) → K
            (◇+ K) → S
        }
        ((K × 2.0) + (□1 C)) → T
        (T + (□1 (◇+ S))) → =
    }"#;
    let input: Vec<f64> = (0..15).map(|i| ((i * 7) % 11) as f64 - 4.0).collect();
    let block = parse_rho_program(source).unwrap();
    let mut env: Env = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![3, 5], input.clone()));
    let interpreted = interpret(&block, &env, 0.0).unwrap();
    assert_eq!(interpreted["K"].shape, vec![3, 5]);
    // A one-cell value of each column, kept along axis 1.
    assert_eq!(interpreted["S"].shape, vec![1, 5]);
    let expected = interpreted["OUTPUT"].cells.clone();
    assert_eq!(run_kernel("walk_inner", source, &input), expected);
    assert_eq!(run_at("walk_inner_f32", source, &input, Precision::F32).len(), expected.len());

    let mut codegen = LlvmCodeGen::new("walk_inner_bounded");
    let ir = codegen.generate_llvm_ir(&block).unwrap();
    let so_path = "target/walk_inner_bounded.so";
    assert!(codegen.compile_to_so(&ir, so_path).is_ok());
    let lib = rho_lang::dl::Library::open(std::path::Path::new(so_path)).unwrap();
    let func: unsafe extern "C" fn(*const f64, *mut f64, i64) =
        unsafe { lib.get("rho_kernel_exec_bounded").unwrap() };
    let mut output = vec![0.0; 15];
    unsafe { func(input.as_ptr(), output.as_mut_ptr(), 15) };
    assert_eq!(output, expected);
}

/// What a walk refuses, each with its line.
#[test]
fn test_a_walk_refuses_what_it_cannot_mean() {
    let cases: [(&str, &str, usize); 9] = [
        ("{\n    INPUT:◯ □ 4\n    INPUT → XS\n    ⍀ XS → X {\n        (X + XS) → XS\n    }\n    XS → =\n}", "the space it walks", 5),
        ("{\n    INPUT:◯ □ 4\n    ⍀ INPUT → X {\n        ⍀ INPUT → Y {\n        (Y + X) → Z\n    }\n    INPUT → =\n}", "not inside a function or another walk", 4),
        ("{\n    INPUT:◯ □ 4\n    ⍀ INPUT → X {\n        (X + 1.0) → =\n    }\n}", "does not end the program", 4),
        ("{\n    INPUT:◯ □ 4\n    ⍀ INPUT → INPUT {\n        (INPUT + 1.0) → Y\n    }\n    Y → =\n}", "a name of its own", 3),
        ("{\n    INPUT:◯ □ 4\n    ⍀ INPUT → X {\n        (D + X) → D\n    }\n    D → =\n}", "read before this item writes it", 4),
        ("{\n    INPUT:◯ □ 4\n    INPUT → S\n    ⍀ INPUT → X {\n        (◇+ (X + S)) → S\n    }\n    S → =\n}", "S", 5),
        ("{\n    INPUT:◯ □ 4\n    ⍀3 INPUT → X {\n        (X + 1.0) → Y\n    }\n    INPUT → =\n}", "no axis", 3),
        ("{\n    INPUT:◯ □ 4\n    ⍀ NOPE → X {\n        (X + 1.0) → Y\n    }\n    INPUT → =\n}", "NOPE", 3),
        ("{\n    INPUT:◯ □ 4\n    ⍀ INPUT → X {\n        (X + 1.0) ⇒ X\n    }\n    INPUT → =\n}", "`⇒` inside a walk", 4),
    ];
    for (source, says, line) in cases {
        let err = parse_rho_program(source).expect_err(source);
        let text = format!("{err}");
        assert!(text.contains(says), "{source}\n{text}");
        assert_eq!(err.line(), Some(line), "{source}\n{text}");
    }

    // The kernel grades a space; the interpreter would grade anything, so
    // the refusal is the compiler's, with the line.
    let source = "{\n    INPUT:◯ □ 4\n    (⍋(INPUT + 1.0)) → =\n}";
    let block = parse_rho_program(source).unwrap();
    let err = LlvmCodeGen::new("grade_computed").generate_llvm_ir(&block).expect_err("refused");
    assert!(format!("{err}").contains("grades a declared space"), "{err}");
}

/// A grade inside a `⇒`, on the pool: the loop swaps its two grids each
/// round through the table of pointers, and the grade read the grid from
/// before the first round until it read the table. Found by difftest
/// (seed 99, round 94).
#[test]
fn test_a_grade_inside_a_loop_reads_the_current_grid() {
    let source = r#"{
        INPUT:◯ □ 8
        INPUT → X
        ((⍒X) + (X × 0.5)) ⇒ X
        X → =
    }"#;
    let input = vec![1.8, -9.2, -0.07, -0.78, 0.75, 3.7, 1.96, 9.5];
    let block = parse_rho_program(source).unwrap();
    let mut env: Env = Env::new();
    env.insert("INPUT".to_string(), Grid::from(vec![8], input.clone()));
    let options = Options { tau: 0.0, max_sweeps: 6 };
    let meant = interpret_with(&block, &env, &options).unwrap()["OUTPUT"].cells.clone();
    for threads in [1, 3] {
        let mut codegen = LlvmCodeGen::new("grade_loop").with_max_sweeps(6).with_threads(threads).with_grain(1);
        let ir = codegen.generate_llvm_ir(&block).unwrap();
        let so_path = format!("target/grade_loop_{threads}.so");
        assert!(codegen.compile_to_so(&ir, &so_path).is_ok());
        let (out, sweeps, _) = run_iterating(&so_path, &input, 8);
        assert_eq!(sweeps, 6);
        assert_eq!(out, meant, "{threads} threads");
    }
}

/// Two faults of the circuit that 1.3 had and difftest found once its
/// programs changed. A starting grid made of two folds is captured and
/// replayed, so it reaches the loop late; a turn of a space from outside
/// the loop, replayed inside it, had then begun streaming already, and in
/// the clock the first round's start cleared the stage behind it the loop
/// counted one cell too many and never finished a round. And Verilator
/// gathers the constants of a sum of reals to the front, so `(a + 49) + b`
/// was simulated as `49 + (a + b)`.
#[test]
fn test_a_circuit_loop_waits_for_its_round_and_keeps_a_sums_order() {
    if !verilator_available() {
        eprintln!("verilator not found: circuit test skipped");
        return;
    }
    use rho_lang::codegen::sv::Numbers;
    let late = "{\n    INPUT:◯ □ 3 4\n    (◇<1 INPUT) → T0\n    ((◇+0 INPUT) + (◇>0 INPUT)) → T2\n    (-4 ↑0 T0) ⇒ T2\n    T2 → =\n}";
    let order = "{\n    INPUT:◯ □ 8 1\n    (▷0INPUT) → T1\n    (((sin T1) + (7.0 ^ 2.0)) + (▷T1)) → T1\n    T1 → =\n}";
    for (name, source, shape) in [("late", late, vec![3, 4]), ("order", order, vec![8, 1])] {
        let cells: usize = shape.iter().product();
        let grid: Vec<f64> = (0..cells).map(|i| ((i as f64) * 1.37).sin() * 9.0 + 0.125).collect();
        let block = parse_rho_program(source).unwrap();
        let options = Options { tau: 0.0, max_sweeps: 8 };
        let mut env: Env<f64> = Env::new();
        env.insert("INPUT".to_string(), Grid::from(shape.clone(), grid.clone()));
        let meant = interpret_with(&block, &env, &options).unwrap()["OUTPUT"].cells.clone();
        let circuit = rho_lang::codegen::sv::emit(&block, 0.0, Some(8), Numbers::Real).unwrap_or_else(|e| panic!("{name}: {e}"));
        let run = rho_lang::codegen::sv::simulate(&circuit, std::path::Path::new(&format!("target/sv_fault_{name}")), std::slice::from_ref(&grid))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(bits(&run.output), bits(&meant), "{name}: circuit vs interpreter");
    }
}

#[test]
fn test_a_fixed_point_residue_of_a_negative_number_takes_the_divisors_sign() {
    // B - A × ⌊B ÷ A⌋ with the quotient truncated to F bits loses the
    // fraction the floor needs when it is negative and below 2^-F, and the
    // residue came out negative. Both the reference and the circuit now
    // take it on the raw integers. The cases are BPU's, with the exact
    // answers written out, so a shared mistake cannot pass.
    use rho_lang::codegen::sv::Numbers;
    use rho_lang::numeric::Fixed;
    let block = parse_rho_program("{\n    A:◯ □ 6\n    B:◯ □ 6\n    (A | B) → =\n}").unwrap();
    fn reference<const W: u32, const F: u32>(block: &rho_lang::ast::ToposBlock, a: &[f64], b: &[f64]) -> Vec<f64> {
        let mut env: Env<Fixed<W, F>> = Env::new();
        env.insert("A".to_string(), Grid::from(vec![6], a.iter().map(|v| Fixed::from_f64(*v)).collect()));
        env.insert("B".to_string(), Grid::from(vec![6], b.iter().map(|v| Fixed::from_f64(*v)).collect()));
        interpret_with(block, &env, &Options { tau: 0.0, max_sweeps: 1 }).unwrap()["OUTPUT"].cells.iter().map(|c| c.to_f64()).collect()
    }
    let tiny = 1.0 / 65536.0;
    // The format's width and fraction bits, then A, B and A | B.
    type Case = (u32, u32, [f64; 6], [f64; 6], [f64; 6]);
    let cases: [Case; 3] = [
        (34, 0, [65536.0, 7.0, -7.0, 5.0, 0.0, 3.0], [-196615.0, -15.0, 15.0, 15.0, -4.0, -1.0], [65529.0, 6.0, -6.0, 0.0, -4.0, 2.0]),
        (32, 16, [3.0, 3.0, -3.0, 0.5, 2.0, 7.0], [-(3.0 + tiny), 3.0 + tiny, 3.0 + tiny, -0.75, -0.0, -14.0], [3.0 - tiny, tiny, -(3.0 - tiny), 0.25, 0.0, 0.0]),
        (16, 2, [7.0, 5.0, -5.0, 2.5, 1.0, 4.0], [-15.0, -10.25, 10.25, -0.25, -0.75, -16.0], [6.0, 4.75, -4.75, 2.25, 0.25, 0.0]),
    ];
    for (width, frac, a, b, want) in cases {
        let meant = match (width, frac) {
            (34, 0) => reference::<34, 0>(&block, &a, &b),
            (32, 16) => reference::<32, 16>(&block, &a, &b),
            _ => reference::<16, 2>(&block, &a, &b),
        };
        assert_eq!(meant, want, "{width}.{frac}: the reference");
        if !verilator_available() {
            eprintln!("verilator not found: circuit test skipped");
            continue;
        }
        let circuit = rho_lang::codegen::sv::emit(&block, 0.0, None, Numbers::Fixed { width, frac }).unwrap();
        let run = rho_lang::codegen::sv::simulate(&circuit, std::path::Path::new(&format!("target/sv_residue_{width}_{frac}")), &[a.to_vec(), b.to_vec()]).unwrap();
        assert_eq!(run.output, want, "{width}.{frac}: the circuit\n{}", circuit.module);
    }
}

#[test]
fn test_the_interpreter_sorts_a_grades_line_once() {
    // Every cell of a line asks for the same order. Sorted again for each
    // of them, a grade of 262144 cells did not finish; sorted once a line,
    // it takes a moment, and gives the order a direct sort gives.
    let n = 262144usize;
    let values: Vec<f64> = (0..n).map(|i| (((i * 7919) % 1000003) as f64 * 0.37).sin()).collect();
    for (glyph, down) in [("⍋", false), ("⍒", true)] {
        let block = parse_rho_program(&format!("{{\n    X:◯ □ {n}\n    ({glyph} X) → =\n}}")).unwrap();
        let mut env: Env<f64> = Env::new();
        env.insert("X".to_string(), Grid::from(vec![n], values.clone()));
        let started = std::time::Instant::now();
        let got = interpret_with(&block, &env, &Options { tau: 0.0, max_sweeps: 1 }).unwrap()["OUTPUT"].cells.clone();
        assert!(started.elapsed().as_secs() < 30, "{glyph}: {:?}", started.elapsed());
        let mut want: Vec<usize> = (0..n).collect();
        want.sort_by(|&i, &j| {
            let order = values[i].partial_cmp(&values[j]).unwrap();
            if down { order.reverse() } else { order }
        });
        assert_eq!(got, want.iter().map(|&i| i as f64).collect::<Vec<f64>>(), "{glyph}");
    }
}

#[test]
fn test_a_hint_never_rewrites_a_comment() {
    // The program parses and is refused later, so any change that still
    // parses would pass; a comment's prose (`[LO, HI)`, `exp(t)`) was
    // offered as the fix under the real reason. A change that leaves the
    // code as it was is no hint.
    let source = "{\n    // The share of cells in [LO, HI), and exp(t) of it.\n    X:◯ □ 4 4\n    (X × 2.0) → Y /* np.sum(Y) */\n    (16 ⍴ (Y + 1.0)) → =\n}";
    let block = parse_rho_program(source).unwrap();
    let err = LlvmCodeGen::new("hint_comment").generate_llvm_ir(&block).unwrap_err();
    assert!(err.to_string().contains("⍴"), "{err}");
    let hints = rho_lang::hint::suggest(source, &err);
    assert!(hints.is_empty(), "{}", rho_lang::hint::render(&hints, rho_lang::hint::Lang::En));
    // On code, the same habit is still given back.
    let refused = "{\n    X:◯ □ 4 4\n    np.sum(X) → =\n}";
    let err = parse_rho_program(refused).unwrap_err();
    let hints = rho_lang::hint::suggest(refused, &err);
    assert!(hints.iter().any(|h| h.apply(refused).is_some_and(|f| parse_rho_program(&f).is_ok())), "{}", rho_lang::hint::render(&hints, rho_lang::hint::Lang::En));
}
