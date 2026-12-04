//! Property-Based Testing (PBT) suite encoding Lean 4 Theorems 2.1–2.11
//! (`formalization/TriadCore.lean`) directly against `triad_core_rs`.
//!
//! All properties use `prop_assert!` / `prop_assert_eq!` (non-panicking shrinking)
//! and `failure_persistence: None` so tests run cleanly under debug, `--release`,
//! and `cargo +nightly miri test` (`cfg(miri)` scales iteration counts automatically).

use core::mem::{align_of, offset_of, size_of};
use proptest::prelude::*;
use triad_core_rs::{
    anisotropic_stiffness_rotor_f32, anisotropic_stiffness_rotor_f64, beltrami_morse_gate_f32,
    build_kelvin_mandel_so6_rotor_matrix_f32, build_kelvin_mandel_so6_rotor_matrix_f64,
    cayley_attitude_update_f32, cayley_rotor_so16_step_f32, cayley_rotor_so16_vectors_f32,
    compute_spatial_mad_floor_256_c, contact_sheaf_se2_step_f32, continuity_clutter_filter_f32,
    eval_skew_triad_operator, fast_cos, fast_sin, kelvin_mandel_so6_rotor_f32,
    kelvin_mandel_so6_rotor_f64, morse_gate_step_1d_f32, morse_innovation_gate_f32,
    rigid_contact_coboundary_solver_f32, rotate_stiffness_so6_f64, safe_core, skew_triad_step_f32,
    slow_fast_cascade_k16_f32, so_skew_tiebreaker_f32, spherical_cascade_integrator_f32,
    triad_arena_global, triad_arena_init, triad_arena_reset, triad_arena_size_bytes,
    triad_arena_step, triad_universal_arena_global, TriadContactEdge, TriadContactNode,
    TriadMorseState, TriadTelemetry, TriadUniversalArena, CASCADE_DIM, CASCADE_W_SIZE,
    EDGE_CONTAINER_NESTING, EDGE_PEG_DOCKING, EDGE_UNILATERAL, MAX_CONTACT_EDGES,
    MAX_CONTACT_NODES, MAX_TRIAD_STEP_DIM, ROTOR_DIM,
};

// ============================================================================
// Configuration & Adversarial Input Strategies
// ============================================================================

fn pbt_config(native_cases: u32, miri_cases: u32) -> ProptestConfig {
    ProptestConfig {
        cases: if cfg!(miri) { miri_cases } else { native_cases },
        failure_persistence: None,
        max_shrink_iters: if cfg!(miri) { 16 } else { 512 },
        ..ProptestConfig::default()
    }
}

/// Finite `f32` strategy mixing uniform samples with adversarial boundary values
/// (zeros, signed zero, subnormals, tiny/large magnitudes).
fn adv_f32(bound: f32) -> impl Strategy<Value = f32> {
    prop_oneof![
        8 => -bound..=bound,
        1 => Just(0.0f32),
        1 => Just(-0.0f32),
        1 => Just(1.0e-6f32),
        1 => Just(-1.0e-6f32),
        1 => Just(f32::MIN_POSITIVE),
        1 => Just(-f32::MIN_POSITIVE),
        1 => Just(1.0e-40f32),  // subnormal
        1 => Just(-1.0e-40f32), // negative subnormal
        1 => Just(bound),
        1 => Just(-bound),
    ]
}

/// Moderate finite `f32` strategy avoiding overflow when multiplied/cubed.
fn mod_f32(bound: f32) -> impl Strategy<Value = f32> {
    prop_oneof![
        10 => -bound..=bound,
        1 => Just(0.0f32),
        1 => Just(-0.0f32),
        1 => Just(1.0e-4f32),
        1 => Just(-1.0e-4f32),
        1 => Just(1.0f32),
        1 => Just(-1.0f32),
    ]
}

/// Moderate finite `f64` strategy mixing uniform samples with boundary values.
fn mod_f64(bound: f64) -> impl Strategy<Value = f64> {
    prop_oneof![
        10 => -bound..=bound,
        1 => Just(0.0f64),
        1 => Just(-0.0f64),
        1 => Just(1.0e-9f64),
        1 => Just(-1.0e-9f64),
        1 => Just(1.0f64),
        1 => Just(-1.0f64),
    ]
}

fn non_finite_f32() -> impl Strategy<Value = f32> {
    prop_oneof![
        Just(f32::NAN),
        Just(f32::INFINITY),
        Just(f32::NEG_INFINITY),
    ]
}

fn non_finite_f64() -> impl Strategy<Value = f64> {
    prop_oneof![
        Just(f64::NAN),
        Just(f64::INFINITY),
        Just(f64::NEG_INFINITY),
    ]
}

/// Deterministic splitmix64 PRNG for compact, shrinkable tensor generation.
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn fill_tensor_f32(seed: u64, scale: f32, len: usize) -> Vec<f32> {
    let mut st = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        let bits = splitmix64(&mut st);
        // Map top 24 bits to [-1.0, 1.0]
        let unit = ((bits >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0;
        out.push(unit * scale);
    }
    out
}

fn dot_f64(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x as f64) * (y as f64))
        .sum()
}

fn norm_sq_f64(v: &[f32]) -> f64 {
    dot_f64(v, v)
}

fn norm_f64(v: &[f32]) -> f64 {
    norm_sq_f64(v).sqrt()
}

/// Exact 3D Euler rotation matrix `R = Rz(psi) * Ry(theta) * Rx(phi)` in `SO(3)`.
fn so3_from_euler_f64(phi: f64, theta: f64, psi: f64) -> [f64; 9] {
    let (sp, cp) = phi.sin_cos();
    let (st, ct) = theta.sin_cos();
    let (ss, cs) = psi.sin_cos();
    [
        cs * ct,
        cs * st * sp - ss * cp,
        cs * st * cp + ss * sp,
        ss * ct,
        ss * st * sp + cs * cp,
        ss * st * cp - cs * sp,
        -st,
        ct * sp,
        ct * cp,
    ]
}

/// Exact `dipRotation3(theta)` matching `formalization/TriadCore.lean` line 465.
fn dip_rotation3_f64(theta: f64) -> [f64; 9] {
    let (s, c) = theta.sin_cos();
    [c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c]
}

/// Exact closed-form `kelvinMandelDipRotor(theta)` matching `TriadCore.lean` line 499.
fn expected_kelvin_mandel_dip_rotor_f64(theta: f64) -> [f64; 36] {
    let (s, c) = theta.sin_cos();
    let s2 = core::f64::consts::SQRT_2;
    let mut m = [0.0f64; 36];
    m[0] = c * c;
    m[2] = s * s;
    m[4] = s2 * c * s;
    m[7] = 1.0;
    m[12] = s * s;
    m[14] = c * c;
    m[16] = -s2 * c * s;
    m[21] = c;
    m[23] = -s;
    m[24] = -s2 * c * s;
    m[26] = s2 * c * s;
    m[28] = c * c - s * s;
    m[33] = s;
    m[35] = c;
    m
}

/// Builds a symmetric positive-definite 6x6 stiffness matrix `C = A^T A + mu_min * I_6`
/// directly from a seed so coercivity `eps^T C eps >= mu_min ||eps||^2` holds exactly.
fn make_spd_stiffness6_f64(seed: u64, scale: f64, mu_min: f64) -> [f64; 36] {
    let mut st = seed;
    let mut a = [0.0f64; 36];
    for val in &mut a {
        let bits = splitmix64(&mut st);
        let unit = ((bits >> 11) as f64 / ((1u64 << 53) as f64)) * 2.0 - 1.0;
        *val = unit * scale;
    }
    let mut c = [0.0f64; 36];
    for i in 0..6 {
        for j in 0..6 {
            let mut acc = 0.0;
            for k in 0..6 {
                acc += a[k * 6 + i] * a[k * 6 + j];
            }
            if i == j {
                acc += mu_min;
            }
            c[i * 6 + j] = acc;
        }
    }
    c
}

fn elastic_energy6_f64(c: &[f64; 36], eps: &[f64; 6]) -> f64 {
    let mut acc = 0.0;
    for i in 0..6 {
        for j in 0..6 {
            acc += eps[i] * c[i * 6 + j] * eps[j];
        }
    }
    acc
}

fn mat_transpose_vec6_f64(m: &[f64; 36], eps: &[f64; 6]) -> [f64; 6] {
    let mut out = [0.0f64; 6];
    for i in 0..6 {
        let mut acc = 0.0;
        for j in 0..6 {
            acc += m[j * 6 + i] * eps[j];
        }
        out[i] = acc;
    }
    out
}

fn make_morse_state(variance: f32, chi2_threshold: f32) -> TriadMorseState {
    TriadMorseState {
        v_curr: 0.0,
        v_prev1: 0.0,
        v_prev2: 0.0,
        pending_v: 0.0,
        variance,
        chi2_threshold,
        tau_ref_ns: 1_000_000_000,
        pending_dt_ns: 0,
        pending_nis: 0.0,
        gate_status: 0,
        total_glints: 0,
        total_steps: 0,
        initialized: 0,
        _pad: [0; 4],
    }
}

fn make_node(id: u32, is_fixed: u32) -> TriadContactNode {
    TriadContactNode {
        id,
        color: 0,
        x: 0.0,
        y: 0.0,
        theta: 0.0,
        vx: 0.0,
        vy: 0.0,
        omega: 0.0,
        mass: 1.0,
        radius: 1.0,
        is_fixed,
        container_id: -1,
    }
}

fn make_edge(u: u32, v: u32, nx: f32, ny: f32, edge_type: u32) -> TriadContactEdge {
    TriadContactEdge {
        u,
        v,
        normal_x: nx,
        normal_y: ny,
        contact_distance: 0.0,
        is_active: 1,
        edge_type,
        _pad: 0,
    }
}

/// Allocates and initializes a 64-byte aligned `TriadUniversalArena` on the heap
/// without creating an 894 KB stack temporary (safe on Windows 1 MB stack & Miri).
fn alloc_arena_boxed() -> Box<TriadUniversalArena> {
    let layout = std::alloc::Layout::new::<TriadUniversalArena>();
    // SAFETY: `TriadUniversalArena` has non-zero size (894,912 B) and 64-byte alignment;
    // `triad_arena_init` initializes all fields in place before constructing `Box`.
    unsafe {
        let raw = std::alloc::alloc_zeroed(layout) as *mut TriadUniversalArena;
        assert!(!raw.is_null(), "arena heap allocation failed");
        triad_arena_init(raw);
        Box::from_raw(raw)
    }
}

// ============================================================================
// Theorems 2.1 – 2.3: Skew-Symmetric Bilinear Triad Operator B_W(u, v)
// ============================================================================

proptest! {
    #![proptest_config(pbt_config(128, 3))]

    /// **Theorem 2.1 (`skew_triad_swap_neg`, `skew_triad_self_zero`)**:
    /// Directed interaction `S(W, i, c2, c1) = -S(W, i, c1, c2)`, vanishing self-interaction
    /// `S(W, i, c, c) = 0`, and antisymmetry under index transposition of `W`.
    #[test]
    fn thm_2_1_skew_triad_antisymmetry_and_self_zero(
        dim in 2usize..=8usize,
        i0_raw in 0usize..8usize,
        c1_raw in 0usize..8usize,
        c2_raw in 0usize..8usize,
        seed in any::<u64>(),
        scale in 0.1f32..5.0f32,
    ) {
        let i0 = i0_raw % dim;
        let c1 = c1_raw % dim;
        let c2 = (c2_raw % (dim - 1) + c1 + 1) % dim; // strictly distinct from c1
        let w = fill_tensor_f32(seed, scale, dim * dim * dim);

        let mut u = vec![0.0f32; dim];
        u[i0] = 1.0;

        let mut e_c1 = vec![0.0f32; dim];
        e_c1[c1] = 1.0;
        let mut e_c2 = vec![0.0f32; dim];
        e_c2[c2] = 1.0;

        let mut b_1 = vec![0.0f32; dim];
        let mut b_2 = vec![0.0f32; dim];
        unsafe {
            eval_skew_triad_operator(u.as_ptr(), e_c1.as_ptr(), w.as_ptr(), dim, b_1.as_mut_ptr());
            eval_skew_triad_operator(u.as_ptr(), e_c2.as_ptr(), w.as_ptr(), dim, b_2.as_mut_ptr());
        }

        // Self-interaction vanishes identically: B_W(e_i0, e_c1)[c1] == 0
        prop_assert!(
            b_1[c1].abs() <= 1e-6 * scale.max(1.0),
            "self-zero violated: b_1[{}] = {}", c1, b_1[c1]
        );
        prop_assert!(
            b_2[c2].abs() <= 1e-6 * scale.max(1.0),
            "self-zero violated: b_2[{}] = {}", c2, b_2[c2]
        );

        // Directed swap negation: S(W, i0, c2, c1) == -S(W, i0, c1, c2)
        let s_12 = w[i0 * dim * dim + c1 * dim + c2] - w[i0 * dim * dim + c2 * dim + c1];
        prop_assert!(
            (b_1[c2] - s_12).abs() <= 1e-5 * scale.max(1.0),
            "basis eval mismatch: got {} expected {}", b_1[c2], s_12
        );
        prop_assert!(
            (b_2[c1] + b_1[c2]).abs() <= 1e-5 * scale.max(1.0),
            "antisymmetry violated: b_2[c1]={} vs -b_1[c2]={}", b_2[c1], -b_1[c2]
        );

        // Transposing modes (j, k) of W negates B_W(u, v) for arbitrary vectors
        let mut w_swap = vec![0.0f32; dim * dim * dim];
        for i in 0..dim {
            for j in 0..dim {
                for k in 0..dim {
                    w_swap[i * dim * dim + j * dim + k] = w[i * dim * dim + k * dim + j];
                }
            }
        }
        let u_gen = fill_tensor_f32(seed ^ 0xA5A5, 2.0, dim);
        let v_gen = fill_tensor_f32(seed ^ 0x5A5A, 2.0, dim);
        let mut b_orig = vec![0.0f32; dim];
        let mut b_swapped = vec![0.0f32; dim];
        unsafe {
            eval_skew_triad_operator(u_gen.as_ptr(), v_gen.as_ptr(), w.as_ptr(), dim, b_orig.as_mut_ptr());
            eval_skew_triad_operator(u_gen.as_ptr(), v_gen.as_ptr(), w_swap.as_ptr(), dim, b_swapped.as_mut_ptr());
        }
        let mag = norm_f64(&b_orig).max(1.0);
        for k in 0..dim {
            prop_assert!(
                ((b_orig[k] + b_swapped[k]) as f64).abs() <= 1e-4 * mag,
                "W-swap negation failed at k={}: {} + {} != 0", k, b_orig[k], b_swapped[k]
            );
        }
    }

    /// **Theorem 2.2 (`occlusion_triad_breaks_symmetric_tie`)**:
    /// Under symmetric readout tie `l_sym(c1) == l_sym(c2)`, `u = beta * e_{i0}`,
    /// `v = alpha * (e_{c1} + e_{c2})`, the triad shift produces the exact antisymmetric margin
    /// `post(c1) - post(c2) = 2 * beta * alpha * (W(i0, c2, c1) - W(i0, c1, c2))`
    /// and strictly breaks the tie whenever `W(i0, c2, c1) > W(i0, c1, c2)`.
    #[test]
    fn thm_2_2_occlusion_triad_breaks_symmetric_tie(
        dim in 2usize..=8usize,
        i0_raw in 0usize..8usize,
        c1_raw in 0usize..8usize,
        c2_raw in 0usize..8usize,
        alpha in 0.1f32..5.0f32,
        beta in 0.1f32..5.0f32,
        l_tie in -10.0f32..10.0f32,
        w_12 in -4.0f32..4.0f32,
        w_gap in 0.05f32..4.0f32,
        seed in any::<u64>(),
    ) {
        let i0 = i0_raw % dim;
        let c1 = c1_raw % dim;
        let c2 = (c2_raw % (dim - 1) + c1 + 1) % dim;

        let mut w = fill_tensor_f32(seed, 2.0, dim * dim * dim);
        let w_21 = w_12 + w_gap; // Strictly W(i0, c2, c1) > W(i0, c1, c2)
        w[i0 * dim * dim + c1 * dim + c2] = w_12;
        w[i0 * dim * dim + c2 * dim + c1] = w_21;

        let mut u = vec![0.0f32; dim];
        u[i0] = beta;
        let mut v = vec![0.0f32; dim];
        v[c1] = alpha;
        v[c2] = alpha;

        let mut b_uv = vec![0.0f32; dim];
        unsafe {
            eval_skew_triad_operator(u.as_ptr(), v.as_ptr(), w.as_ptr(), dim, b_uv.as_mut_ptr());
        }

        let post_c1 = l_tie + b_uv[c1];
        let post_c2 = l_tie + b_uv[c2];
        let expected_margin = 2.0f64 * (beta as f64) * (alpha as f64) * ((w_21 as f64) - (w_12 as f64));
        let actual_margin = (post_c1 as f64) - (post_c2 as f64);
        let tol = 1e-4 * (expected_margin.abs() + (l_tie.abs() as f64) + 1.0);

        prop_assert!(
            (actual_margin - expected_margin).abs() <= tol,
            "margin mismatch: actual={} expected={}", actual_margin, expected_margin
        );
        prop_assert!(post_c1 > post_c2, "tie not broken: post_c1={} <= post_c2={}", post_c1, post_c2);

        // Full retracted step with small positive gamma also strictly breaks the tie on v_out
        let mut v_out = vec![0.0f32; dim];
        let rc = unsafe {
            skew_triad_step_f32(u.as_ptr(), v.as_ptr(), w.as_ptr(), dim as i32, 0.01, v_out.as_mut_ptr())
        };
        prop_assert_eq!(rc, 0);
        prop_assert!(
            v_out[c1] > v_out[c2],
            "retracted step did not break tie: v_out[c1]={} <= v_out[c2]={}", v_out[c1], v_out[c2]
        );
    }

    /// **Theorem 2.3 (`triad_readout_energy_conservation`, `triad_tangent_step_pythagorean`)**:
    /// Pointwise orthogonality `<v, B_W(u, v)> == 0`, Pythagorean Euler step energy
    /// `||v + gamma B_W(u, v)||^2 == ||v||^2 + gamma^2 ||B_W(u, v)||^2`, exact spherical
    /// retraction invariance, in-place aliasing safety, and `so_skew_tiebreaker_f32` parity.
    #[test]
    fn thm_2_3_tangent_orthogonality_and_pythagorean_step(
        dim in 1usize..=12usize,
        use_tensor in any::<bool>(),
        gamma in mod_f32(1.5),
        seed in any::<u64>(),
        u_vals in prop::collection::vec(mod_f32(5.0), 12),
        v_vals in prop::collection::vec(adv_f32(5.0), 12),
    ) {
        let u = &u_vals[..dim];
        let v = &v_vals[..dim];
        let w = if use_tensor {
            Some(fill_tensor_f32(seed, 1.0, dim * dim * dim))
        } else {
            None
        };
        let w_ptr = w.as_ref().map_or(core::ptr::null(), |buf| buf.as_ptr());

        let mut b_uv = vec![0.0f32; dim];
        unsafe {
            eval_skew_triad_operator(u.as_ptr(), v.as_ptr(), w_ptr, dim, b_uv.as_mut_ptr());
        }

        // All outputs must be finite
        for &bk in &b_uv {
            prop_assert!(bk.is_finite(), "non-finite B_W component: {}", bk);
        }

        let v_norm_sq = norm_sq_f64(v);
        let b_norm_sq = norm_sq_f64(&b_uv);
        let inner = dot_f64(v, &b_uv);

        // Theorem 2.3a: <v, B_W(u, v)> == 0 (when v is not underflowing subnormal)
        if v_norm_sq > 1e-24 {
            let scale = (v_norm_sq * b_norm_sq).sqrt().max(1e-12);
            prop_assert!(
                inner.abs() <= 1e-4 * scale + 1e-6,
                "orthogonality violated: <v, B>={} scale={}", inner, scale
            );
        }

        // Theorem 2.3b: ||v + gamma * B_W(u, v)||^2 == ||v||^2 + gamma^2 ||B_W(u, v)||^2
        if v_norm_sq > 1e-24 {
            let g64 = gamma as f64;
            let lhs: f64 = v
                .iter()
                .zip(b_uv.iter())
                .map(|(&vk, &bk)| {
                    let s = (vk as f64) + g64 * (bk as f64);
                    s * s
                })
                .sum();
            let rhs = v_norm_sq + g64 * g64 * b_norm_sq;
            let tol = 1e-4 * rhs.max(1.0);
            prop_assert!(
                (lhs - rhs).abs() <= tol,
                "Pythagorean step energy mismatch: lhs={} rhs={}", lhs, rhs
            );
        }

        // Spherical retraction norm preservation & alias/in-place parity
        let mut v_out = vec![0.0f32; dim];
        let mut v_alias = vec![0.0f32; dim];
        let mut v_inplace = v.to_vec();
        let rc1 = unsafe {
            skew_triad_step_f32(u.as_ptr(), v.as_ptr(), w_ptr, dim as i32, gamma, v_out.as_mut_ptr())
        };
        let rc2 = unsafe {
            so_skew_tiebreaker_f32(u.as_ptr(), v.as_ptr(), w_ptr, dim as i32, gamma, v_alias.as_mut_ptr())
        };
        let v_ip_ptr = v_inplace.as_mut_ptr();
        let rc3 = unsafe {
            skew_triad_step_f32(
                u.as_ptr(),
                v_ip_ptr as *const f32,
                w_ptr,
                dim as i32,
                gamma,
                v_ip_ptr,
            )
        };
        prop_assert_eq!(rc1, 0);
        prop_assert_eq!(rc2, 0);
        prop_assert_eq!(rc3, 0);
        prop_assert_eq!(&v_out, &v_alias);
        prop_assert_eq!(&v_out, &v_inplace);

        for &val in &v_out {
            prop_assert!(val.is_finite());
        }
        if v_norm_sq == 0.0 {
            prop_assert!(v_out.iter().all(|&x| x == 0.0));
        } else if v_norm_sq > 1e-24 {
            let out_norm_sq = norm_sq_f64(&v_out);
            let rel_err = (out_norm_sq - v_norm_sq).abs() / v_norm_sq.max(1e-30);
            prop_assert!(
                rel_err <= 1e-4,
                "retracted norm drift too large: in_sq={} out_sq={} rel={}",
                v_norm_sq, out_norm_sq, rel_err
            );
        }
    }
}

// ============================================================================
// Theorems 2.4 & 2.6: Step-0 Homotopy & Multi-Step Slow-Fast Spherical Cascade
// ============================================================================

proptest! {
    #![proptest_config(pbt_config(96, 2))]

    /// **Theorem 2.4 & 2.6b (`triad_step0_baseline_homotopy`, `triad_multistep_step0_homotopy`)**:
    /// At `W = 0` (or `gamma = 0`), both the single-step triad operator and the `k`-step
    /// Slow-Fast cascade reduce identically to the unperturbed baseline state `v`.
    #[test]
    fn thm_2_4_and_2_6b_step0_baseline_homotopy(
        u_vec in prop::collection::vec(mod_f32(5.0), CASCADE_DIM),
        v_vec in prop::collection::vec(mod_f32(5.0), CASCADE_DIM),
        k_steps_raw in 1i32..=16i32,
        gamma in mod_f32(1.0),
    ) {
        let k_steps = if cfg!(miri) { ((k_steps_raw - 1) % 3) + 1 } else { k_steps_raw };
        let u: [f32; CASCADE_DIM] = u_vec.try_into().unwrap();
        let v: [f32; CASCADE_DIM] = v_vec.try_into().unwrap();
        let w_zero = vec![0.0f32; CASCADE_W_SIZE];

        // 1. Raw operator vanishes identically when W = 0
        let mut b_uv = [0.0f32; CASCADE_DIM];
        unsafe {
            eval_skew_triad_operator(u.as_ptr(), v.as_ptr(), w_zero.as_ptr(), CASCADE_DIM, b_uv.as_mut_ptr());
        }
        for &bk in &b_uv {
            prop_assert_eq!(bk, 0.0f32);
        }

        // 2. Single-step retraction with W = 0 leaves v invariant (modulo subnormal underflow)
        let mut v_step = [0.0f32; CASCADE_DIM];
        let rc = unsafe {
            skew_triad_step_f32(
                u.as_ptr(),
                v.as_ptr(),
                w_zero.as_ptr(),
                CASCADE_DIM as i32,
                gamma,
                v_step.as_mut_ptr(),
            )
        };
        prop_assert_eq!(rc, 0);

        let v_norm = norm_f64(&v);
        for k in 0..CASCADE_DIM {
            let tol = 1e-5 * v_norm.max(1.0);
            prop_assert!(
                ((v_step[k] - v[k]) as f64).abs() <= tol,
                "Step-0 skew_triad homotopy drift at k={}: {} vs {}", k, v_step[k], v[k]
            );
        }

        // 3. Multi-step cascade with W_rec = 0 reduces to baseline v_in
        let mut v_casc = [0.0f32; CASCADE_DIM];
        let mut drift = -1.0f32;
        let rc_c = unsafe {
            slow_fast_cascade_k16_f32(
                u.as_ptr(),
                v.as_ptr(),
                w_zero.as_ptr(),
                k_steps,
                gamma,
                v_casc.as_mut_ptr(),
                &mut drift,
            )
        };
        prop_assert_eq!(rc_c, 0);
        prop_assert!(drift.is_finite() && drift >= 0.0);
        for k in 0..CASCADE_DIM {
            let tol = 1e-5 * v_norm.max(1.0);
            prop_assert!(
                ((v_casc[k] - v[k]) as f64).abs() <= tol,
                "Step-0 cascade (W=0) homotopy drift at k={}: {} vs {}", k, v_casc[k], v[k]
            );
        }

        // 4. Multi-step cascade with gamma = 0 (cyclic W=NULL) also reduces to baseline v_in
        let mut v_g0 = [0.0f32; CASCADE_DIM];
        let rc_g0 = unsafe {
            slow_fast_cascade_k16_f32(
                u.as_ptr(),
                v.as_ptr(),
                core::ptr::null(),
                k_steps,
                0.0,
                v_g0.as_mut_ptr(),
                core::ptr::null_mut(),
            )
        };
        prop_assert_eq!(rc_g0, 0);
        for k in 0..CASCADE_DIM {
            let tol = 1e-5 * v_norm.max(1.0);
            prop_assert!(
                ((v_g0[k] - v[k]) as f64).abs() <= tol,
                "Step-0 cascade (gamma=0) homotopy drift at k={}: {} vs {}", k, v_g0[k], v[k]
            );
        }
    }

    /// **Theorem 2.6a (`triad_multistep_spherical_invariance`)**:
    /// Across any `k_steps in 1..=16`, `slow_fast_cascade_k16_f32` preserves spherical norm
    /// `||v_out||^2 == ||v_in||^2`, reports consistent `radial_drift_out`, supports safe
    /// in-place aliasing, and matches `spherical_cascade_integrator_f32`.
    #[test]
    fn thm_2_6a_multistep_spherical_cascade_norm_invariance(
        u_vec in prop::collection::vec(mod_f32(3.0), CASCADE_DIM),
        v_in_vec in prop::collection::vec(mod_f32(3.0), CASCADE_DIM),
        k_steps_raw in 1i32..=16i32,
        gamma in mod_f32(0.5),
        use_w in any::<bool>(),
        seed in any::<u64>(),
    ) {
        let k_steps = if cfg!(miri) { ((k_steps_raw - 1) % 3) + 1 } else { k_steps_raw };
        let u: [f32; CASCADE_DIM] = u_vec.try_into().unwrap();
        let v_in: [f32; CASCADE_DIM] = v_in_vec.try_into().unwrap();
        let w = if use_w {
            Some(fill_tensor_f32(seed, 0.25, CASCADE_W_SIZE))
        } else {
            None
        };
        let w_ptr = w.as_ref().map_or(core::ptr::null(), |buf| buf.as_ptr());

        let mut v_out = [0.0f32; CASCADE_DIM];
        let mut drift = 0.0f32;
        let rc = unsafe {
            slow_fast_cascade_k16_f32(
                u.as_ptr(),
                v_in.as_ptr(),
                w_ptr,
                k_steps,
                gamma,
                v_out.as_mut_ptr(),
                &mut drift,
            )
        };
        prop_assert_eq!(rc, 0);
        prop_assert!(drift.is_finite() && drift >= 0.0);
        for &val in &v_out {
            prop_assert!(val.is_finite());
        }

        // Alias & in-place parity
        let mut v_alias = [0.0f32; CASCADE_DIM];
        let mut drift_alias = 0.0f32;
        let rc_a = unsafe {
            spherical_cascade_integrator_f32(
                u.as_ptr(),
                v_in.as_ptr(),
                w_ptr,
                k_steps,
                gamma,
                v_alias.as_mut_ptr(),
                &mut drift_alias,
            )
        };
        prop_assert_eq!(rc_a, 0);
        prop_assert_eq!(v_out, v_alias);
        prop_assert_eq!(drift.to_bits(), drift_alias.to_bits());

        let mut v_inplace = v_in;
        let v_ip_ptr = v_inplace.as_mut_ptr();
        let rc_ip = unsafe {
            slow_fast_cascade_k16_f32(
                u.as_ptr(),
                v_ip_ptr as *const f32,
                w_ptr,
                k_steps,
                gamma,
                v_ip_ptr,
                core::ptr::null_mut(),
            )
        };
        prop_assert_eq!(rc_ip, 0);
        prop_assert_eq!(v_out, v_inplace);

        let in_sq = norm_sq_f64(&v_in);
        let out_sq = norm_sq_f64(&v_out);
        if in_sq == 0.0 {
            prop_assert!(v_out.iter().all(|&x| x == 0.0));
            prop_assert_eq!(drift, 0.0);
        } else if in_sq > 1e-24 {
            let rel_drift = (out_sq - in_sq).abs() / in_sq;
            prop_assert!(
                rel_drift <= 1e-4,
                "cascade norm drift exceeded tolerance: in_sq={} out_sq={} rel={} reported={}",
                in_sq, out_sq, rel_drift, drift
            );
        }
    }
}

// ============================================================================
// Theorem 2.5: 2D Axial RoPE Medoid Relative Invariance & Patch Attenuation
// ============================================================================

proptest! {
    #![proptest_config(pbt_config(128, 3))]

    /// **Theorem 2.5 (`rope2d_medoid_relative_invariance`, `rope2d_arithmetic_norm_lt`)**:
    /// Exercises `triad_core_rs::{fast_cos, fast_sin}` (`#![no_std]` `< 1 ULP` trig kernels)
    /// to verify 2D axial rotary relative-displacement invariance and strict patch-averaging
    /// norm attenuation across distinct grid phases.
    #[test]
    fn thm_2_5_rope2d_medoid_invariance_and_attenuation(
        y_q in -50.0f32..50.0f32,
        x_q in -50.0f32..50.0f32,
        y_star in -50.0f32..50.0f32,
        x_star in -50.0f32..50.0f32,
        qy in (mod_f32(5.0), mod_f32(5.0)),
        qx in (mod_f32(5.0), mod_f32(5.0)),
        ky in (mod_f32(5.0), mod_f32(5.0)),
        kx in (mod_f32(5.0), mod_f32(5.0)),
        phase_gap in 0.1f32..3.0f32,
    ) {
        let rot2 = |theta: f32, v: (f32, f32)| -> (f64, f64) {
            let c = fast_cos(theta) as f64;
            let s = fast_sin(theta) as f64;
            let v0 = v.0 as f64;
            let v1 = v.1 as f64;
            (c * v0 - s * v1, s * v0 + c * v1)
        };
        let inner2 = |a: (f64, f64), b: (f64, f64)| -> f64 { a.0 * b.0 + a.1 * b.1 };

        // Theorem 2.5a: <rope2d(y_q, x_q, q), rope2d(y*, x*, k)>
        //            == <q_y, R_{y* - y_q} k_y> + <q_x, R_{x* - x_q} k_x>
        let lhs = inner2(rot2(y_q, qy), rot2(y_star, ky))
            + inner2(rot2(x_q, qx), rot2(x_star, kx));
        let rhs = inner2((qy.0 as f64, qy.1 as f64), rot2(y_star - y_q, ky))
            + inner2((qx.0 as f64, qx.1 as f64), rot2(x_star - x_q, kx));
        let scale = ((qy.0 as f64).hypot(qy.1 as f64) * (ky.0 as f64).hypot(ky.1 as f64)
            + (qx.0 as f64).hypot(qx.1 as f64) * (kx.0 as f64).hypot(kx.1 as f64))
        .max(1.0);
        prop_assert!(
            (lhs - rhs).abs() <= 1e-4 * scale,
            "RoPE2D relative invariance failed: lhs={} rhs={}", lhs, rhs
        );

        // Theorem 2.5b: Arithmetic patch averaging across distinct phases strictly attenuates norm
        let k_norm_sq = (ky.0 as f64).powi(2)
            + (ky.1 as f64).powi(2)
            + (kx.0 as f64).powi(2)
            + (kx.1 as f64).powi(2);
        if k_norm_sq > 1e-4 {
            let ry1 = rot2(y_q, ky);
            let ry2 = rot2(y_q + phase_gap, ky);
            let rx1 = rot2(x_q, kx);
            let rx2 = rot2(x_q + phase_gap, kx);
            let avg_y = (0.5 * (ry1.0 + ry2.0), 0.5 * (ry1.1 + ry2.1));
            let avg_x = (0.5 * (rx1.0 + rx2.0), 0.5 * (rx1.1 + rx2.1));
            let avg_norm_sq = inner2(avg_y, avg_y) + inner2(avg_x, avg_x);
            prop_assert!(
                avg_norm_sq < k_norm_sq,
                "RoPE2D patch averaging did not strictly attenuate: avg={} >= orig={}",
                avg_norm_sq, k_norm_sq
            );
        }
    }
}

// ============================================================================
// Theorems 2.8 & 2.9: 3D Cross Product / Ideal MHD / Beltrami Collinearity
// ============================================================================

proptest! {
    #![proptest_config(pbt_config(128, 3))]

    /// **Theorems 2.8a, 2.8c & 2.9a (`cross3_eq_triadOperator`,
    /// `mhd_balance_implies_flux_confinement`, `beltrami_cross_helicity_collinear_lorentz_vanishes`)**:
    /// Passing the 3D Levi-Civita half-tensor `W_LC` to `eval_skew_triad_operator` reproduces
    /// `J x B`, enforces magnetic flux-surface confinement `<B, J x B> == 0`, and vanishes
    /// identically for collinear Beltrami fields `J = alpha * B`.
    #[test]
    fn thm_2_8_and_2_9_cross3_mhd_confinement_and_beltrami_collinearity(
        j in prop::array::uniform3(mod_f32(10.0)),
        b in prop::array::uniform3(mod_f32(10.0)),
        alpha in mod_f32(5.0),
    ) {
        // W_LC[i, j, k] = 1 for cyclic permutations (0,1,2)=5, (1,2,0)=15, (2,0,1)=19
        let mut w_lc = [0.0f32; 27];
        w_lc[5] = 1.0;
        w_lc[15] = 1.0;
        w_lc[19] = 1.0;

        let mut grad_p = [0.0f32; 3];
        unsafe {
            eval_skew_triad_operator(j.as_ptr(), b.as_ptr(), w_lc.as_ptr(), 3, grad_p.as_mut_ptr());
        }

        // Exact cross product J x B
        let cross = [
            (j[1] as f64) * (b[2] as f64) - (j[2] as f64) * (b[1] as f64),
            (j[2] as f64) * (b[0] as f64) - (j[0] as f64) * (b[2] as f64),
            (j[0] as f64) * (b[1] as f64) - (j[1] as f64) * (b[0] as f64),
        ];
        let scale = (norm_f64(&j) * norm_f64(&b)).max(1.0);
        for k in 0..3 {
            prop_assert!(
                ((grad_p[k] as f64) - cross[k]).abs() <= 1e-4 * scale,
                "cross3 mismatch at k={}: got={} expected={}", k, grad_p[k], cross[k]
            );
        }

        // Flux-surface confinement: <B, grad_p> == 0
        let flux_dot = dot_f64(&b, &grad_p);
        prop_assert!(
            flux_dot.abs() <= 1e-4 * scale * norm_f64(&b).max(1.0),
            "flux confinement violated: <B, JxB> = {}", flux_dot
        );

        // Collinear Beltrami field J = alpha * B => B_{W_LC}(alpha * B, B) == 0
        let j_beltrami = [alpha * b[0], alpha * b[1], alpha * b[2]];
        let mut lorentz = [0.0f32; 3];
        unsafe {
            eval_skew_triad_operator(
                j_beltrami.as_ptr(),
                b.as_ptr(),
                w_lc.as_ptr(),
                3,
                lorentz.as_mut_ptr(),
            );
        }
        let b_scale = (alpha.abs() as f64) * norm_sq_f64(&b) + 1.0;
        for (k, &lk) in lorentz.iter().enumerate() {
            prop_assert!(
                (lk as f64).abs() <= 1e-4 * b_scale,
                "collinear Beltrami Lorentz did not vanish at k={}: {}", k, lk
            );
        }
    }
}

// ============================================================================
// Theorem 2.7: Discrete Morse Shielding, MAD Floor & SO(6) Kelvin-Mandel Rotor
// ============================================================================

proptest! {
    #![proptest_config(pbt_config(128, 2))]

    /// **Theorem 2.7d–f (`morseImpulse_iff_strict_extremum`, `morse_rejects_monotone_ramp`,
    /// `morse_shields_impulse_spike`)**:
    /// Tests 1D `TriadMorseState` 1-sample deferral state machine:
    /// - Isolated 1-sample spike: `0 -> 1 (PENDING_IMPULSE) -> 3 (GLINT_REJECTED)`
    /// - Monotone ramp, exact step plateau (`v_tp1 == v_t`, `I_morse == 0`), and damped step
    ///   plateau (`I_morse > 0`, `same_dir`, `step_diff < return_diff`):
    ///   `0 -> 1 (PENDING_IMPULSE) -> 2 (STEP_MANEUVER)`
    /// - Exact affine shift & positive scale invariance `(v, sigma) -> (a*v + b, a*sigma)`
    #[test]
    fn thm_2_7_morse_1d_spike_recovery_ramp_rejection_and_affine_invariance(
        v_bg in -50.0f32..50.0f32,
        sigma in 0.05f32..5.0f32,
        spike_mult in 12.0f32..40.0f32,
        spike_sign in prop_oneof![Just(1.0f32), Just(-1.0f32)],
        ramp_extra_mult in 0.0f32..20.0f32,
        damped_frac in 0.05f32..0.4f32,
        aff_scale in 0.1f32..20.0f32,
        aff_shift in -100.0f32..100.0f32,
        dt_ns in 1_000_000u64..500_000_000u64,
    ) {
        let delta = spike_sign * spike_mult * sigma;
        let variance = sigma * sigma;

        // --- Case A: Isolated 1-sample spike (glint) ---
        // Theorem 2.7f check: I_morse = delta^2 > 0, laplacian3pt == delta
        let v_tm1 = v_bg;
        let v_t = v_bg + delta;
        let v_tp1 = v_bg;
        let d_minus = (v_t - v_tm1) as f64;
        let d_plus = (v_t - v_tp1) as f64;
        let lap = 0.5 * (d_minus + d_plus);
        prop_assert!(d_minus * d_plus > 0.0);
        prop_assert!((lap - (delta as f64)).abs() <= 1e-4 * (delta.abs() as f64 + 1.0));

        let mut g_spike = make_morse_state(variance, 10.828);
        let s0 = unsafe { morse_gate_step_1d_f32(&mut g_spike, v_tm1, dt_ns) };
        let s1 = unsafe { morse_gate_step_1d_f32(&mut g_spike, v_t, dt_ns) };
        let s2 = unsafe { morse_gate_step_1d_f32(&mut g_spike, v_tp1, dt_ns) };
        prop_assert_eq!(s0, 0); // NOMINAL (init)
        prop_assert_eq!(s1, 1); // PENDING_IMPULSE
        prop_assert_eq!(s2, 3); // GLINT_REJECTED
        prop_assert_eq!(g_spike.total_glints, 1);
        prop_assert_eq!(g_spike.total_steps, 0);
        prop_assert_eq!(g_spike.v_curr, v_tp1);

        // --- Case B1: Monotone ramp in impulse direction ---
        // Theorem 2.7e check: I_morse <= 0 -> rejected as glint, accepted as STEP_MANEUVER (2)
        let v_ramp = v_t + spike_sign * ramp_extra_mult * sigma;
        let r_minus = (v_t - v_tm1) as f64;
        let r_plus = (v_t - v_ramp) as f64;
        prop_assert!(r_minus * r_plus <= 1e-5 * (delta.abs() as f64).powi(2));

        let mut g_step = make_morse_state(variance, 10.828);
        let r0 = unsafe { morse_gate_step_1d_f32(&mut g_step, v_tm1, dt_ns) };
        let r1 = unsafe { morse_gate_step_1d_f32(&mut g_step, v_t, dt_ns) };
        let r2 = unsafe { morse_gate_step_1d_f32(&mut g_step, v_ramp, dt_ns) };
        prop_assert_eq!(r0, 0);
        prop_assert_eq!(r1, 1);
        prop_assert_eq!(r2, 2); // STEP_MANEUVER
        prop_assert_eq!(g_step.total_steps, 1);
        prop_assert_eq!(g_step.total_glints, 0);
        prop_assert_eq!(g_step.v_curr, v_ramp);

        // --- Case B2: Exact flat step plateau (v_tp1 == v_t, I_morse == 0.0) ---
        // Theorem 2.7e: single-sided flat step has I_morse == 0 -> STEP_MANEUVER (2), never GLINT (3)
        let mut g_plat = make_morse_state(variance, 10.828);
        let p0 = unsafe { morse_gate_step_1d_f32(&mut g_plat, v_tm1, dt_ns) };
        let p1 = unsafe { morse_gate_step_1d_f32(&mut g_plat, v_t, dt_ns) };
        let p2 = unsafe { morse_gate_step_1d_f32(&mut g_plat, v_t, dt_ns) };
        prop_assert_eq!(p0, 0);
        prop_assert_eq!(p1, 1);
        prop_assert_eq!(p2, 2); // STEP_MANEUVER
        prop_assert_eq!(g_plat.total_steps, 1);
        prop_assert_eq!(g_plat.total_glints, 0);
        prop_assert_eq!(g_plat.v_curr, v_t);

        // --- Case B3: Damped step plateau (v_tp1 = v_t - damped_frac * delta) ---
        // Here I_morse > 0, same_dir == true, and step_diff < return_diff: must stay STEP_MANEUVER (2)
        let v_damped = v_t - damped_frac * delta;
        let mut g_damp = make_morse_state(variance, 10.828);
        let d0 = unsafe { morse_gate_step_1d_f32(&mut g_damp, v_tm1, dt_ns) };
        let d1 = unsafe { morse_gate_step_1d_f32(&mut g_damp, v_t, dt_ns) };
        let d2 = unsafe { morse_gate_step_1d_f32(&mut g_damp, v_damped, dt_ns) };
        prop_assert_eq!(d0, 0);
        prop_assert_eq!(d1, 1);
        prop_assert_eq!(d2, 2); // STEP_MANEUVER
        prop_assert_eq!(g_damp.total_steps, 1);
        prop_assert_eq!(g_damp.total_glints, 0);
        prop_assert_eq!(g_damp.v_curr, v_damped);

        // --- Case C: Affine scale & shift invariance ---
        let mut g_aff_spike = make_morse_state(variance * aff_scale * aff_scale, 10.828);
        let a0 = unsafe { morse_gate_step_1d_f32(&mut g_aff_spike, aff_scale * v_tm1 + aff_shift, dt_ns) };
        let a1 = unsafe { morse_gate_step_1d_f32(&mut g_aff_spike, aff_scale * v_t + aff_shift, dt_ns) };
        let a2 = unsafe { morse_gate_step_1d_f32(&mut g_aff_spike, aff_scale * v_tp1 + aff_shift, dt_ns) };
        prop_assert_eq!((a0, a1, a2), (s0, s1, s2));

        let mut g_aff_step = make_morse_state(variance * aff_scale * aff_scale, 10.828);
        let b0 = unsafe { morse_gate_step_1d_f32(&mut g_aff_step, aff_scale * v_tm1 + aff_shift, dt_ns) };
        let b1 = unsafe { morse_gate_step_1d_f32(&mut g_aff_step, aff_scale * v_t + aff_shift, dt_ns) };
        let b2 = unsafe { morse_gate_step_1d_f32(&mut g_aff_step, aff_scale * v_ramp + aff_shift, dt_ns) };
        prop_assert_eq!((b0, b1, b2), (r0, r1, r2));

        let mut g_aff_damp = make_morse_state(variance * aff_scale * aff_scale, 10.828);
        let c0 = unsafe { morse_gate_step_1d_f32(&mut g_aff_damp, aff_scale * v_tm1 + aff_shift, dt_ns) };
        let c1 = unsafe { morse_gate_step_1d_f32(&mut g_aff_damp, aff_scale * v_t + aff_shift, dt_ns) };
        let c2 = unsafe { morse_gate_step_1d_f32(&mut g_aff_damp, aff_scale * v_damped + aff_shift, dt_ns) };
        prop_assert_eq!((c0, c1, c2), (d0, d1, d2));
    }

    /// **Theorem 2.7 (MAD floor affine covariance & 2D Beltrami-Morse gate invariants)**:
    /// - `MAD_floor(a * x + b) == a * MAD_floor(x) + b` for `a > 0`
    /// - Full `clock_mask` zeros MAD floor; non-finite entries are safely sanitized
    /// - 2D `beltrami_morse_gate_f32`: glare washout suppression, isolated impulse recovery,
    ///   zero-innovation `prev_frame` suppression, and streaming (`salience_out == NULL`) parity.
    #[test]
    fn thm_2_7_mad_floor_affine_invariance_and_2d_beltrami_morse(
        seed in any::<u64>(),
        len_raw in 16usize..=300usize,
        scale in 0.1f32..25.0f32,
        shift in -50.0f32..50.0f32,
        bg in 0.05f32..0.4f32,
        spike_amp in 0.35f32..0.42f32,
    ) {
        let len = if cfg!(miri) { 16 + (len_raw % 24) } else { len_raw };
        // 1. MAD floor affine covariance: floor(a*x + b) == a * floor(x) + b
        let base = fill_tensor_f32(seed, 10.0, len);
        let transformed: Vec<f32> = base.iter().map(|&x| scale * x + shift).collect();

        let f_base = unsafe { compute_spatial_mad_floor_256_c(base.as_ptr(), core::ptr::null(), len) };
        let f_trans = unsafe { compute_spatial_mad_floor_256_c(transformed.as_ptr(), core::ptr::null(), len) };
        let expected = (scale as f64) * (f_base as f64) + (shift as f64);
        let tol = 1e-3 * (expected.abs() + (scale as f64) * 10.0 + (shift.abs() as f64) + 1.0);
        prop_assert!(f_base.is_finite() && f_trans.is_finite());
        prop_assert!(
            ((f_trans as f64) - expected).abs() <= tol,
            "MAD affine invariance failed: got={} expected={} (base={}, a={}, b={})",
            f_trans, expected, f_base, scale, shift
        );

        // Full clock mask forces floor == 0.0
        let all_masked = vec![1u8; len];
        let f_masked = unsafe { compute_spatial_mad_floor_256_c(base.as_ptr(), all_masked.as_ptr(), len) };
        prop_assert_eq!(f_masked, 0.0);

        // Non-finite elements in salience are sanitized to finite floor
        let mut with_nan = base.clone();
        with_nan[0] = f32::NAN;
        with_nan[len - 1] = f32::INFINITY;
        let f_nan = unsafe { compute_spatial_mad_floor_256_c(with_nan.as_ptr(), core::ptr::null(), len) };
        prop_assert!(f_nan.is_finite());

        // 2. 2D Beltrami-Morse gate on 16x16 frame (8x8 under Miri for fast execution)
        let w = if cfg!(miri) { 8usize } else { 16usize };
        let h = w;
        let total = w * h;

        // 2a. Glare washout: uniform bright frame > 0.85 has zero salience & zero spikes
        let glare_frame = vec![0.95f32; total];
        let mut sal_glare = vec![-1.0f32; total];
        let mut mask_glare = vec![255u8; total];
        let mut floor_glare = -1.0f32;
        let rc_g = unsafe {
            beltrami_morse_gate_f32(
                glare_frame.as_ptr(),
                core::ptr::null(),
                core::ptr::null(),
                w as u32,
                h as u32,
                sal_glare.as_mut_ptr(),
                mask_glare.as_mut_ptr(),
                &mut floor_glare,
            )
        };
        prop_assert_eq!(rc_g, 0);
        prop_assert!(sal_glare.iter().all(|&s| s == 0.0));
        prop_assert!(mask_glare.iter().all(|&m| m == 0));
        prop_assert_eq!(floor_glare, 0.0);

        // 2b. Isolated impulse on flat background triggers spikes around impulse,
        //     matches streaming path (salience_out == NULL), and is suppressed if static vs prev_frame
        let mut frame = vec![bg; total];
        frame[(h / 2) * w + (w / 2)] = bg + spike_amp; // stays <= 0.82 < sat_thresh(0.85)
        let prev_bg = vec![bg; total];

        let mut sal_buf = vec![0.0f32; total];
        let mut mask_buf = vec![0u8; total];
        let mut floor_buf = 0.0f32;
        let rc_buf = unsafe {
            beltrami_morse_gate_f32(
                frame.as_ptr(),
                prev_bg.as_ptr(),
                core::ptr::null(),
                w as u32,
                h as u32,
                sal_buf.as_mut_ptr(),
                mask_buf.as_mut_ptr(),
                &mut floor_buf,
            )
        };
        prop_assert_eq!(rc_buf, 0);

        // Streaming zero-alloc path (`salience_out == NULL`) via alias `morse_innovation_gate_f32`
        let mut mask_stream = vec![0u8; total];
        let mut floor_stream = 0.0f32;
        let rc_str = unsafe {
            morse_innovation_gate_f32(
                frame.as_ptr(),
                prev_bg.as_ptr(),
                core::ptr::null(),
                w as u32,
                h as u32,
                core::ptr::null_mut(),
                mask_stream.as_mut_ptr(),
                &mut floor_stream,
            )
        };
        prop_assert_eq!(rc_str, 0);
        prop_assert_eq!(mask_buf, mask_stream);
        prop_assert!((floor_buf - floor_stream).abs() <= 1e-6);

        // Identical prev_frame suppresses all static zero-innovation spikes
        let mut mask_static = vec![255u8; total];
        let rc_st = unsafe {
            beltrami_morse_gate_f32(
                frame.as_ptr(),
                frame.as_ptr(),
                core::ptr::null(),
                w as u32,
                h as u32,
                sal_buf.as_mut_ptr(),
                mask_static.as_mut_ptr(),
                core::ptr::null_mut(),
            )
        };
        prop_assert_eq!(rc_st, 0);
        prop_assert!(mask_static.iter().all(|&m| m == 0));
    }

    /// **Theorem 2.7₀, 2.7a, 2.7b, 2.7c (`kelvinMandelLift6_dipRotation3`,
    /// `elasticEnergy6_rotateStiffness6`, `so6_stiffness_preserves_pos_def`,
    /// `so6_stiffness_trace_conservation`)**:
    /// Verifies dip-rotation closed form, `SO(6)` row/column orthonormality, exact elastic
    /// energy identity, SPD coercivity preservation, trace conservation in `f64` & `f32`,
    /// in-place aliasing safety, and domain-native alias parity.
    #[test]
    fn thm_2_7_so6_kelvin_mandel_orthogonality_trace_and_energy(
        phi in -core::f64::consts::PI..=core::f64::consts::PI,
        theta in -core::f64::consts::PI..=core::f64::consts::PI,
        psi in -core::f64::consts::PI..=core::f64::consts::PI,
        eps_vec in prop::collection::vec(mod_f64(5.0), 6),
        mu_min in 0.1f64..3.0f64,
        seed in any::<u64>(),
    ) {
        let eps: [f64; 6] = eps_vec.try_into().unwrap();
        // Theorem 2.7_0: Kelvin-Mandel lift of dipRotation3(theta) matches closed-form Lean matrix
        let r_dip = dip_rotation3_f64(theta);
        let mut m_dip = [0.0f64; 36];
        build_kelvin_mandel_so6_rotor_matrix_f64(&r_dip, &mut m_dip);
        let m_expected = expected_kelvin_mandel_dip_rotor_f64(theta);
        for i in 0..36 {
            prop_assert!(
                (m_dip[i] - m_expected[i]).abs() <= 1e-14,
                "dip lift mismatch at {}: got={} expected={}", i, m_dip[i], m_expected[i]
            );
        }

        // General SO(3) -> SO(6) lift & stiffness conjugation
        let r_so3 = so3_from_euler_f64(phi, theta, psi);
        let c_base = make_spd_stiffness6_f64(seed, 1.5, mu_min);

        let mut m6 = [0.0f64; 36];
        let mut c_rot = [0.0f64; 36];
        let mut tr_res = -1.0f64;
        let rc = unsafe {
            kelvin_mandel_so6_rotor_f64(
                r_so3.as_ptr(),
                c_base.as_ptr(),
                m6.as_mut_ptr(),
                c_rot.as_mut_ptr(),
                &mut tr_res,
            )
        };
        prop_assert_eq!(rc, 0);

        // SO(6) row and column orthonormality: M * M^T == I_6 and M^T * M == I_6
        for i in 0..6 {
            for j in 0..6 {
                let mut row_dot = 0.0;
                let mut col_dot = 0.0;
                for k in 0..6 {
                    row_dot += m6[i * 6 + k] * m6[j * 6 + k];
                    col_dot += m6[k * 6 + i] * m6[k * 6 + j];
                }
                let target = if i == j { 1.0 } else { 0.0 };
                prop_assert!(
                    (row_dot - target).abs() <= 1e-12,
                    "M row orthogonality failed at ({}, {}): {}", i, j, row_dot
                );
                prop_assert!(
                    (col_dot - target).abs() <= 1e-12,
                    "M col orthogonality failed at ({}, {}): {}", i, j, col_dot
                );
            }
        }

        // Theorem 2.7a: elasticEnergy6(M C M^T, eps) == elasticEnergy6(C, M^T eps)
        let e_rot = elastic_energy6_f64(&c_rot, &eps);
        let mt_eps = mat_transpose_vec6_f64(&m6, &eps);
        let e_base_pullback = elastic_energy6_f64(&c_base, &mt_eps);
        let e_scale = e_rot.abs().max(e_base_pullback.abs()).max(1.0);
        prop_assert!(
            (e_rot - e_base_pullback).abs() <= 1e-11 * e_scale,
            "elastic energy identity failed: rot={} pullback={}", e_rot, e_base_pullback
        );

        // Theorem 2.7b: SPD coercivity lower bound preserved
        let eps_norm_sq: f64 = eps.iter().map(|x| x * x).sum();
        prop_assert!(
            e_rot + 1e-11 * e_scale >= mu_min * eps_norm_sq,
            "coercivity violated: e_rot={} < mu_min*||eps||^2={}", e_rot, mu_min * eps_norm_sq
        );
        if eps_norm_sq > 1e-12 {
            prop_assert!(e_rot > 0.0, "SPD positive definiteness violated: e_rot={}", e_rot);
        }

        // Theorem 2.7c: Trace conservation |Tr(C_rot) - Tr(C_base)| ~ 0 in f64
        let tr_base: f64 = (0..6).map(|i| c_base[i * 6 + i]).sum();
        let tr_rot: f64 = (0..6).map(|i| c_rot[i * 6 + i]).sum();
        let tr_tol = 1e-11 * (tr_base.abs() + 1.0);
        prop_assert!(
            tr_res <= tr_tol && (tr_rot - tr_base).abs() <= tr_tol,
            "f64 trace drift: tr_res={} tr_base={} tr_rot={}", tr_res, tr_base, tr_rot
        );

        // Direct rotate_stiffness_so6_f64 + in-place aliasing + anisotropic alias parity
        let mut c_rot_direct = c_base;
        let c_dir_ptr = c_rot_direct.as_mut_ptr();
        let mut tr_direct = 0.0f64;
        let rc_d = unsafe {
            rotate_stiffness_so6_f64(
                m6.as_ptr(),
                c_dir_ptr as *const f64,
                c_dir_ptr,
                &mut tr_direct,
            )
        };
        prop_assert_eq!(rc_d, 0);
        prop_assert_eq!(c_rot, c_rot_direct);
        prop_assert_eq!(tr_res.to_bits(), tr_direct.to_bits());

        let mut m6_alias = [0.0f64; 36];
        let mut c_alias = [0.0f64; 36];
        let rc_a64 = unsafe {
            anisotropic_stiffness_rotor_f64(
                r_so3.as_ptr(),
                c_base.as_ptr(),
                m6_alias.as_mut_ptr(),
                c_alias.as_mut_ptr(),
                core::ptr::null_mut(),
            )
        };
        prop_assert_eq!(rc_a64, 0);
        prop_assert_eq!(m6, m6_alias);
        prop_assert_eq!(c_rot, c_alias);

        // f32 variant trace conservation & build_kelvin_mandel_so6_rotor_matrix_f32 parity
        let r3_f32: [f32; 9] = core::array::from_fn(|i| r_so3[i] as f32);
        let c_f32: [f32; 36] = core::array::from_fn(|i| c_base[i] as f32);
        let mut m6_f32 = [0.0f32; 36];
        let mut m6_f32_direct = [0.0f32; 36];
        let mut c_rot_f32 = [0.0f32; 36];
        let mut c_rot_f32_alias = [0.0f32; 36];
        let mut tr_f32 = -1.0f32;
        build_kelvin_mandel_so6_rotor_matrix_f32(&r3_f32, &mut m6_f32_direct);
        let rc_32 = unsafe {
            kelvin_mandel_so6_rotor_f32(
                r3_f32.as_ptr(),
                c_f32.as_ptr(),
                m6_f32.as_mut_ptr(),
                c_rot_f32.as_mut_ptr(),
                &mut tr_f32,
            )
        };
        let rc_32a = unsafe {
            anisotropic_stiffness_rotor_f32(
                r3_f32.as_ptr(),
                c_f32.as_ptr(),
                core::ptr::null_mut(),
                c_rot_f32_alias.as_mut_ptr(),
                core::ptr::null_mut(),
            )
        };
        prop_assert_eq!(rc_32, 0);
        prop_assert_eq!(rc_32a, 0);
        prop_assert_eq!(m6_f32, m6_f32_direct);
        prop_assert_eq!(c_rot_f32, c_rot_f32_alias);
        prop_assert!(
            (tr_f32 as f64) <= 1e-4 * (tr_base.abs() + 1.0),
            "f32 trace drift too large: {}", tr_f32
        );
    }
}

// ============================================================================
// Theorem 2.10a: Online Rank-2 so(16) Cayley Rotor Orthogonality
// ============================================================================

proptest! {
    #![proptest_config(pbt_config(128, 3))]

    /// **Theorem 2.10a (`cayley_rank2_orthogonality`)**:
    /// Coordinate-plane Rank-2 `SO(16)` Cayley rotor satisfies `R^T R == I_16`, `R R^T == I_16`,
    /// `v_out == R * v_in`, Euclidean norm preservation `||v_out|| == ||v_in||`, exact inversion
    /// via `-alpha`, identity on `u_idx == v_idx` or `alpha == 0`, and in-place / alias parity.
    #[test]
    fn thm_2_10a_cayley_so16_coordinate_plane_orthogonality(
        u_idx in 0u32..16u32,
        v_idx in 0u32..16u32,
        alpha in adv_f32(100.0),
        v_in_vec in prop::collection::vec(mod_f32(10.0), ROTOR_DIM),
    ) {
        let v_in: [f32; ROTOR_DIM] = v_in_vec.try_into().unwrap();
        let mut v_out = [0.0f32; ROTOR_DIM];
        let mut r_mat = [0.0f32; ROTOR_DIM * ROTOR_DIM];
        let mut drift = -1.0f32;
        let rc = unsafe {
            cayley_rotor_so16_step_f32(
                u_idx,
                v_idx,
                alpha,
                v_in.as_ptr(),
                v_out.as_mut_ptr(),
                r_mat.as_mut_ptr(),
                &mut drift,
            )
        };
        prop_assert_eq!(rc, 0);
        prop_assert!(drift.is_finite() && drift >= 0.0);

        // Orthonormality R^T R == I_16
        for j in 0..ROTOR_DIM {
            for k in 0..ROTOR_DIM {
                let mut dot = 0.0f64;
                for i in 0..ROTOR_DIM {
                    dot += (r_mat[i * ROTOR_DIM + j] as f64) * (r_mat[i * ROTOR_DIM + k] as f64);
                }
                let expected = if j == k { 1.0 } else { 0.0 };
                prop_assert!(
                    (dot - expected).abs() <= 1e-5,
                    "SO(16) orthogonality failed at ({}, {}): {}", j, k, dot
                );
            }
        }

        // Matrix-vector agreement v_out == R * v_in
        let v_norm = norm_f64(&v_in);
        for i in 0..ROTOR_DIM {
            let mut mv = 0.0f64;
            for j in 0..ROTOR_DIM {
                mv += (r_mat[i * ROTOR_DIM + j] as f64) * (v_in[j] as f64);
            }
            prop_assert!(
                ((v_out[i] as f64) - mv).abs() <= 1e-4 * v_norm.max(1.0),
                "R*v_in mismatch at i={}: v_out={} mv={}", i, v_out[i], mv
            );
        }

        // Norm preservation
        let out_norm = norm_f64(&v_out);
        prop_assert!(
            (out_norm - v_norm).abs() <= 1e-4 * v_norm.max(1.0),
            "Cayley norm drift: in={} out={} reported={}", v_norm, out_norm, drift
        );

        // Degenerate identity check
        if u_idx == v_idx || alpha == 0.0 {
            prop_assert_eq!(v_out, v_in);
        }

        // Exact inverse via -alpha: R(-alpha) R(alpha) v_in == v_in
        let mut v_back = [0.0f32; ROTOR_DIM];
        let rc_inv = unsafe {
            cayley_rotor_so16_step_f32(
                u_idx,
                v_idx,
                -alpha,
                v_out.as_ptr(),
                v_back.as_mut_ptr(),
                core::ptr::null_mut(),
                core::ptr::null_mut(),
            )
        };
        prop_assert_eq!(rc_inv, 0);
        for k in 0..ROTOR_DIM {
            prop_assert!(
                ((v_back[k] - v_in[k]) as f64).abs() <= 1e-4 * v_norm.max(1.0),
                "Cayley inverse failed at k={}: back={} in={}", k, v_back[k], v_in[k]
            );
        }

        // In-place aliasing & cayley_attitude_update_f32 parity
        let mut v_inplace = v_in;
        let v_ip_ptr = v_inplace.as_mut_ptr();
        let rc_ip = unsafe {
            cayley_attitude_update_f32(
                u_idx,
                v_idx,
                alpha,
                v_ip_ptr as *const f32,
                v_ip_ptr,
                core::ptr::null_mut(),
                core::ptr::null_mut(),
            )
        };
        prop_assert_eq!(rc_ip, 0);
        prop_assert_eq!(v_out, v_inplace);
    }

    /// **Theorem 2.10a₂ (`cayley_rank2_orthogonality_nd`, `skewWedge_gram_schmidt`)**:
    /// Arbitrary-vector Rank-2 `so(16)` Cayley rotor solves `(I - Omega) y == (I + Omega) x`,
    /// preserves Euclidean norm `||y|| == ||x||`, is invariant under Gram-Schmidt orthogonalization
    /// of the bivector plane, acts as identity on collinear generators, and inverts via `-alpha`.
    #[test]
    fn thm_2_10a_cayley_so16_arbitrary_vectors_equation_and_norm(
        u_vec_in in prop::collection::vec(mod_f32(5.0), ROTOR_DIM),
        v_vec_in in prop::collection::vec(mod_f32(5.0), ROTOR_DIM),
        v_in_vec in prop::collection::vec(mod_f32(5.0), ROTOR_DIM),
        alpha in mod_f32(10.0),
        u_boost_idx in 0usize..16usize,
        v_boost_idx in 0usize..16usize,
    ) {
        let mut u_vec: [f32; ROTOR_DIM] = u_vec_in.try_into().unwrap();
        let mut v_vec: [f32; ROTOR_DIM] = v_vec_in.try_into().unwrap();
        let v_in: [f32; ROTOR_DIM] = v_in_vec.try_into().unwrap();
        // Ensure non-zero generator vectors
        if norm_f64(&u_vec) < 0.05 {
            u_vec[u_boost_idx] = 1.0;
        }
        if norm_f64(&v_vec) < 0.05 {
            v_vec[v_boost_idx] = 1.0;
        }

        let mut v_out = [0.0f32; ROTOR_DIM];
        let mut drift = -1.0f32;
        let rc = unsafe {
            cayley_rotor_so16_vectors_f32(
                u_vec.as_ptr(),
                v_vec.as_ptr(),
                alpha,
                v_in.as_ptr(),
                v_out.as_mut_ptr(),
                &mut drift,
            )
        };
        prop_assert_eq!(rc, 0);
        prop_assert!(drift.is_finite() && drift >= 0.0);

        // Norm preservation
        let in_norm = norm_f64(&v_in);
        let out_norm = norm_f64(&v_out);
        prop_assert!(
            (out_norm - in_norm).abs() <= 1e-4 * in_norm.max(1.0),
            "vector Cayley norm drift: in={} out={} reported={}", in_norm, out_norm, drift
        );

        // Exact Cayley equation: (I - Omega) y == (I + Omega) x
        // where Omega(z) = alpha * (<v_hat, z> u_hat - <u_hat, z> v_hat)
        let u_norm = norm_f64(&u_vec);
        let v_norm = norm_f64(&v_vec);
        let u_hat: [f64; ROTOR_DIM] = core::array::from_fn(|k| (u_vec[k] as f64) / u_norm);
        let v_hat: [f64; ROTOR_DIM] = core::array::from_fn(|k| (v_vec[k] as f64) / v_norm);
        let omega = |z: &[f32; ROTOR_DIM]| -> [f64; ROTOR_DIM] {
            let uz: f64 = (0..ROTOR_DIM).map(|k| u_hat[k] * (z[k] as f64)).sum();
            let vz: f64 = (0..ROTOR_DIM).map(|k| v_hat[k] * (z[k] as f64)).sum();
            core::array::from_fn(|k| (alpha as f64) * (vz * u_hat[k] - uz * v_hat[k]))
        };
        let om_y = omega(&v_out);
        let om_x = omega(&v_in);
        let eq_scale = ((alpha.abs() as f64) + 1.0) * in_norm.max(1.0);
        for k in 0..ROTOR_DIM {
            let lhs = (v_out[k] as f64) - om_y[k];
            let rhs = (v_in[k] as f64) + om_x[k];
            prop_assert!(
                (lhs - rhs).abs() <= 1e-3 * eq_scale,
                "Cayley equation (I-Omega)y == (I+Omega)x failed at k={}: lhs={} rhs={}",
                k, lhs, rhs
            );
        }

        // Exact inverse via -alpha
        let mut v_back = [0.0f32; ROTOR_DIM];
        let rc_inv = unsafe {
            cayley_rotor_so16_vectors_f32(
                u_vec.as_ptr(),
                v_vec.as_ptr(),
                -alpha,
                v_out.as_ptr(),
                v_back.as_mut_ptr(),
                core::ptr::null_mut(),
            )
        };
        prop_assert_eq!(rc_inv, 0);
        for k in 0..ROTOR_DIM {
            prop_assert!(
                ((v_back[k] - v_in[k]) as f64).abs() <= 1e-3 * in_norm.max(1.0),
                "vector Cayley inverse failed at k={}: back={} in={}", k, v_back[k], v_in[k]
            );
        }

        // Collinear generators (u, -2*u) => identity rotation (w_norm == 0)
        let u_collinear: [f32; ROTOR_DIM] = core::array::from_fn(|k| -2.0 * u_vec[k]);
        let mut v_col = [0.0f32; ROTOR_DIM];
        let rc_col = unsafe {
            cayley_rotor_so16_vectors_f32(
                u_vec.as_ptr(),
                u_collinear.as_ptr(),
                alpha,
                v_in.as_ptr(),
                v_col.as_mut_ptr(),
                core::ptr::null_mut(),
            )
        };
        prop_assert_eq!(rc_col, 0);
        for k in 0..ROTOR_DIM {
            prop_assert!(
                ((v_col[k] - v_in[k]) as f64).abs() <= 1e-4 * in_norm.max(1.0),
                "collinear Cayley not identity at k={}: {} vs {}", k, v_col[k], v_in[k]
            );
        }
    }
}

// ============================================================================
// Theorem 2.10b: SE(2) Contact Sheaf Moreau Projection & Clutter Filter
// ============================================================================

proptest! {
    #![proptest_config(pbt_config(128, 3))]

    /// **Theorem 2.10b (`contact_sheaf_non_penetration_invariant`, `contact_sheaf_moreau_projection`)**:
    /// For any fixed obstacle normal `n` and desired ego displacement `(dx, dy)`:
    /// 1. Unilateral non-penetration: `out . n_hat <= 0` (outward normal coboundary `>= 0`).
    /// 2. Tangential slip preservation: `out . t_hat == desired . t_hat`.
    /// 3. Inelastic kinetic energy dissipation: `||out||^2 <= ||desired||^2`.
    /// 4. Projection idempotence, multi-wall wedge safety, pushed movable chain propagation,
    ///    and fixed-ego locking.
    #[test]
    fn thm_2_10b_contact_sheaf_moreau_unilateral_projection(
        angle in -core::f32::consts::PI..=core::f32::consts::PI,
        angle2 in -core::f32::consts::PI..=core::f32::consts::PI,
        n_scale in 0.1f32..10.0f32,
        dx in mod_f32(10.0),
        dy in mod_f32(10.0),
    ) {
        let nx_hat = angle.cos();
        let ny_hat = angle.sin();
        let nx = n_scale * nx_hat;
        let ny = n_scale * ny_hat;

        // --- Single fixed wall ---
        let mut nodes = [make_node(0, 0), make_node(1, 1)];
        let edges = [make_edge(0, 1, nx, ny, EDGE_UNILATERAL)];
        let mut out_dx = 0.0f32;
        let mut out_dy = 0.0f32;
        let rc = unsafe {
            contact_sheaf_se2_step_f32(
                nodes.as_mut_ptr(),
                2,
                edges.as_ptr(),
                1,
                0,
                dx,
                dy,
                &mut out_dx,
                &mut out_dy,
            )
        };
        prop_assert_eq!(rc, 0);
        prop_assert!(out_dx.is_finite() && out_dy.is_finite());

        // Alias parity (`rigid_contact_coboundary_solver_f32`)
        let mut nodes_a = [make_node(0, 0), make_node(1, 1)];
        let mut a_dx = 0.0f32;
        let mut a_dy = 0.0f32;
        let rc_a = unsafe {
            rigid_contact_coboundary_solver_f32(
                nodes_a.as_mut_ptr(),
                2,
                edges.as_ptr(),
                1,
                0,
                dx,
                dy,
                &mut a_dx,
                &mut a_dy,
            )
        };
        prop_assert_eq!(rc_a, 0);
        prop_assert_eq!((out_dx, out_dy), (a_dx, a_dy));

        let speed = ((dx as f64).hypot(dy as f64)).max(1.0);
        let nx64 = nx_hat as f64;
        let ny64 = ny_hat as f64;

        // 1. Unilateral non-penetration: inward normal dot <= 0 (outward coboundary >= 0)
        let normal_inward = (out_dx as f64) * nx64 + (out_dy as f64) * ny64;
        prop_assert!(
            normal_inward <= 1e-4 * speed,
            "unilateral non-penetration violated: inward_dot={} (out=({}, {}), n=({}, {}))",
            normal_inward, out_dx, out_dy, nx_hat, ny_hat
        );

        // 2. Exact tangential slip preservation
        let tan_in = -ny64 * (dx as f64) + nx64 * (dy as f64);
        let tan_out = -ny64 * (out_dx as f64) + nx64 * (out_dy as f64);
        prop_assert!(
            (tan_out - tan_in).abs() <= 1e-4 * speed,
            "tangential slip not preserved: in={} out={}", tan_in, tan_out
        );

        // 3. Inelastic kinetic energy dissipation
        let e_in = (dx as f64).powi(2) + (dy as f64).powi(2);
        let e_out = (out_dx as f64).powi(2) + (out_dy as f64).powi(2);
        prop_assert!(
            e_out <= e_in + 1e-4 * (e_in + 1.0),
            "kinetic energy increased: e_in={} e_out={}", e_in, e_out
        );

        // 4. Fixed obstacle never moves; ego position updates by (out_dx, out_dy)
        prop_assert_eq!((nodes[1].x, nodes[1].y), (0.0, 0.0));
        prop_assert_eq!((nodes[0].x, nodes[0].y), (out_dx, out_dy));

        // 5. Idempotence of Moreau projection
        let mut nodes_idem = [make_node(0, 0), make_node(1, 1)];
        let mut idem_dx = 0.0f32;
        let mut idem_dy = 0.0f32;
        let rc_i = unsafe {
            contact_sheaf_se2_step_f32(
                nodes_idem.as_mut_ptr(),
                2,
                edges.as_ptr(),
                1,
                0,
                out_dx,
                out_dy,
                &mut idem_dx,
                &mut idem_dy,
            )
        };
        prop_assert_eq!(rc_i, 0);
        prop_assert!(
            ((idem_dx - out_dx) as f64).abs() <= 1e-4 * speed
                && ((idem_dy - out_dy) as f64).abs() <= 1e-4 * speed,
            "projection not idempotent: ({}, {}) -> ({}, {})",
            out_dx, out_dy, idem_dx, idem_dy
        );

        // --- Multi-wall wedge (2 fixed walls) ---
        let n2x = angle2.cos();
        let n2y = angle2.sin();
        let mut w_nodes = [make_node(0, 0), make_node(1, 1), make_node(2, 1)];
        let w_edges = [
            make_edge(0, 1, nx_hat, ny_hat, EDGE_UNILATERAL),
            make_edge(0, 2, n2x, n2y, EDGE_UNILATERAL),
        ];
        let mut w_dx = 0.0f32;
        let mut w_dy = 0.0f32;
        let rc_w = unsafe {
            contact_sheaf_se2_step_f32(
                w_nodes.as_mut_ptr(),
                3,
                w_edges.as_ptr(),
                2,
                0,
                dx,
                dy,
                &mut w_dx,
                &mut w_dy,
            )
        };
        prop_assert_eq!(rc_w, 0);
        let d1 = (w_dx as f64) * nx64 + (w_dy as f64) * ny64;
        let d2 = (w_dx as f64) * (n2x as f64) + (w_dy as f64) * (n2y as f64);
        prop_assert!(d1 <= 1e-4 * speed, "wedge wall 1 penetration: {}", d1);
        prop_assert!(d2 <= 1e-4 * speed, "wedge wall 2 penetration: {}", d2);
        let e_wedge = (w_dx as f64).powi(2) + (w_dy as f64).powi(2);
        prop_assert!(e_wedge <= e_in + 1e-4 * (e_in + 1.0));

        // --- Movable block chain (ego 10 -> movable 20 -> fixed wall 30) using non-contiguous IDs ---
        let mut c_nodes = [make_node(10, 0), make_node(20, 0), make_node(30, 1)];
        let c_edges = [
            make_edge(10, 20, nx_hat, ny_hat, EDGE_CONTAINER_NESTING),
            make_edge(20, 30, nx_hat, ny_hat, EDGE_UNILATERAL),
        ];
        let mut c_dx = 0.0f32;
        let mut c_dy = 0.0f32;
        let rc_c = unsafe {
            contact_sheaf_se2_step_f32(
                c_nodes.as_mut_ptr(),
                3,
                c_edges.as_ptr(),
                2,
                10,
                dx,
                dy,
                &mut c_dx,
                &mut c_dy,
            )
        };
        prop_assert_eq!(rc_c, 0);
        let c_inward = (c_dx as f64) * nx64 + (c_dy as f64) * ny64;
        prop_assert!(c_inward <= 1e-4 * speed, "chain wall penetration: {}", c_inward);
        prop_assert_eq!((c_nodes[2].x, c_nodes[2].y), (0.0, 0.0));
        if c_dx != 0.0 || c_dy != 0.0 {
            prop_assert_eq!((c_nodes[1].x, c_nodes[1].y), (c_dx, c_dy));
        }

        // --- Fixed ego stays strictly stationary ---
        let mut f_nodes = [make_node(0, 1)];
        let mut f_dx = 99.0f32;
        let mut f_dy = 99.0f32;
        let rc_f = unsafe {
            contact_sheaf_se2_step_f32(
                f_nodes.as_mut_ptr(),
                1,
                core::ptr::null(),
                0,
                0,
                dx,
                dy,
                &mut f_dx,
                &mut f_dy,
            )
        };
        prop_assert_eq!(rc_f, 0);
        prop_assert_eq!((f_dx, f_dy), (0.0, 0.0));
    }

    /// **Theorem 2.10b (`H_clock (+) H_nope` continuity clutter separation)**:
    /// Verifies exact complementary binary partition across scalar, SSE2 (4-lane), and
    /// AVX2 (8-lane) lengths plus optional NULL output mask handling.
    #[test]
    fn thm_2_10b_continuity_clutter_filter_partition(
        count_raw in 1usize..=64usize,
        seed in any::<u64>(),
        cur_edges in prop::collection::vec(adv_f32(20.0), 8),
        prev_edges in prop::collection::vec(adv_f32(20.0), 8),
        threshold in prop_oneof![0.0f32..25.0f32, Just(0.0f32), Just(-1.0f32)],
    ) {
        let count = if cfg!(miri) { (count_raw % 17) + 1 } else { count_raw };
        let mut current = fill_tensor_f32(seed, 20.0, count);
        let mut previous = fill_tensor_f32(seed ^ 0x55AA_1234, 20.0, count);
        let edge_n = count.min(8);
        current[..edge_n].copy_from_slice(&cur_edges[..edge_n]);
        previous[..edge_n].copy_from_slice(&prev_edges[..edge_n]);
        let mut clock = vec![255u8; count];
        let mut nope = vec![255u8; count];

        let rc = unsafe {
            continuity_clutter_filter_f32(
                current.as_ptr(),
                previous.as_ptr(),
                clock.as_mut_ptr(),
                nope.as_mut_ptr(),
                count,
                threshold,
            )
        };
        prop_assert_eq!(rc, 0);

        for i in 0..count {
            let expected_clock = u8::from((current[i] - previous[i]).abs() > threshold);
            prop_assert_eq!(clock[i], expected_clock);
            prop_assert_eq!(nope[i], expected_clock ^ 1);
            prop_assert_eq!(clock[i] + nope[i], 1);
            prop_assert_eq!(clock[i] & nope[i], 0);
        }

        // Optional NULL masks must succeed cleanly without UB
        let mut clock_only = vec![0u8; count];
        let mut nope_only = vec![0u8; count];
        let rc_c = unsafe {
            continuity_clutter_filter_f32(
                current.as_ptr(),
                previous.as_ptr(),
                clock_only.as_mut_ptr(),
                core::ptr::null_mut(),
                count,
                threshold,
            )
        };
        let rc_n = unsafe {
            continuity_clutter_filter_f32(
                current.as_ptr(),
                previous.as_ptr(),
                core::ptr::null_mut(),
                nope_only.as_mut_ptr(),
                count,
                threshold,
            )
        };
        prop_assert_eq!(rc_c, 0);
        prop_assert_eq!(rc_n, 0);
        prop_assert_eq!(clock_only, clock);
        prop_assert_eq!(nope_only, nope);
    }
}

// ============================================================================
// Theorem 2.11: Universal SRAM Arena Layout, Alignment, Disjointness & Lifecycle
// ============================================================================

#[test]
fn thm_2_11_universal_arena_layout_disjointness_and_lifecycle() {
    // 1. Exact footprint, alignment, and BCM2712 SRAM ceiling (Theorem 2.11)
    assert_eq!(triad_arena_size_bytes(), 894_912);
    assert_eq!(size_of::<TriadUniversalArena>(), 894_912);
    assert_eq!(align_of::<TriadUniversalArena>(), 64);
    assert!(size_of::<TriadUniversalArena>() <= 1_258_291);
    assert!(size_of::<TriadUniversalArena>() < 2_097_152);
    assert_eq!(size_of::<TriadContactNode>(), 48);
    assert_eq!(size_of::<TriadContactEdge>(), 32);
    assert_eq!(size_of::<TriadMorseState>(), 64);
    assert_eq!(size_of::<TriadTelemetry>(), 64);

    // 2. Exact 24-partition table matching formalization/TriadCore.lean (arenaOffsets, arenaSizes)
    let partitions: [(&str, usize, usize); 24] = [
        ("spatial_input", offset_of!(TriadUniversalArena, spatial_input), 65_536),
        ("spatial_output", offset_of!(TriadUniversalArena, spatial_output), 65_536),
        ("salience_map", offset_of!(TriadUniversalArena, salience_map), 65_536),
        ("curl_buffer", offset_of!(TriadUniversalArena, curl_buffer), 65_536),
        ("ring_buffer", offset_of!(TriadUniversalArena, ring_buffer), 524_288),
        ("mask_clock", offset_of!(TriadUniversalArena, mask_clock), 16_384),
        ("mask_nope", offset_of!(TriadUniversalArena, mask_nope), 16_384),
        ("mask_glare", offset_of!(TriadUniversalArena, mask_glare), 16_384),
        ("mask_deferral", offset_of!(TriadUniversalArena, mask_deferral), 16_384),
        ("triad_tensor_w", offset_of!(TriadUniversalArena, triad_tensor_w), 16_384),
        ("cascade_w_rec", offset_of!(TriadUniversalArena, cascade_w_rec), 16_384),
        ("rotor_so16_a", offset_of!(TriadUniversalArena, rotor_so16_a), 1_024),
        ("rotor_so16_r", offset_of!(TriadUniversalArena, rotor_so16_r), 1_024),
        ("rotor_v_in", offset_of!(TriadUniversalArena, rotor_v_in), 64),
        ("rotor_v_out", offset_of!(TriadUniversalArena, rotor_v_out), 64),
        ("stiffness_so3_r", offset_of!(TriadUniversalArena, stiffness_so3_r), 64),
        ("stiffness_so6_m", offset_of!(TriadUniversalArena, stiffness_so6_m), 192),
        ("stiffness_c_base", offset_of!(TriadUniversalArena, stiffness_c_base), 192),
        ("stiffness_c_rot", offset_of!(TriadUniversalArena, stiffness_c_rot), 192),
        ("contact_nodes", offset_of!(TriadUniversalArena, contact_nodes), 3_072),
        ("contact_edges", offset_of!(TriadUniversalArena, contact_edges), 4_096),
        ("morse_state", offset_of!(TriadUniversalArena, morse_state), 64),
        ("telemetry", offset_of!(TriadUniversalArena, telemetry), 64),
        ("step_counter_tail", offset_of!(TriadUniversalArena, step_counter), 64),
    ];

    for (name, off, sz) in &partitions {
        assert!(off.is_multiple_of(64), "partition {} not 64-byte aligned: {}", name, off);
        assert!(sz.is_multiple_of(64), "partition {} size not 64-byte multiple: {}", name, sz);
    }
    for i in 0..23 {
        assert_eq!(
            partitions[i].1 + partitions[i].2,
            partitions[i + 1].1,
            "gap or overlap between {} and {}",
            partitions[i].0,
            partitions[i + 1].0
        );
    }
    for i in 0..24 {
        for j in (i + 1)..24 {
            assert!(
                partitions[i].1 + partitions[i].2 <= partitions[j].1,
                "partitions {} and {} overlap",
                partitions[i].0,
                partitions[j].0
            );
        }
    }
    assert_eq!(partitions[23].1 + partitions[23].2, 894_912);

    // 3. Global arena pointer identity & 64-byte alignment
    let g1 = triad_arena_global();
    let g2 = triad_universal_arena_global();
    assert!(!g1.is_null());
    assert_eq!(g1, g2);
    assert!((g1 as usize).is_multiple_of(64));

    // 4. Heap-allocated arena lifecycle & safe wrapper smoke check
    let mut arena = alloc_arena_boxed();
    let arena_ptr: *mut TriadUniversalArena = &mut *arena;
    assert!((arena_ptr as usize).is_multiple_of(64));

    // Verify identity operators initialized properly
    for i in 0..ROTOR_DIM {
        assert_eq!(arena.rotor_so16_r[i * ROTOR_DIM + i], 1.0);
    }
    for i in 0..3 {
        assert_eq!(arena.stiffness_so3_r[i * 3 + i], 1.0);
    }
    for i in 0..6 {
        assert_eq!(arena.stiffness_so6_m[i * 6 + i], 1.0);
        assert_eq!(arena.stiffness_c_base[i * 6 + i], 1.0);
        assert_eq!(arena.stiffness_c_rot[i * 6 + i], 1.0);
    }

    // Step & reset lifecycle
    for step_idx in 1..=10u32 {
        unsafe { triad_arena_step(arena_ptr) };
        assert_eq!(arena.step_counter, step_idx);
        assert_eq!(arena.ring_head, step_idx % 8);
    }
    unsafe { triad_arena_reset(arena_ptr) };
    assert_eq!(arena.step_counter, 0);
    assert_eq!(arena.ring_head, 0);

    // Exercise safe slice methods on TriadUniversalArena
    let u16_vec = [0.25f32; CASCADE_DIM];
    let mut v16_vec = [1.0f32; CASCADE_DIM];
    assert_eq!(arena.skew_triad_step_f32(&u16_vec, &mut v16_vec, 0.1), 0);
    assert_eq!(arena.slow_fast_cascade_k16_f32(&u16_vec, &mut v16_vec, 0.05), 0);
    assert_eq!(arena.cayley_rotor_so16_step_f32(0, 1, 0.2, &mut v16_vec), 0);
    assert_eq!(arena.morse_gate_step_1d_f32(1.0, 10_000_000), 0);
    let r3_id = [1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let mut c6_id = [0.0f32; 36];
    for i in 0..6 {
        c6_id[i * 6 + i] = 2.0;
    }
    assert_eq!(arena.kelvin_mandel_so6_rotor_f32(&r3_id, &c6_id), 0);
    assert!(arena.step_counter >= 5);
}

// ============================================================================
// C-ABI Defensive Boundary Audit: Null Pointers, Invalid Bounds & NaN/Inf
// ============================================================================

proptest! {
    #![proptest_config(pbt_config(64, 2))]

    /// Verifies exact parity between the `#![forbid(unsafe_code)]` `safe_core` entry points
    /// and every corresponding `extern "C"` FFI shim across randomized inputs.
    #[test]
    fn safe_core_matches_c_abi_all_operators(
        seed in any::<u64>(),
        gamma in mod_f32(0.5),
        alpha in mod_f32(5.0),
        u_idx in 0usize..16usize,
        v_idx in 0usize..16usize,
        phi in -core::f64::consts::PI..=core::f64::consts::PI,
        theta in -core::f64::consts::PI..=core::f64::consts::PI,
        psi in -core::f64::consts::PI..=core::f64::consts::PI,
        dx in mod_f32(5.0),
        dy in mod_f32(5.0),
        threshold in 0.0f32..5.0f32,
    ) {
        // 1. Skew triad operator & step
        let u16: [f32; 16] = fill_tensor_f32(seed, 2.0, 16).try_into().unwrap();
        let v16: [f32; 16] = fill_tensor_f32(seed ^ 1, 2.0, 16).try_into().unwrap();
        let mut b_safe = [0.0f32; 16];
        let mut b_ffi = [0.0f32; 16];
        prop_assert_eq!(safe_core::eval_skew_triad_operator(&u16, &v16, None, &mut b_safe), 0);
        unsafe { eval_skew_triad_operator(u16.as_ptr(), v16.as_ptr(), core::ptr::null(), 16, b_ffi.as_mut_ptr()) };
        prop_assert_eq!(b_safe, b_ffi);

        let mut step_safe = [0.0f32; 16];
        let mut step_ffi = [0.0f32; 16];
        prop_assert_eq!(safe_core::skew_triad_step_f32(&u16, &v16, None, gamma, &mut step_safe), 0);
        prop_assert_eq!(
            unsafe { skew_triad_step_f32(u16.as_ptr(), v16.as_ptr(), core::ptr::null(), 16, gamma, step_ffi.as_mut_ptr()) },
            0
        );
        prop_assert_eq!(step_safe, step_ffi);

        // 2. Slow-fast cascade
        let mut casc_safe = [0.0f32; 16];
        let mut casc_ffi = [0.0f32; 16];
        let mut drift_ffi = 0.0f32;
        let k_steps = if cfg!(miri) { 2 } else { 4 };
        let drift_safe = safe_core::slow_fast_cascade_k16_f32(&u16, &v16, None, k_steps, gamma, &mut casc_safe)
            .expect("safe cascade must succeed");
        prop_assert_eq!(
            unsafe {
                slow_fast_cascade_k16_f32(
                    u16.as_ptr(),
                    v16.as_ptr(),
                    core::ptr::null(),
                    k_steps as i32,
                    gamma,
                    casc_ffi.as_mut_ptr(),
                    &mut drift_ffi,
                )
            },
            0
        );
        prop_assert_eq!(casc_safe, casc_ffi);
        prop_assert_eq!(drift_safe.to_bits(), drift_ffi.to_bits());

        // 3. Cayley SO(16) coordinate-plane & vector rotors
        let mut rot_safe = [0.0f32; 16];
        let mut rmat_safe = [0.0f32; 256];
        let mut rot_ffi = [0.0f32; 16];
        let mut rmat_ffi = [0.0f32; 256];
        let mut cd_ffi = 0.0f32;
        let cd_safe = safe_core::cayley_rotor_so16_step_f32(
            u_idx,
            v_idx,
            alpha,
            Some(&v16),
            Some(&mut rot_safe),
            Some(&mut rmat_safe),
        )
        .expect("safe cayley step must succeed");
        prop_assert_eq!(
            unsafe {
                cayley_rotor_so16_step_f32(
                    u_idx as u32,
                    v_idx as u32,
                    alpha,
                    v16.as_ptr(),
                    rot_ffi.as_mut_ptr(),
                    rmat_ffi.as_mut_ptr(),
                    &mut cd_ffi,
                )
            },
            0
        );
        prop_assert_eq!(rot_safe, rot_ffi);
        prop_assert_eq!(rmat_safe, rmat_ffi);
        prop_assert_eq!(cd_safe.to_bits(), cd_ffi.to_bits());

        let mut u_nz = u16;
        let mut v_nz = v16;
        u_nz[0] += 1.5;
        v_nz[1] -= 1.5;
        let mut rv_safe = [0.0f32; 16];
        let mut rv_ffi = [0.0f32; 16];
        let mut rvd_ffi = 0.0f32;
        let rvd_safe = safe_core::cayley_rotor_so16_vectors_f32(&u_nz, &v_nz, alpha, &v16, &mut rv_safe)
            .expect("safe cayley vectors must succeed");
        prop_assert_eq!(
            unsafe {
                cayley_rotor_so16_vectors_f32(
                    u_nz.as_ptr(),
                    v_nz.as_ptr(),
                    alpha,
                    v16.as_ptr(),
                    rv_ffi.as_mut_ptr(),
                    &mut rvd_ffi,
                )
            },
            0
        );
        prop_assert_eq!(rv_safe, rv_ffi);
        prop_assert_eq!(rvd_safe.to_bits(), rvd_ffi.to_bits());

        // 4. MAD floor, 2D Beltrami-Morse & 1D Morse deferral
        let frame = fill_tensor_f32(seed ^ 2, 0.4, 64);
        let mad_safe = safe_core::compute_spatial_mad_floor_256(&frame, None);
        let mad_ffi = unsafe { compute_spatial_mad_floor_256_c(frame.as_ptr(), core::ptr::null(), 64) };
        prop_assert_eq!(mad_safe.to_bits(), mad_ffi.to_bits());

        let mut sal_safe = [0.0f32; 64];
        let mut sal_ffi = [0.0f32; 64];
        let mut spk_safe = [0u8; 64];
        let mut spk_ffi = [0u8; 64];
        let mut fl_safe = 0.0f32;
        let mut fl_ffi = 0.0f32;
        prop_assert_eq!(
            safe_core::beltrami_morse_gate_f32(
                &frame,
                None,
                None,
                8,
                8,
                Some(&mut sal_safe),
                Some(&mut spk_safe),
                Some(&mut fl_safe),
            ),
            0
        );
        prop_assert_eq!(
            unsafe {
                beltrami_morse_gate_f32(
                    frame.as_ptr(),
                    core::ptr::null(),
                    core::ptr::null(),
                    8,
                    8,
                    sal_ffi.as_mut_ptr(),
                    spk_ffi.as_mut_ptr(),
                    &mut fl_ffi,
                )
            },
            0
        );
        prop_assert_eq!(sal_safe, sal_ffi);
        prop_assert_eq!(spk_safe, spk_ffi);
        prop_assert_eq!(fl_safe.to_bits(), fl_ffi.to_bits());

        let mut g_safe = make_morse_state(1.0, 10.828);
        let mut g_ffi = make_morse_state(1.0, 10.828);
        for &obs in &[0.0f32, 20.0f32, 0.0f32] {
            let rs = safe_core::morse_gate_step_1d_f32(&mut g_safe, obs, 10_000_000);
            let rf = unsafe { morse_gate_step_1d_f32(&mut g_ffi, obs, 10_000_000) };
            prop_assert_eq!(rs, rf);
        }
        prop_assert_eq!(g_safe.total_glints, g_ffi.total_glints);
        prop_assert_eq!(g_safe.total_steps, g_ffi.total_steps);

        // 5. SO(6) Kelvin-Mandel rotors (f64 & f32) + direct rotation
        let r3 = so3_from_euler_f64(phi, theta, psi);
        let c6 = make_spd_stiffness6_f64(seed ^ 3, 1.0, 0.5);
        let mut m6_safe = [0.0f64; 36];
        let mut cr_safe = [0.0f64; 36];
        let mut m6_ffi = [0.0f64; 36];
        let mut cr_ffi = [0.0f64; 36];
        let mut tr_ffi = 0.0f64;
        let tr_safe = safe_core::kelvin_mandel_so6_rotor_f64(&r3, &c6, Some(&mut m6_safe), Some(&mut cr_safe))
            .expect("safe so6 f64 must succeed");
        prop_assert_eq!(
            unsafe {
                kelvin_mandel_so6_rotor_f64(
                    r3.as_ptr(),
                    c6.as_ptr(),
                    m6_ffi.as_mut_ptr(),
                    cr_ffi.as_mut_ptr(),
                    &mut tr_ffi,
                )
            },
            0
        );
        prop_assert_eq!(m6_safe, m6_ffi);
        prop_assert_eq!(cr_safe, cr_ffi);
        prop_assert_eq!(tr_safe.to_bits(), tr_ffi.to_bits());

        let mut cr_rot_safe = [0.0f64; 36];
        let tr_rot_safe = safe_core::rotate_stiffness_so6_f64(&m6_safe, &c6, &mut cr_rot_safe)
            .expect("safe rotate_stiffness_so6_f64 must succeed");
        prop_assert_eq!(cr_rot_safe, cr_safe);
        prop_assert_eq!(tr_rot_safe.to_bits(), tr_safe.to_bits());

        let r3_f32: [f32; 9] = core::array::from_fn(|i| r3[i] as f32);
        let c6_f32: [f32; 36] = core::array::from_fn(|i| c6[i] as f32);
        let mut cr32_safe = [0.0f32; 36];
        let mut cr32_ffi = [0.0f32; 36];
        let mut tr32_ffi = 0.0f32;
        let tr32_safe = safe_core::kelvin_mandel_so6_rotor_f32(&r3_f32, &c6_f32, None, Some(&mut cr32_safe))
            .expect("safe so6 f32 must succeed");
        prop_assert_eq!(
            unsafe {
                kelvin_mandel_so6_rotor_f32(
                    r3_f32.as_ptr(),
                    c6_f32.as_ptr(),
                    core::ptr::null_mut(),
                    cr32_ffi.as_mut_ptr(),
                    &mut tr32_ffi,
                )
            },
            0
        );
        prop_assert_eq!(cr32_safe, cr32_ffi);
        prop_assert_eq!(tr32_safe.to_bits(), tr32_ffi.to_bits());

        // 6. SE(2) contact sheaf & continuity clutter filter
        let mut n_safe = [make_node(0, 0), make_node(1, 1)];
        let mut n_ffi = [make_node(0, 0), make_node(1, 1)];
        let edges = [make_edge(0, 1, (phi as f32).cos(), (phi as f32).sin(), EDGE_UNILATERAL)];
        let (sdx, sdy) = safe_core::contact_sheaf_se2_step_f32(&mut n_safe, &edges, 0, dx, dy)
            .expect("safe contact sheaf must succeed");
        let mut fdx = 0.0f32;
        let mut fdy = 0.0f32;
        prop_assert_eq!(
            unsafe { contact_sheaf_se2_step_f32(n_ffi.as_mut_ptr(), 2, edges.as_ptr(), 1, 0, dx, dy, &mut fdx, &mut fdy) },
            0
        );
        prop_assert_eq!((sdx, sdy), (fdx, fdy));
        prop_assert_eq!(n_safe, n_ffi);

        let mut clk_safe = [0u8; 16];
        let mut np_safe = [0u8; 16];
        let mut clk_ffi = [0u8; 16];
        let mut np_ffi = [0u8; 16];
        prop_assert_eq!(
            safe_core::continuity_clutter_filter_f32(&u16, &v16, Some(&mut clk_safe), Some(&mut np_safe), threshold),
            0
        );
        prop_assert_eq!(
            unsafe {
                continuity_clutter_filter_f32(
                    u16.as_ptr(),
                    v16.as_ptr(),
                    clk_ffi.as_mut_ptr(),
                    np_ffi.as_mut_ptr(),
                    16,
                    threshold,
                )
            },
            0
        );
        prop_assert_eq!(clk_safe, clk_ffi);
        prop_assert_eq!(np_safe, np_ffi);
    }

    /// Verifies that every C-ABI entry point rejects null pointers, out-of-range dimensions,
    /// non-finite (`NaN`, `±Inf`) inputs, pointer overlaps, and misaligned arena pointers
    /// cleanly with `-1` (or safe no-op) and zero undefined behavior.
    #[test]
    fn c_abi_defensive_null_bounds_and_non_finite_handling(
        bad32 in non_finite_f32(),
        bad64 in non_finite_f64(),
        bad_idx in 16u32..1000u32,
        bad_dim in prop_oneof![-64i32..=0i32, (MAX_TRIAD_STEP_DIM as i32 + 1)..=256i32],
    ) {
        let mut buf16 = [1.0f32; 16];
        let mut out16 = [0.0f32; 16];
        let mut bad_buf16 = [1.0f32; 16];
        bad_buf16[3] = bad32;
        let zeros16 = [0.0f32; 16];

        // 1. skew_triad_step_f32
        prop_assert_eq!(
            unsafe { skew_triad_step_f32(core::ptr::null(), buf16.as_ptr(), core::ptr::null(), 16, 0.1, out16.as_mut_ptr()) },
            -1
        );
        prop_assert_eq!(
            unsafe { skew_triad_step_f32(buf16.as_ptr(), core::ptr::null(), core::ptr::null(), 16, 0.1, out16.as_mut_ptr()) },
            -1
        );
        prop_assert_eq!(
            unsafe { skew_triad_step_f32(buf16.as_ptr(), buf16.as_ptr(), core::ptr::null(), 16, 0.1, core::ptr::null_mut()) },
            -1
        );
        prop_assert_eq!(
            unsafe { skew_triad_step_f32(buf16.as_ptr(), buf16.as_ptr(), core::ptr::null(), bad_dim, 0.1, out16.as_mut_ptr()) },
            -1
        );
        prop_assert_eq!(
            unsafe { skew_triad_step_f32(buf16.as_ptr(), buf16.as_ptr(), core::ptr::null(), 16, bad32, out16.as_mut_ptr()) },
            -1
        );
        prop_assert_eq!(
            unsafe { skew_triad_step_f32(bad_buf16.as_ptr(), buf16.as_ptr(), core::ptr::null(), 16, 0.1, out16.as_mut_ptr()) },
            -1
        );
        prop_assert_eq!(
            unsafe { skew_triad_step_f32(buf16.as_ptr(), bad_buf16.as_ptr(), core::ptr::null(), 16, 0.1, out16.as_mut_ptr()) },
            -1
        );

        // 2. slow_fast_cascade_k16_f32
        prop_assert_eq!(
            unsafe { slow_fast_cascade_k16_f32(core::ptr::null(), buf16.as_ptr(), core::ptr::null(), 4, 0.1, out16.as_mut_ptr(), core::ptr::null_mut()) },
            -1
        );
        prop_assert_eq!(
            unsafe { slow_fast_cascade_k16_f32(buf16.as_ptr(), buf16.as_ptr(), core::ptr::null(), 0, 0.1, out16.as_mut_ptr(), core::ptr::null_mut()) },
            -1
        );
        prop_assert_eq!(
            unsafe { slow_fast_cascade_k16_f32(buf16.as_ptr(), buf16.as_ptr(), core::ptr::null(), 17, 0.1, out16.as_mut_ptr(), core::ptr::null_mut()) },
            -1
        );
        prop_assert_eq!(
            unsafe { slow_fast_cascade_k16_f32(buf16.as_ptr(), buf16.as_ptr(), core::ptr::null(), 4, bad32, out16.as_mut_ptr(), core::ptr::null_mut()) },
            -1
        );
        prop_assert_eq!(
            unsafe { slow_fast_cascade_k16_f32(bad_buf16.as_ptr(), buf16.as_ptr(), core::ptr::null(), 4, 0.1, out16.as_mut_ptr(), core::ptr::null_mut()) },
            -1
        );

        // 3. cayley_rotor_so16_step_f32 & cayley_rotor_so16_vectors_f32
        prop_assert_eq!(
            unsafe { cayley_rotor_so16_step_f32(bad_idx, 0, 0.5, buf16.as_ptr(), out16.as_mut_ptr(), core::ptr::null_mut(), core::ptr::null_mut()) },
            -1
        );
        prop_assert_eq!(
            unsafe { cayley_rotor_so16_step_f32(0, bad_idx, 0.5, buf16.as_ptr(), out16.as_mut_ptr(), core::ptr::null_mut(), core::ptr::null_mut()) },
            -1
        );
        prop_assert_eq!(
            unsafe { cayley_rotor_so16_step_f32(0, 1, bad32, buf16.as_ptr(), out16.as_mut_ptr(), core::ptr::null_mut(), core::ptr::null_mut()) },
            -1
        );
        prop_assert_eq!(
            unsafe { cayley_rotor_so16_step_f32(0, 1, 0.5, bad_buf16.as_ptr(), out16.as_mut_ptr(), core::ptr::null_mut(), core::ptr::null_mut()) },
            -1
        );
        prop_assert_eq!(
            unsafe { cayley_rotor_so16_vectors_f32(core::ptr::null(), buf16.as_ptr(), 0.5, buf16.as_ptr(), out16.as_mut_ptr(), core::ptr::null_mut()) },
            -1
        );
        prop_assert_eq!(
            unsafe { cayley_rotor_so16_vectors_f32(zeros16.as_ptr(), buf16.as_ptr(), 0.5, buf16.as_ptr(), out16.as_mut_ptr(), core::ptr::null_mut()) },
            -1
        );
        prop_assert_eq!(
            unsafe { cayley_rotor_so16_vectors_f32(buf16.as_ptr(), zeros16.as_ptr(), 0.5, buf16.as_ptr(), out16.as_mut_ptr(), core::ptr::null_mut()) },
            -1
        );
        prop_assert_eq!(
            unsafe { cayley_rotor_so16_vectors_f32(buf16.as_ptr(), buf16.as_ptr(), bad32, buf16.as_ptr(), out16.as_mut_ptr(), core::ptr::null_mut()) },
            -1
        );
        prop_assert_eq!(
            unsafe { cayley_rotor_so16_vectors_f32(bad_buf16.as_ptr(), buf16.as_ptr(), 0.5, buf16.as_ptr(), out16.as_mut_ptr(), core::ptr::null_mut()) },
            -1
        );

        // 4. compute_spatial_mad_floor_256_c, beltrami_morse_gate_f32 & morse_gate_step_1d_f32
        prop_assert_eq!(unsafe { compute_spatial_mad_floor_256_c(core::ptr::null(), core::ptr::null(), 16) }, 0.0);
        prop_assert_eq!(unsafe { compute_spatial_mad_floor_256_c(buf16.as_ptr(), core::ptr::null(), 0) }, 0.0);
        prop_assert_eq!(
            unsafe { beltrami_morse_gate_f32(core::ptr::null(), core::ptr::null(), core::ptr::null(), 4, 4, out16.as_mut_ptr(), core::ptr::null_mut(), core::ptr::null_mut()) },
            -1
        );
        prop_assert_eq!(
            unsafe { beltrami_morse_gate_f32(buf16.as_ptr(), core::ptr::null(), core::ptr::null(), 0, 4, out16.as_mut_ptr(), core::ptr::null_mut(), core::ptr::null_mut()) },
            -1
        );
        // Overlapping input_frame and salience_out must be rejected
        let buf16_ptr = buf16.as_mut_ptr();
        prop_assert_eq!(
            unsafe { beltrami_morse_gate_f32(buf16_ptr as *const f32, core::ptr::null(), core::ptr::null(), 4, 4, buf16_ptr, core::ptr::null_mut(), core::ptr::null_mut()) },
            -1
        );
        // Non-finite prev_frame must be rejected
        prop_assert_eq!(
            unsafe { beltrami_morse_gate_f32(buf16.as_ptr(), bad_buf16.as_ptr(), core::ptr::null(), 4, 4, out16.as_mut_ptr(), core::ptr::null_mut(), core::ptr::null_mut()) },
            -1
        );
        prop_assert_eq!(unsafe { morse_gate_step_1d_f32(core::ptr::null_mut(), 1.0, 1000) }, -1);
        let mut ms = make_morse_state(1.0, 10.828);
        prop_assert_eq!(unsafe { morse_gate_step_1d_f32(&mut ms, bad32, 1000) }, -1);

        // 5. kelvin_mandel_so6_rotor_f32 / f64 & rotate_stiffness_so6_f64
        let r3_ok = [1.0f64, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let mut r3_bad = r3_ok;
        r3_bad[4] = bad64;
        let c6_ok = [1.0f64; 36];
        let mut c6_bad = c6_ok;
        c6_bad[7] = bad64;
        let mut c6_out = [0.0f64; 36];
        prop_assert_eq!(
            unsafe { kelvin_mandel_so6_rotor_f64(core::ptr::null(), c6_ok.as_ptr(), core::ptr::null_mut(), c6_out.as_mut_ptr(), core::ptr::null_mut()) },
            -1
        );
        prop_assert_eq!(
            unsafe { kelvin_mandel_so6_rotor_f64(r3_bad.as_ptr(), c6_ok.as_ptr(), core::ptr::null_mut(), c6_out.as_mut_ptr(), core::ptr::null_mut()) },
            -1
        );
        prop_assert_eq!(
            unsafe { kelvin_mandel_so6_rotor_f64(r3_ok.as_ptr(), c6_bad.as_ptr(), core::ptr::null_mut(), c6_out.as_mut_ptr(), core::ptr::null_mut()) },
            -1
        );
        prop_assert_eq!(
            unsafe { rotate_stiffness_so6_f64(c6_bad.as_ptr(), c6_ok.as_ptr(), c6_out.as_mut_ptr(), core::ptr::null_mut()) },
            -1
        );
        prop_assert_eq!(
            unsafe { rotate_stiffness_so6_f64(c6_ok.as_ptr(), c6_ok.as_ptr(), core::ptr::null_mut(), core::ptr::null_mut()) },
            -1
        );
        let mut r3_bad32 = [1.0f32; 9];
        r3_bad32[0] = bad32;
        let c6_ok32 = [1.0f32; 36];
        prop_assert_eq!(
            unsafe { kelvin_mandel_so6_rotor_f32(r3_bad32.as_ptr(), c6_ok32.as_ptr(), core::ptr::null_mut(), core::ptr::null_mut(), core::ptr::null_mut()) },
            -1
        );

        // 6. contact_sheaf_se2_step_f32 & continuity_clutter_filter_f32
        let mut nodes = [make_node(0, 0)];
        let edges = [make_edge(0, 0, 1.0, 0.0, EDGE_PEG_DOCKING)];
        prop_assert_eq!(
            unsafe { contact_sheaf_se2_step_f32(core::ptr::null_mut(), 1, core::ptr::null(), 0, 0, 1.0, 0.0, core::ptr::null_mut(), core::ptr::null_mut()) },
            -1
        );
        prop_assert_eq!(
            unsafe { contact_sheaf_se2_step_f32(nodes.as_mut_ptr(), 0, core::ptr::null(), 0, 0, 1.0, 0.0, core::ptr::null_mut(), core::ptr::null_mut()) },
            -1
        );
        prop_assert_eq!(
            unsafe { contact_sheaf_se2_step_f32(nodes.as_mut_ptr(), (MAX_CONTACT_NODES + 1) as u32, core::ptr::null(), 0, 0, 1.0, 0.0, core::ptr::null_mut(), core::ptr::null_mut()) },
            -1
        );
        prop_assert_eq!(
            unsafe { contact_sheaf_se2_step_f32(nodes.as_mut_ptr(), 1, core::ptr::null(), 1, 0, 1.0, 0.0, core::ptr::null_mut(), core::ptr::null_mut()) },
            -1
        );
        prop_assert_eq!(
            unsafe { contact_sheaf_se2_step_f32(nodes.as_mut_ptr(), 1, edges.as_ptr(), (MAX_CONTACT_EDGES + 1) as u32, 0, 1.0, 0.0, core::ptr::null_mut(), core::ptr::null_mut()) },
            -1
        );
        prop_assert_eq!(
            unsafe { contact_sheaf_se2_step_f32(nodes.as_mut_ptr(), 1, core::ptr::null(), 0, 999, 1.0, 0.0, core::ptr::null_mut(), core::ptr::null_mut()) },
            -1
        );
        prop_assert_eq!(
            unsafe { contact_sheaf_se2_step_f32(nodes.as_mut_ptr(), 1, core::ptr::null(), 0, 0, bad32, 0.0, core::ptr::null_mut(), core::ptr::null_mut()) },
            -1
        );
        prop_assert_eq!(
            unsafe { continuity_clutter_filter_f32(core::ptr::null(), buf16.as_ptr(), core::ptr::null_mut(), core::ptr::null_mut(), 16, 0.1) },
            -1
        );
        prop_assert_eq!(
            unsafe { continuity_clutter_filter_f32(buf16.as_ptr(), buf16.as_ptr(), core::ptr::null_mut(), core::ptr::null_mut(), 0, 0.1) },
            -1
        );
        prop_assert_eq!(
            unsafe { continuity_clutter_filter_f32(buf16.as_ptr(), buf16.as_ptr(), core::ptr::null_mut(), core::ptr::null_mut(), 16, bad32) },
            -1
        );

        // 7. Arena lifecycle null & misaligned pointers are safe no-ops
        unsafe {
            triad_arena_init(core::ptr::null_mut());
            triad_arena_reset(core::ptr::null_mut());
            triad_arena_step(core::ptr::null_mut());
        }
        let mut unaligned_buf = [0u8; 128];
        let raw = unaligned_buf.as_mut_ptr();
        let misaligned = (if (raw as usize).is_multiple_of(64) {
            unsafe { raw.add(1) }
        } else {
            raw
        }) as *mut TriadUniversalArena;
        unsafe {
            triad_arena_init(misaligned);
            triad_arena_reset(misaligned);
            triad_arena_step(misaligned);
        }
    }
}
