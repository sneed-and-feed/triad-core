# triad-core: Proof-Carrying Lie-Group Integration & Discrete Morse Kernel

[![CI Matrix](https://github.com/sneed-and-feed/triad-core/actions/workflows/ci.yml/badge.svg)](https://github.com/sneed-and-feed/triad-core/actions/workflows/ci.yml)
[![Lean 4.36 Formalization](https://img.shields.io/badge/Lean_4.36-0_sorry_%7C_320_Golden_Vectors-00f0ff.svg?style=flat-square)](formalization/TriadCore.lean)
[![Verus + Kani](https://img.shields.io/badge/Verus_97_Verified_%7C_Kani_17%2F17_(34_C--ABI)-00c853.svg?style=flat-square)](rust/triad_verus)
[![Rust no_std](https://img.shields.io/badge/Rust-%23!%5Bno__std%5D_Quad--SIMD-b844ff.svg?style=flat-square)](rust/triad_core_rs)
[![BCM2712 Cache Sim](https://img.shields.io/badge/BCM2712_Cache_Sim-0.0280%25_LLd_Miss_(%3C0.05%25)-ffb800.svg?style=flat-square)](results/bcm2712_cache_receipts.json)
[![License](https://img.shields.io/badge/License-CC0--1.0_Public_Domain-lightgrey.svg?style=flat-square)](LICENSE)

`triad-core` is a deterministic, real-time numerical kernel for invariant-preserving Lie-group integration on $\mathbb{S}^{C-1}$, $\mathrm{SO}(16)$, $\mathrm{SO}(6)$, and $\mathrm{SE}(2)$, paired with 32D `PathionQ88` fixed-point algebra and causal 3-point discrete Morse outlier gating inside `< 874 KB` (`894,912 B` / `873.94 KB`, `24` cache-line-aligned partitions) of 64-byte-aligned static SRAM with `0` dynamic heap allocations, a `0.0280%` (`0.02797%` exact) simulated LLd miss rate in a 50M-reference cache simulation against Broadcom BCM2712 geometry (not measured on physical Raspberry Pi 5 hardware), machine-checked **Lean 4.36** proofs (`0 sorry`, plus zero-Mathlib `formalization_constructive/` exporting `320` golden vectors), **Verus** unbounded fixed-point proofs (`97 verified, 0 errors`, `320/320` compiled parity), **Kani CBMC** C-ABI verification (`17/17` harnesses across all `34/34` exported C-ABI symbols), and Tier 1 Rust assurance (`#![forbid(unsafe_code)]` safe core, `17` unit + `17` PBT invariants, `34/34` Miri `0` UB, and `8/8` mutation kill rate).

- **Zero External Dependencies in Core & Studio**: `#![no_std]` Rust (`rust/triad_core_rs`: `#![forbid(unsafe_code)]` `src/safe_core.rs`, isolated `src/simd.rs`, thin defensive C-ABI shims in `src/lib.rs`, `#[cfg(kani)]` harnesses in `src/kani_c_abi.rs`), freestanding ANSI C99/C11 (`include/triad_core.h`), and the single-file offline HTML5 3D Canvas & Telemetry Studio (`studio/triad_core_studio.html`) require zero third-party runtime crates, allocators, or network calls.
- **`numpy`-Only Python Interface**: `TriadCoreEngine(backend="auto")` dispatches automatically via zero-copy `ctypes` to the compiled Rust SIMD C-ABI shared library (`17.16x` geometric-mean speedup over vectorized NumPy, up to `56.00x`), with a pure-NumPy reference oracle fallback.

---

## Table of Contents

- [1. System Architecture](#1-system-architecture)
- [2. Machine-Checked Lean 4 Formalization (Theorems 2.1 to 2.11)](#2-machine-checked-lean-4-formalization-theorems-21-to-211)
- [3. Mathematical Specification & 25-Symbol C-ABI Surface](#3-mathematical-specification--25-symbol-c-abi-surface)
- [4. Quad-Target SIMD Dispatch & Precision Guarantees](#4-quad-target-simd-dispatch--precision-guarantees)
- [5. Broadcom BCM2712 Cache Simulation & Binary Allocator Audit](#5-broadcom-bcm2712-cache-simulation--binary-allocator-audit)
- [6. Authentic Benchmarks: Operator Latency & Six-Vertical Equivalence](#6-authentic-benchmarks-operator-latency--six-vertical-equivalence)
- [7. Zero-Install HTML5 3D Canvas & Telemetry Studio](#7-zero-install-html5-3d-canvas--telemetry-studio)
- [8. Quickstart Examples (Python, C99/C11, Rust)](#8-quickstart-examples-python-c99c11-rust)
- [9. Reproducibility & Verification Suite](#9-reproducibility--verification-suite)
- [10. Repository Layout, Citation & License](#10-repository-layout-citation--license)

---

## 1. System Architecture

Real-time state estimation, robotic contact control, anisotropic continuum mechanics, and high-rate sensor triage repeatedly fail in production due to two coupled hazards: numerical drift off nonlinear manifolds (unit spheres, orthogonal groups, unilateral contact cones) and transient sensor impulses (optical glints, telemetry spikes, quote-flicker bursts) corrupting downstream integrators. `triad-core` eliminates both failure modes inside a single cache-resident static memory arena backed end-to-end by formal proofs.

```mermaid
flowchart TB
    subgraph L1["1. Formal Proof Layer (formalization/TriadCore.lean, 1,198 LOC)"]
        P1["Theorems 2.1 - 2.6: so(C) Skew Triad, Tie-Breaking, RoPE & 16-Step Cascade"]
        P2["Theorems 2.7 - 2.9: SO(6) Kelvin-Mandel Lift, 3-Point Morse & MHD/MRxMHD Laws"]
        P3["Theorems 2.10a - 2.11: Rank-2 so(n) Cayley Rotor, SE(2) Moreau & 894,912 B SRAM"]
    end

    subgraph L2["2. Zero-Allocation Tier-1 Kernel (rust/triad_core_rs, #![no_std], Miri 0-UB)"]
        A1["safe_core.rs (#![forbid(unsafe_code)]) + TriadUniversalArena: 894,912 B (0 Heap Allocs)"]
        S1["Isolated Quad-Target SIMD (simd.rs): AVX2+FMA / SSE2 | NEON+FMA | wasm32 simd128 | Scalar"]
    end

    subgraph L3["3. Polyglot ABI Surface (25 Exported C-ABI Symbols)"]
        B1["ANSI C99 / C11 / C++17 Header (rust/triad_core_rs/include/triad_core.h)"]
        B2["Python Zero-Copy ctypes & NumPy Oracle (triad_core.TriadCoreEngine / NativeTriadArena)"]
        B3["Freestanding WebAssembly Target (wasm32-unknown-unknown)"]
    end

    subgraph L4["4. Applications & Interactive Studio"]
        V1["6 Real-Time Engineering Verticals (EO/IR, SE(2) Contact, LOB, SO(6), Seismic, MHD)"]
        U1["Zero-Install HTML5 3D Canvas & Telemetry Studio (studio/triad_core_studio.html)"]
    end

    P1 --> A1
    P2 --> A1
    P3 --> A1
    A1 --> S1
    S1 --> B1
    S1 --> B2
    S1 --> B3
    B1 --> V1
    B2 --> V1
    B3 --> U1
    V1 --> U1
```

---

## 2. Machine-Checked Lean 4 Formalization (Theorems 2.1 to 2.11)

Every invariant enforced at runtime by the `#![no_std]` Rust SIMD kernel corresponds 1-for-1 to a machine-checked theorem in [`formalization/TriadCore.lean`](formalization/TriadCore.lean) (`1,198` LOC, `0 sorry`, standard Lean 4 kernel axioms only):

| Theorem | Lean 4 Identifiers | Formalized Mathematical Statement | Runtime Guarantee |
| :--- | :--- | :--- | :--- |
| Thm 2.1 | `skew_triad_swap_neg`, `skew_triad_self_zero` | $S(W, i, c_2, c_1) = -S(W, i, c_1, c_2)$ and $S(W, i, c, c) = 0$ | Exact $\mathfrak{so}(C)$ antisymmetry & zero self-action |
| Thm 2.2 | `occlusion_triad_breaks_symmetric_tie` | $\ell_{\mathrm{post}}(c_1) - \ell_{\mathrm{post}}(c_2) = 2\beta\alpha(W(i_0, c_2, c_1) - W(i_0, c_1, c_2))$ | Deterministic symmetric collision resolution |
| Thm 2.3 | `triad_readout_energy_conservation`, `triad_tangent_step_pythagorean` | $\langle v, B(W, u, v) \rangle = 0$ and $\lVert v + \gamma B(W, u, v) \rVert^2 = \lVert v \rVert^2 + \gamma^2 \lVert B(W, u, v) \rVert^2$ | Pointwise tangent orthogonality & Pythagorean step |
| Thm 2.4 | `triad_step0_baseline_homotopy` | $W = 0 \implies \ell_{\mathrm{post}} = \ell_{\mathrm{base}}$ | Exact zero-perturbation baseline homotopy |
| Thm 2.5 | `rope2d_medoid_relative_invariance`, `rope2d_arithmetic_norm_lt` | Translational invariance of 2D axial RoPE inner products & strict patch-mean attenuation | Distortion-free 2D relative phase coherence |
| Thm 2.6 | `triad_multistep_spherical_invariance`, `triad_multistep_step0_homotopy` | $\lVert v_{16} \rVert^2 = \lVert v_0 \rVert^2$ across unrolled spherical retraction cascades | `0.000e+00` multi-step radial norm drift |
| Thm 2.7a-c | `kelvinMandelLift6_dipRotation3`, `elasticEnergy6_rotateStiffness6`, `so6_stiffness_preserves_pos_def`, `so6_stiffness_trace_conservation` | $\mathrm{SO}(3) \to \mathrm{SO}(6)$ isometric lift preserving strain energy, positive-definiteness, and $\mathrm{Tr}(M C M^\top) = \mathrm{Tr}(C)$ | `<= 1.14e-13` trace residual in `f64` |
| Thm 2.7d-f | `morseImpulse_iff_strict_extremum`, `morse_rejects_monotone_ramp`, `morse_shields_impulse_spike` | $(v_t - v_{t-1})(v_t - v_{t+1}) > 0$ isolates strict local extrema while passing monotone steps | 100% single-sample glint rejection (1-sample deferral) |
| Thm 2.8 | `cross3_eq_triadOperator`, `mhd_euler_force_balance_bijection`, `mhd_flux_surface_confinement_iff` | $\mathbf{J} \times \mathbf{B} = B(W_{\mathrm{LC}}, \mathbf{J}, \mathbf{B}) = \nabla p \implies \langle \mathbf{B}, \nabla p \rangle = 0$ | Exact magnetic flux-surface tangency |
| Thm 2.9 | `sub_alfvenic_beltrami_homotopy_zero_flow`, `beltrami_cross_helicity_collinear_lorentz_vanishes`, `mrxmhd_flow_bernoulli_jump_conservation`, `kam_admissible_implies_nonresonant` | $\lbrack\!\lbrack p + \tfrac{1}{2}(1 + M^2)B^2 \rbrack\!\rbrack = 0$, sub-Alfvénic ellipticity $1 - M^2 > 0$, and Diophantine KAM gap | Interface Bernoulli head conservation & KAM stability |
| Thm 2.10a | `cayley_rank2_orthogonality_nd`, `skewWedge_gram_schmidt`, `cayley_rank2_orthogonality` | $R(\Omega) = (I - \Omega)^{-1}(I + \Omega)$ satisfies $R(\Omega)^\top R(\Omega) = I_n$ and $\lVert R(\Omega)x \rVert^2 = \lVert x \rVert^2$ for all $n$ | Closed-form $O(n)$ exact $\mathrm{SO}(n)$ rotor update |
| Thm 2.10b | `contact_sheaf_moreau_projection`, `contact_sheaf_non_penetration_invariant` | Unilateral Moreau projection enforces normal coboundary $\delta v_n \ge 0$ and preserves tangential slip | Zero rigid-body normal interpenetration |
| Thm 2.11 | `sram_arena_layout_verified`, `sram_arena_cacheline_disjoint_and_bounded` | 24 contiguous, pairwise disjoint, 64B-aligned partitions summing to $894,912\text{ B} \le 1,258,291\text{ B}$ | Zero cache-line aliasing inside `2.0 MB` L3 SRAM |

---

## 3. Mathematical Specification & 25-Symbol C-ABI Surface

### Core Operator Equations

#### 1. Skew-Symmetric Bilinear Triad & Spherical Retraction ($\mathfrak{so}(C)$ on $\mathbb{S}^{C-1}$)

Given mode weights $u \in \mathbb{R}^C$, state $v \in \mathbb{R}^C$, and 3-tensor $W \in \mathbb{R}^{C \times C \times C}$, the skew-symmetrized triad vector is pointwise orthogonal to $v$ and retracts onto the exact initial sphere radius:

```math
B_{W,k}(u, v) = \sum_{i=1}^C \sum_{j=1}^C u_i v_j (W_{i,j,k} - W_{i,k,j}), \quad \langle v, B_W(u, v) \rangle = 0, \quad v_{\mathrm{next}} = \lVert v \rVert_2 \frac{v + \gamma B_W(u, v)}{\lVert v + \gamma B_W(u, v) \rVert_2}
```

#### 2. Arbitrary-Dimension Rank-2 $\mathfrak{so}(n)$ Cayley Rotor

For any non-collinear generator pair $u, v \in \mathbb{R}^n \setminus \lbrace 0 \rbrace$ with unit vectors $\hat u = u / \lVert u \rVert$ and $\hat v = v / \lVert v \rVert$, two-pass Gram-Schmidt wedge orthonormalization forms $w = \hat v - \langle \hat u, \hat v \rangle \hat u$ and $\hat w = w / \lVert w \rVert$ with effective scale $\alpha_{\mathrm{eff}} = \alpha \lVert w \rVert$. The Rank-2 Cayley transform evaluates in $O(n)$ operations without matrix inversion:

```math
R(\Omega) = (I - \Omega)^{-1}(I + \Omega), \quad \Omega = \alpha (\hat u \hat v^\top - \hat v \hat u^\top) = \alpha_{\mathrm{eff}} (\hat u \hat w^\top - \hat w \hat u^\top) \in \mathfrak{so}(n)
```

#### 3. Beltrami Exterior-Curl Salience, 256-Sample Stack MAD & Causal 3-Point Discrete Morse Gate

In 2D frames, clamped $3 \times 3$ Sobel exterior-curl salience suppresses low-curvature saturation washouts and thresholds spikes against a deterministic 256-sample Ciura shell-sort Median Absolute Deviation (MAD) floor $\tau_{\mathrm{MAD}} = \mathrm{median}(s) + 5.5 \times 1.4826 \cdot \mathrm{MAD}(s)$. In 1D streams, `morse_gate_step_1d_f32` tracks EWMA innovation variance and defers threshold-exceeding impulses by 1 sample to evaluate:

```math
I_{\mathrm{Morse}}(v_{t-1}, v_t, v_{t+1}) = (v_t - v_{t-1})(v_t - v_{t+1})
```

#### 4. $\mathrm{SO}(6)$ Kelvin-Mandel Stiffness Lift & $\mathrm{SE}(2)$ Moreau Contact Sheaf

Spatial rotations $Q \in \mathrm{SO}(3)$ lift isometrically to $M(Q) \in \mathrm{SO}(6)$ to conjugate symmetric $6 \times 6$ stiffness tensors while conserving trace, and planar contact graphs $G = (V, E)$ enforce unilateral Moreau normal non-penetration alongside complementary temporal change masks (`mask_clock` and `mask_nope` separated at threshold $\tau$):

```math
C_{\mathrm{rot}} = M(Q)\,C_{\mathrm{base}}\,M(Q)^\top, \quad \mathrm{Tr}(C_{\mathrm{rot}}) = \mathrm{Tr}(C_{\mathrm{base}}), \quad \delta v_n(e) = \langle \mathbf n_e, \Delta \mathbf v_e \rangle \ge 0
```

### Complete 25-Symbol C-ABI Export Table

All 25 `extern "C"` symbols (`17` canonical stepping and lifecycle functions + `8` domain-native aliases) are declared in [`rust/triad_core_rs/include/triad_core.h`](rust/triad_core_rs/include/triad_core.h) and verified at load time by `triad_core._native`:

| Group | Canonical C-ABI Symbol | Domain-Native C-ABI Alias | Return & Arity | Summary |
| :--- | :--- | :--- | :--- | :--- |
| Op 1: Skew Triad | `skew_triad_step_f32` | `so_skew_tiebreaker_f32` | `int32_t` (6 args) | Single-step $\mathfrak{so}(C)$ triad update + spherical retraction (`dim` in `1..64`) |
| Op 2: Cascade | `slow_fast_cascade_k16_f32` | `spherical_cascade_integrator_f32` | `int32_t` (7 args) | Up to 16 unrolled spherical triad substeps in $\mathbb{R}^{16}$ with `0.0` radial drift |
| Op 3: Cayley Rotor | `cayley_rotor_so16_step_f32` | `cayley_attitude_update_f32` | `int32_t` (7 args) | Coordinate-plane Rank-2 $\mathrm{SO}(16)$ Cayley rotor + optional $16 \times 16$ matrix output |
| Op 3: Vector Wedge | `cayley_rotor_so16_vectors_f32` | *(canonical only)* | `int32_t` (6 args) | Arbitrary non-zero vector-pair Rank-2 $\mathrm{SO}(16)$ Cayley rotor via Gram-Schmidt wedge |
| Op 4: Stack MAD | `compute_spatial_mad_floor_256_c` | *(canonical only)* | `float` (3 args) | 256-sample strided stack Ciura shell-sort MAD floor (`median + 5.5 * 1.4826 * MAD`) |
| Op 4: 2D Morse Gate | `beltrami_morse_gate_f32` | `morse_innovation_gate_f32` | `int32_t` (8 args) | Reentrant 2D Sobel exterior curl, washout suppression, MAD floor & binary spike mask |
| Op 4: 1D Morse Gate | `morse_gate_step_1d_f32` | *(canonical only)* | `int32_t` (3 args) | Stateful 1D EWMA $\chi^2$ innovation gate with 1-sample causal deferral (`TriadMorseState`) |
| Op 5: Stiffness (`f32`) | `kelvin_mandel_so6_rotor_f32` | `anisotropic_stiffness_rotor_f32` | `int32_t` (5 args) | $\mathrm{SO}(3) \to \mathrm{SO}(6)$ Kelvin-Mandel lift + $6 \times 6$ stiffness conjugation in `f32` |
| Op 5: Stiffness (`f64`) | `kelvin_mandel_so6_rotor_f64` | `anisotropic_stiffness_rotor_f64` | `int32_t` (5 args) | $\mathrm{SO}(3) \to \mathrm{SO}(6)$ Kelvin-Mandel lift + $6 \times 6$ stiffness conjugation in `f64` |
| Op 5: Direct `SO(6)` | `rotate_stiffness_so6_f64` | *(canonical only)* | `int32_t` (4 args) | Direct `f64` conjugation $M C M^\top$ from a prebuilt $6 \times 6$ $\mathrm{SO}(6)$ rotor |
| Op 6: Contact Sheaf | `contact_sheaf_se2_step_f32` | `rigid_contact_coboundary_solver_f32` | `int32_t` (9 args) | $\mathrm{SE}(2)$ contact graph BFS propagation & unilateral Moreau normal projection |
| Op 6: Clutter Filter | `continuity_clutter_filter_f32` | *(canonical only)* | `int32_t` (6 args) | Complementary temporal change masks (`mask_clock` / `mask_nope`) via SIMD thresholding |
| Arena Lifecycle | `triad_arena_size_bytes` | *(canonical only)* | `size_t` (0 args) | Returns compile-time verified `sizeof(TriadUniversalArena)` (`894,912` bytes) |
| Arena Lifecycle | `triad_arena_init` | *(canonical only)* | `void` (1 arg) | In-place zero-initialization + identity $\mathrm{SO}(3)$/$\mathrm{SO}(6)$/$\mathrm{SO}(16)$ operators |
| Arena Lifecycle | `triad_arena_reset` | *(canonical only)* | `void` (1 arg) | Resets counters, `TriadMorseState`, and identity operators without reallocating |
| Arena Lifecycle | `triad_arena_step` | *(canonical only)* | `void` (1 arg) | Advances `step_counter`, 8-frame `ring_head`, and `telemetry.execution_cycles` |
| Arena Lifecycle | `triad_arena_global` | `triad_universal_arena_global` | `TriadUniversalArena*` (0 args) | Returns pointer to the static 64-byte-aligned process-global arena |

---

## 4. Quad-Target SIMD Dispatch & Precision Guarantees

`rust/triad_core_rs` compiles under `#![no_std]` with hardware-accelerated SIMD paths across four instruction-set families:

1. **`x86_64` Runtime CPUID AVX2 + FMA with SSE2 Baseline**:
   Uses a `#![no_std]` lock-free `AtomicU8`-cached `CPUID` + `_xgetbv(0)` probe (`has_avx2_fma()`) verifying both CPU feature bits (`AVX`, `AVX2`, `FMA`, `OSXSAVE`) and OS XMM/YMM register context-save support (`XCR0 & 0b110 == 0b110`) before dispatching 8-lane 256-bit fused multiply-add intrinsics (`_mm256_fmadd_ps`, `_mm256_sub_ps`), falling back cleanly to 4-lane 128-bit SSE2 (`_mm_add_ps`, `_mm_mul_ps`, `_mm_sqrt_ss`, `_mm_sqrt_sd`).
2. **`aarch64` ARMv8-A NEON + Hardware FMA**:
   Executes 128-bit vector pipelines (`vfmaq_f32`, `vsubq_f32`, `vcgtq_f32`, `vsqrtq_f32`, `vsqrtq_f64`) tuned for Cortex-A76 and Apple Silicon cores.
3. **`wasm32` WebAssembly `simd128`**:
   Compiles freestanding `wasm32-unknown-unknown` 128-bit vector instructions (`f32x4_mul`, `f32x4_add`, `f32x4_sqrt`, `f64x2_sqrt`, `i32x4_bitmask`) with zero WASI or JS allocator imports.
4. **Portable `#![no_std]` Scalar Fallback**:
   Provides subnormal-safe IEEE-754 elementary functions (`< 1 ULP` Newton-Raphson `fast_sqrt_scalar_f32` / `fast_sqrt_scalar_f64` and `fast_ln`), two-pass Kahan-compensated tangent orthogonalization, and active-coordinate IEEE-754 ULP spherical polishing that preserves exact zero coordinates.

---

## 5. Broadcom BCM2712 Cache Simulation & Binary Allocator Audit

`TriadUniversalArena` is partitioned into **24 contiguous, 64-byte-aligned sub-buffers** (`13,983` cache lines, `894,912 B` = `873.94 KB`), occupying `42.67%` of the `2.0 MB` shared L3 SRAM slice modeled for the Broadcom BCM2712 SoC (Raspberry Pi 5, quad ARM Cortex-A76 at 2.4 GHz).

Running [`scripts/verify_bcm2712_arena.py`](scripts/verify_bcm2712_arena.py) executes a `50,000,000`-reference set-associative LRU cache simulation against Broadcom BCM2712 Cortex-A76 cache geometry ([`results/bcm2712_cache_receipts.json`](results/bcm2712_cache_receipts.json); analytical trace simulation against BCM2712 geometry, not measured on physical Raspberry Pi 5 hardware):

| Cache Level / Audit Gate | Geometry / Scope | Simulated / Static-Audit Result | Target / Bound |
| :--- | :--- | :--- | :--- |
| Static Arena Footprint | `TriadUniversalArena` (`align(64)`) | `894,912 B` (`873.94 KB`, `24` partitions, `13,983` lines) | `<= 1,258,291 B` (Thm 2.11) |
| L1d Data Cache (Sim) | `64 KB` (`4-way`, `256` sets, `64 B` line) | `93.37%` simulated hit rate (`46,687,438` hits / `3,312,562` misses) | Working vectors + stack MAD |
| L2 Private Cache (Sim) | `512 KB` (`8-way`, `1,024` sets, `64 B` line) | `72.39%` simulated hit rate (`2,398,090` hits / `914,472` misses) | Spatial tiles + tensor slices |
| L3 Shared LLd Cache (Sim) | `2.0 MB` (`16-way`, `2,048` sets, `64 B` line) | `98.47%` simulated hit rate (`900,489` hits / `13,983` cold misses, `0` evictions) | `0` capacity/conflict misses |
| Simulated Overall LLd Miss Rate | External LPDDR4X traffic (`50M`-ref cache sim) | `0.0280%` (`0.02797%` exact across `50,000,000` simulated refs) | `< 0.05%` (**PASS**) |
| Binary Symbol & Import Audit | PE (`.dll`), ELF (`.so`), Mach-O (`.dylib`) | `25` C-ABI symbols exported; `0` heap allocator imports | `0` `malloc`/`free`/`__rust_alloc` (**PASS**) |

---

## 6. Authentic Benchmarks: Operator Latency & Six-Vertical Equivalence

All figures below are generated reproducibly by `triad-benchmark` (`triad_core/benchmark.py`) and archived in [`results/triad_core_audit_summary.json`](results/triad_core_audit_summary.json).

### Operator Microbenchmarks (`50` Timed Trials After `10` Warmups)

Native `#![no_std]` Rust SIMD C-ABI execution via `ctypes` achieves a **`17.16x` geometric-mean speedup** over vectorized `float64`/`float32` NumPy reference operators (up to `56.00x`):

| Operator Kernel | Workload Geometry | Native Rust SIMD Median (`p95`) | Native Throughput | Vectorized NumPy Median (`p95`) | Speedup |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `01_skew_triad_step` | 16D bilinear triad + spherical retraction ($16^3$ `W`) | `7.03 µs` (`13.86 µs`) | `142,317 ops/s` | `99.30 µs` (`153.64 µs`) | `14.13x` |
| `02_slow_fast_cascade_k16` | 16-step unrolled spherical cascade in $\mathbb{R}^{16}$ ($16^3$ `W`) | `8.01 µs` (`13.40 µs`) | `124,883 ops/s` | `404.12 µs` (`708.65 µs`) | `50.47x` |
| `03_cayley_rotor_so16_step` | Online Rank-2 $\mathrm{SO}(16)$ Cayley rotor + vector update | `2.07 µs` (`3.53 µs`) | `483,793 ops/s` | `11.97 µs` (`21.27 µs`) | `5.79x` |
| `04_beltrami_morse_gate_2d` | $128 \times 128$ Sobel curl + washout + 256-sample MAD | `80.67 µs` (`123.21 µs`) | `12,397 ops/s` | `1,096.92 µs` (`1,601.10 µs`) | `13.60x` |
| `05_kelvin_mandel_so6_rotor_f64` | $\mathrm{SO}(3) \to \mathrm{SO}(6)$ lift + $6 \times 6$ stiffness conjugation (`f64`) | `3.03 µs` (`4.71 µs`) | `329,924 ops/s` | `24.60 µs` (`46.82 µs`) | `8.12x` |
| `06_contact_sheaf_se2_step` | $\mathrm{SE}(2)$ Moreau contact coboundary (16 nodes, 24 edges) | `2.82 µs` (`4.32 µs`) | `355,161 ops/s` | `157.66 µs` (`273.95 µs`) | `56.00x` |
| Geometric Mean | All 6 proof-carrying operator families | — | — | — | `17.16x` |

### Six-Vertical Functional Equivalence Suite (`20 dB` SNR Blind Noise + `15%` Glints)

| Vertical ID | Engineering Workload | Authentic Native Kernel Metrics | Status |
| :--- | :--- | :--- | :--- |
| `01_eoir_optical_tracking` | EO/IR optical tracking under blind noise & glints | `0` track-ID swaps, `1,521 / 1,521` (`100%`) glints quarantined, `142,473.1 FPS` | PASS |
| `02_se2_robotic_contact_csp` | $\mathrm{SE}(2)$ rigid contact sheaf & online $\mathfrak{so}(16)$ Cayley rotor | `0.0` normal penetration (`3.35e-07` angled `f32`), `5.10e-07` slip error, `0.0` Cayley drift | PASS |
| `03_lob_microstructure_spoofing` | Level-3 limit order book quote-stuffing & tie-breaking | `7,500 / 7,500` (`100%`) flicker bursts suppressed, `0` false positives / `42,500` clean ticks | PASS |
| `04_anisotropic_so6_michell_ebe` | Anisotropic $\mathrm{SO}(6)$ Kelvin-Mandel rotor & checkerboard filter | `2.84e-14` `f64` trace residual (`<= 1.14e-13` bound), `100%` checkerboard suppression | PASS |
| `05_seismic_eew_morse_picker` | Seismic early-warning P-wave picking under glare spikes | `0` false triggers across `1,000 / 1,000` spikes rejected, P-wave confirmed (`1`-sample delay) | PASS |
| `06_beltrami_mhd_flux_confinement` | 3D Beltrami MHD magnetic flux confinement (`5,000` evals) | `1.67e-16` pointwise tangency residual (`<= 1.0e-08`), `5.96e-08` radial flux escape | PASS |

---

## 7. Zero-Install HTML5 3D Canvas & Telemetry Studio

[`studio/triad_core_studio.html`](studio/triad_core_studio.html) is a standalone, single-file offline **Zero-Install HTML5 3D Canvas & Telemetry Studio** running in any modern browser over `file://` with zero external scripts, fonts, or network requests:

- **Live `894,912 B` Typed-Array Arena**: Allocates the exact 24-partition `ArrayBuffer(894912)` layout in JavaScript and steps all six operators in real time with keyboard shortcuts (`1`–`6` vertical switchboard, `Space` play/pause, `S` single-step, `R` deterministic seed reset).
- **Synchronized High-DPI 4-Quad Viewports**: Interactive pointer-orbit 3D geometry projection (Viewport 1), live invariant/residual trace history (Viewport 2), 3-point discrete Morse innovation & KAM/coercivity spectrum (Viewport 3), and Lie-algebra / $\mathrm{SO}(6)$ / $\mathrm{SO}(16)$ operator matrix heatmaps (Viewport 4).
- **1-Click Verified Artifacts**: Exports live JSON verification receipts (`.json`) and an ABI-exact copy of `triad_core.h` (`.h`, tested in CI for 100% parity against `rust/triad_core_rs/include/triad_core.h`).

---

## 8. Quickstart Examples (Python, C99/C11, Rust)

See [`docs/INTEGRATION_GUIDE.md`](docs/INTEGRATION_GUIDE.md) for complete API specifications, memory-map tables, and deployment patterns.

### Python (`TriadCoreEngine` & Zero-Copy `NativeTriadArena`)

```python
import numpy as np
from triad_core import ContactEdge, ContactNode, NativeTriadArena, TriadCoreEngine

engine = TriadCoreEngine(backend="auto")  # Dispatches to Rust SIMD C-ABI when compiled

# 1. Spherical triad step + 16-step unrolled cascade on S^15
u = np.full(16, 0.25, dtype=np.float32)
v = np.zeros(16, dtype=np.float32)
v[0] = 1.0
v_step = engine.so_skew_tiebreaker(u, v, dt=0.016)
v_casc = engine.spherical_cascade_integrator(u, v_step, k_steps=16)

# 2. Arbitrary-vector Rank-2 SO(16) Cayley rotor (Gram-Schmidt wedge)
u_gen = np.linspace(0.1, 1.6, 16, dtype=np.float32)
v_gen = np.linspace(-0.8, 0.7, 16, dtype=np.float32)
v_rot, R16 = engine.cayley_rotor_so16_vectors(u_gen, v_gen, alpha=0.35, v_in=v_casc)

# 3. SE(2) unilateral Moreau contact projection (normal clamped, tangential slip preserved)
nodes = [ContactNode(1, is_fixed=False), ContactNode(2, is_fixed=True)]
edges = [ContactEdge(1, 2, normal_x=1.0, normal_y=0.0, is_active=True)]
dx_proj, dy_proj, info = engine.rigid_contact_coboundary_solver(1, dx=1.0, dy=2.5, nodes=nodes, edges=edges)
assert dx_proj == 0.0 and abs(dy_proj - 2.5) < 1e-6

# 4. Isolated 64-byte-aligned 894,912 B SRAM arena + full 11-theorem numerical audit
arena = NativeTriadArena(use_global=False)
assert arena.address % 64 == 0 and arena.spatial_input.shape == (128, 128)
audit = engine.verify_formal_theorems()
assert audit["all_passed"]
```

### ANSI C99 / C11 (`include/triad_core.h`)

```c
#include <stdio.h>
#include "triad_core.h"

/* 64-byte-aligned static BSS allocation (894,912 B, zero stack pressure, zero malloc) */
static TRIAD_ALIGN64 TriadUniversalArena g_arena;

int main(void) {
    TRIAD_ALIGN64 float u[16] = {0};
    TRIAD_ALIGN64 float v[16] = {0};
    TRIAD_ALIGN64 float v_out[16] = {0};
    float radial_drift = 0.0f;
    float norm_drift = 0.0f;

    triad_arena_init(&g_arena);
    v[0] = 1.0f;
    for (int i = 0; i < 16; ++i) u[i] = 0.25f;

    so_skew_tiebreaker_f32(u, v, NULL, 16, 0.016f, v_out);
    spherical_cascade_integrator_f32(u, v_out, NULL, 16, 0.016f, v_out, &radial_drift);
    cayley_attitude_update_f32(0, 3, 0.25f, v_out, v_out, g_arena.rotor_so16_r, &norm_drift);

    printf("Arena: %zu B | Cascade drift: %.3e | Cayley drift: %.3e\n",
           triad_arena_size_bytes(), radial_drift, norm_drift);
    return 0;
}
```

### Bare-Metal `#![no_std]` Rust (`rust/triad_core_rs`)

```rust
#![no_std]
use triad_core_rs::{triad_arena_global, TriadUniversalArena};

pub fn embedded_step(u: &[f32; 16], v: &mut [f32; 16]) -> Result<f32, i32> {
    let arena: &mut TriadUniversalArena = unsafe { &mut *triad_arena_global() };
    let rc1 = arena.so_skew_tiebreaker_f32(u, v, 0.016);
    if rc1 != 0 { return Err(rc1); }
    let rc2 = arena.slow_fast_cascade_k16_f32(u, v, 0.016);
    if rc2 != 0 { return Err(rc2); }
    Ok(arena.last_radial_drift)
}
```

---

## 9. Reproducibility & Verification Suite

Run every verification gate locally from a clean checkout:

```bash
# 1. Machine-checked Lean 4.36 proofs (0 sorry, 0 warnings) + zero-Mathlib constructive golden vectors
(cd formalization && lake exe cache get && lake build)
(cd formalization_constructive && lake build && lake exe export_triad_vectors ../results/triad_golden_vectors.json)

# 2. Verus unbounded fixed-point proofs (97 verified, 0 errors) + compiled 320-vector parity
bash scripts/run_triad_verus.sh

# 3. Exhaustive C-ABI Kani CBMC harnesses (17/17 covering all 34/34 symbols in triad_core.h)
cargo kani --manifest-path rust/triad_core_rs/Cargo.toml

# 4. Rust Quad-SIMD release build, unit + theorem PBT tests (17 lib + 17 PBT), Miri 0-UB & WASM32 check
cargo test --manifest-path rust/triad_core_rs/Cargo.toml --release
cargo +nightly miri test --manifest-path rust/triad_core_rs/Cargo.toml --lib
cargo +nightly miri test --manifest-path rust/triad_core_rs/Cargo.toml --test pbt_invariants
cargo build --manifest-path rust/triad_core_rs/Cargo.toml --no-default-features --release
cargo check --manifest-path rust/triad_core_rs/Cargo.toml --target wasm32-unknown-unknown --no-default-features

# 5. Editable Python install & strict native C-ABI parity test suite (25 tests)
pip install -e ".[dev]"
TRIAD_REQUIRE_NATIVE=1 pytest tests/test_triad_core.py -v

# 6. Re-verify 6-vertical benchmarks, 50M-ref BCM2712 cache simulation & 22-rule GFM/KaTeX audit
triad-benchmark --no-write
python scripts/verify_bcm2712_arena.py --no-write
python scripts/audit_gfm_math.py README.md docs/INTEGRATION_GUIDE.md
```

---

## 10. Repository Layout, Citation & License

```text
triad-core/
├── .github/workflows/ci.yml           # Cross-platform Lean 4, Rust, WASM, C-ABI & pytest CI
├── docs/INTEGRATION_GUIDE.md          # Complete C99/C11, #![no_std] Rust & Python FFI manual
├── formalization/TriadCore.lean       # Machine-checked Lean 4.36 formalization (0 sorry, 0 warnings)
├── formalization_constructive/        # Zero-Mathlib Lean 4.36 fixed-point proofs & 320-vector exporter
├── results/
│   ├── bcm2712_cache_receipts.json    # 50M-ref BCM2712 cache simulation & binary audit
│   ├── triad_core_audit_summary.json  # 6-vertical equivalence & 50-trial SIMD microbenchmarks
│   └── triad_golden_vectors.json      # 320 deterministic Lean 4.36 golden vectors (PathionQ88 + Morse)
├── rust/
│   ├── triad_core_rs/
│   │   ├── Cargo.toml                 # Zero-runtime-dependency #![no_std] crate manifest
│   │   ├── include/triad_core.h       # Freestanding ANSI C99/C11/C++17 header (34 C-ABI symbols)
│   │   ├── src/lib.rs                 # 894,912 B static arena & hardened C-ABI shell
│   │   ├── src/safe_core.rs           # #![forbid(unsafe_code)] pure safe-Rust operator core
│   │   ├── src/pathion.rs             # 32D PathionQ88 fixed-point Cayley-Dickson algebra
│   │   ├── src/simd.rs                # Isolated Quad-SIMD leaf kernels (AVX2/SSE2/NEON/WASM128)
│   │   ├── src/kani_c_abi.rs          # 17 #[cfg(kani)] CBMC harnesses covering 34/34 C-ABI symbols
│   │   └── tests/pbt_invariants.rs    # 17 Lean-theorem (2.1–2.11) & C-ABI property tests (Miri 0-UB)
│   └── triad_verus/                   # Standalone #![forbid(unsafe_code)] Verus proofs (97 verified)
├── scripts/
│   ├── audit_gfm_math.py              # 22-rule GitHub-Flavored Markdown & KaTeX math linter
│   ├── run_triad_verus.sh             # Verus unbounded proof + 320-vector compiled parity runner
│   └── verify_bcm2712_arena.py        # Set-associative BCM2712 cache simulator & PE/ELF/Mach-O verifier
├── studio/triad_core_studio.html      # Offline Zero-Install HTML5 3D Canvas & Telemetry Studio
├── tests/test_triad_core.py           # Parameterized Python/Native parity & ABI test suite
├── triad_core/
│   ├── __init__.py                    # Public package exports
│   ├── _native.py                     # Thread-safe ctypes C-ABI loader & NativeTriadArena
│   ├── benchmark.py                   # CLI benchmark runner (triad-benchmark)
│   └── operators.py                   # Reference NumPy oracle, TriadCoreEngine & theorem audit
├── CITATION.cff                       # Citation File Format 1.2.0 metadata
├── LICENSE                            # CC0-1.0 Universal Public Domain Dedication
└── pyproject.toml                     # PEP 621 package configuration (numpy-only runtime)
```

### Citation

```bibtex
@software{cohen2026triadcore,
  author  = {Cohen, Noah},
  title   = {triad-core: Proof-Carrying Lie-Group \& Discrete Morse SIMD Kernel},
  year    = {2026},
  version = {0.1.2},
  license = {CC0-1.0},
  url     = {https://github.com/sneed-and-feed/triad-core}
}
```

### License

Dedicated to the public domain under the [Creative Commons CC0 1.0 Universal](LICENSE) dedication (`CC0-1.0`).
