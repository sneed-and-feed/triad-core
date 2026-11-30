# C99/C11, `#![no_std]` Rust & Python FFI Integration Guide

This manual documents how to embed `triad-core` (`v0.1.0`, `CC0-1.0`) into bare-metal firmware, real-time C99/C11/C++17 control loops, WebAssembly modules, and Python/NumPy pipelines.

---

## Table of Contents

- [1. Memory Model: The 894,912 B Static SRAM Arena](#1-memory-model-the-894912-b-static-sram-arena)
- [2. Complete 25-Symbol C-ABI Reference](#2-complete-25-symbol-c-abi-reference)
- [3. Mathematical & Algorithmic Specifications](#3-mathematical--algorithmic-specifications)
- [4. ANSI C99 / C11 / C++17 Integration](#4-ansi-c99--c11--c17-integration)
- [5. Python Integration (`TriadCoreEngine` & `NativeTriadArena`)](#5-python-integration-triadcoreengine--nativetriadarena)
- [6. Bare-Metal & Embedded RTOS `#![no_std]` Rust Integration](#6-bare-metal--embedded-rtos-no_std-rust-integration)
- [7. Broadcom BCM2712 Cache Simulation & Static Binary Audit](#7-broadcom-bcm2712-cache-simulation--static-binary-audit)

---

## 1. Memory Model: The 894,912 B Static SRAM Arena

`triad-core` performs **zero dynamic heap allocations** (`0` calls to `malloc`, `free`, `calloc`, `realloc`, `__rust_alloc`, or `HeapAlloc`). Every operator works either directly on caller-supplied buffers + bounded stack scratch arrays or inside a single 64-byte-aligned `TriadUniversalArena` structure (`894,912 B` = `873.94 KB`, `13,983` cache lines).

Compile-time assertions in both Rust (`rust/triad_core_rs/src/lib.rs`) and ANSI C (`rust/triad_core_rs/include/triad_core.h`), backed by Lean 4 Theorem 2.11 (`sram_arena_layout_verified`), verify that all **24 contiguous partitions** start on 64-byte cache-line boundaries with zero overlap:

| # | Field Name | Element Type & Shape | Offset (Bytes) | Size (Bytes) | Role |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `spatial_input` | `f32[128 * 128]` | `0` | `65,536` | Input 2D sensor frame |
| 2 | `spatial_output` | `f32[128 * 128]` | `65,536` | `65,536` | Filtered 2D output frame |
| 3 | `salience_map` | `f32[128 * 128]` | `131,072` | `65,536` | Clamped Sobel exterior-curl salience |
| 4 | `curl_buffer` | `f32[128 * 128]` | `196,608` | `65,536` | Auxiliary curl workspace |
| 5 | `ring_buffer` | `f32[8 * 128 * 128]` | `262,144` | `524,288` | 8-frame circular temporal ring |
| 6 | `mask_clock` | `u8[128 * 128]` | `786,432` | `16,384` | Above-threshold change mask |
| 7 | `mask_nope` | `u8[128 * 128]` | `802,816` | `16,384` | Complementary stationary mask |
| 8 | `mask_glare` | `u8[128 * 128]` | `819,200` | `16,384` | 2D saturation washout mask |
| 9 | `mask_deferral` | `u8[128 * 128]` | `835,584` | `16,384` | Spatial Morse spike mask |
| 10 | `triad_tensor_w` | `f32[16 * 16 * 16]` | `851,968` | `16,384` | Operator 1 3-mode interaction tensor |
| 11 | `cascade_w_rec` | `f32[16 * 16 * 16]` | `868,352` | `16,384` | Operator 2 recurrent 16-step tensor |
| 12 | `rotor_so16_a` | `f32[16 * 16]` | `884,736` | `1,024` | $\mathfrak{so}(16)$ skew-symmetric generator |
| 13 | `rotor_so16_r` | `f32[16 * 16]` | `885,760` | `1,024` | $\mathrm{SO}(16)$ orthogonal rotor (init $I_{16}$) |
| 14 | `rotor_v_in` | `f32[16]` | `886,784` | `64` | 16D rotor input vector |
| 15 | `rotor_v_out` | `f32[16]` | `886,848` | `64` | 16D rotor output vector |
| 16 | `stiffness_so3_r` | `f32[16]` (`[0..9]` stride 3) | `886,912` | `64` | Padded $3 \times 3$ $\mathrm{SO}(3)$ rotation (init $I_3$) |
| 17 | `stiffness_so6_m` | `f32[48]` (`[0..36]` stride 6) | `886,976` | `192` | Padded $6 \times 6$ $\mathrm{SO}(6)$ lift (init $I_6$) |
| 18 | `stiffness_c_base` | `f32[48]` (`[0..36]` stride 6) | `887,168` | `192` | Base $6 \times 6$ stiffness matrix |
| 19 | `stiffness_c_rot` | `f32[48]` (`[0..36]` stride 6) | `887,360` | `192` | Rotated $6 \times 6$ stiffness matrix |
| 20 | `contact_nodes` | `TriadContactNode[64]` | `887,552` | `3,072` | 64 rigid bodies (`48 B` each) |
| 21 | `contact_edges` | `TriadContactEdge[128]` | `890,624` | `4,096` | 128 contact edges (`32 B` each) |
| 22 | `morse_state` | `TriadMorseState` | `894,720` | `64` | 1D causal Morse innovation state |
| 23 | `telemetry` | `TriadTelemetry` | `894,784` | `64` | Live drift, trace & cycle counters |
| 24 | `step_counter`..`_pad` | Control tail (`64 B`) | `894,848` | `64` | Counters, dimensions & tail padding |

---

## 2. Complete 25-Symbol C-ABI Reference

All 25 exported C-ABI functions (`17` canonical stepping/lifecycle symbols + `8` domain-native aliases) use standard C calling conventions (`extern "C"`). Functions returning `int32_t` return `0` on success (or non-negative `TRIAD_MORSE_*` codes for `morse_gate_step_1d_f32`) and `-1` on null pointers, out-of-range dimensions, aliasing violations, or non-finite (`NaN`/`Inf`) inputs.

| # | C-ABI Function Name | Role | C Signature Summary |
| :--- | :--- | :--- | :--- |
| 1 | `skew_triad_step_f32` | Canonical Op 1 | `(const float *u, const float *v, const float *w, int32_t dim, float gamma, float *v_out) -> int32_t` |
| 2 | `so_skew_tiebreaker_f32` | Alias for #1 | Identical 6-argument signature to `skew_triad_step_f32` |
| 3 | `slow_fast_cascade_k16_f32` | Canonical Op 2 | `(const float *u, const float *v_in, const float *w_rec, int32_t k_steps, float gamma, float *v_out, float *radial_drift_out) -> int32_t` |
| 4 | `spherical_cascade_integrator_f32` | Alias for #3 | Identical 7-argument signature to `slow_fast_cascade_k16_f32` |
| 5 | `cayley_rotor_so16_step_f32` | Canonical Op 3a | `(uint32_t u_idx, uint32_t v_idx, float alpha, const float *v_in, float *v_out, float *r_out, float *norm_drift_out) -> int32_t` |
| 6 | `cayley_attitude_update_f32` | Alias for #5 | Identical 7-argument signature to `cayley_rotor_so16_step_f32` |
| 7 | `cayley_rotor_so16_vectors_f32` | Canonical Op 3b | `(const float *u_vec, const float *v_vec, float alpha, const float *v_in, float *v_out, float *norm_drift_out) -> int32_t` |
| 8 | `compute_spatial_mad_floor_256_c` | Canonical Op 4a | `(const float *salience, const uint8_t *clock_mask, size_t total_pixels) -> float` |
| 9 | `beltrami_morse_gate_f32` | Canonical Op 4b | `(const float *input_frame, const float *prev_frame, const uint8_t *clock_mask, uint32_t width, uint32_t height, float *salience_out, uint8_t *spike_mask_out, float *mad_floor_out) -> int32_t` |
| 10 | `morse_innovation_gate_f32` | Alias for #9 | Identical 8-argument signature to `beltrami_morse_gate_f32` |
| 11 | `morse_gate_step_1d_f32` | Canonical Op 4c | `(TriadMorseState *gate, float observation, uint64_t delta_t_ns) -> int32_t` |
| 12 | `kelvin_mandel_so6_rotor_f32` | Canonical Op 5a | `(const float *r_so3, const float *c_base, float *m_so6_out, float *c_rot_out, float *trace_residual_out) -> int32_t` |
| 13 | `anisotropic_stiffness_rotor_f32` | Alias for #12 | Identical 5-argument signature to `kelvin_mandel_so6_rotor_f32` |
| 14 | `kelvin_mandel_so6_rotor_f64` | Canonical Op 5b | `(const double *r_so3, const double *c_base, double *m_so6_out, double *c_rot_out, double *trace_residual_out) -> int32_t` |
| 15 | `anisotropic_stiffness_rotor_f64` | Alias for #14 | Identical 5-argument signature to `kelvin_mandel_so6_rotor_f64` |
| 16 | `rotate_stiffness_so6_f64` | Canonical Op 5c | `(const double *m_so6, const double *c_base, double *c_rot_out, double *trace_residual_out) -> int32_t` |
| 17 | `contact_sheaf_se2_step_f32` | Canonical Op 6a | `(TriadContactNode *nodes, uint32_t num_nodes, const TriadContactEdge *edges, uint32_t num_edges, uint32_t ego_id, float dx, float dy, float *out_dx, float *out_dy) -> int32_t` |
| 18 | `rigid_contact_coboundary_solver_f32` | Alias for #17 | Identical 9-argument signature to `contact_sheaf_se2_step_f32` |
| 19 | `continuity_clutter_filter_f32` | Canonical Op 6b | `(const float *current, const float *previous, uint8_t *clock_mask, uint8_t *nope_mask, size_t count, float threshold) -> int32_t` |
| 20 | `triad_arena_size_bytes` | Lifecycle | `(void) -> size_t` (returns `894912`) |
| 21 | `triad_arena_init` | Lifecycle | `(TriadUniversalArena *arena) -> void` |
| 22 | `triad_arena_reset` | Lifecycle | `(TriadUniversalArena *arena) -> void` |
| 23 | `triad_arena_step` | Lifecycle | `(TriadUniversalArena *arena) -> void` |
| 24 | `triad_arena_global` | Lifecycle | `(void) -> TriadUniversalArena *` |
| 25 | `triad_universal_arena_global` | Alias for #24 | `(void) -> TriadUniversalArena *` |

---

## 3. Mathematical & Algorithmic Specifications

### A. Skew-Symmetric Bilinear Triad & Tie-Breaker (`skew_triad_step_f32` / `so_skew_tiebreaker_f32`)

For mode weights $u \in \mathbb{R}^C$ and state $v \in \mathbb{R}^C$ (`1 <= C <= 64`), the skew-symmetrized bilinear operator evaluates:

```math
B_{W,k}(u, v) = \sum_{i=1}^C \sum_{j=1}^C u_i v_j (W_{i,j,k} - W_{i,k,j})
```

When `w == NULL`, a cyclic nearest-neighbor antisymmetric generator is applied. Two-pass Kahan-compensated projection enforces exact tangent orthogonality $\langle v, B_W(u, v) \rangle = 0$ (Theorem 2.3), and active-coordinate IEEE-754 ULP spherical polishing retracts the stepped vector onto the exact input norm while preserving zero coordinates. Under symmetric readout collisions, the induced tie-breaking margin is deterministic (Theorem 2.2):

```math
\Delta \ell = \ell_{\mathrm{post}}(c_1) - \ell_{\mathrm{post}}(c_2) = 2 \beta \alpha (W_{i_0, c_2, c_1} - W_{i_0, c_1, c_2})
```

### B. 16-Step Unrolled Spherical Cascade (`slow_fast_cascade_k16_f32` / `spherical_cascade_integrator_f32`)

Precomputes the $16 \times 16$ antisymmetric generator $A = M^\top - M$ once before executing `k_steps` (`1..16`) tangent-retracted substeps in registers, reporting exact norm conservation via `radial_drift_out` (Theorem 2.6):

```math
M_{j,k} = \sum_{i=1}^{16} u_i W_{i,j,k}, \quad A = M^\top - M, \quad \lvert \lVert v_{\mathrm{out}} \rVert_2^2 - \lVert v_{\mathrm{in}} \rVert_2^2 \rvert = 0.0
```

### C. Rank-2 $\mathfrak{so}(16)$ Cayley Rotor (`cayley_rotor_so16_step_f32` / `cayley_rotor_so16_vectors_f32`)

Given unit vectors $\hat u = u / \lVert u \rVert$ and $\hat v = v / \lVert v \rVert$ in $\mathbb{R}^n$, the Rank-2 skew-symmetric generator and exact Cayley transform are:

```math
\Omega = \alpha (\hat u \hat v^\top - \hat v \hat u^\top) \in \mathfrak{so}(n), \quad R(\Omega) = (I - \Omega)^{-1}(I + \Omega)
```

For non-orthogonal input vectors (`cayley_rotor_so16_vectors_f32`), two-pass Gram-Schmidt wedge orthonormalization computes $w = \hat v - \langle \hat u, \hat v \rangle \hat u$ and $\hat w = w / \lVert w \rVert$, yielding closed-form $O(n)$ coefficients without matrix inversion (Theorem 2.10a):

```math
\alpha_{\mathrm{eff}} = \alpha \lVert w \rVert_2, \quad c = \frac{1 - \alpha_{\mathrm{eff}}^2}{1 + \alpha_{\mathrm{eff}}^2}, \quad s = \frac{2\alpha_{\mathrm{eff}}}{1 + \alpha_{\mathrm{eff}}^2}, \quad R(\Omega)^\top R(\Omega) = I_n, \quad \lVert R(\Omega)x \rVert_2 = \lVert x \rVert_2
```

### D. Spatial Beltrami-Morse Gate & 1D Causal Morse Gate (`beltrami_morse_gate_f32` & `morse_gate_step_1d_f32`)

Operator 4 provides two complementary outlier-shielding primitives (Theorem 2.7d-f):

#### 1. 2D Spatial Gate (`beltrami_morse_gate_f32` / `compute_spatial_mad_floor_256_c`)

Evaluates clamped $3 \times 3$ Sobel exterior-curl salience, suppresses saturated low-curvature glare washouts ($p > 0.85$ with directional second-difference curvature $< 0.04$), optionally suppresses static background pixels where $\lvert I_t - I_{t-1} \rvert \le 10^{-6}$, and thresholds spikes against a deterministic 256-sample strided stack Ciura shell-sort MAD floor:

```math
\tau_{\mathrm{MAD}} = \mathrm{median}(s) + 5.5 \times 1.4826 \cdot \mathrm{median}\left(\lvert s_i - \mathrm{median}(s) \rvert\right)
```

#### 2. 1D Stateful Causal Gate (`morse_gate_step_1d_f32`)

Maintains an exponentially weighted moving innovation variance and compares the normalized innovation squared against a timestamp-scaled $\chi^2$ threshold:

```math
\sigma_t^2 \leftarrow 0.95\,\sigma_{t-1}^2 + 0.05\,(v_t - v_{t-1})^2, \quad \mathrm{NIS}(t) = \frac{(v_t - v_{t-1})^2}{\sigma_{t-1}^2} > \chi^2_{\mathrm{thresh}} \cdot \max\!\left(0.5,\, \Phi^{-1}\!\left(1 - \frac{\Delta t}{2\tau_{\mathrm{ref}}}\right)\right)
```

Threshold crossings return `TRIAD_MORSE_PENDING_IMPULSE` (`1`) for 1 sample of causal deferral, after which $(v_t - v_{t-1})(v_t - v_{t+1}) > 0$ quarantines isolated spikes as `TRIAD_MORSE_GLINT_REJECTED` (`3`) while sustained transitions confirm as `TRIAD_MORSE_STEP_MANEUVER` (`2`) and nominal samples return `TRIAD_MORSE_NOMINAL` (`0`).

### E. $\mathrm{SO}(6)$ Kelvin-Mandel Stiffness Rotor (`kelvin_mandel_so6_rotor_f32` / `_f64` & `rotate_stiffness_so6_f64`)

Lifts $Q \in \mathrm{SO}(3)$ via the isometric $\sqrt{2}$-weighted Kelvin-Mandel map $M(Q) \in \mathrm{SO}(6)$ and conjugates $6 \times 6$ symmetric stiffness tensors:

```math
C_{\mathrm{rot}} = M(Q)\,C_{\mathrm{base}}\,M(Q)^\top, \quad \lvert \mathrm{Tr}(C_{\mathrm{rot}}) - \mathrm{Tr}(C_{\mathrm{base}}) \rvert \le 1.14 \times 10^{-13} \text{ (in f64)}
```

When an $\mathrm{SO}(6)$ rotor $M$ has already been constructed, `rotate_stiffness_so6_f64` performs alias-safe $6 \times 6$ conjugation directly (Theorem 2.7a-c).

### F. $\mathrm{SE}(2)$ Contact Sheaf & Temporal Clutter Filter (`contact_sheaf_se2_step_f32` & `continuity_clutter_filter_f32`)

Propagates actuated ego displacement `(dx, dy)` across active contact graph edges (resolved by arbitrary `uint32_t` `node.id` values) and projects normal penetration against fixed obstacles (`is_fixed != 0`) onto the unilateral Moreau half-space while preserving tangential slip (Theorem 2.10b):

```math
\delta v_n(e) = \langle \mathbf n_e, \Delta \mathbf v_e \rangle \ge 0, \quad \Delta \mathbf v_{\mathrm{proj}} = \Delta \mathbf v - \min(0, \langle \mathbf n_e, \Delta \mathbf v \rangle)\,\mathbf n_e
```

For high-rate frame or order-book streams, `continuity_clutter_filter_f32` partitions observations into complementary `uint8` masks (`clock_mask[i] = 1` where $\lvert x_t[i] - x_{t-1}[i] \rvert > \tau$, and `nope_mask[i] = 1 - clock_mask[i]`).

---

## 4. ANSI C99 / C11 / C++17 Integration

Place `TriadUniversalArena` in static `.bss` storage via `TRIAD_ALIGN64` (portable across GCC, Clang, MSVC, C99, C11, and C++17) or allocate once at startup with C11 `aligned_alloc(64, TRIAD_ARENA_SIZE_BYTES)`. Avoid placing the `894,912 B` struct directly on small thread stacks.

```c
#include <assert.h>
#include <stdio.h>
#include "triad_core.h"

/* Static 64-byte-aligned BSS arena (894,912 B, zero heap & zero stack pressure) */
static TRIAD_ALIGN64 TriadUniversalArena g_arena;

int main(void) {
    triad_arena_init(&g_arena);
    assert(triad_arena_size_bytes() == TRIAD_ARENA_SIZE_BYTES);

    /* 1. Skew triad step + 16-step spherical cascade */
    TRIAD_ALIGN64 float u[16] = {0};
    TRIAD_ALIGN64 float v[16] = {0};
    TRIAD_ALIGN64 float v_out[16] = {0};
    float radial_drift = 0.0f;

    v[0] = 1.0f;
    for (int i = 0; i < 16; ++i) {
        u[i] = 0.25f;
    }

    int32_t rc1 = so_skew_tiebreaker_f32(u, v, NULL, 16, 0.016f, v_out);
    int32_t rc2 = spherical_cascade_integrator_f32(u, v_out, NULL, 16, 0.016f, v_out, &radial_drift);
    assert(rc1 == 0 && rc2 == 0 && radial_drift == 0.0f);

    /* 2. Coordinate-plane (7-arg) & arbitrary vector-pair (6-arg) SO(16) Cayley rotors */
    float plane_drift = 0.0f;
    float vec_drift = 0.0f;
    TRIAD_ALIGN64 float u_gen[16];
    TRIAD_ALIGN64 float v_gen[16];
    for (int i = 0; i < 16; ++i) {
        u_gen[i] = 0.1f * (float)(i + 1);
        v_gen[i] = (i % 2 == 0) ? 0.5f : -0.3f;
    }

    int32_t rc3 = cayley_attitude_update_f32(
        0, 3, 0.25f, v_out, v_out, g_arena.rotor_so16_r, &plane_drift
    );
    int32_t rc4 = cayley_rotor_so16_vectors_f32(
        u_gen, v_gen, 0.35f, v_out, v_out, &vec_drift
    );
    assert(rc3 == 0 && rc4 == 0);

    /* 3. 1D causal 3-point discrete Morse gate (glint rejection) */
    g_arena.morse_state.variance = 0.0025f;
    g_arena.morse_state.chi2_threshold = 25.0f;
    int32_t s0 = morse_gate_step_1d_f32(&g_arena.morse_state, 0.0f, 4166667ULL);
    int32_t s1 = morse_gate_step_1d_f32(&g_arena.morse_state, 5.0f, 4166667ULL);
    int32_t s2 = morse_gate_step_1d_f32(&g_arena.morse_state, 0.01f, 4166667ULL);
    assert(s0 == TRIAD_MORSE_NOMINAL);
    assert(s1 == TRIAD_MORSE_PENDING_IMPULSE);
    assert(s2 == TRIAD_MORSE_GLINT_REJECTED);

    /* 4. f64 SO(6) Kelvin-Mandel stiffness conjugation */
    const double r_so3[9] = {0.8, -0.6, 0.0, 0.6, 0.8, 0.0, 0.0, 0.0, 1.0};
    double c_base[36] = {0};
    double m_so6[36] = {0};
    double c_rot[36] = {0};
    double trace_res = 0.0;
    for (int i = 0; i < 6; ++i) c_base[i * 6 + i] = 10.0 * (double)(i + 1);

    int32_t rc5 = anisotropic_stiffness_rotor_f64(r_so3, c_base, m_so6, c_rot, &trace_res);
    assert(rc5 == 0 && trace_res <= 1.14e-13);

    printf("C-ABI verified: cascade_drift=%.3e, vec_drift=%.3e, so6_trace_res=%.3e\n",
           radial_drift, vec_drift, trace_res);
    return 0;
}
```

Compile and link against `rust/triad_core_rs/target/release`:

```bash
# Linux / macOS (GCC or Clang)
cc -std=c11 -O3 -Irust/triad_core_rs/include example.c \
   -Lrust/triad_core_rs/target/release -ltriad_core_rs -lm -o example
```

---

## 5. Python Integration (`TriadCoreEngine` & `NativeTriadArena`)

`TriadCoreEngine(backend="auto")` automatically binds `triad_core_rs` via thread-safe `ctypes` discovery (`TRIAD_CORE_LIB` override, `CARGO_TARGET_DIR`, bundled wheel path, or `rust/triad_core_rs/target/release`) and exposes identical method signatures across `"native"` and `"python"` backends.

### High-Level `TriadCoreEngine` Workflow

```python
import math
import numpy as np
from triad_core import (
    ContactEdge,
    ContactNode,
    TriadCoreEngine,
    TriadMorseState,
)

engine = TriadCoreEngine(backend="auto")

# 1. Bilinear skew tie-breaker & 16-step spherical cascade (16D)
u = np.full(16, 1.0 / math.sqrt(16), dtype=np.float32)
v = np.zeros(16, dtype=np.float32)
v[0] = 1.0
v_next = engine.so_skew_tiebreaker(u, v, dt=0.016)
v_casc = engine.spherical_cascade_integrator(u, v_next, k_steps=16)

# 2. Coordinate-plane & arbitrary-vector Rank-2 SO(16) Cayley rotors
v_plane, R_plane = engine.cayley_attitude_update(0, 3, alpha=0.25, v_in=v_casc)
u_vec = np.linspace(0.2, 1.7, 16, dtype=np.float32)
v_vec = np.linspace(-0.6, 0.9, 16, dtype=np.float32)
v_rot, R_vec = engine.cayley_rotor_so16_vectors(u_vec, v_vec, alpha=0.35, v_in=v_plane)

# 3. 2D Spatial Beltrami-Morse gate + 1D stateful causal Morse gate
frame = np.sin(np.linspace(0.0, 12.0, 64 * 64, dtype=np.float32)).reshape(64, 64)
frame[20, 20] = 8.5  # Isolated single-pixel glare impulse
gate_2d = engine.morse_innovation_gate(frame)
assert gate_2d["salience"].shape == (64, 64) and gate_2d["mad_floor"] > 0.0

morse_1d = TriadMorseState(variance=0.05**2, chi2_threshold=25.0, tau_ref_ns=1_000_000_000)
assert engine.morse_gate_step_1d(morse_1d, 0.0) == 0   # NOMINAL
assert engine.morse_gate_step_1d(morse_1d, 5.0) == 1   # PENDING_IMPULSE (1-sample deferral)
assert engine.morse_gate_step_1d(morse_1d, 0.01) == 3  # GLINT_REJECTED

# 4. f64 SO(6) Kelvin-Mandel stiffness lift & direct conjugation
theta = 0.4
r_so3 = np.array(
    [[math.cos(theta), -math.sin(theta), 0.0],
     [math.sin(theta),  math.cos(theta), 0.0],
     [0.0,              0.0,             1.0]],
    dtype=np.float64,
)
c_base = np.diag([28.0, 24.0, 20.0, 9.5, 8.5, 10.0])
m_so6, c_rot = engine.anisotropic_stiffness_rotor(r_so3, c_base, dtype=np.float64)
c_direct, tr_res = engine.rotate_stiffness_so6(m_so6, c_base, return_residual=True)
assert tr_res <= 1.14e-13 and np.allclose(c_rot, c_direct, atol=1e-13)

# 5. SE(2) rigid contact sheaf & 2-frame continuity clutter filter
nodes = [ContactNode(10, is_fixed=False), ContactNode(20, is_fixed=True)]
edges = [ContactEdge(10, 20, normal_x=1.0, normal_y=0.0, is_active=True)]
dx_p, dy_p, meta = engine.rigid_contact_coboundary_solver(10, dx=1.5, dy=-0.75, nodes=nodes, edges=edges)
assert dx_p == 0.0 and abs(dy_p - (-0.75)) < 1e-6 and meta["hit_wall"]

prev_frame = frame.copy()
curr_frame = frame.copy()
curr_frame[4:8, 4:8] += 0.5
clock_mask, nope_mask = engine.continuity_clutter_filter(curr_frame, prev_frame, threshold=0.2)
assert np.array_equal(clock_mask + nope_mask, np.ones_like(clock_mask))

# 6. Full 11-family formal theorem audit
audit = engine.verify_formal_theorems()
assert audit["all_passed"]
```

### Zero-Copy `NativeTriadArena` Views

When the native shared library is compiled, `NativeTriadArena(use_global=False)` allocates an isolated, 64-byte-aligned `894,912 B` arena and exposes shaped NumPy views backed directly by the C struct memory without copying:

```python
import numpy as np
from triad_core import NativeTriadArena, is_native_available, verify_native_parity

if is_native_available():
    arena = NativeTriadArena(use_global=False)
    assert arena.address % 64 == 0
    assert arena.spatial_input.shape == (128, 128)
    assert arena.ring_buffer.shape == (8, 128, 128)
    assert np.array_equal(arena.rotor_so16_r, np.eye(16, dtype=np.float32))
    assert np.array_equal(arena.stiffness_so6_m, np.eye(6, dtype=np.float32))

    # Zero-copy mutation directly updates the underlying C-ABI arena buffer
    arena.spatial_input[0, 0] = 3.25
    arena.step()
    assert arena.step_counter == 1
    arena.reset()
    assert arena.step_counter == 0

    parity = verify_native_parity()
    assert parity["passed"] and parity["arena_size_bytes"] == 894_912
```

---

## 6. Bare-Metal & Embedded RTOS `#![no_std]` Rust Integration

Depend on `triad_core_rs` with `default-features = false` in `Cargo.toml`. If your firmware defines its own `#[panic_handler]`, enable the `external-panic-handler` feature so `triad_core_rs` omits its standalone trap handler:

```toml
[dependencies]
triad_core_rs = { path = "rust/triad_core_rs", default-features = false, features = ["external-panic-handler"] }

[profile.dev]
panic = "abort"

[profile.release]
panic = "abort"
```

For linker-placed SRAM sections (`*mut TriadUniversalArena`), call `TriadUniversalArena::init_in_place(ptr)` to initialize all `894,912` bytes directly at `ptr` without materializing a stack temporary, or operate through `&mut TriadUniversalArena` safe slice wrappers (which return `0` on success and `-1` on invalid bounds):

```rust
#![no_std]

use core::mem::MaybeUninit;
use triad_core_rs::{triad_arena_global, TriadUniversalArena};

#[repr(C, align(64))]
pub struct AlignedArenaStorage(pub MaybeUninit<TriadUniversalArena>);

/// Initializes an uninitialized 64-byte-aligned SRAM block in place (zero stack temporary).
///
/// # Safety
/// `slot` must point to valid, writable, exclusively owned 64-byte-aligned SRAM.
pub unsafe fn boot_init_sram_arena(slot: *mut AlignedArenaStorage) -> &'static mut TriadUniversalArena {
    let ptr = (*slot).0.as_mut_ptr();
    TriadUniversalArena::init_in_place(ptr);
    &mut *ptr
}

/// Executes a deterministic control cycle on an initialized arena reference.
pub fn control_cycle(arena: &mut TriadUniversalArena, u: &[f32; 16], v: &mut [f32; 16]) -> Result<f32, i32> {
    let rc_tie = arena.so_skew_tiebreaker_f32(u, v, 0.016);
    if rc_tie != 0 {
        return Err(rc_tie);
    }
    let rc_casc = arena.slow_fast_cascade_k16_f32(u, v, 0.016);
    if rc_casc != 0 {
        return Err(rc_casc);
    }
    let rc_rot = arena.cayley_attitude_update_f32(0, 1, 0.01, v);
    if rc_rot != 0 {
        return Err(rc_rot);
    }
    Ok(arena.last_radial_drift)
}

/// Convenience entry point using the built-in static 64B-aligned global arena.
///
/// # Safety
/// Caller must ensure single-core or mutex-serialized access to `triad_arena_global()`.
pub unsafe fn global_control_cycle(u: &[f32; 16], v: &mut [f32; 16]) -> Result<f32, i32> {
    let arena = &mut *triad_arena_global();
    control_cycle(arena, u, v)
}
```

---

## 7. Broadcom BCM2712 Cache Simulation & Static Binary Audit

Evaluated via a **`50,000,000`-reference set-associative LRU cache simulation** (`scripts/verify_bcm2712_arena.py`, archived in `results/bcm2712_cache_receipts.json`) against Broadcom BCM2712 Cortex-A76 cache geometry (**simulated against BCM2712 cache geometry, not measured on physical Raspberry Pi 5 hardware**), `TriadUniversalArena` maps onto the three-level cache hierarchy as follows:

- **L1d Cache (`64 KB`, 4-way, `64 B` line)**: Retains active `16D`/`64D` state vectors, $6 \times 6$ stiffness matrices, and the 256-sample stack Ciura shell-sort scratch arrays (`93.37%` simulated hit rate across `50,000,000` references: `46,687,438` hits / `3,312,562` misses).
- **L2 Private Cache (`512 KB`, 8-way, `64 B` line)**: Absorbs $128 \times 128$ spatial frame tiles, $16^3$ triad tensors (`16 KB`), and contact graph tables (`72.39%` simulated hit rate: `2,398,090` hits / `914,472` misses).
- **L3 Shared LLd Cache (`2.0 MB`, 16-way, `64 B` line)**: Holds the entire `894,912 B` (`873.94 KB`, `24` partitions, `42.67%` of `2.0 MB` L3) static arena with **zero steady-state capacity or conflict evictions** (`98.47%` simulated hit rate: `900,489` hits and exactly `13,983` compulsory first-touch cold misses across all `13,983` cache lines).
- **Simulated Overall LLd Miss Rate**: `0.0280%` (`0.02797%` exact across `50,000,000` simulated references, strictly below the `< 0.05%` threshold), with `25` exported C-ABI symbols (`17` canonical + `8` domain-native aliases) and `0` dynamic allocator symbols imported in compiled PE, ELF, and Mach-O shared libraries.
