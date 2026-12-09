/**
 * @file triad_core.h
 * @brief Unified C-ABI Header for sneed-and-feed/triad-core.
 *
 * Exposes all 6 core mathematical operators alongside their domain-native aliases,
 * static arena geometry, and deterministic algorithms for AVX2+FMA, SSE2, NEON,
 * WASM32 SIMD128, and scalar platforms.
 *
 * License: CC0-1.0 (Public Domain)
 */

#ifndef TRIAD_CORE_H
#define TRIAD_CORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* 64-byte cache-line alignment macros for C11, C++11, MSVC, GCC, and Clang */
#if defined(__cplusplus) && (__cplusplus >= 201103L)
  #define TRIAD_ALIGN64 alignas(64)
  #define TRIAD_STRUCT_ALIGN64 alignas(64)
  #define TRIAD_MEMBER_ALIGN64
#elif defined(_MSC_VER)
  #define TRIAD_ALIGN64 __declspec(align(64))
  #define TRIAD_STRUCT_ALIGN64 __declspec(align(64))
  #define TRIAD_MEMBER_ALIGN64
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
  #define TRIAD_ALIGN64 _Alignas(64)
  #if defined(__GNUC__) || defined(__clang__)
    #define TRIAD_STRUCT_ALIGN64 __attribute__((aligned(64)))
    #define TRIAD_MEMBER_ALIGN64
  #else
    #define TRIAD_STRUCT_ALIGN64
    #define TRIAD_MEMBER_ALIGN64 _Alignas(64)
  #endif
#elif defined(__GNUC__) || defined(__clang__)
  #define TRIAD_ALIGN64 __attribute__((aligned(64)))
  #define TRIAD_STRUCT_ALIGN64 __attribute__((aligned(64)))
  #define TRIAD_MEMBER_ALIGN64
#else
  #define TRIAD_ALIGN64
  #define TRIAD_STRUCT_ALIGN64
  #define TRIAD_MEMBER_ALIGN64
#endif

/* Compile-time static assertion helper for C11, C++11, and C99 fallback */
#if defined(__cplusplus) && (__cplusplus >= 201103L)
  #define TRIAD_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
  #define TRIAD_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#else
  #define TRIAD_STATIC_ASSERT_JOIN2(a, b) a##b
  #define TRIAD_STATIC_ASSERT_JOIN(a, b) TRIAD_STATIC_ASSERT_JOIN2(a, b)
  #define TRIAD_STATIC_ASSERT(cond, msg) \
      typedef char TRIAD_STATIC_ASSERT_JOIN(triad_static_assert_line_, __LINE__)[(cond) ? 1 : -1]
#endif

/* Geometry & Capacity Constants */
#define TRIAD_SPATIAL_DIM 128
#define TRIAD_MAX_PIXELS (128 * 128)
#define TRIAD_RING_BUFFER_SIZE (TRIAD_MAX_PIXELS * 8)
#define TRIAD_TENSOR_DIM 16
#define TRIAD_MAX_STEP_DIM 64
#define TRIAD_TENSOR_SIZE (16 * 16 * 16)
#define TRIAD_CASCADE_DIM 16
#define TRIAD_CASCADE_W_SIZE (16 * 16 * 16)
#define TRIAD_ROTOR_DIM 16
#define TRIAD_MAX_CONTACT_NODES 64
#define TRIAD_MAX_CONTACT_EDGES 128
#define TRIAD_ARENA_SIZE_BYTES 894912

/* Discrete Morse Classification Codes */
#define TRIAD_MORSE_NOMINAL 0
#define TRIAD_MORSE_PENDING_IMPULSE 1
#define TRIAD_MORSE_STEP_MANEUVER 2
#define TRIAD_MORSE_GLINT_REJECTED 3

/* Contact Edge Type Codes */
#define TRIAD_EDGE_UNILATERAL 0
#define TRIAD_EDGE_CONTAINER_NESTING 1
#define TRIAD_EDGE_PEG_DOCKING 2

/* PathionQ88 (32D Cayley-Dickson Q8.8) Constants */
#define TRIAD_PATHION_DIM 32
#define TRIAD_PATHION_Q88_ONE 256
#define TRIAD_PATHION_Q88_SATURATING 0
#define TRIAD_PATHION_Q88_WRAPPING 1

/** 64-byte L1-aligned 32D Cayley-Dickson Pathion in Q8.8 fixed-point (i16x32). */
typedef struct TRIAD_STRUCT_ALIGN64 PathionQ88 {
    TRIAD_MEMBER_ALIGN64 int16_t lanes[TRIAD_PATHION_DIM];
} PathionQ88;

TRIAD_STATIC_ASSERT(sizeof(PathionQ88) == 64, "PathionQ88 size must be 64 bytes");

/** Contact Node definition (48 bytes). */
typedef struct TriadContactNode {
    uint32_t id;
    uint32_t color;
    float x;
    float y;
    float theta;
    float vx;
    float vy;
    float omega;
    float mass;
    float radius;
    uint32_t is_fixed;
    int32_t container_id;
} TriadContactNode;

/** Contact Edge definition (32 bytes). */
typedef struct TriadContactEdge {
    uint32_t u;
    uint32_t v;
    float normal_x;
    float normal_y;
    float contact_distance;
    uint32_t is_active;
    uint32_t edge_type; /* TRIAD_EDGE_UNILATERAL (0), TRIAD_EDGE_CONTAINER_NESTING (1), TRIAD_EDGE_PEG_DOCKING (2) */
    uint32_t _pad;
} TriadContactEdge;

/** 3-Point Discrete Morse Gate State (64 bytes). */
typedef struct TriadMorseState {
    float v_curr;
    float v_prev1;
    float v_prev2;
    float pending_v;
    float variance;
    float chi2_threshold;
    uint64_t tau_ref_ns;
    uint64_t pending_dt_ns;
    float pending_nis;
    int32_t gate_status;
    uint32_t total_glints;
    uint32_t total_steps;
    uint32_t initialized;
    uint8_t _pad[4];
} TriadMorseState;

/** Real-Time Telemetry Metrics (64 bytes). */
typedef struct TriadTelemetry {
    float cable_spike_recovery_rate;
    float glare_rejection_rate;
    float max_norm_drift;
    float max_trace_residual;
    uint32_t total_contact_nodes;
    uint32_t total_contact_edges;
    uint32_t execution_cycles;
    float parity_residual_f32;
    uint8_t _pad[32];
} TriadTelemetry;

/**
 * Universal Static Arena (< 1.2 MB fixed SRAM, 0 heap allocations).
 * Pairwise byte-disjoint sub-buffers, all 64-byte aligned (Theorem 2.11).
 * Total size: exactly 894,912 bytes (TRIAD_ARENA_SIZE_BYTES).
 */
typedef struct TRIAD_STRUCT_ALIGN64 TriadUniversalArena {
    TRIAD_MEMBER_ALIGN64 float spatial_input[TRIAD_MAX_PIXELS]; /* 65,536 B */
    float spatial_output[TRIAD_MAX_PIXELS];             /* 65,536 B */
    float salience_map[TRIAD_MAX_PIXELS];               /* 65,536 B */
    float curl_buffer[TRIAD_MAX_PIXELS];                /* 65,536 B */
    float ring_buffer[TRIAD_RING_BUFFER_SIZE];          /* 524,288 B */
    uint8_t mask_clock[TRIAD_MAX_PIXELS];               /* 16,384 B */
    uint8_t mask_nope[TRIAD_MAX_PIXELS];                /* 16,384 B */
    uint8_t mask_glare[TRIAD_MAX_PIXELS];               /* 16,384 B */
    uint8_t mask_deferral[TRIAD_MAX_PIXELS];            /* 16,384 B */
    float triad_tensor_w[TRIAD_TENSOR_SIZE];            /* 16,384 B */
    float cascade_w_rec[TRIAD_CASCADE_W_SIZE];          /* 16,384 B */
    float rotor_so16_a[TRIAD_ROTOR_DIM * TRIAD_ROTOR_DIM]; /* 1,024 B */
    float rotor_so16_r[TRIAD_ROTOR_DIM * TRIAD_ROTOR_DIM]; /* 1,024 B */
    float rotor_v_in[TRIAD_ROTOR_DIM];                  /* 64 B */
    float rotor_v_out[TRIAD_ROTOR_DIM];                 /* 64 B */
    float stiffness_so3_r[16];                          /* 64 B (3x3 row-major in [0..9], stride 3) */
    float stiffness_so6_m[48];                          /* 192 B (6x6 row-major in [0..36], stride 6) */
    float stiffness_c_base[48];                         /* 192 B (6x6 row-major in [0..36], stride 6) */
    float stiffness_c_rot[48];                          /* 192 B (6x6 row-major in [0..36], stride 6) */
    TriadContactNode contact_nodes[TRIAD_MAX_CONTACT_NODES]; /* 3,072 B */
    TriadContactEdge contact_edges[TRIAD_MAX_CONTACT_EDGES]; /* 4,096 B */
    TriadMorseState morse_state;                        /* 64 B */
    TriadTelemetry telemetry;                           /* 64 B */
    uint32_t step_counter;
    uint32_t num_nodes;
    uint32_t num_edges;
    uint32_t ring_head;
    uint32_t width;
    uint32_t height;
    float last_radial_drift;
    float last_trace_residual;
    uint8_t _pad[32];
} TriadUniversalArena;

TRIAD_STATIC_ASSERT(sizeof(TriadContactNode) == 48, "TriadContactNode size must be 48 bytes");
TRIAD_STATIC_ASSERT(sizeof(TriadContactEdge) == 32, "TriadContactEdge size must be 32 bytes");
TRIAD_STATIC_ASSERT(sizeof(TriadMorseState) == 64, "TriadMorseState size must be 64 bytes");
TRIAD_STATIC_ASSERT(sizeof(TriadTelemetry) == 64, "TriadTelemetry size must be 64 bytes");
TRIAD_STATIC_ASSERT(sizeof(TriadUniversalArena) == 894912, "TriadUniversalArena size must be 894912 bytes");

/* ========================================================================= */
/* Operator 1: Skew Triad Operator / so(C) Tie-Breaker                       */
/* ========================================================================= */

/**
 * @brief Performs one skew-symmetric bilinear triad step with exact spherical retraction.
 * @param u Mode weight vector of length @p dim.
 * @param v State vector of length @p dim.
 * @param w Optional 3-mode tensor of length @p dim^3 (pass NULL for cyclic tie-breaker).
 * @param dim Vector dimension in [1, TRIAD_MAX_STEP_DIM].
 * @param gamma Finite step gain.
 * @param v_out Output retracted vector of length @p dim (safe to alias @p v).
 * @return 0 on success, -1 on null pointers, out-of-range @p dim, or non-finite inputs.
 */
int32_t skew_triad_step_f32(
    const float *u,
    const float *v,
    const float *w,
    int32_t dim,
    float gamma,
    float *v_out
);

/**
 * @brief Domain-native alias for skew_triad_step_f32().
 */
int32_t so_skew_tiebreaker_f32(
    const float *u,
    const float *v,
    const float *w,
    int32_t dim,
    float gamma,
    float *v_out
);

/* ========================================================================= */
/* Operator 2: Slow-Fast Spherical Cascade Integrator (16-step unroll)       */
/* ========================================================================= */

/**
 * @brief Executes up to 16 unrolled spherical triad cascade steps in R^16 with 0.0 radial drift.
 * @param u Mode weight vector of length 16.
 * @param v_in Initial state vector of length 16.
 * @param w_rec Optional 16x16x16 interaction tensor (pass NULL for cyclic tie-breaker).
 * @param k_steps Number of cascade substeps in [1, 16].
 * @param gamma Finite per-step gain.
 * @param v_out Output terminal vector of length 16 (safe to alias @p v_in).
 * @param radial_drift_out Optional output receiving | ||v_out||^2 - ||v_in||^2 | (may be NULL).
 * @return 0 on success, -1 on null pointers, out-of-range @p k_steps, or non-finite inputs.
 */
int32_t slow_fast_cascade_k16_f32(
    const float *u,
    const float *v_in,
    const float *w_rec,
    int32_t k_steps,
    float gamma,
    float *v_out,
    float *radial_drift_out
);

/**
 * @brief Domain-native alias for slow_fast_cascade_k16_f32().
 */
int32_t spherical_cascade_integrator_f32(
    const float *u,
    const float *v_in,
    const float *w_rec,
    int32_t k_steps,
    float gamma,
    float *v_out,
    float *radial_drift_out
);

/* ========================================================================= */
/* Operator 3: Online Rank-2 so(16) Cayley Rotor / Attitude Update           */
/* ========================================================================= */

/**
 * @brief Applies a closed-form coordinate-plane Rank-2 Cayley rotor in SO(16).
 * @param u_idx First basis axis index in [0, 15].
 * @param v_idx Second basis axis index in [0, 15].
 * @param alpha Finite generator half-tangent parameter.
 * @param v_in Optional input vector of length 16 (may be NULL if only @p r_out is needed).
 * @param v_out Optional output rotated vector of length 16 (safe to alias @p v_in).
 * @param r_out Optional output 16x16 row-major orthogonal matrix (may be NULL).
 * @param norm_drift_out Optional output receiving | ||v_out|| - ||v_in|| | (may be NULL).
 * @return 0 on success, -1 if indices >= 16 or @p alpha is non-finite.
 */
int32_t cayley_rotor_so16_step_f32(
    uint32_t u_idx,
    uint32_t v_idx,
    float alpha,
    const float *v_in,
    float *v_out,
    float *r_out,
    float *norm_drift_out
);

/**
 * @brief Domain-native alias for cayley_rotor_so16_step_f32().
 */
int32_t cayley_attitude_update_f32(
    uint32_t u_idx,
    uint32_t v_idx,
    float alpha,
    const float *v_in,
    float *v_out,
    float *r_out,
    float *norm_drift_out
);

/**
 * @brief Applies the exact Rank-2 Cayley rotor (I - Omega)^(-1)(I + Omega) for arbitrary
 *        non-zero vectors u_vec, v_vec in R^16 via Gram-Schmidt wedge orthonormalization.
 * @param u_vec First generator vector of length 16 (must be finite and non-zero).
 * @param v_vec Second generator vector of length 16 (must be finite and non-zero).
 * @param alpha Finite generator scale for Omega = alpha * (u_hat v_hat^T - v_hat u_hat^T).
 * @param v_in Input vector of length 16 to rotate.
 * @param v_out Output rotated vector of length 16 (safe to alias @p v_in).
 * @param norm_drift_out Optional output receiving | ||v_out|| - ||v_in|| | (may be NULL).
 * @return 0 on success, -1 on null pointers, non-finite inputs, or zero-norm u_vec / v_vec.
 */
int32_t cayley_rotor_so16_vectors_f32(
    const float *u_vec,
    const float *v_vec,
    float alpha,
    const float *v_in,
    float *v_out,
    float *norm_drift_out
);

/* ========================================================================= */
/* Operator 4: Beltrami Exterior Curl + Discrete Morse Gate + MAD Floor      */
/* ========================================================================= */

/**
 * @brief Computes the deterministic 256-sample strided stack MAD floor (median + 5.5 * 1.4826 * MAD).
 * @param salience Input salience array of length @p total_pixels.
 * @param clock_mask Optional clutter mask of length @p total_pixels (non-zero entries masked to 0).
 * @param total_pixels Number of elements in @p salience.
 * @return Computed threshold floor (0.0f if @p salience is NULL or @p total_pixels == 0).
 */
float compute_spatial_mad_floor_256_c(
    const float *salience,
    const uint8_t *clock_mask,
    size_t total_pixels
);

/**
 * @brief Evaluates 2D clamped Sobel exterior-curl salience, 2D glare washout suppression,
 *        256-sample MAD threshold floor, and spike gating without mutating global state.
 *        When @p prev_frame is non-NULL, validates finite pixels in @p prev_frame and suppresses
 *        static zero-innovation background spikes where |input_frame[i] - prev_frame[i]| <= 1e-6f.
 * @param input_frame Input 2D frame of @p width * @p height floats.
 * @param prev_frame Optional previous 2D frame of @p width * @p height finite floats (may be NULL).
 * @param clock_mask Optional clutter mask of @p width * @p height bytes (may be NULL).
 * @param width Frame width (> 0).
 * @param height Frame height (> 0).
 * @param salience_out Optional output salience buffer (must NOT alias @p input_frame; may be NULL).
 * @param spike_mask_out Optional output binary spike mask of @p width * @p height bytes (may be NULL).
 * @param mad_floor_out Optional output scalar receiving the 256-sample MAD floor (may be NULL).
 * @return 0 on success, -1 on null @p input_frame, zero/overflowing dimensions, aliasing, or non-finite @p prev_frame.
 */
int32_t beltrami_morse_gate_f32(
    const float *input_frame,
    const float *prev_frame,
    const uint8_t *clock_mask,
    uint32_t width,
    uint32_t height,
    float *salience_out,
    uint8_t *spike_mask_out,
    float *mad_floor_out
);

/**
 * @brief Domain-native alias for beltrami_morse_gate_f32().
 */
int32_t morse_innovation_gate_f32(
    const float *input_frame,
    const float *prev_frame,
    const uint8_t *clock_mask,
    uint32_t width,
    uint32_t height,
    float *salience_out,
    uint8_t *spike_mask_out,
    float *mad_floor_out
);

/**
 * @brief Steps a 1D 3-point discrete Morse innovation gate with 1-sample causal deferral.
 * @param gate Pointer to persistent TriadMorseState instance.
 * @param observation Finite scalar sensor observation.
 * @param delta_t_ns Elapsed timestamp interval in nanoseconds.
 * @return Gate classification code (TRIAD_MORSE_*), or -1 if @p gate is NULL or @p observation is non-finite.
 */
int32_t morse_gate_step_1d_f32(
    TriadMorseState *gate,
    float observation,
    uint64_t delta_t_ns
);

/* ========================================================================= */
/* Operator 5: SO(6) Kelvin-Mandel Stiffness Rotor                           */
/* ========================================================================= */

/**
 * @brief Lifts a 3x3 SO(3) rotation to SO(6) and rotates a 6x6 stiffness matrix in f32.
 * @param r_so3 Row-major 3x3 rotation matrix (9 floats).
 * @param c_base Row-major 6x6 base stiffness matrix (36 floats).
 * @param m_so6_out Optional output 6x6 Kelvin-Mandel rotor (36 floats, safe against aliasing).
 * @param c_rot_out Optional output 6x6 rotated stiffness matrix (36 floats, safe against aliasing).
 * @param trace_residual_out Optional output receiving |Tr(C_rot) - Tr(C_base)| (may be NULL).
 * @return 0 on success, -1 on null or non-finite inputs.
 */
int32_t kelvin_mandel_so6_rotor_f32(
    const float *r_so3,
    const float *c_base,
    float *m_so6_out,
    float *c_rot_out,
    float *trace_residual_out
);

/**
 * @brief Domain-native alias for kelvin_mandel_so6_rotor_f32().
 */
int32_t anisotropic_stiffness_rotor_f32(
    const float *r_so3,
    const float *c_base,
    float *m_so6_out,
    float *c_rot_out,
    float *trace_residual_out
);

/**
 * @brief Lifts a 3x3 SO(3) rotation to SO(6) and rotates a 6x6 stiffness matrix in f64.
 * @param r_so3 Row-major 3x3 rotation matrix (9 doubles).
 * @param c_base Row-major 6x6 base stiffness matrix (36 doubles).
 * @param m_so6_out Optional output 6x6 Kelvin-Mandel rotor (36 doubles, safe against aliasing).
 * @param c_rot_out Optional output 6x6 rotated stiffness matrix (36 doubles, safe against aliasing).
 * @param trace_residual_out Optional output receiving |Tr(C_rot) - Tr(C_base)| (may be NULL).
 * @return 0 on success, -1 on null or non-finite inputs.
 */
int32_t kelvin_mandel_so6_rotor_f64(
    const double *r_so3,
    const double *c_base,
    double *m_so6_out,
    double *c_rot_out,
    double *trace_residual_out
);

/**
 * @brief Domain-native alias for kelvin_mandel_so6_rotor_f64().
 */
int32_t anisotropic_stiffness_rotor_f64(
    const double *r_so3,
    const double *c_base,
    double *m_so6_out,
    double *c_rot_out,
    double *trace_residual_out
);

/**
 * @brief Rotates a 6x6 symmetric stiffness matrix C_rot = M * C_base * M^T directly from a
 *        6x6 SO(6) rotor M in f64 (safe when @p c_rot_out aliases @p c_base or @p m_so6).
 * @param m_so6 Row-major 6x6 orthogonal rotor matrix (36 doubles).
 * @param c_base Row-major 6x6 base stiffness matrix (36 doubles).
 * @param c_rot_out Output row-major 6x6 rotated stiffness matrix (36 doubles).
 * @param trace_residual_out Optional output receiving |Tr(C_rot) - Tr(C_base)| (may be NULL).
 * @return 0 on success, -1 on null or non-finite inputs.
 */
int32_t rotate_stiffness_so6_f64(
    const double *m_so6,
    const double *c_base,
    double *c_rot_out,
    double *trace_residual_out
);

/* ========================================================================= */
/* Operator 6: SE(2) Cellular Sheaf Contact Graph & Clutter Filter           */
/* ========================================================================= */

/**
 * @brief Propagates SE(2) ego displacement across active contact edges and enforces Moreau
 *        unilateral normal projection against fixed obstacles (preserving tangential sliding).
 * @param nodes Array of @p num_nodes TriadContactNode elements (resolved by node.id).
 * @param num_nodes Number of contact nodes in [1, TRIAD_MAX_CONTACT_NODES].
 * @param edges Optional array of @p num_edges TriadContactEdge elements (may be NULL if @p num_edges == 0).
 * @param num_edges Number of contact edges in [0, TRIAD_MAX_CONTACT_EDGES].
 * @param ego_id Node ID of the actuated ego body (must exist in @p nodes).
 * @param dx Desired finite x-displacement.
 * @param dy Desired finite y-displacement.
 * @param out_dx Optional output receiving projected x-displacement (may be NULL).
 * @param out_dy Optional output receiving projected y-displacement (may be NULL).
 * @return 0 on success, -1 on invalid bounds, missing @p ego_id, or non-finite displacement.
 */
int32_t contact_sheaf_se2_step_f32(
    TriadContactNode *nodes,
    uint32_t num_nodes,
    const TriadContactEdge *edges,
    uint32_t num_edges,
    uint32_t ego_id,
    float dx,
    float dy,
    float *out_dx,
    float *out_dy
);

/**
 * @brief Domain-native alias for contact_sheaf_se2_step_f32().
 */
int32_t rigid_contact_coboundary_solver_f32(
    TriadContactNode *nodes,
    uint32_t num_nodes,
    const TriadContactEdge *edges,
    uint32_t num_edges,
    uint32_t ego_id,
    float dx,
    float dy,
    float *out_dx,
    float *out_dy
);

/**
 * @brief Separates temporal observations into H_clock (|current - previous| > threshold)
 *        and H_nope complementary masks using SIMD thresholding.
 * @param current Current observation array of @p count floats.
 * @param previous Previous observation array of @p count floats.
 * @param clock_mask Optional output binary mask for above-threshold changes (may be NULL).
 * @param nope_mask Optional output complementary binary mask (may be NULL).
 * @param count Number of elements (> 0).
 * @param threshold Finite amplitude threshold.
 * @return 0 on success, -1 on null inputs, zero/overflowing @p count, or non-finite @p threshold.
 */
int32_t continuity_clutter_filter_f32(
    const float *current,
    const float *previous,
    uint8_t *clock_mask,
    uint8_t *nope_mask,
    size_t count,
    float threshold
);

/* ========================================================================= */
/* Arena Lifecycle & Accessors                                               */
/* ========================================================================= */

/**
 * @brief Returns sizeof(TriadUniversalArena) in bytes (894,912).
 */
size_t triad_arena_size_bytes(void);

/**
 * @brief Zero-initializes a 64-byte aligned TriadUniversalArena in-place and sets identity operators.
 * @param arena Pointer to a 64-byte aligned TriadUniversalArena allocation (no-op if NULL or misaligned).
 */
void triad_arena_init(TriadUniversalArena *arena);

/**
 * @brief Resets control counters, Morse gate state, and identity operators on a 64-byte aligned arena.
 * @param arena Pointer to a 64-byte aligned TriadUniversalArena allocation (no-op if NULL or misaligned).
 */
void triad_arena_reset(TriadUniversalArena *arena);

/**
 * @brief Advances step_counter, ring_head, and telemetry execution_cycles on a 64-byte aligned arena.
 * @param arena Pointer to a 64-byte aligned TriadUniversalArena allocation (no-op if NULL or misaligned).
 */
void triad_arena_step(TriadUniversalArena *arena);

/**
 * @brief Returns a pointer to the static 64-byte aligned process-global TriadUniversalArena.
 */
TriadUniversalArena *triad_arena_global(void);

/**
 * @brief Domain-native alias for triad_arena_global().
 */
TriadUniversalArena *triad_universal_arena_global(void);

/**
 * @brief Returns required byte alignment of TriadUniversalArena (64 bytes).
 */
size_t triad_arena_align_bytes(void);

/**
 * @brief Checked caller-owned arena initializer validating pointer, 64B alignment, and capacity.
 * @return 0 on success, -1 on null, misalignment, or insufficient capacity_bytes.
 */
int32_t triad_arena_init_checked(
    TriadUniversalArena *arena,
    size_t capacity_bytes
);

/**
 * @brief Non-blocking atomic lock for exclusive multi-threaded checkout of GLOBAL_ARENA.
 * @return Pointer to GLOBAL_ARENA on success, or NULL if already held by another thread.
 */
TriadUniversalArena *triad_arena_global_try_lock(void);

/**
 * @brief Releases the atomic lock acquired via triad_arena_global_try_lock().
 * @return 0 on success, -1 if @p arena is NULL, mismatched, or not locked.
 */
int32_t triad_arena_global_unlock(TriadUniversalArena *arena);

/* ========================================================================= */
/* Bridge 2 Exports: Acklam Phi^{-1}, Batched 1D Morse & PathionQ88 SIMD     */
/* ========================================================================= */

/**
 * @brief Evaluates Peter Acklam's inverse standard normal CDF Phi^{-1}(p) in float32.
 */
float triad_inv_normal_cdf_f32(float p);

/**
 * @brief Evaluates Peter Acklam's inverse standard normal CDF Phi^{-1}(p) in float64 (< 1.15e-9 rel err).
 */
double triad_inv_normal_cdf_f64(double p);

/**
 * @brief Batched 1D 3-point discrete Morse innovation gate stepping across @p count observations.
 * @param gate Pointer to persistent TriadMorseState instance.
 * @param observations Array of @p count finite float32 observations.
 * @param delta_t_ns Optional array of @p count nanosecond intervals (may be NULL; defaults to 4,166,667 ns).
 * @param count Number of observations to step.
 * @param out_codes Optional output array of @p count TRIAD_MORSE_* codes (may be NULL).
 * @return 0 on success, -1 on invalid pointers, aliasing/overlap, or non-finite inputs.
 */
int32_t triad_morse_gate_step_1d_batch_f32(
    TriadMorseState *gate,
    const float *observations,
    const uint64_t *delta_t_ns,
    size_t count,
    int32_t *out_codes
);

/**
 * @brief Multiplies two 64B-aligned 32D Cayley-Dickson Pathions in signed Q8.8 fixed-point.
 * @param a First 64B-aligned PathionQ88 operand.
 * @param b Second 64B-aligned PathionQ88 operand.
 * @param mode Narrowing mode: TRIAD_PATHION_Q88_SATURATING (0) or TRIAD_PATHION_Q88_WRAPPING (1).
 * @param out Output 64B-aligned PathionQ88 (safe to alias @p a or @p b).
 * @return 0 on success, -1 on null, misalignment, or invalid @p mode.
 */
int32_t pathion_q88_mul(
    const PathionQ88 *a,
    const PathionQ88 *b,
    uint32_t mode,
    PathionQ88 *out
);

/**
 * @brief Batch-multiplies @p count pairs of 64B-aligned 32D Cayley-Dickson Pathions (Q8.8).
 * @return 0 on success, -1 on null, misalignment, partial overlap, or invalid @p mode.
 */
int32_t pathion_q88_batch_mul(
    const PathionQ88 *a_arr,
    const PathionQ88 *b_arr,
    size_t count,
    uint32_t mode,
    PathionQ88 *out_arr
);

#ifdef __cplusplus
}
#endif

#endif /* TRIAD_CORE_H */
