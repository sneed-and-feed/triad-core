//! triad_core_rs: Allocation-free `#![no_std]` Rust Quad-SIMD & C-ABI universal arena library.
//!
//! Architecture (Tier 1 Verified — Safe Core / Thin FFI Shell):
//! - [`safe_core`]: `#![forbid(unsafe_code)]` pure computational and state-machine core operating
//!   strictly on bounds-checked slices, fixed-size arrays, and typed references.
//! - `simd`: Isolated Quad-SIMD leaf kernels (`AVX2+FMA`, `SSE2`, `AArch64 NEON`, `WASM32 SIMD128`,
//!   and scalar fallback) exposing safe slice/array entry points.
//! - Crate root (`lib.rs`): `#[repr(C, align(64))]` `TriadUniversalArena` (`894,912 B`), safe
//!   arena methods, and thin `extern "C"` FFI shims with defensive null, bounds, alignment, and
//!   aliasing/overlap checks.
//!
//! Grounded in machine-checked formal proofs (Theorems 2.1–2.11):
//! 1. Skew-Symmetric Bilinear Triad Operator in `so(C)` with exact tangent orthogonality
//!    and spherical retraction (Theorems 2.1–2.3).
//! 2. Multi-step unrolled Slow-Fast spherical triad cascade with `0.000e+00` radial drift (Theorem 2.6).
//! 3. Online Rank-2 `so(16)` Lie-algebra generator update and exact Cayley rotor (Theorem 2.10a).
//! 4. Beltrami callosal exterior curl + 3-point discrete Morse innovation gate with 1-sample causal
//!    deferral and deterministic 256-sample strided stack MAD floor (Theorem 2.7).
//! 5. `SO(6)` Kelvin-Mandel stiffness rotor with `<= 1.14e-13` trace conservation in `f64` / `<= 1.0e-7` in `f32` (Theorem 2.7).
//! 6. `SE(2)` cellular sheaf contact-graph solver with Moreau unilateral non-penetration coboundary
//!    `(delta v)_n(e) >= 0` and `H_clock (+) H_nope` continuity clutter filter (Theorem 2.10b).
//! 7. Pairwise byte-disjoint, 64-byte aligned static arena `< 1.2 MB` (`894,912 B <= 1,258,291 B`) with zero heap
//!    allocations (Theorem 2.11).

#![cfg_attr(not(any(feature = "std", test, kani)), no_std)]

#[cfg(all(
    not(feature = "std"),
    not(test),
    not(kani),
    not(feature = "external-panic-handler")
))]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        core::arch::asm!("ud2", options(noreturn, nostack, nomem));
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        core::arch::asm!("brk #1", options(noreturn, nostack, nomem));
    }
    #[cfg(target_arch = "wasm32")]
    {
        core::arch::wasm32::unreachable();
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "wasm32"
    )))]
    loop {
        core::hint::spin_loop();
    }
}

#[cfg(all(
    not(feature = "std"),
    not(test),
    not(kani),
    not(feature = "external-panic-handler"),
    not(windows),
    not(target_arch = "wasm32")
))]
#[export_name = "rust_eh_personality"]
pub extern "C" fn triad_eh_personality() {}

#[cfg(all(not(feature = "std"), not(test), not(kani), target_vendor = "apple"))]
#[link(name = "System")]
extern "C" {}

#[cfg(any(feature = "std", test, kani))]
extern crate std;

pub mod pathion;
pub mod safe_core;
mod simd;
#[cfg(kani)]
mod kani_c_abi;

// Re-export pure numerical and mathematical utilities at crate root for API compatibility.
pub use pathion::{
    cd_basis_sign, cd_mul_recursive_i64, pathion_q88_mul as pathion_q88_mul_safe,
    pathion_q88_mul_recursive, PathionQ88, PATHION_DIM, PATHION_Q88_ONE, PATHION_Q88_SATURATING,
    PATHION_Q88_WRAPPING,
};
pub use safe_core::{
    abs_f32, abs_f64, build_kelvin_mandel_so6_rotor_matrix_f32,
    build_kelvin_mandel_so6_rotor_matrix_f64, exact_sphere_norm_ulp_polish, fast_acos, fast_atan2,
    fast_cos, fast_exp, fast_ln, fast_ln_f64, fast_log10, fast_sin, fast_sqrt_scalar_f32,
    fast_sqrt_scalar_f64, inv_normal_cdf, inv_normal_cdf_f64, shell_sort_by, sort_256, ulp_add,
};
pub use simd::{fast_sqrt, fast_sqrt_f64, simd_dot_16, simd_dot_16_scalar};

// ============================================================================
// Constants & Arena Geometry
// ============================================================================

pub const SPATIAL_DIM: usize = 128;
pub const MAX_PIXELS: usize = SPATIAL_DIM * SPATIAL_DIM; // 16,384 floats = 65,536 bytes
pub const RING_BUFFER_SIZE: usize = MAX_PIXELS * 8; // 131,072 floats = 524,288 bytes
pub const TRIAD_DIM: usize = 16;
pub const MAX_TRIAD_STEP_DIM: usize = 64;
pub const TRIAD_TENSOR_SIZE: usize = TRIAD_DIM * TRIAD_DIM * TRIAD_DIM; // 4,096 floats = 16,384 bytes
pub const CASCADE_DIM: usize = 16;
pub const CASCADE_W_SIZE: usize = CASCADE_DIM * CASCADE_DIM * CASCADE_DIM; // 4,096 floats = 16,384 bytes
pub const ROTOR_DIM: usize = 16;
pub const MAX_CONTACT_NODES: usize = 64;
pub const MAX_CONTACT_EDGES: usize = 128;

pub const EDGE_UNILATERAL: u32 = 0;
pub const EDGE_CONTAINER_NESTING: u32 = 1;
pub const EDGE_PEG_DOCKING: u32 = 2;

// ============================================================================
// Core Data Structures
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TriadContactNode {
    pub id: u32,
    pub color: u32,
    pub x: f32,
    pub y: f32,
    pub theta: f32,
    pub vx: f32,
    pub vy: f32,
    pub omega: f32,
    pub mass: f32,
    pub radius: f32,
    pub is_fixed: u32,
    pub container_id: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TriadContactEdge {
    pub u: u32,
    pub v: u32,
    pub normal_x: f32,
    pub normal_y: f32,
    pub contact_distance: f32,
    pub is_active: u32,
    pub edge_type: u32, // 0 = unilateral contact, 1 = container nesting, 2 = peg docking
    pub _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct TriadMorseState {
    pub v_curr: f32,
    pub v_prev1: f32,
    pub v_prev2: f32,
    pub pending_v: f32,
    pub variance: f32,
    pub chi2_threshold: f32,
    pub tau_ref_ns: u64,
    pub pending_dt_ns: u64,
    pub pending_nis: f32,
    pub gate_status: i32, // 0 = NOMINAL, 1 = PENDING_IMPULSE, 2 = STEP_MANEUVER, 3 = GLINT_REJECTED
    pub total_glints: u32,
    pub total_steps: u32,
    pub initialized: u32,
    pub _pad: [u8; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct TriadTelemetry {
    pub cable_spike_recovery_rate: f32,
    pub glare_rejection_rate: f32,
    pub max_norm_drift: f32,
    pub max_trace_residual: f32,
    pub total_contact_nodes: u32,
    pub total_contact_edges: u32,
    pub execution_cycles: u32,
    pub parity_residual_f32: f32,
    pub _pad: [u8; 32],
}

/// Universal Static Arena (`< 1.2 MB` Fixed SRAM, 0 Heap Allocations).
/// Pairwise byte-disjoint, 64-byte cache-line aligned sub-buffers (Theorem 2.11).
#[repr(C, align(64))]
pub struct TriadUniversalArena {
    pub spatial_input: [f32; MAX_PIXELS],                     // 65,536 B (offset 0)
    pub spatial_output: [f32; MAX_PIXELS],                    // 65,536 B (offset 65,536)
    pub salience_map: [f32; MAX_PIXELS],                      // 65,536 B (offset 131,072)
    pub curl_buffer: [f32; MAX_PIXELS],                       // 65,536 B (offset 196,608)
    pub ring_buffer: [f32; RING_BUFFER_SIZE],                 // 524,288 B (offset 262,144)
    pub mask_clock: [u8; MAX_PIXELS],                         // 16,384 B (offset 786,432)
    pub mask_nope: [u8; MAX_PIXELS],                          // 16,384 B (offset 802,816)
    pub mask_glare: [u8; MAX_PIXELS],                         // 16,384 B (offset 819,200)
    pub mask_deferral: [u8; MAX_PIXELS],                      // 16,384 B (offset 835,584)
    pub triad_tensor_w: [f32; TRIAD_TENSOR_SIZE],             // 16,384 B (offset 851,968)
    pub cascade_w_rec: [f32; CASCADE_W_SIZE],                 // 16,384 B (offset 868,352)
    pub rotor_so16_a: [f32; ROTOR_DIM * ROTOR_DIM],           // 1,024 B  (offset 884,736)
    pub rotor_so16_r: [f32; ROTOR_DIM * ROTOR_DIM],           // 1,024 B  (offset 885,760)
    pub rotor_v_in: [f32; ROTOR_DIM],                         // 64 B     (offset 886,784)
    pub rotor_v_out: [f32; ROTOR_DIM],                        // 64 B     (offset 886,848)
    pub stiffness_so3_r: [f32; 16],                           // 64 B     (offset 886,912)
    pub stiffness_so6_m: [f32; 48],                           // 192 B    (offset 886,976)
    pub stiffness_c_base: [f32; 48],                          // 192 B    (offset 887,168)
    pub stiffness_c_rot: [f32; 48],                           // 192 B    (offset 887,360)
    pub contact_nodes: [TriadContactNode; MAX_CONTACT_NODES], // 3,072 B  (offset 887,552)
    pub contact_edges: [TriadContactEdge; MAX_CONTACT_EDGES], // 4,096 B  (offset 890,624)
    pub morse_state: TriadMorseState,                         // 64 B     (offset 894,720)
    pub telemetry: TriadTelemetry,                            // 64 B     (offset 894,784)
    pub step_counter: u32,                                    // 4 B      (offset 894,848)
    pub num_nodes: u32,                                       // 4 B
    pub num_edges: u32,                                       // 4 B
    pub ring_head: u32,                                       // 4 B
    pub width: u32,                                           // 4 B
    pub height: u32,                                          // 4 B
    pub last_radial_drift: f32,                               // 4 B
    pub last_trace_residual: f32,                             // 4 B
    pub _pad: [u8; 32],                                       // 32 B     (total size: 894,912 B)
}

// Compile-time static assertions verifying Theorem 2.11:
// 1. Total arena size == 894,912 B <= 1,258,291 B (< 1.2 MB fixed SRAM)
// 2. Struct size is a multiple of 64 bytes and alignment is 64 bytes
// 3. Every sub-buffer is 64-byte cache-line aligned and pairwise disjoint
const _: () = assert!(core::mem::size_of::<TriadUniversalArena>() == 894_912);
const _: () = assert!(core::mem::size_of::<TriadUniversalArena>() <= 1_258_291);
const _: () = assert!(core::mem::size_of::<TriadUniversalArena>().is_multiple_of(64));
const _: () = assert!(core::mem::align_of::<TriadUniversalArena>() == 64);
const _: () = assert!(core::mem::size_of::<TriadContactNode>() == 48);
const _: () = assert!(core::mem::size_of::<TriadContactEdge>() == 32);
const _: () = assert!(core::mem::size_of::<TriadMorseState>() == 64);
const _: () = assert!(core::mem::size_of::<TriadTelemetry>() == 64);
const _: () = assert!(core::mem::offset_of!(TriadUniversalArena, spatial_input) == 0);
const _: () = assert!(core::mem::offset_of!(TriadUniversalArena, spatial_output) == 65_536);
const _: () = assert!(core::mem::offset_of!(TriadUniversalArena, salience_map) == 131_072);
const _: () = assert!(core::mem::offset_of!(TriadUniversalArena, curl_buffer) == 196_608);
const _: () = assert!(core::mem::offset_of!(TriadUniversalArena, ring_buffer) == 262_144);
const _: () = assert!(core::mem::offset_of!(TriadUniversalArena, mask_clock) == 786_432);
const _: () = assert!(core::mem::offset_of!(TriadUniversalArena, mask_nope) == 802_816);
const _: () = assert!(core::mem::offset_of!(TriadUniversalArena, mask_glare) == 819_200);
const _: () = assert!(core::mem::offset_of!(TriadUniversalArena, mask_deferral) == 835_584);
const _: () = assert!(core::mem::offset_of!(TriadUniversalArena, triad_tensor_w) == 851_968);
const _: () = assert!(core::mem::offset_of!(TriadUniversalArena, cascade_w_rec) == 868_352);
const _: () = assert!(core::mem::offset_of!(TriadUniversalArena, rotor_so16_a) == 884_736);
const _: () = assert!(core::mem::offset_of!(TriadUniversalArena, rotor_so16_r) == 885_760);
const _: () = assert!(core::mem::offset_of!(TriadUniversalArena, rotor_v_in) == 886_784);
const _: () = assert!(core::mem::offset_of!(TriadUniversalArena, rotor_v_out) == 886_848);
const _: () = assert!(core::mem::offset_of!(TriadUniversalArena, stiffness_so3_r) == 886_912);
const _: () = assert!(core::mem::offset_of!(TriadUniversalArena, stiffness_so6_m) == 886_976);
const _: () = assert!(core::mem::offset_of!(TriadUniversalArena, stiffness_c_base) == 887_168);
const _: () = assert!(core::mem::offset_of!(TriadUniversalArena, stiffness_c_rot) == 887_360);
const _: () = assert!(core::mem::offset_of!(TriadUniversalArena, contact_nodes) == 887_552);
const _: () = assert!(core::mem::offset_of!(TriadUniversalArena, contact_edges) == 890_624);
const _: () = assert!(core::mem::offset_of!(TriadUniversalArena, morse_state) == 894_720);
const _: () = assert!(core::mem::offset_of!(TriadUniversalArena, telemetry) == 894_784);
const _: () = assert!(core::mem::offset_of!(TriadUniversalArena, step_counter) == 894_848);

const fn const_so16_identity() -> [f32; ROTOR_DIM * ROTOR_DIM] {
    let mut m = [0.0f32; ROTOR_DIM * ROTOR_DIM];
    let mut i = 0;
    while i < ROTOR_DIM {
        m[i * ROTOR_DIM + i] = 1.0;
        i += 1;
    }
    m
}

const fn const_so3_identity_padded() -> [f32; 16] {
    let mut m = [0.0f32; 16];
    // Contiguous 3x3 row-major identity in [0..9] (stride 3: indices 0, 4, 8)
    m[0] = 1.0;
    m[4] = 1.0;
    m[8] = 1.0;
    m
}

const fn const_so6_identity_padded() -> [f32; 48] {
    let mut m = [0.0f32; 48];
    // Contiguous 6x6 row-major identity in [0..36] (stride 6: indices 0, 7, 14, 21, 28, 35)
    let mut i = 0;
    while i < 6 {
        m[i * 6 + i] = 1.0;
        i += 1;
    }
    m
}

impl Default for TriadUniversalArena {
    fn default() -> Self {
        Self::new()
    }
}

impl TriadUniversalArena {
    pub const fn new() -> Self {
        Self {
            spatial_input: [0.0; MAX_PIXELS],
            spatial_output: [0.0; MAX_PIXELS],
            salience_map: [0.0; MAX_PIXELS],
            curl_buffer: [0.0; MAX_PIXELS],
            ring_buffer: [0.0; RING_BUFFER_SIZE],
            mask_clock: [0; MAX_PIXELS],
            mask_nope: [0; MAX_PIXELS],
            mask_glare: [0; MAX_PIXELS],
            mask_deferral: [0; MAX_PIXELS],
            triad_tensor_w: [0.0; TRIAD_TENSOR_SIZE],
            cascade_w_rec: [0.0; CASCADE_W_SIZE],
            rotor_so16_a: [0.0; ROTOR_DIM * ROTOR_DIM],
            rotor_so16_r: const_so16_identity(),
            rotor_v_in: [0.0; ROTOR_DIM],
            rotor_v_out: [0.0; ROTOR_DIM],
            stiffness_so3_r: const_so3_identity_padded(),
            stiffness_so6_m: const_so6_identity_padded(),
            stiffness_c_base: const_so6_identity_padded(),
            stiffness_c_rot: const_so6_identity_padded(),
            contact_nodes: [TriadContactNode {
                id: 0,
                color: 0,
                x: 0.0,
                y: 0.0,
                theta: 0.0,
                vx: 0.0,
                vy: 0.0,
                omega: 0.0,
                mass: 1.0,
                radius: 1.0,
                is_fixed: 0,
                container_id: -1,
            }; MAX_CONTACT_NODES],
            contact_edges: [TriadContactEdge {
                u: 0,
                v: 0,
                normal_x: 0.0,
                normal_y: 0.0,
                contact_distance: 0.0,
                is_active: 0,
                edge_type: 0,
                _pad: 0,
            }; MAX_CONTACT_EDGES],
            morse_state: TriadMorseState {
                v_curr: 0.0,
                v_prev1: 0.0,
                v_prev2: 0.0,
                pending_v: 0.0,
                variance: 1.0,
                chi2_threshold: 10.828,
                tau_ref_ns: 1_000_000_000,
                pending_dt_ns: 0,
                pending_nis: 0.0,
                gate_status: 0,
                total_glints: 0,
                total_steps: 0,
                initialized: 0,
                _pad: [0; 4],
            },
            telemetry: TriadTelemetry {
                cable_spike_recovery_rate: 1.0,
                glare_rejection_rate: 1.0,
                max_norm_drift: 0.0,
                max_trace_residual: 0.0,
                total_contact_nodes: 0,
                total_contact_edges: 0,
                execution_cycles: 0,
                parity_residual_f32: 0.0,
                _pad: [0; 32],
            },
            step_counter: 0,
            num_nodes: 0,
            num_edges: 0,
            ring_head: 0,
            width: SPATIAL_DIM as u32,
            height: SPATIAL_DIM as u32,
            last_radial_drift: 0.0,
            last_trace_residual: 0.0,
            _pad: [0; 32],
        }
    }

    /// Zero-initializes a 64-byte aligned [`TriadUniversalArena`] directly in place without
    /// allocating an 894 KB stack temporary, then populates all identity operators and defaults.
    ///
    /// # Safety
    /// If `ptr` is non-null and 64-byte aligned, it must point to at least
    /// `core::mem::size_of::<TriadUniversalArena>()` writable bytes.
    pub unsafe fn init_in_place(ptr: *mut Self) {
        if ptr.is_null() || ((ptr as usize) & 63) != 0 {
            return;
        }
        core::ptr::write_bytes(ptr as *mut u8, 0, core::mem::size_of::<Self>());
        let arena = &mut *ptr;
        for node in &mut arena.contact_nodes {
            node.mass = 1.0;
            node.radius = 1.0;
            node.container_id = -1;
        }
        arena.init_defaults();
    }

    pub fn init_defaults(&mut self) {
        self.step_counter = 0;
        self.num_nodes = 0;
        self.num_edges = 0;
        self.ring_head = 0;
        self.width = SPATIAL_DIM as u32;
        self.height = SPATIAL_DIM as u32;
        self.last_radial_drift = 0.0;
        self.last_trace_residual = 0.0;

        // Initialize rotor R as identity in SO(16)
        self.rotor_so16_r.fill(0.0);
        self.rotor_so16_a.fill(0.0);
        for i in 0..ROTOR_DIM {
            self.rotor_so16_r[i * ROTOR_DIM + i] = 1.0;
        }
        // Initialize 3x3 row-major rotation as identity in SO(3) (stride 3: 0, 4, 8)
        self.stiffness_so3_r.fill(0.0);
        for i in 0..3 {
            self.stiffness_so3_r[i * 3 + i] = 1.0;
        }
        // Initialize 6x6 Kelvin-Mandel rotor and stiffness matrices as identity in SO(6) (stride 6)
        self.stiffness_so6_m.fill(0.0);
        self.stiffness_c_base.fill(0.0);
        self.stiffness_c_rot.fill(0.0);
        for i in 0..6 {
            self.stiffness_so6_m[i * 6 + i] = 1.0;
            self.stiffness_c_base[i * 6 + i] = 1.0;
            self.stiffness_c_rot[i * 6 + i] = 1.0;
        }
        self.morse_state = TriadMorseState {
            v_curr: 0.0,
            v_prev1: 0.0,
            v_prev2: 0.0,
            pending_v: 0.0,
            variance: 1.0,
            chi2_threshold: 10.828,
            tau_ref_ns: 1_000_000_000,
            pending_dt_ns: 0,
            pending_nis: 0.0,
            gate_status: 0,
            total_glints: 0,
            total_steps: 0,
            initialized: 0,
            _pad: [0; 4],
        };
        self.telemetry = TriadTelemetry {
            cable_spike_recovery_rate: 1.0,
            glare_rejection_rate: 1.0,
            max_norm_drift: 0.0,
            max_trace_residual: 0.0,
            total_contact_nodes: 0,
            total_contact_edges: 0,
            execution_cycles: 0,
            parity_residual_f32: 0.0,
            _pad: [0; 32],
        };
    }

    /// Mutating state step (guarantees `Delta x_t != 0`).
    pub fn step(&mut self) {
        self.step_counter = self.step_counter.wrapping_add(1);
        self.ring_head = (self.ring_head + 1) % 8;
        self.telemetry.execution_cycles = self.telemetry.execution_cycles.wrapping_add(1);

        // Core hint black-box to prevent compiler dead-code elimination
        core::hint::black_box(&mut self.step_counter);
        core::hint::black_box(&mut self.ring_head);
    }

    /// Safe `#![no_std]` slice wrapper for Operator 1 (canonical).
    /// Uses `self.triad_tensor_w` when `d <= 16` and non-zero, otherwise falls back to the cyclic tie-breaker.
    pub fn skew_triad_step_f32(&mut self, u: &[f32], v: &mut [f32], gamma: f32) -> i32 {
        let d = u.len().min(v.len());
        if d == 0 || d > MAX_TRIAD_STEP_DIM {
            return -1;
        }
        let w_opt =
            if d <= TRIAD_DIM && self.triad_tensor_w[..(d * d * d)].iter().any(|&x| x != 0.0) {
                Some(&self.triad_tensor_w[..(d * d * d)])
            } else {
                None
            };
        let mut v_out = [0.0f32; MAX_TRIAD_STEP_DIM];
        let rc = safe_core::skew_triad_step_f32(&u[..d], &v[..d], w_opt, gamma, &mut v_out[..d]);
        if rc == 0 {
            v[..d].copy_from_slice(&v_out[..d]);
            self.step();
        }
        rc
    }

    /// Safe `#![no_std]` slice wrapper for Operator 1 (domain-native alias).
    pub fn so_skew_tiebreaker_f32(&mut self, u: &[f32], v: &mut [f32], gamma: f32) -> i32 {
        self.skew_triad_step_f32(u, v, gamma)
    }

    /// Safe `#![no_std]` slice wrapper for Operator 2 (canonical).
    /// Uses `self.cascade_w_rec` when non-zero, otherwise falls back to the cyclic tie-breaker.
    pub fn slow_fast_cascade_k16_f32(&mut self, u: &[f32], v: &mut [f32], gamma: f32) -> i32 {
        if u.len() < CASCADE_DIM || v.len() < CASCADE_DIM {
            return -1;
        }
        let Ok(u_arr) = <&[f32; CASCADE_DIM]>::try_from(&u[..CASCADE_DIM]) else {
            return -1;
        };
        let Ok(v_arr) = <&[f32; CASCADE_DIM]>::try_from(&v[..CASCADE_DIM]) else {
            return -1;
        };
        let w_opt = if self.cascade_w_rec.iter().any(|&x| x != 0.0) {
            Some(&self.cascade_w_rec)
        } else {
            None
        };
        let mut v_out = [0.0f32; CASCADE_DIM];
        match safe_core::slow_fast_cascade_k16_f32(u_arr, v_arr, w_opt, 16, gamma, &mut v_out) {
            Ok(drift) => {
                v[..CASCADE_DIM].copy_from_slice(&v_out);
                self.last_radial_drift = drift;
                if drift > self.telemetry.max_norm_drift {
                    self.telemetry.max_norm_drift = drift;
                }
                self.step();
                0
            }
            Err(rc) => rc,
        }
    }

    /// Safe `#![no_std]` slice wrapper for Operator 2 (domain-native alias).
    pub fn spherical_cascade_integrator_f32(&mut self, u: &[f32], v: &mut [f32]) -> i32 {
        self.slow_fast_cascade_k16_f32(u, v, 0.05)
    }

    /// Safe `#![no_std]` slice wrapper for Operator 3 coordinate-plane Cayley rotor (canonical).
    pub fn cayley_rotor_so16_step_f32(
        &mut self,
        u_idx: u32,
        v_idx: u32,
        alpha: f32,
        v: &mut [f32],
    ) -> i32 {
        if v.len() < ROTOR_DIM {
            return -1;
        }
        self.rotor_v_in.copy_from_slice(&v[..ROTOR_DIM]);
        match safe_core::cayley_rotor_so16_step_f32(
            u_idx as usize,
            v_idx as usize,
            alpha,
            Some(&self.rotor_v_in),
            Some(&mut self.rotor_v_out),
            Some(&mut self.rotor_so16_r),
        ) {
            Ok(drift) => {
                v[..ROTOR_DIM].copy_from_slice(&self.rotor_v_out);
                self.last_radial_drift = drift;
                if drift > self.telemetry.max_norm_drift {
                    self.telemetry.max_norm_drift = drift;
                }
                self.step();
                0
            }
            Err(rc) => rc,
        }
    }

    /// Safe `#![no_std]` slice wrapper for Operator 3 (domain-native alias).
    pub fn cayley_attitude_update_f32(
        &mut self,
        u_idx: u32,
        v_idx: u32,
        alpha: f32,
        v: &mut [f32],
    ) -> i32 {
        self.cayley_rotor_so16_step_f32(u_idx, v_idx, alpha, v)
    }

    /// Safe `#![no_std]` slice wrapper for Operator 3 arbitrary-vector Rank-2 Cayley rotor.
    pub fn cayley_rotor_so16_vectors_f32(
        &mut self,
        u_vec: &[f32],
        v_vec: &[f32],
        alpha: f32,
        v: &mut [f32],
    ) -> i32 {
        if u_vec.len() < ROTOR_DIM || v_vec.len() < ROTOR_DIM || v.len() < ROTOR_DIM {
            return -1;
        }
        let Ok(u_arr) = <&[f32; ROTOR_DIM]>::try_from(&u_vec[..ROTOR_DIM]) else {
            return -1;
        };
        let Ok(v_arr) = <&[f32; ROTOR_DIM]>::try_from(&v_vec[..ROTOR_DIM]) else {
            return -1;
        };
        self.rotor_v_in.copy_from_slice(&v[..ROTOR_DIM]);
        match safe_core::cayley_rotor_so16_vectors_f32(
            u_arr,
            v_arr,
            alpha,
            &self.rotor_v_in,
            &mut self.rotor_v_out,
        ) {
            Ok(drift) => {
                v[..ROTOR_DIM].copy_from_slice(&self.rotor_v_out);
                self.last_radial_drift = drift;
                if drift > self.telemetry.max_norm_drift {
                    self.telemetry.max_norm_drift = drift;
                }
                self.step();
                0
            }
            Err(rc) => rc,
        }
    }

    /// Safe `#![no_std]` slice wrapper for Operator 4 2D Beltrami-Morse gate (canonical).
    pub fn beltrami_morse_gate_f32(
        &mut self,
        input_frame: &[f32],
        prev_frame: Option<&[f32]>,
        use_clock_mask: bool,
        width: u32,
        height: u32,
        mad_floor_out: &mut f32,
    ) -> i32 {
        let Some(total) = (width as usize).checked_mul(height as usize) else {
            return -1;
        };
        if total == 0 || total > MAX_PIXELS || input_frame.len() < total {
            return -1;
        }
        let prev_slice = match prev_frame {
            Some(pf) if pf.len() >= total => Some(&pf[..total]),
            Some(_) => return -1,
            None => None,
        };
        self.spatial_input[..total].copy_from_slice(&input_frame[..total]);
        let clock_slice = if use_clock_mask {
            Some(&self.mask_clock[..total])
        } else {
            None
        };
        let rc = safe_core::beltrami_morse_gate_f32(
            &self.spatial_input[..total],
            prev_slice,
            clock_slice,
            width as usize,
            height as usize,
            Some(&mut self.salience_map[..total]),
            Some(&mut self.mask_deferral[..total]),
            Some(mad_floor_out),
        );
        if rc == 0 {
            self.width = width;
            self.height = height;
            self.step();
        }
        rc
    }

    /// Safe `#![no_std]` slice wrapper for Operator 4 2D Beltrami-Morse gate (domain-native alias).
    pub fn morse_innovation_gate_f32(
        &mut self,
        input_frame: &[f32],
        prev_frame: Option<&[f32]>,
        use_clock_mask: bool,
        width: u32,
        height: u32,
        mad_floor_out: &mut f32,
    ) -> i32 {
        self.beltrami_morse_gate_f32(
            input_frame,
            prev_frame,
            use_clock_mask,
            width,
            height,
            mad_floor_out,
        )
    }

    /// Safe `#![no_std]` wrapper for Operator 4 1D discrete Morse innovation gate.
    pub fn morse_gate_step_1d_f32(&mut self, observation: f32, delta_t_ns: u64) -> i32 {
        let rc = safe_core::morse_gate_step_1d_f32(&mut self.morse_state, observation, delta_t_ns);
        if rc >= 0 {
            self.step();
        }
        rc
    }

    /// Safe `#![no_std]` slice wrapper for Operator 5 `SO(6)` Kelvin-Mandel stiffness rotor (canonical).
    pub fn kelvin_mandel_so6_rotor_f32(&mut self, r_so3: &[f32; 9], c_base: &[f32; 36]) -> i32 {
        self.stiffness_so3_r[..9].copy_from_slice(r_so3);
        self.stiffness_c_base[..36].copy_from_slice(c_base);
        let mut m6 = [0.0f32; 36];
        let mut c_rot = [0.0f32; 36];
        match safe_core::kelvin_mandel_so6_rotor_f32(r_so3, c_base, Some(&mut m6), Some(&mut c_rot))
        {
            Ok(residual) => {
                self.stiffness_so6_m[..36].copy_from_slice(&m6);
                self.stiffness_c_rot[..36].copy_from_slice(&c_rot);
                self.last_trace_residual = residual;
                if residual > self.telemetry.max_trace_residual {
                    self.telemetry.max_trace_residual = residual;
                }
                self.step();
                0
            }
            Err(rc) => rc,
        }
    }

    /// Safe `#![no_std]` slice wrapper for Operator 5 (domain-native alias).
    pub fn anisotropic_stiffness_rotor_f32(
        &mut self,
        r_so3: &[f32; 9],
        c_base: &[f32; 36],
    ) -> i32 {
        self.kelvin_mandel_so6_rotor_f32(r_so3, c_base)
    }

    /// Safe `#![no_std]` wrapper for Operator 6 `SE(2)` contact sheaf step (canonical).
    pub fn contact_sheaf_se2_step_f32(
        &mut self,
        ego_id: u32,
        dx: f32,
        dy: f32,
        out_dx: &mut f32,
        out_dy: &mut f32,
    ) -> i32 {
        let n_nodes = self.num_nodes as usize;
        let n_edges = self.num_edges as usize;
        if n_nodes == 0 || n_nodes > MAX_CONTACT_NODES || n_edges > MAX_CONTACT_EDGES {
            return -1;
        }
        match safe_core::contact_sheaf_se2_step_f32(
            &mut self.contact_nodes[..n_nodes],
            &self.contact_edges[..n_edges],
            ego_id,
            dx,
            dy,
        ) {
            Ok((proj_dx, proj_dy)) => {
                *out_dx = proj_dx;
                *out_dy = proj_dy;
                self.telemetry.total_contact_nodes = self.num_nodes;
                self.telemetry.total_contact_edges = self.num_edges;
                self.step();
                0
            }
            Err(rc) => rc,
        }
    }

    /// Safe `#![no_std]` wrapper for Operator 6 (domain-native alias).
    pub fn rigid_contact_coboundary_solver_f32(
        &mut self,
        ego_id: u32,
        dx: f32,
        dy: f32,
        out_dx: &mut f32,
        out_dy: &mut f32,
    ) -> i32 {
        self.contact_sheaf_se2_step_f32(ego_id, dx, dy, out_dx, out_dy)
    }

    /// Safe `#![no_std]` wrapper for Operator 6 (`SE(2)` contact projection alias).
    pub fn se2_contact_projection_f32(
        &mut self,
        ego_id: u32,
        dx: f32,
        dy: f32,
        out_dx: &mut f32,
        out_dy: &mut f32,
    ) -> i32 {
        self.contact_sheaf_se2_step_f32(ego_id, dx, dy, out_dx, out_dy)
    }

    /// Safe `#![no_std]` slice wrapper for Operator 6 continuity clutter filter.
    pub fn continuity_clutter_filter_f32(
        &mut self,
        current: &[f32],
        previous: &[f32],
        threshold: f32,
    ) -> i32 {
        let count = current.len().min(previous.len());
        if count == 0 || count > MAX_PIXELS {
            return -1;
        }
        let rc = safe_core::continuity_clutter_filter_f32(
            &current[..count],
            &previous[..count],
            Some(&mut self.mask_clock[..count]),
            Some(&mut self.mask_nope[..count]),
            threshold,
        );
        if rc == 0 {
            self.step();
        }
        rc
    }
}

#[repr(transparent)]
struct SyncArena(core::cell::UnsafeCell<TriadUniversalArena>);

// SAFETY: C-ABI callers manage external synchronization when mutating the global arena
// returned by `triad_arena_global()`. Internal operators never mutate `GLOBAL_ARENA`.
unsafe impl Sync for SyncArena {}

static GLOBAL_ARENA: SyncArena = SyncArena(core::cell::UnsafeCell::new(TriadUniversalArena::new()));
static GLOBAL_ARENA_LOCK: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

// ============================================================================
// FFI Defensive Boundary Helpers
// ============================================================================

#[inline(always)]
fn byte_ranges_overlap(a_addr: usize, a_bytes: usize, b_addr: usize, b_bytes: usize) -> bool {
    if a_bytes == 0 || b_bytes == 0 {
        return false;
    }
    a_addr < b_addr.saturating_add(b_bytes) && b_addr < a_addr.saturating_add(a_bytes)
}

#[inline(always)]
fn ptr_aligned_or_null<T>(ptr: *const T) -> bool {
    ptr.is_null() || ptr.is_aligned()
}

#[inline(always)]
fn ptr_mut_aligned_or_null<T>(ptr: *mut T) -> bool {
    ptr.is_null() || ptr.is_aligned()
}

// ============================================================================
// Operator 1 FFI Shims: skew_triad_step_f32 / so_skew_tiebreaker_f32
// ============================================================================

/// Evaluates the skew-symmetric bilinear triad operator `B_W(u, v)` in `so(dim)`.
///
/// # Safety
/// `u`, `v`, and `b_uv_out` must point to valid, aligned buffers of at least `dim` elements
/// (`1 <= dim <= MAX_TRIAD_STEP_DIM`). If `w` is non-null, it must be aligned and point to at
/// least `dim * dim * dim` elements.
#[inline]
pub unsafe fn eval_skew_triad_operator(
    u: *const f32,
    v: *const f32,
    w: *const f32,
    dim: usize,
    b_uv_out: *mut f32,
) {
    if u.is_null()
        || v.is_null()
        || b_uv_out.is_null()
        || !u.is_aligned()
        || !v.is_aligned()
        || !b_uv_out.is_aligned()
        || !ptr_aligned_or_null(w)
        || dim == 0
        || dim > MAX_TRIAD_STEP_DIM
    {
        return;
    }
    let mut u_buf = [0.0f32; MAX_TRIAD_STEP_DIM];
    let mut v_buf = [0.0f32; MAX_TRIAD_STEP_DIM];
    core::ptr::copy_nonoverlapping(u, u_buf.as_mut_ptr(), dim);
    core::ptr::copy_nonoverlapping(v, v_buf.as_mut_ptr(), dim);

    let w_slice = if w.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts(w, dim * dim * dim))
    };
    let mut b_buf = [0.0f32; MAX_TRIAD_STEP_DIM];
    let rc = safe_core::eval_skew_triad_operator(&u_buf[..dim], &v_buf[..dim], w_slice, &mut b_buf[..dim]);
    if rc == 0 {
        core::ptr::copy_nonoverlapping(b_buf.as_ptr(), b_uv_out, dim);
    }
}

/// Performs one spherical triad retraction step (Theorems 2.1–2.3).
///
/// # Safety
/// `u`, `v`, and `v_out` must be valid, aligned pointers to `dim` `f32` elements (or null, which
/// returns `-1`). If `w` is non-null, it must be aligned and point to `dim^3` `f32` elements.
#[no_mangle]
pub unsafe extern "C" fn skew_triad_step_f32(
    u: *const f32,
    v: *const f32,
    w: *const f32,
    dim: i32,
    gamma: f32,
    v_out: *mut f32,
) -> i32 {
    if u.is_null()
        || v.is_null()
        || v_out.is_null()
        || !u.is_aligned()
        || !v.is_aligned()
        || !v_out.is_aligned()
        || !ptr_aligned_or_null(w)
        || dim <= 0
        || dim > MAX_TRIAD_STEP_DIM as i32
        || !gamma.is_finite()
    {
        return -1;
    }
    let d = dim as usize;

    // Buffer inputs onto stack so in-place / aliased calls (`v_out == v` or `u`) have zero UB
    let mut u_buf = [0.0f32; MAX_TRIAD_STEP_DIM];
    let mut v_buf = [0.0f32; MAX_TRIAD_STEP_DIM];
    core::ptr::copy_nonoverlapping(u, u_buf.as_mut_ptr(), d);
    core::ptr::copy_nonoverlapping(v, v_buf.as_mut_ptr(), d);

    let w_slice = if w.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts(w, d * d * d))
    };

    let mut out_buf = [0.0f32; MAX_TRIAD_STEP_DIM];
    let rc = safe_core::skew_triad_step_f32(&u_buf[..d], &v_buf[..d], w_slice, gamma, &mut out_buf[..d]);

    if rc == 0 {
        core::ptr::copy_nonoverlapping(out_buf.as_ptr(), v_out, d);
    }
    rc
}

/// Domain-native C-ABI alias for [`skew_triad_step_f32`].
///
/// # Safety
/// Same pointer requirements as [`skew_triad_step_f32`].
#[no_mangle]
pub unsafe extern "C" fn so_skew_tiebreaker_f32(
    u: *const f32,
    v: *const f32,
    w: *const f32,
    dim: i32,
    gamma: f32,
    v_out: *mut f32,
) -> i32 {
    skew_triad_step_f32(u, v, w, dim, gamma, v_out)
}

// ============================================================================
// Operator 2 FFI Shims: slow_fast_cascade_k16_f32 / spherical_cascade_integrator_f32
// ============================================================================

/// Multi-step unrolled Slow-Fast spherical triad cascade (Theorem 2.6).
///
/// # Safety
/// `u`, `v_in`, and `v_out` must be aligned pointers to at least `CASCADE_DIM` (16) `f32` elements.
/// If `w_rec` is non-null, it must be aligned and point to at least `CASCADE_W_SIZE` (4096) `f32` elements.
#[no_mangle]
pub unsafe extern "C" fn slow_fast_cascade_k16_f32(
    u: *const f32,
    v_in: *const f32,
    w_rec: *const f32,
    k_steps: i32,
    gamma: f32,
    v_out: *mut f32,
    radial_drift_out: *mut f32,
) -> i32 {
    if u.is_null()
        || v_in.is_null()
        || v_out.is_null()
        || !u.is_aligned()
        || !v_in.is_aligned()
        || !v_out.is_aligned()
        || !ptr_aligned_or_null(w_rec)
        || !ptr_mut_aligned_or_null(radial_drift_out)
        || k_steps <= 0
        || k_steps > 16
        || !gamma.is_finite()
    {
        return -1;
    }

    let mut u_buf = [0.0f32; CASCADE_DIM];
    let mut v_buf = [0.0f32; CASCADE_DIM];
    core::ptr::copy_nonoverlapping(u, u_buf.as_mut_ptr(), CASCADE_DIM);
    core::ptr::copy_nonoverlapping(v_in, v_buf.as_mut_ptr(), CASCADE_DIM);

    let w_opt = if w_rec.is_null() {
        None
    } else {
        Some(&*(w_rec as *const [f32; CASCADE_W_SIZE]))
    };

    let mut out_buf = [0.0f32; CASCADE_DIM];
    let result = safe_core::slow_fast_cascade_k16_f32(
        &u_buf,
        &v_buf,
        w_opt,
        k_steps as usize,
        gamma,
        &mut out_buf,
    );
    let _ = w_opt;

    match result {
        Ok(drift) => {
            core::ptr::copy_nonoverlapping(out_buf.as_ptr(), v_out, CASCADE_DIM);
            if !radial_drift_out.is_null() {
                *radial_drift_out = drift;
            }
            0
        }
        Err(rc) => rc,
    }
}

/// Domain-native C-ABI alias for [`slow_fast_cascade_k16_f32`].
///
/// # Safety
/// Same pointer requirements as [`slow_fast_cascade_k16_f32`].
#[no_mangle]
pub unsafe extern "C" fn spherical_cascade_integrator_f32(
    u: *const f32,
    v_in: *const f32,
    w_rec: *const f32,
    k_steps: i32,
    gamma: f32,
    v_out: *mut f32,
    radial_drift_out: *mut f32,
) -> i32 {
    slow_fast_cascade_k16_f32(u, v_in, w_rec, k_steps, gamma, v_out, radial_drift_out)
}

// ============================================================================
// Operator 3 FFI Shims: cayley_rotor_so16_step_f32 / cayley_rotor_so16_vectors_f32
// ============================================================================

/// Closed-form rank-2 Cayley rotor in `SO(16)` (Theorem 2.10a).
///
/// # Safety
/// If non-null, `v_in` and `v_out` must be aligned pointers to at least 16 `f32` elements, and
/// `r_out` must be an aligned pointer to 256 `f32` elements.
#[no_mangle]
pub unsafe extern "C" fn cayley_rotor_so16_step_f32(
    u_idx: u32,
    v_idx: u32,
    alpha: f32,
    v_in: *const f32,
    v_out: *mut f32,
    r_out: *mut f32,
    norm_drift_out: *mut f32,
) -> i32 {
    if u_idx >= ROTOR_DIM as u32
        || v_idx >= ROTOR_DIM as u32
        || !alpha.is_finite()
        || !ptr_aligned_or_null(v_in)
        || !ptr_mut_aligned_or_null(v_out)
        || !ptr_mut_aligned_or_null(r_out)
        || !ptr_mut_aligned_or_null(norm_drift_out)
    {
        return -1;
    }

    let has_vec = !v_in.is_null() && !v_out.is_null();
    let mut v_in_buf = [0.0f32; ROTOR_DIM];
    if has_vec {
        core::ptr::copy_nonoverlapping(v_in, v_in_buf.as_mut_ptr(), ROTOR_DIM);
    }

    let mut v_out_buf = [0.0f32; ROTOR_DIM];
    let mut r_buf = [0.0f32; ROTOR_DIM * ROTOR_DIM];

    let result = safe_core::cayley_rotor_so16_step_f32(
        u_idx as usize,
        v_idx as usize,
        alpha,
        if has_vec { Some(&v_in_buf) } else { None },
        if has_vec { Some(&mut v_out_buf) } else { None },
        if !r_out.is_null() {
            Some(&mut r_buf)
        } else {
            None
        },
    );

    match result {
        Ok(drift) => {
            if !r_out.is_null() {
                core::ptr::copy_nonoverlapping(r_buf.as_ptr(), r_out, ROTOR_DIM * ROTOR_DIM);
            }
            if has_vec {
                core::ptr::copy_nonoverlapping(v_out_buf.as_ptr(), v_out, ROTOR_DIM);
            }
            if !norm_drift_out.is_null() {
                *norm_drift_out = drift;
            }
            0
        }
        Err(rc) => rc,
    }
}

/// Domain-native C-ABI alias for [`cayley_rotor_so16_step_f32`].
///
/// # Safety
/// Same pointer requirements as [`cayley_rotor_so16_step_f32`].
#[no_mangle]
pub unsafe extern "C" fn cayley_attitude_update_f32(
    u_idx: u32,
    v_idx: u32,
    alpha: f32,
    v_in: *const f32,
    v_out: *mut f32,
    r_out: *mut f32,
    norm_drift_out: *mut f32,
) -> i32 {
    cayley_rotor_so16_step_f32(u_idx, v_idx, alpha, v_in, v_out, r_out, norm_drift_out)
}

/// Generalized vector-pair Rank-2 `so(16)` Cayley rotor `(I - Omega)^(-1)(I + Omega)` for
/// arbitrary non-zero vectors `u, v in R^16` via Gram-Schmidt wedge orthonormalization.
///
/// # Safety
/// `u_vec`, `v_vec`, `v_in`, and `v_out` must be aligned pointers to at least 16 `f32` elements.
#[no_mangle]
pub unsafe extern "C" fn cayley_rotor_so16_vectors_f32(
    u_vec: *const f32,
    v_vec: *const f32,
    alpha: f32,
    v_in: *const f32,
    v_out: *mut f32,
    norm_drift_out: *mut f32,
) -> i32 {
    if u_vec.is_null()
        || v_vec.is_null()
        || v_in.is_null()
        || v_out.is_null()
        || !u_vec.is_aligned()
        || !v_vec.is_aligned()
        || !v_in.is_aligned()
        || !v_out.is_aligned()
        || !ptr_mut_aligned_or_null(norm_drift_out)
        || !alpha.is_finite()
    {
        return -1;
    }

    let mut u_buf = [0.0f32; ROTOR_DIM];
    let mut v_buf = [0.0f32; ROTOR_DIM];
    let mut vin_buf = [0.0f32; ROTOR_DIM];
    core::ptr::copy_nonoverlapping(u_vec, u_buf.as_mut_ptr(), ROTOR_DIM);
    core::ptr::copy_nonoverlapping(v_vec, v_buf.as_mut_ptr(), ROTOR_DIM);
    core::ptr::copy_nonoverlapping(v_in, vin_buf.as_mut_ptr(), ROTOR_DIM);

    let mut vout_buf = [0.0f32; ROTOR_DIM];
    match safe_core::cayley_rotor_so16_vectors_f32(&u_buf, &v_buf, alpha, &vin_buf, &mut vout_buf) {
        Ok(drift) => {
            core::ptr::copy_nonoverlapping(vout_buf.as_ptr(), v_out, ROTOR_DIM);
            if !norm_drift_out.is_null() {
                *norm_drift_out = drift;
            }
            0
        }
        Err(rc) => rc,
    }
}

// ============================================================================
// Operator 4 FFI Shims: MAD Floor / Beltrami-Morse 2D / Morse Gate 1D
// ============================================================================

/// Deterministic 256-sample strided stack MAD floor algorithm (`idx * 64 % total_pixels`).
///
/// # Safety
/// `salience` must be an aligned pointer to at least `total_pixels` `f32` elements. If `clock_mask`
/// is non-null, it must point to at least `total_pixels` `u8` elements.
#[no_mangle]
pub unsafe extern "C" fn compute_spatial_mad_floor_256_c(
    salience: *const f32,
    clock_mask: *const u8,
    total_pixels: usize,
) -> f32 {
    if salience.is_null() || !salience.is_aligned() || total_pixels == 0 {
        return 0.0;
    }
    let Some(bytes) = total_pixels.checked_mul(core::mem::size_of::<f32>()) else {
        return 0.0;
    };
    if bytes > isize::MAX as usize {
        return 0.0;
    }
    let sal_slice = core::slice::from_raw_parts(salience, total_pixels);
    let clock_slice = if clock_mask.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts(clock_mask, total_pixels))
    };
    safe_core::compute_spatial_mad_floor_256(sal_slice, clock_slice)
}

/// 2D Beltrami exterior curl salience filter + 256-sample strided MAD floor + spike mask (Theorem 2.7).
/// Zero heap allocation and zero hidden global state mutation (reentrant & thread-safe for arbitrary image sizes).
///
/// # Safety
/// `input_frame` must be an aligned pointer to at least `width * height` `f32` elements. If non-null,
/// `prev_frame` and `salience_out` must be aligned pointers to `width * height` `f32` elements
/// (`salience_out` must not overlap inputs or other outputs), and `clock_mask` / `spike_mask_out`
/// must point to `width * height` non-overlapping `u8` elements.
#[no_mangle]
pub unsafe extern "C" fn beltrami_morse_gate_f32(
    input_frame: *const f32,
    prev_frame: *const f32,
    clock_mask: *const u8,
    width: u32,
    height: u32,
    salience_out: *mut f32,
    spike_mask_out: *mut u8,
    mad_floor_out: *mut f32,
) -> i32 {
    if input_frame.is_null()
        || !input_frame.is_aligned()
        || !ptr_aligned_or_null(prev_frame)
        || !ptr_mut_aligned_or_null(salience_out)
        || !ptr_mut_aligned_or_null(mad_floor_out)
        || width == 0
        || height == 0
        || width > i32::MAX as u32
        || height > i32::MAX as u32
    {
        return -1;
    }
    let w = width as usize;
    let h = height as usize;
    let Some((total, bytes)) = safe_core::checked_frame_pixels(w, h) else {
        return -1;
    };

    // Defensive overlap checks before creating mutable Rust slices.
    // Note: `prev_frame == input_frame` is permitted (both are shared `&[f32]`).
    let in_addr = input_frame as usize;
    if !salience_out.is_null() {
        let sal_addr = salience_out as usize;
        if byte_ranges_overlap(in_addr, bytes, sal_addr, bytes) {
            return -1;
        }
        if !prev_frame.is_null()
            && byte_ranges_overlap(prev_frame as usize, bytes, sal_addr, bytes)
        {
            return -1;
        }
        if !clock_mask.is_null()
            && byte_ranges_overlap(clock_mask as usize, total, sal_addr, bytes)
        {
            return -1;
        }
        if !spike_mask_out.is_null()
            && byte_ranges_overlap(spike_mask_out as usize, total, sal_addr, bytes)
        {
            return -1;
        }
    }
    if !spike_mask_out.is_null() {
        let sp_addr = spike_mask_out as usize;
        if byte_ranges_overlap(in_addr, bytes, sp_addr, total) {
            return -1;
        }
        if !prev_frame.is_null() && byte_ranges_overlap(prev_frame as usize, bytes, sp_addr, total)
        {
            return -1;
        }
        if !clock_mask.is_null() && byte_ranges_overlap(clock_mask as usize, total, sp_addr, total)
        {
            return -1;
        }
    }

    let in_slice = core::slice::from_raw_parts(input_frame, total);
    let prev_slice = if prev_frame.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts(prev_frame, total))
    };
    let clock_slice = if clock_mask.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts(clock_mask, total))
    };
    let sal_slice = if salience_out.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts_mut(salience_out, total))
    };
    let spike_slice = if spike_mask_out.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts_mut(spike_mask_out, total))
    };

    let mut mad_floor = 0.0f32;
    let rc = safe_core::beltrami_morse_gate_f32(
        in_slice,
        prev_slice,
        clock_slice,
        w,
        h,
        sal_slice,
        spike_slice,
        Some(&mut mad_floor),
    );
    if rc == 0 && !mad_floor_out.is_null() {
        *mad_floor_out = mad_floor;
    }
    rc
}

/// Domain-native C-ABI alias for [`beltrami_morse_gate_f32`].
///
/// # Safety
/// Same pointer requirements as [`beltrami_morse_gate_f32`].
#[no_mangle]
pub unsafe extern "C" fn morse_innovation_gate_f32(
    input_frame: *const f32,
    prev_frame: *const f32,
    clock_mask: *const u8,
    width: u32,
    height: u32,
    salience_out: *mut f32,
    spike_mask_out: *mut u8,
    mad_floor_out: *mut f32,
) -> i32 {
    beltrami_morse_gate_f32(
        input_frame,
        prev_frame,
        clock_mask,
        width,
        height,
        salience_out,
        spike_mask_out,
        mad_floor_out,
    )
}

/// 1D 3-point discrete Morse innovation gate with 1-sample causal deferral (Theorem 2.7).
///
/// # Safety
/// `gate` must be an aligned pointer to a valid [`TriadMorseState`] struct (or null, which returns `-1`).
#[no_mangle]
pub unsafe extern "C" fn morse_gate_step_1d_f32(
    gate: *mut TriadMorseState,
    observation: f32,
    delta_t_ns: u64,
) -> i32 {
    if gate.is_null() || !gate.is_aligned() || !observation.is_finite() {
        return -1;
    }
    safe_core::morse_gate_step_1d_f32(&mut *gate, observation, delta_t_ns)
}

// ============================================================================
// Operator 5 FFI Shims: SO(6) Kelvin-Mandel Stiffness Rotor
// ============================================================================

/// `SO(6)` Kelvin-Mandel stiffness rotor in `f32` (Theorem 2.7).
///
/// # Safety
/// `r_so3` must be an aligned pointer to 9 `f32` elements and `c_base` must be an aligned pointer
/// to 36 `f32` elements. If non-null, `m_so6_out` and `c_rot_out` must be aligned pointers to 36
/// `f32` elements (aliasing with inputs is safely handled via stack buffering).
#[no_mangle]
pub unsafe extern "C" fn kelvin_mandel_so6_rotor_f32(
    r_so3: *const f32,
    c_base: *const f32,
    m_so6_out: *mut f32,
    c_rot_out: *mut f32,
    trace_residual_out: *mut f32,
) -> i32 {
    if r_so3.is_null()
        || c_base.is_null()
        || !r_so3.is_aligned()
        || !c_base.is_aligned()
        || !ptr_mut_aligned_or_null(m_so6_out)
        || !ptr_mut_aligned_or_null(c_rot_out)
        || !ptr_mut_aligned_or_null(trace_residual_out)
    {
        return -1;
    }

    let mut r3_buf = [0.0f32; 9];
    let mut c_buf = [0.0f32; 36];
    core::ptr::copy_nonoverlapping(r_so3, r3_buf.as_mut_ptr(), 9);
    core::ptr::copy_nonoverlapping(c_base, c_buf.as_mut_ptr(), 36);

    let mut m6_buf = [0.0f32; 36];
    let mut c_rot_buf = [0.0f32; 36];
    match safe_core::kelvin_mandel_so6_rotor_f32(
        &r3_buf,
        &c_buf,
        if !m_so6_out.is_null() {
            Some(&mut m6_buf)
        } else {
            None
        },
        if !c_rot_out.is_null() {
            Some(&mut c_rot_buf)
        } else {
            None
        },
    ) {
        Ok(residual) => {
            if !m_so6_out.is_null() {
                core::ptr::copy_nonoverlapping(m6_buf.as_ptr(), m_so6_out, 36);
            }
            if !c_rot_out.is_null() {
                core::ptr::copy_nonoverlapping(c_rot_buf.as_ptr(), c_rot_out, 36);
            }
            if !trace_residual_out.is_null() {
                *trace_residual_out = residual;
            }
            0
        }
        Err(rc) => rc,
    }
}

/// Domain-native C-ABI alias for [`kelvin_mandel_so6_rotor_f32`].
///
/// # Safety
/// Same pointer requirements as [`kelvin_mandel_so6_rotor_f32`].
#[no_mangle]
pub unsafe extern "C" fn anisotropic_stiffness_rotor_f32(
    r_so3: *const f32,
    c_base: *const f32,
    m_so6_out: *mut f32,
    c_rot_out: *mut f32,
    trace_residual_out: *mut f32,
) -> i32 {
    kelvin_mandel_so6_rotor_f32(r_so3, c_base, m_so6_out, c_rot_out, trace_residual_out)
}

/// `SO(6)` Kelvin-Mandel stiffness rotor in `f64` (Theorem 2.7).
///
/// # Safety
/// `r_so3` must be an aligned pointer to 9 `f64` elements and `c_base` must be an aligned pointer
/// to 36 `f64` elements. If non-null, `m_so6_out` and `c_rot_out` must be aligned pointers to 36
/// `f64` elements (aliasing with inputs is safely handled via stack buffering).
#[no_mangle]
pub unsafe extern "C" fn kelvin_mandel_so6_rotor_f64(
    r_so3: *const f64,
    c_base: *const f64,
    m_so6_out: *mut f64,
    c_rot_out: *mut f64,
    trace_residual_out: *mut f64,
) -> i32 {
    if r_so3.is_null()
        || c_base.is_null()
        || !r_so3.is_aligned()
        || !c_base.is_aligned()
        || !ptr_mut_aligned_or_null(m_so6_out)
        || !ptr_mut_aligned_or_null(c_rot_out)
        || !ptr_mut_aligned_or_null(trace_residual_out)
    {
        return -1;
    }

    let mut r3_buf = [0.0f64; 9];
    let mut c_buf = [0.0f64; 36];
    core::ptr::copy_nonoverlapping(r_so3, r3_buf.as_mut_ptr(), 9);
    core::ptr::copy_nonoverlapping(c_base, c_buf.as_mut_ptr(), 36);

    let mut m6_buf = [0.0f64; 36];
    let mut c_rot_buf = [0.0f64; 36];
    match safe_core::kelvin_mandel_so6_rotor_f64(
        &r3_buf,
        &c_buf,
        if !m_so6_out.is_null() {
            Some(&mut m6_buf)
        } else {
            None
        },
        if !c_rot_out.is_null() {
            Some(&mut c_rot_buf)
        } else {
            None
        },
    ) {
        Ok(residual) => {
            if !m_so6_out.is_null() {
                core::ptr::copy_nonoverlapping(m6_buf.as_ptr(), m_so6_out, 36);
            }
            if !c_rot_out.is_null() {
                core::ptr::copy_nonoverlapping(c_rot_buf.as_ptr(), c_rot_out, 36);
            }
            if !trace_residual_out.is_null() {
                *trace_residual_out = residual;
            }
            0
        }
        Err(rc) => rc,
    }
}

/// Domain-native C-ABI alias for [`kelvin_mandel_so6_rotor_f64`].
///
/// # Safety
/// Same pointer requirements as [`kelvin_mandel_so6_rotor_f64`].
#[no_mangle]
pub unsafe extern "C" fn anisotropic_stiffness_rotor_f64(
    r_so3: *const f64,
    c_base: *const f64,
    m_so6_out: *mut f64,
    c_rot_out: *mut f64,
    trace_residual_out: *mut f64,
) -> i32 {
    kelvin_mandel_so6_rotor_f64(r_so3, c_base, m_so6_out, c_rot_out, trace_residual_out)
}

/// Rotates a 6x6 symmetric stiffness matrix `C_rot = M * C_base * M^T` directly from a 6x6
/// `SO(6)` rotor `M` in `f64` (safe when `c_rot_out` aliases `c_base` or `m_so6`).
///
/// # Safety
/// `m_so6`, `c_base`, and `c_rot_out` must be aligned pointers to 36 `f64` elements.
/// If non-null, `trace_residual_out` must be an aligned pointer to a writable `f64`.
#[no_mangle]
pub unsafe extern "C" fn rotate_stiffness_so6_f64(
    m_so6: *const f64,
    c_base: *const f64,
    c_rot_out: *mut f64,
    trace_residual_out: *mut f64,
) -> i32 {
    if m_so6.is_null()
        || c_base.is_null()
        || c_rot_out.is_null()
        || !m_so6.is_aligned()
        || !c_base.is_aligned()
        || !c_rot_out.is_aligned()
        || !ptr_mut_aligned_or_null(trace_residual_out)
    {
        return -1;
    }

    let mut m_buf = [0.0f64; 36];
    let mut c_buf = [0.0f64; 36];
    core::ptr::copy_nonoverlapping(m_so6, m_buf.as_mut_ptr(), 36);
    core::ptr::copy_nonoverlapping(c_base, c_buf.as_mut_ptr(), 36);

    let mut c_rot = [0.0f64; 36];
    match safe_core::rotate_stiffness_so6_f64(&m_buf, &c_buf, &mut c_rot) {
        Ok(residual) => {
            core::ptr::copy_nonoverlapping(c_rot.as_ptr(), c_rot_out, 36);
            if !trace_residual_out.is_null() {
                *trace_residual_out = residual;
            }
            0
        }
        Err(rc) => rc,
    }
}

// ============================================================================
// Operator 6 FFI Shims: SE(2) Contact Sheaf & Continuity Clutter Filter
// ============================================================================

/// `SE(2)` cellular sheaf contact-graph Moreau unilateral non-penetration solver (Theorem 2.10b).
///
/// # Safety
/// `nodes` must be an aligned pointer to at least `num_nodes` [`TriadContactNode`] elements, and
/// `edges` (when `num_edges > 0`) must be an aligned pointer to at least `num_edges`
/// [`TriadContactEdge`] elements that does not overlap `nodes`.
#[no_mangle]
pub unsafe extern "C" fn contact_sheaf_se2_step_f32(
    nodes: *mut TriadContactNode,
    num_nodes: u32,
    edges: *const TriadContactEdge,
    num_edges: u32,
    ego_id: u32,
    dx: f32,
    dy: f32,
    out_dx: *mut f32,
    out_dy: *mut f32,
) -> i32 {
    if nodes.is_null()
        || !nodes.is_aligned()
        || num_nodes == 0
        || num_nodes > MAX_CONTACT_NODES as u32
        || num_edges > MAX_CONTACT_EDGES as u32
        || (num_edges > 0 && (edges.is_null() || !edges.is_aligned()))
        || !ptr_mut_aligned_or_null(out_dx)
        || !ptr_mut_aligned_or_null(out_dy)
        || !dx.is_finite()
        || !dy.is_finite()
    {
        return -1;
    }

    let n_nodes = num_nodes as usize;
    let n_edges = num_edges as usize;
    if n_edges > 0 {
        let nodes_bytes = n_nodes * core::mem::size_of::<TriadContactNode>();
        let edges_bytes = n_edges * core::mem::size_of::<TriadContactEdge>();
        if byte_ranges_overlap(nodes as usize, nodes_bytes, edges as usize, edges_bytes) {
            return -1;
        }
    }

    let nodes_slice = core::slice::from_raw_parts_mut(nodes, n_nodes);
    let edges_slice = if n_edges == 0 {
        &[]
    } else {
        core::slice::from_raw_parts(edges, n_edges)
    };

    let result = safe_core::contact_sheaf_se2_step_f32(nodes_slice, edges_slice, ego_id, dx, dy);
    let _ = (nodes_slice, edges_slice);

    match result {
        Ok((proj_dx, proj_dy)) => {
            if !out_dx.is_null() {
                *out_dx = proj_dx;
            }
            if !out_dy.is_null() {
                *out_dy = proj_dy;
            }
            0
        }
        Err(rc) => rc,
    }
}

/// Domain-native C-ABI alias for [`contact_sheaf_se2_step_f32`].
///
/// # Safety
/// Same pointer requirements as [`contact_sheaf_se2_step_f32`].
#[no_mangle]
pub unsafe extern "C" fn rigid_contact_coboundary_solver_f32(
    nodes: *mut TriadContactNode,
    num_nodes: u32,
    edges: *const TriadContactEdge,
    num_edges: u32,
    ego_id: u32,
    dx: f32,
    dy: f32,
    out_dx: *mut f32,
    out_dy: *mut f32,
) -> i32 {
    contact_sheaf_se2_step_f32(
        nodes, num_nodes, edges, num_edges, ego_id, dx, dy, out_dx, out_dy,
    )
}

/// Action-Conditioned Discrete Continuity Clutter Separation `H_clock (+) H_nope`.
///
/// # Safety
/// `current` and `previous` must be aligned pointers to at least `count` `f32` elements.
/// If non-null, `clock_mask` and `nope_mask` must point to at least `count` non-overlapping `u8`
/// elements that do not overlap `current` or `previous`.
#[no_mangle]
pub unsafe extern "C" fn continuity_clutter_filter_f32(
    current: *const f32,
    previous: *const f32,
    clock_mask: *mut u8,
    nope_mask: *mut u8,
    count: usize,
    threshold: f32,
) -> i32 {
    if current.is_null()
        || previous.is_null()
        || !current.is_aligned()
        || !previous.is_aligned()
        || count == 0
        || !threshold.is_finite()
    {
        return -1;
    }
    let Some(bytes) = count.checked_mul(core::mem::size_of::<f32>()) else {
        return -1;
    };
    if bytes > isize::MAX as usize {
        return -1;
    }

    let cur_addr = current as usize;
    let prev_addr = previous as usize;
    if !clock_mask.is_null() {
        let cm_addr = clock_mask as usize;
        if byte_ranges_overlap(cur_addr, bytes, cm_addr, count)
            || byte_ranges_overlap(prev_addr, bytes, cm_addr, count)
        {
            return -1;
        }
        if !nope_mask.is_null() && byte_ranges_overlap(cm_addr, count, nope_mask as usize, count) {
            return -1;
        }
    }
    if !nope_mask.is_null() {
        let nm_addr = nope_mask as usize;
        if byte_ranges_overlap(cur_addr, bytes, nm_addr, count)
            || byte_ranges_overlap(prev_addr, bytes, nm_addr, count)
        {
            return -1;
        }
    }

    let cur_slice = core::slice::from_raw_parts(current, count);
    let prev_slice = core::slice::from_raw_parts(previous, count);
    let clock_slice = if clock_mask.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts_mut(clock_mask, count))
    };
    let nope_slice = if nope_mask.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts_mut(nope_mask, count))
    };

    safe_core::continuity_clutter_filter_f32(
        cur_slice,
        prev_slice,
        clock_slice,
        nope_slice,
        threshold,
    )
}

// ============================================================================
// C-ABI Arena Lifetime & Entry Points
// ============================================================================

#[no_mangle]
pub extern "C" fn triad_arena_size_bytes() -> usize {
    core::mem::size_of::<TriadUniversalArena>()
}

/// Zero-initializes a 64-byte aligned [`TriadUniversalArena`] in place and sets default identity operators.
///
/// # Safety
/// `arena` must point to a writable, 64-byte aligned [`TriadUniversalArena`] allocation (no-op if null or misaligned).
#[no_mangle]
pub unsafe extern "C" fn triad_arena_init(arena: *mut TriadUniversalArena) {
    if !arena.is_null() && ((arena as usize) & 63) == 0 {
        TriadUniversalArena::init_in_place(arena);
    }
}

/// Resets control state and identity operators on a 64-byte aligned [`TriadUniversalArena`].
///
/// # Safety
/// `arena` must point to a valid, 64-byte aligned [`TriadUniversalArena`] allocation (no-op if null or misaligned).
#[no_mangle]
pub unsafe extern "C" fn triad_arena_reset(arena: *mut TriadUniversalArena) {
    if !arena.is_null() && ((arena as usize) & 63) == 0 {
        (*arena).init_defaults();
    }
}

/// Advances the arena step counter and ring-buffer head on a 64-byte aligned [`TriadUniversalArena`].
///
/// # Safety
/// `arena` must point to a valid, 64-byte aligned [`TriadUniversalArena`] allocation (no-op if null or misaligned).
#[no_mangle]
pub unsafe extern "C" fn triad_arena_step(arena: *mut TriadUniversalArena) {
    if !arena.is_null() && ((arena as usize) & 63) == 0 {
        (*arena).step();
    }
}

#[no_mangle]
pub extern "C" fn triad_arena_global() -> *mut TriadUniversalArena {
    GLOBAL_ARENA.0.get()
}

#[no_mangle]
pub extern "C" fn triad_universal_arena_global() -> *mut TriadUniversalArena {
    GLOBAL_ARENA.0.get()
}

/// Returns required byte alignment of [`TriadUniversalArena`] (`64` bytes).
#[no_mangle]
pub extern "C" fn triad_arena_align_bytes() -> usize {
    core::mem::align_of::<TriadUniversalArena>()
}

/// Checked caller-owned arena initializer: validates non-null, 64-byte alignment, and
/// `capacity_bytes >= sizeof(TriadUniversalArena)` before zero-initializing in-place.
/// Returns `0` on success, `-1` on invalid arguments.
///
/// # Safety
/// `arena` must point to at least `capacity_bytes` writable bytes if non-null.
#[no_mangle]
pub unsafe extern "C" fn triad_arena_init_checked(
    arena: *mut TriadUniversalArena,
    capacity_bytes: usize,
) -> i32 {
    if arena.is_null()
        || ((arena as usize) & 63) != 0
        || capacity_bytes < core::mem::size_of::<TriadUniversalArena>()
    {
        return -1;
    }
    TriadUniversalArena::init_in_place(arena);
    0
}

/// Non-blocking atomic lock for exclusive multi-threaded checkout of the process-global arena.
/// Returns a valid pointer to `GLOBAL_ARENA` on acquisition, or `NULL` if currently locked.
#[no_mangle]
pub extern "C" fn triad_arena_global_try_lock() -> *mut TriadUniversalArena {
    use core::sync::atomic::Ordering;
    if GLOBAL_ARENA_LOCK
        .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_ok()
    {
        GLOBAL_ARENA.0.get()
    } else {
        core::ptr::null_mut()
    }
}

/// Releases the atomic lock acquired via [`triad_arena_global_try_lock`].
/// Returns `0` on success, or `-1` if `arena` does not match the global arena or was not locked.
#[no_mangle]
pub extern "C" fn triad_arena_global_unlock(arena: *mut TriadUniversalArena) -> i32 {
    use core::sync::atomic::Ordering;
    if arena.is_null() || arena != GLOBAL_ARENA.0.get() {
        return -1;
    }
    if GLOBAL_ARENA_LOCK
        .compare_exchange(true, false, Ordering::Release, Ordering::Relaxed)
        .is_ok()
    {
        0
    } else {
        -1
    }
}

// ============================================================================
// Bridge 2 C-ABI Exports: Acklam Phi^{-1}, Batched 1D Morse & PathionQ88
// ============================================================================

/// Evaluates Peter Acklam's inverse standard normal CDF `Phi^{-1}(p)` in `f32`
/// (evaluated in `f64` for `< 1e-6` accuracy; returns `NaN` for non-finite `p`).
#[no_mangle]
pub extern "C" fn triad_inv_normal_cdf_f32(p: f32) -> f32 {
    if !p.is_finite() {
        return f32::NAN;
    }
    safe_core::inv_normal_cdf_f64((p as f64).clamp(1.0e-7, 1.0 - 1.0e-7)) as f32
}

/// Evaluates Peter Acklam's inverse standard normal CDF `Phi^{-1}(p)` in `f64`
/// (relative accuracy `< 1.15e-9` across `[1e-12, 1 - 1e-12]`; returns `NaN` for non-finite `p`).
#[no_mangle]
pub extern "C" fn triad_inv_normal_cdf_f64(p: f64) -> f64 {
    safe_core::inv_normal_cdf_f64(p)
}

/// Batched 1D 3-point discrete Morse innovation gate stepping across `count` observations.
/// `delta_t_ns` may be `NULL` (defaults to `4_166_667` ns per step); `out_codes` may be `NULL`.
///
/// # Safety
/// `gate` must be a valid aligned pointer to [`TriadMorseState`]. When `count > 0`, `observations`
/// must be aligned and readable for `count` floats; non-null `delta_t_ns` / `out_codes` must be
/// aligned, valid for `count` elements, and non-overlapping with `gate` or `out_codes`.
#[no_mangle]
pub unsafe extern "C" fn triad_morse_gate_step_1d_batch_f32(
    gate: *mut TriadMorseState,
    observations: *const f32,
    delta_t_ns: *const u64,
    count: usize,
    out_codes: *mut i32,
) -> i32 {
    if gate.is_null()
        || !gate.is_aligned()
        || !ptr_aligned_or_null(observations)
        || !ptr_aligned_or_null(delta_t_ns)
        || !ptr_mut_aligned_or_null(out_codes)
    {
        return -1;
    }
    if count == 0 {
        return 0;
    }
    if observations.is_null() {
        return -1;
    }
    let Some(obs_bytes) = count.checked_mul(core::mem::size_of::<f32>()) else {
        return -1;
    };
    let Some(dt_bytes) = count.checked_mul(core::mem::size_of::<u64>()) else {
        return -1;
    };
    let Some(out_bytes) = count.checked_mul(core::mem::size_of::<i32>()) else {
        return -1;
    };
    if obs_bytes > isize::MAX as usize
        || dt_bytes > isize::MAX as usize
        || out_bytes > isize::MAX as usize
    {
        return -1;
    }
    let gate_addr = gate as usize;
    let gate_bytes = core::mem::size_of::<TriadMorseState>();
    let obs_addr = observations as usize;
    if byte_ranges_overlap(gate_addr, gate_bytes, obs_addr, obs_bytes) {
        return -1;
    }
    if !delta_t_ns.is_null()
        && byte_ranges_overlap(gate_addr, gate_bytes, delta_t_ns as usize, dt_bytes)
    {
        return -1;
    }
    if !out_codes.is_null() {
        let out_addr = out_codes as usize;
        if byte_ranges_overlap(gate_addr, gate_bytes, out_addr, out_bytes)
            || byte_ranges_overlap(obs_addr, obs_bytes, out_addr, out_bytes)
            || (!delta_t_ns.is_null()
                && byte_ranges_overlap(delta_t_ns as usize, dt_bytes, out_addr, out_bytes))
        {
            return -1;
        }
    }

    let obs_slice = core::slice::from_raw_parts(observations, count);
    let dt_slice = if delta_t_ns.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts(delta_t_ns, count))
    };
    let out_slice = if out_codes.is_null() {
        None
    } else {
        Some(core::slice::from_raw_parts_mut(out_codes, count))
    };
    safe_core::morse_gate_step_1d_batch_f32(&mut *gate, obs_slice, dt_slice, out_slice)
}

/// Multiplies two 64B-aligned 32D Cayley-Dickson Pathions in fixed-point `Q8.8` (`i16x32`).
/// `mode == 0` (`PATHION_Q88_SATURATING`), `mode == 1` (`PATHION_Q88_WRAPPING`).
/// Safe when `out` aliases `a` or `b`.
///
/// # Safety
/// `a`, `b`, and `out` must be non-null, 64-byte aligned pointers to [`PathionQ88`].
#[no_mangle]
pub unsafe extern "C" fn pathion_q88_mul(
    a: *const PathionQ88,
    b: *const PathionQ88,
    mode: u32,
    out: *mut PathionQ88,
) -> i32 {
    if a.is_null()
        || b.is_null()
        || out.is_null()
        || !a.is_aligned()
        || !b.is_aligned()
        || !out.is_aligned()
        || (mode != PATHION_Q88_SATURATING && mode != PATHION_Q88_WRAPPING)
    {
        return -1;
    }
    let a_val = *a;
    let b_val = *b;
    *out = pathion::pathion_q88_mul(&a_val, &b_val, mode);
    0
}

/// Batch-multiplies `count` pairs of 64B-aligned 32D Cayley-Dickson Pathions (`Q8.8`).
/// `out_arr` may equal `a_arr` or `b_arr` for exact elementwise in-place updates, or be disjoint.
///
/// # Safety
/// When `count > 0`, `a_arr`, `b_arr`, and `out_arr` must be valid 64-byte aligned pointers to
/// `count` [`PathionQ88`] structs.
#[no_mangle]
pub unsafe extern "C" fn pathion_q88_batch_mul(
    a_arr: *const PathionQ88,
    b_arr: *const PathionQ88,
    count: usize,
    mode: u32,
    out_arr: *mut PathionQ88,
) -> i32 {
    if mode != PATHION_Q88_SATURATING && mode != PATHION_Q88_WRAPPING {
        return -1;
    }
    if count == 0 {
        return 0;
    }
    if a_arr.is_null()
        || b_arr.is_null()
        || out_arr.is_null()
        || !a_arr.is_aligned()
        || !b_arr.is_aligned()
        || !out_arr.is_aligned()
    {
        return -1;
    }
    let Some(bytes) = count.checked_mul(core::mem::size_of::<PathionQ88>()) else {
        return -1;
    };
    if bytes > isize::MAX as usize {
        return -1;
    }
    let out_addr = out_arr as usize;
    let a_addr = a_arr as usize;
    let b_addr = b_arr as usize;
    let partial_overlap_a = a_addr != out_addr && byte_ranges_overlap(a_addr, bytes, out_addr, bytes);
    let partial_overlap_b = b_addr != out_addr && byte_ranges_overlap(b_addr, bytes, out_addr, bytes);
    if partial_overlap_a || partial_overlap_b {
        return -1;
    }
    for i in 0..count {
        let a_val = *a_arr.add(i);
        let b_val = *b_arr.add(i);
        *out_arr.add(i) = pathion::pathion_q88_mul(&a_val, &b_val, mode);
    }
    0
}

// ============================================================================
// Unit Tests (Synchronous Self-Verification)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use safe_core::eval_norm_sq_slice;

    fn ulp_distance_f32(a: f32, b: f32) -> u32 {
        if a == 0.0 && b == 0.0 {
            return 0;
        }
        let to_ord = |x: f32| -> i64 {
            let bits = x.to_bits();
            if (bits & 0x8000_0000) != 0 {
                -((bits & 0x7fff_ffff) as i64)
            } else {
                (bits & 0x7fff_ffff) as i64
            }
        };
        (to_ord(a) - to_ord(b)).unsigned_abs() as u32
    }

    #[test]
    fn test_arena_size_and_cacheline_alignment() {
        let sz = core::mem::size_of::<TriadUniversalArena>();
        assert_eq!(sz, 894_912);
        assert!(sz <= 1_258_291, "Arena size {} exceeds 1.2 MB budget", sz);
        assert_eq!(sz % 64, 0, "Arena size {} not a multiple of 64 bytes", sz);
        assert_eq!(core::mem::align_of::<TriadUniversalArena>(), 64);
        assert_eq!(triad_arena_size_bytes(), sz);

        let g1 = triad_arena_global();
        let g2 = triad_universal_arena_global();
        assert_eq!(g1, g2);
        assert_eq!((g1 as usize) & 63, 0);
    }

    #[test]
    fn test_stiffness_so3_stride3_and_const_init() {
        // Heap-box via init_in_place to avoid large stack frame in debug mode
        let mut boxed = std::boxed::Box::<TriadUniversalArena>::new_uninit();
        unsafe {
            TriadUniversalArena::init_in_place(boxed.as_mut_ptr());
        }
        let arena = unsafe { boxed.assume_init() };

        // Verify stride-3 SO(3) identity at indices 0, 4, 8 (NOT stride-4 0, 5, 10!)
        for (idx, &actual) in arena.stiffness_so3_r.iter().enumerate() {
            let expected = if idx == 0 || idx == 4 || idx == 8 {
                1.0f32
            } else {
                0.0f32
            };
            assert_eq!(
                actual, expected,
                "stiffness_so3_r[{}] expected {}, got {}",
                idx, expected, actual
            );
        }

        // Verify const initializer on TriadUniversalArena::new() also has valid orthogonal diagonals
        // (under Miri, avoid 894 KB stack temporary by checking the const helper functions + arena)
        #[cfg(not(miri))]
        {
            let const_arena = std::boxed::Box::new(TriadUniversalArena::new());
            assert_eq!(const_arena.stiffness_so3_r[0], 1.0);
            assert_eq!(const_arena.stiffness_so3_r[4], 1.0);
            assert_eq!(const_arena.stiffness_so3_r[8], 1.0);
            assert_eq!(const_arena.stiffness_so3_r[5], 0.0);
            assert_eq!(const_arena.stiffness_so3_r[10], 0.0);
            for i in 0..16 {
                assert_eq!(const_arena.rotor_so16_r[i * 16 + i], 1.0);
            }
            for i in 0..6 {
                assert_eq!(const_arena.stiffness_so6_m[i * 6 + i], 1.0);
                assert_eq!(const_arena.stiffness_c_base[i * 6 + i], 1.0);
                assert_eq!(const_arena.stiffness_c_rot[i * 6 + i], 1.0);
            }
        }
        #[cfg(miri)]
        {
            let r_so3 = const_so3_identity_padded();
            assert_eq!(r_so3[0], 1.0);
            assert_eq!(r_so3[4], 1.0);
            assert_eq!(r_so3[8], 1.0);
            assert_eq!(r_so3[5], 0.0);
            assert_eq!(r_so3[10], 0.0);
            let r_so16 = const_so16_identity();
            for i in 0..16 {
                assert_eq!(r_so16[i * 16 + i], 1.0);
            }
            let m_so6 = const_so6_identity_padded();
            for i in 0..6 {
                assert_eq!(m_so6[i * 6 + i], 1.0);
            }
        }

        // Verify misaligned pointer is safely ignored by triad_arena_init/reset/step
        let raw_len = if cfg!(miri) {
            128
        } else {
            core::mem::size_of::<TriadUniversalArena>() + 128
        };
        let mut raw = std::vec![0u8; raw_len];
        let base_ptr = raw.as_mut_ptr();
        let rem = (base_ptr as usize) & 63;
        let offset_to_aligned = if rem == 0 { 0 } else { 64 - rem };
        unsafe {
            let misaligned = base_ptr.add(offset_to_aligned + 8) as *mut TriadUniversalArena;
            triad_arena_init(misaligned);
            triad_arena_reset(misaligned);
            triad_arena_step(misaligned);
        }
        assert!(raw.iter().all(|&b| b == 0));
    }

    #[test]
    fn test_sub_1_ulp_transcendentals_and_ulp_add_clamp() {
        // Miri intentionally injects up to +-4 ULP jitter into `std` transcendental reference
        // calls (`f32::sin`, `cos`, `exp`, `ln`, `acos`, `atan2`); keep strict <= 1 ULP on native.
        let max_ulp: u32 = if cfg!(miri) { 8 } else { 1 };

        // 1. fast_sin negative tiny/subnormal inputs & -0.0 preservation
        let neg_zero = fast_sin(-0.0f32);
        assert!(neg_zero == 0.0 && neg_zero.is_sign_negative());
        for &tiny in &[-1e-20f32, 1e-20, -1e-38, -1.4e-45, -1e-6, 1e-6] {
            let got = fast_sin(tiny);
            let want = tiny.sin();
            assert!(
                ulp_distance_f32(got, want) <= max_ulp,
                "fast_sin({:e}) = {:e} vs {:e} ({} ULP)",
                tiny,
                got,
                want,
                ulp_distance_f32(got, want)
            );
        }

        // Sweep across [-1e7, 1e7] including near multiples of pi/2
        let bound = if cfg!(miri) { 40 } else { 2000 };
        for k in -bound..=bound {
            let x = (k as f32) * 4999.1235;
            let s_ulp = ulp_distance_f32(fast_sin(x), x.sin());
            let c_ulp = ulp_distance_f32(fast_cos(x), x.cos());
            assert!(s_ulp <= max_ulp, "fast_sin({}) ULP = {}", x, s_ulp);
            assert!(c_ulp <= max_ulp, "fast_cos({}) ULP = {}", x, c_ulp);
        }

        // 2. fast_exp near overflow [88.37, 88.72] and subnormal range [-103.5, -87.3]
        for &x in &[
            -103.5f32, -100.0, -95.0, -88.0, -87.5, -1.0, 0.0, 1.0, 88.38, 88.5, 88.7, 88.72,
        ] {
            let got = fast_exp(x);
            let want = x.exp();
            assert!(
                got.is_finite() && want.is_finite(),
                "fast_exp({}) finiteness mismatch: {} vs {}",
                x,
                got,
                want
            );
            let ulp = ulp_distance_f32(got, want);
            assert!(
                ulp <= max_ulp,
                "fast_exp({}) = {:e} vs {:e} ({} ULP)",
                x,
                got,
                want,
                ulp
            );
        }
        assert!(fast_exp(89.0).is_infinite());
        assert_eq!(fast_exp(-105.0), 0.0);

        // 3. fast_acos near +-1.0 cancellation zone
        for &c in &[-0.99999f32, -0.9998, -0.5, 0.0, 0.5, 0.9998, 0.99999, 1.0, -1.0] {
            let got = fast_acos(c);
            let want = c.acos();
            let ulp = ulp_distance_f32(got, want);
            assert!(
                ulp <= max_ulp,
                "fast_acos({}) = {} vs {} ({} ULP)",
                c,
                got,
                want,
                ulp
            );
        }

        // 4. fast_ln(x < 0) -> NAN, fast_log10 < 1 ULP, fast_atan2(+-Inf, +-Inf)
        assert!(fast_ln(-1.0).is_nan());
        assert!(fast_ln(-1e-30).is_nan());
        assert!(fast_log10(-1.0).is_nan());
        assert_eq!(fast_ln(0.0), f32::NEG_INFINITY);
        assert_eq!(fast_log10(0.0), f32::NEG_INFINITY);
        for &v in &[1e-40f32, 0.003, 0.7, 1.0001, 10.0, 1000.0, 1e30] {
            assert!(ulp_distance_f32(fast_ln(v), v.ln()) <= max_ulp);
            assert!(ulp_distance_f32(fast_log10(v), v.log10()) <= max_ulp);
        }
        for &(y, x) in &[
            (f32::INFINITY, f32::INFINITY),
            (f32::INFINITY, f32::NEG_INFINITY),
            (f32::NEG_INFINITY, f32::INFINITY),
            (f32::NEG_INFINITY, f32::NEG_INFINITY),
        ] {
            assert!(ulp_distance_f32(fast_atan2(y, x), y.atan2(x)) <= max_ulp);
        }

        // 5. ulp_add clamp at +-f32::MAX
        assert_eq!(ulp_add(f32::MAX, 10), f32::MAX);
        assert_eq!(ulp_add(-f32::MAX, -10), -f32::MAX);
    }

    #[test]
    fn test_skew_triad_antisymmetry_and_bounds() {
        let u = [1.0f32; 16];
        let v = [0.25f32; 16];
        let mut v_out = [0.0f32; 16];

        unsafe {
            assert_eq!(
                skew_triad_step_f32(
                    u.as_ptr(),
                    v.as_ptr(),
                    core::ptr::null(),
                    0,
                    0.05,
                    v_out.as_mut_ptr()
                ),
                -1
            );
            assert_eq!(
                skew_triad_step_f32(
                    u.as_ptr(),
                    v.as_ptr(),
                    core::ptr::null(),
                    65,
                    0.05,
                    v_out.as_mut_ptr()
                ),
                -1
            );
            let res = skew_triad_step_f32(
                u.as_ptr(),
                v.as_ptr(),
                core::ptr::null(),
                16,
                0.05,
                v_out.as_mut_ptr(),
            );
            assert_eq!(res, 0);
        }

        let drift = abs_f32(eval_norm_sq_slice(&v_out) - eval_norm_sq_slice(&v));
        assert_eq!(drift, 0.0, "Polished radial norm drift must be 0.000e+00");
    }

    #[test]
    fn test_skew_triad_dim64_and_null_safety() {
        let u = [0.125f32; 64];
        let mut v = [0.0f32; 64];
        v[0] = 0.6;
        v[1] = 0.8;
        let mut v_out = [0.0f32; 64];

        unsafe {
            assert_eq!(
                skew_triad_step_f32(
                    core::ptr::null(),
                    v.as_ptr(),
                    core::ptr::null(),
                    64,
                    0.05,
                    v_out.as_mut_ptr()
                ),
                -1
            );
            let res = so_skew_tiebreaker_f32(
                u.as_ptr(),
                v.as_ptr(),
                core::ptr::null(),
                64,
                0.05,
                v_out.as_mut_ptr(),
            );
            assert_eq!(res, 0);
        }
        let drift = abs_f32(eval_norm_sq_slice(&v_out) - 1.0);
        assert_eq!(drift, 0.0, "64D radial drift must be 0.000e+00");
    }

    #[test]
    fn test_ulp_polish_preserves_zero_coordinates_and_fast_early_exit() {
        let mut v = [
            0.70710677f32,
            0.0,
            0.70710677,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        exact_sphere_norm_ulp_polish(&mut v, 1.0f32);
        assert_eq!(eval_norm_sq_slice(&v), 1.0f32);
        assert_eq!(v[1], 0.0f32);
        for &val in &v[3..16] {
            assert_eq!(val, 0.0f32);
        }

        // Single non-zero coordinate in 64D triggers immediate early-exit in microseconds
        let mut single_64 = [0.0f32; 64];
        single_64[0] = 0.9999999;
        exact_sphere_norm_ulp_polish(&mut single_64, 1.0000004);
        assert!(single_64[1..].iter().all(|&x| x == 0.0));

        // Sweep angles on a 2-sparse non-unit vector [0.37, 0.0, 0.81, 0.0, ...]
        let mut v_sparse = [0.0f32; 16];
        v_sparse[0] = 0.37;
        v_sparse[2] = 0.81;
        let target_sq = eval_norm_sq_slice(&v_sparse);
        let max_k = if cfg!(miri) { 16 } else { 500 };
        for k in 1..=max_k {
            let alpha = (k as f32) * 0.01;
            let mut v_out = [0.0f32; 16];
            let mut drift = -1.0f32;
            unsafe {
                let rc = cayley_rotor_so16_step_f32(
                    0,
                    2,
                    alpha,
                    v_sparse.as_ptr(),
                    v_out.as_mut_ptr(),
                    core::ptr::null_mut(),
                    &mut drift,
                );
                assert_eq!(rc, 0);
            }
            assert_eq!(drift, 0.0);
            assert_eq!(eval_norm_sq_slice(&v_out), target_sq);
            assert_eq!(v_out[1], 0.0);
        }
    }

    #[test]
    fn test_cascade_k16_radial_drift_and_bounds() {
        let u = [0.25f32; 16];
        let v_in = [
            0.5f32, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let mut v_out = [0.0f32; 16];
        let mut drift = -1.0f32;

        unsafe {
            assert_eq!(
                slow_fast_cascade_k16_f32(
                    u.as_ptr(),
                    v_in.as_ptr(),
                    core::ptr::null(),
                    0,
                    0.05,
                    v_out.as_mut_ptr(),
                    &mut drift
                ),
                -1
            );
            assert_eq!(
                slow_fast_cascade_k16_f32(
                    u.as_ptr(),
                    v_in.as_ptr(),
                    core::ptr::null(),
                    17,
                    0.05,
                    v_out.as_mut_ptr(),
                    &mut drift
                ),
                -1
            );
            let res = slow_fast_cascade_k16_f32(
                u.as_ptr(),
                v_in.as_ptr(),
                core::ptr::null(),
                16,
                0.05,
                v_out.as_mut_ptr(),
                &mut drift,
            );
            assert_eq!(res, 0);
        }
        assert_eq!(drift, 0.0);
    }

    #[test]
    fn test_cayley_rotor_non_orthogonal_vectors_and_bounds() {
        let v_in = [
            1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
            16.0,
        ];
        let mut v_out = [0.0f32; 16];
        let mut r_mat = [0.0f32; 256];
        let mut drift = -1.0f32;

        unsafe {
            // Bounds validation on u_idx / v_idx / alpha
            assert_eq!(
                cayley_rotor_so16_step_f32(
                    16,
                    0,
                    0.5,
                    v_in.as_ptr(),
                    v_out.as_mut_ptr(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut()
                ),
                -1
            );
            assert_eq!(
                cayley_rotor_so16_step_f32(
                    0,
                    16,
                    0.5,
                    v_in.as_ptr(),
                    v_out.as_mut_ptr(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut()
                ),
                -1
            );
            assert_eq!(
                cayley_rotor_so16_step_f32(
                    0,
                    1,
                    f32::NAN,
                    v_in.as_ptr(),
                    v_out.as_mut_ptr(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut()
                ),
                -1
            );

            let res = cayley_rotor_so16_step_f32(
                2,
                7,
                core::f32::consts::FRAC_PI_4,
                v_in.as_ptr(),
                v_out.as_mut_ptr(),
                r_mat.as_mut_ptr(),
                &mut drift,
            );
            assert_eq!(res, 0);
        }
        assert_eq!(drift, 0.0);

        // Non-orthogonal vector pair u, v in R^16 compared against explicit (I - Omega)^(-1)(I + Omega)
        let mut u_vec = [0.0f32; 16];
        let mut v_vec = [0.0f32; 16];
        for i in 0..16 {
            u_vec[i] = ((i as f32) * 0.3 + 1.0).sin();
            v_vec[i] = ((i as f32) * 0.3 + 1.0).sin() * 0.7 + ((i as f32) * 0.5 + 0.2).cos() * 0.9;
        }
        let alpha = 0.65f32;
        let vin: [f32; 16] = core::array::from_fn(|i| ((i + 1) as f32) * 0.125);
        let mut vout = [0.0f32; 16];
        let mut vec_drift = -1.0f32;
        unsafe {
            assert_eq!(
                cayley_rotor_so16_vectors_f32(
                    [0.0f32; 16].as_ptr(),
                    v_vec.as_ptr(),
                    alpha,
                    vin.as_ptr(),
                    vout.as_mut_ptr(),
                    &mut vec_drift
                ),
                -1
            );
            assert_eq!(
                cayley_rotor_so16_vectors_f32(
                    u_vec.as_ptr(),
                    v_vec.as_ptr(),
                    f32::INFINITY,
                    vin.as_ptr(),
                    vout.as_mut_ptr(),
                    &mut vec_drift
                ),
                -1
            );
            let rc = cayley_rotor_so16_vectors_f32(
                u_vec.as_ptr(),
                v_vec.as_ptr(),
                alpha,
                vin.as_ptr(),
                vout.as_mut_ptr(),
                &mut vec_drift,
            );
            assert_eq!(rc, 0);
        }
        assert_eq!(vec_drift, 0.0);

        // Reference Neumann/exact 2D check: (I - Omega) * vout == (I + Omega) * vin
        let u_n: f64 = u_vec.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
        let v_n: f64 = v_vec.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
        let uh: [f64; 16] = core::array::from_fn(|i| (u_vec[i] as f64) / u_n);
        let vh: [f64; 16] = core::array::from_fn(|i| (v_vec[i] as f64) / v_n);
        for i in 0..16 {
            let mut lhs = vout[i] as f64;
            let mut rhs = vin[i] as f64;
            for j in 0..16 {
                let omega_ij = (alpha as f64) * (uh[i] * vh[j] - vh[i] * uh[j]);
                lhs -= omega_ij * (vout[j] as f64);
                rhs += omega_ij * (vin[j] as f64);
            }
            assert!(
                (lhs - rhs).abs() < 2e-5,
                "Non-orthogonal Cayley mismatch at {}: {} vs {}",
                i,
                lhs,
                rhs
            );
        }

        // Collinear u, v returns copied + ULP-polished vin with 0.0 drift
        let mut v_col = [0.0f32; 16];
        let u_scaled = u_vec.map(|x| x * 2.5);
        unsafe {
            let rc = cayley_rotor_so16_vectors_f32(
                u_vec.as_ptr(),
                u_scaled.as_ptr(),
                alpha,
                vin.as_ptr(),
                v_col.as_mut_ptr(),
                &mut vec_drift,
            );
            assert_eq!(rc, 0);
        }
        assert_eq!(vec_drift, 0.0);
        for i in 0..16 {
            assert!((v_col[i] - vin[i]).abs() <= 1e-6);
        }
    }

    #[test]
    fn test_beltrami_zero_global_mutation_overflow_and_temporal_innovation() {
        let dim: usize = if cfg!(miri) { 16 } else { 64 };
        let total = dim * dim;
        let mut frame = std::vec![0.0f32; total];
        for (i, px) in frame.iter_mut().enumerate() {
            *px = ((i * i * 17 + i * 37 + 13) % 100) as f32 * 0.01;
        }
        let mut salience = std::vec![999.0f32; total];
        let mut spikes = std::vec![0u8; total];
        let mut mad_floor = 0.0f32;

        // Place sentinel in GLOBAL_ARENA.salience_map to prove NULL salience_out NEVER mutates it
        unsafe {
            let g = triad_arena_global();
            (*g).salience_map[0] = -777.0;
            (*g).salience_map[100] = -888.0;
        }

        unsafe {
            // Reject in-place aliasing input_frame == salience_out
            assert_eq!(
                beltrami_morse_gate_f32(
                    salience.as_ptr(),
                    core::ptr::null(),
                    core::ptr::null(),
                    dim as u32,
                    dim as u32,
                    salience.as_mut_ptr(),
                    spikes.as_mut_ptr(),
                    &mut mad_floor,
                ),
                -1
            );
            // Reject dimension multiplication overflow (both 64-bit and wasm32)
            assert_eq!(
                beltrami_morse_gate_f32(
                    frame.as_ptr(),
                    core::ptr::null(),
                    core::ptr::null(),
                    u32::MAX,
                    u32::MAX,
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    &mut mad_floor,
                ),
                -1
            );
            assert_eq!(
                beltrami_morse_gate_f32(
                    frame.as_ptr(),
                    core::ptr::null(),
                    core::ptr::null(),
                    0,
                    dim as u32,
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    &mut mad_floor,
                ),
                -1
            );

            let rc = beltrami_morse_gate_f32(
                frame.as_ptr(),
                core::ptr::null(),
                core::ptr::null(),
                dim as u32,
                dim as u32,
                salience.as_mut_ptr(),
                spikes.as_mut_ptr(),
                &mut mad_floor,
            );
            assert_eq!(rc, 0);
        }
        assert!(mad_floor > 0.0);

        let mut spikes_null_sal = std::vec![0u8; total];
        let mut mad_null_sal = 0.0f32;
        unsafe {
            let rc = beltrami_morse_gate_f32(
                frame.as_ptr(),
                core::ptr::null(),
                core::ptr::null(),
                dim as u32,
                dim as u32,
                core::ptr::null_mut(),
                spikes_null_sal.as_mut_ptr(),
                &mut mad_null_sal,
            );
            assert_eq!(rc, 0);
            // Confirm GLOBAL_ARENA.salience_map was NOT touched
            let g = triad_arena_global();
            assert_eq!((*g).salience_map[0], -777.0);
            assert_eq!((*g).salience_map[100], -888.0);
            (*g).salience_map[0] = 0.0;
            (*g).salience_map[100] = 0.0;
        }
        assert_eq!(mad_null_sal, mad_floor);
        assert_eq!(spikes_null_sal, spikes);

        // Static zero-innovation suppression when prev_frame == frame
        let mut spikes_static = std::vec![1u8; total];
        unsafe {
            let rc = beltrami_morse_gate_f32(
                frame.as_ptr(),
                frame.as_ptr(),
                core::ptr::null(),
                dim as u32,
                dim as u32,
                core::ptr::null_mut(),
                spikes_static.as_mut_ptr(),
                core::ptr::null_mut(),
            );
            assert_eq!(rc, 0);
        }
        assert!(spikes_static.iter().all(|&s| s == 0));

        // Non-finite prev_frame returns -1
        let mut bad_prev = frame.clone();
        bad_prev[10] = f32::NAN;
        unsafe {
            assert_eq!(
                beltrami_morse_gate_f32(
                    frame.as_ptr(),
                    bad_prev.as_ptr(),
                    core::ptr::null(),
                    dim as u32,
                    dim as u32,
                    core::ptr::null_mut(),
                    spikes_static.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                -1
            );
        }

        // Large > MAX_PIXELS frame (130x130 = 16,900 > 16,384) works with NULL salience_out!
        #[cfg(not(miri))]
        {
            let mut big_frame = std::vec![0.1f32; 130 * 130];
            big_frame[65 * 130 + 65] = 0.8;
            let mut big_spikes = std::vec![0u8; 130 * 130];
            let mut big_mad = -1.0f32;
            unsafe {
                let rc = beltrami_morse_gate_f32(
                    big_frame.as_ptr(),
                    core::ptr::null(),
                    core::ptr::null(),
                    130,
                    130,
                    core::ptr::null_mut(),
                    big_spikes.as_mut_ptr(),
                    &mut big_mad,
                );
                assert_eq!(rc, 0);
            }
            assert!(big_mad >= 0.0);
            assert_eq!(big_spikes[65 * 130 + 64], 1);
        }
    }

    #[test]
    fn test_morse_gate_step_1d_scale_covariance_and_glint_vs_step() {
        for &scale in &[1e-3f32, 1.0, 1e3] {
            // 1. Transient glint: 0 -> 10*scale -> 0 => PENDING_IMPULSE (1) then GLINT_REJECTED (3)
            let mut g_glint = TriadMorseState {
                variance: scale * scale,
                chi2_threshold: 10.828,
                tau_ref_ns: 1_000_000_000,
                ..Default::default()
            };
            unsafe {
                assert_eq!(morse_gate_step_1d_f32(&mut g_glint, f32::NAN, 10_000_000), -1);
                assert_eq!(morse_gate_step_1d_f32(&mut g_glint, 0.0, 10_000_000), 0);
                assert_eq!(morse_gate_step_1d_f32(&mut g_glint, 10.0 * scale, 10_000_000), 1);
                assert_eq!(morse_gate_step_1d_f32(&mut g_glint, 0.0, 10_000_000), 3);
            }
            assert_eq!(g_glint.total_glints, 1);

            // 2. Bipolar overshoot spike: 0 -> +10*scale -> -1*scale => GLINT_REJECTED (3), NOT step!
            let mut g_bip = TriadMorseState {
                variance: scale * scale,
                chi2_threshold: 10.828,
                tau_ref_ns: 1_000_000_000,
                ..Default::default()
            };
            unsafe {
                assert_eq!(morse_gate_step_1d_f32(&mut g_bip, 0.0, 10_000_000), 0);
                assert_eq!(morse_gate_step_1d_f32(&mut g_bip, 10.0 * scale, 10_000_000), 1);
                assert_eq!(morse_gate_step_1d_f32(&mut g_bip, -scale, 10_000_000), 3);
            }

            // 3. Sustained step maneuver: 0 -> 10*scale -> 10*scale => STEP_MANEUVER (2)
            let mut g_step = TriadMorseState {
                variance: scale * scale,
                chi2_threshold: 10.828,
                tau_ref_ns: 1_000_000_000,
                ..Default::default()
            };
            unsafe {
                assert_eq!(morse_gate_step_1d_f32(&mut g_step, 0.0, 10_000_000), 0);
                assert_eq!(morse_gate_step_1d_f32(&mut g_step, 10.0 * scale, 10_000_000), 1);
                assert_eq!(morse_gate_step_1d_f32(&mut g_step, 10.0 * scale, 10_000_000), 2);
            }
            assert_eq!(g_step.total_steps, 1);
        }
    }

    #[test]
    fn test_so6_kelvin_and_rotate_stiffness_so6_f64_in_place() {
        let r3: [f64; 9] = [
            0.8660254037844386,
            -0.5,
            0.0,
            0.5,
            0.8660254037844386,
            0.0,
            0.0,
            0.0,
            1.0,
        ];
        let c_base: [f64; 36] = [
            100.0, 20.0, 10.0, 0.0, 0.0, 0.0, 20.0, 100.0, 10.0, 0.0, 0.0, 0.0, 10.0, 20.0, 80.0,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 30.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 30.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 40.0,
        ];
        let mut m6 = [0.0f64; 36];
        let mut c_rot = [0.0f64; 36];
        let mut residual = -1.0f64;

        unsafe {
            let res = anisotropic_stiffness_rotor_f64(
                r3.as_ptr(),
                c_base.as_ptr(),
                m6.as_mut_ptr(),
                c_rot.as_mut_ptr(),
                &mut residual,
            );
            assert_eq!(res, 0);
        }
        assert!(residual <= 1.14e-13);

        // Test 25th C-ABI export rotate_stiffness_so6_f64 including in-place aliasing c_rot_out == c_base
        let mut c_inplace = c_base;
        let mut res_direct = -1.0f64;
        unsafe {
            assert_eq!(
                rotate_stiffness_so6_f64(
                    core::ptr::null(),
                    c_base.as_ptr(),
                    c_inplace.as_mut_ptr(),
                    &mut res_direct
                ),
                -1
            );
            let c_ptr = c_inplace.as_mut_ptr();
            let rc = rotate_stiffness_so6_f64(
                m6.as_ptr(),
                c_ptr as *const f64,
                c_ptr,
                &mut res_direct,
            );
            assert_eq!(rc, 0);
        }
        assert!(res_direct <= 1.14e-13);
        assert_eq!(c_inplace, c_rot);
    }

    #[test]
    fn test_contact_sheaf_nonsequential_ids_and_angled_sliding() {
        // Non-sequential IDs: ego=100 -> box=250 -> wall=999
        let mut nodes = [TriadContactNode::default(); 3];
        nodes[0] = TriadContactNode {
            id: 999,
            x: 2.0,
            y: 0.0,
            is_fixed: 1,
            ..Default::default()
        };
        nodes[1] = TriadContactNode {
            id: 100,
            x: 0.0,
            y: 0.0,
            is_fixed: 0,
            ..Default::default()
        };
        nodes[2] = TriadContactNode {
            id: 250,
            x: 1.0,
            y: 0.0,
            is_fixed: 0,
            ..Default::default()
        };

        let mut edges = [TriadContactEdge::default(); 2];
        edges[0] = TriadContactEdge {
            u: 100,
            v: 250,
            normal_x: 1.0,
            normal_y: 0.0,
            is_active: 1,
            edge_type: EDGE_UNILATERAL,
            ..Default::default()
        };
        edges[1] = TriadContactEdge {
            u: 250,
            v: 999,
            normal_x: 2.0, // Unnormalized normal (2, 0) -> unit (1, 0)
            normal_y: 0.0,
            is_active: 1,
            edge_type: EDGE_UNILATERAL,
            ..Default::default()
        };

        let mut out_dx = -1.0f32;
        let mut out_dy = -1.0f32;

        unsafe {
            // Missing ego_id returns -1
            assert_eq!(
                contact_sheaf_se2_step_f32(
                    nodes.as_mut_ptr(),
                    3,
                    edges.as_ptr(),
                    2,
                    404,
                    1.0,
                    0.0,
                    &mut out_dx,
                    &mut out_dy,
                ),
                -1
            );
            // Null nodes / zero num_nodes / NaN dx returns -1
            assert_eq!(
                contact_sheaf_se2_step_f32(
                    core::ptr::null_mut(),
                    3,
                    edges.as_ptr(),
                    2,
                    100,
                    1.0,
                    0.0,
                    &mut out_dx,
                    &mut out_dy,
                ),
                -1
            );
            assert_eq!(
                contact_sheaf_se2_step_f32(
                    nodes.as_mut_ptr(),
                    3,
                    edges.as_ptr(),
                    2,
                    100,
                    f32::NAN,
                    0.0,
                    &mut out_dx,
                    &mut out_dy,
                ),
                -1
            );

            // 1. Head-on push (dx=1.0, dy=0.0) into wall 999 blocks to (0.0, 0.0)
            let rc = contact_sheaf_se2_step_f32(
                nodes.as_mut_ptr(),
                3,
                edges.as_ptr(),
                2,
                100,
                1.0,
                0.0,
                &mut out_dx,
                &mut out_dy,
            );
            assert_eq!(rc, 0);
            assert_eq!(out_dx, 0.0);
            assert_eq!(out_dy, 0.0);

            // 2. Angled push (dx=1.0, dy=3.5) against +x wall slides tangentially along +y: (0.0, 3.5)
            let rc_slide = rigid_contact_coboundary_solver_f32(
                nodes.as_mut_ptr(),
                3,
                edges.as_ptr(),
                2,
                100,
                1.0,
                3.5,
                &mut out_dx,
                &mut out_dy,
            );
            assert_eq!(rc_slide, 0);
            assert_eq!(out_dx, 0.0);
            assert_eq!(out_dy, 3.5);
            assert_eq!(nodes[1].y, 3.5);
            assert_eq!(nodes[0].y, 0.0); // Fixed wall did not move!
        }

        // 3. 45-degree diagonal wall normal (1, 1): input (2, 0) projects to (1, -1) with zero penetration
        let mut diag_nodes = [
            TriadContactNode {
                id: 7,
                x: 0.0,
                y: 0.0,
                is_fixed: 0,
                ..Default::default()
            },
            TriadContactNode {
                id: 9,
                x: 1.0,
                y: 1.0,
                is_fixed: 1,
                ..Default::default()
            },
        ];
        let diag_edge = [TriadContactEdge {
            u: 7,
            v: 9,
            normal_x: 1.0,
            normal_y: 1.0,
            is_active: 1,
            edge_type: EDGE_UNILATERAL,
            ..Default::default()
        }];
        unsafe {
            let rc = contact_sheaf_se2_step_f32(
                diag_nodes.as_mut_ptr(),
                2,
                diag_edge.as_ptr(),
                1,
                7,
                2.0,
                0.0,
                &mut out_dx,
                &mut out_dy,
            );
            assert_eq!(rc, 0);
        }
        assert!((out_dx - 1.0).abs() < 1e-6);
        assert!((out_dy + 1.0).abs() < 1e-6);
        assert!((out_dx + out_dy).abs() < 1e-6); // Zero normal penetration!
    }

    #[test]
    fn test_avx2_fma_parity_and_safe_arena_methods() {
        let a: [f32; 16] = core::array::from_fn(|i| ((i as f32) - 7.5) * 0.37);
        let b: [f32; 16] = core::array::from_fn(|i| ((i as f32) * 1.13).cos());
        let dot_simd = simd_dot_16(&a, &b);
        let dot_scalar = simd_dot_16_scalar(&a, &b);
        assert!(
            abs_f32(dot_simd - dot_scalar) <= 1e-6,
            "SIMD dot {} vs scalar {}",
            dot_simd,
            dot_scalar
        );

        let cur: [f32; 23] = core::array::from_fn(|i| (i as f32) * 0.1);
        let prev: [f32; 23] = core::array::from_fn(|i| {
            if i % 3 == 0 {
                (i as f32) * 0.1 + 0.5
            } else {
                (i as f32) * 0.1 + 0.05
            }
        });
        let mut clock_m = [0u8; 23];
        let mut nope_m = [0u8; 23];
        unsafe {
            assert_eq!(
                continuity_clutter_filter_f32(
                    cur.as_ptr(),
                    prev.as_ptr(),
                    clock_m.as_mut_ptr(),
                    nope_m.as_mut_ptr(),
                    usize::MAX,
                    0.2,
                ),
                -1
            );
            // Overlapping clock_mask and nope_mask rejected defensively
            assert_eq!(
                continuity_clutter_filter_f32(
                    cur.as_ptr(),
                    prev.as_ptr(),
                    clock_m.as_mut_ptr(),
                    clock_m.as_mut_ptr(),
                    23,
                    0.2,
                ),
                -1
            );
            let rc = continuity_clutter_filter_f32(
                cur.as_ptr(),
                prev.as_ptr(),
                clock_m.as_mut_ptr(),
                nope_m.as_mut_ptr(),
                23,
                0.2,
            );
            assert_eq!(rc, 0);
        }
        for i in 0..23 {
            let expected = if i % 3 == 0 { 1u8 } else { 0u8 };
            assert_eq!(clock_m[i], expected);
            assert_eq!(nope_m[i], expected ^ 1);
        }

        // Exercise safe TriadUniversalArena methods across Operators 1–6 (including non-zero arena tensors)
        let mut boxed = std::boxed::Box::<TriadUniversalArena>::new_uninit();
        unsafe {
            TriadUniversalArena::init_in_place(boxed.as_mut_ptr());
        }
        let mut arena = unsafe { boxed.assume_init() };

        arena.triad_tensor_w[1] = 0.4;
        arena.cascade_w_rec[2] = -0.3;
        let u = [0.25f32; 16];
        let mut v = [0.25f32; 16];
        assert_eq!(arena.so_skew_tiebreaker_f32(&u, &mut v, 0.05), 0);
        assert_eq!(arena.spherical_cascade_integrator_f32(&u, &mut v), 0);
        assert_eq!(arena.cayley_attitude_update_f32(0, 3, 0.25, &mut v), 0);

        let mut u16 = [0.0f32; 16];
        let mut v16 = [0.0f32; 16];
        u16[0] = 1.0;
        v16[1] = 1.0;
        v16[0] = 0.5;
        assert_eq!(
            arena.cayley_rotor_so16_vectors_f32(&u16, &v16, 0.3, &mut v),
            0
        );

        let mut mad = 0.0f32;
        let frame8 = [0.2f32; 64];
        assert_eq!(
            arena.morse_innovation_gate_f32(&frame8, None, false, 8, 8, &mut mad),
            0
        );
        assert_eq!(arena.morse_gate_step_1d_f32(1.0, 10_000_000), 0);

        let r3_id = [1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let mut c36 = [0.0f32; 36];
        for i in 0..6 {
            c36[i * 6 + i] = 10.0 * ((i + 1) as f32);
        }
        assert_eq!(arena.anisotropic_stiffness_rotor_f32(&r3_id, &c36), 0);
        assert_eq!(arena.last_trace_residual, 0.0);

        arena.num_nodes = 1;
        arena.num_edges = 0;
        arena.contact_nodes[0].id = 5;
        let mut odx = 0.0f32;
        let mut ody = 0.0f32;
        assert_eq!(
            arena.se2_contact_projection_f32(5, 1.25, -0.5, &mut odx, &mut ody),
            0
        );
        assert_eq!((odx, ody), (1.25, -0.5));
        assert_eq!(arena.continuity_clutter_filter_f32(&cur, &prev, 0.2), 0);
        assert_eq!(arena.step_counter, 9);
    }

    #[test]
    fn test_ffi_defensive_alignment_and_aliasing_boundaries() {
        // Verify misaligned pointers are rejected cleanly with -1 (0 UB under Miri)
        let mut raw_bytes = [0u8; 512];
        let base = raw_bytes.as_mut_ptr();
        let rem4 = (base as usize) & 3;
        let aligned4_off = if rem4 == 0 { 0 } else { 4 - rem4 };
        let misaligned_f32 = unsafe { base.add(aligned4_off + 1) as *mut f32 };
        let misaligned_f64 = unsafe { base.add(aligned4_off + 1) as *mut f64 };
        let misaligned_gate = unsafe { base.add(aligned4_off + 1) as *mut TriadMorseState };

        let u = [1.0f32; 16];
        let mut v = [0.25f32; 16];
        let mut out = [0.0f32; 16];
        unsafe {
            assert_eq!(
                skew_triad_step_f32(misaligned_f32, v.as_ptr(), core::ptr::null(), 16, 0.05, out.as_mut_ptr()),
                -1
            );
            assert_eq!(
                slow_fast_cascade_k16_f32(
                    u.as_ptr(),
                    misaligned_f32,
                    core::ptr::null(),
                    4,
                    0.05,
                    out.as_mut_ptr(),
                    core::ptr::null_mut()
                ),
                -1
            );
            assert_eq!(
                cayley_rotor_so16_step_f32(
                    0,
                    1,
                    0.2,
                    misaligned_f32,
                    out.as_mut_ptr(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut()
                ),
                -1
            );
            assert_eq!(morse_gate_step_1d_f32(misaligned_gate, 1.0, 1000), -1);
            assert_eq!(
                kelvin_mandel_so6_rotor_f64(
                    misaligned_f64,
                    [0.0f64; 36].as_ptr(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut(),
                    core::ptr::null_mut()
                ),
                -1
            );

            // In-place aliasing `v_out == v` on skew_triad_step_f32, cascade, and Cayley rotors
            // (derive a single mutable provenance matching C-ABI aliasing semantics)
            let v_ptr = v.as_mut_ptr();
            assert_eq!(
                skew_triad_step_f32(u.as_ptr(), v_ptr as *const f32, core::ptr::null(), 16, 0.05, v_ptr),
                0
            );
            let v_ptr = v.as_mut_ptr();
            assert_eq!(
                slow_fast_cascade_k16_f32(
                    u.as_ptr(),
                    v_ptr as *const f32,
                    core::ptr::null(),
                    4,
                    0.05,
                    v_ptr,
                    core::ptr::null_mut()
                ),
                0
            );
            let v_ptr = v.as_mut_ptr();
            assert_eq!(
                cayley_rotor_so16_step_f32(
                    0,
                    3,
                    0.4,
                    v_ptr as *const f32,
                    v_ptr,
                    core::ptr::null_mut(),
                    core::ptr::null_mut()
                ),
                0
            );
        }
    }

    #[test]
    fn test_bridge2_inv_normal_cdf_morse_batch_and_arena_lock() {
        // 1. Acklam inv_normal_cdf f32 and f64 accuracy
        let cases: [(f64, f64); 8] = [
            (0.01, -2.3263478740408408),
            (0.10, -1.2815515655446004),
            (0.50, 0.0),
            (0.75, 0.6744897501960817),
            (0.90, 1.2815515655446004),
            (0.92, 1.4050715603096329),
            (0.95, 1.6448536269514722),
            (0.99, 2.3263478740408408),
        ];
        for (p, exact) in cases {
            let z64 = triad_inv_normal_cdf_f64(p);
            let z32 = triad_inv_normal_cdf_f32(p as f32) as f64;
            assert!(
                (z64 - exact).abs() < 1e-8,
                "inv_normal_cdf_f64({p})={z64} vs {exact}"
            );
            assert!(
                (z32 - exact).abs() < 1e-5,
                "inv_normal_cdf_f32({p})={z32} vs {exact}"
            );
        }
        assert!(triad_inv_normal_cdf_f32(f32::NAN).is_nan());
        assert!(triad_inv_normal_cdf_f64(f64::INFINITY).is_nan());

        // 2. Batched 1D Morse gate bit-exact parity with scalar stepping
        let obs = [0.0f32, 0.01, 5.0, 0.01, 0.02, 6.0, 6.01, 6.02];
        let dts = [4_166_667u64; 8];
        let mut st_single = TriadMorseState {
            variance: 0.05 * 0.05,
            chi2_threshold: 25.0,
            tau_ref_ns: 1_000_000_000,
            ..TriadMorseState::default()
        };
        let mut st_batch = st_single;
        let mut codes_single = [0i32; 8];
        let mut codes_batch = [0i32; 8];
        for i in 0..obs.len() {
            codes_single[i] = unsafe { morse_gate_step_1d_f32(&mut st_single, obs[i], dts[i]) };
        }
        let rc = unsafe {
            triad_morse_gate_step_1d_batch_f32(
                &mut st_batch,
                obs.as_ptr(),
                dts.as_ptr(),
                obs.len(),
                codes_batch.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0);
        assert_eq!(codes_single, codes_batch);
        assert_eq!(st_single.total_glints, st_batch.total_glints);
        assert_eq!(st_single.total_steps, st_batch.total_steps);
        assert_eq!(st_batch.total_glints, 1);
        assert_eq!(st_batch.total_steps, 1);

        // 3. Atomic GLOBAL_ARENA try_lock / unlock + checked caller-owned init
        assert_eq!(triad_arena_align_bytes(), 64);
        let locked = triad_arena_global_try_lock();
        assert!(!locked.is_null());
        assert!(triad_arena_global_try_lock().is_null());
        assert_eq!(triad_arena_global_unlock(core::ptr::null_mut()), -1);
        assert_eq!(triad_arena_global_unlock(locked), 0);
        assert_eq!(triad_arena_global_unlock(locked), -1);

        let mut boxed = std::boxed::Box::<TriadUniversalArena>::new_uninit();
        unsafe {
            assert_eq!(triad_arena_init_checked(boxed.as_mut_ptr(), 128), -1);
            assert_eq!(
                triad_arena_init_checked(boxed.as_mut_ptr(), triad_arena_size_bytes()),
                0
            );
            let arena = boxed.assume_init();
            assert_eq!(arena.stiffness_so3_r[0], 1.0);
        }
    }

    #[test]
    fn test_bridge2_pathion_q88_algebra_and_simd_parity() {
        assert_eq!(core::mem::size_of::<PathionQ88>(), 64);
        assert_eq!(core::mem::align_of::<PathionQ88>(), 64);

        // 1. Identity e_0 * e_k = e_k * e_0 = e_k, e_k^2 = -e_0, anticommutativity for k != j > 0
        let one = PathionQ88::one();
        let neg_one = PathionQ88 {
            lanes: {
                let mut l = [0i16; 32];
                l[0] = -PATHION_Q88_ONE;
                l
            },
        };
        let basis_limit = if cfg!(miri) { 8usize } else { 32usize };
        for k in 0..basis_limit {
            let ek = PathionQ88::basis(k);
            assert_eq!(pathion::pathion_q88_mul(&one, &ek, PATHION_Q88_SATURATING), ek);
            assert_eq!(pathion::pathion_q88_mul(&ek, &one, PATHION_Q88_SATURATING), ek);
            if k > 0 {
                assert_eq!(
                    pathion::pathion_q88_mul(&ek, &ek, PATHION_Q88_SATURATING),
                    neg_one
                );
            }
            for j in (k + 1)..basis_limit {
                let ej = PathionQ88::basis(j);
                let p_kj = pathion::pathion_q88_mul(&ek, &ej, PATHION_Q88_SATURATING);
                let p_jk = pathion::pathion_q88_mul(&ej, &ek, PATHION_Q88_SATURATING);
                if k > 0 {
                    assert_eq!(p_kj.lanes[k ^ j], -p_jk.lanes[k ^ j]);
                }
                assert_eq!(p_kj, pathion::pathion_q88_mul_recursive(&ek, &ej, PATHION_Q88_SATURATING));
            }
        }

        // 2. Hamilton quaternion subalgebra: e1*e2=e3, e2*e3=e1, e3*e1=e2
        assert_eq!(
            pathion::pathion_q88_mul(&PathionQ88::basis(1), &PathionQ88::basis(2), PATHION_Q88_SATURATING),
            PathionQ88::basis(3)
        );
        assert_eq!(
            pathion::pathion_q88_mul(&PathionQ88::basis(2), &PathionQ88::basis(3), PATHION_Q88_SATURATING),
            PathionQ88::basis(1)
        );
        assert_eq!(
            pathion::pathion_q88_mul(&PathionQ88::basis(3), &PathionQ88::basis(1), PATHION_Q88_SATURATING),
            PathionQ88::basis(2)
        );

        // 3. Exact SIMD vs textbook recursive Cayley-Dickson parity across random + extreme inputs
        let mut seed: u64 = 0x5EED_CAFE_2026_0032;
        let mut next_i16 = |range: i16| -> i16 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let raw = ((seed >> 33) as i32 % (2 * (range as i32) + 1)) - (range as i32);
            raw as i16
        };

        // Include extreme i16::MIN / i16::MAX saturation & wrapping test
        let extreme_a = PathionQ88 { lanes: [i16::MIN; 32] };
        let extreme_b = PathionQ88 { lanes: [i16::MIN; 32] };
        assert_eq!(
            pathion::pathion_q88_mul(&extreme_a, &extreme_b, PATHION_Q88_SATURATING),
            pathion::pathion_q88_mul_recursive(&extreme_a, &extreme_b, PATHION_Q88_SATURATING)
        );
        assert_eq!(
            pathion::pathion_q88_mul(&extreme_a, &extreme_b, PATHION_Q88_WRAPPING),
            pathion::pathion_q88_mul_recursive(&extreme_a, &extreme_b, PATHION_Q88_WRAPPING)
        );

        // Conjugate anti-automorphism (x * y)* == y* * x* (in exact non-overflowing range)
        let n_trials = if cfg!(miri) { 8 } else { 64 };
        for _ in 0..n_trials {
            let mut a = PathionQ88::zero();
            let mut b = PathionQ88::zero();
            for k in 0..32 {
                a.lanes[k] = next_i16(512);
                b.lanes[k] = next_i16(512);
            }
            let simd_sat = pathion::pathion_q88_mul(&a, &b, PATHION_Q88_SATURATING);
            let rec_sat = pathion::pathion_q88_mul_recursive(&a, &b, PATHION_Q88_SATURATING);
            assert_eq!(simd_sat, rec_sat);

            let simd_wrap = pathion::pathion_q88_mul(&a, &b, PATHION_Q88_WRAPPING);
            let rec_wrap = pathion::pathion_q88_mul_recursive(&a, &b, PATHION_Q88_WRAPPING);
            assert_eq!(simd_wrap, rec_wrap);

            // Exact integer check: (a*b)* == b* * a* (using multiples of 256 so >> 8 is exact)
            let mut ai = PathionQ88::zero();
            let mut bi = PathionQ88::zero();
            for k in 0..32 {
                ai.lanes[k] = (next_i16(3)) * 256;
                bi.lanes[k] = (next_i16(3)) * 256;
            }
            let lhs = pathion::pathion_q88_mul(&ai, &bi, PATHION_Q88_SATURATING).conj_saturating();
            let rhs = pathion::pathion_q88_mul(
                &bi.conj_saturating(),
                &ai.conj_saturating(),
                PATHION_Q88_SATURATING,
            );
            assert_eq!(lhs, rhs);
        }

        // 4. Classic Sedenion/Pathion zero-divisor witness (e_3 + e_10) * (e_6 - e_15) == 0
        //    Verify non-zero factors exist with exact zero product in 16D/32D Cayley-Dickson!
        let mut zd_a = PathionQ88::zero();
        zd_a.lanes[3] = PATHION_Q88_ONE;
        zd_a.lanes[10] = PATHION_Q88_ONE;
        let mut zd_b = PathionQ88::zero();
        zd_b.lanes[6] = PATHION_Q88_ONE;
        // Check sign of e3*e6 vs e10*e15 to choose the exact cancellation sign for this doubling convention
        let s1 = cd_basis_sign(32, 3, 6);
        let s2 = cd_basis_sign(32, 10, 15);
        zd_b.lanes[15] = if s1 == s2 { -PATHION_Q88_ONE } else { PATHION_Q88_ONE };
        let zd_prod = pathion::pathion_q88_mul(&zd_a, &zd_b, PATHION_Q88_SATURATING);
        assert_eq!(zd_prod, PathionQ88::zero());

        // 5. C-ABI pathion_q88_mul & pathion_q88_batch_mul (including in-place aliasing)
        let a_arr = [zd_a, PathionQ88::basis(1), PathionQ88::basis(7)];
        let b_arr = [zd_b, PathionQ88::basis(2), PathionQ88::basis(7)];
        let mut out_arr = [PathionQ88::zero(); 3];
        unsafe {
            assert_eq!(
                pathion_q88_batch_mul(
                    a_arr.as_ptr(),
                    b_arr.as_ptr(),
                    3,
                    PATHION_Q88_SATURATING,
                    out_arr.as_mut_ptr()
                ),
                0
            );
            assert_eq!(out_arr[0], PathionQ88::zero());
            assert_eq!(out_arr[1], PathionQ88::basis(3));
            assert_eq!(out_arr[2], neg_one);

            let mut aliased = PathionQ88::basis(1);
            let aliased_ptr = core::ptr::addr_of_mut!(aliased);
            assert_eq!(
                pathion_q88_mul(
                    aliased_ptr as *const PathionQ88,
                    &PathionQ88::basis(2),
                    PATHION_Q88_SATURATING,
                    aliased_ptr,
                ),
                0
            );
            assert_eq!(aliased, PathionQ88::basis(3));
            let aliased_ptr2 = core::ptr::addr_of_mut!(aliased);
            assert_eq!(
                pathion_q88_mul(
                    aliased_ptr2 as *const PathionQ88,
                    aliased_ptr2 as *const PathionQ88,
                    99,
                    aliased_ptr2,
                ),
                -1
            );
        }
    }

    #[test]
    fn test_lean436_golden_vectors_parity() {
        // Zero-dependency parser verifying all 320 constructive Lean 4.36 golden vectors
        // (280 PathionQ88 + 40 Morse integer vectors + arena geometry constants) exported by
        // `formalization_constructive/ExportTriadVectors.lean`.
        const RAW: &str = include_str!("../../../results/triad_golden_vectors.json");

        fn parse_i64_field(line: &str, key: &str) -> i64 {
            let pat = std::format!("\"{}\":", key);
            let start = line.find(&pat).expect("missing integer key") + pat.len();
            let rest = line[start..].trim_start();
            let end = rest
                .find(|c: char| !c.is_ascii_digit() && c != '-')
                .unwrap_or(rest.len());
            rest[..end].parse::<i64>().expect("valid i64")
        }

        fn parse_i16_arr32(line: &str, key: &str) -> [i16; 32] {
            let pat = std::format!("\"{}\":[", key);
            let start = line.find(&pat).expect("missing array key") + pat.len();
            let rest = &line[start..];
            let end = rest.find(']').expect("closing bracket");
            let mut out = [0i16; 32];
            let mut count = 0usize;
            for tok in rest[..end].split(',') {
                out[count] = tok.trim().parse::<i16>().expect("valid i16 lane");
                count += 1;
            }
            assert_eq!(count, 32);
            out
        }

        // 1. Arena geometry parity
        assert_eq!(
            parse_i64_field(RAW, "triad_universal_arena_bytes") as usize,
            core::mem::size_of::<TriadUniversalArena>()
        );
        let expected_total = parse_i64_field(RAW, "total_vectors") as usize;
        assert!(expected_total >= 250, "expected >= 250 golden vectors");

        let mut pathion_checked = 0usize;
        let mut morse_checked = 0usize;

        for line in RAW.lines() {
            let trimmed = line.trim();
            if trimmed.contains("\"expected_out\":[") {
                // Under Miri, verify representative basis/boundary/fuzz vectors to avoid
                // interpreting 45k decimal string parses; normal `cargo test` verifies all 280!
                #[cfg(miri)]
                let should_check = pathion_checked < 4 || pathion_checked == 100 || pathion_checked == 279;
                #[cfg(not(miri))]
                let should_check = true;

                if should_check {
                    let mode = parse_i64_field(trimmed, "mode") as u32;
                    let a = PathionQ88 {
                        lanes: parse_i16_arr32(trimmed, "a"),
                    };
                    let b = PathionQ88 {
                        lanes: parse_i16_arr32(trimmed, "b"),
                    };
                    let expected_out = PathionQ88 {
                        lanes: parse_i16_arr32(trimmed, "expected_out"),
                    };
                    let expected_conj = PathionQ88 {
                        lanes: parse_i16_arr32(trimmed, "expected_conj_a"),
                    };
                    let got_simd = pathion::pathion_q88_mul(&a, &b, mode);
                    assert_eq!(got_simd, expected_out, "SIMD/table mismatch at vector {}", pathion_checked);
                    let got_rec = pathion::pathion_q88_mul_recursive(&a, &b, mode);
                    assert_eq!(got_rec, expected_out, "recursive mismatch at vector {}", pathion_checked);
                    assert_eq!(a.conj_saturating(), expected_conj, "conj mismatch at vector {}", pathion_checked);
                }
                pathion_checked += 1;
            } else if trimmed.contains("\"i_morse\":") {
                #[cfg(miri)]
                let should_check_morse = morse_checked < 6 || morse_checked == 39;
                #[cfg(not(miri))]
                let should_check_morse = true;

                if should_check_morse {
                    let vp = parse_i64_field(trimmed, "v_prev") as i128;
                    let vc = parse_i64_field(trimmed, "v_curr") as i128;
                    let vn = parse_i64_field(trimmed, "v_next") as i128;
                    let expected_im = parse_i64_field(trimmed, "i_morse") as i128;
                    let expected_ext = trimmed.contains("\"is_strict_extremum\":true");
                    let im = (vc - vp) * (vc - vn);
                    assert_eq!(im, expected_im, "morse product mismatch at vector {}", morse_checked);
                    let is_ext = (vc > vp && vc > vn) || (vc < vp && vc < vn);
                    assert_eq!(im > 0, expected_ext);
                    assert_eq!(is_ext, expected_ext);
                }
                morse_checked += 1;
            }
        }

        assert!(pathion_checked >= 250, "expected >= 250 pathion vectors, got {}", pathion_checked);
        assert_eq!(pathion_checked + morse_checked, expected_total);
    }
}
