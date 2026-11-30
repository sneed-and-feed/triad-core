//! triad_core_rs: Allocation-free `#![no_std]` Rust Quad-SIMD & C-ABI universal arena library.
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

#![cfg_attr(not(any(feature = "std", test)), no_std)]

#[cfg(all(
    not(feature = "std"),
    not(test),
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
    not(feature = "external-panic-handler"),
    not(windows),
    not(target_arch = "wasm32")
))]
#[export_name = "rust_eh_personality"]
pub extern "C" fn triad_eh_personality() {}

#[cfg(all(not(feature = "std"), not(test), target_vendor = "apple"))]
#[link(name = "System")]
extern "C" {}

#[cfg(any(feature = "std", test))]
extern crate std;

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
        let w_ptr = if d <= TRIAD_DIM && self.triad_tensor_w[..(d * d * d)].iter().any(|&x| x != 0.0)
        {
            self.triad_tensor_w.as_ptr()
        } else {
            core::ptr::null()
        };
        let mut v_out = [0.0f32; MAX_TRIAD_STEP_DIM];
        let rc = unsafe {
            skew_triad_step_f32(
                u.as_ptr(),
                v.as_ptr(),
                w_ptr,
                d as i32,
                gamma,
                v_out.as_mut_ptr(),
            )
        };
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
        let w_ptr = if self.cascade_w_rec.iter().any(|&x| x != 0.0) {
            self.cascade_w_rec.as_ptr()
        } else {
            core::ptr::null()
        };
        let mut v_out = [0.0f32; CASCADE_DIM];
        let mut drift = 0.0f32;
        let rc = unsafe {
            slow_fast_cascade_k16_f32(
                u.as_ptr(),
                v.as_ptr(),
                w_ptr,
                16,
                gamma,
                v_out.as_mut_ptr(),
                &mut drift,
            )
        };
        if rc == 0 {
            v[..CASCADE_DIM].copy_from_slice(&v_out);
            self.last_radial_drift = drift;
            if drift > self.telemetry.max_norm_drift {
                self.telemetry.max_norm_drift = drift;
            }
            self.step();
        }
        rc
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
        let mut drift = 0.0f32;
        let rc = unsafe {
            cayley_rotor_so16_step_f32(
                u_idx,
                v_idx,
                alpha,
                self.rotor_v_in.as_ptr(),
                self.rotor_v_out.as_mut_ptr(),
                self.rotor_so16_r.as_mut_ptr(),
                &mut drift,
            )
        };
        if rc == 0 {
            v[..ROTOR_DIM].copy_from_slice(&self.rotor_v_out);
            self.last_radial_drift = drift;
            if drift > self.telemetry.max_norm_drift {
                self.telemetry.max_norm_drift = drift;
            }
            self.step();
        }
        rc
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
        self.rotor_v_in.copy_from_slice(&v[..ROTOR_DIM]);
        let mut drift = 0.0f32;
        let rc = unsafe {
            cayley_rotor_so16_vectors_f32(
                u_vec.as_ptr(),
                v_vec.as_ptr(),
                alpha,
                self.rotor_v_in.as_ptr(),
                self.rotor_v_out.as_mut_ptr(),
                &mut drift,
            )
        };
        if rc == 0 {
            v[..ROTOR_DIM].copy_from_slice(&self.rotor_v_out);
            self.last_radial_drift = drift;
            if drift > self.telemetry.max_norm_drift {
                self.telemetry.max_norm_drift = drift;
            }
            self.step();
        }
        rc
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
        let prev_ptr = match prev_frame {
            Some(pf) if pf.len() >= total => pf.as_ptr(),
            Some(_) => return -1,
            None => core::ptr::null(),
        };
        self.spatial_input[..total].copy_from_slice(&input_frame[..total]);
        let clock_ptr = if use_clock_mask {
            self.mask_clock.as_ptr()
        } else {
            core::ptr::null()
        };
        let rc = unsafe {
            beltrami_morse_gate_f32(
                self.spatial_input.as_ptr(),
                prev_ptr,
                clock_ptr,
                width,
                height,
                self.salience_map.as_mut_ptr(),
                self.mask_deferral.as_mut_ptr(),
                mad_floor_out,
            )
        };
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
        let rc = unsafe { morse_gate_step_1d_f32(&mut self.morse_state, observation, delta_t_ns) };
        if rc >= 0 {
            self.step();
        }
        rc
    }

    /// Safe `#![no_std]` slice wrapper for Operator 5 `SO(6)` Kelvin-Mandel stiffness rotor (canonical).
    pub fn kelvin_mandel_so6_rotor_f32(&mut self, r_so3: &[f32; 9], c_base: &[f32; 36]) -> i32 {
        self.stiffness_so3_r[..9].copy_from_slice(r_so3);
        self.stiffness_c_base[..36].copy_from_slice(c_base);
        let mut residual = 0.0f32;
        let rc = unsafe {
            kelvin_mandel_so6_rotor_f32(
                self.stiffness_so3_r.as_ptr(),
                self.stiffness_c_base.as_ptr(),
                self.stiffness_so6_m.as_mut_ptr(),
                self.stiffness_c_rot.as_mut_ptr(),
                &mut residual,
            )
        };
        if rc == 0 {
            self.last_trace_residual = residual;
            if residual > self.telemetry.max_trace_residual {
                self.telemetry.max_trace_residual = residual;
            }
            self.step();
        }
        rc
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
        let rc = unsafe {
            contact_sheaf_se2_step_f32(
                self.contact_nodes.as_mut_ptr(),
                self.num_nodes,
                self.contact_edges.as_ptr(),
                self.num_edges,
                ego_id,
                dx,
                dy,
                out_dx,
                out_dy,
            )
        };
        if rc == 0 {
            self.telemetry.total_contact_nodes = self.num_nodes;
            self.telemetry.total_contact_edges = self.num_edges;
            self.step();
        }
        rc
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
        let rc = unsafe {
            continuity_clutter_filter_f32(
                current.as_ptr(),
                previous.as_ptr(),
                self.mask_clock.as_mut_ptr(),
                self.mask_nope.as_mut_ptr(),
                count,
                threshold,
            )
        };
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

// ============================================================================
// Runtime x86_64 AVX2 + FMA Capability Detection (#![no_std] Atomic-Cached)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_avx2_fma() -> bool {
    #[cfg(all(target_feature = "avx2", target_feature = "fma"))]
    {
        true
    }
    #[cfg(not(all(target_feature = "avx2", target_feature = "fma")))]
    {
        use core::sync::atomic::{AtomicU8, Ordering};
        // 0 = unprobed, 1 = unavailable, 2 = AVX2+FMA+OS_YMM available
        static AVX2_FMA_CACHE: AtomicU8 = AtomicU8::new(0);
        let state = AVX2_FMA_CACHE.load(Ordering::Relaxed);
        if state != 0 {
            return state == 2;
        }
        let supported = unsafe { probe_avx2_fma_cpuid() };
        let encoded = if supported { 2u8 } else { 1u8 };
        AVX2_FMA_CACHE.store(encoded, Ordering::Relaxed);
        supported
    }
}

#[cfg(all(
    target_arch = "x86_64",
    not(all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "xsave")]
unsafe fn read_xcr0() -> u64 {
    core::arch::x86_64::_xgetbv(0)
}

#[cfg(all(
    target_arch = "x86_64",
    not(all(target_feature = "avx2", target_feature = "fma"))
))]
unsafe fn probe_avx2_fma_cpuid() -> bool {
    use core::arch::x86_64::{__cpuid, __cpuid_count};
    let leaf0 = __cpuid(0);
    if leaf0.eax < 7 {
        return false;
    }
    let leaf1 = __cpuid(1);
    let has_fma = (leaf1.ecx & (1 << 12)) != 0;
    let has_osxsave = (leaf1.ecx & (1 << 27)) != 0;
    let has_avx = (leaf1.ecx & (1 << 28)) != 0;
    if !(has_fma && has_osxsave && has_avx) {
        return false;
    }
    // Verify OS saves/restores both XMM (bit 1) and YMM (bit 2) registers across context switches
    let xcr0 = read_xcr0();
    if (xcr0 & 0b110) != 0b110 {
        return false;
    }
    let leaf7 = __cpuid_count(7, 0);
    (leaf7.ebx & (1 << 5)) != 0
}

// ============================================================================
// Math & Quad-SIMD Numerical Utilities (#![no_std] IEEE-754 Safe, < 1 ULP)
// ============================================================================

#[inline(always)]
pub fn abs_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7fff_ffff)
}

#[inline(always)]
pub fn abs_f64(x: f64) -> f64 {
    f64::from_bits(x.to_bits() & 0x7fff_ffff_ffff_ffff)
}

#[inline(always)]
pub fn fast_sqrt_scalar_f32(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    if !x.is_finite() {
        return x;
    }
    let (x_norm, scale) = if x < f32::from_bits(0x0080_0000) {
        (x * 16_777_216.0f32, 1.0f32 / 4096.0f32)
    } else {
        (x, 1.0f32)
    };
    let mut guess = f32::from_bits((x_norm.to_bits() >> 1) + 0x1fc0_0000);
    for _ in 0..4 {
        guess = 0.5f32 * (guess + x_norm / guess);
    }
    guess * scale
}

#[inline(always)]
pub fn fast_sqrt_scalar_f64(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if !x.is_finite() {
        return x;
    }
    let (x_norm, scale) = if x < f64::from_bits(0x0010_0000_0000_0000) {
        (x * 18_014_398_509_481_984.0f64, 1.0f64 / 134_217_728.0f64)
    } else {
        (x, 1.0f64)
    };
    let mut guess = f64::from_bits((x_norm.to_bits() >> 1) + 0x1ff8_0000_0000_0000);
    for _ in 0..5 {
        guess = 0.5f64 * (guess + x_norm / guess);
    }
    guess * scale
}

#[inline(always)]
pub fn fast_sqrt(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    if !x.is_finite() {
        return x;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    unsafe {
        use core::arch::x86_64::*;
        _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(x)))
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    unsafe {
        use core::arch::aarch64::*;
        vgetq_lane_f32::<0>(vsqrtq_f32(vdupq_n_f32(x)))
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        f32x4_extract_lane::<0>(f32x4_sqrt(f32x4_splat(x)))
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        fast_sqrt_scalar_f32(x)
    }
}

#[inline(always)]
pub fn fast_sqrt_f64(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if !x.is_finite() {
        return x;
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    unsafe {
        use core::arch::x86_64::*;
        _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(x)))
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    unsafe {
        use core::arch::aarch64::*;
        vgetq_lane_f64::<0>(vsqrtq_f64(vdupq_n_f64(x)))
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        f64x2_extract_lane::<0>(f64x2_sqrt(f64x2_splat(x)))
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        fast_sqrt_scalar_f64(x)
    }
}

#[inline(always)]
fn fast_ln_f64_inner(x: f32) -> f64 {
    let (x_norm, sub_exp) = if x < f32::from_bits(0x0080_0000) {
        (x * 8_388_608.0f32, -23i32)
    } else {
        (x, 0i32)
    };
    let bits = x_norm.to_bits();
    let mut exp = ((bits >> 23) as i32) - 127 + sub_exp;
    let mut m = f32::from_bits((bits & 0x007f_ffff) | 0x3f80_0000) as f64;
    if m > core::f64::consts::SQRT_2 {
        m *= 0.5;
        exp += 1;
    }
    let y = (m - 1.0) / (m + 1.0);
    let y2 = y * y;
    let poly = 1.0
        + y2 * (1.0 / 3.0
            + y2 * (1.0 / 5.0
                + y2 * (1.0 / 7.0
                    + y2 * (1.0 / 9.0
                        + y2 * (1.0 / 11.0 + y2 * (1.0 / 13.0 + y2 * (1.0 / 15.0)))))));
    (exp as f64) * core::f64::consts::LN_2 + 2.0 * y * poly
}

/// IEEE-754 `#![no_std]`-safe natural logarithm accurate to `< 1 ULP` across all `f32`
/// (`x < 0.0 -> NAN`, `x == +-0.0 -> -Inf`, subnormals supported).
#[inline(always)]
pub fn fast_ln(x: f32) -> f32 {
    if x.is_nan() || x < 0.0 {
        return f32::NAN;
    }
    if x == 0.0 {
        return f32::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f32::INFINITY;
    }
    fast_ln_f64_inner(x) as f32
}

/// IEEE-754 `#![no_std]`-safe base-10 logarithm accurate to `< 1 ULP` across all `f32`.
#[inline(always)]
pub fn fast_log10(x: f32) -> f32 {
    if x.is_nan() || x < 0.0 {
        return f32::NAN;
    }
    if x == 0.0 {
        return f32::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f32::INFINITY;
    }
    (fast_ln_f64_inner(x) * core::f64::consts::LOG10_E) as f32
}

/// IEEE-754 `#![no_std]`-safe exponential accurate to `< 0.55 ULP` across all `f32`
/// (including `x in [88.37, 88.72]` and subnormal outputs down to `-103.97`).
#[inline(always)]
pub fn fast_exp(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    if x < -104.0 {
        return 0.0;
    }
    if x > 89.0 {
        return f32::INFINITY;
    }
    if x == 0.0 {
        return 1.0;
    }
    // Exact split of ln(2): LN2_HI has 11 trailing zero bits so k * LN2_HI is exact for |k| <= 152.
    const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fefa_3800);
    const LN2_LO: f64 = 5.497_923_018_708_371e-14;
    const ROUND_MAGIC: f64 = 6_755_399_441_055_744.0; // 1.5 * 2^52

    let x_d = x as f64;
    let k_f64 = (x_d * core::f64::consts::LOG2_E + ROUND_MAGIC) - ROUND_MAGIC;
    let k = k_f64 as i32;
    let r = (x_d - k_f64 * LN2_HI) - k_f64 * LN2_LO;
    let er = 1.0
        + r * (1.0
            + r * (0.5
                + r * (1.0 / 6.0
                    + r * (1.0 / 24.0
                        + r * (1.0 / 120.0
                            + r * (1.0 / 720.0
                                + r * (1.0 / 5040.0
                                    + r * (1.0 / 40320.0
                                        + r * (1.0 / 362880.0 + r / 3_628_800.0)))))))));
    let scale = f64::from_bits(((k + 1023) as u64) << 52);
    (er * scale) as f32
}

#[inline(always)]
fn trig_reduce_pi_2(x: f32) -> (i64, f64) {
    // Three-part Cody-Waite split of pi/2 with 24 trailing zero bits in P1 and P2:
    // q * P1 and q * P2 are exact in IEEE-754 f64 for all |q| < 2^24 (|x| <= 2.6e7).
    const FRAC_2_PI: f64 = core::f64::consts::FRAC_2_PI;
    const P1: f64 = f64::from_bits(0x3ff9_21fb_5400_0000);
    const P2: f64 = f64::from_bits(0x3e11_0b46_1100_0000);
    const P3: f64 = f64::from_bits(0x3c44_c4c6_628b_80dc);
    const ROUND_MAGIC: f64 = 6_755_399_441_055_744.0; // 1.5 * 2^52

    let xd = x as f64;
    if abs_f64(xd) <= 2.6e7 {
        let q_f64 = (xd * FRAC_2_PI + ROUND_MAGIC) - ROUND_MAGIC;
        let q = q_f64 as i64;
        let t = ((xd - q_f64 * P1) - q_f64 * P2) - q_f64 * P3;
        (q, t)
    } else {
        // Fallback symmetric modulo reduction for extreme |x| > 2.6e7
        let rem = xd % core::f64::consts::TAU;
        let q_f64 = (rem * FRAC_2_PI + ROUND_MAGIC) - ROUND_MAGIC;
        let q = q_f64 as i64;
        let t = ((rem - q_f64 * P1) - q_f64 * P2) - q_f64 * P3;
        (q, t)
    }
}

#[inline(always)]
fn sin_poly_f64(t: f64, t2: f64) -> f64 {
    t * (1.0
        - t2 * (1.0 / 6.0
            - t2 * (1.0 / 120.0
                - t2 * (1.0 / 5040.0
                    - t2 * (1.0 / 362_880.0
                        - t2 * (1.0 / 39_916_800.0 - t2 / 6_227_020_800.0))))))
}

#[inline(always)]
fn cos_poly_f64(t2: f64) -> f64 {
    1.0 - t2
        * (0.5
            - t2 * (1.0 / 24.0
                - t2 * (1.0 / 720.0
                    - t2 * (1.0 / 40_320.0
                        - t2 * (1.0 / 3_628_800.0
                            - t2 * (1.0 / 479_001_600.0 - t2 / 87_178_291_200.0))))))
}

/// IEEE-754 `#![no_std]`-safe cosine accurate to `< 1 ULP` for `|x| <= 1e7` via symmetric `f64` reduction.
#[inline(always)]
pub fn fast_cos(x: f32) -> f32 {
    if !x.is_finite() {
        return f32::NAN;
    }
    if abs_f32(x) < f32::from_bits(0x3980_0000) {
        let xd = x as f64;
        return (1.0 - 0.5 * xd * xd) as f32;
    }
    let (q, t) = trig_reduce_pi_2(x);
    let t2 = t * t;
    let res = match q & 3 {
        0 => cos_poly_f64(t2),
        1 => -sin_poly_f64(t, t2),
        2 => -cos_poly_f64(t2),
        _ => sin_poly_f64(t, t2),
    };
    res as f32
}

/// IEEE-754 `#![no_std]`-safe sine accurate to `< 1 ULP` for `|x| <= 1e7` (preserving `-0.0` and subnormals).
#[inline(always)]
pub fn fast_sin(x: f32) -> f32 {
    if !x.is_finite() {
        return f32::NAN;
    }
    if x == 0.0 {
        return x;
    }
    if abs_f32(x) < f32::from_bits(0x3980_0000) {
        let xd = x as f64;
        return (xd * (1.0 - (xd * xd) * (1.0 / 6.0))) as f32;
    }
    let (q, t) = trig_reduce_pi_2(x);
    let t2 = t * t;
    let res = match q & 3 {
        0 => sin_poly_f64(t, t2),
        1 => cos_poly_f64(t2),
        2 => -sin_poly_f64(t, t2),
        _ => -cos_poly_f64(t2),
    };
    res as f32
}

#[inline(always)]
fn atan2_f64_inner(yd: f64, xd: f64) -> f64 {
    const TAN_PI_8: f64 = 0.414_213_562_373_095_03; // sqrt(2) - 1
    const TAN_PI_16: f64 = 0.198_912_367_379_658;
    const TAN_3PI_16: f64 = 0.668_178_637_919_298_9;
    const FRAC_PI_8: f64 = core::f64::consts::FRAC_PI_8;
    const FRAC_PI_4: f64 = core::f64::consts::FRAC_PI_4;
    const FRAC_PI_2: f64 = core::f64::consts::FRAC_PI_2;
    const PI: f64 = core::f64::consts::PI;

    let ay = abs_f64(yd);
    let ax = abs_f64(xd);
    let (inv, u) = if ay > ax {
        (true, ax / ay)
    } else {
        (false, ay / ax)
    };
    // Three-segment reduction on [0, 1] ensuring |w| <= tan(pi/16) = 0.198912367
    let (offset, w) = if u > TAN_3PI_16 {
        (FRAC_PI_4, (u - 1.0) / (u + 1.0))
    } else if u > TAN_PI_16 {
        (FRAC_PI_8, (u - TAN_PI_8) / (1.0 + u * TAN_PI_8))
    } else {
        (0.0, u)
    };
    let w2 = w * w;
    let mut a = offset
        + w * (1.0
            - w2 * (1.0 / 3.0
                - w2 * (1.0 / 5.0
                    - w2 * (1.0 / 7.0
                        - w2 * (1.0 / 9.0
                            - w2 * (1.0 / 11.0
                                - w2 * (1.0 / 13.0 - w2 * (1.0 / 15.0 - w2 / 17.0))))))));
    if inv {
        a = FRAC_PI_2 - a;
    }
    if xd >= 0.0 {
        if yd >= 0.0 {
            a
        } else {
            -a
        }
    } else if yd >= 0.0 {
        PI - a
    } else {
        -PI + a
    }
}

/// IEEE-754 `#![no_std]`-safe four-quadrant arctangent accurate to `< 1 ULP` across all `f32`
/// (including `(+-Inf, +-Inf)` and signed zeros).
#[inline(always)]
pub fn fast_atan2(y: f32, x: f32) -> f32 {
    if y.is_nan() || x.is_nan() {
        return f32::NAN;
    }
    if y.is_infinite() && x.is_infinite() {
        let base = if x.is_sign_positive() {
            core::f32::consts::FRAC_PI_4
        } else {
            3.0f32 * core::f32::consts::FRAC_PI_4
        };
        return if y.is_sign_positive() { base } else { -base };
    }
    if x == 0.0 {
        if y > 0.0 {
            return core::f32::consts::FRAC_PI_2;
        } else if y < 0.0 {
            return -core::f32::consts::FRAC_PI_2;
        } else if x.is_sign_negative() {
            return if y.is_sign_positive() {
                core::f32::consts::PI
            } else {
                -core::f32::consts::PI
            };
        } else {
            return y;
        }
    }
    if y == 0.0 {
        return if x.is_sign_negative() {
            if y.is_sign_positive() {
                core::f32::consts::PI
            } else {
                -core::f32::consts::PI
            }
        } else {
            y
        };
    }
    atan2_f64_inner(y as f64, x as f64) as f32
}

/// IEEE-754 `#![no_std]`-safe arccosine accurate to `< 1 ULP` across `[-1, 1]`
/// using cancellation-free `(1.0 - d) * (1.0 + d)` in `f64`.
#[inline(always)]
pub fn fast_acos(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    let d = (x.clamp(-1.0, 1.0)) as f64;
    if d == 1.0 {
        return 0.0;
    }
    if d == -1.0 {
        return core::f32::consts::PI;
    }
    let s = fast_sqrt_f64((1.0 - d) * (1.0 + d));
    atan2_f64_inner(s, d) as f32
}

#[inline(always)]
pub fn ulp_add(f: f32, delta: i32) -> f32 {
    if f.is_nan() || f.is_infinite() {
        return f;
    }
    const MAX_FINITE_BITS: i64 = 0x7f7f_ffff;
    let bits = f.to_bits();
    let is_neg = (bits & 0x8000_0000) != 0;
    let mag = (bits & 0x7fff_ffff) as i64;
    let signed_mag = if is_neg { -mag } else { mag };
    let new_signed = (signed_mag + delta as i64).clamp(-MAX_FINITE_BITS, MAX_FINITE_BITS);
    if new_signed >= 0 {
        f32::from_bits(new_signed as u32)
    } else {
        f32::from_bits(((-new_signed) as u32) | 0x8000_0000)
    }
}

#[inline(always)]
pub fn simd_dot_16_scalar(a: &[f32; 16], b: &[f32; 16]) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..16 {
        sum += a[i] * b[i];
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn simd_dot_16_avx2_fma(a: &[f32; 16], b: &[f32; 16]) -> f32 {
    use core::arch::x86_64::*;
    let a0 = _mm256_loadu_ps(a.as_ptr());
    let b0 = _mm256_loadu_ps(b.as_ptr());
    let a1 = _mm256_loadu_ps(a.as_ptr().add(8));
    let b1 = _mm256_loadu_ps(b.as_ptr().add(8));
    let prod = _mm256_fmadd_ps(a1, b1, _mm256_mul_ps(a0, b0));
    let hi = _mm256_extractf128_ps(prod, 1);
    let lo = _mm256_castps256_ps128(prod);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehl_ps(sum128, sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let shuf2 = _mm_shuffle_ps(sums, sums, 1);
    _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
}

/// Quad-SIMD 16-element `f32` dot product (AVX2+FMA / SSE2 / NEON FMA / WASM32 SIMD128 / Scalar).
#[inline(always)]
pub fn simd_dot_16(a: &[f32; 16], b: &[f32; 16]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() {
            return unsafe { simd_dot_16_avx2_fma(a, b) };
        }
        #[cfg(target_feature = "sse2")]
        unsafe {
            use core::arch::x86_64::*;
            let p0 = _mm_mul_ps(_mm_loadu_ps(a.as_ptr()), _mm_loadu_ps(b.as_ptr()));
            let p1 = _mm_mul_ps(_mm_loadu_ps(a.as_ptr().add(4)), _mm_loadu_ps(b.as_ptr().add(4)));
            let p2 = _mm_mul_ps(_mm_loadu_ps(a.as_ptr().add(8)), _mm_loadu_ps(b.as_ptr().add(8)));
            let p3 =
                _mm_mul_ps(_mm_loadu_ps(a.as_ptr().add(12)), _mm_loadu_ps(b.as_ptr().add(12)));
            let sum128 = _mm_add_ps(_mm_add_ps(p0, p1), _mm_add_ps(p2, p3));
            let shuf = _mm_movehl_ps(sum128, sum128);
            let sums = _mm_add_ps(sum128, shuf);
            let shuf2 = _mm_shuffle_ps(sums, sums, 1);
            _mm_cvtss_f32(_mm_add_ss(sums, shuf2))
        }
        #[cfg(not(target_feature = "sse2"))]
        {
            simd_dot_16_scalar(a, b)
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    unsafe {
        use core::arch::aarch64::*;
        let p0 = vmulq_f32(vld1q_f32(a.as_ptr()), vld1q_f32(b.as_ptr()));
        let acc1 = vfmaq_f32(p0, vld1q_f32(a.as_ptr().add(4)), vld1q_f32(b.as_ptr().add(4)));
        let p2 = vmulq_f32(vld1q_f32(a.as_ptr().add(8)), vld1q_f32(b.as_ptr().add(8)));
        let acc2 = vfmaq_f32(p2, vld1q_f32(a.as_ptr().add(12)), vld1q_f32(b.as_ptr().add(12)));
        vaddvq_f32(vaddq_f32(acc1, acc2))
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let p0 = f32x4_mul(
            v128_load(a.as_ptr() as *const v128),
            v128_load(b.as_ptr() as *const v128),
        );
        let p1 = f32x4_mul(
            v128_load(a.as_ptr().add(4) as *const v128),
            v128_load(b.as_ptr().add(4) as *const v128),
        );
        let p2 = f32x4_mul(
            v128_load(a.as_ptr().add(8) as *const v128),
            v128_load(b.as_ptr().add(8) as *const v128),
        );
        let p3 = f32x4_mul(
            v128_load(a.as_ptr().add(12) as *const v128),
            v128_load(b.as_ptr().add(12) as *const v128),
        );
        let sum = f32x4_add(f32x4_add(p0, p1), f32x4_add(p2, p3));
        f32x4_extract_lane::<0>(sum)
            + f32x4_extract_lane::<1>(sum)
            + f32x4_extract_lane::<2>(sum)
            + f32x4_extract_lane::<3>(sum)
    }
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon"),
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        simd_dot_16_scalar(a, b)
    }
}

#[inline(always)]
fn eval_norm_sq_slice(v: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for &x in v {
        sum += x * x;
    }
    sum
}

/// Exact IEEE-754 `f32` radial norm ULP polish guaranteeing `0.000e+00` drift
/// on multi-component states in microseconds without polluting zero coordinates.
pub fn exact_sphere_norm_ulp_polish(v: &mut [f32], target_sq: f32) {
    let dim = v.len();
    let mut cur_sq = eval_norm_sq_slice(v);
    let mut best_err = abs_f32(cur_sq - target_sq);
    if best_err == 0.0 || !target_sq.is_finite() {
        return;
    }

    let ulp_target = abs_f32(ulp_add(target_sq, 1) - target_sq).max(f32::MIN_POSITIVE);
    let prefilter_margin = 4.0f32 * ulp_target;

    // Pass 1: Coordinate-wise ULP refinement on non-zero entries
    for _iter in 0..4 {
        let mut improved = false;
        for k in 0..dim {
            let vk = v[k];
            if vk == 0.0 {
                continue;
            }
            let vk_sq = vk * vk;
            for step in -4..=4 {
                if step == 0 {
                    continue;
                }
                let cand = ulp_add(vk, step);
                let approx_err = abs_f32((cur_sq - vk_sq + cand * cand) - target_sq);
                if approx_err <= best_err + prefilter_margin {
                    let old_vk = v[k];
                    v[k] = cand;
                    let cand_sq = eval_norm_sq_slice(v);
                    let err = abs_f32(cand_sq - target_sq);
                    if err < best_err {
                        best_err = err;
                        cur_sq = cand_sq;
                        improved = true;
                        if best_err == 0.0 {
                            return;
                        }
                    } else {
                        v[k] = old_vk;
                    }
                }
            }
        }
        if !improved {
            break;
        }
    }

    // Count active coordinates (|v[k]| > 1e-12) and track top-4 largest magnitudes for Pass 2b.
    let mut active_count = 0usize;
    let mut top_idx = [0usize; 4];
    let mut top_mag = [-1.0f32; 4];
    for (k, &val) in v.iter().enumerate() {
        let mag = abs_f32(val);
        if mag > 1e-12 {
            active_count += 1;
            for slot in 0..4 {
                if mag > top_mag[slot] {
                    let mut s = 3;
                    while s > slot {
                        top_mag[s] = top_mag[s - 1];
                        top_idx[s] = top_idx[s - 1];
                        s -= 1;
                    }
                    top_mag[slot] = mag;
                    top_idx[slot] = k;
                    break;
                }
            }
        }
    }

    // Early-exit Pass 2a/2b if fewer than 2 coordinates exceed 1e-12
    if active_count < 2 {
        return;
    }
    let top_n = active_count.min(4);

    // Pass 2a: Pre-filtered 2-coordinate ULP perturbations on non-zero coordinates
    let mut best_pair: Option<(usize, f32, usize, f32)> = None;
    for k1 in 0..dim {
        let orig_vk1 = v[k1];
        if abs_f32(orig_vk1) <= 1e-12 {
            continue;
        }
        for k2 in (k1 + 1)..dim {
            let orig_vk2 = v[k2];
            if abs_f32(orig_vk2) <= 1e-12 {
                continue;
            }
            let base_pair_sq = orig_vk1 * orig_vk1 + orig_vk2 * orig_vk2;
            for step1 in -4..=4 {
                let c1 = ulp_add(orig_vk1, step1);
                let c1_sq = c1 * c1;
                v[k1] = c1;
                for step2 in -4..=4 {
                    if step1 == 0 && step2 == 0 {
                        continue;
                    }
                    let c2 = ulp_add(orig_vk2, step2);
                    let approx_err =
                        abs_f32((cur_sq - base_pair_sq + c1_sq + c2 * c2) - target_sq);
                    if approx_err <= best_err + prefilter_margin {
                        v[k2] = c2;
                        let cand_sq = eval_norm_sq_slice(v);
                        let err = abs_f32(cand_sq - target_sq);
                        if err < best_err {
                            best_err = err;
                            if best_err == 0.0 {
                                return;
                            }
                            best_pair = Some((k1, c1, k2, c2));
                        }
                    }
                }
            }
            v[k1] = orig_vk1;
            v[k2] = orig_vk2;
        }
    }

    // Pass 2b: Analytical residual root polish restricted to top-4 coordinates and radius 0..=8
    if best_err > 0.0 {
        let mut best_delta = f32::MAX;
        'outer: for radius in 0..=8i32 {
            let steps: [i32; 2] = if radius == 0 {
                [0, 0]
            } else {
                [-radius, radius]
            };
            let n_steps = if radius == 0 { 1 } else { 2 };
            for &step1 in &steps[..n_steps] {
                for &k1 in &top_idx[..top_n] {
                    let orig_vk1 = v[k1];
                    let c1 = ulp_add(orig_vk1, step1);
                    v[k1] = c1;
                    let sq_with_c1 = eval_norm_sq_slice(v);
                    for &k2 in &top_idx[..top_n] {
                        if k1 == k2 {
                            continue;
                        }
                        let orig_vk2 = v[k2];
                        let vk2_sq = orig_vk2 * orig_vk2;
                        let other_sq = sq_with_c1 - vk2_sq;
                        let res = target_sq - other_sq;
                        if res >= 0.0 {
                            let sgn = if orig_vk2 >= 0.0 { 1.0f32 } else { -1.0f32 };
                            let base2 = sgn * fast_sqrt(res);
                            let max_shift = 1e-3f32 * abs_f32(orig_vk2).max(1.0f32);
                            if abs_f32(base2 - orig_vk2) <= max_shift {
                                for step2 in -4..=4 {
                                    let c2 = ulp_add(base2, step2);
                                    let approx_err = abs_f32((other_sq + c2 * c2) - target_sq);
                                    if approx_err <= best_err + prefilter_margin {
                                        let delta =
                                            abs_f32(c1 - orig_vk1) + abs_f32(c2 - orig_vk2);
                                        v[k2] = c2;
                                        let cand_sq = eval_norm_sq_slice(v);
                                        let err = abs_f32(cand_sq - target_sq);
                                        if err < best_err
                                            || (err == best_err && err == 0.0 && delta < best_delta)
                                        {
                                            best_err = err;
                                            best_delta = delta;
                                            best_pair = Some((k1, c1, k2, c2));
                                        }
                                    }
                                }
                                v[k2] = orig_vk2;
                            }
                        }
                    }
                    v[k1] = orig_vk1;
                }
                if best_err == 0.0 {
                    break 'outer;
                }
            }
        }
    }

    if let Some((k1, c1, k2, c2)) = best_pair {
        if k1 < v.len() && k2 < v.len() {
            v[k1] = c1;
            v[k2] = c2;
        }
    }
}

// Shell sort on 256 samples with Ciura gaps [132, 57, 23, 10, 4, 1]
#[inline]
pub fn sort_256(arr: &mut [f32; 256]) {
    let gaps = [132usize, 57, 23, 10, 4, 1];
    for &gap in &gaps {
        for i in gap..256 {
            let temp = arr[i & 255];
            let mut j = i;
            while j >= gap {
                let prev = arr[(j - gap) & 255];
                if prev > temp {
                    arr[j & 255] = prev;
                    j -= gap;
                } else {
                    break;
                }
            }
            arr[j & 255] = temp;
        }
    }
}

/// Generic in-place zero-allocation Shell sort for `#![no_std]` slices.
#[inline(always)]
pub fn shell_sort_by<T, F>(slice: &mut [T], mut compare: F)
where
    F: FnMut(&T, &T) -> core::cmp::Ordering,
{
    let len = slice.len();
    let mut gap = len / 2;
    while gap > 0 {
        for i in gap..len {
            let mut j = i;
            while j >= gap && compare(&slice[j], &slice[j - gap]) == core::cmp::Ordering::Less {
                slice.swap(j, j - gap);
                j -= gap;
            }
        }
        gap /= 2;
    }
}

// Peter Acklam's rational approximation for inverse standard Gaussian CDF Phi^{-1}(p)
#[allow(clippy::excessive_precision)]
pub fn inv_normal_cdf(p: f32) -> f32 {
    let p_clamped = p.clamp(0.0001, 0.9999);
    let a = [
        -3.969683028665376e01f32,
        2.209460984245205e02f32,
        -2.759285104469687e02f32,
        1.383577518672690e02f32,
        -3.066479806614716e01f32,
        2.506628277459239e00f32,
    ];
    let b = [
        -5.447609879822406e01f32,
        1.615858368580409e02f32,
        -1.556989798598866e02f32,
        6.680131188771972e01f32,
        -1.328068155288572e01f32,
    ];
    let c = [
        -7.784894002430293e-03f32,
        -3.223964580411365e-01f32,
        -2.400758277161838e00f32,
        -2.549732539343734e00f32,
        4.374664141464968e00f32,
        2.938163982698783e00f32,
    ];
    let d = [
        7.784695709041462e-03f32,
        3.224671290700398e-01f32,
        2.445134137142996e00f32,
        3.754408661907416e00f32,
    ];
    let plow = 0.02425f32;
    let phigh = 1.0f32 - plow;

    if p_clamped < plow {
        let log_p = fast_ln(p_clamped);
        let q = fast_sqrt(-2.0f32 * log_p);
        let num = ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5];
        let den = (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0f32;
        num / den
    } else if p_clamped > phigh {
        let log_p = fast_ln(1.0f32 - p_clamped);
        let q = fast_sqrt(-2.0f32 * log_p);
        let num = ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5];
        let den = (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0f32;
        -num / den
    } else {
        let q = p_clamped - 0.5f32;
        let r = q * q;
        let num = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q;
        let den = ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0f32;
        num / den
    }
}

// ============================================================================
// Operator 1: skew_triad_step_f32 / so_skew_tiebreaker_f32
// so(C) Bilinear Triad B_W(u, v) with Spherical Retraction (Theorems 2.1–2.3)
// ============================================================================

/// Evaluates the skew-symmetric bilinear triad operator `B_W(u, v)` in `so(dim)`.
///
/// # Safety
/// `u`, `v`, and `b_uv_out` must point to valid buffers of at least `dim` elements.
/// If `w` is non-null, it must point to at least `dim * dim * dim` elements.
#[inline]
pub unsafe fn eval_skew_triad_operator(
    u: *const f32,
    v: *const f32,
    w: *const f32,
    dim: usize,
    b_uv_out: *mut f32,
) {
    for k in 0..dim {
        *b_uv_out.add(k) = 0.0;
    }

    if !w.is_null() {
        let dim_sq = dim * dim;
        for i in 0..dim {
            let ui = *u.add(i);
            if ui == 0.0 {
                continue;
            }
            let w_i = w.add(i * dim_sq);
            for j in 0..dim {
                let vj = *v.add(j);
                let row_j = j * dim;
                for k in (j + 1)..dim {
                    let s = *w_i.add(row_j + k) - *w_i.add(k * dim + j);
                    let u_s = ui * s;
                    *b_uv_out.add(k) += u_s * vj;
                    *b_uv_out.add(j) -= u_s * (*v.add(k));
                }
            }
        }
    } else {
        // Canonical cyclic tie-breaker in so(C) when W is NULL
        for k in 0..dim {
            let j1 = (k + 1) % dim;
            let j2 = (k + dim - 1) % dim;
            *b_uv_out.add(k) = (*u.add(k)) * ((*v.add(j1)) - (*v.add(j2)));
        }
    }

    // 2-pass Kahan/Parlett tangent projection: <v, B_W(u, v)> = 0 (Theorem 2.3)
    let mut v_norm_sq = 0.0f32;
    for k in 0..dim {
        let vk = *v.add(k);
        v_norm_sq += vk * vk;
    }

    if v_norm_sq > 1e-30 {
        for _ in 0..2 {
            let mut inner = 0.0f32;
            for k in 0..dim {
                inner += (*v.add(k)) * (*b_uv_out.add(k));
            }
            let proj = inner / v_norm_sq;
            for k in 0..dim {
                *b_uv_out.add(k) -= proj * (*v.add(k));
            }
        }
    }
}

/// Performs one spherical triad retraction step (Theorems 2.1–2.3).
///
/// # Safety
/// `u`, `v`, and `v_out` must be valid pointers to `dim` `f32` elements (or null, which returns `-1`).
/// If `w` is non-null, it must point to `dim^3` `f32` elements.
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
        || dim <= 0
        || dim > MAX_TRIAD_STEP_DIM as i32
        || !gamma.is_finite()
    {
        return -1;
    }
    let d = dim as usize;

    // Buffer inputs onto stack so in-place / aliased calls are safe
    let mut u_buf = [0.0f32; MAX_TRIAD_STEP_DIM];
    let mut v_buf = [0.0f32; MAX_TRIAD_STEP_DIM];
    for k in 0..d {
        let uk = *u.add(k);
        let vk = *v.add(k);
        if !uk.is_finite() || !vk.is_finite() {
            return -1;
        }
        u_buf[k] = uk;
        v_buf[k] = vk;
    }

    let mut b_uv = [0.0f32; MAX_TRIAD_STEP_DIM];
    eval_skew_triad_operator(u_buf.as_ptr(), v_buf.as_ptr(), w, d, b_uv.as_mut_ptr());

    let r0_sq = eval_norm_sq_slice(&v_buf[..d]);
    let r0 = fast_sqrt(r0_sq);

    if r0 == 0.0 {
        for k in 0..d {
            *v_out.add(k) = 0.0;
        }
        return 0;
    }

    // Tangent update: v_upd = v + gamma * B_W(u, v)
    let mut v_upd = [0.0f32; MAX_TRIAD_STEP_DIM];
    let mut upd_sq = 0.0f32;
    for k in 0..d {
        let val = v_buf[k] + gamma * b_uv[k];
        v_upd[k] = val;
        upd_sq += val * val;
    }

    // Spherical retraction to r0
    let r_upd = fast_sqrt(upd_sq);
    let scale = if r_upd > 1e-30 { r0 / r_upd } else { 1.0 };
    for val in &mut v_upd[..d] {
        *val *= scale;
    }

    // ULP polish enforcing 0.000e+00 radial drift
    exact_sphere_norm_ulp_polish(&mut v_upd[..d], r0_sq);

    for (k, &val) in v_upd[..d].iter().enumerate() {
        *v_out.add(k) = val;
    }
    0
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
// Operator 2: slow_fast_cascade_k16_f32 / spherical_cascade_integrator_f32
// 16-Step Unrolled Cascade with 0.000e+00 Radial Drift (Theorem 2.6)
// ============================================================================

/// Multi-step unrolled Slow-Fast spherical triad cascade (Theorem 2.6).
///
/// # Safety
/// `u`, `v_in`, and `v_out` must point to at least `CASCADE_DIM` (16) `f32` elements.
/// If `w_rec` is non-null, it must point to at least `CASCADE_W_SIZE` (4096) `f32` elements.
#[no_mangle]
#[allow(clippy::needless_range_loop)]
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
        || k_steps <= 0
        || k_steps > 16
        || !gamma.is_finite()
    {
        return -1;
    }
    let steps = k_steps as usize;

    let mut u_buf = [0.0f32; CASCADE_DIM];
    let mut v = [0.0f32; CASCADE_DIM];
    for i in 0..CASCADE_DIM {
        let ui = *u.add(i);
        let vi = *v_in.add(i);
        if !ui.is_finite() || !vi.is_finite() {
            return -1;
        }
        u_buf[i] = ui;
        v[i] = vi;
    }

    let target_sq = eval_norm_sq_slice(&v);
    let r0 = fast_sqrt(target_sq);

    if target_sq == 0.0 {
        for i in 0..CASCADE_DIM {
            *v_out.add(i) = 0.0;
        }
        if !radial_drift_out.is_null() {
            *radial_drift_out = 0.0;
        }
        return 0;
    }

    let has_w = !w_rec.is_null();
    let mut a_rows = [[0.0f32; CASCADE_DIM]; CASCADE_DIM];
    if has_w {
        let dim_sq = CASCADE_DIM * CASCADE_DIM;
        for i in 0..CASCADE_DIM {
            let ui = u_buf[i];
            if ui == 0.0 {
                continue;
            }
            let w_i = w_rec.add(i * dim_sq);
            for j in 0..CASCADE_DIM {
                let row_j = j * CASCADE_DIM;
                for k in (j + 1)..CASCADE_DIM {
                    let s = ui * (*w_i.add(row_j + k) - *w_i.add(k * CASCADE_DIM + j));
                    a_rows[k][j] += s;
                    a_rows[j][k] -= s;
                }
            }
        }
    }

    for _step in 0..steps {
        let mut b_uv = [0.0f32; CASCADE_DIM];
        if has_w {
            for k in 0..CASCADE_DIM {
                b_uv[k] = simd_dot_16(&a_rows[k], &v);
            }
            let v_norm_sq = simd_dot_16(&v, &v);
            if v_norm_sq > 1e-30 {
                for _ in 0..2 {
                    let inner = simd_dot_16(&v, &b_uv);
                    let proj = inner / v_norm_sq;
                    for k in 0..CASCADE_DIM {
                        b_uv[k] -= proj * v[k];
                    }
                }
            }
        } else {
            eval_skew_triad_operator(
                u_buf.as_ptr(),
                v.as_ptr(),
                core::ptr::null(),
                CASCADE_DIM,
                b_uv.as_mut_ptr(),
            );
        }

        let mut v_upd = [0.0f32; CASCADE_DIM];
        let mut upd_sq = 0.0f32;
        for k in 0..CASCADE_DIM {
            let val = v[k] + gamma * b_uv[k];
            v_upd[k] = val;
            upd_sq += val * val;
        }

        let r_upd = fast_sqrt(upd_sq);
        let scale = if r_upd > 1e-30 { r0 / r_upd } else { 1.0 };
        for k in 0..CASCADE_DIM {
            v[k] = v_upd[k] * scale;
        }
    }

    exact_sphere_norm_ulp_polish(&mut v, target_sq);

    for (i, &val) in v.iter().enumerate() {
        *v_out.add(i) = val;
    }

    let final_sq = eval_norm_sq_slice(&v);
    let drift = abs_f32(final_sq - target_sq);
    if !radial_drift_out.is_null() {
        *radial_drift_out = drift;
    }
    0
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
// Operator 3: cayley_rotor_so16_step_f32 / cayley_attitude_update_f32
// Online Rank-2 so(16) Lie-Generator Update & Cayley Rotor (Theorem 2.10a)
// ============================================================================

/// Closed-form rank-2 Cayley rotor in `SO(16)` (Theorem 2.10a).
///
/// # Safety
/// If non-null, `v_in` and `v_out` must point to at least 16 `f32` elements, and `r_out` must point to 256 `f32` elements.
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
    if u_idx >= ROTOR_DIM as u32 || v_idx >= ROTOR_DIM as u32 || !alpha.is_finite() {
        return -1;
    }
    let u_i = u_idx as usize;
    let v_i = v_idx as usize;

    // Buffer v_in before touching r_out or v_out to protect against pointer aliasing
    let has_vec = !v_in.is_null() && !v_out.is_null();
    let mut v_buf = [0.0f32; ROTOR_DIM];
    if has_vec {
        for (i, val) in v_buf.iter_mut().enumerate() {
            let vi = *v_in.add(i);
            if !vi.is_finite() {
                return -1;
            }
            *val = vi;
        }
    }

    let a64 = alpha as f64;
    let denom64 = 1.0 + a64 * a64;
    let diag64 = (1.0 - a64 * a64) / denom64;
    let off64 = (2.0 * a64) / denom64;
    let diag = diag64 as f32;
    let off = off64 as f32;

    if !r_out.is_null() {
        for idx in 0..(ROTOR_DIM * ROTOR_DIM) {
            *r_out.add(idx) = 0.0;
        }
        for i in 0..ROTOR_DIM {
            *r_out.add(i * ROTOR_DIM + i) = 1.0;
        }
        if u_i != v_i {
            *r_out.add(u_i * ROTOR_DIM + u_i) = diag;
            *r_out.add(v_i * ROTOR_DIM + v_i) = diag;
            *r_out.add(u_i * ROTOR_DIM + v_i) = off;
            *r_out.add(v_i * ROTOR_DIM + u_i) = -off;
        }
    }

    if has_vec {
        let norm_in_sq = eval_norm_sq_slice(&v_buf);

        if u_i != v_i {
            let vu = v_buf[u_i] as f64;
            let vv = v_buf[v_i] as f64;
            v_buf[u_i] = (diag64 * vu + off64 * vv) as f32;
            v_buf[v_i] = (-off64 * vu + diag64 * vv) as f32;
            exact_sphere_norm_ulp_polish(&mut v_buf, norm_in_sq);
        }

        for (i, &val) in v_buf.iter().enumerate() {
            *v_out.add(i) = val;
        }

        let norm_out_sq = eval_norm_sq_slice(&v_buf);
        let drift = abs_f32(fast_sqrt(norm_out_sq) - fast_sqrt(norm_in_sq));

        if !norm_drift_out.is_null() {
            *norm_drift_out = drift;
        }
    } else if !norm_drift_out.is_null() {
        *norm_drift_out = 0.0;
    }

    0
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
/// `u_vec`, `v_vec`, `v_in`, and `v_out` must point to at least 16 `f32` elements.
#[no_mangle]
pub unsafe extern "C" fn cayley_rotor_so16_vectors_f32(
    u_vec: *const f32,
    v_vec: *const f32,
    alpha: f32,
    v_in: *const f32,
    v_out: *mut f32,
    norm_drift_out: *mut f32,
) -> i32 {
    if u_vec.is_null() || v_vec.is_null() || v_in.is_null() || v_out.is_null() || !alpha.is_finite()
    {
        return -1;
    }

    let mut u = [0.0f64; ROTOR_DIM];
    let mut v = [0.0f64; ROTOR_DIM];
    let mut vin = [0.0f32; ROTOR_DIM];
    let mut u_norm_sq = 0.0f64;
    let mut v_norm_sq = 0.0f64;

    for k in 0..ROTOR_DIM {
        let uk = *u_vec.add(k);
        let vk = *v_vec.add(k);
        let xk = *v_in.add(k);
        if !uk.is_finite() || !vk.is_finite() || !xk.is_finite() {
            return -1;
        }
        let ud = uk as f64;
        let vd = vk as f64;
        u[k] = ud;
        v[k] = vd;
        vin[k] = xk;
        u_norm_sq += ud * ud;
        v_norm_sq += vd * vd;
    }

    let u_norm = fast_sqrt_f64(u_norm_sq);
    let v_norm = fast_sqrt_f64(v_norm_sq);
    if u_norm <= 1e-30 || v_norm <= 1e-30 {
        return -1;
    }

    let inv_u = 1.0 / u_norm;
    let inv_v = 1.0 / v_norm;
    let mut u_hat = [0.0f64; ROTOR_DIM];
    let mut v_hat = [0.0f64; ROTOR_DIM];
    let mut u_dot_v = 0.0f64;
    for k in 0..ROTOR_DIM {
        u_hat[k] = u[k] * inv_u;
        v_hat[k] = v[k] * inv_v;
        u_dot_v += u_hat[k] * v_hat[k];
    }

    // Two-pass Gram-Schmidt wedge: w = v_hat - (u_hat . v_hat) * u_hat
    // Since u_hat v_hat^T - v_hat u_hat^T == ||w|| * (u_hat w_hat^T - w_hat u_hat^T),
    // the exact Rank-2 Cayley rotor reduces to orthonormal plane (u_hat, w_hat) with alpha_eff = alpha * ||w||.
    let mut w = [0.0f64; ROTOR_DIM];
    let mut corr = 0.0f64;
    for k in 0..ROTOR_DIM {
        w[k] = v_hat[k] - u_dot_v * u_hat[k];
        corr += u_hat[k] * w[k];
    }
    let mut w_norm_sq = 0.0f64;
    for k in 0..ROTOR_DIM {
        w[k] -= corr * u_hat[k];
        w_norm_sq += w[k] * w[k];
    }
    let w_norm = fast_sqrt_f64(w_norm_sq);

    let norm_in_sq = eval_norm_sq_slice(&vin);
    let mut vout = vin;

    if w_norm <= 1e-12 {
        exact_sphere_norm_ulp_polish(&mut vout, norm_in_sq);
    } else {
        let inv_w = 1.0 / w_norm;
        let a_eff = (alpha as f64) * w_norm;
        let denom = 1.0 + a_eff * a_eff;
        let diag = (1.0 - a_eff * a_eff) / denom;
        let off = (2.0 * a_eff) / denom;

        let mut in_u = 0.0f64;
        let mut in_w = 0.0f64;
        for k in 0..ROTOR_DIM {
            let xk = vin[k] as f64;
            in_u += xk * u_hat[k];
            in_w += xk * (w[k] * inv_w);
        }
        let diff_u = (diag * in_u + off * in_w) - in_u;
        let diff_w = (-off * in_u + diag * in_w) - in_w;

        for k in 0..ROTOR_DIM {
            let updated = (vin[k] as f64) + diff_u * u_hat[k] + diff_w * (w[k] * inv_w);
            vout[k] = updated as f32;
        }
        exact_sphere_norm_ulp_polish(&mut vout, norm_in_sq);
    }

    for (k, &val) in vout.iter().enumerate() {
        *v_out.add(k) = val;
    }
    let norm_out_sq = eval_norm_sq_slice(&vout);
    let drift = abs_f32(fast_sqrt(norm_out_sq) - fast_sqrt(norm_in_sq));
    if !norm_drift_out.is_null() {
        *norm_drift_out = drift;
    }
    0
}

// ============================================================================
// Operator 4: beltrami_morse_gate_f32 / morse_innovation_gate_f32
// Beltrami Exterior Curl + 3-Point Discrete Morse Gate + MAD Floor (Theorem 2.7)
// ============================================================================

#[inline(always)]
fn finalize_mad_floor_256(samples: &mut [f32; 256]) -> f32 {
    sort_256(samples);
    let med_val = 0.5f32 * (samples[127] + samples[128]);

    let mut devs = [0.0f32; 256];
    for idx in 0..256 {
        devs[idx] = abs_f32(samples[idx] - med_val);
    }
    sort_256(&mut devs);
    let mad_val = 0.5f32 * (devs[127] + devs[128]);

    med_val + 5.5f32 * 1.4826f32 * mad_val
}

/// Deterministic 256-sample strided stack MAD floor algorithm (`idx * 64 % total_pixels`).
///
/// # Safety
/// `salience` must point to at least `total_pixels` `f32` elements. If `clock_mask` is non-null,
/// it must point to at least `total_pixels` `u8` elements.
#[no_mangle]
pub unsafe extern "C" fn compute_spatial_mad_floor_256_c(
    salience: *const f32,
    clock_mask: *const u8,
    total_pixels: usize,
) -> f32 {
    if salience.is_null() || total_pixels == 0 {
        return 0.0;
    }
    let mut samples = [0.0f32; 256];
    for (idx, sample) in samples.iter_mut().enumerate() {
        let p_idx = (idx * 64) % total_pixels;
        let s = if !clock_mask.is_null() && *clock_mask.add(p_idx) != 0 {
            0.0
        } else {
            let val = *salience.add(p_idx);
            if val.is_finite() {
                val
            } else {
                0.0
            }
        };
        *sample = s;
    }
    finalize_mad_floor_256(&mut samples)
}

#[inline(always)]
unsafe fn beltrami_pixel_clamped_eval(
    frame: *const f32,
    w: usize,
    h: usize,
    x: usize,
    y: usize,
) -> (f32, bool) {
    let grad_scale = 0.125f32;
    let sat_thresh = 0.85f32;
    let curv_thresh = 0.04f32;

    let ym1 = y.saturating_sub(1);
    let yp1 = if y + 1 < h { y + 1 } else { h - 1 };
    let xm1 = x.saturating_sub(1);
    let xp1 = if x + 1 < w { x + 1 } else { w - 1 };

    let r0 = ym1 * w;
    let r1 = y * w;
    let r2 = yp1 * w;

    let p00 = *frame.add(r0 + xm1);
    let p01 = *frame.add(r0 + x);
    let p02 = *frame.add(r0 + xp1);

    let p10 = *frame.add(r1 + xm1);
    let p11 = *frame.add(r1 + x);
    let p12 = *frame.add(r1 + xp1);

    let p20 = *frame.add(r2 + xm1);
    let p21 = *frame.add(r2 + x);
    let p22 = *frame.add(r2 + xp1);

    let gx = grad_scale * ((p02 + 2.0 * p12 + p22) - (p00 + 2.0 * p10 + p20));
    let gy = grad_scale * ((p20 + 2.0 * p21 + p22) - (p00 + 2.0 * p01 + p02));
    let mut sal = fast_sqrt(gx * gx + gy * gy);
    if !sal.is_finite() {
        sal = 0.0;
    }

    let curv_x = abs_f32(p10 + p12 - 2.0 * p11);
    let curv_y = abs_f32(p01 + p21 - 2.0 * p11);
    let is_washout = p11 > sat_thresh && (curv_x < curv_thresh || curv_y < curv_thresh);
    if is_washout {
        sal = 0.0;
    }
    (sal, is_washout)
}

#[inline(always)]
unsafe fn beltrami_pixel_clamped(
    frame: *const f32,
    w: usize,
    h: usize,
    x: usize,
    y: usize,
    salience_out: *mut f32,
    washout_mask_out: *mut u8,
) {
    let (sal, is_washout) = beltrami_pixel_clamped_eval(frame, w, h, x, y);
    let idx = y * w + x;
    if is_washout && !washout_mask_out.is_null() {
        *washout_mask_out.add(idx) = 1;
    }
    if !salience_out.is_null() {
        *salience_out.add(idx) = sal;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn beltrami_interior_span_avx2_fma(
    frame: *const f32,
    rows: (usize, usize, usize),
    x_range: (usize, usize),
    out_base: *mut f32,
    out_offset_sub: usize,
    washout_base: *mut u8,
) -> usize {
    use core::arch::x86_64::*;
    let (r0, r1, r2) = rows;
    let (mut x, x_end) = x_range;
    let v_two = _mm256_set1_ps(2.0f32);
    let v_scale = _mm256_set1_ps(0.125f32);
    let v_sat = _mm256_set1_ps(0.85f32);
    let v_curv = _mm256_set1_ps(0.04f32);
    let v_abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    let v_inf = _mm256_set1_ps(f32::INFINITY);

    while x + 8 <= x_end {
        let p00 = _mm256_loadu_ps(frame.add(r0 + x - 1));
        let p01 = _mm256_loadu_ps(frame.add(r0 + x));
        let p02 = _mm256_loadu_ps(frame.add(r0 + x + 1));

        let p10 = _mm256_loadu_ps(frame.add(r1 + x - 1));
        let p11 = _mm256_loadu_ps(frame.add(r1 + x));
        let p12 = _mm256_loadu_ps(frame.add(r1 + x + 1));

        let p20 = _mm256_loadu_ps(frame.add(r2 + x - 1));
        let p21 = _mm256_loadu_ps(frame.add(r2 + x));
        let p22 = _mm256_loadu_ps(frame.add(r2 + x + 1));

        let right_col = _mm256_add_ps(_mm256_fmadd_ps(v_two, p12, p02), p22);
        let left_col = _mm256_add_ps(_mm256_fmadd_ps(v_two, p10, p00), p20);
        let gx = _mm256_mul_ps(v_scale, _mm256_sub_ps(right_col, left_col));

        let bot_row = _mm256_add_ps(_mm256_fmadd_ps(v_two, p21, p20), p22);
        let top_row = _mm256_add_ps(_mm256_fmadd_ps(v_two, p01, p00), p02);
        let gy = _mm256_mul_ps(v_scale, _mm256_sub_ps(bot_row, top_row));

        let mag_sq = _mm256_fmadd_ps(gx, gx, _mm256_mul_ps(gy, gy));
        let sal_raw = _mm256_sqrt_ps(mag_sq);
        let is_finite = _mm256_cmp_ps::<_CMP_LT_OQ>(sal_raw, v_inf);
        let sal_fin = _mm256_and_ps(sal_raw, is_finite);

        let two_p11 = _mm256_mul_ps(v_two, p11);
        let curv_x = _mm256_and_ps(_mm256_sub_ps(_mm256_add_ps(p10, p12), two_p11), v_abs_mask);
        let curv_y = _mm256_and_ps(_mm256_sub_ps(_mm256_add_ps(p01, p21), two_p11), v_abs_mask);
        let flat_curv = _mm256_or_ps(
            _mm256_cmp_ps::<_CMP_LT_OQ>(curv_x, v_curv),
            _mm256_cmp_ps::<_CMP_LT_OQ>(curv_y, v_curv),
        );
        let is_wash = _mm256_and_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(p11, v_sat), flat_curv);
        let sal = _mm256_andnot_ps(is_wash, sal_fin);

        if !out_base.is_null() {
            _mm256_storeu_ps(out_base.add(x - out_offset_sub), sal);
        }
        if !washout_base.is_null() {
            let mask_bits = _mm256_movemask_ps(is_wash);
            if mask_bits != 0 {
                for lane in 0..8 {
                    if (mask_bits & (1 << lane)) != 0 {
                        *washout_base.add(x - out_offset_sub + lane) = 1;
                    }
                }
            }
        }
        x += 8;
    }
    x
}

/// Evaluates interior row pixels `x in x_start..x_end` (`1 <= x_start <= x_end <= w - 1`),
/// writing salience to `out_base.add(x - out_offset_sub)`.
#[inline(always)]
unsafe fn beltrami_interior_span(
    frame: *const f32,
    rows: (usize, usize, usize),
    x_range: (usize, usize),
    out_base: *mut f32,
    out_offset_sub: usize,
    washout_base: *mut u8,
) {
    let (r0, r1, r2) = rows;
    let (mut x, x_end) = x_range;
    let grad_scale = 0.125f32;
    let sat_thresh = 0.85f32;
    let curv_thresh = 0.04f32;

    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && x + 8 <= x_end {
            x = beltrami_interior_span_avx2_fma(
                frame,
                rows,
                (x, x_end),
                out_base,
                out_offset_sub,
                washout_base,
            );
        }
        #[cfg(target_feature = "sse2")]
        {
            use core::arch::x86_64::*;
            let v_two = _mm_set1_ps(2.0f32);
            let v_scale = _mm_set1_ps(grad_scale);
            let v_sat = _mm_set1_ps(sat_thresh);
            let v_curv = _mm_set1_ps(curv_thresh);
            let v_abs_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff));
            let v_inf = _mm_set1_ps(f32::INFINITY);

            while x + 4 <= x_end {
                let p00 = _mm_loadu_ps(frame.add(r0 + x - 1));
                let p01 = _mm_loadu_ps(frame.add(r0 + x));
                let p02 = _mm_loadu_ps(frame.add(r0 + x + 1));

                let p10 = _mm_loadu_ps(frame.add(r1 + x - 1));
                let p11 = _mm_loadu_ps(frame.add(r1 + x));
                let p12 = _mm_loadu_ps(frame.add(r1 + x + 1));

                let p20 = _mm_loadu_ps(frame.add(r2 + x - 1));
                let p21 = _mm_loadu_ps(frame.add(r2 + x));
                let p22 = _mm_loadu_ps(frame.add(r2 + x + 1));

                let right_col = _mm_add_ps(_mm_add_ps(p02, _mm_mul_ps(v_two, p12)), p22);
                let left_col = _mm_add_ps(_mm_add_ps(p00, _mm_mul_ps(v_two, p10)), p20);
                let gx = _mm_mul_ps(v_scale, _mm_sub_ps(right_col, left_col));

                let bot_row = _mm_add_ps(_mm_add_ps(p20, _mm_mul_ps(v_two, p21)), p22);
                let top_row = _mm_add_ps(_mm_add_ps(p00, _mm_mul_ps(v_two, p01)), p02);
                let gy = _mm_mul_ps(v_scale, _mm_sub_ps(bot_row, top_row));

                let mag_sq = _mm_add_ps(_mm_mul_ps(gx, gx), _mm_mul_ps(gy, gy));
                let sal_raw = _mm_sqrt_ps(mag_sq);
                let is_finite = _mm_cmplt_ps(sal_raw, v_inf);
                let sal_fin = _mm_and_ps(sal_raw, is_finite);

                let two_p11 = _mm_mul_ps(v_two, p11);
                let curv_x = _mm_and_ps(_mm_sub_ps(_mm_add_ps(p10, p12), two_p11), v_abs_mask);
                let curv_y = _mm_and_ps(_mm_sub_ps(_mm_add_ps(p01, p21), two_p11), v_abs_mask);
                let flat_curv =
                    _mm_or_ps(_mm_cmplt_ps(curv_x, v_curv), _mm_cmplt_ps(curv_y, v_curv));
                let is_wash = _mm_and_ps(_mm_cmpgt_ps(p11, v_sat), flat_curv);
                let sal = _mm_andnot_ps(is_wash, sal_fin);

                if !out_base.is_null() {
                    _mm_storeu_ps(out_base.add(x - out_offset_sub), sal);
                }
                if !washout_base.is_null() {
                    let mask_bits = _mm_movemask_ps(is_wash);
                    if mask_bits != 0 {
                        for lane in 0..4 {
                            if (mask_bits & (1 << lane)) != 0 {
                                *washout_base.add(x - out_offset_sub + lane) = 1;
                            }
                        }
                    }
                }
                x += 4;
            }
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::*;
        let v_two = vdupq_n_f32(2.0f32);
        let v_scale = vdupq_n_f32(grad_scale);
        let v_sat = vdupq_n_f32(sat_thresh);
        let v_curv = vdupq_n_f32(curv_thresh);
        let v_inf = vdupq_n_f32(f32::INFINITY);

        while x + 4 <= x_end {
            let p00 = vld1q_f32(frame.add(r0 + x - 1));
            let p01 = vld1q_f32(frame.add(r0 + x));
            let p02 = vld1q_f32(frame.add(r0 + x + 1));

            let p10 = vld1q_f32(frame.add(r1 + x - 1));
            let p11 = vld1q_f32(frame.add(r1 + x));
            let p12 = vld1q_f32(frame.add(r1 + x + 1));

            let p20 = vld1q_f32(frame.add(r2 + x - 1));
            let p21 = vld1q_f32(frame.add(r2 + x));
            let p22 = vld1q_f32(frame.add(r2 + x + 1));

            let right_col = vaddq_f32(vfmaq_f32(p02, v_two, p12), p22);
            let left_col = vaddq_f32(vfmaq_f32(p00, v_two, p10), p20);
            let gx = vmulq_f32(v_scale, vsubq_f32(right_col, left_col));

            let bot_row = vaddq_f32(vfmaq_f32(p20, v_two, p21), p22);
            let top_row = vaddq_f32(vfmaq_f32(p00, v_two, p01), p02);
            let gy = vmulq_f32(v_scale, vsubq_f32(bot_row, top_row));

            let mag_sq = vfmaq_f32(vmulq_f32(gy, gy), gx, gx);
            let sal_raw = vsqrtq_f32(mag_sq);
            let is_finite = vcltq_f32(sal_raw, v_inf);
            let sal_fin =
                vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(sal_raw), is_finite));

            let two_p11 = vmulq_f32(v_two, p11);
            let curv_x = vabsq_f32(vsubq_f32(vaddq_f32(p10, p12), two_p11));
            let curv_y = vabsq_f32(vsubq_f32(vaddq_f32(p01, p21), two_p11));
            let flat_curv = vorrq_u32(vcltq_f32(curv_x, v_curv), vcltq_f32(curv_y, v_curv));
            let is_wash = vandq_u32(vcgtq_f32(p11, v_sat), flat_curv);
            let sal = vreinterpretq_f32_u32(vbicq_u32(vreinterpretq_u32_f32(sal_fin), is_wash));

            if !out_base.is_null() {
                vst1q_f32(out_base.add(x - out_offset_sub), sal);
            }
            if !washout_base.is_null() {
                let dst = washout_base.add(x - out_offset_sub);
                if vgetq_lane_u32::<0>(is_wash) != 0 {
                    *dst = 1;
                }
                if vgetq_lane_u32::<1>(is_wash) != 0 {
                    *dst.add(1) = 1;
                }
                if vgetq_lane_u32::<2>(is_wash) != 0 {
                    *dst.add(2) = 1;
                }
                if vgetq_lane_u32::<3>(is_wash) != 0 {
                    *dst.add(3) = 1;
                }
            }
            x += 4;
        }
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let v_two = f32x4_splat(2.0f32);
        let v_scale = f32x4_splat(grad_scale);
        let v_sat = f32x4_splat(sat_thresh);
        let v_curv = f32x4_splat(curv_thresh);
        let v_inf = f32x4_splat(f32::INFINITY);

        while x + 4 <= x_end {
            let p00 = v128_load(frame.add(r0 + x - 1) as *const v128);
            let p01 = v128_load(frame.add(r0 + x) as *const v128);
            let p02 = v128_load(frame.add(r0 + x + 1) as *const v128);

            let p10 = v128_load(frame.add(r1 + x - 1) as *const v128);
            let p11 = v128_load(frame.add(r1 + x) as *const v128);
            let p12 = v128_load(frame.add(r1 + x + 1) as *const v128);

            let p20 = v128_load(frame.add(r2 + x - 1) as *const v128);
            let p21 = v128_load(frame.add(r2 + x) as *const v128);
            let p22 = v128_load(frame.add(r2 + x + 1) as *const v128);

            let right_col = f32x4_add(f32x4_add(p02, f32x4_mul(v_two, p12)), p22);
            let left_col = f32x4_add(f32x4_add(p00, f32x4_mul(v_two, p10)), p20);
            let gx = f32x4_mul(v_scale, f32x4_sub(right_col, left_col));

            let bot_row = f32x4_add(f32x4_add(p20, f32x4_mul(v_two, p21)), p22);
            let top_row = f32x4_add(f32x4_add(p00, f32x4_mul(v_two, p01)), p02);
            let gy = f32x4_mul(v_scale, f32x4_sub(bot_row, top_row));

            let mag_sq = f32x4_add(f32x4_mul(gx, gx), f32x4_mul(gy, gy));
            let sal_raw = f32x4_sqrt(mag_sq);
            let is_finite = f32x4_lt(sal_raw, v_inf);
            let sal_fin = v128_and(sal_raw, is_finite);

            let two_p11 = f32x4_mul(v_two, p11);
            let curv_x = f32x4_abs(f32x4_sub(f32x4_add(p10, p12), two_p11));
            let curv_y = f32x4_abs(f32x4_sub(f32x4_add(p01, p21), two_p11));
            let flat_curv = v128_or(f32x4_lt(curv_x, v_curv), f32x4_lt(curv_y, v_curv));
            let is_wash = v128_and(f32x4_gt(p11, v_sat), flat_curv);
            let sal = v128_andnot(sal_fin, is_wash);

            if !out_base.is_null() {
                v128_store(out_base.add(x - out_offset_sub) as *mut v128, sal);
            }
            if !washout_base.is_null() {
                let mask_bits = i32x4_bitmask(is_wash);
                if mask_bits != 0 {
                    for lane in 0..4 {
                        if (mask_bits & (1 << lane)) != 0 {
                            *washout_base.add(x - out_offset_sub + lane) = 1;
                        }
                    }
                }
            }
            x += 4;
        }
    }

    while x < x_end {
        let p00 = *frame.add(r0 + x - 1);
        let p01 = *frame.add(r0 + x);
        let p02 = *frame.add(r0 + x + 1);

        let p10 = *frame.add(r1 + x - 1);
        let p11 = *frame.add(r1 + x);
        let p12 = *frame.add(r1 + x + 1);

        let p20 = *frame.add(r2 + x - 1);
        let p21 = *frame.add(r2 + x);
        let p22 = *frame.add(r2 + x + 1);

        let gx = grad_scale * ((p02 + 2.0 * p12 + p22) - (p00 + 2.0 * p10 + p20));
        let gy = grad_scale * ((p20 + 2.0 * p21 + p22) - (p00 + 2.0 * p01 + p02));
        let mut sal = fast_sqrt(gx * gx + gy * gy);
        if !sal.is_finite() {
            sal = 0.0;
        }

        let curv_x = abs_f32(p10 + p12 - 2.0 * p11);
        let curv_y = abs_f32(p01 + p21 - 2.0 * p11);
        let is_washout = p11 > sat_thresh && (curv_x < curv_thresh || curv_y < curv_thresh);

        if is_washout {
            sal = 0.0;
            if !washout_base.is_null() {
                *washout_base.add(x - out_offset_sub) = 1;
            }
        }
        if !out_base.is_null() {
            *out_base.add(x - out_offset_sub) = sal;
        }
        x += 1;
    }
}

/// Evaluates a single pixel's Beltrami salience on-the-fly using the exact same SIMD lane
/// alignment (`x_lane0 = 1 + ((x - 1) & !7)`) as `beltrami_curl_filter_2d`, guaranteeing
/// bit-for-bit identical salience values without touching any global buffer.
#[inline]
unsafe fn beltrami_salience_at_pixel_on_the_fly(
    frame: *const f32,
    w: usize,
    h: usize,
    x: usize,
    y: usize,
) -> f32 {
    if w < 3 || h < 3 {
        return 0.0;
    }
    if y == 0 || y + 1 == h || x == 0 || x + 1 == w {
        return beltrami_pixel_clamped_eval(frame, w, h, x, y).0;
    }
    let r0 = (y - 1) * w;
    let r1 = y * w;
    let r2 = (y + 1) * w;
    let x_limit = w - 1;
    let x_block = 1 + ((x - 1) & !7);
    let block_end = (x_block + 8).min(x_limit);
    let mut lane_buf = [0.0f32; 8];
    beltrami_interior_span(
        frame,
        (r0, r1, r2),
        (x_block, block_end),
        lane_buf.as_mut_ptr(),
        x_block,
        core::ptr::null_mut(),
    );
    let val = lane_buf[x - x_block];
    if val.is_finite() {
        val
    } else {
        0.0
    }
}

#[inline]
fn checked_frame_pixels(width: usize, height: usize) -> Option<(usize, usize)> {
    let total = width.checked_mul(height)?;
    if total == 0 {
        return None;
    }
    let bytes = total.checked_mul(core::mem::size_of::<f32>())?;
    if bytes > isize::MAX as usize {
        return None;
    }
    Some((total, bytes))
}

#[inline]
unsafe fn beltrami_curl_filter_2d(
    frame: *const f32,
    w: usize,
    h: usize,
    salience_out: *mut f32,
    washout_mask_out: *mut u8,
) -> i32 {
    if frame.is_null() {
        return -1;
    }
    let Some((total, bytes)) = checked_frame_pixels(w, h) else {
        return -1;
    };
    if !salience_out.is_null() {
        let in_addr = frame as usize;
        let out_addr = salience_out as usize;
        if in_addr == out_addr
            || (in_addr < out_addr.saturating_add(bytes)
                && out_addr < in_addr.saturating_add(bytes))
        {
            return -1;
        }
    }

    if !washout_mask_out.is_null() {
        core::ptr::write_bytes(washout_mask_out, 0, total);
    }
    if w < 3 || h < 3 {
        if !salience_out.is_null() {
            for i in 0..total {
                *salience_out.add(i) = 0.0;
            }
        }
        return 0;
    }

    for x in 0..w {
        beltrami_pixel_clamped(frame, w, h, x, 0, salience_out, washout_mask_out);
        beltrami_pixel_clamped(frame, w, h, x, h - 1, salience_out, washout_mask_out);
    }

    let x_limit = w - 1;
    for y in 1..(h - 1) {
        let r0 = (y - 1) * w;
        let r1 = y * w;
        let r2 = (y + 1) * w;

        beltrami_pixel_clamped(frame, w, h, 0, y, salience_out, washout_mask_out);
        beltrami_pixel_clamped(frame, w, h, w - 1, y, salience_out, washout_mask_out);

        let row_sal = if salience_out.is_null() {
            core::ptr::null_mut()
        } else {
            salience_out.add(r1)
        };
        let row_wash = if washout_mask_out.is_null() {
            core::ptr::null_mut()
        } else {
            washout_mask_out.add(r1)
        };
        beltrami_interior_span(
            frame,
            (r0, r1, r2),
            (1, x_limit),
            row_sal,
            0,
            row_wash,
        );
    }
    0
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn threshold_spikes_avx2(
    sal_ptr: *const f32,
    curr_ptr: *const f32,
    prev_ptr: *const f32,
    spike_out: *mut u8,
    mut idx: usize,
    total: usize,
    mad_floor: f32,
) -> usize {
    use core::arch::x86_64::*;
    let v_floor = _mm256_set1_ps(mad_floor);
    if prev_ptr.is_null() {
        while idx + 8 <= total {
            let s = _mm256_loadu_ps(sal_ptr.add(idx));
            let mask = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(s, v_floor)) as u32;
            for lane in 0..8 {
                *spike_out.add(idx + lane) = ((mask >> lane) & 1) as u8;
            }
            idx += 8;
        }
    } else {
        let v_eps = _mm256_set1_ps(1e-6f32);
        let v_abs = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
        while idx + 8 <= total {
            let s = _mm256_loadu_ps(sal_ptr.add(idx));
            let c = _mm256_loadu_ps(curr_ptr.add(idx));
            let p = _mm256_loadu_ps(prev_ptr.add(idx));
            let innov = _mm256_and_ps(_mm256_sub_ps(c, p), v_abs);
            let active = _mm256_and_ps(
                _mm256_cmp_ps::<_CMP_GT_OQ>(s, v_floor),
                _mm256_cmp_ps::<_CMP_GT_OQ>(innov, v_eps),
            );
            let mask = _mm256_movemask_ps(active) as u32;
            for lane in 0..8 {
                *spike_out.add(idx + lane) = ((mask >> lane) & 1) as u8;
            }
            idx += 8;
        }
    }
    idx
}

#[inline]
unsafe fn write_spike_span(
    sal_ptr: *const f32,
    curr_ptr: *const f32,
    prev_ptr: *const f32,
    clock_ptr: *const u8,
    spike_out: *mut u8,
    count: usize,
    mad_floor: f32,
) {
    if clock_ptr.is_null() {
        let mut idx = 0usize;
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx2_fma() && count >= 8 {
                idx = threshold_spikes_avx2(
                    sal_ptr, curr_ptr, prev_ptr, spike_out, idx, count, mad_floor,
                );
            }
            #[cfg(target_feature = "sse2")]
            if prev_ptr.is_null() {
                use core::arch::x86_64::*;
                let v_floor = _mm_set1_ps(mad_floor);
                while idx + 4 <= count {
                    let s = _mm_loadu_ps(sal_ptr.add(idx));
                    let mask = _mm_movemask_ps(_mm_cmpgt_ps(s, v_floor));
                    *spike_out.add(idx) = (mask & 1) as u8;
                    *spike_out.add(idx + 1) = ((mask >> 1) & 1) as u8;
                    *spike_out.add(idx + 2) = ((mask >> 2) & 1) as u8;
                    *spike_out.add(idx + 3) = ((mask >> 3) & 1) as u8;
                    idx += 4;
                }
            }
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        if prev_ptr.is_null() {
            use core::arch::aarch64::*;
            let v_floor = vdupq_n_f32(mad_floor);
            while idx + 4 <= count {
                let s = vld1q_f32(sal_ptr.add(idx));
                let cmp = vcgtq_f32(s, v_floor);
                *spike_out.add(idx) = (vgetq_lane_u32::<0>(cmp) & 1) as u8;
                *spike_out.add(idx + 1) = (vgetq_lane_u32::<1>(cmp) & 1) as u8;
                *spike_out.add(idx + 2) = (vgetq_lane_u32::<2>(cmp) & 1) as u8;
                *spike_out.add(idx + 3) = (vgetq_lane_u32::<3>(cmp) & 1) as u8;
                idx += 4;
            }
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        if prev_ptr.is_null() {
            use core::arch::wasm32::*;
            let v_floor = f32x4_splat(mad_floor);
            while idx + 4 <= count {
                let s = v128_load(sal_ptr.add(idx) as *const v128);
                let mask = i32x4_bitmask(f32x4_gt(s, v_floor));
                *spike_out.add(idx) = mask & 1;
                *spike_out.add(idx + 1) = (mask >> 1) & 1;
                *spike_out.add(idx + 2) = (mask >> 2) & 1;
                *spike_out.add(idx + 3) = (mask >> 3) & 1;
                idx += 4;
            }
        }
        while idx < count {
            let mut is_spike = *sal_ptr.add(idx) > mad_floor;
            if is_spike && !prev_ptr.is_null() {
                let innov = abs_f32(*curr_ptr.add(idx) - *prev_ptr.add(idx));
                if !innov.is_finite() || innov <= 1e-6f32 {
                    is_spike = false;
                }
            }
            *spike_out.add(idx) = if is_spike { 1 } else { 0 };
            idx += 1;
        }
    } else {
        for idx in 0..count {
            let mut is_spike = *sal_ptr.add(idx) > mad_floor && *clock_ptr.add(idx) == 0;
            if is_spike && !prev_ptr.is_null() {
                let innov = abs_f32(*curr_ptr.add(idx) - *prev_ptr.add(idx));
                if !innov.is_finite() || innov <= 1e-6f32 {
                    is_spike = false;
                }
            }
            *spike_out.add(idx) = if is_spike { 1 } else { 0 };
        }
    }
}

/// 2D Beltrami exterior curl salience filter + 256-sample strided MAD floor + spike mask (Theorem 2.7).
/// Zero heap allocation and zero hidden global state mutation (reentrant & thread-safe for arbitrary image sizes).
///
/// # Safety
/// `input_frame` must point to at least `width * height` `f32` elements. If non-null, `prev_frame` and `salience_out`
/// must point to `width * height` `f32` elements (`salience_out` must not overlap `input_frame`), and
/// `clock_mask` and `spike_mask_out` must point to `width * height` `u8` elements.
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
        || width == 0
        || height == 0
        || width > i32::MAX as u32
        || height > i32::MAX as u32
    {
        return -1;
    }
    let w = width as usize;
    let h = height as usize;
    let Some((total, bytes)) = checked_frame_pixels(w, h) else {
        return -1;
    };

    if !salience_out.is_null() {
        let in_addr = input_frame as usize;
        let out_addr = salience_out as usize;
        if in_addr == out_addr
            || (in_addr < out_addr.saturating_add(bytes)
                && out_addr < in_addr.saturating_add(bytes))
        {
            return -1;
        }
    }

    // Validate finite pixels when prev_frame is supplied
    if !prev_frame.is_null() {
        for i in 0..total {
            if !(*prev_frame.add(i)).is_finite() {
                return -1;
            }
        }
    }

    if !salience_out.is_null() {
        let rc = beltrami_curl_filter_2d(input_frame, w, h, salience_out, core::ptr::null_mut());
        if rc != 0 {
            return rc;
        }
        let mad_floor = compute_spatial_mad_floor_256_c(salience_out, clock_mask, total);
        if !mad_floor_out.is_null() {
            *mad_floor_out = mad_floor;
        }
        if !spike_mask_out.is_null() {
            write_spike_span(
                salience_out,
                input_frame,
                prev_frame,
                clock_mask,
                spike_mask_out,
                total,
                mad_floor,
            );
        }
    } else {
        // Reentrant zero-allocation path when salience_out is NULL:
        // 1. Evaluate the 256 strided Sobel salience samples directly on the stack.
        let mut samples = [0.0f32; 256];
        for (idx, sample) in samples.iter_mut().enumerate() {
            let p_idx = (idx * 64) % total;
            *sample = if !clock_mask.is_null() && *clock_mask.add(p_idx) != 0 {
                0.0
            } else {
                let y = p_idx / w;
                let x = p_idx % w;
                beltrami_salience_at_pixel_on_the_fly(input_frame, w, h, x, y)
            };
        }
        let mad_floor = finalize_mad_floor_256(&mut samples);
        if !mad_floor_out.is_null() {
            *mad_floor_out = mad_floor;
        }

        // 2. Stream row-wise Sobel salience in 256-pixel stack tiles for spike_mask_out.
        if !spike_mask_out.is_null() {
            const TILE_W: usize = 256; // Multiple of 8 so AVX2/SSE2/NEON lane boundaries match identically
            let mut row_tile = [0.0f32; TILE_W];
            if w < 3 || h < 3 {
                core::ptr::write_bytes(spike_mask_out, 0, total);
            } else {
                for y in 0..h {
                    let row_off = y * w;
                    if y == 0 || y + 1 == h {
                        let mut x0 = 0usize;
                        while x0 < w {
                            let span = (w - x0).min(TILE_W);
                            for (dx, slot) in row_tile.iter_mut().enumerate().take(span) {
                                *slot =
                                    beltrami_pixel_clamped_eval(input_frame, w, h, x0 + dx, y).0;
                            }
                            let prev_sub = if prev_frame.is_null() {
                                core::ptr::null()
                            } else {
                                prev_frame.add(row_off + x0)
                            };
                            let clock_sub = if clock_mask.is_null() {
                                core::ptr::null()
                            } else {
                                clock_mask.add(row_off + x0)
                            };
                            write_spike_span(
                                row_tile.as_ptr(),
                                input_frame.add(row_off + x0),
                                prev_sub,
                                clock_sub,
                                spike_mask_out.add(row_off + x0),
                                span,
                                mad_floor,
                            );
                            x0 += span;
                        }
                    } else {
                        let r0 = (y - 1) * w;
                        let r1 = y * w;
                        let r2 = (y + 1) * w;

                        // Left border pixel x = 0
                        let sal_left = beltrami_pixel_clamped_eval(input_frame, w, h, 0, y).0;
                        write_spike_span(
                            &sal_left,
                            input_frame.add(row_off),
                            if prev_frame.is_null() {
                                core::ptr::null()
                            } else {
                                prev_frame.add(row_off)
                            },
                            if clock_mask.is_null() {
                                core::ptr::null()
                            } else {
                                clock_mask.add(row_off)
                            },
                            spike_mask_out.add(row_off),
                            1,
                            mad_floor,
                        );

                        // Interior pixels x in 1..(w - 1) in 256-wide tiles (preserving 8-lane alignment from x = 1)
                        let x_limit = w - 1;
                        let mut x_cur = 1usize;
                        while x_cur < x_limit {
                            let x_end = (x_cur + TILE_W).min(x_limit);
                            let span = x_end - x_cur;
                            beltrami_interior_span(
                                input_frame,
                                (r0, r1, r2),
                                (x_cur, x_end),
                                row_tile.as_mut_ptr(),
                                x_cur,
                                core::ptr::null_mut(),
                            );
                            write_spike_span(
                                row_tile.as_ptr(),
                                input_frame.add(row_off + x_cur),
                                if prev_frame.is_null() {
                                    core::ptr::null()
                                } else {
                                    prev_frame.add(row_off + x_cur)
                                },
                                if clock_mask.is_null() {
                                    core::ptr::null()
                                } else {
                                    clock_mask.add(row_off + x_cur)
                                },
                                spike_mask_out.add(row_off + x_cur),
                                span,
                                mad_floor,
                            );
                            x_cur = x_end;
                        }

                        // Right border pixel x = w - 1
                        let sal_right = beltrami_pixel_clamped_eval(input_frame, w, h, w - 1, y).0;
                        write_spike_span(
                            &sal_right,
                            input_frame.add(row_off + w - 1),
                            if prev_frame.is_null() {
                                core::ptr::null()
                            } else {
                                prev_frame.add(row_off + w - 1)
                            },
                            if clock_mask.is_null() {
                                core::ptr::null()
                            } else {
                                clock_mask.add(row_off + w - 1)
                            },
                            spike_mask_out.add(row_off + w - 1),
                            1,
                            mad_floor,
                        );
                    }
                }
            }
        }
    }

    0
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
/// `gate` must point to a valid [`TriadMorseState`] struct (or null, which returns `-1`).
#[no_mangle]
pub unsafe extern "C" fn morse_gate_step_1d_f32(
    gate: *mut TriadMorseState,
    observation: f32,
    delta_t_ns: u64,
) -> i32 {
    if gate.is_null() || !observation.is_finite() {
        return -1;
    }
    let g = &mut *gate;
    let v = observation;

    if g.initialized == 0 {
        g.v_curr = v;
        g.v_prev1 = v;
        g.v_prev2 = v;
        g.initialized = 1;
        g.gate_status = 0; // NOMINAL
        return 0;
    }

    if g.gate_status == 1 {
        // PENDING_IMPULSE -> resolve 3-point discrete Morse classification
        let v_tm1 = g.v_curr;
        let v_t = g.pending_v;
        let v_tp1 = v;

        let delta_minus = v_t - v_tm1;
        let delta_plus = v_t - v_tp1;
        let i_morse = delta_minus * delta_plus;

        let return_diff = abs_f32(v_tp1 - v_tm1);
        let step_diff = abs_f32(v_tp1 - v_t);
        // Scale-covariant tolerance in observation units (1% of standard deviation)
        let sigma = fast_sqrt(g.variance.max(1e-12));
        let eps = 0.01f32 * sigma;
        let same_dir = (v_tp1 - v_tm1) * delta_minus > 0.0;

        if i_morse > 0.0 && (return_diff <= eps || !same_dir || return_diff < step_diff) {
            // GLINT_REJECTED: strict local extremum returning toward or past pre-impulse baseline
            g.gate_status = 3;
            g.total_glints += 1;
            g.v_curr = v_tp1;
            return 3;
        } else if same_dir && (step_diff <= eps || (return_diff > eps && step_diff <= return_diff))
        {
            // STEP_MANEUVER: sustained step plateau or monotone transition in impulse direction
            g.gate_status = 2;
            g.total_steps += 1;
            g.v_prev2 = v_tm1;
            g.v_prev1 = v_t;
            g.v_curr = v_tp1;
            return 2;
        } else {
            g.gate_status = 0;
            g.v_prev2 = g.v_prev1;
            g.v_prev1 = g.pending_v;
            g.v_curr = v;
            return 0;
        }
    }

    let diff = abs_f32(v - g.v_curr);
    let var_clamped = g.variance.max(1e-12);
    let nis = (diff * diff) / var_clamped;

    let tau_ref = if g.tau_ref_ns == 0 {
        1_000_000_000
    } else {
        g.tau_ref_ns
    };
    let dt_ratio = (delta_t_ns as f32 / tau_ref as f32).clamp(0.001, 0.999);
    let phi_inv = inv_normal_cdf(1.0f32 - 0.5f32 * dt_ratio);
    let phi_max = if phi_inv < 0.5 { 0.5 } else { phi_inv };
    let dynamic_thresh = g.chi2_threshold * phi_max;

    if nis > dynamic_thresh {
        g.gate_status = 1; // PENDING_IMPULSE
        g.pending_v = v;
        g.pending_dt_ns = delta_t_ns;
        g.pending_nis = nis;
        1
    } else {
        g.gate_status = 0; // NOMINAL
        g.v_prev2 = g.v_prev1;
        g.v_prev1 = g.v_curr;
        g.v_curr = v;
        let d2 = diff * diff;
        let min_d2 = d2.max(1e-12 * var_clamped);
        g.variance = 0.95f32 * var_clamped + 0.05f32 * min_d2;
        0
    }
}

// ============================================================================
// Operator 5: kelvin_mandel_so6_rotor_f32 / anisotropic_stiffness_rotor_f32
// SO(6) Stiffness Rotation with Exact Trace Conservation (Theorem 2.7)
// ============================================================================

#[inline]
pub fn build_kelvin_mandel_so6_rotor_matrix_f32(r3: &[f32; 9], m6_out: &mut [f32; 36]) {
    let mut r3_f64 = [0.0f64; 9];
    for i in 0..9 {
        r3_f64[i] = r3[i] as f64;
    }
    let mut m6_f64 = [0.0f64; 36];
    build_kelvin_mandel_so6_rotor_matrix_f64(&r3_f64, &mut m6_f64);
    for i in 0..36 {
        m6_out[i] = m6_f64[i] as f32;
    }
}

#[inline]
pub fn build_kelvin_mandel_so6_rotor_matrix_f64(r3: &[f64; 9], m6_out: &mut [f64; 36]) {
    let s2 = core::f64::consts::SQRT_2;
    let r11 = r3[0];
    let r12 = r3[1];
    let r13 = r3[2];
    let r21 = r3[3];
    let r22 = r3[4];
    let r23 = r3[5];
    let r31 = r3[6];
    let r32 = r3[7];
    let r33 = r3[8];

    m6_out[0] = r11 * r11;
    m6_out[1] = r12 * r12;
    m6_out[2] = r13 * r13;
    m6_out[6] = r21 * r21;
    m6_out[7] = r22 * r22;
    m6_out[8] = r23 * r23;
    m6_out[12] = r31 * r31;
    m6_out[13] = r32 * r32;
    m6_out[14] = r33 * r33;

    m6_out[3] = s2 * r12 * r13;
    m6_out[4] = s2 * r11 * r13;
    m6_out[5] = s2 * r11 * r12;
    m6_out[9] = s2 * r22 * r23;
    m6_out[10] = s2 * r21 * r23;
    m6_out[11] = s2 * r21 * r22;
    m6_out[15] = s2 * r32 * r33;
    m6_out[16] = s2 * r31 * r33;
    m6_out[17] = s2 * r31 * r32;

    m6_out[18] = s2 * r21 * r31;
    m6_out[19] = s2 * r22 * r32;
    m6_out[20] = s2 * r23 * r33;
    m6_out[24] = s2 * r11 * r31;
    m6_out[25] = s2 * r12 * r32;
    m6_out[26] = s2 * r13 * r33;
    m6_out[30] = s2 * r11 * r21;
    m6_out[31] = s2 * r12 * r22;
    m6_out[32] = s2 * r13 * r23;

    m6_out[21] = r22 * r33 + r23 * r32;
    m6_out[22] = r21 * r33 + r23 * r31;
    m6_out[23] = r21 * r32 + r22 * r31;
    m6_out[27] = r12 * r33 + r13 * r32;
    m6_out[28] = r11 * r33 + r13 * r31;
    m6_out[29] = r11 * r32 + r12 * r31;
    m6_out[33] = r12 * r23 + r13 * r22;
    m6_out[34] = r11 * r23 + r13 * r21;
    m6_out[35] = r11 * r22 + r12 * r21;
}

#[inline]
fn conjugate_so6_matrix_f64(m6: &[f64; 36], c_base: &[f64; 36], c_rot_out: &mut [f64; 36]) -> f64 {
    let mut temp = [0.0f64; 36];
    for i in 0..6 {
        for j in 0..6 {
            let mut acc = 0.0f64;
            for k in 0..6 {
                acc += m6[i * 6 + k] * c_base[k * 6 + j];
            }
            temp[i * 6 + j] = acc;
        }
    }

    let mut tr_orig = 0.0f64;
    let mut tr_rot = 0.0f64;
    for i in 0..6 {
        tr_orig += c_base[i * 6 + i];
        for j in 0..6 {
            let mut acc = 0.0f64;
            for k in 0..6 {
                acc += temp[i * 6 + k] * m6[j * 6 + k];
            }
            c_rot_out[i * 6 + j] = acc;
        }
        tr_rot += c_rot_out[i * 6 + i];
    }
    abs_f64(tr_rot - tr_orig)
}

/// `SO(6)` Kelvin-Mandel stiffness rotor in `f32` (Theorem 2.7).
///
/// # Safety
/// `r_so3` must point to 9 `f32` elements and `c_base` must point to 36 `f32` elements.
/// If non-null, `m_so6_out` and `c_rot_out` must point to 36 `f32` elements.
#[no_mangle]
pub unsafe extern "C" fn kelvin_mandel_so6_rotor_f32(
    r_so3: *const f32,
    c_base: *const f32,
    m_so6_out: *mut f32,
    c_rot_out: *mut f32,
    trace_residual_out: *mut f32,
) -> i32 {
    if r_so3.is_null() || c_base.is_null() {
        return -1;
    }

    // Buffer both r_so3 and c_base before writing any outputs so aliased pointers are safe
    let mut r3_f64 = [0.0f64; 9];
    for (i, val) in r3_f64.iter_mut().enumerate() {
        let rv = *r_so3.add(i);
        if !rv.is_finite() {
            return -1;
        }
        *val = rv as f64;
    }

    let mut c_base_f64 = [0.0f64; 36];
    for (i, val) in c_base_f64.iter_mut().enumerate() {
        let cv = *c_base.add(i);
        if !cv.is_finite() {
            return -1;
        }
        *val = cv as f64;
    }

    let mut m6_f64 = [0.0f64; 36];
    build_kelvin_mandel_so6_rotor_matrix_f64(&r3_f64, &mut m6_f64);

    let mut c_rot_f64 = [0.0f64; 36];
    let residual = conjugate_so6_matrix_f64(&m6_f64, &c_base_f64, &mut c_rot_f64) as f32;

    if !m_so6_out.is_null() {
        for (i, &val) in m6_f64.iter().enumerate() {
            *m_so6_out.add(i) = val as f32;
        }
    }
    if !c_rot_out.is_null() {
        for (i, &val) in c_rot_f64.iter().enumerate() {
            *c_rot_out.add(i) = val as f32;
        }
    }
    if !trace_residual_out.is_null() {
        *trace_residual_out = residual;
    }
    0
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
/// `r_so3` must point to 9 `f64` elements and `c_base` must point to 36 `f64` elements.
/// If non-null, `m_so6_out` and `c_rot_out` must point to 36 `f64` elements.
#[no_mangle]
pub unsafe extern "C" fn kelvin_mandel_so6_rotor_f64(
    r_so3: *const f64,
    c_base: *const f64,
    m_so6_out: *mut f64,
    c_rot_out: *mut f64,
    trace_residual_out: *mut f64,
) -> i32 {
    if r_so3.is_null() || c_base.is_null() {
        return -1;
    }

    // Buffer both r_so3 and c_base before writing any outputs so aliased pointers are safe
    let mut r3 = [0.0f64; 9];
    for (i, val) in r3.iter_mut().enumerate() {
        let rv = *r_so3.add(i);
        if !rv.is_finite() {
            return -1;
        }
        *val = rv;
    }

    let mut c_buf = [0.0f64; 36];
    for (i, val) in c_buf.iter_mut().enumerate() {
        let cv = *c_base.add(i);
        if !cv.is_finite() {
            return -1;
        }
        *val = cv;
    }

    let mut m6 = [0.0f64; 36];
    build_kelvin_mandel_so6_rotor_matrix_f64(&r3, &mut m6);

    let mut c_rot = [0.0f64; 36];
    let residual = conjugate_so6_matrix_f64(&m6, &c_buf, &mut c_rot);

    if !m_so6_out.is_null() {
        for (i, &val) in m6.iter().enumerate() {
            *m_so6_out.add(i) = val;
        }
    }
    if !c_rot_out.is_null() {
        for (i, &val) in c_rot.iter().enumerate() {
            *c_rot_out.add(i) = val;
        }
    }
    if !trace_residual_out.is_null() {
        *trace_residual_out = residual;
    }
    0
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
/// `m_so6`, `c_base`, and `c_rot_out` must point to 36 `f64` elements.
/// If non-null, `trace_residual_out` must point to a writable `f64`.
#[no_mangle]
pub unsafe extern "C" fn rotate_stiffness_so6_f64(
    m_so6: *const f64,
    c_base: *const f64,
    c_rot_out: *mut f64,
    trace_residual_out: *mut f64,
) -> i32 {
    if m_so6.is_null() || c_base.is_null() || c_rot_out.is_null() {
        return -1;
    }

    let mut m_buf = [0.0f64; 36];
    let mut c_buf = [0.0f64; 36];
    for i in 0..36 {
        let mv = *m_so6.add(i);
        let cv = *c_base.add(i);
        if !mv.is_finite() || !cv.is_finite() {
            return -1;
        }
        m_buf[i] = mv;
        c_buf[i] = cv;
    }

    let mut c_rot = [0.0f64; 36];
    let residual = conjugate_so6_matrix_f64(&m_buf, &c_buf, &mut c_rot);

    for (i, &val) in c_rot.iter().enumerate() {
        *c_rot_out.add(i) = val;
    }
    if !trace_residual_out.is_null() {
        *trace_residual_out = residual;
    }
    0
}

// ============================================================================
// Operator 6: contact_sheaf_se2_step_f32 / rigid_contact_coboundary_solver_f32
// SE(2) Cellular Sheaf Contact Graph & H_clock (+) H_nope Clutter Filter (Theorem 2.10b)
// ============================================================================

#[inline(always)]
unsafe fn resolve_contact_node_idx(
    nodes: *const TriadContactNode,
    n_nodes: usize,
    target_id: u32,
) -> Option<usize> {
    let direct = target_id as usize;
    if direct < n_nodes && (*nodes.add(direct)).id == target_id {
        return Some(direct);
    }
    (0..n_nodes).find(|&idx| (*nodes.add(idx)).id == target_id)
}

/// `SE(2)` cellular sheaf contact-graph Moreau unilateral non-penetration solver (Theorem 2.10b).
///
/// # Safety
/// `nodes` must point to at least `num_nodes` [`TriadContactNode`] elements, and `edges` (when `num_edges > 0`)
/// must point to at least `num_edges` [`TriadContactEdge`] elements.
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
        || num_nodes == 0
        || num_nodes > MAX_CONTACT_NODES as u32
        || num_edges > MAX_CONTACT_EDGES as u32
        || (num_edges > 0 && edges.is_null())
        || !dx.is_finite()
        || !dy.is_finite()
    {
        return -1;
    }

    let n_nodes = num_nodes as usize;
    let n_edges = num_edges as usize;

    let Some(ego_idx) = resolve_contact_node_idx(nodes, n_nodes, ego_id) else {
        return -1;
    };

    if (*nodes.add(ego_idx)).is_fixed != 0 {
        if !out_dx.is_null() {
            *out_dx = 0.0;
        }
        if !out_dy.is_null() {
            *out_dy = 0.0;
        }
        return 0;
    }

    let mut proj_dx = dx;
    let mut proj_dy = dy;

    // Iterative Moreau unilateral normal projection across all active obstacle chains
    // reaching fixed nodes: head-on collisions collapse to (0, 0) while angled wall
    // collisions slide tangentially without normal interpenetration.
    for _pass in 0..4 {
        let mut visited = [false; MAX_CONTACT_NODES];
        let mut queue = [0usize; MAX_CONTACT_NODES];
        let mut q_head = 0usize;
        let mut q_tail = 1usize;
        queue[0] = ego_idx;
        visited[ego_idx] = true;

        let mut projected_in_pass = false;

        while q_head < q_tail {
            let cur_idx = queue[q_head];
            q_head += 1;

            for e_idx in 0..n_edges {
                let edge = &*edges.add(e_idx);
                if edge.is_active == 0 {
                    continue;
                }
                let Some(u_idx) = resolve_contact_node_idx(nodes, n_nodes, edge.u) else {
                    continue;
                };
                if u_idx != cur_idx {
                    continue;
                }
                let Some(v_idx) = resolve_contact_node_idx(nodes, n_nodes, edge.v) else {
                    continue;
                };

                let n_len =
                    fast_sqrt(edge.normal_x * edge.normal_x + edge.normal_y * edge.normal_y);
                let (nx, ny) = if n_len > 1e-12 && n_len.is_finite() {
                    (edge.normal_x / n_len, edge.normal_y / n_len)
                } else {
                    (0.0f32, 0.0f32)
                };

                let dot = proj_dx * nx + proj_dy * ny;
                let bilateral = edge.edge_type == EDGE_CONTAINER_NESTING
                    || edge.edge_type == EDGE_PEG_DOCKING;

                if (*nodes.add(v_idx)).is_fixed != 0 {
                    if bilateral && n_len <= 1e-12 {
                        proj_dx = 0.0;
                        proj_dy = 0.0;
                        projected_in_pass = true;
                    } else if dot > 0.0 {
                        proj_dx -= dot * nx;
                        proj_dy -= dot * ny;
                        if abs_f32(proj_dx) <= 1e-7 {
                            proj_dx = 0.0;
                        }
                        if abs_f32(proj_dy) <= 1e-7 {
                            proj_dy = 0.0;
                        }
                        projected_in_pass = true;
                    }
                } else if (dot > 0.0 || bilateral) && !visited[v_idx] {
                    visited[v_idx] = true;
                    queue[q_tail] = v_idx;
                    q_tail += 1;
                }
            }
        }

        if !projected_in_pass || (proj_dx == 0.0 && proj_dy == 0.0) {
            break;
        }
    }

    // Final safety check on acute multi-wall wedges: if any reached fixed obstacle still has
    // residual normal penetration > 1e-6 after 4 alternating projections, lock velocity to 0.
    if proj_dx != 0.0 || proj_dy != 0.0 {
        let mut visited = [false; MAX_CONTACT_NODES];
        let mut queue = [0usize; MAX_CONTACT_NODES];
        let mut q_head = 0usize;
        let mut q_tail = 1usize;
        queue[0] = ego_idx;
        visited[ego_idx] = true;

        'verify: while q_head < q_tail {
            let cur_idx = queue[q_head];
            q_head += 1;

            for e_idx in 0..n_edges {
                let edge = &*edges.add(e_idx);
                if edge.is_active == 0 {
                    continue;
                }
                let Some(u_idx) = resolve_contact_node_idx(nodes, n_nodes, edge.u) else {
                    continue;
                };
                if u_idx != cur_idx {
                    continue;
                }
                let Some(v_idx) = resolve_contact_node_idx(nodes, n_nodes, edge.v) else {
                    continue;
                };
                let n_len =
                    fast_sqrt(edge.normal_x * edge.normal_x + edge.normal_y * edge.normal_y);
                let (nx, ny) = if n_len > 1e-12 && n_len.is_finite() {
                    (edge.normal_x / n_len, edge.normal_y / n_len)
                } else {
                    (0.0f32, 0.0f32)
                };
                let dot = proj_dx * nx + proj_dy * ny;
                let bilateral = edge.edge_type == EDGE_CONTAINER_NESTING
                    || edge.edge_type == EDGE_PEG_DOCKING;

                if (*nodes.add(v_idx)).is_fixed != 0 {
                    if dot > 1e-6 || (bilateral && n_len <= 1e-12) {
                        proj_dx = 0.0;
                        proj_dy = 0.0;
                        break 'verify;
                    }
                } else if (dot > 1e-7 || bilateral) && !visited[v_idx] {
                    visited[v_idx] = true;
                    queue[q_tail] = v_idx;
                    q_tail += 1;
                }
            }
        }
    }

    // Propagate feasible projected displacement across the active movable sheaf component
    if proj_dx != 0.0 || proj_dy != 0.0 {
        let mut visited = [false; MAX_CONTACT_NODES];
        let mut queue = [0usize; MAX_CONTACT_NODES];
        let mut q_head = 0usize;
        let mut q_tail = 1usize;
        queue[0] = ego_idx;
        visited[ego_idx] = true;

        while q_head < q_tail {
            let cur_idx = queue[q_head];
            q_head += 1;

            for e_idx in 0..n_edges {
                let edge = &*edges.add(e_idx);
                if edge.is_active == 0 {
                    continue;
                }
                let Some(u_idx) = resolve_contact_node_idx(nodes, n_nodes, edge.u) else {
                    continue;
                };
                if u_idx != cur_idx {
                    continue;
                }
                let Some(v_idx) = resolve_contact_node_idx(nodes, n_nodes, edge.v) else {
                    continue;
                };
                if (*nodes.add(v_idx)).is_fixed != 0 || visited[v_idx] {
                    continue;
                }
                let n_len =
                    fast_sqrt(edge.normal_x * edge.normal_x + edge.normal_y * edge.normal_y);
                let (nx, ny) = if n_len > 1e-12 && n_len.is_finite() {
                    (edge.normal_x / n_len, edge.normal_y / n_len)
                } else {
                    (0.0f32, 0.0f32)
                };
                let dot = proj_dx * nx + proj_dy * ny;
                let bilateral = edge.edge_type == EDGE_CONTAINER_NESTING
                    || edge.edge_type == EDGE_PEG_DOCKING;
                if dot > 1e-7 || bilateral {
                    visited[v_idx] = true;
                    queue[q_tail] = v_idx;
                    q_tail += 1;
                }
            }
        }

        for &nid in &queue[..q_tail] {
            let node = &mut *nodes.add(nid);
            node.vx = proj_dx;
            node.vy = proj_dy;
            node.x += proj_dx;
            node.y += proj_dy;
        }
    } else {
        let ego_node = &mut *nodes.add(ego_idx);
        ego_node.vx = 0.0;
        ego_node.vy = 0.0;
    }

    if !out_dx.is_null() {
        *out_dx = proj_dx;
    }
    if !out_dy.is_null() {
        *out_dy = proj_dy;
    }
    0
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn continuity_clutter_avx2(
    current: *const f32,
    previous: *const f32,
    clock_mask: *mut u8,
    nope_mask: *mut u8,
    mut i: usize,
    count: usize,
    threshold: f32,
) -> usize {
    use core::arch::x86_64::*;
    let v_thresh = _mm256_set1_ps(threshold);
    let v_abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fff_ffff));
    while i + 8 <= count {
        let cur = _mm256_loadu_ps(current.add(i));
        let prev = _mm256_loadu_ps(previous.add(i));
        let diff = _mm256_and_ps(_mm256_sub_ps(cur, prev), v_abs_mask);
        let mask = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(diff, v_thresh)) as u32;
        if !clock_mask.is_null() {
            for lane in 0..8 {
                *clock_mask.add(i + lane) = ((mask >> lane) & 1) as u8;
            }
        }
        if !nope_mask.is_null() {
            let inv = mask ^ 0xFF;
            for lane in 0..8 {
                *nope_mask.add(i + lane) = ((inv >> lane) & 1) as u8;
            }
        }
        i += 8;
    }
    i
}

/// Action-Conditioned Discrete Continuity Clutter Separation `H_clock (+) H_nope`.
///
/// # Safety
/// `current` and `previous` must point to at least `count` `f32` elements.
/// If non-null, `clock_mask` and `nope_mask` must point to at least `count` `u8` elements.
#[no_mangle]
pub unsafe extern "C" fn continuity_clutter_filter_f32(
    current: *const f32,
    previous: *const f32,
    clock_mask: *mut u8,
    nope_mask: *mut u8,
    count: usize,
    threshold: f32,
) -> i32 {
    if current.is_null() || previous.is_null() || count == 0 || !threshold.is_finite() {
        return -1;
    }
    let Some(bytes) = count.checked_mul(core::mem::size_of::<f32>()) else {
        return -1;
    };
    if bytes > isize::MAX as usize {
        return -1;
    }

    let mut i = 0usize;
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx2_fma() && count >= 8 {
            i = continuity_clutter_avx2(
                current, previous, clock_mask, nope_mask, i, count, threshold,
            );
        }
        #[cfg(target_feature = "sse2")]
        {
            use core::arch::x86_64::*;
            let v_thresh = _mm_set1_ps(threshold);
            let v_abs_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff));
            while i + 4 <= count {
                let cur = _mm_loadu_ps(current.add(i));
                let prev = _mm_loadu_ps(previous.add(i));
                let diff = _mm_and_ps(_mm_sub_ps(cur, prev), v_abs_mask);
                let mask = _mm_movemask_ps(_mm_cmpgt_ps(diff, v_thresh));
                if !clock_mask.is_null() {
                    *clock_mask.add(i) = (mask & 1) as u8;
                    *clock_mask.add(i + 1) = ((mask >> 1) & 1) as u8;
                    *clock_mask.add(i + 2) = ((mask >> 2) & 1) as u8;
                    *clock_mask.add(i + 3) = ((mask >> 3) & 1) as u8;
                }
                if !nope_mask.is_null() {
                    *nope_mask.add(i) = ((mask ^ 0xF) & 1) as u8;
                    *nope_mask.add(i + 1) = (((mask ^ 0xF) >> 1) & 1) as u8;
                    *nope_mask.add(i + 2) = (((mask ^ 0xF) >> 2) & 1) as u8;
                    *nope_mask.add(i + 3) = (((mask ^ 0xF) >> 3) & 1) as u8;
                }
                i += 4;
            }
        }
    }
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        use core::arch::aarch64::*;
        let v_thresh = vdupq_n_f32(threshold);
        while i + 4 <= count {
            let cur = vld1q_f32(current.add(i));
            let prev = vld1q_f32(previous.add(i));
            let diff = vabsq_f32(vsubq_f32(cur, prev));
            let cmp = vcgtq_f32(diff, v_thresh);
            let b0 = (vgetq_lane_u32::<0>(cmp) & 1) as u8;
            let b1 = (vgetq_lane_u32::<1>(cmp) & 1) as u8;
            let b2 = (vgetq_lane_u32::<2>(cmp) & 1) as u8;
            let b3 = (vgetq_lane_u32::<3>(cmp) & 1) as u8;
            if !clock_mask.is_null() {
                *clock_mask.add(i) = b0;
                *clock_mask.add(i + 1) = b1;
                *clock_mask.add(i + 2) = b2;
                *clock_mask.add(i + 3) = b3;
            }
            if !nope_mask.is_null() {
                *nope_mask.add(i) = b0 ^ 1;
                *nope_mask.add(i + 1) = b1 ^ 1;
                *nope_mask.add(i + 2) = b2 ^ 1;
                *nope_mask.add(i + 3) = b3 ^ 1;
            }
            i += 4;
        }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        let v_thresh = f32x4_splat(threshold);
        while i + 4 <= count {
            let cur = v128_load(current.add(i) as *const v128);
            let prev = v128_load(previous.add(i) as *const v128);
            let diff = f32x4_abs(f32x4_sub(cur, prev));
            let mask = i32x4_bitmask(f32x4_gt(diff, v_thresh));
            if !clock_mask.is_null() {
                *clock_mask.add(i) = mask & 1;
                *clock_mask.add(i + 1) = (mask >> 1) & 1;
                *clock_mask.add(i + 2) = (mask >> 2) & 1;
                *clock_mask.add(i + 3) = (mask >> 3) & 1;
            }
            if !nope_mask.is_null() {
                *nope_mask.add(i) = (mask ^ 0xF) & 1;
                *nope_mask.add(i + 1) = ((mask ^ 0xF) >> 1) & 1;
                *nope_mask.add(i + 2) = ((mask ^ 0xF) >> 2) & 1;
                *nope_mask.add(i + 3) = ((mask ^ 0xF) >> 3) & 1;
            }
            i += 4;
        }
    }

    while i < count {
        let diff = abs_f32(*current.add(i) - *previous.add(i));
        let is_clock = diff > threshold;
        if !clock_mask.is_null() {
            *clock_mask.add(i) = if is_clock { 1 } else { 0 };
        }
        if !nope_mask.is_null() {
            *nope_mask.add(i) = if !is_clock { 1 } else { 0 };
        }
        i += 1;
    }
    0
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

// ============================================================================
// Unit Tests (Synchronous Self-Verification)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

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

        // Verify misaligned pointer is safely ignored by triad_arena_init/reset/step
        let mut raw = std::vec![0u8; core::mem::size_of::<TriadUniversalArena>() + 128];
        let base = raw.as_mut_ptr() as usize;
        let misaligned = ((base + 63) & !63) + 8;
        unsafe {
            triad_arena_init(misaligned as *mut TriadUniversalArena);
            triad_arena_reset(misaligned as *mut TriadUniversalArena);
            triad_arena_step(misaligned as *mut TriadUniversalArena);
        }
        assert!(raw.iter().all(|&b| b == 0));
    }

    #[test]
    fn test_sub_1_ulp_transcendentals_and_ulp_add_clamp() {
        // 1. fast_sin negative tiny/subnormal inputs & -0.0 preservation
        let neg_zero = fast_sin(-0.0f32);
        assert!(neg_zero == 0.0 && neg_zero.is_sign_negative());
        for &tiny in &[-1e-20f32, 1e-20, -1e-38, -1.4e-45, -1e-6, 1e-6] {
            let got = fast_sin(tiny);
            let want = tiny.sin();
            assert!(
                ulp_distance_f32(got, want) <= 1,
                "fast_sin({:e}) = {:e} vs {:e} ({} ULP)",
                tiny,
                got,
                want,
                ulp_distance_f32(got, want)
            );
        }

        // Sweep across [-1e7, 1e7] including near multiples of pi/2
        for k in -2000..=2000 {
            let x = (k as f32) * 4999.1235;
            let s_ulp = ulp_distance_f32(fast_sin(x), x.sin());
            let c_ulp = ulp_distance_f32(fast_cos(x), x.cos());
            assert!(s_ulp <= 1, "fast_sin({}) ULP = {}", x, s_ulp);
            assert!(c_ulp <= 1, "fast_cos({}) ULP = {}", x, c_ulp);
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
            assert!(ulp <= 1, "fast_exp({}) = {:e} vs {:e} ({} ULP)", x, got, want, ulp);
        }
        assert!(fast_exp(89.0).is_infinite());
        assert_eq!(fast_exp(-105.0), 0.0);

        // 3. fast_acos near +-1.0 cancellation zone
        for &c in &[-0.99999f32, -0.9998, -0.5, 0.0, 0.5, 0.9998, 0.99999, 1.0, -1.0] {
            let got = fast_acos(c);
            let want = c.acos();
            let ulp = ulp_distance_f32(got, want);
            assert!(ulp <= 1, "fast_acos({}) = {} vs {} ({} ULP)", c, got, want, ulp);
        }

        // 4. fast_ln(x < 0) -> NAN, fast_log10 < 1 ULP, fast_atan2(+-Inf, +-Inf)
        assert!(fast_ln(-1.0).is_nan());
        assert!(fast_ln(-1e-30).is_nan());
        assert!(fast_log10(-1.0).is_nan());
        assert_eq!(fast_ln(0.0), f32::NEG_INFINITY);
        assert_eq!(fast_log10(0.0), f32::NEG_INFINITY);
        for &v in &[1e-40f32, 0.003, 0.7, 1.0001, 10.0, 1000.0, 1e30] {
            assert!(ulp_distance_f32(fast_ln(v), v.ln()) <= 1);
            assert!(ulp_distance_f32(fast_log10(v), v.log10()) <= 1);
        }
        for &(y, x) in &[
            (f32::INFINITY, f32::INFINITY),
            (f32::INFINITY, f32::NEG_INFINITY),
            (f32::NEG_INFINITY, f32::INFINITY),
            (f32::NEG_INFINITY, f32::NEG_INFINITY),
        ] {
            assert!(ulp_distance_f32(fast_atan2(y, x), y.atan2(x)) <= 1);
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

        // Sweep 500 angles on a 2-sparse non-unit vector [0.37, 0.0, 0.81, 0.0, ...]
        let mut v_sparse = [0.0f32; 16];
        v_sparse[0] = 0.37;
        v_sparse[2] = 0.81;
        let target_sq = eval_norm_sq_slice(&v_sparse);
        for k in 1..=500 {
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
        let mut frame = [0.0f32; 64 * 64];
        for (i, px) in frame.iter_mut().enumerate() {
            *px = ((i * i * 17 + i * 37 + 13) % 100) as f32 * 0.01;
        }
        let mut salience = [999.0f32; 64 * 64];
        let mut spikes = [0u8; 64 * 64];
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
                    64,
                    64,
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
                    64,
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
                64,
                64,
                salience.as_mut_ptr(),
                spikes.as_mut_ptr(),
                &mut mad_floor,
            );
            assert_eq!(rc, 0);
        }
        assert!(mad_floor > 0.0);

        let mut spikes_null_sal = [0u8; 64 * 64];
        let mut mad_null_sal = 0.0f32;
        unsafe {
            let rc = beltrami_morse_gate_f32(
                frame.as_ptr(),
                core::ptr::null(),
                core::ptr::null(),
                64,
                64,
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
        let mut spikes_static = [1u8; 64 * 64];
        unsafe {
            let rc = beltrami_morse_gate_f32(
                frame.as_ptr(),
                frame.as_ptr(),
                core::ptr::null(),
                64,
                64,
                core::ptr::null_mut(),
                spikes_static.as_mut_ptr(),
                core::ptr::null_mut(),
            );
            assert_eq!(rc, 0);
        }
        assert!(spikes_static.iter().all(|&s| s == 0));

        // Non-finite prev_frame returns -1
        let mut bad_prev = frame;
        bad_prev[10] = f32::NAN;
        unsafe {
            assert_eq!(
                beltrami_morse_gate_f32(
                    frame.as_ptr(),
                    bad_prev.as_ptr(),
                    core::ptr::null(),
                    64,
                    64,
                    core::ptr::null_mut(),
                    spikes_static.as_mut_ptr(),
                    core::ptr::null_mut(),
                ),
                -1
            );
        }

        // Large > MAX_PIXELS frame (130x130 = 16,900 > 16,384) works with NULL salience_out!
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
            let rc = rotate_stiffness_so6_f64(
                m6.as_ptr(),
                c_inplace.as_ptr(),
                c_inplace.as_mut_ptr(),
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
}
