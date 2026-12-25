//! Exhaustive Kani CBMC C-ABI defensive boundary harnesses for ALL 34 exported symbols
//! in `include/triad_core.h`.
//!
//! Each harness uses per-arm `match case` dispatch so CBMC prunes defensive early-exit
//! checks (`NULL`, misaligned `addr % 64 != 0` / type misalignment, out-of-range dims/modes,
//! overlapping pointers, and symbolic `NaN`/`±Inf`) during symex with zero UB.

use crate::*;
use core::ptr;

const FAKE_ALIGNED_BASE: usize = 0x10_0000;
const ARENA_BYTES: usize = core::mem::size_of::<TriadUniversalArena>();

#[inline(always)]
fn misaligned_arena_ptr() -> *mut TriadUniversalArena {
    let offset: usize = kani::any();
    kani::assume(offset > 0 && offset < 64);
    (FAKE_ALIGNED_BASE + offset) as *mut TriadUniversalArena
}

#[inline(always)]
fn misaligned_pathion_ptr() -> *mut PathionQ88 {
    let offset: usize = kani::any();
    kani::assume(offset > 0 && offset < 64);
    (FAKE_ALIGNED_BASE + offset) as *mut PathionQ88
}

#[inline(always)]
fn non_finite_f32() -> f32 {
    match kani::any::<u8>() & 3 {
        0 => f32::NAN,
        1 => f32::INFINITY,
        2 => f32::NEG_INFINITY,
        _ => f32::from_bits(0x7fc0_0001),
    }
}

/// Symbols 1 & 2: `skew_triad_step_f32` and `so_skew_tiebreaker_f32`
#[kani::proof]
#[kani::unwind(2)]
fn kani_c_abi_01_02_skew_triad_step_guards() {
    let u = [0.0f32; 4];
    let v = [0.0f32; 4];
    let mut out = [0.0f32; 4];
    let bad_f32 = (FAKE_ALIGNED_BASE + 1) as *const f32;
    let case: u8 = kani::any();
    unsafe {
        match case {
            0 => assert_eq!(skew_triad_step_f32(ptr::null(), v.as_ptr(), ptr::null(), 4, 0.1, out.as_mut_ptr()), -1),
            1 => assert_eq!(skew_triad_step_f32(u.as_ptr(), ptr::null(), ptr::null(), 4, 0.1, out.as_mut_ptr()), -1),
            2 => assert_eq!(skew_triad_step_f32(u.as_ptr(), v.as_ptr(), ptr::null(), 4, 0.1, ptr::null_mut()), -1),
            3 => assert_eq!(skew_triad_step_f32(bad_f32, v.as_ptr(), ptr::null(), 4, 0.1, out.as_mut_ptr()), -1),
            4 => assert_eq!(skew_triad_step_f32(u.as_ptr(), v.as_ptr(), ptr::null(), 4, non_finite_f32(), out.as_mut_ptr()), -1),
            5 => assert_eq!(skew_triad_step_f32(u.as_ptr(), v.as_ptr(), ptr::null(), 0, 0.1, out.as_mut_ptr()), -1),
            6 => assert_eq!(skew_triad_step_f32(u.as_ptr(), v.as_ptr(), ptr::null(), -1, 0.1, out.as_mut_ptr()), -1),
            7 => assert_eq!(skew_triad_step_f32(u.as_ptr(), v.as_ptr(), ptr::null(), MAX_TRIAD_STEP_DIM as i32 + 1, 0.1, out.as_mut_ptr()), -1),
            8 => assert_eq!(so_skew_tiebreaker_f32(ptr::null(), v.as_ptr(), ptr::null(), 4, 0.1, out.as_mut_ptr()), -1),
            9 => assert_eq!(so_skew_tiebreaker_f32(u.as_ptr(), v.as_ptr(), ptr::null(), 4, non_finite_f32(), out.as_mut_ptr()), -1),
            _ => {}
        }
    }
}

/// Symbols 3 & 4: `slow_fast_cascade_k16_f32` and `spherical_cascade_integrator_f32`
#[kani::proof]
#[kani::unwind(2)]
fn kani_c_abi_03_04_slow_fast_cascade_k16_guards() {
    let u = [0.0f32; CASCADE_DIM];
    let v = [0.0f32; CASCADE_DIM];
    let mut out = [0.0f32; CASCADE_DIM];
    let mut drift = 0.0f32;
    let bad_f32 = (FAKE_ALIGNED_BASE + 1) as *const f32;
    let case: u8 = kani::any();
    unsafe {
        match case {
            0 => assert_eq!(slow_fast_cascade_k16_f32(ptr::null(), v.as_ptr(), ptr::null(), 4, 0.05, out.as_mut_ptr(), &mut drift), -1),
            1 => assert_eq!(slow_fast_cascade_k16_f32(u.as_ptr(), ptr::null(), ptr::null(), 4, 0.05, out.as_mut_ptr(), &mut drift), -1),
            2 => assert_eq!(slow_fast_cascade_k16_f32(u.as_ptr(), v.as_ptr(), ptr::null(), 4, 0.05, ptr::null_mut(), &mut drift), -1),
            3 => assert_eq!(slow_fast_cascade_k16_f32(bad_f32, v.as_ptr(), ptr::null(), 4, 0.05, out.as_mut_ptr(), &mut drift), -1),
            4 => assert_eq!(slow_fast_cascade_k16_f32(u.as_ptr(), v.as_ptr(), ptr::null(), 4, non_finite_f32(), out.as_mut_ptr(), &mut drift), -1),
            5 => {
                let kk: i32 = kani::any();
                kani::assume(kk <= 0 || kk > 16);
                assert_eq!(slow_fast_cascade_k16_f32(u.as_ptr(), v.as_ptr(), ptr::null(), kk, 0.05, out.as_mut_ptr(), &mut drift), -1);
            }
            6 => assert_eq!(spherical_cascade_integrator_f32(ptr::null(), v.as_ptr(), ptr::null(), 4, 0.05, out.as_mut_ptr(), &mut drift), -1),
            7 => assert_eq!(spherical_cascade_integrator_f32(u.as_ptr(), v.as_ptr(), ptr::null(), 4, non_finite_f32(), out.as_mut_ptr(), &mut drift), -1),
            _ => {}
        }
    }
}

/// Symbols 5 & 6: `cayley_rotor_so16_step_f32` and `cayley_attitude_update_f32`
#[kani::proof]
#[kani::unwind(2)]
fn kani_c_abi_05_06_cayley_rotor_so16_step_guards() {
    let bad_f32 = (FAKE_ALIGNED_BASE + 1) as *mut f32;
    let case: u8 = kani::any();
    unsafe {
        match case {
            0 => {
                let ui: u32 = kani::any();
                let vi: u32 = kani::any();
                kani::assume(ui >= ROTOR_DIM as u32 || vi >= ROTOR_DIM as u32);
                assert_eq!(cayley_rotor_so16_step_f32(ui, vi, 0.1, ptr::null(), ptr::null_mut(), ptr::null_mut(), ptr::null_mut()), -1);
            }
            1 => assert_eq!(cayley_rotor_so16_step_f32(0, 1, non_finite_f32(), ptr::null(), ptr::null_mut(), ptr::null_mut(), ptr::null_mut()), -1),
            2 => assert_eq!(cayley_rotor_so16_step_f32(0, 1, 0.1, ptr::null(), bad_f32, ptr::null_mut(), ptr::null_mut()), -1),
            3 => assert_eq!(cayley_attitude_update_f32(0, 1, non_finite_f32(), ptr::null(), ptr::null_mut(), ptr::null_mut(), ptr::null_mut()), -1),
            4 => assert_eq!(cayley_attitude_update_f32(ROTOR_DIM as u32, 0, 0.1, ptr::null(), ptr::null_mut(), ptr::null_mut(), ptr::null_mut()), -1),
            _ => {}
        }
    }
}

/// Symbol 7: `cayley_rotor_so16_vectors_f32`
#[kani::proof]
#[kani::unwind(2)]
fn kani_c_abi_07_cayley_rotor_so16_vectors_guards() {
    let u = [0.0f32; ROTOR_DIM];
    let v = [0.0f32; ROTOR_DIM];
    let vin = [0.0f32; ROTOR_DIM];
    let mut vout = [0.0f32; ROTOR_DIM];
    let bad_f32 = (FAKE_ALIGNED_BASE + 1) as *const f32;
    let case: u8 = kani::any();
    unsafe {
        match case {
            0 => assert_eq!(cayley_rotor_so16_vectors_f32(ptr::null(), v.as_ptr(), 0.1, vin.as_ptr(), vout.as_mut_ptr(), ptr::null_mut()), -1),
            1 => assert_eq!(cayley_rotor_so16_vectors_f32(u.as_ptr(), ptr::null(), 0.1, vin.as_ptr(), vout.as_mut_ptr(), ptr::null_mut()), -1),
            2 => assert_eq!(cayley_rotor_so16_vectors_f32(u.as_ptr(), v.as_ptr(), 0.1, ptr::null(), vout.as_mut_ptr(), ptr::null_mut()), -1),
            3 => assert_eq!(cayley_rotor_so16_vectors_f32(u.as_ptr(), v.as_ptr(), 0.1, vin.as_ptr(), ptr::null_mut(), ptr::null_mut()), -1),
            4 => assert_eq!(cayley_rotor_so16_vectors_f32(bad_f32, v.as_ptr(), 0.1, vin.as_ptr(), vout.as_mut_ptr(), ptr::null_mut()), -1),
            5 => assert_eq!(cayley_rotor_so16_vectors_f32(u.as_ptr(), v.as_ptr(), non_finite_f32(), vin.as_ptr(), vout.as_mut_ptr(), ptr::null_mut()), -1),
            _ => {}
        }
    }
}

/// Symbol 8: `compute_spatial_mad_floor_256_c`
#[kani::proof]
#[kani::unwind(2)]
fn kani_c_abi_08_compute_spatial_mad_floor_256_c_guards() {
    let sample = [1.0f32; 4];
    let bad_f32 = (FAKE_ALIGNED_BASE + 1) as *const f32;
    let case: u8 = kani::any();
    unsafe {
        match case {
            0 => assert_eq!(compute_spatial_mad_floor_256_c(ptr::null(), ptr::null(), kani::any()), 0.0f32),
            1 => assert_eq!(compute_spatial_mad_floor_256_c(bad_f32, ptr::null(), 4), 0.0f32),
            2 => assert_eq!(compute_spatial_mad_floor_256_c(sample.as_ptr(), ptr::null(), 0), 0.0f32),
            3 => assert_eq!(compute_spatial_mad_floor_256_c(sample.as_ptr(), ptr::null(), usize::MAX), 0.0f32),
            _ => {}
        }
    }
}

/// Symbols 9 & 10: `beltrami_morse_gate_f32` and `morse_innovation_gate_f32`
#[kani::proof]
#[kani::unwind(2)]
fn kani_c_abi_09_10_beltrami_morse_gate_guards() {
    let frame = [0.0f32; 16];
    let mut sal = [0.0f32; 16];
    let mut floor = 0.0f32;
    let bad_f32 = (FAKE_ALIGNED_BASE + 1) as *const f32;
    let case: u8 = kani::any();
    unsafe {
        match case {
            0 => assert_eq!(beltrami_morse_gate_f32(ptr::null(), ptr::null(), ptr::null(), 4, 4, sal.as_mut_ptr(), ptr::null_mut(), &mut floor), -1),
            1 => assert_eq!(beltrami_morse_gate_f32(bad_f32, ptr::null(), ptr::null(), 4, 4, sal.as_mut_ptr(), ptr::null_mut(), &mut floor), -1),
            2 => assert_eq!(beltrami_morse_gate_f32(frame.as_ptr(), ptr::null(), ptr::null(), 0, 4, sal.as_mut_ptr(), ptr::null_mut(), &mut floor), -1),
            3 => assert_eq!(beltrami_morse_gate_f32(frame.as_ptr(), ptr::null(), ptr::null(), 4, 0, sal.as_mut_ptr(), ptr::null_mut(), &mut floor), -1),
            4 => assert_eq!(beltrami_morse_gate_f32(frame.as_ptr(), ptr::null(), ptr::null(), u32::MAX, 4, sal.as_mut_ptr(), ptr::null_mut(), &mut floor), -1),
            5 => assert_eq!(beltrami_morse_gate_f32(sal.as_ptr(), ptr::null(), ptr::null(), 4, 4, sal.as_mut_ptr(), ptr::null_mut(), &mut floor), -1),
            6 => assert_eq!(morse_innovation_gate_f32(ptr::null(), ptr::null(), ptr::null(), 4, 4, sal.as_mut_ptr(), ptr::null_mut(), &mut floor), -1),
            7 => assert_eq!(morse_innovation_gate_f32(sal.as_ptr(), ptr::null(), ptr::null(), 4, 4, sal.as_mut_ptr(), ptr::null_mut(), &mut floor), -1),
            _ => {}
        }
    }
}

/// Symbol 11: `morse_gate_step_1d_f32`
#[kani::proof]
#[kani::unwind(2)]
fn kani_c_abi_11_morse_gate_step_1d_f32_guards() {
    let mut gate = TriadMorseState::default();
    let dt: u64 = kani::any();
    let bad_gate = (FAKE_ALIGNED_BASE + 1) as *mut TriadMorseState;
    let case: u8 = kani::any();
    unsafe {
        match case {
            0 => assert_eq!(morse_gate_step_1d_f32(ptr::null_mut(), 1.0, dt), -1),
            1 => assert_eq!(morse_gate_step_1d_f32(bad_gate, 1.0, dt), -1),
            2 => assert_eq!(morse_gate_step_1d_f32(&mut gate, non_finite_f32(), dt), -1),
            3 => assert_eq!(morse_gate_step_1d_f32(&mut gate, 1.0, dt), 0),
            _ => {}
        }
    }
}

/// Symbols 12 & 13: `kelvin_mandel_so6_rotor_f32` and `anisotropic_stiffness_rotor_f32`
#[kani::proof]
#[kani::unwind(2)]
fn kani_c_abi_12_13_kelvin_mandel_so6_rotor_f32_guards() {
    let r = [0.0f32; 9];
    let c = [0.0f32; 36];
    let bad_f32 = (FAKE_ALIGNED_BASE + 1) as *const f32;
    let case: u8 = kani::any();
    unsafe {
        match case {
            0 => assert_eq!(kelvin_mandel_so6_rotor_f32(ptr::null(), c.as_ptr(), ptr::null_mut(), ptr::null_mut(), ptr::null_mut()), -1),
            1 => assert_eq!(kelvin_mandel_so6_rotor_f32(r.as_ptr(), ptr::null(), ptr::null_mut(), ptr::null_mut(), ptr::null_mut()), -1),
            2 => assert_eq!(kelvin_mandel_so6_rotor_f32(bad_f32, c.as_ptr(), ptr::null_mut(), ptr::null_mut(), ptr::null_mut()), -1),
            3 => assert_eq!(anisotropic_stiffness_rotor_f32(ptr::null(), c.as_ptr(), ptr::null_mut(), ptr::null_mut(), ptr::null_mut()), -1),
            4 => assert_eq!(anisotropic_stiffness_rotor_f32(r.as_ptr(), ptr::null(), ptr::null_mut(), ptr::null_mut(), ptr::null_mut()), -1),
            _ => {}
        }
    }
}

/// Symbols 14, 15, 16: `kelvin_mandel_so6_rotor_f64`, `anisotropic_stiffness_rotor_f64`, `rotate_stiffness_so6_f64`
#[kani::proof]
#[kani::unwind(2)]
fn kani_c_abi_14_15_16_so6_rotor_f64_guards() {
    let r = [0.0f64; 9];
    let m = [0.0f64; 36];
    let c = [0.0f64; 36];
    let mut out = [0.0f64; 36];
    let bad_f64 = (FAKE_ALIGNED_BASE + 4) as *const f64;
    let case: u8 = kani::any();
    unsafe {
        match case {
            0 => assert_eq!(kelvin_mandel_so6_rotor_f64(ptr::null(), c.as_ptr(), ptr::null_mut(), ptr::null_mut(), ptr::null_mut()), -1),
            1 => assert_eq!(kelvin_mandel_so6_rotor_f64(bad_f64, c.as_ptr(), ptr::null_mut(), ptr::null_mut(), ptr::null_mut()), -1),
            2 => assert_eq!(anisotropic_stiffness_rotor_f64(r.as_ptr(), ptr::null(), ptr::null_mut(), ptr::null_mut(), ptr::null_mut()), -1),
            3 => assert_eq!(rotate_stiffness_so6_f64(ptr::null(), c.as_ptr(), out.as_mut_ptr(), ptr::null_mut()), -1),
            4 => assert_eq!(rotate_stiffness_so6_f64(m.as_ptr(), ptr::null(), out.as_mut_ptr(), ptr::null_mut()), -1),
            5 => assert_eq!(rotate_stiffness_so6_f64(m.as_ptr(), c.as_ptr(), ptr::null_mut(), ptr::null_mut()), -1),
            6 => assert_eq!(rotate_stiffness_so6_f64(bad_f64, c.as_ptr(), out.as_mut_ptr(), ptr::null_mut()), -1),
            _ => {}
        }
    }
}

/// Symbols 17 & 18: `contact_sheaf_se2_step_f32` and `rigid_contact_coboundary_solver_f32`
#[kani::proof]
#[kani::unwind(2)]
fn kani_c_abi_17_18_contact_sheaf_se2_step_guards() {
    let mut nodes = [TriadContactNode::default(); 2];
    let edges = [TriadContactEdge::default(); 2];
    let case: u8 = kani::any();
    unsafe {
        match case {
            0 => assert_eq!(contact_sheaf_se2_step_f32(ptr::null_mut(), 2, edges.as_ptr(), 1, 0, 1.0, 0.0, ptr::null_mut(), ptr::null_mut()), -1),
            1 => assert_eq!(contact_sheaf_se2_step_f32(nodes.as_mut_ptr(), 2, ptr::null(), 1, 0, 1.0, 0.0, ptr::null_mut(), ptr::null_mut()), -1),
            2 => assert_eq!(contact_sheaf_se2_step_f32(nodes.as_mut_ptr(), 2, edges.as_ptr(), 0, 0, non_finite_f32(), 0.0, ptr::null_mut(), ptr::null_mut()), -1),
            3 => assert_eq!(contact_sheaf_se2_step_f32(nodes.as_mut_ptr(), 2, edges.as_ptr(), 0, 0, 0.0, non_finite_f32(), ptr::null_mut(), ptr::null_mut()), -1),
            4 => assert_eq!(contact_sheaf_se2_step_f32(nodes.as_mut_ptr(), 0, edges.as_ptr(), 0, 0, 1.0, 0.0, ptr::null_mut(), ptr::null_mut()), -1),
            5 => assert_eq!(contact_sheaf_se2_step_f32(nodes.as_mut_ptr(), MAX_CONTACT_NODES as u32 + 1, edges.as_ptr(), 0, 0, 1.0, 0.0, ptr::null_mut(), ptr::null_mut()), -1),
            6 => assert_eq!(contact_sheaf_se2_step_f32(nodes.as_mut_ptr(), 2, nodes.as_ptr() as *const TriadContactEdge, 1, 0, 1.0, 0.0, ptr::null_mut(), ptr::null_mut()), -1),
            7 => assert_eq!(rigid_contact_coboundary_solver_f32(ptr::null_mut(), 2, edges.as_ptr(), 1, 0, 1.0, 0.0, ptr::null_mut(), ptr::null_mut()), -1),
            _ => {}
        }
    }
}

/// Symbol 19: `continuity_clutter_filter_f32`
#[kani::proof]
#[kani::unwind(2)]
fn kani_c_abi_19_continuity_clutter_filter_f32_guards() {
    let cur = [0.0f32; 4];
    let prev = [0.0f32; 4];
    let mut clock = [0u8; 4];
    let mut nope = [0u8; 4];
    let bad_f32 = (FAKE_ALIGNED_BASE + 1) as *const f32;
    let case: u8 = kani::any();
    unsafe {
        match case {
            0 => assert_eq!(continuity_clutter_filter_f32(ptr::null(), prev.as_ptr(), clock.as_mut_ptr(), nope.as_mut_ptr(), 4, 0.1), -1),
            1 => assert_eq!(continuity_clutter_filter_f32(cur.as_ptr(), ptr::null(), clock.as_mut_ptr(), nope.as_mut_ptr(), 4, 0.1), -1),
            2 => assert_eq!(continuity_clutter_filter_f32(bad_f32, prev.as_ptr(), clock.as_mut_ptr(), nope.as_mut_ptr(), 4, 0.1), -1),
            3 => assert_eq!(continuity_clutter_filter_f32(cur.as_ptr(), prev.as_ptr(), clock.as_mut_ptr(), nope.as_mut_ptr(), 0, 0.1), -1),
            4 => assert_eq!(continuity_clutter_filter_f32(cur.as_ptr(), prev.as_ptr(), clock.as_mut_ptr(), nope.as_mut_ptr(), 4, non_finite_f32()), -1),
            5 => assert_eq!(continuity_clutter_filter_f32(cur.as_ptr(), prev.as_ptr(), clock.as_mut_ptr(), nope.as_mut_ptr(), usize::MAX, 0.1), -1),
            6 => assert_eq!(continuity_clutter_filter_f32(cur.as_ptr(), prev.as_ptr(), clock.as_mut_ptr(), clock.as_mut_ptr(), 4, 0.1), -1),
            _ => {}
        }
    }
}

/// Symbols 20, 24, 25, 26, 28, 29: Arena metadata, global pointer, and atomic lock/unlock protocol
#[kani::proof]
#[kani::unwind(2)]
fn kani_c_abi_20_24_25_26_28_29_arena_meta_and_lock() {
    assert_eq!(triad_arena_size_bytes(), 894_912);
    assert_eq!(triad_arena_align_bytes(), 64);

    let g1 = triad_arena_global();
    let g2 = triad_universal_arena_global();
    assert!(!g1.is_null());
    assert_eq!(g1, g2);
    assert_eq!((g1 as usize) % 64, 0);

    let locked = triad_arena_global_try_lock();
    assert_eq!(locked, g1);
    assert!(triad_arena_global_try_lock().is_null());
    assert_eq!(triad_arena_global_unlock(ptr::null_mut()), -1);
    assert_eq!(triad_arena_global_unlock(misaligned_arena_ptr()), -1);
    assert_eq!(triad_arena_global_unlock(locked), 0);
    assert_eq!(triad_arena_global_unlock(locked), -1);
}

/// Symbols 21 & 27: `triad_arena_init` and `triad_arena_init_checked`
#[kani::proof]
#[kani::unwind(2)]
fn kani_c_abi_21_27_arena_init_guards() {
    // Prove every symbolic misaligned offset in 1..64 fails the 64-byte alignment check.
    let bad_p = misaligned_arena_ptr();
    assert_ne!((bad_p as usize) % 64, 0);

    let case: u8 = kani::any();
    unsafe {
        match case {
            0 => triad_arena_init(ptr::null_mut()),
            1 => triad_arena_init((FAKE_ALIGNED_BASE + 1) as *mut TriadUniversalArena),
            2 => triad_arena_init((FAKE_ALIGNED_BASE + 32) as *mut TriadUniversalArena),
            3 => triad_arena_init((FAKE_ALIGNED_BASE + 63) as *mut TriadUniversalArena),
            4 => assert_eq!(triad_arena_init_checked(ptr::null_mut(), ARENA_BYTES), -1),
            5 => assert_eq!(triad_arena_init_checked((FAKE_ALIGNED_BASE + 1) as *mut TriadUniversalArena, ARENA_BYTES), -1),
            6 => assert_eq!(triad_arena_init_checked(FAKE_ALIGNED_BASE as *mut TriadUniversalArena, 0), -1),
            7 => assert_eq!(triad_arena_init_checked(FAKE_ALIGNED_BASE as *mut TriadUniversalArena, ARENA_BYTES - 1), -1),
            _ => {}
        }
    }
}

/// Symbols 22 & 23: `triad_arena_reset` and `triad_arena_step`
#[kani::proof]
#[kani::unwind(2)]
fn kani_c_abi_22_23_arena_reset_and_step_guards() {
    let case: u8 = kani::any();
    unsafe {
        match case {
            0 => triad_arena_reset(ptr::null_mut()),
            1 => triad_arena_reset(misaligned_arena_ptr()),
            2 => triad_arena_step(ptr::null_mut()),
            3 => triad_arena_step(misaligned_arena_ptr()),
            _ => {}
        }
    }
}

/// Symbols 30 & 31: `triad_inv_normal_cdf_f32` and `triad_inv_normal_cdf_f64`
#[kani::proof]
#[kani::unwind(8)]
fn kani_c_abi_30_31_inv_normal_cdf_guards() {
    assert!(triad_inv_normal_cdf_f32(f32::NAN).is_nan());
    assert!(triad_inv_normal_cdf_f32(f32::INFINITY).is_nan());
    assert!(triad_inv_normal_cdf_f32(f32::NEG_INFINITY).is_nan());
    assert!(triad_inv_normal_cdf_f32(0.5).is_finite());

    assert!(triad_inv_normal_cdf_f64(f64::NAN).is_nan());
    assert!(triad_inv_normal_cdf_f64(f64::INFINITY).is_nan());
    assert!(triad_inv_normal_cdf_f64(f64::NEG_INFINITY).is_nan());
    assert!(triad_inv_normal_cdf_f64(0.5).is_finite());
}

/// Symbol 32: `triad_morse_gate_step_1d_batch_f32`
#[kani::proof]
#[kani::unwind(2)]
fn kani_c_abi_32_morse_batch_guards() {
    let mut gate = TriadMorseState::default();
    let obs = [1.0f32; 2];
    let mut out = [0i32; 2];
    let bad_gate = (FAKE_ALIGNED_BASE + 1) as *mut TriadMorseState;
    let case: u8 = kani::any();
    unsafe {
        match case {
            0 => assert_eq!(triad_morse_gate_step_1d_batch_f32(ptr::null_mut(), obs.as_ptr(), ptr::null(), 2, out.as_mut_ptr()), -1),
            1 => assert_eq!(triad_morse_gate_step_1d_batch_f32(bad_gate, obs.as_ptr(), ptr::null(), 2, out.as_mut_ptr()), -1),
            2 => assert_eq!(triad_morse_gate_step_1d_batch_f32(&mut gate, ptr::null(), ptr::null(), 0, ptr::null_mut()), 0),
            3 => assert_eq!(triad_morse_gate_step_1d_batch_f32(&mut gate, ptr::null(), ptr::null(), 1, ptr::null_mut()), -1),
            4 => assert_eq!(triad_morse_gate_step_1d_batch_f32(&mut gate, obs.as_ptr(), ptr::null(), usize::MAX, out.as_mut_ptr()), -1),
            5 => assert_eq!(triad_morse_gate_step_1d_batch_f32(&mut gate, obs.as_ptr(), ptr::null(), 2, obs.as_ptr() as *mut i32), -1),
            _ => {}
        }
    }
}

/// Symbols 33 & 34: `pathion_q88_mul` and `pathion_q88_batch_mul`
#[kani::proof]
#[kani::unwind(2)]
fn kani_c_abi_33_34_pathion_q88_guards() {
    let a = [PathionQ88::one(); 2];
    let b = [PathionQ88::one(); 2];
    let mut out = [PathionQ88::zero(); 2];
    let mut buf = [PathionQ88::zero(); 3];
    let case: u8 = kani::any();
    unsafe {
        match case {
            0 => assert_eq!(pathion_q88_mul(ptr::null(), &b[0], PATHION_Q88_SATURATING, &mut out[0]), -1),
            1 => assert_eq!(pathion_q88_mul(&a[0], ptr::null(), PATHION_Q88_SATURATING, &mut out[0]), -1),
            2 => assert_eq!(pathion_q88_mul(&a[0], &b[0], PATHION_Q88_SATURATING, ptr::null_mut()), -1),
            3 => assert_eq!(pathion_q88_mul(misaligned_pathion_ptr(), &b[0], PATHION_Q88_SATURATING, &mut out[0]), -1),
            4 => {
                let mode: u32 = kani::any();
                kani::assume(mode != PATHION_Q88_SATURATING && mode != PATHION_Q88_WRAPPING);
                assert_eq!(pathion_q88_mul(&a[0], &b[0], mode, &mut out[0]), -1);
            }
            5 => assert_eq!(pathion_q88_batch_mul(ptr::null(), ptr::null(), 0, PATHION_Q88_SATURATING, ptr::null_mut()), 0),
            6 => assert_eq!(pathion_q88_batch_mul(ptr::null(), b.as_ptr(), 1, PATHION_Q88_SATURATING, out.as_mut_ptr()), -1),
            7 => assert_eq!(pathion_q88_batch_mul(misaligned_pathion_ptr(), b.as_ptr(), 1, PATHION_Q88_SATURATING, out.as_mut_ptr()), -1),
            8 => assert_eq!(pathion_q88_batch_mul(a.as_ptr(), b.as_ptr(), usize::MAX, PATHION_Q88_SATURATING, out.as_mut_ptr()), -1),
            9 => assert_eq!(pathion_q88_batch_mul(buf.as_ptr(), b.as_ptr(), 2, PATHION_Q88_SATURATING, buf.as_mut_ptr().add(1)), -1),
            _ => {}
        }
    }
}
