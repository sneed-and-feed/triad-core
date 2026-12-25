//! Isolated Quad-SIMD leaf kernels (`AVX2+FMA`, `SSE2`, `AArch64 NEON`, `WASM32 SIMD128`, and scalar fallback).
//!
//! Every entry point exposed by this module accepts safe Rust types (scalars, fixed-size arrays, or
//! bounds-validated slices) so that [`crate::safe_core`] (`#![forbid(unsafe_code)]`) can invoke
//! hardware-accelerated leaf loops without containing a single `unsafe` block.
//!
//! Under Miri (`#[cfg(any(miri, kani))]`), only operations unsupported by Miri (such as x86_64 `__cpuid`
//! inline assembly) fall back to the scalar path so all pointer and slice accesses remain fully
//! checked for UB.

use crate::safe_core::abs_f32;

// ============================================================================
// Runtime x86_64 AVX2 + FMA Capability Detection (#![no_std] Atomic-Cached)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn has_avx2_fma() -> bool {
    #[cfg(any(miri, kani))]
    {
        // Miri does not support inline assembly used by `core::arch::x86_64::__cpuid`.
        false
    }
    #[cfg(all(not(any(miri, kani)), target_feature = "avx2", target_feature = "fma"))]
    {
        true
    }
    #[cfg(all(not(any(miri, kani)), not(all(target_feature = "avx2", target_feature = "fma"))))]
    {
        use core::sync::atomic::{AtomicU8, Ordering};
        // 0 = unprobed, 1 = unavailable, 2 = AVX2+FMA+OS_YMM available
        static AVX2_FMA_CACHE: AtomicU8 = AtomicU8::new(0);
        let state = AVX2_FMA_CACHE.load(Ordering::Relaxed);
        if state != 0 {
            return state == 2;
        }
        // SAFETY: CPUID + XGETBV probe checks leaf availability and OSXSAVE before reading XCR0.
        let supported = unsafe { probe_avx2_fma_cpuid() };
        let encoded = if supported { 2u8 } else { 1u8 };
        AVX2_FMA_CACHE.store(encoded, Ordering::Relaxed);
        supported
    }
}

#[cfg(all(
    target_arch = "x86_64",
    not(any(miri, kani)),
    not(all(target_feature = "avx2", target_feature = "fma"))
))]
#[target_feature(enable = "xsave")]
unsafe fn read_xcr0() -> u64 {
    core::arch::x86_64::_xgetbv(0)
}

#[cfg(all(
    target_arch = "x86_64",
    not(any(miri, kani)),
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
    // Verify OS saves/restores both XMM (bit 1) and YMM (bit 2) registers across context switches.
    let xcr0 = read_xcr0();
    if (xcr0 & 0b110) != 0b110 {
        return false;
    }
    let leaf7 = __cpuid_count(7, 0);
    (leaf7.ebx & (1 << 5)) != 0
}

// ============================================================================
// Hardware Square-Root Leaves
// ============================================================================

/// IEEE-754 `#![no_std]` square root in `f32` (SSE2 / NEON / WASM32 SIMD128 / Scalar).
#[inline(always)]
pub fn fast_sqrt(x: f32) -> f32 {
    if x <= 0.0 {
        return 0.0;
    }
    if !x.is_finite() {
        return x;
    }
    #[cfg(all(not(kani), target_arch = "x86_64", target_feature = "sse2"))]
    // SAFETY: `sse2` target feature is statically enabled.
    unsafe {
        use core::arch::x86_64::*;
        _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(x)))
    }
    #[cfg(all(not(kani), target_arch = "aarch64", target_feature = "neon"))]
    // SAFETY: `neon` target feature is statically enabled on AArch64.
    unsafe {
        use core::arch::aarch64::*;
        vgetq_lane_f32::<0>(vsqrtq_f32(vdupq_n_f32(x)))
    }
    #[cfg(all(not(kani), target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        f32x4_extract_lane::<0>(f32x4_sqrt(f32x4_splat(x)))
    }
    #[cfg(any(
        kani,
        not(any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128")
        ))
    ))]
    {
        crate::safe_core::fast_sqrt_scalar_f32(x)
    }
}

/// IEEE-754 `#![no_std]` square root in `f64` (SSE2 / NEON / WASM32 SIMD128 / Scalar).
#[inline(always)]
pub fn fast_sqrt_f64(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if !x.is_finite() {
        return x;
    }
    #[cfg(all(not(kani), target_arch = "x86_64", target_feature = "sse2"))]
    // SAFETY: `sse2` target feature is statically enabled.
    unsafe {
        use core::arch::x86_64::*;
        _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(x)))
    }
    #[cfg(all(not(kani), target_arch = "aarch64", target_feature = "neon"))]
    // SAFETY: `neon` target feature is statically enabled on AArch64.
    unsafe {
        use core::arch::aarch64::*;
        vgetq_lane_f64::<0>(vsqrtq_f64(vdupq_n_f64(x)))
    }
    #[cfg(all(not(kani), target_arch = "wasm32", target_feature = "simd128"))]
    {
        use core::arch::wasm32::*;
        f64x2_extract_lane::<0>(f64x2_sqrt(f64x2_splat(x)))
    }
    #[cfg(any(
        kani,
        not(any(
            all(target_arch = "x86_64", target_feature = "sse2"),
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128")
        ))
    ))]
    {
        crate::safe_core::fast_sqrt_scalar_f64(x)
    }
}

// ============================================================================
// 16-Element f32 Dot Product Leaf
// ============================================================================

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
    #[cfg(all(not(kani), target_arch = "x86_64"))]
    {
        if has_avx2_fma() {
            // SAFETY: `has_avx2_fma()` verified AVX2+FMA+OSXSAVE; `a` and `b` are `[f32; 16]`.
            return unsafe { simd_dot_16_avx2_fma(a, b) };
        }
        #[cfg(target_feature = "sse2")]
        // SAFETY: `sse2` is statically enabled; `a` and `b` have 16 elements so offsets 0,4,8,12 are in bounds.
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
    #[cfg(all(not(kani), target_arch = "aarch64", target_feature = "neon"))]
    // SAFETY: `neon` is statically enabled; `a` and `b` have 16 elements.
    unsafe {
        use core::arch::aarch64::*;
        let p0 = vmulq_f32(vld1q_f32(a.as_ptr()), vld1q_f32(b.as_ptr()));
        let acc1 = vfmaq_f32(p0, vld1q_f32(a.as_ptr().add(4)), vld1q_f32(b.as_ptr().add(4)));
        let p2 = vmulq_f32(vld1q_f32(a.as_ptr().add(8)), vld1q_f32(b.as_ptr().add(8)));
        let acc2 = vfmaq_f32(p2, vld1q_f32(a.as_ptr().add(12)), vld1q_f32(b.as_ptr().add(12)));
        vaddvq_f32(vaddq_f32(acc1, acc2))
    }
    #[cfg(all(not(kani), target_arch = "wasm32", target_feature = "simd128"))]
    // SAFETY: `simd128` is statically enabled; `a` and `b` have 16 elements (`v128_load` supports unaligned).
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
    #[cfg(any(
        kani,
        not(any(
            target_arch = "x86_64",
            all(target_arch = "aarch64", target_feature = "neon"),
            all(target_arch = "wasm32", target_feature = "simd128")
        ))
    ))]
    {
        simd_dot_16_scalar(a, b)
    }
}

// ============================================================================
// Beltrami 2D Interior Sobel-Curl + Glare Washout SIMD Leaf
// ============================================================================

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

/// Safe slice-bounded SIMD leaf evaluating interior row pixels `x in x_start..x_end`
/// (`1 <= x_start <= x_end`), writing salience to `out[x - out_offset_sub]` and washout flags
/// to `washout[x - out_offset_sub]`.
#[inline(always)]
pub(crate) fn beltrami_interior_span(
    frame: &[f32],
    rows: (usize, usize, usize),
    x_range: (usize, usize),
    mut out: Option<&mut [f32]>,
    out_offset_sub: usize,
    mut washout: Option<&mut [u8]>,
) {
    let (r0, r1, r2) = rows;
    let (mut x, x_end) = x_range;
    if x >= x_end {
        return;
    }

    // Validate all slice bounds once so the SIMD loops are provably in-bounds.
    debug_assert!(x >= 1);
    debug_assert!(x >= out_offset_sub);
    if x < 1 || x < out_offset_sub {
        return;
    }
    let Some(max_r0) = r0.checked_add(x_end) else {
        return;
    };
    let Some(max_r1) = r1.checked_add(x_end) else {
        return;
    };
    let Some(max_r2) = r2.checked_add(x_end) else {
        return;
    };
    if max_r0 >= frame.len() || max_r1 >= frame.len() || max_r2 >= frame.len() {
        return;
    }
    let out_req = x_end - out_offset_sub;
    if let Some(ref o) = out {
        if o.len() < out_req {
            return;
        }
    }
    if let Some(ref w) = washout {
        if w.len() < out_req {
            return;
        }
    }

    let grad_scale = 0.125f32;
    let sat_thresh = 0.85f32;
    let curv_thresh = 0.04f32;

    let frame_ptr = frame.as_ptr();
    let out_ptr = out
        .as_deref_mut()
        .map_or(core::ptr::null_mut(), |s| s.as_mut_ptr());
    let wash_ptr = washout
        .as_deref_mut()
        .map_or(core::ptr::null_mut(), |s| s.as_mut_ptr());

    #[cfg(all(not(kani), target_arch = "x86_64"))]
    {
        if has_avx2_fma() && x + 8 <= x_end {
            // SAFETY: Bounds verified above (`r{0,1,2} + x_end < frame.len()` and `x >= 1`,
            // output slices have length >= `x_end - out_offset_sub`), and AVX2+FMA verified.
            x = unsafe {
                beltrami_interior_span_avx2_fma(
                    frame_ptr,
                    rows,
                    (x, x_end),
                    out_ptr,
                    out_offset_sub,
                    wash_ptr,
                )
            };
        }
        #[cfg(target_feature = "sse2")]
        // SAFETY: Bounds verified above and `sse2` is statically enabled.
        unsafe {
            use core::arch::x86_64::*;
            let v_two = _mm_set1_ps(2.0f32);
            let v_scale = _mm_set1_ps(grad_scale);
            let v_sat = _mm_set1_ps(sat_thresh);
            let v_curv = _mm_set1_ps(curv_thresh);
            let v_abs_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff));
            let v_inf = _mm_set1_ps(f32::INFINITY);

            while x + 4 <= x_end {
                let p00 = _mm_loadu_ps(frame_ptr.add(r0 + x - 1));
                let p01 = _mm_loadu_ps(frame_ptr.add(r0 + x));
                let p02 = _mm_loadu_ps(frame_ptr.add(r0 + x + 1));

                let p10 = _mm_loadu_ps(frame_ptr.add(r1 + x - 1));
                let p11 = _mm_loadu_ps(frame_ptr.add(r1 + x));
                let p12 = _mm_loadu_ps(frame_ptr.add(r1 + x + 1));

                let p20 = _mm_loadu_ps(frame_ptr.add(r2 + x - 1));
                let p21 = _mm_loadu_ps(frame_ptr.add(r2 + x));
                let p22 = _mm_loadu_ps(frame_ptr.add(r2 + x + 1));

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

                if !out_ptr.is_null() {
                    _mm_storeu_ps(out_ptr.add(x - out_offset_sub), sal);
                }
                if !wash_ptr.is_null() {
                    let mask_bits = _mm_movemask_ps(is_wash);
                    if mask_bits != 0 {
                        for lane in 0..4 {
                            if (mask_bits & (1 << lane)) != 0 {
                                *wash_ptr.add(x - out_offset_sub + lane) = 1;
                            }
                        }
                    }
                }
                x += 4;
            }
        }
    }

    #[cfg(all(not(kani), target_arch = "aarch64", target_feature = "neon"))]
    // SAFETY: Bounds verified above and `neon` is statically enabled.
    unsafe {
        use core::arch::aarch64::*;
        let v_two = vdupq_n_f32(2.0f32);
        let v_scale = vdupq_n_f32(grad_scale);
        let v_sat = vdupq_n_f32(sat_thresh);
        let v_curv = vdupq_n_f32(curv_thresh);
        let v_inf = vdupq_n_f32(f32::INFINITY);

        while x + 4 <= x_end {
            let p00 = vld1q_f32(frame_ptr.add(r0 + x - 1));
            let p01 = vld1q_f32(frame_ptr.add(r0 + x));
            let p02 = vld1q_f32(frame_ptr.add(r0 + x + 1));

            let p10 = vld1q_f32(frame_ptr.add(r1 + x - 1));
            let p11 = vld1q_f32(frame_ptr.add(r1 + x));
            let p12 = vld1q_f32(frame_ptr.add(r1 + x + 1));

            let p20 = vld1q_f32(frame_ptr.add(r2 + x - 1));
            let p21 = vld1q_f32(frame_ptr.add(r2 + x));
            let p22 = vld1q_f32(frame_ptr.add(r2 + x + 1));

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

            if !out_ptr.is_null() {
                vst1q_f32(out_ptr.add(x - out_offset_sub), sal);
            }
            if !wash_ptr.is_null() {
                let dst = wash_ptr.add(x - out_offset_sub);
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

    #[cfg(all(not(kani), target_arch = "wasm32", target_feature = "simd128"))]
    // SAFETY: Bounds verified above and `simd128` is statically enabled.
    unsafe {
        use core::arch::wasm32::*;
        let v_two = f32x4_splat(2.0f32);
        let v_scale = f32x4_splat(grad_scale);
        let v_sat = f32x4_splat(sat_thresh);
        let v_curv = f32x4_splat(curv_thresh);
        let v_inf = f32x4_splat(f32::INFINITY);

        while x + 4 <= x_end {
            let p00 = v128_load(frame_ptr.add(r0 + x - 1) as *const v128);
            let p01 = v128_load(frame_ptr.add(r0 + x) as *const v128);
            let p02 = v128_load(frame_ptr.add(r0 + x + 1) as *const v128);

            let p10 = v128_load(frame_ptr.add(r1 + x - 1) as *const v128);
            let p11 = v128_load(frame_ptr.add(r1 + x) as *const v128);
            let p12 = v128_load(frame_ptr.add(r1 + x + 1) as *const v128);

            let p20 = v128_load(frame_ptr.add(r2 + x - 1) as *const v128);
            let p21 = v128_load(frame_ptr.add(r2 + x) as *const v128);
            let p22 = v128_load(frame_ptr.add(r2 + x + 1) as *const v128);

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

            if !out_ptr.is_null() {
                v128_store(out_ptr.add(x - out_offset_sub) as *mut v128, sal);
            }
            if !wash_ptr.is_null() {
                let mask_bits = i32x4_bitmask(is_wash);
                if mask_bits != 0 {
                    for lane in 0..4 {
                        if (mask_bits & (1 << lane)) != 0 {
                            *wash_ptr.add(x - out_offset_sub + lane) = 1;
                        }
                    }
                }
            }
            x += 4;
        }
    }

    let _ = (frame_ptr, out_ptr, wash_ptr);

    // Safe scalar tail
    while x < x_end {
        let p00 = frame[r0 + x - 1];
        let p01 = frame[r0 + x];
        let p02 = frame[r0 + x + 1];

        let p10 = frame[r1 + x - 1];
        let p11 = frame[r1 + x];
        let p12 = frame[r1 + x + 1];

        let p20 = frame[r2 + x - 1];
        let p21 = frame[r2 + x];
        let p22 = frame[r2 + x + 1];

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
            if let Some(ref mut w_buf) = washout {
                w_buf[x - out_offset_sub] = 1;
            }
        }
        if let Some(ref mut o_buf) = out {
            o_buf[x - out_offset_sub] = sal;
        }
        x += 1;
    }
}

// ============================================================================
// Spike Thresholding SIMD Leaf
// ============================================================================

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

/// Safe slice-bounded SIMD leaf thresholding `sal > mad_floor` with optional temporal innovation
/// and clutter mask filtering.
#[inline]
pub(crate) fn write_spike_span(
    sal: &[f32],
    curr: &[f32],
    prev: Option<&[f32]>,
    clock: Option<&[u8]>,
    spike_out: &mut [u8],
    mad_floor: f32,
) {
    let count = spike_out.len();
    if count == 0 || sal.len() < count || curr.len() < count {
        return;
    }
    if let Some(p) = prev {
        if p.len() < count {
            return;
        }
    }
    if let Some(c) = clock {
        if c.len() < count {
            return;
        }
    }

    if let Some(clock_slice) = clock {
        for idx in 0..count {
            let mut is_spike = sal[idx] > mad_floor && clock_slice[idx] == 0;
            if is_spike {
                if let Some(prev_slice) = prev {
                    let innov = abs_f32(curr[idx] - prev_slice[idx]);
                    if !innov.is_finite() || innov <= 1e-6f32 {
                        is_spike = false;
                    }
                }
            }
            spike_out[idx] = if is_spike { 1 } else { 0 };
        }
        return;
    }

    let sal_ptr = sal.as_ptr();
    let curr_ptr = curr.as_ptr();
    let prev_ptr = prev.map_or(core::ptr::null(), |s| s.as_ptr());
    let spike_ptr = spike_out.as_mut_ptr();
    let mut idx = 0usize;

    #[cfg(all(not(kani), target_arch = "x86_64"))]
    {
        if has_avx2_fma() && count >= 8 {
            // SAFETY: Slice lengths >= `count` verified above and AVX2+FMA verified.
            idx = unsafe {
                threshold_spikes_avx2(
                    sal_ptr, curr_ptr, prev_ptr, spike_ptr, idx, count, mad_floor,
                )
            };
        }
        #[cfg(target_feature = "sse2")]
        if prev_ptr.is_null() {
            // SAFETY: Slice lengths >= `count` verified above and `sse2` is statically enabled.
            unsafe {
                use core::arch::x86_64::*;
                let v_floor = _mm_set1_ps(mad_floor);
                while idx + 4 <= count {
                    let s = _mm_loadu_ps(sal_ptr.add(idx));
                    let mask = _mm_movemask_ps(_mm_cmpgt_ps(s, v_floor));
                    *spike_ptr.add(idx) = (mask & 1) as u8;
                    *spike_ptr.add(idx + 1) = ((mask >> 1) & 1) as u8;
                    *spike_ptr.add(idx + 2) = ((mask >> 2) & 1) as u8;
                    *spike_ptr.add(idx + 3) = ((mask >> 3) & 1) as u8;
                    idx += 4;
                }
            }
        }
    }
    #[cfg(all(not(kani), target_arch = "aarch64", target_feature = "neon"))]
    if prev_ptr.is_null() {
        // SAFETY: Slice lengths >= `count` verified above and `neon` is statically enabled.
        unsafe {
            use core::arch::aarch64::*;
            let v_floor = vdupq_n_f32(mad_floor);
            while idx + 4 <= count {
                let s = vld1q_f32(sal_ptr.add(idx));
                let cmp = vcgtq_f32(s, v_floor);
                *spike_ptr.add(idx) = (vgetq_lane_u32::<0>(cmp) & 1) as u8;
                *spike_ptr.add(idx + 1) = (vgetq_lane_u32::<1>(cmp) & 1) as u8;
                *spike_ptr.add(idx + 2) = (vgetq_lane_u32::<2>(cmp) & 1) as u8;
                *spike_ptr.add(idx + 3) = (vgetq_lane_u32::<3>(cmp) & 1) as u8;
                idx += 4;
            }
        }
    }
    #[cfg(all(not(kani), target_arch = "wasm32", target_feature = "simd128"))]
    if prev_ptr.is_null() {
        // SAFETY: Slice lengths >= `count` verified above and `simd128` is statically enabled.
        unsafe {
            use core::arch::wasm32::*;
            let v_floor = f32x4_splat(mad_floor);
            while idx + 4 <= count {
                let s = v128_load(sal_ptr.add(idx) as *const v128);
                let mask = i32x4_bitmask(f32x4_gt(s, v_floor));
                *spike_ptr.add(idx) = mask & 1;
                *spike_ptr.add(idx + 1) = (mask >> 1) & 1;
                *spike_ptr.add(idx + 2) = (mask >> 2) & 1;
                *spike_ptr.add(idx + 3) = (mask >> 3) & 1;
                idx += 4;
            }
        }
    }

    let _ = (sal_ptr, curr_ptr, prev_ptr, spike_ptr);

    while idx < count {
        let mut is_spike = sal[idx] > mad_floor;
        if is_spike {
            if let Some(prev_slice) = prev {
                let innov = abs_f32(curr[idx] - prev_slice[idx]);
                if !innov.is_finite() || innov <= 1e-6f32 {
                    is_spike = false;
                }
            }
        }
        spike_out[idx] = if is_spike { 1 } else { 0 };
        idx += 1;
    }
}

// ============================================================================
// Continuity Clutter Separation H_clock (+) H_nope SIMD Leaf
// ============================================================================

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

/// Safe slice-bounded SIMD leaf partitioning `|current[i] - previous[i]| > threshold` into
/// `clock_mask` (`H_clock`) and `nope_mask` (`H_nope`).
#[inline]
pub(crate) fn continuity_clutter_span(
    current: &[f32],
    previous: &[f32],
    mut clock_mask: Option<&mut [u8]>,
    mut nope_mask: Option<&mut [u8]>,
    threshold: f32,
) {
    let count = current.len().min(previous.len());
    if count == 0 {
        return;
    }
    if let Some(ref cm) = clock_mask {
        if cm.len() < count {
            return;
        }
    }
    if let Some(ref nm) = nope_mask {
        if nm.len() < count {
            return;
        }
    }

    let cur_ptr = current.as_ptr();
    let prev_ptr = previous.as_ptr();
    let clock_ptr = clock_mask
        .as_deref_mut()
        .map_or(core::ptr::null_mut(), |s| s.as_mut_ptr());
    let nope_ptr = nope_mask
        .as_deref_mut()
        .map_or(core::ptr::null_mut(), |s| s.as_mut_ptr());
    let mut i = 0usize;

    #[cfg(all(not(kani), target_arch = "x86_64"))]
    {
        if has_avx2_fma() && count >= 8 {
            // SAFETY: Slice lengths >= `count` verified above and AVX2+FMA verified.
            i = unsafe {
                continuity_clutter_avx2(cur_ptr, prev_ptr, clock_ptr, nope_ptr, i, count, threshold)
            };
        }
        #[cfg(target_feature = "sse2")]
        // SAFETY: Slice lengths >= `count` verified above and `sse2` is statically enabled.
        unsafe {
            use core::arch::x86_64::*;
            let v_thresh = _mm_set1_ps(threshold);
            let v_abs_mask = _mm_castsi128_ps(_mm_set1_epi32(0x7fff_ffff));
            while i + 4 <= count {
                let cur = _mm_loadu_ps(cur_ptr.add(i));
                let prev = _mm_loadu_ps(prev_ptr.add(i));
                let diff = _mm_and_ps(_mm_sub_ps(cur, prev), v_abs_mask);
                let mask = _mm_movemask_ps(_mm_cmpgt_ps(diff, v_thresh));
                if !clock_ptr.is_null() {
                    *clock_ptr.add(i) = (mask & 1) as u8;
                    *clock_ptr.add(i + 1) = ((mask >> 1) & 1) as u8;
                    *clock_ptr.add(i + 2) = ((mask >> 2) & 1) as u8;
                    *clock_ptr.add(i + 3) = ((mask >> 3) & 1) as u8;
                }
                if !nope_ptr.is_null() {
                    *nope_ptr.add(i) = ((mask ^ 0xF) & 1) as u8;
                    *nope_ptr.add(i + 1) = (((mask ^ 0xF) >> 1) & 1) as u8;
                    *nope_ptr.add(i + 2) = (((mask ^ 0xF) >> 2) & 1) as u8;
                    *nope_ptr.add(i + 3) = (((mask ^ 0xF) >> 3) & 1) as u8;
                }
                i += 4;
            }
        }
    }
    #[cfg(all(not(kani), target_arch = "aarch64", target_feature = "neon"))]
    // SAFETY: Slice lengths >= `count` verified above and `neon` is statically enabled.
    unsafe {
        use core::arch::aarch64::*;
        let v_thresh = vdupq_n_f32(threshold);
        while i + 4 <= count {
            let cur = vld1q_f32(cur_ptr.add(i));
            let prev = vld1q_f32(prev_ptr.add(i));
            let diff = vabsq_f32(vsubq_f32(cur, prev));
            let cmp = vcgtq_f32(diff, v_thresh);
            let b0 = (vgetq_lane_u32::<0>(cmp) & 1) as u8;
            let b1 = (vgetq_lane_u32::<1>(cmp) & 1) as u8;
            let b2 = (vgetq_lane_u32::<2>(cmp) & 1) as u8;
            let b3 = (vgetq_lane_u32::<3>(cmp) & 1) as u8;
            if !clock_ptr.is_null() {
                *clock_ptr.add(i) = b0;
                *clock_ptr.add(i + 1) = b1;
                *clock_ptr.add(i + 2) = b2;
                *clock_ptr.add(i + 3) = b3;
            }
            if !nope_ptr.is_null() {
                *nope_ptr.add(i) = b0 ^ 1;
                *nope_ptr.add(i + 1) = b1 ^ 1;
                *nope_ptr.add(i + 2) = b2 ^ 1;
                *nope_ptr.add(i + 3) = b3 ^ 1;
            }
            i += 4;
        }
    }
    #[cfg(all(not(kani), target_arch = "wasm32", target_feature = "simd128"))]
    // SAFETY: Slice lengths >= `count` verified above and `simd128` is statically enabled.
    unsafe {
        use core::arch::wasm32::*;
        let v_thresh = f32x4_splat(threshold);
        while i + 4 <= count {
            let cur = v128_load(cur_ptr.add(i) as *const v128);
            let prev = v128_load(prev_ptr.add(i) as *const v128);
            let diff = f32x4_abs(f32x4_sub(cur, prev));
            let mask = i32x4_bitmask(f32x4_gt(diff, v_thresh));
            if !clock_ptr.is_null() {
                *clock_ptr.add(i) = mask & 1;
                *clock_ptr.add(i + 1) = (mask >> 1) & 1;
                *clock_ptr.add(i + 2) = (mask >> 2) & 1;
                *clock_ptr.add(i + 3) = (mask >> 3) & 1;
            }
            if !nope_ptr.is_null() {
                *nope_ptr.add(i) = (mask ^ 0xF) & 1;
                *nope_ptr.add(i + 1) = ((mask ^ 0xF) >> 1) & 1;
                *nope_ptr.add(i + 2) = ((mask ^ 0xF) >> 2) & 1;
                *nope_ptr.add(i + 3) = ((mask ^ 0xF) >> 3) & 1;
            }
            i += 4;
        }
    }

    let _ = (cur_ptr, prev_ptr, clock_ptr, nope_ptr);

    while i < count {
        let diff = abs_f32(current[i] - previous[i]);
        let is_clock = diff > threshold;
        if let Some(ref mut cm) = clock_mask {
            cm[i] = if is_clock { 1 } else { 0 };
        }
        if let Some(ref mut nm) = nope_mask {
            nm[i] = if !is_clock { 1 } else { 0 };
        }
        i += 1;
    }
}

// ============================================================================
// Bridge 2: Quad-SIMD 32D Cayley-Dickson Pathion Q8.8 Bilinear Accumulator
// ============================================================================

#[cfg(all(target_arch = "x86_64", not(any(miri, kani))))]
#[target_feature(enable = "avx2")]
unsafe fn pathion_q88_accum_avx2(
    a: &[i16; 32],
    b: &[i16; 32],
    signs: &[[i32; 32]; 32],
) -> [i64; 32] {
    use core::arch::x86_64::*;

    #[repr(C, align(32))]
    struct Perm8([[i32; 8]; 8]);
    static PERM8: Perm8 = Perm8([
        [0, 1, 2, 3, 4, 5, 6, 7],
        [1, 0, 3, 2, 5, 4, 7, 6],
        [2, 3, 0, 1, 6, 7, 4, 5],
        [3, 2, 1, 0, 7, 6, 5, 4],
        [4, 5, 6, 7, 0, 1, 2, 3],
        [5, 4, 7, 6, 1, 0, 3, 2],
        [6, 7, 4, 5, 2, 3, 0, 1],
        [7, 6, 5, 4, 3, 2, 1, 0],
    ]);

    let b_ptr = b.as_ptr() as *const __m128i;
    let b_chunks = [
        _mm256_cvtepi16_epi32(_mm_loadu_si128(b_ptr)),
        _mm256_cvtepi16_epi32(_mm_loadu_si128(b_ptr.add(1))),
        _mm256_cvtepi16_epi32(_mm_loadu_si128(b_ptr.add(2))),
        _mm256_cvtepi16_epi32(_mm_loadu_si128(b_ptr.add(3))),
    ];

    let mut acc = [_mm256_setzero_si256(); 8];

    for i in 0..32usize {
        let ai = a[i] as i32;
        if ai == 0 {
            continue;
        }
        let va = _mm256_set1_epi32(ai);
        let lane_xor = i & 7;
        let chunk_xor = i >> 3;
        let perm_idx = _mm256_load_si256(PERM8.0[lane_xor].as_ptr() as *const __m256i);
        let sign_row = signs[i].as_ptr();

        for c in 0..4usize {
            let src = b_chunks[c ^ chunk_xor];
            let b_perm = if lane_xor == 0 {
                src
            } else {
                _mm256_permutevar8x32_epi32(src, perm_idx)
            };
            let s_vec = _mm256_loadu_si256(sign_row.add(c * 8) as *const __m256i);
            let b_signed = _mm256_sign_epi32(b_perm, s_vec);
            let prod = _mm256_mullo_epi32(va, b_signed);

            let lo128 = _mm256_castsi256_si128(prod);
            let hi128 = _mm256_extracti128_si256(prod, 1);
            acc[c * 2] = _mm256_add_epi64(acc[c * 2], _mm256_cvtepi32_epi64(lo128));
            acc[c * 2 + 1] = _mm256_add_epi64(acc[c * 2 + 1], _mm256_cvtepi32_epi64(hi128));
        }
    }

    let mut out = [0i64; 32];
    let out_ptr = out.as_mut_ptr() as *mut __m256i;
    for (k, &vec) in acc.iter().enumerate() {
        _mm256_storeu_si256(out_ptr.add(k), vec);
    }
    out
}

/// Exact overflow-free `i64` bilinear accumulation for 32D Cayley-Dickson Pathion `Q8.8`
/// multiplication (`acc[k] = sum_i a[i] * signs[i][k] * b[i ^ k]`), dispatching to AVX2
/// on supported `x86_64` CPUs and portable exact scalar elsewhere (bit-identical everywhere).
#[inline]
pub(crate) fn pathion_q88_accum_i64(
    a: &[i16; 32],
    b: &[i16; 32],
    signs: &[[i32; 32]; 32],
) -> [i64; 32] {
    #[cfg(all(target_arch = "x86_64", not(any(miri, kani))))]
    {
        if has_avx2_fma() {
            // SAFETY: Fixed-size `[i16; 32]` & `[[i32; 32]; 32]` references and AVX2 verified.
            return unsafe { pathion_q88_accum_avx2(a, b, signs) };
        }
    }

    let mut acc = [0i64; 32];
    for i in 0..32usize {
        let ai = a[i] as i64;
        if ai == 0 {
            continue;
        }
        let srow = &signs[i];
        for k in 0..32usize {
            let bj = b[i ^ k] as i64;
            acc[k] += ai * (srow[k] as i64) * bj;
        }
    }
    acc
}
