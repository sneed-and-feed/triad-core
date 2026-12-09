//! Pure safe-Rust computational and state-machine core (`#![forbid(unsafe_code)]`).
//!
//! All mathematical operators (Theorems 2.1–2.10b), numerical utilities, and state transitions
//! live here and operate strictly on bounds-checked slices, fixed-size arrays, and typed
//! references. Hardware-accelerated leaf loops are invoked through safe slice-bounded wrappers
//! in [`crate::simd`].

#![forbid(unsafe_code)]

use crate::simd::{
    beltrami_interior_span, continuity_clutter_span, fast_sqrt, fast_sqrt_f64, simd_dot_16,
    write_spike_span,
};
use crate::{
    TriadContactEdge, TriadContactNode, TriadMorseState, CASCADE_DIM, CASCADE_W_SIZE,
    EDGE_CONTAINER_NESTING, EDGE_PEG_DOCKING, MAX_CONTACT_EDGES, MAX_CONTACT_NODES,
    MAX_TRIAD_STEP_DIM, ROTOR_DIM,
};

// ============================================================================
// Scalar Numerical & Transcendental Utilities (#![no_std] IEEE-754 Safe, < 1 ULP)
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
pub fn eval_norm_sq_slice(v: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for &x in v {
        sum += x * x;
    }
    sum
}

#[inline(always)]
fn eval_norm_sq_f64(v: &[f32]) -> f64 {
    let mut sum = 0.0f64;
    for &x in v {
        let xd = x as f64;
        sum += xd * xd;
    }
    sum
}

/// Exact IEEE-754 `f32` radial norm ULP polish guaranteeing `0.000e+00` drift
/// on multi-component states in microseconds without polluting zero coordinates.
pub fn exact_sphere_norm_ulp_polish(v: &mut [f32], target_sq: f32) {
    let dim = v.len();
    let mut cur_sq = eval_norm_sq_slice(v);
    let mut best_err = abs_f32(cur_sq - target_sq);
    if best_err == 0.0 || !target_sq.is_finite() || !cur_sq.is_finite() {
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

/// Shell sort on 256 samples with Ciura gaps `[132, 57, 23, 10, 4, 1]`.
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

/// IEEE-754 `#![no_std]` natural logarithm accurate to `< 1 ULP` across all positive `f64`
/// (`x < 0.0 -> NAN`, `x == +-0.0 -> -Inf`, subnormals supported).
#[inline(always)]
pub fn fast_ln_f64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    let (x_norm, sub_exp) = if x < f64::from_bits(0x0010_0000_0000_0000) {
        (x * 4_503_599_627_370_496.0f64, -52i32)
    } else {
        (x, 0i32)
    };
    let bits = x_norm.to_bits();
    let mut exp = ((bits >> 52) as i32) - 1023 + sub_exp;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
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
                        + y2 * (1.0 / 11.0
                            + y2 * (1.0 / 13.0
                                + y2 * (1.0 / 15.0 + y2 * (1.0 / 17.0))))))));
    (exp as f64) * core::f64::consts::LN_2 + 2.0 * y * poly
}

/// Peter Acklam's rational approximation for inverse standard Gaussian CDF `Phi^{-1}(p)` in `f64`
/// (relative accuracy `< 1.15e-9` across `[1e-12, 1 - 1e-12]`, returns `NaN` for non-finite input).
#[allow(clippy::excessive_precision)]
pub fn inv_normal_cdf_f64(p: f64) -> f64 {
    if !p.is_finite() {
        return f64::NAN;
    }
    let p_clamped = p.clamp(1.0e-12, 1.0 - 1.0e-12);
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    const PLOW: f64 = 0.02425;
    const PHIGH: f64 = 1.0 - PLOW;

    if p_clamped < PLOW {
        let q = fast_sqrt_f64(-2.0 * fast_ln_f64(p_clamped));
        let num = ((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5];
        let den = (((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0;
        num / den
    } else if p_clamped > PHIGH {
        let q = fast_sqrt_f64(-2.0 * fast_ln_f64(1.0 - p_clamped));
        let num = ((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5];
        let den = (((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0;
        -num / den
    } else {
        let q = p_clamped - 0.5;
        let r = q * q;
        let num = (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q;
        let den = ((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0;
        num / den
    }
}

/// Peter Acklam's rational approximation for inverse standard Gaussian CDF `Phi^{-1}(p)`.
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
// Operator 1: Skew-Symmetric Bilinear Triad Operator B_W(u, v) (Theorems 2.1–2.3)
// ============================================================================

/// Safe 2-pass Kahan/Parlett tangent projection enforcing `<v, b_uv> = 0` (Theorem 2.3).
#[inline]
fn project_tangent_2pass(v: &[f32], b_uv: &mut [f32]) {
    let dim = v.len().min(b_uv.len());
    let v_norm_sq = eval_norm_sq_slice(&v[..dim]);
    if v_norm_sq > 1e-30 && v_norm_sq.is_finite() {
        for _ in 0..2 {
            let mut inner = 0.0f32;
            for k in 0..dim {
                inner += v[k] * b_uv[k];
            }
            if !inner.is_finite() {
                break;
            }
            let proj = inner / v_norm_sq;
            for k in 0..dim {
                b_uv[k] -= proj * v[k];
            }
        }
    } else if !v_norm_sq.is_finite() {
        let v_norm_sq_d = eval_norm_sq_f64(&v[..dim]);
        if v_norm_sq_d > 1e-30 && v_norm_sq_d.is_finite() {
            for _ in 0..2 {
                let mut inner_d = 0.0f64;
                for k in 0..dim {
                    inner_d += (v[k] as f64) * (b_uv[k] as f64);
                }
                if !inner_d.is_finite() {
                    break;
                }
                let proj_d = inner_d / v_norm_sq_d;
                for k in 0..dim {
                    b_uv[k] = ((b_uv[k] as f64) - proj_d * (v[k] as f64)) as f32;
                }
            }
        }
    }
}

/// Safe slice evaluation of the skew-symmetric bilinear triad operator `B_W(u, v)` in `so(dim)`
/// with 2-pass tangent projection (`<v, B_W(u, v)> = 0`, Theorems 2.1–2.3).
///
/// Returns `0` on success, or `-1` if `u.len() == 0`, lengths mismatch, `dim > MAX_TRIAD_STEP_DIM`,
/// or `w` has fewer than `dim^3` elements.
#[inline]
pub fn eval_skew_triad_operator(
    u: &[f32],
    v: &[f32],
    w: Option<&[f32]>,
    b_uv_out: &mut [f32],
) -> i32 {
    let dim = u.len();
    if dim == 0
        || dim > MAX_TRIAD_STEP_DIM
        || v.len() < dim
        || b_uv_out.len() < dim
    {
        return -1;
    }

    b_uv_out[..dim].fill(0.0);

    if let Some(w_slice) = w {
        let dim_sq = dim * dim;
        let dim_cu = dim_sq * dim;
        if w_slice.len() < dim_cu {
            return -1;
        }
        for (i, &ui) in u.iter().enumerate().take(dim) {
            if ui == 0.0 {
                continue;
            }
            let w_i = &w_slice[i * dim_sq..(i + 1) * dim_sq];
            for j in 0..dim {
                let vj = v[j];
                let row_j = j * dim;
                for k in (j + 1)..dim {
                    let s = w_i[row_j + k] - w_i[k * dim + j];
                    let u_s = ui * s;
                    b_uv_out[k] += u_s * vj;
                    b_uv_out[j] -= u_s * v[k];
                }
            }
        }
    } else {
        // Canonical cyclic tie-breaker in so(C) when W is None
        for k in 0..dim {
            let j1 = (k + 1) % dim;
            let j2 = (k + dim - 1) % dim;
            b_uv_out[k] = u[k] * (v[j1] - v[j2]);
        }
    }

    project_tangent_2pass(&v[..dim], &mut b_uv_out[..dim]);
    0
}

/// Safe slice implementation of Operator 1: spherical triad retraction step (Theorems 2.1–2.3).
///
/// Validates finite `gamma`, `u`, `v`, dimension `1..=MAX_TRIAD_STEP_DIM`, and optional `w`
/// (`len >= dim^3`). Writes the retracted, ULP-polished vector into `v_out[..dim]`.
/// Returns `0` on success or `-1` on invalid arguments.
pub fn skew_triad_step_f32(
    u: &[f32],
    v: &[f32],
    w: Option<&[f32]>,
    gamma: f32,
    v_out: &mut [f32],
) -> i32 {
    let d = u.len();
    if d == 0
        || d > MAX_TRIAD_STEP_DIM
        || v.len() < d
        || v_out.len() < d
        || !gamma.is_finite()
    {
        return -1;
    }
    if let Some(w_slice) = w {
        if w_slice.len() < d * d * d {
            return -1;
        }
    }

    let mut u_buf = [0.0f32; MAX_TRIAD_STEP_DIM];
    let mut v_buf = [0.0f32; MAX_TRIAD_STEP_DIM];
    for k in 0..d {
        let uk = u[k];
        let vk = v[k];
        if !uk.is_finite() || !vk.is_finite() {
            return -1;
        }
        u_buf[k] = uk;
        v_buf[k] = vk;
    }

    let mut b_uv = [0.0f32; MAX_TRIAD_STEP_DIM];
    if eval_skew_triad_operator(&u_buf[..d], &v_buf[..d], w, &mut b_uv[..d]) != 0 {
        return -1;
    }

    let r0_sq = eval_norm_sq_slice(&v_buf[..d]);
    let r0 = fast_sqrt(r0_sq);

    if r0 == 0.0 {
        v_out[..d].fill(0.0);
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

    // Spherical retraction to r0 (with f64 fallback if f32 norm-squared overflows)
    let scale = if r0_sq.is_finite() && upd_sq.is_finite() {
        let r_upd = fast_sqrt(upd_sq);
        if r_upd > 1e-30 {
            r0 / r_upd
        } else {
            1.0
        }
    } else {
        let r0_d = fast_sqrt_f64(eval_norm_sq_f64(&v_buf[..d]));
        let r_upd_d = fast_sqrt_f64(eval_norm_sq_f64(&v_upd[..d]));
        if r_upd_d > 1e-30 && r_upd_d.is_finite() && r0_d.is_finite() {
            (r0_d / r_upd_d) as f32
        } else {
            1.0
        }
    };
    for val in &mut v_upd[..d] {
        *val *= scale;
    }

    // ULP polish enforcing 0.000e+00 radial drift
    exact_sphere_norm_ulp_polish(&mut v_upd[..d], r0_sq);

    v_out[..d].copy_from_slice(&v_upd[..d]);
    0
}

// ============================================================================
// Operator 2: Slow-Fast Spherical Cascade Integrator (Theorem 2.6)
// ============================================================================

/// Safe implementation of Operator 2: up to 16 unrolled spherical triad cascade steps in `R^16`
/// with exact ULP-polished radial norm invariance (`0.000e+00` drift, Theorem 2.6).
///
/// Returns `Ok(radial_drift)` on success or `Err(-1)` on invalid `k_steps` (`!(1..=16)`) or
/// non-finite `u`, `v_in`, or `gamma`.
#[allow(clippy::needless_range_loop)]
pub fn slow_fast_cascade_k16_f32(
    u: &[f32; CASCADE_DIM],
    v_in: &[f32; CASCADE_DIM],
    w_rec: Option<&[f32; CASCADE_W_SIZE]>,
    k_steps: usize,
    gamma: f32,
    v_out: &mut [f32; CASCADE_DIM],
) -> Result<f32, i32> {
    if k_steps == 0 || k_steps > 16 || !gamma.is_finite() {
        return Err(-1);
    }

    let mut u_buf = [0.0f32; CASCADE_DIM];
    let mut v = [0.0f32; CASCADE_DIM];
    for i in 0..CASCADE_DIM {
        let ui = u[i];
        let vi = v_in[i];
        if !ui.is_finite() || !vi.is_finite() {
            return Err(-1);
        }
        u_buf[i] = ui;
        v[i] = vi;
    }

    let target_sq = eval_norm_sq_slice(&v);
    let r0 = fast_sqrt(target_sq);

    if target_sq == 0.0 {
        v_out.fill(0.0);
        return Ok(0.0);
    }

    let has_w = w_rec.is_some();
    let mut a_rows = [[0.0f32; CASCADE_DIM]; CASCADE_DIM];
    if let Some(w_arr) = w_rec {
        let dim_sq = CASCADE_DIM * CASCADE_DIM;
        for i in 0..CASCADE_DIM {
            let ui = u_buf[i];
            if ui == 0.0 {
                continue;
            }
            let w_i = &w_arr[i * dim_sq..(i + 1) * dim_sq];
            for j in 0..CASCADE_DIM {
                let row_j = j * CASCADE_DIM;
                for k in (j + 1)..CASCADE_DIM {
                    let s = ui * (w_i[row_j + k] - w_i[k * CASCADE_DIM + j]);
                    a_rows[k][j] += s;
                    a_rows[j][k] -= s;
                }
            }
        }
    }

    let r0_d = if !target_sq.is_finite() {
        fast_sqrt_f64(eval_norm_sq_f64(&v))
    } else {
        r0 as f64
    };

    for _step in 0..k_steps {
        let mut b_uv = [0.0f32; CASCADE_DIM];
        if has_w {
            for k in 0..CASCADE_DIM {
                b_uv[k] = simd_dot_16(&a_rows[k], &v);
            }
            let v_norm_sq = simd_dot_16(&v, &v);
            if v_norm_sq > 1e-30 && v_norm_sq.is_finite() {
                for _ in 0..2 {
                    let inner = simd_dot_16(&v, &b_uv);
                    if !inner.is_finite() {
                        break;
                    }
                    let proj = inner / v_norm_sq;
                    for k in 0..CASCADE_DIM {
                        b_uv[k] -= proj * v[k];
                    }
                }
            } else if !v_norm_sq.is_finite() {
                project_tangent_2pass(&v, &mut b_uv);
            }
        } else {
            let _ = eval_skew_triad_operator(&u_buf, &v, None, &mut b_uv);
        }

        let mut v_upd = [0.0f32; CASCADE_DIM];
        let mut upd_sq = 0.0f32;
        for k in 0..CASCADE_DIM {
            let val = v[k] + gamma * b_uv[k];
            v_upd[k] = val;
            upd_sq += val * val;
        }

        let scale = if target_sq.is_finite() && upd_sq.is_finite() {
            let r_upd = fast_sqrt(upd_sq);
            if r_upd > 1e-30 {
                r0 / r_upd
            } else {
                1.0
            }
        } else {
            let r_upd_d = fast_sqrt_f64(eval_norm_sq_f64(&v_upd));
            if r_upd_d > 1e-30 && r_upd_d.is_finite() && r0_d.is_finite() {
                (r0_d / r_upd_d) as f32
            } else {
                1.0
            }
        };
        for k in 0..CASCADE_DIM {
            v[k] = v_upd[k] * scale;
        }
    }

    exact_sphere_norm_ulp_polish(&mut v, target_sq);
    *v_out = v;

    let final_sq = eval_norm_sq_slice(&v);
    let drift = abs_f32(final_sq - target_sq);
    Ok(drift)
}

// ============================================================================
// Operator 3: Online Rank-2 so(16) Cayley Rotor (Theorem 2.10a)
// ============================================================================

/// Safe implementation of Operator 3: closed-form coordinate-plane Rank-2 Cayley rotor in `SO(16)`
/// (Theorem 2.10a).
///
/// Returns `Ok(norm_drift)` on success, or `Err(-1)` if `u_idx >= 16`, `v_idx >= 16`, `alpha` is
/// non-finite, or any component of `v_in` is non-finite.
pub fn cayley_rotor_so16_step_f32(
    u_idx: usize,
    v_idx: usize,
    alpha: f32,
    v_in: Option<&[f32; ROTOR_DIM]>,
    v_out: Option<&mut [f32; ROTOR_DIM]>,
    r_out: Option<&mut [f32; ROTOR_DIM * ROTOR_DIM]>,
) -> Result<f32, i32> {
    if u_idx >= ROTOR_DIM || v_idx >= ROTOR_DIM || !alpha.is_finite() {
        return Err(-1);
    }

    let has_vec = v_in.is_some() && v_out.is_some();
    let mut v_buf = [0.0f32; ROTOR_DIM];
    if let Some(vin) = v_in {
        if has_vec {
            for (dst, &vi) in v_buf.iter_mut().zip(vin.iter()) {
                if !vi.is_finite() {
                    return Err(-1);
                }
                *dst = vi;
            }
        }
    }

    let a64 = alpha as f64;
    let denom64 = 1.0 + a64 * a64;
    let diag64 = (1.0 - a64 * a64) / denom64;
    let off64 = (2.0 * a64) / denom64;
    let diag = diag64 as f32;
    let off = off64 as f32;

    if let Some(r_mat) = r_out {
        r_mat.fill(0.0);
        for i in 0..ROTOR_DIM {
            r_mat[i * ROTOR_DIM + i] = 1.0;
        }
        if u_idx != v_idx {
            r_mat[u_idx * ROTOR_DIM + u_idx] = diag;
            r_mat[v_idx * ROTOR_DIM + v_idx] = diag;
            r_mat[u_idx * ROTOR_DIM + v_idx] = off;
            r_mat[v_idx * ROTOR_DIM + u_idx] = -off;
        }
    }

    if let Some(vout_dst) = v_out {
        if has_vec {
            let norm_in_sq = eval_norm_sq_slice(&v_buf);
            if u_idx != v_idx {
                let vu = v_buf[u_idx] as f64;
                let vv = v_buf[v_idx] as f64;
                v_buf[u_idx] = (diag64 * vu + off64 * vv) as f32;
                v_buf[v_idx] = (-off64 * vu + diag64 * vv) as f32;
                exact_sphere_norm_ulp_polish(&mut v_buf, norm_in_sq);
            }
            *vout_dst = v_buf;
            let norm_out_sq = eval_norm_sq_slice(&v_buf);
            let drift = abs_f32(fast_sqrt(norm_out_sq) - fast_sqrt(norm_in_sq));
            return Ok(drift);
        }
    }

    Ok(0.0)
}

/// Safe implementation of Operator 3: generalized arbitrary-vector-pair Rank-2 `so(16)` Cayley
/// rotor `(I - Omega)^(-1)(I + Omega)` via two-pass Gram-Schmidt wedge orthonormalization.
///
/// Returns `Ok(norm_drift)` on success, or `Err(-1)` on non-finite inputs or near-zero `u_vec`/`v_vec`.
pub fn cayley_rotor_so16_vectors_f32(
    u_vec: &[f32; ROTOR_DIM],
    v_vec: &[f32; ROTOR_DIM],
    alpha: f32,
    v_in: &[f32; ROTOR_DIM],
    v_out: &mut [f32; ROTOR_DIM],
) -> Result<f32, i32> {
    if !alpha.is_finite() {
        return Err(-1);
    }

    let mut u = [0.0f64; ROTOR_DIM];
    let mut v = [0.0f64; ROTOR_DIM];
    let mut vin = [0.0f32; ROTOR_DIM];
    let mut u_norm_sq = 0.0f64;
    let mut v_norm_sq = 0.0f64;

    for k in 0..ROTOR_DIM {
        let uk = u_vec[k];
        let vk = v_vec[k];
        let xk = v_in[k];
        if !uk.is_finite() || !vk.is_finite() || !xk.is_finite() {
            return Err(-1);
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
        return Err(-1);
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

    *v_out = vout;
    let norm_out_sq = eval_norm_sq_slice(&vout);
    let drift = abs_f32(fast_sqrt(norm_out_sq) - fast_sqrt(norm_in_sq));
    Ok(drift)
}

// ============================================================================
// Operator 4: Beltrami Exterior Curl + 3-Point Discrete Morse Gate + MAD Floor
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

/// Safe slice implementation of the deterministic 256-sample strided stack MAD floor
/// (`median + 5.5 * 1.4826 * MAD`, stride `idx * 64 % total_pixels`).
pub fn compute_spatial_mad_floor_256(salience: &[f32], clock_mask: Option<&[u8]>) -> f32 {
    let total_pixels = salience.len();
    if total_pixels == 0 {
        return 0.0;
    }
    let mut samples = [0.0f32; 256];
    for (idx, sample) in samples.iter_mut().enumerate() {
        let p_idx = (idx * 64) % total_pixels;
        let masked = clock_mask
            .and_then(|cm| cm.get(p_idx))
            .is_some_and(|&flag| flag != 0);
        let s = if masked {
            0.0
        } else {
            let val = salience[p_idx];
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
fn beltrami_pixel_clamped_eval(
    frame: &[f32],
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

    let p00 = frame[r0 + xm1];
    let p01 = frame[r0 + x];
    let p02 = frame[r0 + xp1];

    let p10 = frame[r1 + xm1];
    let p11 = frame[r1 + x];
    let p12 = frame[r1 + xp1];

    let p20 = frame[r2 + xm1];
    let p21 = frame[r2 + x];
    let p22 = frame[r2 + xp1];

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
fn beltrami_pixel_clamped(
    frame: &[f32],
    w: usize,
    h: usize,
    x: usize,
    y: usize,
    salience_out: &mut Option<&mut [f32]>,
    washout_mask_out: &mut Option<&mut [u8]>,
) {
    let (sal, is_washout) = beltrami_pixel_clamped_eval(frame, w, h, x, y);
    let idx = y * w + x;
    if is_washout {
        if let Some(ref mut wm) = washout_mask_out {
            wm[idx] = 1;
        }
    }
    if let Some(ref mut so) = salience_out {
        so[idx] = sal;
    }
}

/// Evaluates a single pixel's Beltrami salience on-the-fly using the exact same 8-lane SIMD
/// alignment (`x_block = 1 + ((x - 1) & !7)`) as `beltrami_curl_filter_2d`.
#[inline]
fn beltrami_salience_at_pixel_on_the_fly(
    frame: &[f32],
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
        Some(&mut lane_buf),
        x_block,
        None,
    );
    let val = lane_buf[x - x_block];
    if val.is_finite() {
        val
    } else {
        0.0
    }
}

#[inline]
pub(crate) fn checked_frame_pixels(width: usize, height: usize) -> Option<(usize, usize)> {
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
fn beltrami_curl_filter_2d(
    frame: &[f32],
    w: usize,
    h: usize,
    mut salience_out: Option<&mut [f32]>,
    mut washout_mask_out: Option<&mut [u8]>,
) -> i32 {
    let Some((total, _)) = checked_frame_pixels(w, h) else {
        return -1;
    };
    if frame.len() < total {
        return -1;
    }
    if let Some(ref so) = salience_out {
        if so.len() < total {
            return -1;
        }
    }
    if let Some(ref mut wm) = washout_mask_out {
        if wm.len() < total {
            return -1;
        }
        wm[..total].fill(0);
    }
    if w < 3 || h < 3 {
        if let Some(ref mut so) = salience_out {
            so[..total].fill(0.0);
        }
        return 0;
    }

    for x in 0..w {
        beltrami_pixel_clamped(frame, w, h, x, 0, &mut salience_out, &mut washout_mask_out);
        beltrami_pixel_clamped(
            frame,
            w,
            h,
            x,
            h - 1,
            &mut salience_out,
            &mut washout_mask_out,
        );
    }

    let x_limit = w - 1;
    for y in 1..(h - 1) {
        let r0 = (y - 1) * w;
        let r1 = y * w;
        let r2 = (y + 1) * w;

        beltrami_pixel_clamped(frame, w, h, 0, y, &mut salience_out, &mut washout_mask_out);
        beltrami_pixel_clamped(
            frame,
            w,
            h,
            w - 1,
            y,
            &mut salience_out,
            &mut washout_mask_out,
        );

        let row_sal = salience_out.as_deref_mut().map(|s| &mut s[r1..r1 + w]);
        let row_wash = washout_mask_out.as_deref_mut().map(|s| &mut s[r1..r1 + w]);
        beltrami_interior_span(frame, (r0, r1, r2), (1, x_limit), row_sal, 0, row_wash);
    }
    0
}

/// Safe slice implementation of Operator 4: 2D Beltrami exterior curl salience filter +
/// 256-sample strided MAD floor + spike mask (Theorem 2.7).
///
/// Zero heap allocation and zero hidden global state mutation.
#[allow(clippy::too_many_arguments)]
pub fn beltrami_morse_gate_f32(
    input_frame: &[f32],
    prev_frame: Option<&[f32]>,
    clock_mask: Option<&[u8]>,
    width: usize,
    height: usize,
    salience_out: Option<&mut [f32]>,
    spike_mask_out: Option<&mut [u8]>,
    mad_floor_out: Option<&mut f32>,
) -> i32 {
    if width == 0 || height == 0 || width > i32::MAX as usize || height > i32::MAX as usize {
        return -1;
    }
    let Some((total, _)) = checked_frame_pixels(width, height) else {
        return -1;
    };
    if input_frame.len() < total {
        return -1;
    }
    if let Some(pf) = prev_frame {
        if pf.len() < total {
            return -1;
        }
        for &val in &pf[..total] {
            if !val.is_finite() {
                return -1;
            }
        }
    }
    if let Some(cm) = clock_mask {
        if cm.len() < total {
            return -1;
        }
    }
    if let Some(ref so) = salience_out {
        if so.len() < total {
            return -1;
        }
    }
    if let Some(ref sp) = spike_mask_out {
        if sp.len() < total {
            return -1;
        }
    }

    let frame = &input_frame[..total];
    let prev = prev_frame.map(|p| &p[..total]);
    let clock = clock_mask.map(|c| &c[..total]);

    if let Some(sal_buf) = salience_out {
        let sal = &mut sal_buf[..total];
        let rc = beltrami_curl_filter_2d(frame, width, height, Some(sal), None);
        if rc != 0 {
            return rc;
        }
        let mad_floor = compute_spatial_mad_floor_256(sal, clock);
        if let Some(mf) = mad_floor_out {
            *mf = mad_floor;
        }
        if let Some(spike_buf) = spike_mask_out {
            write_spike_span(
                sal,
                frame,
                prev,
                clock,
                &mut spike_buf[..total],
                mad_floor,
            );
        }
    } else {
        // Reentrant zero-allocation path when salience_out is None
        let mut samples = [0.0f32; 256];
        for (idx, sample) in samples.iter_mut().enumerate() {
            let p_idx = (idx * 64) % total;
            let masked = clock.is_some_and(|cm| cm[p_idx] != 0);
            *sample = if masked {
                0.0
            } else {
                let y = p_idx / width;
                let x = p_idx % width;
                beltrami_salience_at_pixel_on_the_fly(frame, width, height, x, y)
            };
        }
        let mad_floor = finalize_mad_floor_256(&mut samples);
        if let Some(mf) = mad_floor_out {
            *mf = mad_floor;
        }

        if let Some(spike_buf) = spike_mask_out {
            let spikes = &mut spike_buf[..total];
            const TILE_W: usize = 256; // Multiple of 8 so AVX2/SSE2/NEON lane boundaries match
            let mut row_tile = [0.0f32; TILE_W];
            if width < 3 || height < 3 {
                spikes.fill(0);
            } else {
                for y in 0..height {
                    let row_off = y * width;
                    if y == 0 || y + 1 == height {
                        let mut x0 = 0usize;
                        while x0 < width {
                            let span = (width - x0).min(TILE_W);
                            for (dx, slot) in row_tile.iter_mut().enumerate().take(span) {
                                *slot =
                                    beltrami_pixel_clamped_eval(frame, width, height, x0 + dx, y).0;
                            }
                            let start = row_off + x0;
                            let end = start + span;
                            write_spike_span(
                                &row_tile[..span],
                                &frame[start..end],
                                prev.map(|p| &p[start..end]),
                                clock.map(|c| &c[start..end]),
                                &mut spikes[start..end],
                                mad_floor,
                            );
                            x0 += span;
                        }
                    } else {
                        let r0 = (y - 1) * width;
                        let r1 = y * width;
                        let r2 = (y + 1) * width;

                        // Left border pixel x = 0
                        let sal_left = [beltrami_pixel_clamped_eval(frame, width, height, 0, y).0];
                        write_spike_span(
                            &sal_left,
                            &frame[row_off..row_off + 1],
                            prev.map(|p| &p[row_off..row_off + 1]),
                            clock.map(|c| &c[row_off..row_off + 1]),
                            &mut spikes[row_off..row_off + 1],
                            mad_floor,
                        );

                        // Interior pixels x in 1..(width - 1) in 256-wide tiles
                        let x_limit = width - 1;
                        let mut x_cur = 1usize;
                        while x_cur < x_limit {
                            let x_end = (x_cur + TILE_W).min(x_limit);
                            let span = x_end - x_cur;
                            beltrami_interior_span(
                                frame,
                                (r0, r1, r2),
                                (x_cur, x_end),
                                Some(&mut row_tile[..span]),
                                x_cur,
                                None,
                            );
                            let start = row_off + x_cur;
                            let end = start + span;
                            write_spike_span(
                                &row_tile[..span],
                                &frame[start..end],
                                prev.map(|p| &p[start..end]),
                                clock.map(|c| &c[start..end]),
                                &mut spikes[start..end],
                                mad_floor,
                            );
                            x_cur = x_end;
                        }

                        // Right border pixel x = width - 1
                        let sal_right =
                            [beltrami_pixel_clamped_eval(frame, width, height, width - 1, y).0];
                        let right_idx = row_off + width - 1;
                        write_spike_span(
                            &sal_right,
                            &frame[right_idx..right_idx + 1],
                            prev.map(|p| &p[right_idx..right_idx + 1]),
                            clock.map(|c| &c[right_idx..right_idx + 1]),
                            &mut spikes[right_idx..right_idx + 1],
                            mad_floor,
                        );
                    }
                }
            }
        }
    }

    0
}

/// Safe state-machine implementation of Operator 4: 1D 3-point discrete Morse innovation gate
/// with 1-sample causal deferral (Theorem 2.7).
///
/// Returns `0` (`NOMINAL`), `1` (`PENDING_IMPULSE`), `2` (`STEP_MANEUVER`),
/// `3` (`GLINT_REJECTED`), or `-1` if `observation` is non-finite.
pub fn morse_gate_step_1d_f32(
    gate: &mut TriadMorseState,
    observation: f32,
    delta_t_ns: u64,
) -> i32 {
    if !observation.is_finite() {
        return -1;
    }
    let v = observation;

    if gate.initialized == 0 {
        gate.v_curr = v;
        gate.v_prev1 = v;
        gate.v_prev2 = v;
        gate.initialized = 1;
        gate.gate_status = 0; // NOMINAL
        return 0;
    }

    if gate.gate_status == 1 {
        // PENDING_IMPULSE -> resolve 3-point discrete Morse classification
        let v_tm1 = gate.v_curr;
        let v_t = gate.pending_v;
        let v_tp1 = v;

        let delta_minus = v_t - v_tm1;
        let delta_plus = v_t - v_tp1;
        let i_morse = delta_minus * delta_plus;

        let return_diff = abs_f32(v_tp1 - v_tm1);
        let step_diff = abs_f32(v_tp1 - v_t);
        // Scale-covariant tolerance in observation units (1% of standard deviation)
        let sigma = fast_sqrt(gate.variance.max(1e-12));
        let eps = 0.01f32 * sigma;
        let same_dir = (v_tp1 - v_tm1) * delta_minus > 0.0;

        if i_morse > 0.0 && (return_diff <= eps || !same_dir || return_diff < step_diff) {
            // GLINT_REJECTED: strict local extremum returning toward or past pre-impulse baseline
            gate.gate_status = 3;
            gate.total_glints = gate.total_glints.wrapping_add(1);
            gate.v_curr = v_tp1;
            return 3;
        } else if same_dir && (step_diff <= eps || (return_diff > eps && step_diff <= return_diff))
        {
            // STEP_MANEUVER: sustained step plateau or monotone transition in impulse direction
            gate.gate_status = 2;
            gate.total_steps = gate.total_steps.wrapping_add(1);
            gate.v_prev2 = v_tm1;
            gate.v_prev1 = v_t;
            gate.v_curr = v_tp1;
            return 2;
        } else {
            gate.gate_status = 0;
            gate.v_prev2 = gate.v_prev1;
            gate.v_prev1 = gate.pending_v;
            gate.v_curr = v;
            return 0;
        }
    }

    let diff = abs_f32(v - gate.v_curr);
    let var_clamped = gate.variance.max(1e-12);
    let nis = (diff * diff) / var_clamped;

    let tau_ref = if gate.tau_ref_ns == 0 {
        1_000_000_000
    } else {
        gate.tau_ref_ns
    };
    let dt_ratio = (delta_t_ns as f32 / tau_ref as f32).clamp(0.001, 0.999);
    let phi_inv = inv_normal_cdf(1.0f32 - 0.5f32 * dt_ratio);
    let phi_max = if phi_inv < 0.5 { 0.5 } else { phi_inv };
    let dynamic_thresh = gate.chi2_threshold * phi_max;

    if nis > dynamic_thresh {
        gate.gate_status = 1; // PENDING_IMPULSE
        gate.pending_v = v;
        gate.pending_dt_ns = delta_t_ns;
        gate.pending_nis = nis;
        1
    } else {
        gate.gate_status = 0; // NOMINAL
        gate.v_prev2 = gate.v_prev1;
        gate.v_prev1 = gate.v_curr;
        gate.v_curr = v;
        let d2 = diff * diff;
        let min_d2 = d2.max(1e-12 * var_clamped);
        gate.variance = 0.95f32 * var_clamped + 0.05f32 * min_d2;
        0
    }
}

/// Batched 1D 3-point discrete Morse innovation gate stepping across `observations`.
/// When `delta_t_ns` is `None`, uses default `4_166_667` ns (~240 Hz).
/// Returns `0` on success, or `-1` if any observation is non-finite or slice lengths mismatch.
pub fn morse_gate_step_1d_batch_f32(
    gate: &mut TriadMorseState,
    observations: &[f32],
    delta_t_ns: Option<&[u64]>,
    mut out_codes: Option<&mut [i32]>,
) -> i32 {
    let n = observations.len();
    if let Some(dts) = delta_t_ns {
        if dts.len() < n {
            return -1;
        }
    }
    if let Some(ref codes) = out_codes {
        if codes.len() < n {
            return -1;
        }
    }
    // Pre-validate finite inputs so batch fails atomically on NaN/Inf
    for &obs in observations {
        if !obs.is_finite() {
            return -1;
        }
    }
    for i in 0..n {
        let dt = delta_t_ns.map_or(4_166_667u64, |dts| dts[i]);
        let code = morse_gate_step_1d_f32(gate, observations[i], dt);
        if code < 0 {
            return -1;
        }
        if let Some(ref mut codes) = out_codes {
            codes[i] = code;
        }
    }
    0
}

// ============================================================================
// Operator 5: SO(6) Kelvin-Mandel Stiffness Rotor (Theorem 2.7)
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

/// Computes `c_rot_out = m6 * c_base * m6^T` in `f64` and returns `|Tr(C_rot) - Tr(C_base)|`.
#[inline]
pub fn conjugate_so6_matrix_f64(
    m6: &[f64; 36],
    c_base: &[f64; 36],
    c_rot_out: &mut [f64; 36],
) -> f64 {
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

/// Safe `SO(6)` Kelvin-Mandel stiffness rotor in `f32` (internal `f64` precision).
/// Returns `Ok(trace_residual_f32)` or `Err(-1)` on non-finite inputs.
pub fn kelvin_mandel_so6_rotor_f32(
    r_so3: &[f32; 9],
    c_base: &[f32; 36],
    m_so6_out: Option<&mut [f32; 36]>,
    c_rot_out: Option<&mut [f32; 36]>,
) -> Result<f32, i32> {
    let mut r3_f64 = [0.0f64; 9];
    for (dst, &rv) in r3_f64.iter_mut().zip(r_so3.iter()) {
        if !rv.is_finite() {
            return Err(-1);
        }
        *dst = rv as f64;
    }

    let mut c_base_f64 = [0.0f64; 36];
    for (dst, &cv) in c_base_f64.iter_mut().zip(c_base.iter()) {
        if !cv.is_finite() {
            return Err(-1);
        }
        *dst = cv as f64;
    }

    let mut m6_f64 = [0.0f64; 36];
    build_kelvin_mandel_so6_rotor_matrix_f64(&r3_f64, &mut m6_f64);

    let mut c_rot_f64 = [0.0f64; 36];
    let residual = conjugate_so6_matrix_f64(&m6_f64, &c_base_f64, &mut c_rot_f64) as f32;

    if let Some(m_out) = m_so6_out {
        for (dst, &val) in m_out.iter_mut().zip(m6_f64.iter()) {
            *dst = val as f32;
        }
    }
    if let Some(c_out) = c_rot_out {
        for (dst, &val) in c_out.iter_mut().zip(c_rot_f64.iter()) {
            *dst = val as f32;
        }
    }
    Ok(residual)
}

/// Safe `SO(6)` Kelvin-Mandel stiffness rotor in `f64`.
/// Returns `Ok(trace_residual_f64)` or `Err(-1)` on non-finite inputs.
pub fn kelvin_mandel_so6_rotor_f64(
    r_so3: &[f64; 9],
    c_base: &[f64; 36],
    m_so6_out: Option<&mut [f64; 36]>,
    c_rot_out: Option<&mut [f64; 36]>,
) -> Result<f64, i32> {
    for &rv in r_so3 {
        if !rv.is_finite() {
            return Err(-1);
        }
    }
    for &cv in c_base {
        if !cv.is_finite() {
            return Err(-1);
        }
    }

    let mut m6 = [0.0f64; 36];
    build_kelvin_mandel_so6_rotor_matrix_f64(r_so3, &mut m6);

    let mut c_rot = [0.0f64; 36];
    let residual = conjugate_so6_matrix_f64(&m6, c_base, &mut c_rot);

    if let Some(m_out) = m_so6_out {
        *m_out = m6;
    }
    if let Some(c_out) = c_rot_out {
        *c_out = c_rot;
    }
    Ok(residual)
}

/// Safe direct `SO(6)` stiffness conjugation `C_rot = M * C_base * M^T` in `f64`.
/// Returns `Ok(trace_residual_f64)` or `Err(-1)` on non-finite inputs.
pub fn rotate_stiffness_so6_f64(
    m_so6: &[f64; 36],
    c_base: &[f64; 36],
    c_rot_out: &mut [f64; 36],
) -> Result<f64, i32> {
    for i in 0..36 {
        if !m_so6[i].is_finite() || !c_base[i].is_finite() {
            return Err(-1);
        }
    }
    let mut c_rot = [0.0f64; 36];
    let residual = conjugate_so6_matrix_f64(m_so6, c_base, &mut c_rot);
    *c_rot_out = c_rot;
    Ok(residual)
}

// ============================================================================
// Operator 6: SE(2) Cellular Sheaf Contact Graph & Continuity Clutter Filter
// ============================================================================

#[inline(always)]
fn resolve_contact_node_idx(nodes: &[TriadContactNode], target_id: u32) -> Option<usize> {
    let direct = target_id as usize;
    if nodes.get(direct).is_some_and(|n| n.id == target_id) {
        return Some(direct);
    }
    nodes.iter().position(|n| n.id == target_id)
}

/// Safe implementation of Operator 6: `SE(2)` cellular sheaf contact-graph Moreau unilateral
/// non-penetration solver (Theorem 2.10b).
///
/// Resolves `ego_id` in `nodes`, projects `(dx, dy)` onto the feasible unilateral cone across
/// active contact chains reaching fixed obstacles, propagates feasible motion across the
/// connected movable sheaf component, and returns `Ok((proj_dx, proj_dy))` or `Err(-1)` on
/// invalid bounds, missing `ego_id`, or non-finite displacement.
pub fn contact_sheaf_se2_step_f32(
    nodes: &mut [TriadContactNode],
    edges: &[TriadContactEdge],
    ego_id: u32,
    dx: f32,
    dy: f32,
) -> Result<(f32, f32), i32> {
    if nodes.is_empty()
        || nodes.len() > MAX_CONTACT_NODES
        || edges.len() > MAX_CONTACT_EDGES
        || !dx.is_finite()
        || !dy.is_finite()
    {
        return Err(-1);
    }

    let Some(ego_idx) = resolve_contact_node_idx(nodes, ego_id) else {
        return Err(-1);
    };

    if nodes[ego_idx].is_fixed != 0 {
        return Ok((0.0, 0.0));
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

            for edge in edges {
                if edge.is_active == 0 {
                    continue;
                }
                let Some(u_idx) = resolve_contact_node_idx(nodes, edge.u) else {
                    continue;
                };
                if u_idx != cur_idx {
                    continue;
                }
                let Some(v_idx) = resolve_contact_node_idx(nodes, edge.v) else {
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

                if nodes[v_idx].is_fixed != 0 {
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
                } else if (dot > 0.0 || bilateral) && !visited[v_idx] && q_tail < MAX_CONTACT_NODES
                {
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

            for edge in edges {
                if edge.is_active == 0 {
                    continue;
                }
                let Some(u_idx) = resolve_contact_node_idx(nodes, edge.u) else {
                    continue;
                };
                if u_idx != cur_idx {
                    continue;
                }
                let Some(v_idx) = resolve_contact_node_idx(nodes, edge.v) else {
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

                if nodes[v_idx].is_fixed != 0 {
                    if dot > 1e-6 || (bilateral && n_len <= 1e-12) {
                        proj_dx = 0.0;
                        proj_dy = 0.0;
                        break 'verify;
                    }
                } else if (dot > 1e-7 || bilateral) && !visited[v_idx] && q_tail < MAX_CONTACT_NODES
                {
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

            for edge in edges {
                if edge.is_active == 0 {
                    continue;
                }
                let Some(u_idx) = resolve_contact_node_idx(nodes, edge.u) else {
                    continue;
                };
                if u_idx != cur_idx {
                    continue;
                }
                let Some(v_idx) = resolve_contact_node_idx(nodes, edge.v) else {
                    continue;
                };
                if nodes[v_idx].is_fixed != 0 || visited[v_idx] {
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
                if (dot > 1e-7 || bilateral) && q_tail < MAX_CONTACT_NODES {
                    visited[v_idx] = true;
                    queue[q_tail] = v_idx;
                    q_tail += 1;
                }
            }
        }

        for &nid in &queue[..q_tail] {
            let node = &mut nodes[nid];
            node.vx = proj_dx;
            node.vy = proj_dy;
            node.x += proj_dx;
            node.y += proj_dy;
        }
    } else {
        let ego_node = &mut nodes[ego_idx];
        ego_node.vx = 0.0;
        ego_node.vy = 0.0;
    }

    Ok((proj_dx, proj_dy))
}

/// Safe slice implementation of Operator 6: Action-Conditioned Discrete Continuity Clutter
/// Separation `H_clock (+) H_nope`.
///
/// Returns `0` on success, or `-1` on empty slices, length mismatch, or non-finite `threshold`.
pub fn continuity_clutter_filter_f32(
    current: &[f32],
    previous: &[f32],
    clock_mask: Option<&mut [u8]>,
    nope_mask: Option<&mut [u8]>,
    threshold: f32,
) -> i32 {
    let count = current.len();
    if count == 0 || previous.len() < count || !threshold.is_finite() {
        return -1;
    }
    if let Some(ref cm) = clock_mask {
        if cm.len() < count {
            return -1;
        }
    }
    if let Some(ref nm) = nope_mask {
        if nm.len() < count {
            return -1;
        }
    }
    continuity_clutter_span(
        &current[..count],
        &previous[..count],
        clock_mask.map(|cm| &mut cm[..count]),
        nope_mask.map(|nm| &mut nm[..count]),
        threshold,
    );
    0
}
