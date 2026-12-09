//! Clean-room `CC0-1.0` `#![no_std]` `#![forbid(unsafe_code)]` 32D Cayley-Dickson Pathion
//! fixed-point `Q8.8` algebra (`64 B` cache-line-aligned `i16x32`).
//!
//! Implements textbook recursive Cayley-Dickson doubling (Dickson 1919; Baez 2002):
//!
//!   `(a, b) * (c, d) = (a*c - conj(d)*b,  d*a + b*conj(c))`
//!   `conj(a, b) = (conj(a), -b)`,   `conj(r) = r` for scalars `r`.
//!
//! - Exact 64-byte size and 64-byte alignment (`1` L1 cache line per 32D Pathion).
//! - Exact overflow-free `i64` accumulation before `>> 8` Q8.8 fixed-point rescaling.
//! - Supports both saturating (`PATHION_Q88_SATURATING = 0`) and wrapping (`PATHION_Q88_WRAPPING = 1`)
//!   Q8.8 narrowing semantics, with compile-time Cayley-Dickson sign table acceleration.

#![forbid(unsafe_code)]

use crate::simd::pathion_q88_accum_i64;

/// Dimension of the 5th Cayley-Dickson algebra (Pathions: `2^5 = 32`).
pub const PATHION_DIM: usize = 32;

/// Fractional scaling factor for signed `Q8.8` fixed-point (`1.0 == 256`).
pub const PATHION_Q88_ONE: i16 = 256;

/// Saturating `Q8.8` narrowing mode: clamps `(acc >> 8)` to `[i16::MIN, i16::MAX]`.
pub const PATHION_Q88_SATURATING: u32 = 0;

/// Wrapping `Q8.8` narrowing mode: truncates `(acc >> 8)` modulo `2^16` (`as i16`).
pub const PATHION_Q88_WRAPPING: u32 = 1;

/// 64-byte L1-cache-line-aligned 32D Cayley-Dickson Pathion in signed `Q8.8` fixed-point (`i16x32`).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PathionQ88 {
    pub lanes: [i16; PATHION_DIM],
}

const _: () = {
    assert!(core::mem::size_of::<PathionQ88>() == 64);
    assert!(core::mem::align_of::<PathionQ88>() == 64);
};

impl Default for PathionQ88 {
    fn default() -> Self {
        Self::zero()
    }
}

impl PathionQ88 {
    /// Additive identity `0`.
    #[inline(always)]
    pub const fn zero() -> Self {
        Self {
            lanes: [0i16; PATHION_DIM],
        }
    }

    /// Multiplicative identity `e_0 = 1.0` (`lanes[0] = 256`).
    #[inline(always)]
    pub const fn one() -> Self {
        let mut lanes = [0i16; PATHION_DIM];
        lanes[0] = PATHION_Q88_ONE;
        Self { lanes }
    }

    /// Unit basis element `e_idx` (`idx in 0..32`) with Q8.8 value `256` (`1.0`).
    #[inline(always)]
    pub const fn basis(idx: usize) -> Self {
        let mut lanes = [0i16; PATHION_DIM];
        if idx < PATHION_DIM {
            lanes[idx] = PATHION_Q88_ONE;
        }
        Self { lanes }
    }

    /// Cayley-Dickson conjugate `x* = (x_0, -x_1, ..., -x_31)` with saturating negation.
    #[inline(always)]
    pub const fn conj_saturating(self) -> Self {
        let mut out = self.lanes;
        let mut i = 1usize;
        while i < PATHION_DIM {
            out[i] = out[i].saturating_neg();
            i += 1;
        }
        Self { lanes: out }
    }

    /// Exact squared Euclidean norm in raw `Q16.16` integer units (`sum_i lanes[i]^2`).
    #[inline(always)]
    pub fn norm_sq_raw(&self) -> i64 {
        let mut s = 0i64;
        for &v in &self.lanes {
            let x = v as i64;
            s += x * x;
        }
        s
    }
}

/// Compile-time textbook Cayley-Dickson basis multiplication sign `sigma(i, j) in {-1, +1}`
/// such that `e_i * e_j = sigma(i, j) * e_{i ^ j}` for dimension `dim = 2^k`.
///
/// Follows the canonical doubling rule:
/// `(a, b)(c, d) = (a*c - conj(d)*b, d*a + b*conj(c))`.
pub const fn cd_basis_sign(dim: usize, i: usize, j: usize) -> i32 {
    if dim <= 1 {
        return 1;
    }
    let h = dim >> 1;
    if i < h && j < h {
        // (e_i, 0)(e_j, 0) = (e_i * e_j, 0)
        cd_basis_sign(h, i, j)
    } else if i < h && j >= h {
        // (e_i, 0)(0, e_{j'}) = (0, e_{j'} * e_i)
        cd_basis_sign(h, j - h, i)
    } else if i >= h && j < h {
        // (0, e_{i'})(e_j, 0) = (0, e_{i'} * conj(e_j))
        let s = cd_basis_sign(h, i - h, j);
        if j == 0 { s } else { -s }
    } else {
        // (0, e_{i'})(0, e_{j'}) = (-conj(e_{j'}) * e_{i'}, 0)
        let jp = j - h;
        let s = cd_basis_sign(h, jp, i - h);
        if jp == 0 { -s } else { s }
    }
}

const fn build_sign_table_for_a_col() -> [[i32; PATHION_DIM]; PATHION_DIM] {
    let mut table = [[0i32; PATHION_DIM]; PATHION_DIM];
    let mut i = 0usize;
    while i < PATHION_DIM {
        let mut k = 0usize;
        while k < PATHION_DIM {
            table[i][k] = cd_basis_sign(PATHION_DIM, i, i ^ k);
            k += 1;
        }
        i += 1;
    }
    table
}

/// Compile-time table `PATHION_SIGN_A_COL[i][k] = sigma(i, i ^ k)` aligned for SIMD row loads.
#[repr(C, align(64))]
pub(crate) struct AlignedSignTable(pub [[i32; PATHION_DIM]; PATHION_DIM]);

pub(crate) static PATHION_SIGN_A_COL: AlignedSignTable =
    AlignedSignTable(build_sign_table_for_a_col());

/// Textbook recursive Cayley-Dickson doubling multiplication on exact `i64` slices of power-of-two
/// length `dim in {1, 2, 4, 8, 16, 32}` (pure reference oracle, zero heap allocation).
pub fn cd_mul_recursive_i64(a: &[i64], b: &[i64], out: &mut [i64]) {
    let n = a.len();
    debug_assert!(n.is_power_of_two() && n <= PATHION_DIM && b.len() == n && out.len() == n);
    if n == 1 {
        out[0] = a[0] * b[0];
        return;
    }
    let h = n >> 1;
    let (a0, a1) = a.split_at(h);
    let (b0, b1) = b.split_at(h);

    let mut conj_b0 = [0i64; PATHION_DIM / 2];
    let mut conj_b1 = [0i64; PATHION_DIM / 2];
    conj_b0[0] = b0[0];
    conj_b1[0] = b1[0];
    for idx in 1..h {
        conj_b0[idx] = -b0[idx];
        conj_b1[idx] = -b1[idx];
    }

    let mut ac = [0i64; PATHION_DIM / 2];
    let mut db = [0i64; PATHION_DIM / 2];
    let mut da = [0i64; PATHION_DIM / 2];
    let mut bc = [0i64; PATHION_DIM / 2];

    cd_mul_recursive_i64(a0, b0, &mut ac[..h]);
    cd_mul_recursive_i64(&conj_b1[..h], a1, &mut db[..h]);
    cd_mul_recursive_i64(b1, a0, &mut da[..h]);
    cd_mul_recursive_i64(a1, &conj_b0[..h], &mut bc[..h]);

    for idx in 0..h {
        out[idx] = ac[idx] - db[idx];
        out[h + idx] = da[idx] + bc[idx];
    }
}

#[inline(always)]
fn finalize_q88(acc: &[i64; PATHION_DIM], mode: u32) -> PathionQ88 {
    let mut lanes = [0i16; PATHION_DIM];
    if mode == PATHION_Q88_WRAPPING {
        for k in 0..PATHION_DIM {
            lanes[k] = (acc[k] >> 8) as i16;
        }
    } else {
        for k in 0..PATHION_DIM {
            let shifted = acc[k] >> 8;
            lanes[k] = shifted.clamp(i16::MIN as i64, i16::MAX as i64) as i16;
        }
    }
    PathionQ88 { lanes }
}

/// Multiplies two 32D `Q8.8` Pathions via the Quad-SIMD / scalar bilinear kernel
/// (bit-identical to [`pathion_q88_mul_recursive`]).
///
/// `mode == PATHION_Q88_SATURATING (0)` clamps `(acc >> 8)` to `i16::MIN..=i16::MAX`;
/// `mode == PATHION_Q88_WRAPPING (1)` wraps `(acc >> 8)` modulo `2^16`.
#[inline]
pub fn pathion_q88_mul(a: &PathionQ88, b: &PathionQ88, mode: u32) -> PathionQ88 {
    let acc = pathion_q88_accum_i64(&a.lanes, &b.lanes, &PATHION_SIGN_A_COL.0);
    finalize_q88(&acc, mode)
}

/// Pure textbook recursive Cayley-Dickson reference multiplication for `PathionQ88`.
pub fn pathion_q88_mul_recursive(a: &PathionQ88, b: &PathionQ88, mode: u32) -> PathionQ88 {
    let mut a64 = [0i64; PATHION_DIM];
    let mut b64 = [0i64; PATHION_DIM];
    let mut acc = [0i64; PATHION_DIM];
    for i in 0..PATHION_DIM {
        a64[i] = a.lanes[i] as i64;
        b64[i] = b.lanes[i] as i64;
    }
    cd_mul_recursive_i64(&a64, &b64, &mut acc);
    finalize_q88(&acc, mode)
}

/// Batch-multiplies `count` pairs of 64B-aligned 32D `Q8.8` Pathions.
/// Returns `0` on success, or `-1` on invalid mode or length mismatch.
pub fn pathion_q88_batch_mul(
    a_arr: &[PathionQ88],
    b_arr: &[PathionQ88],
    out_arr: &mut [PathionQ88],
    mode: u32,
) -> i32 {
    if mode != PATHION_Q88_SATURATING && mode != PATHION_Q88_WRAPPING {
        return -1;
    }
    let n = a_arr.len();
    if b_arr.len() < n || out_arr.len() < n {
        return -1;
    }
    for i in 0..n {
        out_arr[i] = pathion_q88_mul(&a_arr[i], &b_arr[i], mode);
    }
    0
}
