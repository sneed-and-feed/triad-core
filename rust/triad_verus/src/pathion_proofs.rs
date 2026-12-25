#![forbid(unsafe_code)]
//! Unbounded Verus proofs for `triad_core_rs::pathion`:
//! 1. `cd_basis_sign(dim, i, j) in {-1, +1}` and exact refinement of spec.
//! 2. `i64` accumulator overflow freedom for ALL `a, b in [i16::MIN, i16::MAX]^32`
//!    (`|acc[k]| <= 32 * 32768^2 = 34,359,738,368 << i64::MAX`).
//! 3. Exact equivalence `cd_mul_recursive_i64(a, b) == pathion_accum_i64(a, b)` for ALL
//!    `a, b in [i16::MIN, i16::MAX]^32`.
//! 4. Saturating and wrapping `Q8.8` narrowing bounds and `conj_saturating` properties.

use vstd::prelude::*;

verus! {

pub const PATHION_DIM: usize = 32;
pub const PATHION_Q88_ONE: i16 = 256;
pub const PATHION_Q88_SATURATING: u32 = 0;
pub const PATHION_Q88_WRAPPING: u32 = 1;

pub const MAX_TERM_ABS: i64 = 1_073_741_824; // 32768 * 32768
pub const MAX_ACCUM_ABS: i64 = 34_359_738_368; // 32 * 32768^2

/// Power of two `2^n` for `n <= 5` (closed-form so Z3 unfolds instantly with zero fuel).
pub open spec fn spec_pow2(n: nat) -> nat {
    if n == 0 {
        1
    } else if n == 1 {
        2
    } else if n == 2 {
        4
    } else if n == 3 {
        8
    } else if n == 4 {
        16
    } else {
        32
    }
}

/// Structurally recursive Cayley-Dickson basis sign `sigma(i, j) in {-1, +1}` for `dim = 2^n`.
pub open spec fn spec_cd_sign(n: nat, i: nat, j: nat) -> int
    decreases n,
{
    if n == 0 {
        1
    } else {
        let h = spec_pow2((n - 1) as nat);
        if i < h && j < h {
            spec_cd_sign((n - 1) as nat, i, j)
        } else if i < h && j >= h {
            spec_cd_sign((n - 1) as nat, (j - h) as nat, i)
        } else if i >= h && j < h {
            let s = spec_cd_sign((n - 1) as nat, (i - h) as nat, j);
            if j == 0 { s } else { -s }
        } else {
            let jp = (j - h) as nat;
            let s = spec_cd_sign((n - 1) as nat, jp, (i - h) as nat);
            if jp == 0 { -s } else { s }
        }
    }
}

proof fn lemma_cd_sign_pm_one(n: nat, i: nat, j: nat)
    ensures
        spec_cd_sign(n, i, j) == 1 || spec_cd_sign(n, i, j) == -1,
    decreases n,
{
    if n > 0 {
        let h = spec_pow2((n - 1) as nat);
        if i < h && j < h {
            lemma_cd_sign_pm_one((n - 1) as nat, i, j);
        } else if i < h && j >= h {
            lemma_cd_sign_pm_one((n - 1) as nat, (j - h) as nat, i);
        } else if i >= h && j < h {
            lemma_cd_sign_pm_one((n - 1) as nat, (i - h) as nat, j);
        } else {
            lemma_cd_sign_pm_one((n - 1) as nat, (j - h) as nat, (i - h) as nat);
        }
    }
}

/// Bitwise XOR helpers on `usize` for `h in {1, 2, 4, 8, 16, 32}` proven by bit-vector SMT.
proof fn lemma_xor_pow2_props(n: nat, i: usize, j: usize)
    requires
        n <= 5,
        i < spec_pow2(n),
        j < spec_pow2(n),
    ensures
        (i ^ j) < spec_pow2(n),
        ((i ^ j) ^ j) == i,
        n < 5 ==> ((((spec_pow2(n) + i) as usize) ^ j) == (spec_pow2(n) + (i ^ j))),
        n < 5 ==> ((i ^ ((spec_pow2(n) + j) as usize)) == (spec_pow2(n) + (i ^ j))),
        n < 5 ==> ((((spec_pow2(n) + i) as usize) ^ ((spec_pow2(n) + j) as usize)) == (i ^ j)),
{
    if n == 0 {
        let h: usize = 1;
        let hi: usize = (1 + i) as usize;
        let hj: usize = (1 + j) as usize;
        assert((i ^ j) < 1 && ((i ^ j) ^ j) == i
            && (hi ^ j) == add(h, i ^ j)
            && (i ^ hj) == add(h, i ^ j)
            && (hi ^ hj) == (i ^ j)) by (bit_vector)
            requires i < 1 && j < 1 && h == 1 && hi == add(h, i) && hj == add(h, j);
    } else if n == 1 {
        let h: usize = 2;
        let hi: usize = (2 + i) as usize;
        let hj: usize = (2 + j) as usize;
        assert((i ^ j) < 2 && ((i ^ j) ^ j) == i
            && (hi ^ j) == add(h, i ^ j)
            && (i ^ hj) == add(h, i ^ j)
            && (hi ^ hj) == (i ^ j)) by (bit_vector)
            requires i < 2 && j < 2 && h == 2 && hi == add(h, i) && hj == add(h, j);
    } else if n == 2 {
        let h: usize = 4;
        let hi: usize = (4 + i) as usize;
        let hj: usize = (4 + j) as usize;
        assert((i ^ j) < 4 && ((i ^ j) ^ j) == i
            && (hi ^ j) == add(h, i ^ j)
            && (i ^ hj) == add(h, i ^ j)
            && (hi ^ hj) == (i ^ j)) by (bit_vector)
            requires i < 4 && j < 4 && h == 4 && hi == add(h, i) && hj == add(h, j);
    } else if n == 3 {
        let h: usize = 8;
        let hi: usize = (8 + i) as usize;
        let hj: usize = (8 + j) as usize;
        assert((i ^ j) < 8 && ((i ^ j) ^ j) == i
            && (hi ^ j) == add(h, i ^ j)
            && (i ^ hj) == add(h, i ^ j)
            && (hi ^ hj) == (i ^ j)) by (bit_vector)
            requires i < 8 && j < 8 && h == 8 && hi == add(h, i) && hj == add(h, j);
    } else if n == 4 {
        let h: usize = 16;
        let hi: usize = (16 + i) as usize;
        let hj: usize = (16 + j) as usize;
        assert((i ^ j) < 16 && ((i ^ j) ^ j) == i
            && (hi ^ j) == add(h, i ^ j)
            && (i ^ hj) == add(h, i ^ j)
            && (hi ^ hj) == (i ^ j)) by (bit_vector)
            requires i < 16 && j < 16 && h == 16 && hi == add(h, i) && hj == add(h, j);
    } else {
        assert((i ^ j) < 32 && ((i ^ j) ^ j) == i) by (bit_vector)
            requires i < 32 && j < 32;
    }
}

/// Finite integer sum `sum_{i=0}^{m-1} f(i)`.
pub open spec fn spec_sum(m: nat, f: spec_fn(nat) -> int) -> int
    decreases m,
{
    if m == 0 {
        0
    } else {
        spec_sum((m - 1) as nat, f) + f((m - 1) as nat)
    }
}

proof fn lemma_sum_congr(m: nat, f: spec_fn(nat) -> int, g: spec_fn(nat) -> int)
    requires
        forall|i: nat| i < m ==> #[trigger] f(i) == g(i),
    ensures
        spec_sum(m, f) == spec_sum(m, g),
    decreases m,
{
    if m > 0 {
        lemma_sum_congr((m - 1) as nat, f, g);
    }
}

proof fn lemma_sum_neg(m: nat, f: spec_fn(nat) -> int)
    ensures
        spec_sum(m, |i: nat| -f(i)) == -spec_sum(m, f),
    decreases m,
{
    if m > 0 {
        lemma_sum_neg((m - 1) as nat, f);
    }
}

proof fn lemma_sum_split(a: nat, b: nat, f: spec_fn(nat) -> int)
    ensures
        spec_sum(a + b, f) == spec_sum(a, f) + spec_sum(b, |i: nat| f(a + i)),
    decreases b,
{
    if b > 0 {
        lemma_sum_split(a, (b - 1) as nat, f);
    }
}

proof fn lemma_sum_xor_perm(n: nat, k: usize, f: spec_fn(nat) -> int)
    requires
        n <= 5,
        k < spec_pow2(n),
    ensures
        spec_sum(spec_pow2(n), |i: nat| f(((i as usize) ^ k) as nat)) == spec_sum(spec_pow2(n), f),
    decreases n,
{
    let f_xor = |i: nat| f(((i as usize) ^ k) as nat);
    if n == 0 {
        assert((0usize ^ 0usize) == 0usize) by (bit_vector);
        assert forall|i: nat| i < 1 implies #[trigger] f_xor(i) == f(i) by {
            assert(i == 0 && k == 0);
        };
        lemma_sum_congr(1, f_xor, f);
    } else {
        let p = (n - 1) as nat;
        let h = spec_pow2(p);
        assert(spec_pow2(n) == h + h);
        lemma_sum_split(h, h, f_xor);
        lemma_sum_split(h, h, f);

        let f_hi = |i: nat| f(h + i);
        let f_xor_hi = |i: nat| f_xor(h + i);

        if k < h {
            lemma_sum_xor_perm(p, k, f);
            let f_hi_xor = |i: nat| f_hi(((i as usize) ^ k) as nat);
            assert forall|i: nat| i < h implies #[trigger] f_xor_hi(i) == f_hi_xor(i) by {
                lemma_xor_pow2_props(p, i as usize, k);
            };
            lemma_sum_congr(h, f_xor_hi, f_hi_xor);
            lemma_sum_xor_perm(p, k, f_hi);
        } else {
            let k_lo: usize = (k - h) as usize;
            assert(k_lo < h);
            let f_hi_xor = |i: nat| f_hi(((i as usize) ^ k_lo) as nat);
            assert forall|i: nat| i < h implies #[trigger] f_xor(i) == f_hi_xor(i) by {
                lemma_xor_pow2_props(p, i as usize, k_lo);
            };
            lemma_sum_congr(h, f_xor, f_hi_xor);
            lemma_sum_xor_perm(p, k_lo, f_hi);

            let f_lo_xor = |i: nat| f(((i as usize) ^ k_lo) as nat);
            assert forall|i: nat| i < h implies #[trigger] f_xor_hi(i) == f_lo_xor(i) by {
                lemma_xor_pow2_props(p, i as usize, k_lo);
            };
            lemma_sum_congr(h, f_xor_hi, f_lo_xor);
            lemma_sum_xor_perm(p, k_lo, f);
        }
    }
}

/// Pure mathematical recursive Cayley-Dickson multiplication on `dim = 2^n`.
pub open spec fn spec_cd_mul_rec(n: nat, a: Seq<int>, b: Seq<int>, k: nat) -> int
    decreases n,
{
    if n == 0 {
        a[0] * b[0]
    } else {
        let p = (n - 1) as nat;
        let h = spec_pow2(p);
        let a0 = a.subrange(0, h as int);
        let a1 = a.subrange(h as int, (2 * h) as int);
        let b0 = b.subrange(0, h as int);
        let b1 = b.subrange(h as int, (2 * h) as int);
        let conj_b0 = Seq::new(h, |idx: int| if idx == 0 { b0[0] } else { -b0[idx] });
        let conj_b1 = Seq::new(h, |idx: int| if idx == 0 { b1[0] } else { -b1[idx] });
        if k < h {
            spec_cd_mul_rec(p, a0, b0, k) - spec_cd_mul_rec(p, conj_b1, a1, k)
        } else {
            spec_cd_mul_rec(p, b1, a0, (k - h) as nat)
                + spec_cd_mul_rec(p, a1, conj_b0, (k - h) as nat)
        }
    }
}

/// Pure mathematical sign-table bilinear accumulation on `dim = 2^n`.
pub open spec fn spec_cd_mul_table(n: nat, a: Seq<int>, b: Seq<int>, k: nat) -> int {
    spec_sum(spec_pow2(n), |i: nat|
        a[i as int] * spec_cd_sign(n, i, ((i as usize) ^ (k as usize)) as nat)
            * b[(((i as usize) ^ (k as usize)) as nat) as int]
    )
}

/// Helper: lower-half (`k < h`) inductive step for `lemma_cd_mul_rec_eq_table`.
proof fn lemma_cd_mul_step_lo(n: nat, a: Seq<int>, b: Seq<int>, k: nat)
    requires
        1 <= n <= 5,
        a.len() == spec_pow2(n),
        b.len() == spec_pow2(n),
        k < spec_pow2((n - 1) as nat),
        spec_cd_mul_rec((n - 1) as nat, a.subrange(0, spec_pow2((n - 1) as nat) as int), b.subrange(0, spec_pow2((n - 1) as nat) as int), k)
            == spec_cd_mul_table((n - 1) as nat, a.subrange(0, spec_pow2((n - 1) as nat) as int), b.subrange(0, spec_pow2((n - 1) as nat) as int), k),
        spec_cd_mul_rec((n - 1) as nat,
            Seq::new(spec_pow2((n - 1) as nat), |idx: int| if idx == 0 { b.subrange(spec_pow2((n - 1) as nat) as int, (2 * spec_pow2((n - 1) as nat)) as int)[0] } else { -b.subrange(spec_pow2((n - 1) as nat) as int, (2 * spec_pow2((n - 1) as nat)) as int)[idx] }),
            a.subrange(spec_pow2((n - 1) as nat) as int, (2 * spec_pow2((n - 1) as nat)) as int), k)
            == spec_cd_mul_table((n - 1) as nat,
            Seq::new(spec_pow2((n - 1) as nat), |idx: int| if idx == 0 { b.subrange(spec_pow2((n - 1) as nat) as int, (2 * spec_pow2((n - 1) as nat)) as int)[0] } else { -b.subrange(spec_pow2((n - 1) as nat) as int, (2 * spec_pow2((n - 1) as nat)) as int)[idx] }),
            a.subrange(spec_pow2((n - 1) as nat) as int, (2 * spec_pow2((n - 1) as nat)) as int), k),
    ensures
        spec_cd_mul_rec(n, a, b, k) == spec_cd_mul_table(n, a, b, k),
{
    let p = (n - 1) as nat;
    let h = spec_pow2(p);
    let a0 = a.subrange(0, h as int);
    let a1 = a.subrange(h as int, (2 * h) as int);
    let b0 = b.subrange(0, h as int);
    let b1 = b.subrange(h as int, (2 * h) as int);
    let conj_b1 = Seq::new(h, |idx: int| if idx == 0 { b1[0] } else { -b1[idx] });

    let full_term = |i: nat|
        a[i as int] * spec_cd_sign(n, i, ((i as usize) ^ (k as usize)) as nat)
            * b[(((i as usize) ^ (k as usize)) as nat) as int];
    lemma_sum_split(h, h, full_term);

    let ac_term = |i: nat|
        a0[i as int] * spec_cd_sign(p, i, ((i as usize) ^ (k as usize)) as nat)
            * b0[(((i as usize) ^ (k as usize)) as nat) as int];
    assert forall|i: nat| i < h implies #[trigger] full_term(i) == ac_term(i) by {
        lemma_xor_pow2_props(p, i as usize, k as usize);
    };
    lemma_sum_congr(h, full_term, ac_term);
    assert(spec_sum(h, ac_term) == spec_cd_mul_table(p, a0, b0, k));

    let db_term = |i: nat|
        conj_b1[i as int] * spec_cd_sign(p, i, ((i as usize) ^ (k as usize)) as nat)
            * a1[(((i as usize) ^ (k as usize)) as nat) as int];
    let neg_db_term = |i: nat| -db_term(i);
    lemma_sum_neg(h, db_term);
    lemma_sum_xor_perm(p, k as usize, neg_db_term);

    let hi_term = |i: nat| full_term(h + i);
    let neg_db_xor = |i: nat| neg_db_term(((i as usize) ^ (k as usize)) as nat);
    assert forall|i: nat| i < h implies #[trigger] hi_term(i) == neg_db_xor(i) by {
        lemma_xor_pow2_props(p, i as usize, k as usize);
        let j = ((i as usize) ^ (k as usize)) as nat;
        assert(j < h);
        assert(((j as usize) ^ (k as usize)) == i as usize);
        let s = spec_cd_sign(p, j, i);
        let x = a[(h + i) as int];
        let y = b[(h + j) as int];
        if j == 0 {
            assert(spec_cd_sign(n, h + i, h + j) == -s);
            assert(conj_b1[0] == y);
            assert(x * (-s) * y == -(y * s * x)) by (nonlinear_arith);
        } else {
            assert(spec_cd_sign(n, h + i, h + j) == s);
            assert(conj_b1[j as int] == -y);
            assert(x * s * y == -((-y) * s * x)) by (nonlinear_arith);
        }
    };
    lemma_sum_congr(h, hi_term, neg_db_xor);
    assert(spec_sum(h, db_term) == spec_cd_mul_table(p, conj_b1, a1, k));
}

/// Helper: upper-half (`k >= h`) inductive step for `lemma_cd_mul_rec_eq_table`.
proof fn lemma_cd_mul_step_hi(n: nat, a: Seq<int>, b: Seq<int>, k: nat)
    requires
        1 <= n <= 5,
        a.len() == spec_pow2(n),
        b.len() == spec_pow2(n),
        spec_pow2((n - 1) as nat) <= k < spec_pow2(n),
        spec_cd_mul_rec((n - 1) as nat,
            b.subrange(spec_pow2((n - 1) as nat) as int, (2 * spec_pow2((n - 1) as nat)) as int),
            a.subrange(0, spec_pow2((n - 1) as nat) as int),
            (k - spec_pow2((n - 1) as nat)) as nat)
            == spec_cd_mul_table((n - 1) as nat,
            b.subrange(spec_pow2((n - 1) as nat) as int, (2 * spec_pow2((n - 1) as nat)) as int),
            a.subrange(0, spec_pow2((n - 1) as nat) as int),
            (k - spec_pow2((n - 1) as nat)) as nat),
        spec_cd_mul_rec((n - 1) as nat,
            a.subrange(spec_pow2((n - 1) as nat) as int, (2 * spec_pow2((n - 1) as nat)) as int),
            Seq::new(spec_pow2((n - 1) as nat), |idx: int| if idx == 0 { b.subrange(0, spec_pow2((n - 1) as nat) as int)[0] } else { -b.subrange(0, spec_pow2((n - 1) as nat) as int)[idx] }),
            (k - spec_pow2((n - 1) as nat)) as nat)
            == spec_cd_mul_table((n - 1) as nat,
            a.subrange(spec_pow2((n - 1) as nat) as int, (2 * spec_pow2((n - 1) as nat)) as int),
            Seq::new(spec_pow2((n - 1) as nat), |idx: int| if idx == 0 { b.subrange(0, spec_pow2((n - 1) as nat) as int)[0] } else { -b.subrange(0, spec_pow2((n - 1) as nat) as int)[idx] }),
            (k - spec_pow2((n - 1) as nat)) as nat),
    ensures
        spec_cd_mul_rec(n, a, b, k) == spec_cd_mul_table(n, a, b, k),
{
    let p = (n - 1) as nat;
    let h = spec_pow2(p);
    let k_lo = (k - h) as nat;
    let a0 = a.subrange(0, h as int);
    let a1 = a.subrange(h as int, (2 * h) as int);
    let b0 = b.subrange(0, h as int);
    let b1 = b.subrange(h as int, (2 * h) as int);
    let conj_b0 = Seq::new(h, |idx: int| if idx == 0 { b0[0] } else { -b0[idx] });

    let full_term = |i: nat|
        a[i as int] * spec_cd_sign(n, i, ((i as usize) ^ (k as usize)) as nat)
            * b[(((i as usize) ^ (k as usize)) as nat) as int];
    lemma_sum_split(h, h, full_term);

    let da_term = |i: nat|
        b1[i as int] * spec_cd_sign(p, i, ((i as usize) ^ (k_lo as usize)) as nat)
            * a0[(((i as usize) ^ (k_lo as usize)) as nat) as int];
    lemma_sum_xor_perm(p, k_lo as usize, da_term);

    let da_xor = |i: nat| da_term(((i as usize) ^ (k_lo as usize)) as nat);
    assert forall|i: nat| i < h implies #[trigger] full_term(i) == da_xor(i) by {
        lemma_xor_pow2_props(p, i as usize, k_lo as usize);
        let j = ((i as usize) ^ (k_lo as usize)) as nat;
        assert(j < h);
        let s = spec_cd_sign(p, j, i);
        let x = a[i as int];
        let y = b[(h + j) as int];
        assert(x * s * y == y * s * x) by (nonlinear_arith);
    };
    lemma_sum_congr(h, full_term, da_xor);
    assert(spec_sum(h, da_term) == spec_cd_mul_table(p, b1, a0, k_lo));

    let hi_term = |i: nat| full_term(h + i);
    let bc_term = |i: nat|
        a1[i as int] * spec_cd_sign(p, i, ((i as usize) ^ (k_lo as usize)) as nat)
            * conj_b0[(((i as usize) ^ (k_lo as usize)) as nat) as int];
    assert forall|i: nat| i < h implies #[trigger] hi_term(i) == bc_term(i) by {
        lemma_xor_pow2_props(p, i as usize, k_lo as usize);
        let j = ((i as usize) ^ (k_lo as usize)) as nat;
        assert(j < h);
        let s = spec_cd_sign(p, i, j);
        let x = a[(h + i) as int];
        let y = b[j as int];
        if j == 0 {
            assert(spec_cd_sign(n, h + i, j) == s);
            assert(conj_b0[0] == y);
        } else {
            assert(spec_cd_sign(n, h + i, j) == -s);
            assert(conj_b0[j as int] == -y);
            assert(x * (-s) * y == x * s * (-y)) by (nonlinear_arith);
        }
    };
    lemma_sum_congr(h, hi_term, bc_term);
    assert(spec_sum(h, bc_term) == spec_cd_mul_table(p, a1, conj_b0, k_lo));
}

/// **Core Theorem**: For every dimension `2^n` (`n <= 5`), arbitrary integer sequences `a, b`,
/// and every lane `k < 2^n`, recursive Cayley-Dickson doubling equals the sign-table sum.
pub proof fn lemma_cd_mul_rec_eq_table(n: nat, a: Seq<int>, b: Seq<int>, k: nat)
    requires
        n <= 5,
        a.len() == spec_pow2(n),
        b.len() == spec_pow2(n),
        k < spec_pow2(n),
    ensures
        spec_cd_mul_rec(n, a, b, k) == spec_cd_mul_table(n, a, b, k),
    decreases n,
{
    if n == 0 {
        assert((0usize ^ 0usize) == 0usize) by (bit_vector);
        let t = |i: nat|
            a[i as int] * spec_cd_sign(0, i, ((i as usize) ^ (k as usize)) as nat)
                * b[(((i as usize) ^ (k as usize)) as nat) as int];
        reveal_with_fuel(spec_sum, 2);
        assert(spec_sum(1, t) == t(0));
        assert(t(0) == a[0] * 1 * b[0]);
        assert(a[0] * 1 * b[0] == a[0] * b[0]) by (nonlinear_arith);
    } else {
        let p = (n - 1) as nat;
        let h = spec_pow2(p);
        let a0 = a.subrange(0, h as int);
        let a1 = a.subrange(h as int, (2 * h) as int);
        let b0 = b.subrange(0, h as int);
        let b1 = b.subrange(h as int, (2 * h) as int);
        let conj_b0 = Seq::new(h, |idx: int| if idx == 0 { b0[0] } else { -b0[idx] });
        let conj_b1 = Seq::new(h, |idx: int| if idx == 0 { b1[0] } else { -b1[idx] });
        if k < h {
            lemma_cd_mul_rec_eq_table(p, a0, b0, k);
            lemma_cd_mul_rec_eq_table(p, conj_b1, a1, k);
            lemma_cd_mul_step_lo(n, a, b, k);
        } else {
            let k_lo = (k - h) as nat;
            lemma_cd_mul_rec_eq_table(p, b1, a0, k_lo);
            lemma_cd_mul_rec_eq_table(p, a1, conj_b0, k_lo);
            lemma_cd_mul_step_hi(n, a, b, k);
        }
    }
}

proof fn lemma_term_bound(ai: int, bi: int, si: int)
    requires
        -32768 <= ai && ai <= 32768,
        -32768 <= bi && bi <= 32768,
        si == 1 || si == -1,
    ensures
        -MAX_TERM_ABS <= ai * si * bi && ai * si * bi <= MAX_TERM_ABS,
{
    assert(-1_073_741_824 <= ai * si * bi && ai * si * bi <= 1_073_741_824) by (nonlinear_arith)
        requires
            -32768 <= ai && ai <= 32768,
            -32768 <= bi && bi <= 32768,
            si == 1 || si == -1;
}

proof fn lemma_cd_mul_table_bound(n: nat, a: Seq<int>, b: Seq<int>, k: nat)
    requires
        n <= 5,
        a.len() == spec_pow2(n),
        b.len() == spec_pow2(n),
        k < spec_pow2(n),
        forall|i: int| 0 <= i < a.len() ==> -32768 <= a[i] && a[i] <= 32768,
        forall|i: int| 0 <= i < b.len() ==> -32768 <= b[i] && b[i] <= 32768,
    ensures
        -(spec_pow2(n) as int * MAX_TERM_ABS) <= spec_cd_mul_table(n, a, b, k),
        spec_cd_mul_table(n, a, b, k) <= (spec_pow2(n) as int * MAX_TERM_ABS),
{
    let term = |i: nat|
        a[i as int] * spec_cd_sign(n, i, ((i as usize) ^ (k as usize)) as nat)
            * b[(((i as usize) ^ (k as usize)) as nat) as int];
    lemma_sum_bound(spec_pow2(n), MAX_TERM_ABS as int, term, n, a, b, k);
}

proof fn lemma_sum_bound(
    m: nat,
    bound: int,
    f: spec_fn(nat) -> int,
    n: nat,
    a: Seq<int>,
    b: Seq<int>,
    k: nat,
)
    requires
        n <= 5,
        m <= spec_pow2(n),
        bound == MAX_TERM_ABS,
        a.len() == spec_pow2(n),
        b.len() == spec_pow2(n),
        k < spec_pow2(n),
        forall|i: int| 0 <= i < a.len() ==> -32768 <= a[i] && a[i] <= 32768,
        forall|i: int| 0 <= i < b.len() ==> -32768 <= b[i] && b[i] <= 32768,
        forall|i: nat| i < m ==> f(i) == a[i as int]
            * spec_cd_sign(n, i, ((i as usize) ^ (k as usize)) as nat)
            * b[(((i as usize) ^ (k as usize)) as nat) as int],
    ensures
        -(m as int * bound) <= spec_sum(m, f) && spec_sum(m, f) <= (m as int * bound),
    decreases m,
{
    if m > 0 {
        let prev = (m - 1) as nat;
        lemma_sum_bound(prev, bound, f, n, a, b, k);
        lemma_xor_pow2_props(n, prev as usize, k as usize);
        let j = ((prev as usize) ^ (k as usize)) as nat;
        lemma_cd_sign_pm_one(n, prev, j);
        lemma_term_bound(a[prev as int], b[j as int], spec_cd_sign(n, prev, j));
        assert((m as int) * bound == (prev as int) * bound + bound) by (nonlinear_arith)
            requires m == prev + 1;
    }
}

/// Executable Cayley-Dickson basis sign `cd_basis_sign` matching `pathion.rs`.
pub fn cd_basis_sign(log_dim: usize, i: usize, j: usize) -> (res: i32)
    requires
        log_dim <= 5,
        i < spec_pow2(log_dim as nat),
        j < spec_pow2(log_dim as nat),
    ensures
        res as int == spec_cd_sign(log_dim as nat, i as nat, j as nat),
        res == 1 || res == -1,
    decreases log_dim,
{
    if log_dim == 0 {
        1
    } else {
        let p = log_dim - 1;
        let h: usize = 1usize << p;
        proof {
            assert(h as nat == spec_pow2(p as nat)) by {
                if p == 0 { assert((1usize << 0usize) == 1usize) by (bit_vector); }
                else if p == 1 { assert((1usize << 1usize) == 2usize) by (bit_vector); }
                else if p == 2 { assert((1usize << 2usize) == 4usize) by (bit_vector); }
                else if p == 3 { assert((1usize << 3usize) == 8usize) by (bit_vector); }
                else { assert(p == 4); assert((1usize << 4usize) == 16usize) by (bit_vector); }
            };
        }
        if i < h && j < h {
            cd_basis_sign(p, i, j)
        } else if i < h && j >= h {
            cd_basis_sign(p, j - h, i)
        } else if i >= h && j < h {
            let s = cd_basis_sign(p, i - h, j);
            if j == 0 { s } else { -s }
        } else {
            let jp = j - h;
            let s = cd_basis_sign(p, jp, i - h);
            if jp == 0 { -s } else { s }
        }
    }
}

/// Executable overflow-free sign-table `i64` bilinear accumulation for `PathionQ88`,
/// matching `triad_core_rs::simd::pathion_q88_accum_i64`.
pub fn pathion_accum_i64(a: &[i16; 32], b: &[i16; 32]) -> (acc: [i64; 32])
    ensures
        forall|k: int| 0 <= k < 32 ==> {
            let a_seq = Seq::new(32, |idx: int| a[idx] as int);
            let b_seq = Seq::new(32, |idx: int| b[idx] as int);
            &&& ((#[trigger] acc[k]) as int) == spec_cd_mul_table(5, a_seq, b_seq, k as nat)
            &&& -MAX_ACCUM_ABS <= (acc[k] as int)
            &&& (acc[k] as int) <= MAX_ACCUM_ABS
        },
{
    let mut acc = [0i64; 32];
    let ghost a_seq = Seq::new(32, |idx: int| a[idx] as int);
    let ghost b_seq = Seq::new(32, |idx: int| b[idx] as int);

    let mut k: usize = 0;
    while k < 32
        invariant
            0 <= k <= 32,
            a_seq == Seq::new(32, |idx: int| a[idx] as int),
            b_seq == Seq::new(32, |idx: int| b[idx] as int),
            forall|m: int| 0 <= m < k ==> {
                &&& ((#[trigger] acc[m]) as int) == spec_cd_mul_table(5, a_seq, b_seq, m as nat)
                &&& -MAX_ACCUM_ABS <= (acc[m] as int)
                &&& (acc[m] as int) <= MAX_ACCUM_ABS
            },
        decreases 32 - k,
    {
        let mut sum: i64 = 0;
        let ghost term = |i: nat|
            a_seq[i as int] * spec_cd_sign(5, i, ((i as usize) ^ k) as nat)
                * b_seq[(((i as usize) ^ k) as nat) as int];
        let mut i: usize = 0;
        while i < 32
            invariant
                0 <= k < 32,
                0 <= i <= 32,
                a_seq == Seq::new(32, |idx: int| a[idx] as int),
                b_seq == Seq::new(32, |idx: int| b[idx] as int),
                term == (|idx: nat|
                    a_seq[idx as int] * spec_cd_sign(5, idx, ((idx as usize) ^ k) as nat)
                        * b_seq[(((idx as usize) ^ k) as nat) as int]),
                (sum as int) == spec_sum(i as nat, term),
                -(i as int * MAX_TERM_ABS) <= (sum as int),
                (sum as int) <= (i as int * MAX_TERM_ABS),
            decreases 32 - i,
        {
            proof {
                lemma_xor_pow2_props(5, i, k);
            }
            let j: usize = i ^ k;
            let s: i32 = cd_basis_sign(5, i, j);
            let ai: i64 = a[i] as i64;
            let bj: i64 = b[j] as i64;
            let si: i64 = s as i64;
            proof {
                lemma_term_bound(ai as int, bj as int, si as int);
                assert(-1_073_741_824 <= (ai as int) * (si as int) * (bj as int)
                    && (ai as int) * (si as int) * (bj as int) <= 1_073_741_824);
                assert(-32768 <= (ai as int) * (si as int) && (ai as int) * (si as int) <= 32768)
                    by (nonlinear_arith)
                    requires -32768 <= ai <= 32767 && (si == 1 || si == -1);
                assert(((i + 1) as int) * MAX_TERM_ABS == (i as int) * MAX_TERM_ABS + MAX_TERM_ABS)
                    by (nonlinear_arith);
            }
            let prod: i64 = (ai * si) * bj;
            sum = sum + prod;
            i = i + 1;
        }
        acc[k] = sum;
        k = k + 1;
    }
    acc
}

/// Executable textbook recursive Cayley-Dickson multiplication on `dim = 2^log_dim` (`log_dim <= 5`),
/// matching `triad_core_rs::pathion::cd_mul_recursive_i64`, proved overflow-free and equal to
/// `spec_cd_mul_rec` (and therefore bit-identical to `pathion_accum_i64` at `log_dim == 5`).
pub fn cd_mul_recursive_i64(
    log_dim: usize,
    a: &[i64],
    b: &[i64],
    out: &mut [i64],
)
    requires
        log_dim <= 5,
        a.len() == spec_pow2(log_dim as nat),
        b.len() == spec_pow2(log_dim as nat),
        old(out).len() == spec_pow2(log_dim as nat),
        forall|i: int| 0 <= i < a.len() ==> -32768 <= a[i] && a[i] <= 32768,
        forall|i: int| 0 <= i < b.len() ==> -32768 <= b[i] && b[i] <= 32768,
    ensures
        final(out).len() == old(out).len(),
        forall|k: int| 0 <= k < final(out).len() ==> {
            let a_seq = Seq::new(a.len() as nat, |idx: int| a[idx] as int);
            let b_seq = Seq::new(b.len() as nat, |idx: int| b[idx] as int);
            &&& ((#[trigger] final(out)[k]) as int) == spec_cd_mul_rec(log_dim as nat, a_seq, b_seq, k as nat)
            &&& (final(out)[k] as int) == spec_cd_mul_table(log_dim as nat, a_seq, b_seq, k as nat)
            &&& -(spec_pow2(log_dim as nat) as int * MAX_TERM_ABS) <= (final(out)[k] as int)
            &&& (final(out)[k] as int) <= (spec_pow2(log_dim as nat) as int * MAX_TERM_ABS)
        },
    decreases log_dim,
{
    let ghost a_seq = Seq::new(a.len() as nat, |idx: int| a[idx] as int);
    let ghost b_seq = Seq::new(b.len() as nat, |idx: int| b[idx] as int);
    if log_dim == 0 {
        proof {
            assert(spec_pow2(0) == 1);
            lemma_term_bound(a[0] as int, b[0] as int, 1);
            lemma_cd_mul_rec_eq_table(0, a_seq, b_seq, 0);
        }
        out[0] = a[0] * b[0];
        return;
    }

    let p = log_dim - 1;
    let h: usize = 1usize << p;
    proof {
        assert(h as nat == spec_pow2(p as nat)) by {
            if p == 0 { assert((1usize << 0usize) == 1usize) by (bit_vector); }
            else if p == 1 { assert((1usize << 1usize) == 2usize) by (bit_vector); }
            else if p == 2 { assert((1usize << 2usize) == 4usize) by (bit_vector); }
            else if p == 3 { assert((1usize << 3usize) == 8usize) by (bit_vector); }
            else { assert(p == 4); assert((1usize << 4usize) == 16usize) by (bit_vector); }
        };
        assert(spec_pow2(log_dim as nat) == 2 * h as nat);
    }

    let mut a0 = [0i64; 16];
    let mut a1 = [0i64; 16];
    let mut b0 = [0i64; 16];
    let mut b1 = [0i64; 16];
    let mut conj_b0 = [0i64; 16];
    let mut conj_b1 = [0i64; 16];

    let mut idx: usize = 0;
    while idx < h
        invariant
            0 <= idx <= h,
            h <= 16,
            a.len() == 2 * h,
            b.len() == 2 * h,
            forall|i: int| 0 <= i < a.len() ==> -32768 <= a[i] && a[i] <= 32768,
            forall|i: int| 0 <= i < b.len() ==> -32768 <= b[i] && b[i] <= 32768,
            forall|i: int| 0 <= i < idx ==> a0[i] == a[i],
            forall|i: int| 0 <= i < idx ==> a1[i] == a[h + i],
            forall|i: int| 0 <= i < idx ==> b0[i] == b[i],
            forall|i: int| 0 <= i < idx ==> b1[i] == b[h + i],
            forall|i: int| 0 <= i < idx ==>
                ((#[trigger] conj_b0[i]) as int) == (if i == 0 { b[0] as int } else { -(b[i] as int) }),
            forall|i: int| 0 <= i < idx ==>
                ((#[trigger] conj_b1[i]) as int) == (if i == 0 { b[h as int] as int } else { -(b[h + i] as int) }),
        decreases h - idx,
    {
        a0[idx] = a[idx];
        a1[idx] = a[h + idx];
        b0[idx] = b[idx];
        b1[idx] = b[h + idx];
        if idx == 0 {
            conj_b0[0] = b[0];
            conj_b1[0] = b[h];
        } else {
            conj_b0[idx] = -b[idx];
            conj_b1[idx] = -b[h + idx];
        }
        idx = idx + 1;
    }

    let mut ac = [0i64; 16];
    let mut db = [0i64; 16];
    let mut da = [0i64; 16];
    let mut bc = [0i64; 16];

    let a0_s: &[i64] = &a0[0..h];
    let a1_s: &[i64] = &a1[0..h];
    let b0_s: &[i64] = &b0[0..h];
    let b1_s: &[i64] = &b1[0..h];
    let cb0_s: &[i64] = &conj_b0[0..h];
    let cb1_s: &[i64] = &conj_b1[0..h];

    cd_mul_recursive_i64(p, a0_s, b0_s, &mut ac[0..h]);
    cd_mul_recursive_i64(p, cb1_s, a1_s, &mut db[0..h]);
    cd_mul_recursive_i64(p, b1_s, a0_s, &mut da[0..h]);
    cd_mul_recursive_i64(p, a1_s, cb0_s, &mut bc[0..h]);

    let ghost a0_seq = a_seq.subrange(0, h as int);
    let ghost a1_seq = a_seq.subrange(h as int, (2 * h) as int);
    let ghost b0_seq = b_seq.subrange(0, h as int);
    let ghost b1_seq = b_seq.subrange(h as int, (2 * h) as int);
    let ghost cb0_seq = Seq::new(h as nat, |i: int| if i == 0 { b0_seq[0] } else { -b0_seq[i] });
    let ghost cb1_seq = Seq::new(h as nat, |i: int| if i == 0 { b1_seq[0] } else { -b1_seq[i] });

    proof {
        assert(Seq::new(a0_s.len() as nat, |i: int| a0_s[i] as int) =~= a0_seq);
        assert(Seq::new(a1_s.len() as nat, |i: int| a1_s[i] as int) =~= a1_seq);
        assert(Seq::new(b0_s.len() as nat, |i: int| b0_s[i] as int) =~= b0_seq);
        assert(Seq::new(b1_s.len() as nat, |i: int| b1_s[i] as int) =~= b1_seq);
        assert(Seq::new(cb0_s.len() as nat, |i: int| cb0_s[i] as int) =~= cb0_seq);
        assert(Seq::new(cb1_s.len() as nat, |i: int| cb1_s[i] as int) =~= cb1_seq);
        assert forall|i: int| 0 <= i < h implies {
            &&& ((#[trigger] ac[i]) as int) == spec_cd_mul_rec(p as nat, a0_seq, b0_seq, i as nat)
            &&& (db[i] as int) == spec_cd_mul_rec(p as nat, cb1_seq, a1_seq, i as nat)
            &&& (da[i] as int) == spec_cd_mul_rec(p as nat, b1_seq, a0_seq, i as nat)
            &&& (bc[i] as int) == spec_cd_mul_rec(p as nat, a1_seq, cb0_seq, i as nat)
            &&& -(h as int * MAX_TERM_ABS) <= (ac[i] as int) && (ac[i] as int) <= (h as int * MAX_TERM_ABS)
            &&& -(h as int * MAX_TERM_ABS) <= (db[i] as int) && (db[i] as int) <= (h as int * MAX_TERM_ABS)
            &&& -(h as int * MAX_TERM_ABS) <= (da[i] as int) && (da[i] as int) <= (h as int * MAX_TERM_ABS)
            &&& -(h as int * MAX_TERM_ABS) <= (bc[i] as int) && (bc[i] as int) <= (h as int * MAX_TERM_ABS)
        } by {};
    }

    let mut k: usize = 0;
    while k < h
        invariant
            0 <= k <= h,
            1 <= log_dim <= 5,
            p == log_dim - 1,
            h <= 16,
            h as nat == spec_pow2(p as nat),
            spec_pow2(log_dim as nat) == 2 * h as nat,
            a.len() == 2 * h,
            b.len() == 2 * h,
            out.len() == 2 * h,
            a_seq == Seq::new(a.len() as nat, |i: int| a[i] as int),
            b_seq == Seq::new(b.len() as nat, |i: int| b[i] as int),
            a0_seq == a_seq.subrange(0, h as int),
            a1_seq == a_seq.subrange(h as int, (2 * h) as int),
            b0_seq == b_seq.subrange(0, h as int),
            b1_seq == b_seq.subrange(h as int, (2 * h) as int),
            cb0_seq == Seq::new(h as nat, |i: int| if i == 0 { b0_seq[0] } else { -b0_seq[i] }),
            cb1_seq == Seq::new(h as nat, |i: int| if i == 0 { b1_seq[0] } else { -b1_seq[i] }),
            forall|i: int| 0 <= i < h ==> {
                &&& ((#[trigger] ac[i]) as int) == spec_cd_mul_rec(p as nat, a0_seq, b0_seq, i as nat)
                &&& (db[i] as int) == spec_cd_mul_rec(p as nat, cb1_seq, a1_seq, i as nat)
                &&& (da[i] as int) == spec_cd_mul_rec(p as nat, b1_seq, a0_seq, i as nat)
                &&& (bc[i] as int) == spec_cd_mul_rec(p as nat, a1_seq, cb0_seq, i as nat)
                &&& -(h as int * MAX_TERM_ABS) <= (ac[i] as int) && (ac[i] as int) <= (h as int * MAX_TERM_ABS)
                &&& -(h as int * MAX_TERM_ABS) <= (db[i] as int) && (db[i] as int) <= (h as int * MAX_TERM_ABS)
                &&& -(h as int * MAX_TERM_ABS) <= (da[i] as int) && (da[i] as int) <= (h as int * MAX_TERM_ABS)
                &&& -(h as int * MAX_TERM_ABS) <= (bc[i] as int) && (bc[i] as int) <= (h as int * MAX_TERM_ABS)
            },
            forall|i: int| 0 <= i < k ==>
                ((#[trigger] out[i]) as int) == spec_cd_mul_rec(log_dim as nat, a_seq, b_seq, i as nat),
            forall|i: int| h as int <= i < (h + k) as int ==>
                ((#[trigger] out[i]) as int) == spec_cd_mul_rec(log_dim as nat, a_seq, b_seq, i as nat),
        decreases h - k,
    {
        proof {
            assert(h as int * MAX_TERM_ABS <= 16 * MAX_TERM_ABS);
            assert(spec_cd_mul_rec(log_dim as nat, a_seq, b_seq, k as nat)
                == spec_cd_mul_rec(p as nat, a0_seq, b0_seq, k as nat)
                    - spec_cd_mul_rec(p as nat, cb1_seq, a1_seq, k as nat));
            assert(spec_cd_mul_rec(log_dim as nat, a_seq, b_seq, (h + k) as nat)
                == spec_cd_mul_rec(p as nat, b1_seq, a0_seq, k as nat)
                    + spec_cd_mul_rec(p as nat, a1_seq, cb0_seq, k as nat));
            assert(ac[k as int] == ac[k as int]); // trigger
        }
        out[k] = ac[k] - db[k];
        out[h + k] = da[k] + bc[k];
        k = k + 1;
    }

    proof {
        assert forall|m: int| 0 <= m < out.len() implies {
            &&& ((#[trigger] out[m]) as int) == spec_cd_mul_rec(log_dim as nat, a_seq, b_seq, m as nat)
            &&& (out[m] as int) == spec_cd_mul_table(log_dim as nat, a_seq, b_seq, m as nat)
            &&& -(spec_pow2(log_dim as nat) as int * MAX_TERM_ABS) <= (out[m] as int)
            &&& (out[m] as int) <= (spec_pow2(log_dim as nat) as int * MAX_TERM_ABS)
        } by {
            lemma_cd_mul_rec_eq_table(log_dim as nat, a_seq, b_seq, m as nat);
            lemma_cd_mul_table_bound(log_dim as nat, a_seq, b_seq, m as nat);
        };
    }
}

/// Top-level proof theorem: `cd_mul_recursive_i64` on 32D `PathionQ88` operands is bit-identical
/// to `pathion_accum_i64` for ALL `a, b in [i16::MIN, i16::MAX]^32`.
pub fn verify_pathion_recursive_eq_table(a: &[i16; 32], b: &[i16; 32]) -> (acc: [i64; 32])
    ensures
        forall|k: int| 0 <= k < 32 ==> {
            let a_seq = Seq::new(32, |idx: int| a[idx] as int);
            let b_seq = Seq::new(32, |idx: int| b[idx] as int);
            &&& ((#[trigger] acc[k]) as int) == spec_cd_mul_rec(5, a_seq, b_seq, k as nat)
            &&& (acc[k] as int) == spec_cd_mul_table(5, a_seq, b_seq, k as nat)
            &&& -MAX_ACCUM_ABS <= (acc[k] as int)
            &&& (acc[k] as int) <= MAX_ACCUM_ABS
        },
{
    let table_acc = pathion_accum_i64(a, b);
    let mut a64 = [0i64; 32];
    let mut b64 = [0i64; 32];
    let mut i: usize = 0;
    while i < 32
        invariant
            0 <= i <= 32,
            forall|idx: int| 0 <= idx < i ==> a64[idx] == a[idx] as i64 && b64[idx] == b[idx] as i64,
        decreases 32 - i,
    {
        a64[i] = a[i] as i64;
        b64[i] = b[i] as i64;
        i = i + 1;
    }
    let mut rec_acc = [0i64; 32];
    cd_mul_recursive_i64(5, &a64, &b64, &mut rec_acc);
    proof {
        let a_seq = Seq::new(32, |idx: int| a[idx] as int);
        let b_seq = Seq::new(32, |idx: int| b[idx] as int);
        assert(Seq::new(32, |idx: int| a64[idx] as int) =~= a_seq);
        assert(Seq::new(32, |idx: int| b64[idx] as int) =~= b_seq);
        assert forall|k: int| 0 <= k < 32 implies rec_acc[k] == table_acc[k] by {};
    }
    table_acc
}

/// Saturating `Q8.8` narrowing: clamps `(acc >> 8)` to `[i16::MIN, i16::MAX]`.
pub fn finalize_q88_saturating(acc: &[i64; 32]) -> (lanes: [i16; 32])
    ensures
        forall|k: int| 0 <= k < 32 ==> {
            let shifted = (acc[k] >> 8) as int;
            &&& -32768 <= ((#[trigger] lanes[k]) as int) && (lanes[k] as int) <= 32767
            &&& (shifted < -32768 ==> lanes[k] == i16::MIN)
            &&& (shifted > 32767 ==> lanes[k] == i16::MAX)
            &&& (-32768 <= shifted && shifted <= 32767 ==> (lanes[k] as int) == shifted)
        },
{
    let mut lanes = [0i16; 32];
    let mut k: usize = 0;
    while k < 32
        invariant
            0 <= k <= 32,
            forall|m: int| 0 <= m < k ==> {
                let shifted = (acc[m] >> 8) as int;
                &&& -32768 <= ((#[trigger] lanes[m]) as int) && (lanes[m] as int) <= 32767
                &&& (shifted < -32768 ==> lanes[m] == i16::MIN)
                &&& (shifted > 32767 ==> lanes[m] == i16::MAX)
                &&& (-32768 <= shifted && shifted <= 32767 ==> (lanes[m] as int) == shifted)
            },
        decreases 32 - k,
    {
        let shifted: i64 = acc[k] >> 8;
        lanes[k] = if shifted < (i16::MIN as i64) {
            i16::MIN
        } else if shifted > (i16::MAX as i64) {
            i16::MAX
        } else {
            shifted as i16
        };
        k = k + 1;
    }
    lanes
}

/// Wrapping `Q8.8` narrowing: truncates `(acc >> 8)` modulo `2^16`.
pub fn finalize_q88_wrapping(acc: &[i64; 32]) -> (lanes: [i16; 32])
    ensures
        forall|k: int| 0 <= k < 32 ==> {
            &&& lanes[k] == ((acc[k] >> 8) as i16)
            &&& -32768 <= (lanes[k] as int) && (lanes[k] as int) <= 32767
        },
{
    let mut lanes = [0i16; 32];
    let mut k: usize = 0;
    while k < 32
        invariant
            0 <= k <= 32,
            forall|m: int| 0 <= m < k ==> lanes[m] == ((acc[m] >> 8) as i16),
        decreases 32 - k,
    {
        lanes[k] = (acc[k] >> 8) as i16;
        k = k + 1;
    }
    lanes
}

/// Complete verified `PathionQ88` multiplication mirroring `pathion_q88_mul`.
pub fn pathion_q88_mul(a: &[i16; 32], b: &[i16; 32], mode: u32) -> (out: [i16; 32])
    requires
        mode == PATHION_Q88_SATURATING || mode == PATHION_Q88_WRAPPING,
    ensures
        forall|k: int| 0 <= k < 32 ==> -32768 <= (out[k] as int) && (out[k] as int) <= 32767,
{
    let acc = pathion_accum_i64(a, b);
    if mode == PATHION_Q88_WRAPPING {
        finalize_q88_wrapping(&acc)
    } else {
        finalize_q88_saturating(&acc)
    }
}

/// Verified saturating conjugate mirroring `PathionQ88::conj_saturating`.
pub fn pathion_conj_saturating(a: &[i16; 32]) -> (out: [i16; 32])
    ensures
        out[0] == a[0],
        forall|k: int| 1 <= k < 32 ==> {
            &&& (a[k] == i16::MIN ==> out[k] == i16::MAX)
            &&& (a[k] != i16::MIN ==> (out[k] as int) == -(a[k] as int))
        },
{
    let mut out = *a;
    let mut i: usize = 1;
    while i < 32
        invariant
            1 <= i <= 32,
            out[0] == a[0],
            forall|k: int| 1 <= k < i ==> {
                &&& (a[k] == i16::MIN ==> out[k] == i16::MAX)
                &&& (a[k] != i16::MIN ==> (out[k] as int) == -(a[k] as int))
            },
            forall|k: int| i <= k < 32 ==> out[k] == a[k],
        decreases 32 - i,
    {
        out[i] = if out[i] == i16::MIN { i16::MAX } else { -out[i] };
        i = i + 1;
    }
    out
}

/// Proves `conj_saturating` is an exact involution on all non-`i16::MIN` imaginary lanes.
pub fn verify_conj_involution_non_min(a: &[i16; 32]) -> (res: [i16; 32])
    requires
        forall|k: int| 1 <= k < 32 ==> a[k] != i16::MIN,
    ensures
        forall|k: int| 0 <= k < 32 ==> res[k] == a[k],
{
    let c1 = pathion_conj_saturating(a);
    pathion_conj_saturating(&c1)
}

} // verus!
