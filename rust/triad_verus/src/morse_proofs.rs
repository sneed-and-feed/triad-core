#![forbid(unsafe_code)]
//! Unbounded Verus proofs for `TriadMorseState` 4-state causal transition totality,
//! 1-sample `PENDING_IMPULSE` resolution, counter monotonicity, and pure-integer
//! 3-point discrete Morse strict-extremum equivalence.

use vstd::prelude::*;

verus! {

pub const TRIAD_MORSE_NOMINAL: i32 = 0;
pub const TRIAD_MORSE_PENDING_IMPULSE: i32 = 1;
pub const TRIAD_MORSE_STEP_MANEUVER: i32 = 2;
pub const TRIAD_MORSE_GLINT_REJECTED: i32 = 3;

/// Pure-integer executable model of `TriadMorseState` mirroring `triad_core_rs::safe_core::morse_gate_step_1d_f32`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TriadMorseIntState {
    pub v_curr: i32,
    pub v_prev1: i32,
    pub v_prev2: i32,
    pub pending_v: i32,
    pub eps: i64,
    pub thresh_sq: i64,
    pub gate_status: i32,
    pub total_glints: u32,
    pub total_steps: u32,
    pub initialized: bool,
}

impl TriadMorseIntState {
    pub open spec fn valid_status(&self) -> bool {
        self.gate_status == TRIAD_MORSE_NOMINAL
            || self.gate_status == TRIAD_MORSE_PENDING_IMPULSE
            || self.gate_status == TRIAD_MORSE_STEP_MANEUVER
            || self.gate_status == TRIAD_MORSE_GLINT_REJECTED
    }

    pub open spec fn well_formed(&self) -> bool {
        self.valid_status() && self.eps >= 0 && self.thresh_sq >= 0
    }
}

/// Pure mathematical 3-point discrete Morse product `(v_t - v_{t-1}) * (v_t - v_{t+1})`.
pub open spec fn spec_i_morse(v_prev: int, v_curr: int, v_next: int) -> int {
    (v_curr - v_prev) * (v_curr - v_next)
}

/// **Theorem (`lemma_i_morse_iff_strict_extremum`)**:
/// `(v_t - v_{t-1}) * (v_t - v_{t+1}) > 0` iff `v_t` is a strict local extremum.
pub proof fn lemma_i_morse_iff_strict_extremum(v_prev: int, v_curr: int, v_next: int)
    ensures
        (spec_i_morse(v_prev, v_curr, v_next) > 0) <==>
            ((v_curr > v_prev && v_curr > v_next) || (v_curr < v_prev && v_curr < v_next)),
{
    assert((spec_i_morse(v_prev, v_curr, v_next) > 0) <==>
        ((v_curr > v_prev && v_curr > v_next) || (v_curr < v_prev && v_curr < v_next)))
        by (nonlinear_arith);
}

/// Monotone sequences never trigger `i_morse > 0`.
pub proof fn lemma_i_morse_monotone_nonpos(v_prev: int, v_curr: int, v_next: int)
    requires
        (v_prev <= v_curr && v_curr <= v_next) || (v_prev >= v_curr && v_curr >= v_next),
    ensures
        spec_i_morse(v_prev, v_curr, v_next) <= 0,
{
    lemma_i_morse_iff_strict_extremum(v_prev, v_curr, v_next);
}

#[inline]
pub fn abs_i64_bounded(x: i64) -> (res: i64)
    requires
        x > i64::MIN,
    ensures
        res >= 0,
        res as int == if x < 0 { -(x as int) } else { x as int },
{
    if x < 0 { -x } else { x }
}

/// Executable 3-point discrete Morse product with overflow-free `i128` intermediate.
pub fn eval_i_morse_i32(v_prev: i32, v_curr: i32, v_next: i32) -> (prod: i128)
    ensures
        prod as int == spec_i_morse(v_prev as int, v_curr as int, v_next as int),
        (prod > 0) <==> ((v_curr > v_prev && v_curr > v_next) || (v_curr < v_prev && v_curr < v_next)),
{
    let dm: i128 = (v_curr as i128) - (v_prev as i128);
    let dp: i128 = (v_curr as i128) - (v_next as i128);
    proof {
        assert(-4_294_967_296 <= dm && dm <= 4_294_967_296);
        assert(-4_294_967_296 <= dp && dp <= 4_294_967_296);
        assert(-20_000_000_000_000_000_000i128 <= dm * dp && dm * dp <= 20_000_000_000_000_000_000i128)
            by (nonlinear_arith)
            requires -4_294_967_296 <= dm && dm <= 4_294_967_296
                && -4_294_967_296 <= dp && dp <= 4_294_967_296;
        lemma_i_morse_iff_strict_extremum(v_prev as int, v_curr as int, v_next as int);
    }
    dm * dp
}

/// Verified 4-state causal transition step for `TriadMorseIntState`:
/// - Total and panic-free for ALL `obs: i32` and ALL well-formed states.
/// - Preserves `well_formed()`, outputs a valid status in `{0, 1, 2, 3}`.
/// - Resolves any `PENDING_IMPULSE` state in strictly 1 sample (`verdict != PENDING_IMPULSE`).
/// - Monotonically preserves `total_glints` and `total_steps`.
pub fn step_triad_morse_int(state: &mut TriadMorseIntState, obs: i32) -> (verdict: i32)
    requires
        old(state).well_formed(),
    ensures
        final(state).well_formed(),
        final(state).initialized,
        verdict == final(state).gate_status,
        verdict == TRIAD_MORSE_NOMINAL
            || verdict == TRIAD_MORSE_PENDING_IMPULSE
            || verdict == TRIAD_MORSE_STEP_MANEUVER
            || verdict == TRIAD_MORSE_GLINT_REJECTED,
        (old(state).initialized && old(state).gate_status == TRIAD_MORSE_PENDING_IMPULSE)
            ==> verdict != TRIAD_MORSE_PENDING_IMPULSE,
        final(state).total_glints >= old(state).total_glints,
        final(state).total_steps >= old(state).total_steps,
{
    if !state.initialized {
        state.v_curr = obs;
        state.v_prev1 = obs;
        state.v_prev2 = obs;
        state.initialized = true;
        state.gate_status = TRIAD_MORSE_NOMINAL;
        return TRIAD_MORSE_NOMINAL;
    }

    if state.gate_status == TRIAD_MORSE_PENDING_IMPULSE {
        let v_tm1 = state.v_curr;
        let v_t = state.pending_v;
        let v_tp1 = obs;

        let i_morse: i128 = eval_i_morse_i32(v_tm1, v_t, v_tp1);
        let ret_delta: i64 = (v_tp1 as i64) - (v_tm1 as i64);
        let step_delta: i64 = (v_tp1 as i64) - (v_t as i64);
        let dm: i128 = (v_t as i128) - (v_tm1 as i128);
        let rd128: i128 = ret_delta as i128;

        proof {
            assert(-4_294_967_296 <= dm && dm <= 4_294_967_296);
            assert(-4_294_967_296 <= rd128 && rd128 <= 4_294_967_296);
            assert(-20_000_000_000_000_000_000i128 <= rd128 * dm && rd128 * dm <= 20_000_000_000_000_000_000i128)
                by (nonlinear_arith)
                requires -4_294_967_296 <= dm && dm <= 4_294_967_296
                    && -4_294_967_296 <= rd128 && rd128 <= 4_294_967_296;
        }

        let return_diff: i64 = abs_i64_bounded(ret_delta);
        let step_diff: i64 = abs_i64_bounded(step_delta);
        let same_dir: bool = (rd128 * dm) > 0;

        if i_morse > 0 && (return_diff <= state.eps || !same_dir || return_diff < step_diff) {
            state.gate_status = TRIAD_MORSE_GLINT_REJECTED;
            if state.total_glints < u32::MAX {
                state.total_glints = state.total_glints + 1;
            }
            state.v_curr = v_tp1;
            return TRIAD_MORSE_GLINT_REJECTED;
        } else if same_dir
            && (step_diff <= state.eps || (return_diff > state.eps && step_diff <= return_diff))
        {
            state.gate_status = TRIAD_MORSE_STEP_MANEUVER;
            if state.total_steps < u32::MAX {
                state.total_steps = state.total_steps + 1;
            }
            state.v_prev2 = v_tm1;
            state.v_prev1 = v_t;
            state.v_curr = v_tp1;
            return TRIAD_MORSE_STEP_MANEUVER;
        } else {
            state.gate_status = TRIAD_MORSE_NOMINAL;
            state.v_prev2 = state.v_prev1;
            state.v_prev1 = state.pending_v;
            state.v_curr = v_tp1;
            return TRIAD_MORSE_NOMINAL;
        }
    }

    let diff: i128 = (obs as i128) - (state.v_curr as i128);
    proof {
        assert(-4_294_967_296 <= diff && diff <= 4_294_967_296);
        assert(0 <= diff * diff && diff * diff <= 20_000_000_000_000_000_000i128)
            by (nonlinear_arith)
            requires -4_294_967_296 <= diff && diff <= 4_294_967_296;
    }
    let diff_sq: i128 = diff * diff;
    if diff_sq > (state.thresh_sq as i128) {
        state.gate_status = TRIAD_MORSE_PENDING_IMPULSE;
        state.pending_v = obs;
        TRIAD_MORSE_PENDING_IMPULSE
    } else {
        state.gate_status = TRIAD_MORSE_NOMINAL;
        state.v_prev2 = state.v_prev1;
        state.v_prev1 = state.v_curr;
        state.v_curr = obs;
        TRIAD_MORSE_NOMINAL
    }
}

/// Unbounded sequence totality: arbitrary observation streams preserve `well_formed()` and
/// monotonic counters without ever panicking or overflowing.
pub fn run_morse_sequence(state: &mut TriadMorseIntState, observations: &[i32]) -> (last_verdict: i32)
    requires
        old(state).well_formed(),
    ensures
        final(state).well_formed(),
        final(state).total_glints >= old(state).total_glints,
        final(state).total_steps >= old(state).total_steps,
        last_verdict == final(state).gate_status,
{
    let mut last = state.gate_status;
    let mut idx: usize = 0;
    while idx < observations.len()
        invariant
            0 <= idx <= observations.len(),
            state.well_formed(),
            state.total_glints >= old(state).total_glints,
            state.total_steps >= old(state).total_steps,
            last == state.gate_status,
        decreases observations.len() - idx,
    {
        last = step_triad_morse_int(state, observations[idx]);
        idx = idx + 1;
    }
    last
}

} // verus!
