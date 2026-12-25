#![forbid(unsafe_code)]
//! Standalone Verus (`0.2026.12.20`) unbounded refinement verification crate
//! for `triad-core` (Blueprint 4B).
//!
//! Verifies unbounded mathematical invariants directly over executable Rust:
//! - [`pathion_proofs`]: `cd_basis_sign` (`dim = 32`), `i64` accumulator overflow freedom
//!   for all `a, b in [i16::MIN, i16::MAX]^32`, exact equivalence `cd_mul_recursive_i64 == table_accum`,
//!   saturating/wrapping `Q8.8` narrowing bounds, and `conj_saturating` invariants.
//! - [`morse_proofs`]: `TriadMorseState` 4-state causal transition totality, 1-sample
//!   `PENDING_IMPULSE` resolution, counter monotonicity, and 3-point discrete Morse
//!   strict-extremum equivalence.
//! - [`arena_proofs`]: `TriadUniversalArena` 24-partition 64-byte alignment,
//!   pairwise byte-disjointness, and `894,912 B <= 1,258,291 B` SRAM budget.

pub mod arena_proofs;
pub mod morse_proofs;
pub mod pathion_proofs;
