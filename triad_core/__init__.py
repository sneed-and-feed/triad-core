"""
triad-core: Proof-carrying Lean 4 + zero-dependency ``#![no_std]`` Rust SIMD + C99/Python FFI library
unifying six invariant-preserving numerical primitives.
"""

from __future__ import annotations

from triad_core._native import (
    NativeTriadArena,
    TriadContactEdge,
    TriadContactNode,
    TriadMorseState,
    TriadTelemetry,
    TriadUniversalArena,
    is_native_available,
    load_native_library,
    verify_native_parity,
)
from triad_core.operators import (
    ContactEdge,
    ContactNode,
    TriadCoreEngine,
    anisotropic_stiffness_rotor,
    beltrami_morse_gate,
    build_kelvin_mandel_so6_rotor,
    cayley_attitude_update,
    cayley_rotor_so16_step,
    cayley_rotor_so16_vectors,
    compute_spatial_mad_floor_256,
    contact_sheaf_se2_step,
    continuity_clutter_filter,
    kelvin_mandel_so6_rotor,
    morse_gate_step_1d,
    morse_innovation_gate,
    rigid_contact_coboundary_solver,
    rotate_stiffness_so6,
    skew_triad_operator,
    skew_triad_step,
    slow_fast_cascade_k16,
    so_skew_tiebreaker,
    spherical_cascade_integrator,
)

__version__ = "0.1.0"
__license__ = "CC0-1.0"

__all__ = [
    "TriadCoreEngine",
    "NativeTriadArena",
    "is_native_available",
    "load_native_library",
    "verify_native_parity",
    "ContactNode",
    "ContactEdge",
    "TriadContactNode",
    "TriadContactEdge",
    "TriadMorseState",
    "TriadTelemetry",
    "TriadUniversalArena",
    "skew_triad_operator",
    "skew_triad_step",
    "so_skew_tiebreaker",
    "slow_fast_cascade_k16",
    "spherical_cascade_integrator",
    "cayley_rotor_so16_step",
    "cayley_rotor_so16_vectors",
    "cayley_attitude_update",
    "beltrami_morse_gate",
    "morse_innovation_gate",
    "morse_gate_step_1d",
    "compute_spatial_mad_floor_256",
    "build_kelvin_mandel_so6_rotor",
    "kelvin_mandel_so6_rotor",
    "anisotropic_stiffness_rotor",
    "rotate_stiffness_so6",
    "contact_sheaf_se2_step",
    "rigid_contact_coboundary_solver",
    "continuity_clutter_filter",
    "__version__",
    "__license__",
]
