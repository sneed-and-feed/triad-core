"""triad_core._native: ctypes bindings and zero-copy FFI for TriadUniversalArena.

Exposes allocation-free ``#![no_std]`` Rust SIMD operators across all six core
mathematical primitives and their domain-native C-ABI aliases with strict input
validation, 64-byte arena alignment, and reference parity verification.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import glob
import math
import os
import platform
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

# =============================================================================
# Geometry, Morse & Contact Constants (matching include/triad_core.h)
# =============================================================================

TRIAD_SPATIAL_DIM = 128
TRIAD_MAX_PIXELS = 128 * 128
TRIAD_RING_BUFFER_SIZE = TRIAD_MAX_PIXELS * 8
TRIAD_TENSOR_DIM = 16
TRIAD_MAX_STEP_DIM = 64
TRIAD_TENSOR_SIZE = 16 * 16 * 16
TRIAD_CASCADE_DIM = 16
TRIAD_CASCADE_W_SIZE = 16 * 16 * 16
TRIAD_ROTOR_DIM = 16
TRIAD_MAX_CONTACT_NODES = 64
TRIAD_MAX_CONTACT_EDGES = 128
TRIAD_ARENA_SIZE_BYTES = 894_912

TRIAD_MORSE_NOMINAL = 0
TRIAD_MORSE_PENDING_IMPULSE = 1
TRIAD_MORSE_STEP_MANEUVER = 2
TRIAD_MORSE_GLINT_REJECTED = 3

TRIAD_EDGE_UNILATERAL = 0
TRIAD_EDGE_CONTAINER_NESTING = 1
TRIAD_EDGE_PEG_DOCKING = 2

TRIAD_PATHION_DIM = 32
TRIAD_PATHION_Q88_ONE = 256
TRIAD_PATHION_Q88_SATURATING = 0
TRIAD_PATHION_Q88_WRAPPING = 1


# =============================================================================
# C-ABI ctypes Structures
# =============================================================================


class PathionQ88(ctypes.Structure):
    """C-ABI representation of a 64-byte L1-aligned 32D Cayley-Dickson Pathion (Q8.8 i16x32)."""

    _fields_ = [
        ("lanes", ctypes.c_int16 * TRIAD_PATHION_DIM),
    ]


class TriadContactNode(ctypes.Structure):
    """C-ABI representation of a 48-byte SE(2) contact graph node."""

    _fields_ = [
        ("id", ctypes.c_uint32),
        ("color", ctypes.c_uint32),
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
        ("theta", ctypes.c_float),
        ("vx", ctypes.c_float),
        ("vy", ctypes.c_float),
        ("omega", ctypes.c_float),
        ("mass", ctypes.c_float),
        ("radius", ctypes.c_float),
        ("is_fixed", ctypes.c_uint32),
        ("container_id", ctypes.c_int32),
    ]


class TriadContactEdge(ctypes.Structure):
    """C-ABI representation of a 32-byte SE(2) contact graph edge."""

    _fields_ = [
        ("u", ctypes.c_uint32),
        ("v", ctypes.c_uint32),
        ("normal_x", ctypes.c_float),
        ("normal_y", ctypes.c_float),
        ("contact_distance", ctypes.c_float),
        ("is_active", ctypes.c_uint32),
        ("edge_type", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]


class TriadMorseState(ctypes.Structure):
    """C-ABI representation of the 64-byte 1D 3-point discrete Morse gate state."""

    _fields_ = [
        ("v_curr", ctypes.c_float),
        ("v_prev1", ctypes.c_float),
        ("v_prev2", ctypes.c_float),
        ("pending_v", ctypes.c_float),
        ("variance", ctypes.c_float),
        ("chi2_threshold", ctypes.c_float),
        ("tau_ref_ns", ctypes.c_uint64),
        ("pending_dt_ns", ctypes.c_uint64),
        ("pending_nis", ctypes.c_float),
        ("gate_status", ctypes.c_int32),
        ("total_glints", ctypes.c_uint32),
        ("total_steps", ctypes.c_uint32),
        ("initialized", ctypes.c_uint32),
        ("_pad", ctypes.c_uint8 * 4),
    ]


class TriadTelemetry(ctypes.Structure):
    """C-ABI representation of the 64-byte real-time telemetry struct."""

    _fields_ = [
        ("cable_spike_recovery_rate", ctypes.c_float),
        ("glare_rejection_rate", ctypes.c_float),
        ("max_norm_drift", ctypes.c_float),
        ("max_trace_residual", ctypes.c_float),
        ("total_contact_nodes", ctypes.c_uint32),
        ("total_contact_edges", ctypes.c_uint32),
        ("execution_cycles", ctypes.c_uint32),
        ("parity_residual_f32", ctypes.c_float),
        ("_pad", ctypes.c_uint8 * 32),
    ]


class TriadUniversalArena(ctypes.Structure):
    """C-ABI representation of the 894,912-byte static TriadUniversalArena."""

    _fields_ = [
        ("spatial_input", ctypes.c_float * TRIAD_MAX_PIXELS),
        ("spatial_output", ctypes.c_float * TRIAD_MAX_PIXELS),
        ("salience_map", ctypes.c_float * TRIAD_MAX_PIXELS),
        ("curl_buffer", ctypes.c_float * TRIAD_MAX_PIXELS),
        ("ring_buffer", ctypes.c_float * TRIAD_RING_BUFFER_SIZE),
        ("mask_clock", ctypes.c_uint8 * TRIAD_MAX_PIXELS),
        ("mask_nope", ctypes.c_uint8 * TRIAD_MAX_PIXELS),
        ("mask_glare", ctypes.c_uint8 * TRIAD_MAX_PIXELS),
        ("mask_deferral", ctypes.c_uint8 * TRIAD_MAX_PIXELS),
        ("triad_tensor_w", ctypes.c_float * TRIAD_TENSOR_SIZE),
        ("cascade_w_rec", ctypes.c_float * TRIAD_CASCADE_W_SIZE),
        ("rotor_so16_a", ctypes.c_float * (TRIAD_ROTOR_DIM * TRIAD_ROTOR_DIM)),
        ("rotor_so16_r", ctypes.c_float * (TRIAD_ROTOR_DIM * TRIAD_ROTOR_DIM)),
        ("rotor_v_in", ctypes.c_float * TRIAD_ROTOR_DIM),
        ("rotor_v_out", ctypes.c_float * TRIAD_ROTOR_DIM),
        ("stiffness_so3_r", ctypes.c_float * 16),
        ("stiffness_so6_m", ctypes.c_float * 48),
        ("stiffness_c_base", ctypes.c_float * 48),
        ("stiffness_c_rot", ctypes.c_float * 48),
        ("contact_nodes", TriadContactNode * TRIAD_MAX_CONTACT_NODES),
        ("contact_edges", TriadContactEdge * TRIAD_MAX_CONTACT_EDGES),
        ("morse_state", TriadMorseState),
        ("telemetry", TriadTelemetry),
        ("step_counter", ctypes.c_uint32),
        ("num_nodes", ctypes.c_uint32),
        ("num_edges", ctypes.c_uint32),
        ("ring_head", ctypes.c_uint32),
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("last_radial_drift", ctypes.c_float),
        ("last_trace_residual", ctypes.c_float),
        ("_pad", ctypes.c_uint8 * 32),
    ]


# =============================================================================
# Portable, Thread-Safe Shared Library Discovery & Loader
# =============================================================================

_LIB_LOCK = threading.Lock()
_LIB: Optional[ctypes.CDLL] = None
_LIB_PATH: Optional[str] = None


def _platform_lib_name() -> str:
    system = platform.system()
    if system == "Windows":
        return "triad_core_rs.dll"
    if system == "Darwin":
        return "libtriad_core_rs.dylib"
    return "libtriad_core_rs.so"


def _collect_target_dir_candidates(target_dir: str, lib_name: str) -> List[str]:
    """Return existing release/debug library paths under a Cargo target directory,
    ordered by newest modification time (breaking ties in favor of release)."""
    if not os.path.isdir(target_dir):
        return []

    raw_candidates: List[Tuple[float, int, str]] = []
    patterns = [
        (1, os.path.join(target_dir, "release", lib_name)),
        (1, os.path.join(target_dir, "*", "release", lib_name)),
        (0, os.path.join(target_dir, "debug", lib_name)),
        (0, os.path.join(target_dir, "*", "debug", lib_name)),
    ]
    seen = set()
    for is_release, pat in patterns:
        matches = glob.glob(pat) if "*" in pat else ([pat] if os.path.isfile(pat) else [])
        for match in matches:
            abs_p = os.path.abspath(match)
            if os.path.isfile(abs_p) and abs_p not in seen:
                seen.add(abs_p)
                try:
                    mtime = os.path.getmtime(abs_p)
                except OSError:
                    mtime = 0.0
                raw_candidates.append((mtime, is_release, abs_p))

    raw_candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in raw_candidates]


def _find_shared_library() -> str:
    """Locate the compiled ``triad_core_rs`` shared library across overrides,
    Cargo target directories, bundled package data, and system paths."""
    env_override = os.environ.get("TRIAD_CORE_LIB")
    if env_override:
        abs_override = os.path.abspath(env_override)
        if os.path.isfile(abs_override):
            return abs_override
        raise FileNotFoundError(
            f"TRIAD_CORE_LIB points to a non-existent library file: '{env_override}'"
        )

    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(pkg_dir, ".."))
    lib_name = _platform_lib_name()
    searched_locations: List[str] = []

    # 1. Explicit CARGO_TARGET_DIR if set
    cargo_target_dir = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target_dir:
        abs_cargo_dir = os.path.abspath(cargo_target_dir)
        searched_locations.append(os.path.join(abs_cargo_dir, "{release,<triple>/release,debug}", lib_name))
        cargo_hits = _collect_target_dir_candidates(abs_cargo_dir, lib_name)
        if cargo_hits:
            return cargo_hits[0]

    # 2. Bundled inside triad_core/ package directory (wheel / sdist install)
    bundled_path = os.path.join(pkg_dir, lib_name)
    searched_locations.append(bundled_path)

    # 3. Development repository Cargo target trees (choosing newest mtime across release/debug)
    dev_target_dirs = [
        os.path.join(project_root, "rust", "triad_core_rs", "target"),
        os.path.join(project_root, "target"),
    ]
    dev_hits: List[Tuple[float, int, str]] = []
    for tdir in dev_target_dirs:
        searched_locations.append(os.path.join(tdir, "{release,<triple>/release,debug}", lib_name))
        for p in _collect_target_dir_candidates(tdir, lib_name):
            is_rel = 1 if (os.sep + "release" + os.sep) in p else 0
            try:
                mt = os.path.getmtime(p)
            except OSError:
                mt = 0.0
            dev_hits.append((mt, is_rel, p))

    if dev_hits:
        dev_hits.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return dev_hits[0][2]

    if os.path.isfile(bundled_path):
        return bundled_path

    # 4. System shared library search path
    sys_found = ctypes.util.find_library("triad_core_rs")
    if sys_found:
        return sys_found

    raise FileNotFoundError(
        f"Could not locate compiled shared library '{lib_name}'. "
        f"Searched in:\n"
        + "\n".join(f"  - {loc}" for loc in searched_locations)
        + "\nPlease run `cargo build --release --manifest-path rust/triad_core_rs/Cargo.toml` "
        + "or set TRIAD_CORE_LIB=/path/to/" + lib_name
    )


# =============================================================================
# All 25 C-ABI Function Signatures
# =============================================================================

_C_FLOAT_P = ctypes.POINTER(ctypes.c_float)
_C_DOUBLE_P = ctypes.POINTER(ctypes.c_double)
_C_UINT8_P = ctypes.POINTER(ctypes.c_uint8)
_C_INT32_P = ctypes.POINTER(ctypes.c_int32)
_C_UINT64_P = ctypes.POINTER(ctypes.c_uint64)
_C_NODE_P = ctypes.POINTER(TriadContactNode)
_C_EDGE_P = ctypes.POINTER(TriadContactEdge)
_C_MORSE_P = ctypes.POINTER(TriadMorseState)
_C_ARENA_P = ctypes.POINTER(TriadUniversalArena)
_C_PATHION_P = ctypes.POINTER(PathionQ88)

C_ABI_SIGNATURES: Dict[str, Tuple[Any, List[Any]]] = {
    # Operator 1: Skew Triad Step (2 symbols)
    "skew_triad_step_f32": (
        ctypes.c_int32,
        [_C_FLOAT_P, _C_FLOAT_P, _C_FLOAT_P, ctypes.c_int32, ctypes.c_float, _C_FLOAT_P],
    ),
    "so_skew_tiebreaker_f32": (
        ctypes.c_int32,
        [_C_FLOAT_P, _C_FLOAT_P, _C_FLOAT_P, ctypes.c_int32, ctypes.c_float, _C_FLOAT_P],
    ),
    # Operator 2: Slow-Fast Cascade (2 symbols)
    "slow_fast_cascade_k16_f32": (
        ctypes.c_int32,
        [_C_FLOAT_P, _C_FLOAT_P, _C_FLOAT_P, ctypes.c_int32, ctypes.c_float, _C_FLOAT_P, _C_FLOAT_P],
    ),
    "spherical_cascade_integrator_f32": (
        ctypes.c_int32,
        [_C_FLOAT_P, _C_FLOAT_P, _C_FLOAT_P, ctypes.c_int32, ctypes.c_float, _C_FLOAT_P, _C_FLOAT_P],
    ),
    # Operator 3: Rank-2 SO(16) Cayley Rotor (3 symbols)
    "cayley_rotor_so16_step_f32": (
        ctypes.c_int32,
        [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, _C_FLOAT_P, _C_FLOAT_P, _C_FLOAT_P, _C_FLOAT_P],
    ),
    "cayley_attitude_update_f32": (
        ctypes.c_int32,
        [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, _C_FLOAT_P, _C_FLOAT_P, _C_FLOAT_P, _C_FLOAT_P],
    ),
    "cayley_rotor_so16_vectors_f32": (
        ctypes.c_int32,
        [_C_FLOAT_P, _C_FLOAT_P, ctypes.c_float, _C_FLOAT_P, _C_FLOAT_P, _C_FLOAT_P],
    ),
    # Operator 4: Beltrami Exterior Curl + Discrete Morse Gate + MAD Floor (4 symbols)
    "compute_spatial_mad_floor_256_c": (
        ctypes.c_float,
        [_C_FLOAT_P, _C_UINT8_P, ctypes.c_size_t],
    ),
    "beltrami_morse_gate_f32": (
        ctypes.c_int32,
        [
            _C_FLOAT_P,
            _C_FLOAT_P,
            _C_UINT8_P,
            ctypes.c_uint32,
            ctypes.c_uint32,
            _C_FLOAT_P,
            _C_UINT8_P,
            _C_FLOAT_P,
        ],
    ),
    "morse_innovation_gate_f32": (
        ctypes.c_int32,
        [
            _C_FLOAT_P,
            _C_FLOAT_P,
            _C_UINT8_P,
            ctypes.c_uint32,
            ctypes.c_uint32,
            _C_FLOAT_P,
            _C_UINT8_P,
            _C_FLOAT_P,
        ],
    ),
    "morse_gate_step_1d_f32": (
        ctypes.c_int32,
        [_C_MORSE_P, ctypes.c_float, ctypes.c_uint64],
    ),
    # Operator 5: SO(6) Kelvin-Mandel Stiffness Rotor (5 symbols)
    "kelvin_mandel_so6_rotor_f32": (
        ctypes.c_int32,
        [_C_FLOAT_P, _C_FLOAT_P, _C_FLOAT_P, _C_FLOAT_P, _C_FLOAT_P],
    ),
    "anisotropic_stiffness_rotor_f32": (
        ctypes.c_int32,
        [_C_FLOAT_P, _C_FLOAT_P, _C_FLOAT_P, _C_FLOAT_P, _C_FLOAT_P],
    ),
    "kelvin_mandel_so6_rotor_f64": (
        ctypes.c_int32,
        [_C_DOUBLE_P, _C_DOUBLE_P, _C_DOUBLE_P, _C_DOUBLE_P, _C_DOUBLE_P],
    ),
    "anisotropic_stiffness_rotor_f64": (
        ctypes.c_int32,
        [_C_DOUBLE_P, _C_DOUBLE_P, _C_DOUBLE_P, _C_DOUBLE_P, _C_DOUBLE_P],
    ),
    "rotate_stiffness_so6_f64": (
        ctypes.c_int32,
        [_C_DOUBLE_P, _C_DOUBLE_P, _C_DOUBLE_P, _C_DOUBLE_P],
    ),
    # Operator 6: SE(2) Cellular Sheaf Contact Graph & Clutter Filter (3 symbols)
    "contact_sheaf_se2_step_f32": (
        ctypes.c_int32,
        [
            _C_NODE_P,
            ctypes.c_uint32,
            _C_EDGE_P,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_float,
            _C_FLOAT_P,
            _C_FLOAT_P,
        ],
    ),
    "rigid_contact_coboundary_solver_f32": (
        ctypes.c_int32,
        [
            _C_NODE_P,
            ctypes.c_uint32,
            _C_EDGE_P,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_float,
            ctypes.c_float,
            _C_FLOAT_P,
            _C_FLOAT_P,
        ],
    ),
    "continuity_clutter_filter_f32": (
        ctypes.c_int32,
        [_C_FLOAT_P, _C_FLOAT_P, _C_UINT8_P, _C_UINT8_P, ctypes.c_size_t, ctypes.c_float],
    ),
    # Arena Lifecycle & Accessors (10 symbols: 6 core + 4 checked/synchronized)
    "triad_arena_size_bytes": (ctypes.c_size_t, []),
    "triad_arena_init": (None, [_C_ARENA_P]),
    "triad_arena_reset": (None, [_C_ARENA_P]),
    "triad_arena_step": (None, [_C_ARENA_P]),
    "triad_arena_global": (_C_ARENA_P, []),
    "triad_universal_arena_global": (_C_ARENA_P, []),
    "triad_arena_align_bytes": (ctypes.c_size_t, []),
    "triad_arena_init_checked": (ctypes.c_int32, [_C_ARENA_P, ctypes.c_size_t]),
    "triad_arena_global_try_lock": (_C_ARENA_P, []),
    "triad_arena_global_unlock": (ctypes.c_int32, [_C_ARENA_P]),
    # Bridge 2 Exports: Acklam Phi^{-1}, Batched 1D Morse & PathionQ88 SIMD (5 symbols)
    "triad_inv_normal_cdf_f32": (ctypes.c_float, [ctypes.c_float]),
    "triad_inv_normal_cdf_f64": (ctypes.c_double, [ctypes.c_double]),
    "triad_morse_gate_step_1d_batch_f32": (
        ctypes.c_int32,
        [_C_MORSE_P, _C_FLOAT_P, _C_UINT64_P, ctypes.c_size_t, _C_INT32_P],
    ),
    "pathion_q88_mul": (
        ctypes.c_int32,
        [_C_PATHION_P, _C_PATHION_P, ctypes.c_uint32, _C_PATHION_P],
    ),
    "pathion_q88_batch_mul": (
        ctypes.c_int32,
        [_C_PATHION_P, _C_PATHION_P, ctypes.c_size_t, ctypes.c_uint32, _C_PATHION_P],
    ),
}


def _setup_function_signatures(lib: ctypes.CDLL) -> None:
    for sym_name, (restype, argtypes) in C_ABI_SIGNATURES.items():
        if not hasattr(lib, sym_name):
            raise AttributeError(f"Native library missing required C-ABI symbol '{sym_name}'")
        fn = getattr(lib, sym_name)
        fn.restype = restype
        fn.argtypes = argtypes


def load_native_library() -> ctypes.CDLL:
    """Thread-safely load and bind all 25 C-ABI symbols from ``triad_core_rs``."""
    global _LIB, _LIB_PATH
    if _LIB is not None:
        return _LIB

    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB
        lib_path = _find_shared_library()
        lib = ctypes.CDLL(lib_path)
        _setup_function_signatures(lib)
        _LIB = lib
        _LIB_PATH = lib_path
        return lib


def get_loaded_library_path() -> Optional[str]:
    """Return the filesystem path of the loaded native shared library, if loaded."""
    if _LIB is None:
        load_native_library()
    return _LIB_PATH


def is_native_available() -> bool:
    """Return ``True`` if the compiled ``triad_core_rs`` library can be loaded."""
    try:
        load_native_library()
        return True
    except Exception:
        return False


# =============================================================================
# Validation Helpers
# =============================================================================


def _require_finite_scalar(value: float, name: str) -> float:
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite (got {value!r})")
    return fval


def _require_1d_f32(
    arr: Any,
    name: str,
    *,
    exact_len: Optional[int] = None,
    min_len: int = 1,
    max_len: Optional[int] = None,
) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim != 1:
        raise ValueError(f"{name} must be a 1D array (got shape {a.shape})")
    n = a.shape[0]
    if exact_len is not None and n != exact_len:
        raise ValueError(f"{name} must have length {exact_len} (got {n})")
    if n < min_len or (max_len is not None and n > max_len):
        upper = f"..{max_len}" if max_len is not None else "+"
        raise ValueError(f"{name} length must be in {min_len}{upper} (got {n})")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains non-finite values (NaN or Inf)")
    return np.ascontiguousarray(a, dtype=np.float32)


# =============================================================================
# Zero-Copy Python Wrappers for All 6 Operators + Domain-Native Aliases
# =============================================================================


def skew_triad_step(
    u: np.ndarray,
    v: np.ndarray,
    w: Optional[np.ndarray] = None,
    gamma: float = 0.05,
    dt: Optional[float] = None,
    *,
    W: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Operator 1: ``so(C)`` skew-symmetric bilinear triad step with spherical retraction.

    Parameters
    ----------
    u : np.ndarray
        1D mode weight vector of length ``dim`` in ``[1, 64]``.
    v : np.ndarray
        1D state vector of length ``dim`` in ``[1, 64]``.
    w : np.ndarray, optional
        3-mode interaction tensor of shape ``(dim, dim, dim)``, or ``None`` for cyclic tie-breaker.
    gamma : float, default=0.05
        Finite tangent step gain.
    dt : float, optional
        Optional alias overriding ``gamma``.
    W : np.ndarray, optional
        Keyword alias for ``w``.

    Returns
    -------
    np.ndarray
        Retracted state vector of shape ``(dim,)`` and dtype ``float32`` with exact norm preservation.
    """
    if w is None and W is not None:
        w = W
    step_gain = _require_finite_scalar(dt if dt is not None else gamma, "gamma")
    lib = load_native_library()

    u_c = _require_1d_f32(u, "u", min_len=1, max_len=TRIAD_MAX_STEP_DIM)
    dim = u_c.shape[0]
    v_c = _require_1d_f32(v, "v", exact_len=dim)
    v_out = np.zeros(dim, dtype=np.float32)

    w_ptr = None
    w_c: Optional[np.ndarray] = None
    if w is not None:
        w_raw = np.asarray(w, dtype=np.float32)
        if w_raw.shape != (dim, dim, dim):
            raise ValueError(
                f"skew_triad_step tensor w must have exact shape ({dim}, {dim}, {dim}), got {w_raw.shape}"
            )
        if not np.all(np.isfinite(w_raw)):
            raise ValueError("skew_triad_step tensor w contains non-finite values")
        w_c = np.ascontiguousarray(w_raw, dtype=np.float32)
        w_ptr = w_c.ctypes.data_as(_C_FLOAT_P)

    rc = lib.skew_triad_step_f32(
        u_c.ctypes.data_as(_C_FLOAT_P),
        v_c.ctypes.data_as(_C_FLOAT_P),
        w_ptr,
        ctypes.c_int32(dim),
        ctypes.c_float(step_gain),
        v_out.ctypes.data_as(_C_FLOAT_P),
    )
    if rc != 0:
        raise RuntimeError(f"skew_triad_step_f32 failed with code {rc}")
    return v_out


def so_skew_tiebreaker(
    u: np.ndarray,
    v: np.ndarray,
    w: Optional[np.ndarray] = None,
    gamma: float = 0.05,
    dt: Optional[float] = None,
    *,
    W: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Domain-native alias for :func:`skew_triad_step`.

    Parameters
    ----------
    u : np.ndarray
        1D mode weight vector of length ``dim`` in ``[1, 64]``.
    v : np.ndarray
        1D state vector of length ``dim`` in ``[1, 64]``.
    w : np.ndarray, optional
        3-mode interaction tensor of shape ``(dim, dim, dim)``, or ``None``.
    gamma : float, default=0.05
        Finite tangent step gain.
    dt : float, optional
        Optional alias overriding ``gamma``.
    W : np.ndarray, optional
        Keyword alias for ``w``.

    Returns
    -------
    np.ndarray
        Retracted ``float32`` vector of shape ``(dim,)``.
    """
    return skew_triad_step(u, v, w, gamma=gamma, dt=dt, W=W)


def slow_fast_cascade_k16(
    u: np.ndarray,
    v_in: np.ndarray,
    w_rec: Optional[np.ndarray] = None,
    k_steps: int = 16,
    gamma: float = 0.05,
    dt: Optional[float] = None,
    *,
    W_seq: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """Operator 2: Unrolled Slow-Fast spherical triad cascade in ``R^16`` with zero radial drift.

    Parameters
    ----------
    u : np.ndarray
        1D slow-mode vector of shape ``(16,)``.
    v_in : np.ndarray
        1D initial fast-state vector of shape ``(16,)``.
    w_rec : np.ndarray, optional
        3-mode interaction tensor of shape ``(16, 16, 16)``, or ``None``.
    k_steps : int, default=16
        Number of unrolled substeps in ``[1, 16]``.
    gamma : float, default=0.05
        Finite per-step gain.
    dt : float, optional
        Optional alias overriding ``gamma``.
    W_seq : np.ndarray, optional
        Keyword alias for ``w_rec``.

    Returns
    -------
    Tuple[np.ndarray, float]
        ``(v_out, radial_drift)`` where ``v_out`` has shape ``(16,)`` and ``radial_drift`` is
        ``| ||v_out||^2 - ||v_in||^2 |``.
    """
    if w_rec is None and W_seq is not None:
        w_rec = W_seq
    step_gain = _require_finite_scalar(dt if dt is not None else gamma, "gamma")
    steps = int(k_steps)
    if steps < 1 or steps > 16:
        raise ValueError(f"slow_fast_cascade_k16 requires k_steps in 1..16 (got {k_steps})")

    lib = load_native_library()
    u_c = _require_1d_f32(u, "u", exact_len=TRIAD_CASCADE_DIM)
    v_c = _require_1d_f32(v_in, "v_in", exact_len=TRIAD_CASCADE_DIM)
    v_out = np.zeros(TRIAD_CASCADE_DIM, dtype=np.float32)
    radial_drift = ctypes.c_float(0.0)

    w_ptr = None
    w_c: Optional[np.ndarray] = None
    if w_rec is not None:
        w_raw = np.asarray(w_rec, dtype=np.float32)
        if w_raw.shape != (16, 16, 16):
            raise ValueError(
                f"slow_fast_cascade_k16 w_rec must have exact shape (16, 16, 16), got {w_raw.shape}"
            )
        if not np.all(np.isfinite(w_raw)):
            raise ValueError("slow_fast_cascade_k16 w_rec contains non-finite values")
        w_c = np.ascontiguousarray(w_raw, dtype=np.float32)
        w_ptr = w_c.ctypes.data_as(_C_FLOAT_P)

    rc = lib.slow_fast_cascade_k16_f32(
        u_c.ctypes.data_as(_C_FLOAT_P),
        v_c.ctypes.data_as(_C_FLOAT_P),
        w_ptr,
        ctypes.c_int32(steps),
        ctypes.c_float(step_gain),
        v_out.ctypes.data_as(_C_FLOAT_P),
        ctypes.byref(radial_drift),
    )
    if rc != 0:
        raise RuntimeError(f"slow_fast_cascade_k16_f32 failed with code {rc}")
    return v_out, float(radial_drift.value)


def spherical_cascade_integrator(
    u: np.ndarray,
    v_in: np.ndarray,
    w_rec: Optional[np.ndarray] = None,
    k_steps: int = 16,
    gamma: float = 0.05,
    dt: Optional[float] = None,
    *,
    W_seq: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """Domain-native alias for :func:`slow_fast_cascade_k16`.

    Parameters
    ----------
    u : np.ndarray
        1D slow-mode vector of shape ``(16,)``.
    v_in : np.ndarray
        1D initial state vector of shape ``(16,)``.
    w_rec : np.ndarray, optional
        Interaction tensor of shape ``(16, 16, 16)``, or ``None``.
    k_steps : int, default=16
        Number of cascade substeps in ``[1, 16]``.
    gamma : float, default=0.05
        Finite per-step gain.
    dt : float, optional
        Optional alias overriding ``gamma``.
    W_seq : np.ndarray, optional
        Keyword alias for ``w_rec``.

    Returns
    -------
    Tuple[np.ndarray, float]
        ``(v_out, radial_drift)``.
    """
    return slow_fast_cascade_k16(u, v_in, w_rec, k_steps=k_steps, gamma=gamma, dt=dt, W_seq=W_seq)


def cayley_rotor_so16_step(
    u_idx: int,
    v_idx: int,
    alpha: float,
    v_in: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Operator 3: Closed-form coordinate-plane Rank-2 ``SO(16)`` Cayley rotor.

    Parameters
    ----------
    u_idx : int
        First basis axis index in ``[0, 15]``.
    v_idx : int
        Second basis axis index in ``[0, 15]``.
    alpha : float
        Finite generator half-tangent parameter.
    v_in : np.ndarray, optional
        Optional 1D input vector of shape ``(16,)``.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, float]
        ``(r_out, v_out, norm_drift)`` where ``r_out`` is ``(16, 16)`` and ``v_out`` is ``(16,)``.
    """
    if isinstance(u_idx, bool) or not isinstance(u_idx, (int, np.integer)):
        raise ValueError(f"u_idx must be an integer in 0..15 (got {u_idx!r})")
    if isinstance(v_idx, bool) or not isinstance(v_idx, (int, np.integer)):
        raise ValueError(f"v_idx must be an integer in 0..15 (got {v_idx!r})")
    ui, vi = int(u_idx), int(v_idx)
    if ui < 0 or ui >= TRIAD_ROTOR_DIM or vi < 0 or vi >= TRIAD_ROTOR_DIM:
        raise ValueError(f"u_idx, v_idx must be in 0..15 (got {ui}, {vi})")
    alpha_f = _require_finite_scalar(alpha, "alpha")

    lib = load_native_library()
    r_out = np.zeros((TRIAD_ROTOR_DIM, TRIAD_ROTOR_DIM), dtype=np.float32)
    v_out = np.zeros(TRIAD_ROTOR_DIM, dtype=np.float32)
    drift = ctypes.c_float(0.0)

    v_ptr = None
    v_c: Optional[np.ndarray] = None
    if v_in is not None:
        v_c = _require_1d_f32(v_in, "v_in", exact_len=TRIAD_ROTOR_DIM)
        v_ptr = v_c.ctypes.data_as(_C_FLOAT_P)

    rc = lib.cayley_rotor_so16_step_f32(
        ctypes.c_uint32(ui),
        ctypes.c_uint32(vi),
        ctypes.c_float(alpha_f),
        v_ptr,
        v_out.ctypes.data_as(_C_FLOAT_P),
        r_out.ctypes.data_as(_C_FLOAT_P),
        ctypes.byref(drift),
    )
    if rc != 0:
        raise RuntimeError(f"cayley_rotor_so16_step_f32 failed with code {rc}")
    return r_out, v_out, float(drift.value)


def cayley_attitude_update(
    u_idx: int,
    v_idx: int,
    alpha: float,
    v_in: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Domain-native alias for :func:`cayley_rotor_so16_step`.

    Parameters
    ----------
    u_idx : int
        First basis axis index in ``[0, 15]``.
    v_idx : int
        Second basis axis index in ``[0, 15]``.
    alpha : float
        Finite generator half-tangent parameter.
    v_in : np.ndarray, optional
        Optional 1D input vector of shape ``(16,)``.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, float]
        ``(r_out, v_out, norm_drift)``.
    """
    return cayley_rotor_so16_step(u_idx, v_idx, alpha, v_in)


def cayley_rotor_so16_vectors(
    u_vec: np.ndarray,
    v_vec: np.ndarray,
    alpha: float,
    v_in: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """Generalized vector-pair Rank-2 ``SO(16)`` Cayley rotor via Gram-Schmidt wedge.

    Applies ``(I - Omega)^(-1)(I + Omega)`` for arbitrary non-zero vectors
    ``u_vec, v_vec`` in ``R^16`` where ``Omega = alpha * (u_hat v_hat^T - v_hat u_hat^T)``.

    Parameters
    ----------
    u_vec : np.ndarray
        First non-zero generator vector of shape ``(16,)``.
    v_vec : np.ndarray
        Second non-zero generator vector of shape ``(16,)``.
    alpha : float
        Finite generator scale.
    v_in : np.ndarray, optional
        1D state vector of shape ``(16,)`` to rotate (defaults to ``u_vec``).

    Returns
    -------
    Tuple[np.ndarray, float]
        ``(v_out, norm_drift)`` with exact Euclidean norm preservation.
    """
    alpha_f = _require_finite_scalar(alpha, "alpha")
    u_c = _require_1d_f32(u_vec, "u_vec", exact_len=TRIAD_ROTOR_DIM)
    v_c = _require_1d_f32(v_vec, "v_vec", exact_len=TRIAD_ROTOR_DIM)
    if float(np.linalg.norm(u_c)) <= 1e-30 or float(np.linalg.norm(v_c)) <= 1e-30:
        raise ValueError("cayley_rotor_so16_vectors requires non-zero u_vec and v_vec")

    if v_in is None:
        vin_c = u_c.copy()
    else:
        vin_c = _require_1d_f32(v_in, "v_in", exact_len=TRIAD_ROTOR_DIM)

    lib = load_native_library()
    v_out = np.zeros(TRIAD_ROTOR_DIM, dtype=np.float32)
    drift = ctypes.c_float(0.0)
    rc = lib.cayley_rotor_so16_vectors_f32(
        u_c.ctypes.data_as(_C_FLOAT_P),
        v_c.ctypes.data_as(_C_FLOAT_P),
        ctypes.c_float(alpha_f),
        vin_c.ctypes.data_as(_C_FLOAT_P),
        v_out.ctypes.data_as(_C_FLOAT_P),
        ctypes.byref(drift),
    )
    if rc != 0:
        raise RuntimeError(f"cayley_rotor_so16_vectors_f32 failed with code {rc}")
    return v_out, float(drift.value)


def compute_spatial_mad_floor_256(
    salience: np.ndarray,
    clock_mask: Optional[np.ndarray] = None,
) -> float:
    """Deterministic 256-sample strided stack MAD floor (``median + 5.5 * 1.4826 * MAD``).

    Parameters
    ----------
    salience : np.ndarray
        Input salience array (non-finite entries sanitized to ``0.0``).
    clock_mask : np.ndarray, optional
        Optional binary clutter mask with the exact same shape as ``salience``.

    Returns
    -------
    float
        Computed MAD threshold floor (``0.0`` if ``salience`` is empty).
    """
    lib = load_native_library()
    sal_raw = np.asarray(salience, dtype=np.float32)
    if sal_raw.size == 0:
        return 0.0

    mask_ptr = None
    mask_c: Optional[np.ndarray] = None
    if clock_mask is not None:
        mask_raw = np.asarray(clock_mask, dtype=np.uint8)
        if mask_raw.shape != sal_raw.shape:
            raise ValueError(
                f"compute_spatial_mad_floor_256 clock_mask shape {mask_raw.shape} != salience shape {sal_raw.shape}"
            )
        mask_c = np.ascontiguousarray(mask_raw.reshape(-1), dtype=np.uint8)
        mask_ptr = mask_c.ctypes.data_as(_C_UINT8_P)

    sal_c = np.ascontiguousarray(sal_raw.reshape(-1), dtype=np.float32)
    val = lib.compute_spatial_mad_floor_256_c(
        sal_c.ctypes.data_as(_C_FLOAT_P),
        mask_ptr,
        ctypes.c_size_t(sal_c.size),
    )
    return float(val)


def beltrami_morse_gate(
    input_frame: np.ndarray,
    prev_frame: Optional[np.ndarray] = None,
    clock_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Operator 4: 2D Beltrami exterior curl salience, washout suppression, and MAD gate.

    Parameters
    ----------
    input_frame : np.ndarray
        Non-empty 2D ``(H, W)`` sensor frame (non-finite Sobel outputs are sanitized to ``0.0``).
    prev_frame : np.ndarray, optional
        Optional finite 2D ``(H, W)`` previous frame for static background suppression.
    clock_mask : np.ndarray, optional
        Optional 2D ``(H, W)`` binary clutter mask.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, float]
        ``(salience, spike_mask, mad_floor)`` of shapes ``(H, W)``, ``(H, W)``, and scalar ``float``.
    """
    lib = load_native_library()
    in_raw = np.asarray(input_frame, dtype=np.float32)
    if in_raw.ndim != 2 or in_raw.shape[0] == 0 or in_raw.shape[1] == 0:
        raise ValueError(
            f"beltrami_morse_gate requires a non-empty 2D input_frame (got shape {in_raw.shape})"
        )
    h, w = in_raw.shape
    total = h * w
    in_c = np.ascontiguousarray(in_raw, dtype=np.float32)

    prev_ptr = None
    prev_c: Optional[np.ndarray] = None
    if prev_frame is not None:
        prev_raw = np.asarray(prev_frame, dtype=np.float32)
        if prev_raw.shape != in_c.shape:
            raise ValueError(
                f"beltrami_morse_gate prev_frame shape {prev_raw.shape} != input_frame shape {in_c.shape}"
            )
        if not np.all(np.isfinite(prev_raw)):
            raise ValueError("beltrami_morse_gate prev_frame contains non-finite values")
        prev_c = np.ascontiguousarray(prev_raw, dtype=np.float32)
        prev_ptr = prev_c.ctypes.data_as(_C_FLOAT_P)

    mask_ptr = None
    mask_c: Optional[np.ndarray] = None
    if clock_mask is not None:
        mask_raw = np.asarray(clock_mask, dtype=np.uint8)
        if mask_raw.shape != in_c.shape:
            raise ValueError(
                f"beltrami_morse_gate clock_mask shape {mask_raw.shape} != input_frame shape {in_c.shape}"
            )
        mask_c = np.ascontiguousarray(mask_raw, dtype=np.uint8)
        mask_ptr = mask_c.ctypes.data_as(_C_UINT8_P)

    sal_out = np.zeros(total, dtype=np.float32)
    spike_mask = np.zeros(total, dtype=np.uint8)
    mad_floor = ctypes.c_float(0.0)

    rc = lib.beltrami_morse_gate_f32(
        in_c.ctypes.data_as(_C_FLOAT_P),
        prev_ptr,
        mask_ptr,
        ctypes.c_uint32(w),
        ctypes.c_uint32(h),
        sal_out.ctypes.data_as(_C_FLOAT_P),
        spike_mask.ctypes.data_as(_C_UINT8_P),
        ctypes.byref(mad_floor),
    )
    if rc != 0:
        raise RuntimeError(f"beltrami_morse_gate_f32 failed with code {rc}")

    return sal_out.reshape(h, w), spike_mask.reshape(h, w), float(mad_floor.value)


def morse_innovation_gate(
    input_frame: np.ndarray,
    prev_frame: Optional[np.ndarray] = None,
    clock_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Domain-native alias for :func:`beltrami_morse_gate`.

    Parameters
    ----------
    input_frame : np.ndarray
        Non-empty 2D ``(H, W)`` sensor frame.
    prev_frame : np.ndarray, optional
        Optional finite 2D ``(H, W)`` previous frame.
    clock_mask : np.ndarray, optional
        Optional 2D ``(H, W)`` binary clutter mask.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, float]
        ``(salience, spike_mask, mad_floor)``.
    """
    return beltrami_morse_gate(input_frame, prev_frame, clock_mask)


def morse_gate_step_1d(
    state: Union[TriadMorseState, Dict[str, Any]],
    observation: float,
    base_sigma: float = 0.05,
    delta_t_ns: int = 4_166_667,
) -> int:
    """Step a 1D 3-point discrete Morse innovation gate with 1-sample causal deferral.

    Parameters
    ----------
    state : TriadMorseState or dict
        Persistent Morse gate state mutated in place. Uninitialized zeroed states are
        automatically configured with ``variance = base_sigma**2``,
        ``chi2_threshold = 10.828``, and ``tau_ref_ns = 1_000_000_000``.
    observation : float
        Finite scalar sensor observation.
    base_sigma : float, default=0.05
        Baseline standard deviation (> 0) used when initializing ``state.variance``.
    delta_t_ns : int, default=4_166_667
        Sample interval in nanoseconds (defaults to ~240 Hz).

    Returns
    -------
    int
        Classification code: ``TRIAD_MORSE_NOMINAL (0)``, ``TRIAD_MORSE_PENDING_IMPULSE (1)``,
        ``TRIAD_MORSE_STEP_MANEUVER (2)``, or ``TRIAD_MORSE_GLINT_REJECTED (3)``.
    """
    obs_f = _require_finite_scalar(observation, "observation")
    sigma_f = _require_finite_scalar(base_sigma, "base_sigma")
    if sigma_f <= 0.0:
        raise ValueError(f"base_sigma must be > 0 (got {base_sigma})")
    if int(delta_t_ns) < 0:
        raise ValueError(f"delta_t_ns must be >= 0 (got {delta_t_ns})")

    lib = load_native_library()

    if isinstance(state, TriadMorseState):
        c_state = state
        sync_dict = None
    elif isinstance(state, dict):
        c_state = TriadMorseState(
            v_curr=float(state.get("v_curr", 0.0)),
            v_prev1=float(state.get("v_prev1", 0.0)),
            v_prev2=float(state.get("v_prev2", 0.0)),
            pending_v=float(state.get("pending_v", 0.0)),
            variance=float(state.get("variance", 0.0)),
            chi2_threshold=float(state.get("chi2_threshold", 0.0)),
            tau_ref_ns=int(state.get("tau_ref_ns", 0)),
            pending_dt_ns=int(state.get("pending_dt_ns", 0)),
            pending_nis=float(state.get("pending_nis", 0.0)),
            gate_status=int(state.get("gate_status", 0)),
            total_glints=int(state.get("total_glints", 0)),
            total_steps=int(state.get("total_steps", 0)),
            initialized=int(state.get("initialized", 0)),
        )
        sync_dict = state
    else:
        raise TypeError(f"state must be TriadMorseState or dict, got {type(state).__name__}")

    if c_state.initialized == 0:
        if c_state.variance <= 0.0:
            c_state.variance = max(sigma_f * sigma_f, 1e-12)
        if c_state.chi2_threshold <= 0.0:
            c_state.chi2_threshold = 10.828
        if c_state.tau_ref_ns == 0:
            c_state.tau_ref_ns = 1_000_000_000

    rc = lib.morse_gate_step_1d_f32(
        ctypes.byref(c_state),
        ctypes.c_float(obs_f),
        ctypes.c_uint64(int(delta_t_ns)),
    )
    if rc < 0:
        raise RuntimeError(f"morse_gate_step_1d_f32 failed with code {rc}")

    if sync_dict is not None:
        sync_dict.update(
            {
                "v_curr": float(c_state.v_curr),
                "v_prev1": float(c_state.v_prev1),
                "v_prev2": float(c_state.v_prev2),
                "pending_v": float(c_state.pending_v),
                "variance": float(c_state.variance),
                "chi2_threshold": float(c_state.chi2_threshold),
                "tau_ref_ns": int(c_state.tau_ref_ns),
                "pending_dt_ns": int(c_state.pending_dt_ns),
                "pending_nis": float(c_state.pending_nis),
                "gate_status": int(c_state.gate_status),
                "total_glints": int(c_state.total_glints),
                "total_steps": int(c_state.total_steps),
                "initialized": int(c_state.initialized),
            }
        )

    return int(rc)


def inv_normal_cdf_f32(p: float) -> float:
    """Evaluate Peter Acklam's inverse standard normal CDF ``Phi^{-1}(p)`` in ``float32``."""
    pf = _require_finite_scalar(p, "p")
    lib = load_native_library()
    return float(lib.triad_inv_normal_cdf_f32(ctypes.c_float(pf)))


def inv_normal_cdf_f64(p: float) -> float:
    """Evaluate Peter Acklam's inverse standard normal CDF ``Phi^{-1}(p)`` in ``float64`` (< 1.15e-9 rel err)."""
    pf = _require_finite_scalar(p, "p")
    lib = load_native_library()
    return float(lib.triad_inv_normal_cdf_f64(ctypes.c_double(pf)))


def morse_gate_step_1d_batch(
    state: Union[TriadMorseState, Dict[str, Any]],
    observations: Any,
    base_sigma: float = 0.05,
    delta_t_ns: Optional[Any] = None,
) -> np.ndarray:
    """Batched 1D 3-point discrete Morse innovation gate stepping across an array of observations."""
    sigma_f = _require_finite_scalar(base_sigma, "base_sigma")
    if sigma_f <= 0.0:
        raise ValueError(f"base_sigma must be > 0 (got {base_sigma})")
    obs_c = _require_1d_f32(observations, "observations", min_len=0)
    n = obs_c.shape[0]

    dt_ptr = None
    dt_c: Optional[np.ndarray] = None
    if delta_t_ns is not None:
        dt_arr = np.asarray(delta_t_ns, dtype=np.uint64)
        if dt_arr.ndim != 1 or dt_arr.shape[0] != n:
            raise ValueError(f"delta_t_ns must be 1D of length {n}, got shape {dt_arr.shape}")
        dt_c = np.ascontiguousarray(dt_arr, dtype=np.uint64)
        dt_ptr = dt_c.ctypes.data_as(_C_UINT64_P)

    lib = load_native_library()
    if isinstance(state, TriadMorseState):
        c_state = state
        sync_dict = None
    elif isinstance(state, dict):
        c_state = TriadMorseState(
            v_curr=float(state.get("v_curr", 0.0)),
            v_prev1=float(state.get("v_prev1", 0.0)),
            v_prev2=float(state.get("v_prev2", 0.0)),
            pending_v=float(state.get("pending_v", 0.0)),
            variance=float(state.get("variance", 0.0)),
            chi2_threshold=float(state.get("chi2_threshold", 0.0)),
            tau_ref_ns=int(state.get("tau_ref_ns", 0)),
            pending_dt_ns=int(state.get("pending_dt_ns", 0)),
            pending_nis=float(state.get("pending_nis", 0.0)),
            gate_status=int(state.get("gate_status", 0)),
            total_glints=int(state.get("total_glints", 0)),
            total_steps=int(state.get("total_steps", 0)),
            initialized=int(state.get("initialized", 0)),
        )
        sync_dict = state
    else:
        raise TypeError(f"state must be TriadMorseState or dict, got {type(state).__name__}")

    if c_state.initialized == 0:
        if c_state.variance <= 0.0:
            c_state.variance = max(sigma_f * sigma_f, 1e-12)
        if c_state.chi2_threshold <= 0.0:
            c_state.chi2_threshold = 10.828
        if c_state.tau_ref_ns == 0:
            c_state.tau_ref_ns = 1_000_000_000

    out_codes = np.zeros(n, dtype=np.int32)
    if n > 0:
        rc = lib.triad_morse_gate_step_1d_batch_f32(
            ctypes.byref(c_state),
            obs_c.ctypes.data_as(_C_FLOAT_P),
            dt_ptr,
            ctypes.c_size_t(n),
            out_codes.ctypes.data_as(_C_INT32_P),
        )
        if rc != 0:
            raise RuntimeError(f"triad_morse_gate_step_1d_batch_f32 failed with code {rc}")

    if sync_dict is not None:
        sync_dict.update(
            {
                "v_curr": float(c_state.v_curr),
                "v_prev1": float(c_state.v_prev1),
                "v_prev2": float(c_state.v_prev2),
                "pending_v": float(c_state.pending_v),
                "variance": float(c_state.variance),
                "chi2_threshold": float(c_state.chi2_threshold),
                "tau_ref_ns": int(c_state.tau_ref_ns),
                "pending_dt_ns": int(c_state.pending_dt_ns),
                "pending_nis": float(c_state.pending_nis),
                "gate_status": int(c_state.gate_status),
                "total_glints": int(c_state.total_glints),
                "total_steps": int(c_state.total_steps),
                "initialized": int(c_state.initialized),
            }
        )
    return out_codes


def _alloc_aligned_pathion_array(count: int) -> Tuple[np.ndarray, Any, Any]:
    """Allocate a 64-byte aligned contiguous `(count, 32)` int16 view backed by a raw byte buffer."""
    n_bytes = count * 64
    raw = (ctypes.c_uint8 * (n_bytes + 63))()
    addr = (ctypes.addressof(raw) + 63) & ~63
    view = np.ctypeslib.as_array((ctypes.c_int16 * (count * TRIAD_PATHION_DIM)).from_address(addr))
    view = view.reshape(count, TRIAD_PATHION_DIM)
    ptr = ctypes.cast(ctypes.c_void_p(addr), _C_PATHION_P)
    return view, ptr, raw


def pathion_q88_mul(
    a: Any,
    b: Any,
    *,
    wrapping: bool = False,
) -> np.ndarray:
    """Multiply two 32D Cayley-Dickson Pathions in signed Q8.8 fixed-point (`int16[32]`)."""
    a_arr = np.asarray(a, dtype=np.int16)
    b_arr = np.asarray(b, dtype=np.int16)
    if a_arr.shape != (TRIAD_PATHION_DIM,) or b_arr.shape != (TRIAD_PATHION_DIM,):
        raise ValueError(
            f"pathion_q88_mul requires (32,) int16 arrays (got {a_arr.shape} and {b_arr.shape})"
        )
    mode = TRIAD_PATHION_Q88_WRAPPING if wrapping else TRIAD_PATHION_Q88_SATURATING
    lib = load_native_library()

    a_view, a_ptr, _a_raw = _alloc_aligned_pathion_array(1)
    b_view, b_ptr, _b_raw = _alloc_aligned_pathion_array(1)
    o_view, o_ptr, _o_raw = _alloc_aligned_pathion_array(1)
    a_view[0] = a_arr
    b_view[0] = b_arr

    rc = lib.pathion_q88_mul(a_ptr, b_ptr, ctypes.c_uint32(mode), o_ptr)
    if rc != 0:
        raise RuntimeError(f"pathion_q88_mul failed with code {rc}")
    return o_view[0].copy()


def pathion_q88_batch_mul(
    a_arr: Any,
    b_arr: Any,
    *,
    wrapping: bool = False,
) -> np.ndarray:
    """Batch-multiply `(N, 32)` pairs of 32D Cayley-Dickson Pathions in signed Q8.8 fixed-point."""
    a_in = np.asarray(a_arr, dtype=np.int16)
    b_in = np.asarray(b_arr, dtype=np.int16)
    if a_in.ndim != 2 or a_in.shape[1] != TRIAD_PATHION_DIM or b_in.shape != a_in.shape:
        raise ValueError(
            f"pathion_q88_batch_mul requires matching (N, 32) int16 arrays (got {a_in.shape} and {b_in.shape})"
        )
    count = a_in.shape[0]
    if count == 0:
        return np.zeros((0, TRIAD_PATHION_DIM), dtype=np.int16)

    mode = TRIAD_PATHION_Q88_WRAPPING if wrapping else TRIAD_PATHION_Q88_SATURATING
    lib = load_native_library()

    a_view, a_ptr, _a_raw = _alloc_aligned_pathion_array(count)
    b_view, b_ptr, _b_raw = _alloc_aligned_pathion_array(count)
    o_view, o_ptr, _o_raw = _alloc_aligned_pathion_array(count)
    a_view[:] = a_in
    b_view[:] = b_in

    rc = lib.pathion_q88_batch_mul(a_ptr, b_ptr, ctypes.c_size_t(count), ctypes.c_uint32(mode), o_ptr)
    if rc != 0:
        raise RuntimeError(f"pathion_q88_batch_mul failed with code {rc}")
    return o_view.copy()


def kelvin_mandel_so6_rotor(
    r_so3: np.ndarray,
    c_base: np.ndarray,
    *,
    dtype: Any = np.float64,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Operator 5: ``SO(6)`` Kelvin-Mandel stiffness lift and rotation.

    Parameters
    ----------
    r_so3 : np.ndarray
        Finite ``(3, 3)`` rotation matrix in ``SO(3)``.
    c_base : np.ndarray
        Finite ``(6, 6)`` base stiffness matrix.
    dtype : numpy dtype, default=np.float64
        ``np.float64`` (dispatches ``kelvin_mandel_so6_rotor_f64``) or
        ``np.float32`` (dispatches ``kelvin_mandel_so6_rotor_f32``).

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, float]
        ``(m_so6, c_rot, trace_residual)`` of shapes ``(6, 6)``, ``(6, 6)``, and scalar ``float``.
    """
    target_dtype = np.dtype(dtype)
    if target_dtype not in (np.dtype(np.float64), np.dtype(np.float32)):
        raise ValueError(f"kelvin_mandel_so6_rotor dtype must be float64 or float32 (got {dtype})")

    r_raw = np.asarray(r_so3, dtype=target_dtype)
    c_raw = np.asarray(c_base, dtype=target_dtype)
    if r_raw.shape != (3, 3):
        raise ValueError(f"kelvin_mandel_so6_rotor r_so3 must have exact shape (3, 3), got {r_raw.shape}")
    if c_raw.shape != (6, 6):
        raise ValueError(f"kelvin_mandel_so6_rotor c_base must have exact shape (6, 6), got {c_raw.shape}")
    if not np.all(np.isfinite(r_raw)) or not np.all(np.isfinite(c_raw)):
        raise ValueError("kelvin_mandel_so6_rotor inputs contain non-finite values")

    lib = load_native_library()
    r_c = np.ascontiguousarray(r_raw, dtype=target_dtype)
    c_c = np.ascontiguousarray(c_raw, dtype=target_dtype)
    m6_out = np.zeros(36, dtype=target_dtype)
    c_rot_out = np.zeros(36, dtype=target_dtype)

    if target_dtype == np.dtype(np.float32):
        res_f32 = ctypes.c_float(0.0)
        rc = lib.kelvin_mandel_so6_rotor_f32(
            r_c.ctypes.data_as(_C_FLOAT_P),
            c_c.ctypes.data_as(_C_FLOAT_P),
            m6_out.ctypes.data_as(_C_FLOAT_P),
            c_rot_out.ctypes.data_as(_C_FLOAT_P),
            ctypes.byref(res_f32),
        )
        if rc != 0:
            raise RuntimeError(f"kelvin_mandel_so6_rotor_f32 failed with code {rc}")
        return m6_out.reshape(6, 6), c_rot_out.reshape(6, 6), float(res_f32.value)

    res_f64 = ctypes.c_double(0.0)
    rc = lib.kelvin_mandel_so6_rotor_f64(
        r_c.ctypes.data_as(_C_DOUBLE_P),
        c_c.ctypes.data_as(_C_DOUBLE_P),
        m6_out.ctypes.data_as(_C_DOUBLE_P),
        c_rot_out.ctypes.data_as(_C_DOUBLE_P),
        ctypes.byref(res_f64),
    )
    if rc != 0:
        raise RuntimeError(f"kelvin_mandel_so6_rotor_f64 failed with code {rc}")
    return m6_out.reshape(6, 6), c_rot_out.reshape(6, 6), float(res_f64.value)


def anisotropic_stiffness_rotor(
    r_so3: np.ndarray,
    c_base: np.ndarray,
    *,
    dtype: Any = np.float64,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Domain-native alias for :func:`kelvin_mandel_so6_rotor`.

    Parameters
    ----------
    r_so3 : np.ndarray
        Finite ``(3, 3)`` rotation matrix in ``SO(3)``.
    c_base : np.ndarray
        Finite ``(6, 6)`` base stiffness matrix.
    dtype : numpy dtype, default=np.float64
        ``np.float64`` or ``np.float32``.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray, float]
        ``(m_so6, c_rot, trace_residual)``.
    """
    return kelvin_mandel_so6_rotor(r_so3, c_base, dtype=dtype)


def rotate_stiffness_so6(
    M_so6: np.ndarray,
    C_stiffness: np.ndarray,
    return_residual: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, float]]:
    """Rotate a ``(6, 6)`` stiffness tensor ``C_rot = M_so6 @ C_stiffness @ M_so6.T`` in ``f64``.

    Parameters
    ----------
    M_so6 : np.ndarray
        Finite ``(6, 6)`` orthogonal Kelvin-Mandel rotor in ``SO(6)``.
    C_stiffness : np.ndarray
        Finite ``(6, 6)`` symmetric stiffness matrix.
    return_residual : bool, default=False
        If ``True``, return ``(C_rot, trace_residual)``; otherwise return ``C_rot``.

    Returns
    -------
    np.ndarray or Tuple[np.ndarray, float]
        Rotated ``(6, 6)`` ``float64`` stiffness tensor (and optional trace residual).
    """
    m_raw = np.asarray(M_so6, dtype=np.float64)
    c_raw = np.asarray(C_stiffness, dtype=np.float64)
    if m_raw.shape != (6, 6):
        raise ValueError(f"rotate_stiffness_so6 M_so6 must have exact shape (6, 6), got {m_raw.shape}")
    if c_raw.shape != (6, 6):
        raise ValueError(
            f"rotate_stiffness_so6 C_stiffness must have exact shape (6, 6), got {c_raw.shape}"
        )
    if not np.all(np.isfinite(m_raw)) or not np.all(np.isfinite(c_raw)):
        raise ValueError("rotate_stiffness_so6 inputs contain non-finite values")

    lib = load_native_library()
    m_c = np.ascontiguousarray(m_raw, dtype=np.float64)
    c_c = np.ascontiguousarray(c_raw, dtype=np.float64)
    c_rot_out = np.zeros(36, dtype=np.float64)
    residual = ctypes.c_double(0.0)

    rc = lib.rotate_stiffness_so6_f64(
        m_c.ctypes.data_as(_C_DOUBLE_P),
        c_c.ctypes.data_as(_C_DOUBLE_P),
        c_rot_out.ctypes.data_as(_C_DOUBLE_P),
        ctypes.byref(residual),
    )
    if rc != 0:
        raise RuntimeError(f"rotate_stiffness_so6_f64 failed with code {rc}")

    c_rot = c_rot_out.reshape(6, 6)
    if return_residual:
        return c_rot, float(residual.value)
    return c_rot


def contact_sheaf_se2_step(
    nodes: Sequence[Any],
    edges: Sequence[Any],
    ego_id: int,
    dx: float,
    dy: float,
) -> Tuple[float, float, List[Dict[str, Any]]]:
    """Operator 6: ``SE(2)`` cellular sheaf contact-graph Moreau coboundary solver.

    Parameters
    ----------
    nodes : Sequence[dict or ContactNode]
        Contact graph nodes (length in ``[1, 64]``), resolved by ``node.id``.
    edges : Sequence[dict or ContactEdge]
        Contact graph edges (length in ``[0, 128]``).
    ego_id : int
        Actuated body node ID (must exist in ``nodes``).
    dx : float
        Desired finite x-displacement.
    dy : float
        Desired finite y-displacement.

    Returns
    -------
    Tuple[float, float, List[Dict[str, Any]]]
        ``(projected_dx, projected_dy, updated_nodes)`` preserving all 12 node fields.
    """
    dx_f = _require_finite_scalar(dx, "dx")
    dy_f = _require_finite_scalar(dy, "dy")
    num_nodes = len(nodes)
    num_edges = len(edges)
    if num_nodes < 1 or num_nodes > TRIAD_MAX_CONTACT_NODES:
        raise ValueError(
            f"contact_sheaf_se2_step requires 1..{TRIAD_MAX_CONTACT_NODES} nodes (got {num_nodes})"
        )
    if num_edges > TRIAD_MAX_CONTACT_EDGES:
        raise ValueError(
            f"contact_sheaf_se2_step requires 0..{TRIAD_MAX_CONTACT_EDGES} edges (got {num_edges})"
        )
    if int(ego_id) < 0 or int(ego_id) > 0xFFFFFFFF:
        raise ValueError(f"ego_id must be a uint32 (got {ego_id})")

    def _get_field(obj: Any, key: str, default: Any) -> Any:
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    node_arr = (TriadContactNode * num_nodes)()
    seen_ids = set()
    for i, n in enumerate(nodes):
        nid = int(_get_field(n, "id", i))
        if nid < 0 or nid > 0xFFFFFFFF:
            raise ValueError(f"node[{i}].id out of uint32 range: {nid}")
        seen_ids.add(nid)
        node_arr[i].id = nid
        node_arr[i].color = int(_get_field(n, "color", 0))
        node_arr[i].x = _require_finite_scalar(_get_field(n, "x", 0.0), f"node[{i}].x")
        node_arr[i].y = _require_finite_scalar(_get_field(n, "y", 0.0), f"node[{i}].y")
        node_arr[i].theta = _require_finite_scalar(_get_field(n, "theta", 0.0), f"node[{i}].theta")
        node_arr[i].vx = _require_finite_scalar(_get_field(n, "vx", 0.0), f"node[{i}].vx")
        node_arr[i].vy = _require_finite_scalar(_get_field(n, "vy", 0.0), f"node[{i}].vy")
        node_arr[i].omega = _require_finite_scalar(_get_field(n, "omega", 0.0), f"node[{i}].omega")
        node_arr[i].mass = _require_finite_scalar(_get_field(n, "mass", 1.0), f"node[{i}].mass")
        node_arr[i].radius = _require_finite_scalar(_get_field(n, "radius", 1.0), f"node[{i}].radius")
        node_arr[i].is_fixed = 1 if bool(_get_field(n, "is_fixed", False)) else 0
        node_arr[i].container_id = int(_get_field(n, "container_id", -1))

    if int(ego_id) not in seen_ids:
        raise ValueError(f"ego_id {ego_id} does not match any node.id in nodes")

    edge_arr = (TriadContactEdge * max(1, num_edges))()
    for i, e in enumerate(edges):
        edge_arr[i].u = int(_get_field(e, "u", 0))
        edge_arr[i].v = int(_get_field(e, "v", 0))
        edge_arr[i].normal_x = _require_finite_scalar(_get_field(e, "normal_x", 0.0), f"edge[{i}].normal_x")
        edge_arr[i].normal_y = _require_finite_scalar(_get_field(e, "normal_y", 0.0), f"edge[{i}].normal_y")
        edge_arr[i].contact_distance = _require_finite_scalar(
            _get_field(e, "contact_distance", 0.0), f"edge[{i}].contact_distance"
        )
        edge_arr[i].is_active = 1 if bool(_get_field(e, "is_active", True)) else 0
        edge_arr[i].edge_type = int(_get_field(e, "edge_type", 0))
        edge_arr[i]._pad = 0

    lib = load_native_library()
    out_dx = ctypes.c_float(0.0)
    out_dy = ctypes.c_float(0.0)
    edges_ptr = edge_arr if num_edges > 0 else None

    rc = lib.contact_sheaf_se2_step_f32(
        node_arr,
        ctypes.c_uint32(num_nodes),
        edges_ptr,
        ctypes.c_uint32(num_edges),
        ctypes.c_uint32(int(ego_id)),
        ctypes.c_float(dx_f),
        ctypes.c_float(dy_f),
        ctypes.byref(out_dx),
        ctypes.byref(out_dy),
    )
    if rc != 0:
        raise RuntimeError(f"contact_sheaf_se2_step_f32 failed with code {rc}")

    updated_nodes: List[Dict[str, Any]] = []
    for i in range(num_nodes):
        nd = node_arr[i]
        updated_nodes.append(
            {
                "id": int(nd.id),
                "color": int(nd.color),
                "x": float(nd.x),
                "y": float(nd.y),
                "theta": float(nd.theta),
                "vx": float(nd.vx),
                "vy": float(nd.vy),
                "omega": float(nd.omega),
                "mass": float(nd.mass),
                "radius": float(nd.radius),
                "is_fixed": bool(nd.is_fixed),
                "container_id": int(nd.container_id),
            }
        )

    return float(out_dx.value), float(out_dy.value), updated_nodes


def rigid_contact_coboundary_solver(
    nodes: Sequence[Any],
    edges: Sequence[Any],
    ego_id: int,
    dx: float,
    dy: float,
) -> Tuple[float, float, List[Dict[str, Any]]]:
    """Domain-native alias for :func:`contact_sheaf_se2_step`.

    Parameters
    ----------
    nodes : Sequence[dict or ContactNode]
        Contact graph nodes (length in ``[1, 64]``).
    edges : Sequence[dict or ContactEdge]
        Contact graph edges (length in ``[0, 128]``).
    ego_id : int
        Actuated ego body ID.
    dx : float
        Desired finite x-displacement.
    dy : float
        Desired finite y-displacement.

    Returns
    -------
    Tuple[float, float, List[Dict[str, Any]]]
        ``(projected_dx, projected_dy, updated_nodes)``.
    """
    return contact_sheaf_se2_step(nodes, edges, ego_id, dx, dy)


def continuity_clutter_filter(
    current: Union[np.ndarray, Sequence[Any]],
    previous: Optional[Union[np.ndarray, Sequence[Any], float]] = None,
    threshold: float = 0.1,
    *,
    clock_threshold: float = 0.85,
) -> Tuple[np.ndarray, np.ndarray]:
    """Continuity clutter filter separating ``H_clock (+) H_nope`` subspaces.

    Supports both:
    - **2-frame C-ABI mode**: ``continuity_clutter_filter(current, previous, threshold=0.1)``
      returning ``(clock_mask, nope_mask)`` as ``uint8`` masks via ``continuity_clutter_filter_f32``.
    - **Multi-frame sequence mode**: ``continuity_clutter_filter(frames_or_ticks, clock_threshold=0.85)``
      returning ``(filtered_sequence, clock_mask_bool)`` where periodic sign-flipping flicker
      channels are frozen to their initial baseline.

    Parameters
    ----------
    current : np.ndarray or Sequence
        Current observation frame (2-frame mode) or ``(T, ...)`` sequence (multi-frame mode).
    previous : np.ndarray or float, optional
        Previous observation frame of identical shape (2-frame mode), or optional scalar
        ``clock_threshold`` when called positionally as ``(frames_or_ticks, 0.85)``.
    threshold : float, default=0.1
        Finite amplitude difference threshold in 2-frame mode.
    clock_threshold : float, default=0.85
        Sign-flip ratio threshold in multi-frame mode.

    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        ``(clock_mask, nope_mask)`` in 2-frame mode, or ``(filtered_seq, clock_mask)`` in multi-frame mode.
    """
    # Multi-frame mode when previous is omitted or passed as a scalar clock_threshold
    if previous is None or (
        isinstance(previous, (int, float, np.floating, np.integer)) and not isinstance(previous, bool)
    ):
        clk_thresh = _require_finite_scalar(
            float(previous) if previous is not None else clock_threshold, "clock_threshold"
        )
        seq = np.asarray(current, dtype=np.float32)
        if not np.all(np.isfinite(seq)):
            raise ValueError("continuity_clutter_filter sequence contains non-finite values")
        if seq.ndim < 2 or seq.shape[0] < 2:
            return seq.copy(), np.zeros(seq.shape[1:] if seq.ndim >= 2 else seq.shape, dtype=bool)
        temporal_diff = np.diff(seq, axis=0)
        sign_flips = np.sum(temporal_diff[:-1] * temporal_diff[1:] < 0, axis=0)
        total_transitions = max(1, temporal_diff.shape[0] - 1)
        flicker_ratio = sign_flips / float(total_transitions)
        clock_mask_bool = np.asarray(flicker_ratio >= clk_thresh, dtype=bool)
        filtered = np.where(clock_mask_bool[np.newaxis, ...], seq[:1, ...], seq).astype(np.float32, copy=True)
        return filtered, clock_mask_bool

    # 2-frame C-ABI mode
    thresh_f = _require_finite_scalar(threshold, "threshold")
    cur_raw = np.asarray(current, dtype=np.float32)
    prev_raw = np.asarray(previous, dtype=np.float32)
    if cur_raw.size == 0 or cur_raw.shape != prev_raw.shape:
        raise ValueError(
            f"continuity_clutter_filter requires non-empty matching shapes (got {cur_raw.shape} vs {prev_raw.shape})"
        )
    if not np.all(np.isfinite(cur_raw)) or not np.all(np.isfinite(prev_raw)):
        raise ValueError("continuity_clutter_filter inputs contain non-finite values")

    lib = load_native_library()
    cur_c = np.ascontiguousarray(cur_raw.reshape(-1), dtype=np.float32)
    prev_c = np.ascontiguousarray(prev_raw.reshape(-1), dtype=np.float32)
    count = cur_c.size

    clock_m = np.zeros(count, dtype=np.uint8)
    nope_m = np.zeros(count, dtype=np.uint8)

    rc = lib.continuity_clutter_filter_f32(
        cur_c.ctypes.data_as(_C_FLOAT_P),
        prev_c.ctypes.data_as(_C_FLOAT_P),
        clock_m.ctypes.data_as(_C_UINT8_P),
        nope_m.ctypes.data_as(_C_UINT8_P),
        ctypes.c_size_t(count),
        ctypes.c_float(thresh_f),
    )
    if rc != 0:
        raise RuntimeError(f"continuity_clutter_filter_f32 failed with code {rc}")

    return clock_m.reshape(cur_raw.shape), nope_m.reshape(cur_raw.shape)


# =============================================================================
# 64-Byte Cache-Line Aligned Native Arena Wrapper
# =============================================================================


class NativeTriadArena:
    """Zero-copy Python wrapper for a 64-byte aligned ``TriadUniversalArena`` (894,912 B).

    Parameters
    ----------
    use_global : bool, default=False
        When ``False`` (default), allocates an isolated, 64-byte aligned instance buffer
        and initializes identity operators via ``triad_arena_init``. When ``True``, binds
        to the process-global static arena returned by ``triad_arena_global``.
    """

    def __init__(self, use_global: bool = False, *, lock_global: bool = False) -> None:
        self.lib = load_native_library()
        self._use_global = bool(use_global)
        self._locked_global = False
        if self._use_global:
            self._raw_buf = None
            if lock_global:
                ptr = self.lib.triad_arena_global_try_lock()
                if not ptr:
                    raise RuntimeError(
                        "GLOBAL_ARENA is currently locked by another thread; use NativeTriadArena(use_global=False)"
                    )
                self._ptr = ptr
                self._locked_global = True
            else:
                self._ptr = self.lib.triad_arena_global()
            self._arena_ptr = self._ptr
            self._arena_struct = self._ptr.contents
        else:
            sz = ctypes.sizeof(TriadUniversalArena)
            self._raw_buf = (ctypes.c_uint8 * (sz + 63))()
            aligned_addr = (ctypes.addressof(self._raw_buf) + 63) & ~63
            self._arena_struct = TriadUniversalArena.from_address(aligned_addr)
            self._ptr = ctypes.pointer(self._arena_struct)
            self._arena_ptr = self._ptr
            rc = self.lib.triad_arena_init_checked(self._ptr, ctypes.c_size_t(sz))
            if rc != 0:
                raise RuntimeError(f"triad_arena_init_checked failed with code {rc}")

    def close(self) -> None:
        """Release the atomic global arena lock if this instance acquired it."""
        if self._locked_global:
            self.lib.triad_arena_global_unlock(self._ptr)
            self._locked_global = False

    def __enter__(self) -> "NativeTriadArena":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @property
    def address(self) -> int:
        """64-byte aligned memory address of the underlying ``TriadUniversalArena``."""
        return ctypes.addressof(self._arena_struct)

    def reset(self) -> None:
        """Reset control counters, Morse gate state, and identity operators."""
        self.lib.triad_arena_reset(self._ptr)

    def step(self) -> None:
        """Advance ``step_counter``, ``ring_head``, and ``telemetry.execution_cycles``."""
        self.lib.triad_arena_step(self._ptr)

    @property
    def step_counter(self) -> int:
        return int(self._arena_struct.step_counter)

    @property
    def ring_head(self) -> int:
        return int(self._arena_struct.ring_head)

    @property
    def spatial_input(self) -> np.ndarray:
        return np.ctypeslib.as_array(self._arena_struct.spatial_input).reshape(128, 128)

    @property
    def spatial_output(self) -> np.ndarray:
        return np.ctypeslib.as_array(self._arena_struct.spatial_output).reshape(128, 128)

    @property
    def salience_map(self) -> np.ndarray:
        return np.ctypeslib.as_array(self._arena_struct.salience_map).reshape(128, 128)

    @property
    def curl_buffer(self) -> np.ndarray:
        return np.ctypeslib.as_array(self._arena_struct.curl_buffer).reshape(128, 128)

    @property
    def ring_buffer(self) -> np.ndarray:
        return np.ctypeslib.as_array(self._arena_struct.ring_buffer).reshape(8, 128, 128)

    @property
    def mask_clock(self) -> np.ndarray:
        return np.ctypeslib.as_array(self._arena_struct.mask_clock).reshape(128, 128)

    @property
    def mask_nope(self) -> np.ndarray:
        return np.ctypeslib.as_array(self._arena_struct.mask_nope).reshape(128, 128)

    @property
    def mask_glare(self) -> np.ndarray:
        return np.ctypeslib.as_array(self._arena_struct.mask_glare).reshape(128, 128)

    @property
    def mask_deferral(self) -> np.ndarray:
        return np.ctypeslib.as_array(self._arena_struct.mask_deferral).reshape(128, 128)

    @property
    def triad_tensor_w(self) -> np.ndarray:
        return np.ctypeslib.as_array(self._arena_struct.triad_tensor_w).reshape(16, 16, 16)

    @property
    def cascade_w_rec(self) -> np.ndarray:
        return np.ctypeslib.as_array(self._arena_struct.cascade_w_rec).reshape(16, 16, 16)

    @property
    def rotor_so16_a(self) -> np.ndarray:
        return np.ctypeslib.as_array(self._arena_struct.rotor_so16_a).reshape(16, 16)

    @property
    def rotor_so16_r(self) -> np.ndarray:
        return np.ctypeslib.as_array(self._arena_struct.rotor_so16_r).reshape(16, 16)

    @property
    def rotor_v_in(self) -> np.ndarray:
        return np.ctypeslib.as_array(self._arena_struct.rotor_v_in)

    @property
    def rotor_v_out(self) -> np.ndarray:
        return np.ctypeslib.as_array(self._arena_struct.rotor_v_out)

    @property
    def stiffness_so3_r(self) -> np.ndarray:
        return np.ctypeslib.as_array(self._arena_struct.stiffness_so3_r)[:9].reshape(3, 3)

    @property
    def stiffness_so6_m(self) -> np.ndarray:
        return np.ctypeslib.as_array(self._arena_struct.stiffness_so6_m)[:36].reshape(6, 6)

    @property
    def stiffness_c_base(self) -> np.ndarray:
        return np.ctypeslib.as_array(self._arena_struct.stiffness_c_base)[:36].reshape(6, 6)

    @property
    def stiffness_c_rot(self) -> np.ndarray:
        return np.ctypeslib.as_array(self._arena_struct.stiffness_c_rot)[:36].reshape(6, 6)

    @property
    def morse_state(self) -> TriadMorseState:
        return self._arena_struct.morse_state

    @property
    def telemetry(self) -> TriadTelemetry:
        return self._arena_struct.telemetry


# =============================================================================
# Synchronous Parity Verification (Side-Effect Free)
# =============================================================================


def verify_native_parity() -> Dict[str, Any]:
    """Synchronous verification comparing native Rust SIMD outputs with the Python oracle.

    Side-effect free (does not mutate global NumPy RNG state or global arena buffers).

    Returns
    -------
    Dict[str, Any]
        Verification summary with ``passed``, ``operator_residuals``, ``arena_size_bytes``,
        and ``theorems_verified``.
    """
    results: Dict[str, Any] = {
        "passed": False,
        "operator_residuals": {},
        "theorems_verified": [],
    }

    # 1. Skew Triad Operator Parity (Theorems 2.1 - 2.3)
    u_test = np.array(
        [0.5, 0.25, -0.1, 0.8, 0.0, 0.3, 0.1, -0.4, 0.2, 0.1, 0.5, -0.2, 0.0, 0.1, 0.3, -0.1],
        dtype=np.float32,
    )
    v_test = np.array([0.25] * 16, dtype=np.float32)

    native_v1 = skew_triad_step(u_test, v_test, None, gamma=0.05)
    r_in = float(np.linalg.norm(v_test))
    r_out = float(np.linalg.norm(native_v1))
    drift1 = float(abs(r_out - r_in))

    assert drift1 <= 1.0e-7, f"skew_triad_step radial drift {drift1} exceeds 1.0e-7"
    results["operator_residuals"]["skew_triad_drift"] = drift1
    results["theorems_verified"].append("Thm 2.1-2.3 (skew_triad_antisymmetry_and_tangency)")

    # 2. 16-Step Slow-Fast Cascade Parity (Theorem 2.6)
    v_casc, casc_drift = slow_fast_cascade_k16(u_test, v_test, None, k_steps=16, gamma=0.05)
    assert casc_drift <= 1.0e-7, f"16-step cascade drift {casc_drift} exceeds 1.0e-7"
    results["operator_residuals"]["cascade_k16_radial_drift"] = casc_drift
    results["theorems_verified"].append("Thm 2.6 (triad_multistep_spherical_invariance)")

    # 3. Online Rank-2 Cayley Rotor Parity — basis & non-orthogonal vectors (Theorem 2.10a)
    r_mat, v_cayley, cayley_drift = cayley_rotor_so16_step(3, 11, alpha=0.5, v_in=v_test)
    assert cayley_drift <= 1.0e-7, f"Cayley rotor drift {cayley_drift} exceeds 1.0e-7"
    e3 = np.zeros(16, dtype=np.float32)
    e3[3] = 1.0
    e11 = np.zeros(16, dtype=np.float32)
    e11[11] = 1.0
    v_cayley_vec, cayley_vec_drift = cayley_rotor_so16_vectors(e3, e11, alpha=0.5, v_in=v_test)
    assert cayley_vec_drift <= 1.0e-7, f"Cayley vector-pair rotor drift {cayley_vec_drift} exceeds 1.0e-7"
    assert float(np.max(np.abs(v_cayley_vec - v_cayley))) <= 1.0e-6

    eye16 = np.eye(16, dtype=np.float32)
    ortho_err = float(np.max(np.abs(r_mat.T @ r_mat - eye16)))
    assert ortho_err <= 1.0e-6, f"Cayley rotor orthogonality error {ortho_err} exceeds 1.0e-6"
    results["operator_residuals"]["cayley_norm_drift"] = cayley_drift
    results["operator_residuals"]["cayley_ortho_error"] = ortho_err
    results["theorems_verified"].append("Thm 2.10a (cayley_rank2_orthogonality_nd)")

    # 4. Deterministic 256-sample Strided Stack MAD Floor (0.000e+00 residual)
    test_salience = (np.sin(np.linspace(0, 100, 16384, dtype=np.float32)) ** 2).astype(np.float32)
    clock_m = np.zeros(16384, dtype=np.uint8)
    clock_m[::128] = 1

    native_mad = compute_spatial_mad_floor_256(test_salience, clock_m)

    samples = []
    for idx in range(256):
        p_idx = (idx * 64) % 16384
        if clock_m[p_idx] != 0:
            samples.append(np.float32(0.0))
        else:
            samples.append(np.float32(test_salience[p_idx]))
    samples.sort()
    ref_med = np.float32(0.5) * (samples[127] + samples[128])
    devs = [np.float32(abs(s - ref_med)) for s in samples]
    devs.sort()
    ref_mad = np.float32(0.5) * (devs[127] + devs[128])
    ref_floor = float(ref_med + np.float32(5.5 * 1.4826) * ref_mad)

    mad_residual = float(abs(native_mad - ref_floor))
    assert mad_residual <= 1.0e-7, f"MAD floor residual {mad_residual} exceeds 1.0e-7"
    results["operator_residuals"]["mad_floor_residual"] = mad_residual
    results["theorems_verified"].append("Thm 2.7 (spatial_mad_floor_deterministic)")

    # 5. SO(6) Kelvin-Mandel Stiffness Rotor & Direct Conjugation (Theorem 2.7)
    theta = np.pi / 6.0
    r3 = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    c_base = np.array(
        [
            [100.0, 20.0, 10.0, 0.0, 0.0, 0.0],
            [20.0, 90.0, 15.0, 0.0, 0.0, 0.0],
            [10.0, 15.0, 80.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 30.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 25.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 35.0],
        ],
        dtype=np.float64,
    )

    m6, c_rot, trace_res_f64 = kelvin_mandel_so6_rotor(r3, c_base)
    c_rot_direct, direct_res_f64 = rotate_stiffness_so6(m6, c_base, return_residual=True)
    assert trace_res_f64 <= 1.14e-13, f"SO(6) trace residual {trace_res_f64} exceeds 1.14e-13 in f64"
    assert direct_res_f64 <= 1.14e-13
    assert np.array_equal(c_rot, c_rot_direct)
    results["operator_residuals"]["so6_trace_residual_f64"] = trace_res_f64
    results["theorems_verified"].append("Thm 2.7 (so6_stiffness_trace_conservation)")

    # 6. SE(2) Contact Sheaf Unilateral Non-Penetration (Theorem 2.10b)
    nodes = [
        {"id": 10, "x": 0.0, "y": 0.0, "is_fixed": False},
        {"id": 20, "x": 1.0, "y": 0.0, "is_fixed": False},
        {"id": 30, "x": 2.0, "y": 0.0, "is_fixed": True},
    ]
    edges = [
        {"u": 10, "v": 20, "normal_x": 1.0, "normal_y": 0.0, "is_active": True},
        {"u": 20, "v": 30, "normal_x": 1.0, "normal_y": 0.0, "is_active": True},
    ]
    pdx, pdy, _ = contact_sheaf_se2_step(nodes, edges, ego_id=10, dx=1.0, dy=0.0)
    assert pdx == 0.0 and pdy == 0.0, "Displacement must collapse to 0 on head-on wall encounter"
    results["operator_residuals"]["contact_sheaf_wall_penetration"] = pdx
    results["theorems_verified"].append("Thm 2.10b (contact_sheaf_moreau_projection)")

    # 7. TriadUniversalArena 24-Partition Layout & 64-Byte Alignment (Theorem 2.11)
    lib = load_native_library()
    arena_sz = lib.triad_arena_size_bytes()
    assert arena_sz == TRIAD_ARENA_SIZE_BYTES, f"Expected arena size 894,912 bytes, got {arena_sz}"
    assert ctypes.sizeof(TriadUniversalArena) == arena_sz
    assert arena_sz <= 1_258_291
    assert arena_sz % 64 == 0

    local_arena = NativeTriadArena(use_global=False)
    assert local_arena.address % 64 == 0, f"Local arena address {local_arena.address:#x} not 64-byte aligned"
    assert np.allclose(local_arena.stiffness_so3_r, np.eye(3, dtype=np.float32))
    assert np.allclose(local_arena.stiffness_so6_m, np.eye(6, dtype=np.float32))
    assert np.allclose(local_arena.rotor_so16_r, np.eye(16, dtype=np.float32))

    subbuffer_fields = [
        "spatial_input",
        "spatial_output",
        "salience_map",
        "curl_buffer",
        "ring_buffer",
        "mask_clock",
        "mask_nope",
        "mask_glare",
        "mask_deferral",
        "triad_tensor_w",
        "cascade_w_rec",
        "rotor_so16_a",
        "rotor_so16_r",
        "rotor_v_in",
        "rotor_v_out",
        "stiffness_so3_r",
        "stiffness_so6_m",
        "stiffness_c_base",
        "stiffness_c_rot",
        "contact_nodes",
        "contact_edges",
        "morse_state",
        "telemetry",
        "step_counter",
    ]
    for fname in subbuffer_fields:
        offset = getattr(TriadUniversalArena, fname).offset
        assert offset % 64 == 0, f"Sub-buffer '{fname}' offset {offset} is not 64-byte aligned"

    results["arena_size_bytes"] = arena_sz
    results["theorems_verified"].append("Thm 2.11 (sram_arena_layout_verified)")

    # 8. Cross-check against pure-Python TriadCoreEngine(backend="python")
    from triad_core.operators import TriadCoreEngine

    engine = TriadCoreEngine(backend="python")
    w_parity = np.zeros((16, 16, 16), dtype=np.float32)
    w_parity[0, 1, 2] = 0.5
    w_parity[0, 2, 1] = -0.5
    nat_v = skew_triad_step(u_test, v_test, w_parity, 0.05)
    py_res = engine.so_skew_tiebreaker(u_test, v_test, w_parity, 0.05)
    cross_res = float(np.max(np.abs(nat_v - py_res)))
    assert cross_res <= 1.0e-6, f"Oracle cross parity {cross_res} exceeds 1.0e-6"
    results["operator_residuals"]["oracle_cross_parity"] = cross_res

    py_casc = engine.slow_fast_cascade_k16(u_test, v_test, None, gamma=0.05, k_steps=16)
    casc_cross_err = float(np.max(np.abs(v_casc - py_casc)))
    assert casc_cross_err <= 1.0e-7, f"Oracle cascade cross parity {casc_cross_err} exceeds 1.0e-7"
    results["operator_residuals"]["oracle_cascade_parity"] = casc_cross_err

    py_v_cayley, _ = engine.cayley_attitude_update(3, 11, 0.5, v_test)
    cayley_cross_err = float(np.max(np.abs(v_cayley - py_v_cayley)))
    assert cayley_cross_err <= 1.0e-6, f"Oracle Cayley cross parity {cayley_cross_err} exceeds 1.0e-6"
    results["operator_residuals"]["oracle_cayley_parity"] = cayley_cross_err

    py_m6, py_c_rot = engine.kelvin_mandel_so6_rotor(r3, c_base)
    so6_cross_err = float(max(np.max(np.abs(m6 - py_m6)), np.max(np.abs(c_rot - py_c_rot))))
    assert so6_cross_err <= 1.14e-13, f"Oracle SO(6) cross parity {so6_cross_err} exceeds 1.14e-13"
    results["operator_residuals"]["oracle_so6_f64_parity"] = so6_cross_err

    py_mad = engine.compute_spatial_mad_floor_256(test_salience, clock_m)
    mad_cross_err = float(abs(native_mad - py_mad))
    assert mad_cross_err <= 1.0e-7, f"Oracle MAD cross parity {mad_cross_err} exceeds 1.0e-7"
    results["operator_residuals"]["oracle_mad_parity"] = mad_cross_err

    frame_2d = test_salience.reshape(128, 128)
    clock_2d = clock_m.reshape(128, 128)
    nat_sal_2d, nat_spikes_2d, nat_mad_2d = beltrami_morse_gate(frame_2d, clock_mask=clock_2d)
    py_gate_2d = engine.morse_innovation_gate(frame_2d, clock_mask=clock_2d)
    beltrami_sal_err = float(np.max(np.abs(nat_sal_2d - py_gate_2d["salience"])))
    beltrami_mad_err = float(abs(nat_mad_2d - py_gate_2d["mad_floor"]))
    assert beltrami_sal_err <= 1.0e-7, f"Oracle 2D Beltrami salience parity {beltrami_sal_err} exceeds 1.0e-7"
    assert beltrami_mad_err <= 1.0e-7, f"Oracle 2D Beltrami MAD parity {beltrami_mad_err} exceeds 1.0e-7"
    assert np.array_equal(nat_spikes_2d, py_gate_2d["spike_mask"]), "Oracle 2D Beltrami spike_mask mismatch"
    results["operator_residuals"]["oracle_beltrami_2d_parity"] = beltrami_sal_err

    results["passed"] = True
    return results


if __name__ == "__main__":
    parity_summary = verify_native_parity()
    print("verify_native_parity() ->", parity_summary)
    assert parity_summary["passed"], f"Verification failed: {parity_summary}"
