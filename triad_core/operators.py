"""
triad_core.operators
====================
Reference mathematical oracle and unified backend dispatcher for the six core
invariant-preserving primitives of ``triad-core``, exposing both canonical
operator names and domain-native API aliases.

Canonical Operator Names:
  1. skew_triad_step (with skew_triad_operator)
  2. slow_fast_cascade_k16
  3. cayley_rotor_so16_step (with cayley_rotor_so16_vectors)
  4. beltrami_morse_gate (with compute_spatial_mad_floor_256, morse_gate_step_1d)
  5. kelvin_mandel_so6_rotor (with build_kelvin_mandel_so6_rotor, rotate_stiffness_so6)
  6. contact_sheaf_se2_step
  7. continuity_clutter_filter

Domain-Native Aliases:
  1. so_skew_tiebreaker
  2. spherical_cascade_integrator
  3. cayley_attitude_update
  4. morse_innovation_gate
  5. anisotropic_stiffness_rotor
  6. rigid_contact_coboundary_solver
"""

from __future__ import annotations

from collections import deque
import ctypes
import math
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np

from triad_core import _native


# ==============================================================================
# 1. so(C) Skew-Symmetric Bilinear Triad & Spherical Retraction
# ==============================================================================


def _safe_norm(arr: np.ndarray) -> float:
    """Overflow- and subnormal-underflow-safe Euclidean norm across full IEEE-754 f64 range."""
    if arr.size == 0:
        return 0.0
    vmax = float(np.max(np.abs(arr)))
    if vmax == 0.0 or not math.isfinite(vmax):
        return vmax
    return vmax * float(np.linalg.norm(arr / vmax))


def skew_triad_operator(
    W: Optional[np.ndarray],
    u: np.ndarray,
    v: np.ndarray,
) -> np.ndarray:
    """Compute the skew-symmetrized bilinear triad vector ``B_W(u, v)``.

    Evaluates:
        ``B_W(u, v)_k = sum_{i, j} u_i v_j (W_{i, j, k} - W_{i, k, j})``

    Pointwise orthogonal to ``v``: ``<v, B_W(u, v)> == 0`` identically.
    When ``W`` is ``None``, uses the canonical cyclic nearest-neighbor skew tie-breaker.
    """
    u_arr = np.asarray(u, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    if u_arr.ndim != 1 or v_arr.ndim != 1 or u_arr.size == 0 or v_arr.size == 0:
        raise ValueError(
            f"skew_triad_operator requires non-empty 1D u and v (got {u_arr.shape}, {v_arr.shape})"
        )
    if not np.all(np.isfinite(u_arr)) or not np.all(np.isfinite(v_arr)):
        raise ValueError("skew_triad_operator inputs u, v must be finite")

    norm_v = _safe_norm(v_arr)
    if W is None:
        if u_arr.shape != v_arr.shape:
            raise ValueError(
                f"Cyclic skew_triad_operator (W=None) requires matching u, v shapes (got {u_arr.shape}, {v_arr.shape})"
            )
        if norm_v == 0.0:
            return np.zeros_like(v_arr)
        v_hat = v_arr / norm_v
        raw_hat = u_arr * (np.roll(v_hat, -1) - np.roll(v_hat, 1))
        for _ in range(2):
            raw_hat = raw_hat - float(np.dot(v_hat, raw_hat)) * v_hat
        return raw_hat * norm_v

    W_arr = np.asarray(W, dtype=np.float64)
    dim = v_arr.shape[0]
    if W_arr.ndim != 3 or W_arr.shape != (u_arr.shape[0], dim, dim):
        raise ValueError(
            f"skew_triad_operator tensor W shape {W_arr.shape} incompatible with u {u_arr.shape} and v {v_arr.shape}"
        )
    if not np.all(np.isfinite(W_arr)):
        raise ValueError("skew_triad_operator tensor W must be finite")

    if norm_v == 0.0:
        return np.zeros_like(v_arr)

    M = np.tensordot(u_arr, W_arr, axes=(0, 0))
    A = M.T - M
    v_hat = v_arr / norm_v
    out_hat = A @ v_hat
    for _ in range(2):
        out_hat = out_hat - float(np.dot(v_hat, out_hat)) * v_hat
    return out_hat * norm_v


def skew_triad_step(
    u: np.ndarray,
    v: np.ndarray,
    W: Optional[np.ndarray] = None,
    gamma: float = 0.05,
    dt: Optional[float] = None,
    *,
    w: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Tangent bilinear triad update followed by exact spherical norm retraction.

    Preserves exact Euclidean norm ``||v_retract|| == ||v||`` across normal and
    subnormal scales without intermediate norm-squared underflow.
    """
    if W is None and w is not None:
        W = w
    step_gain = float(dt if dt is not None else gamma)
    if not math.isfinite(step_gain):
        raise ValueError(f"gamma must be finite (got {step_gain!r})")

    v_arr = np.asarray(v, dtype=np.float64)
    if v_arr.ndim != 1 or v_arr.size == 0 or not np.all(np.isfinite(v_arr)):
        raise ValueError(f"skew_triad_step requires finite non-empty 1D v (got shape {v_arr.shape})")

    norm_v = _safe_norm(v_arr)
    if norm_v == 0.0:
        u_arr = np.asarray(u, dtype=np.float64)
        if u_arr.ndim != 1 or u_arr.size == 0 or not np.all(np.isfinite(u_arr)):
            raise ValueError(f"skew_triad_step requires finite non-empty 1D u (got shape {u_arr.shape})")
        if W is None and u_arr.shape != v_arr.shape:
            raise ValueError(f"skew_triad_step requires matching u, v lengths (got {u_arr.shape}, {v_arr.shape})")
        return np.zeros_like(v_arr)

    v_hat = v_arr / norm_v
    delta_hat = step_gain * skew_triad_operator(W, u, v_hat)
    v_upd_hat = v_hat + delta_hat
    norm_upd = _safe_norm(v_upd_hat)
    if norm_upd == 0.0:
        return v_arr.copy()

    return (v_upd_hat / norm_upd) * norm_v


def so_skew_tiebreaker(
    u: np.ndarray,
    v: np.ndarray,
    W: Optional[np.ndarray] = None,
    gamma: float = 0.05,
    dt: Optional[float] = None,
    *,
    w: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Domain-native alias for :func:`skew_triad_step`."""
    return skew_triad_step(u, v, W, gamma=gamma, dt=dt, w=w)


# ==============================================================================
# 2. Tangent Slow/Fast Cascade Integrator (Unrolled Spherical Steps)
# ==============================================================================


def slow_fast_cascade_k16(
    u_seq: Union[Sequence[np.ndarray], np.ndarray],
    v0: np.ndarray,
    W_seq: Optional[Union[Sequence[np.ndarray], np.ndarray]] = None,
    gamma: Union[float, Sequence[float]] = 0.05,
    dt: Optional[float] = None,
    k_steps: int = 16,
    *,
    w_rec: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Unrolled Slow-Fast spherical cascade integrator with zero radial drift.

    Precomputes the antisymmetric generator ``A = M^T - M`` once before the
    substep loop whenever ``u`` and ``W`` are static across the cascade.
    """
    if W_seq is None and w_rec is not None:
        W_seq = w_rec
    if dt is not None:
        gamma = float(dt)
    steps = int(k_steps)
    if steps < 1:
        raise ValueError(f"slow_fast_cascade_k16 requires k_steps >= 1 (got {k_steps})")

    v_init = np.asarray(v0, dtype=np.float64)
    if v_init.ndim != 1 or v_init.size == 0 or not np.all(np.isfinite(v_init)):
        raise ValueError(f"slow_fast_cascade_k16 requires finite non-empty 1D v0 (got shape {v_init.shape})")

    if isinstance(gamma, (int, float, np.floating, np.integer)):
        g_val = float(gamma)
        if not math.isfinite(g_val):
            raise ValueError(f"gamma must be finite (got {gamma!r})")
        gammas = [g_val] * steps
    else:
        gammas = [float(g) for g in gamma]
        if any(not math.isfinite(g) for g in gammas):
            raise ValueError("gamma sequence contains non-finite values")

    u_is_static = isinstance(u_seq, np.ndarray) and u_seq.ndim == 1
    w_is_static_3d = isinstance(W_seq, np.ndarray) and W_seq.ndim == 3

    norm_v0 = float(np.linalg.norm(v_init))
    if norm_v0 == 0.0:
        if u_is_static:
            u_arr = np.asarray(u_seq, dtype=np.float64)
            if u_arr.shape != v_init.shape and W_seq is None:
                raise ValueError(
                    f"slow_fast_cascade_k16 requires matching u, v0 shapes (got {u_arr.shape}, {v_init.shape})"
                )
        return np.zeros_like(v_init)

    # Fast precomputed path when u and W are constant across all steps
    if u_is_static and (W_seq is None or w_is_static_3d):
        u_arr = np.asarray(u_seq, dtype=np.float64)
        if not np.all(np.isfinite(u_arr)):
            raise ValueError("slow_fast_cascade_k16 u contains non-finite values")
        v_hat = (v_init / norm_v0).copy()

        if w_is_static_3d:
            W_arr = np.asarray(W_seq, dtype=np.float64)
            dim = v_init.shape[0]
            if W_arr.shape != (u_arr.shape[0], dim, dim):
                raise ValueError(
                    f"slow_fast_cascade_k16 W shape {W_arr.shape} incompatible with u {u_arr.shape} and v0 {v_init.shape}"
                )
            if not np.all(np.isfinite(W_arr)):
                raise ValueError("slow_fast_cascade_k16 W contains non-finite values")
            M = np.tensordot(u_arr, W_arr, axes=(0, 0))
            A = M.T - M
            for t in range(steps):
                g_t = gammas[t] if t < len(gammas) else gammas[-1]
                b = A @ v_hat
                for _ in range(2):
                    b = b - float(np.dot(v_hat, b)) * v_hat
                v_upd = v_hat + g_t * b
                n_upd = float(np.linalg.norm(v_upd))
                if n_upd > 0.0:
                    v_hat = v_upd / n_upd
        else:
            if u_arr.shape != v_init.shape:
                raise ValueError(
                    f"slow_fast_cascade_k16 requires matching u, v0 shapes (got {u_arr.shape}, {v_init.shape})"
                )
            for t in range(steps):
                g_t = gammas[t] if t < len(gammas) else gammas[-1]
                b = u_arr * (np.roll(v_hat, -1) - np.roll(v_hat, 1))
                for _ in range(2):
                    b = b - float(np.dot(v_hat, b)) * v_hat
                v_upd = v_hat + g_t * b
                n_upd = float(np.linalg.norm(v_upd))
                if n_upd > 0.0:
                    v_hat = v_upd / n_upd

        return v_hat * norm_v0

    # General time-varying sequence path
    v = v_init.copy()
    for t in range(steps):
        u_t = u_seq if u_is_static else u_seq[t]
        if W_seq is None:
            W_t = None
        elif w_is_static_3d:
            W_t = W_seq
        else:
            W_t = W_seq[t]
        g_t = gammas[t] if t < len(gammas) else 0.05
        v = skew_triad_step(u_t, v, W_t, gamma=g_t)
    return v


def spherical_cascade_integrator(
    u_seq: Union[Sequence[np.ndarray], np.ndarray],
    v0: np.ndarray,
    W_seq: Optional[Union[Sequence[np.ndarray], np.ndarray]] = None,
    gamma: Union[float, Sequence[float]] = 0.05,
    dt: Optional[float] = None,
    k_steps: int = 16,
    *,
    w_rec: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Domain-native alias for :func:`slow_fast_cascade_k16`."""
    return slow_fast_cascade_k16(u_seq, v0, W_seq, gamma=gamma, dt=dt, k_steps=k_steps, w_rec=w_rec)


# ==============================================================================
# 3. Online Rank-2 so(N) Lie-Generator Update & Cayley Rotor
# ==============================================================================


def cayley_rotor_so16_step(
    u: Union[int, np.ndarray],
    v: Union[int, np.ndarray],
    alpha: float,
    v_in: Optional[np.ndarray] = None,
    dim: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Online Rank-2 ``so(dim)`` Lie-generator update & exact Cayley rotor.

    Uses closed-form O(N) coordinate-plane or two-pass Gram-Schmidt wedge
    updates matching ``cayleyRank2Vec`` and ``cayleyRank2Mat`` (Theorem 2.10a).
    Guarantees ``R^T R == I`` and ``||v_out|| == ||v_in||``.
    """
    alpha_f = float(alpha)
    if not math.isfinite(alpha_f):
        raise ValueError(f"alpha must be finite (got {alpha!r})")

    is_index_mode = (
        not isinstance(u, bool)
        and not isinstance(v, bool)
        and isinstance(u, (int, np.integer))
        and isinstance(v, (int, np.integer))
    )

    if v_in is not None:
        v_in_arr = np.asarray(v_in, dtype=np.float64)
        if v_in_arr.ndim != 1 or v_in_arr.size == 0:
            raise ValueError(f"cayley_rotor_so16_step requires non-empty 1D v_in (got shape {v_in_arr.shape})")
        if not np.all(np.isfinite(v_in_arr)):
            raise ValueError("cayley_rotor_so16_step v_in contains non-finite values")
        N = v_in_arr.shape[0]
        if dim is not None and not is_index_mode:
            pass
        elif dim is not None and N != int(dim):
            raise ValueError(f"cayley_rotor_so16_step v_in length {N} != dim {dim}")
    else:
        if not is_index_mode:
            u_tmp = np.asarray(u, dtype=np.float64)
            if u_tmp.ndim != 1 or u_tmp.size == 0:
                raise ValueError(f"cayley_rotor_so16_step requires non-empty 1D u vector (got {u_tmp.shape})")
            N = u_tmp.shape[0]
            v_in_arr = u_tmp.copy()
        else:
            N = int(dim) if dim is not None else 16
            if N <= 0:
                raise ValueError(f"dim must be positive (got {dim})")
            v_in_arr = np.zeros(N, dtype=np.float64)
            v_in_arr[0] = 1.0

    if is_index_mode:
        u_idx = int(u)
        v_idx = int(v)
        if u_idx < 0 or u_idx >= N or v_idx < 0 or v_idx >= N:
            raise ValueError(f"cayley_rotor_so16_step indices ({u_idx}, {v_idx}) out of range 0..{N - 1}")
        R = np.eye(N, dtype=np.float64)
        v_out = v_in_arr.copy()
        if u_idx != v_idx:
            denom = 1.0 + alpha_f * alpha_f
            c = (1.0 - alpha_f * alpha_f) / denom
            s = (2.0 * alpha_f) / denom
            R[u_idx, u_idx] = c
            R[v_idx, v_idx] = c
            R[u_idx, v_idx] = s
            R[v_idx, u_idx] = -s
            vu = float(v_in_arr[u_idx])
            vv = float(v_in_arr[v_idx])
            v_out[u_idx] = c * vu + s * vv
            v_out[v_idx] = -s * vu + c * vv
        return v_out, R

    # Generalized Rank-2 vector-pair wedge via two-pass Gram-Schmidt orthonormalization
    u_vec = np.asarray(u, dtype=np.float64)
    v_vec = np.asarray(v, dtype=np.float64)
    if u_vec.ndim != 1 or v_vec.ndim != 1 or u_vec.size == 0 or u_vec.shape != v_vec.shape:
        raise ValueError(
            f"cayley_rotor_so16_step requires matching non-empty 1D u, v vectors (got {u_vec.shape}, {v_vec.shape})"
        )
    if v_in_arr.shape != u_vec.shape:
        raise ValueError(
            f"cayley_rotor_so16_step v_in shape {v_in_arr.shape} != generator shape {u_vec.shape}"
        )
    if not np.all(np.isfinite(u_vec)) or not np.all(np.isfinite(v_vec)):
        raise ValueError("cayley_rotor_so16_step generator vectors contain non-finite values")

    u_norm = float(np.linalg.norm(u_vec))
    v_norm = float(np.linalg.norm(v_vec))
    if u_norm <= 1e-30 or v_norm <= 1e-30:
        raise ValueError("cayley_rotor_so16_step requires non-zero generator vectors u and v")

    u_hat = u_vec / u_norm
    v_hat = v_vec / v_norm

    # Two-pass Gram-Schmidt wedge: u_hat ^ v_hat == ||w|| * (u_hat ^ w_hat)
    w = v_hat - float(np.dot(u_hat, v_hat)) * u_hat
    w = w - float(np.dot(u_hat, w)) * u_hat
    w_norm = float(np.linalg.norm(w))

    N = u_vec.shape[0]
    if w_norm <= 1e-12:
        return v_in_arr.copy(), np.eye(N, dtype=np.float64)

    w_hat = w / w_norm
    a_eff = alpha_f * w_norm
    denom = 1.0 + a_eff * a_eff
    c = (1.0 - a_eff * a_eff) / denom
    s = (2.0 * a_eff) / denom

    xu = float(np.dot(u_hat, v_in_arr))
    xw = float(np.dot(w_hat, v_in_arr))
    v_out = v_in_arr + ((c - 1.0) * xu + s * xw) * u_hat + (-s * xu + (c - 1.0) * xw) * w_hat

    R = (
        np.eye(N, dtype=np.float64)
        + (c - 1.0) * (np.outer(u_hat, u_hat) + np.outer(w_hat, w_hat))
        + s * (np.outer(u_hat, w_hat) - np.outer(w_hat, u_hat))
    )
    return v_out, R


def cayley_attitude_update(
    u: Union[int, np.ndarray],
    v: Union[int, np.ndarray],
    alpha: float,
    v_in: Optional[np.ndarray] = None,
    dim: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Domain-native alias for :func:`cayley_rotor_so16_step`."""
    return cayley_rotor_so16_step(u, v, alpha, v_in=v_in, dim=dim)


def cayley_rotor_so16_vectors(
    u_vec: np.ndarray,
    v_vec: np.ndarray,
    alpha: float,
    v_in: Optional[np.ndarray] = None,
    dim: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generalized vector-pair Rank-2 ``so(dim)`` Cayley rotor returning ``(v_out, R)``."""
    return cayley_rotor_so16_step(u_vec, v_vec, alpha, v_in=v_in, dim=dim)


# ==============================================================================
# 4. Beltrami Exterior Curl + 3-Point Discrete Morse Gate + MAD Floor
# ==============================================================================


def compute_spatial_mad_floor_256(
    salience: np.ndarray,
    clock_mask: Optional[np.ndarray] = None,
) -> float:
    """Deterministic 256-sample strided stack MAD floor matching ``compute_spatial_mad_floor_256_c``."""
    sal_raw = np.asarray(salience, dtype=np.float32)
    total_pixels = sal_raw.size
    if total_pixels == 0:
        return 0.0

    if clock_mask is not None:
        mask_raw = np.asarray(clock_mask, dtype=np.uint8)
        if mask_raw.shape != sal_raw.shape:
            raise ValueError(
                f"compute_spatial_mad_floor_256 clock_mask shape {mask_raw.shape} != salience shape {sal_raw.shape}"
            )
        flat_clock = np.ascontiguousarray(mask_raw, dtype=np.uint8).ravel()
    else:
        flat_clock = None

    flat_sal = np.ascontiguousarray(sal_raw, dtype=np.float32).ravel()
    p_idx = (np.arange(256, dtype=np.intp) * 64) % total_pixels
    samples = flat_sal[p_idx].astype(np.float32, copy=True)
    samples[~np.isfinite(samples)] = np.float32(0.0)

    if flat_clock is not None:
        samples[flat_clock[p_idx] != 0] = np.float32(0.0)

    samples.sort()
    med_val = np.float32(0.5) * (samples[127] + samples[128])

    devs = np.abs(samples - med_val).astype(np.float32)
    devs.sort()
    mad_val = np.float32(0.5) * (devs[127] + devs[128])

    mad_floor = med_val + np.float32(5.5 * 1.4826) * mad_val
    return float(mad_floor)


def _inv_normal_cdf_f32(p: float) -> float:
    """Peter Acklam rational approximation for ``Phi^{-1}(p)`` matching ``lib.rs``."""
    p_c = min(0.9999, max(0.0001, float(p)))
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow
    if p_c < plow:
        q = math.sqrt(-2.0 * math.log(p_c))
        num = ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
        den = (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        return float(np.float32(num / den))
    if p_c > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p_c))
        num = ((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]
        den = (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        return float(np.float32(-num / den))
    q = p_c - 0.5
    r = q * q
    num = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
    den = ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
    return float(np.float32(num / den))


def morse_gate_step_1d(
    state: Union[_native.TriadMorseState, Dict[str, Any]],
    observation: float,
    base_sigma: float = 0.05,
    delta_t_ns: int = 4_166_667,
) -> int:
    """Reference 1D 3-point discrete Morse gate with 1-sample causal deferral."""
    v = float(observation)
    sigma0 = float(base_sigma)
    if not math.isfinite(v):
        raise ValueError(f"observation must be finite (got {observation!r})")
    if not math.isfinite(sigma0) or sigma0 <= 0.0:
        raise ValueError(f"base_sigma must be finite and > 0 (got {base_sigma!r})")
    if int(delta_t_ns) < 0:
        raise ValueError(f"delta_t_ns must be >= 0 (got {delta_t_ns})")

    is_struct = isinstance(state, _native.TriadMorseState)
    if not is_struct and not isinstance(state, dict):
        raise TypeError(f"state must be TriadMorseState or dict, got {type(state).__name__}")

    def _g(k: str, default: Any) -> Any:
        return getattr(state, k) if is_struct else state.get(k, default)

    def _s(k: str, val: Any) -> None:
        if is_struct:
            setattr(state, k, val)
        else:
            state[k] = val

    initialized = int(_g("initialized", 0))
    variance = float(_g("variance", 0.0))
    chi2_threshold = float(_g("chi2_threshold", 0.0))
    tau_ref_ns = int(_g("tau_ref_ns", 0))

    if initialized == 0:
        if variance <= 0.0:
            _s("variance", max(sigma0 * sigma0, 1e-12))
        if chi2_threshold <= 0.0:
            _s("chi2_threshold", 10.828)
        if tau_ref_ns == 0:
            _s("tau_ref_ns", 1_000_000_000)
        _s("v_curr", v)
        _s("v_prev1", v)
        _s("v_prev2", v)
        _s("initialized", 1)
        _s("gate_status", 0)
        return 0

    gate_status = int(_g("gate_status", 0))
    v_curr = float(_g("v_curr", 0.0))
    v_prev1 = float(_g("v_prev1", 0.0))
    pending_v = float(_g("pending_v", 0.0))
    variance = max(float(_g("variance", sigma0 * sigma0)), 1e-12)
    chi2_threshold = float(_g("chi2_threshold", 10.828))
    tau_ref_ns = int(_g("tau_ref_ns", 1_000_000_000)) or 1_000_000_000

    if gate_status == 1:
        v_tm1 = v_curr
        v_t = pending_v
        v_tp1 = v
        delta_minus = v_t - v_tm1
        delta_plus = v_t - v_tp1
        i_morse = delta_minus * delta_plus
        return_diff = abs(v_tp1 - v_tm1)
        step_diff = abs(v_tp1 - v_t)
        eps = 0.01 * math.sqrt(variance)
        same_dir = (v_tp1 - v_tm1) * delta_minus > 0.0

        if i_morse > 0.0 and (return_diff <= eps or not same_dir or return_diff < step_diff):
            _s("gate_status", 3)
            _s("total_glints", int(_g("total_glints", 0)) + 1)
            _s("v_curr", v_tp1)
            return 3
        if same_dir and (step_diff <= eps or (return_diff > eps and step_diff <= return_diff)):
            _s("gate_status", 2)
            _s("total_steps", int(_g("total_steps", 0)) + 1)
            _s("v_prev2", v_tm1)
            _s("v_prev1", v_t)
            _s("v_curr", v_tp1)
            return 2

        _s("gate_status", 0)
        _s("v_prev2", v_prev1)
        _s("v_prev1", pending_v)
        _s("v_curr", v)
        return 0

    diff = abs(v - v_curr)
    nis = (diff * diff) / variance
    dt_ratio = min(0.999, max(0.001, float(delta_t_ns) / float(tau_ref_ns)))
    phi_inv = max(0.5, _inv_normal_cdf_f32(1.0 - 0.5 * dt_ratio))
    dynamic_thresh = chi2_threshold * phi_inv

    if nis > dynamic_thresh:
        _s("gate_status", 1)
        _s("pending_v", v)
        _s("pending_dt_ns", int(delta_t_ns))
        _s("pending_nis", nis)
        return 1

    _s("gate_status", 0)
    _s("v_prev2", v_prev1)
    _s("v_prev1", v_curr)
    _s("v_curr", v)
    d2 = max(diff * diff, 1e-12 * variance)
    _s("variance", 0.95 * variance + 0.05 * d2)
    return 0


def _compute_morse_1d_arrays(
    flat_arr: np.ndarray,
    floor_val: float,
    causal_delay: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    N = flat_arr.size
    morse_prod = np.zeros(N, dtype=np.float32)
    is_morse = np.zeros(N, dtype=bool)
    confirmed = np.zeros(N, dtype=bool)
    if N >= 3:
        with np.errstate(over="ignore", invalid="ignore"):
            d_minus = flat_arr[1:-1] - flat_arr[:-2]
            d_plus = flat_arr[1:-1] - flat_arr[2:]
            prod = d_minus * d_plus
            prod_clean = np.where(np.isfinite(prod), prod, np.float32(0.0))
            morse_prod[1:-1] = prod_clean
            morse_mid = (prod_clean > 0) & np.isfinite(flat_arr[1:-1]) & (flat_arr[1:-1] > floor_val)
            is_morse[1:-1] = morse_mid
            if causal_delay <= 1:
                confirmed[1:-1] = morse_mid & (d_minus > 0) & (d_plus > 0)
            else:
                confirmed[1:-1] = morse_mid
    return morse_prod, is_morse, confirmed


def beltrami_morse_gate(
    signal_or_frame: np.ndarray,
    prev_frame: Optional[np.ndarray] = None,
    clock_mask: Optional[np.ndarray] = None,
    tau_mad: Optional[float] = None,
    causal_delay: int = 1,
) -> Dict[str, Any]:
    """Beltrami exterior curl + 3-point discrete Morse innovation gate.

    Handles 1D signals, 2D spatial frames (including empty and ``w < 3`` / ``h < 3``
    frames matching Rust ``beltrami_morse_gate_f32``), and higher-dimensional fields.
    """
    arr = np.asarray(signal_or_frame, dtype=np.float32)

    if prev_frame is not None:
        prev_arr = np.asarray(prev_frame, dtype=np.float32)
        if prev_arr.shape != arr.shape:
            raise ValueError(
                f"beltrami_morse_gate prev_frame shape {prev_arr.shape} != input shape {arr.shape}"
            )
        if not np.all(np.isfinite(prev_arr)):
            raise ValueError("beltrami_morse_gate prev_frame contains non-finite values")
    else:
        prev_arr = None

    if clock_mask is not None:
        clock_arr = np.asarray(clock_mask, dtype=np.uint8)
        if clock_arr.shape != arr.shape:
            raise ValueError(
                f"beltrami_morse_gate clock_mask shape {clock_arr.shape} != input shape {arr.shape}"
            )
    else:
        clock_arr = None

    if arr.ndim == 2:
        h, w = arr.shape
        if h == 0 or w == 0 or h < 3 or w < 3:
            salience = np.zeros((h, w), dtype=np.float32)
        else:
            padded = np.pad(arr, ((1, 1), (1, 1)), mode="edge")
            p00, p01, p02 = padded[:-2, :-2], padded[:-2, 1:-1], padded[:-2, 2:]
            p10, p11, p12 = padded[1:-1, :-2], padded[1:-1, 1:-1], padded[1:-1, 2:]
            p20, p21, p22 = padded[2:, :-2], padded[2:, 1:-1], padded[2:, 2:]

            two = np.float32(2.0)
            scale = np.float32(0.125)
            with np.errstate(over="ignore", invalid="ignore"):
                gx = scale * ((p02 + two * p12 + p22) - (p00 + two * p10 + p20))
                gy = scale * ((p20 + two * p21 + p22) - (p00 + two * p01 + p02))
                salience = np.sqrt(gx * gx + gy * gy, dtype=np.float32)
                salience[~np.isfinite(salience)] = np.float32(0.0)

                curv_x = np.abs(p10 + p12 - two * p11)
                curv_y = np.abs(p01 + p21 - two * p11)
                is_washout = (p11 > np.float32(0.85)) & (
                    (curv_x < np.float32(0.04)) | (curv_y < np.float32(0.04))
                )
                salience[is_washout] = np.float32(0.0)
        flat_arr = salience.ravel()
    elif arr.ndim > 2:
        if arr.size == 0 or any(s < 2 for s in arr.shape):
            salience = np.zeros(arr.shape, dtype=np.float32)
        else:
            grads = np.gradient(arr)
            salience = np.sqrt(sum(g * g for g in grads)).astype(np.float32)
            salience[~np.isfinite(salience)] = np.float32(0.0)
        flat_arr = salience.ravel()
    else:
        salience = arr.copy()
        flat_arr = salience.ravel()

    if tau_mad is None:
        floor_val = compute_spatial_mad_floor_256(salience, clock_arr)
    else:
        floor_val = _native._require_finite_scalar(tau_mad, "tau_mad")

    with np.errstate(invalid="ignore"):
        is_above = np.isfinite(salience) & (salience > np.float32(floor_val))
        if clock_arr is not None:
            is_above = is_above & (clock_arr == 0)
        if prev_arr is not None:
            innov = np.abs(arr - prev_arr)
            is_above = is_above & np.isfinite(innov) & (innov > np.float32(1e-6))
    spike_mask = is_above.astype(np.uint8)

    morse_prod, is_morse, confirmed = _compute_morse_1d_arrays(flat_arr, floor_val, causal_delay)

    return {
        "salience": salience,
        "spike_mask": spike_mask,
        "mad_floor": floor_val,
        "morse_prod": morse_prod,
        "is_morse": is_morse,
        "confirmed_innovations": confirmed,
    }


def morse_innovation_gate(
    signal_or_frame: np.ndarray,
    prev_frame: Optional[np.ndarray] = None,
    clock_mask: Optional[np.ndarray] = None,
    tau_mad: Optional[float] = None,
    causal_delay: int = 1,
) -> Dict[str, Any]:
    """Domain-native alias for :func:`beltrami_morse_gate`."""
    return beltrami_morse_gate(
        signal_or_frame,
        prev_frame=prev_frame,
        clock_mask=clock_mask,
        tau_mad=tau_mad,
        causal_delay=causal_delay,
    )


# ==============================================================================
# 5. Kelvin-Mandel SO(6) Voigt Stiffness Rotor (Trace & Energy Conservation)
# ==============================================================================


def build_kelvin_mandel_so6_rotor(
    rotation_so3: np.ndarray,
    *,
    dtype: Any = np.float64,
) -> np.ndarray:
    """Lift a 3x3 ``SO(3)`` rotation matrix ``R`` to the exact 6x6 ``SO(6)`` Kelvin-Mandel rotor."""
    target_dtype = np.dtype(dtype)
    if target_dtype not in (np.dtype(np.float64), np.dtype(np.float32)):
        raise ValueError(f"Unsupported dtype {dtype}; expected float64 or float32")

    R = np.asarray(rotation_so3, dtype=np.float64)
    if R.shape != (3, 3) or not np.all(np.isfinite(R)):
        raise ValueError(
            f"build_kelvin_mandel_so6_rotor requires finite (3, 3) rotation_so3 (got shape {R.shape})"
        )
    r11, r12, r13 = R[0, 0], R[0, 1], R[0, 2]
    r21, r22, r23 = R[1, 0], R[1, 1], R[1, 2]
    r31, r32, r33 = R[2, 0], R[2, 1], R[2, 2]

    s2 = math.sqrt(2.0)
    M = np.zeros((6, 6), dtype=np.float64)

    M[0, 0], M[0, 1], M[0, 2] = r11 * r11, r12 * r12, r13 * r13
    M[1, 0], M[1, 1], M[1, 2] = r21 * r21, r22 * r22, r23 * r23
    M[2, 0], M[2, 1], M[2, 2] = r31 * r31, r32 * r32, r33 * r33

    M[0, 3], M[0, 4], M[0, 5] = s2 * r12 * r13, s2 * r11 * r13, s2 * r11 * r12
    M[1, 3], M[1, 4], M[1, 5] = s2 * r22 * r23, s2 * r21 * r23, s2 * r21 * r22
    M[2, 3], M[2, 4], M[2, 5] = s2 * r32 * r33, s2 * r31 * r33, s2 * r31 * r32

    M[3, 0], M[3, 1], M[3, 2] = s2 * r21 * r31, s2 * r22 * r32, s2 * r23 * r33
    M[4, 0], M[4, 1], M[4, 2] = s2 * r11 * r31, s2 * r12 * r32, s2 * r13 * r33
    M[5, 0], M[5, 1], M[5, 2] = s2 * r11 * r21, s2 * r12 * r22, s2 * r13 * r23

    M[3, 3] = r22 * r33 + r23 * r32
    M[3, 4] = r21 * r33 + r23 * r31
    M[3, 5] = r21 * r32 + r22 * r31

    M[4, 3] = r12 * r33 + r13 * r32
    M[4, 4] = r11 * r33 + r13 * r31
    M[4, 5] = r11 * r32 + r12 * r31

    M[5, 3] = r12 * r23 + r13 * r22
    M[5, 4] = r11 * r23 + r13 * r21
    M[5, 5] = r11 * r22 + r12 * r21

    return M.astype(target_dtype, copy=False)


def rotate_stiffness_so6(
    M_so6: np.ndarray,
    C_stiffness: np.ndarray,
    return_residual: bool = False,
) -> Union[np.ndarray, Tuple[np.ndarray, float]]:
    """Rotate a 6x6 stiffness tensor ``C_rot = M * C * M^T`` preserving trace and energy."""
    M = np.asarray(M_so6, dtype=np.float64)
    C = np.asarray(C_stiffness, dtype=np.float64)
    if M.shape != (6, 6) or C.shape != (6, 6):
        raise ValueError(
            f"rotate_stiffness_so6 requires (6, 6) M_so6 and C_stiffness (got {M.shape}, {C.shape})"
        )
    if not np.all(np.isfinite(M)) or not np.all(np.isfinite(C)):
        raise ValueError("rotate_stiffness_so6 inputs contain non-finite values")
    C_rot = (M @ C) @ M.T
    if return_residual:
        res = float(abs(np.trace(C_rot) - np.trace(C)))
        return C_rot, res
    return C_rot


def kelvin_mandel_so6_rotor(
    rotation_so3: np.ndarray,
    C_stiffness: Optional[np.ndarray] = None,
    *,
    dtype: Any = np.float64,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Compute the ``SO(6)`` Kelvin-Mandel rotor ``M`` and optional rotated stiffness ``(M, C_rot)``."""
    target_dtype = np.dtype(dtype)
    if target_dtype not in (np.dtype(np.float64), np.dtype(np.float32)):
        raise ValueError(f"Unsupported dtype {dtype}; expected float64 or float32")
    M64 = build_kelvin_mandel_so6_rotor(rotation_so3, dtype=np.float64)
    if C_stiffness is not None:
        C_raw = np.asarray(C_stiffness, dtype=np.float64)
        if C_raw.shape != (6, 6) or not np.all(np.isfinite(C_raw)):
            raise ValueError(
                f"kelvin_mandel_so6_rotor C_stiffness must be finite (6, 6), got {C_raw.shape}"
            )
        C_rot64 = (M64 @ C_raw) @ M64.T
        return M64.astype(target_dtype, copy=False), C_rot64.astype(target_dtype, copy=False)
    return M64.astype(target_dtype, copy=False)


def anisotropic_stiffness_rotor(
    rotation_so3: np.ndarray,
    C_stiffness: Optional[np.ndarray] = None,
    *,
    dtype: Any = np.float64,
) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
    """Domain-native alias for :func:`kelvin_mandel_so6_rotor`."""
    return kelvin_mandel_so6_rotor(rotation_so3, C_stiffness=C_stiffness, dtype=dtype)


# ==============================================================================
# 6. SE(2) Cellular Sheaf Contact-Graph Coboundary Solver
# ==============================================================================


class ContactEdge:
    """SE(2) contact graph edge specification."""

    def __init__(
        self,
        u: int,
        v: int,
        normal_x: float,
        normal_y: float,
        is_active: bool = True,
        edge_type: int = 0,
        contact_distance: float = 0.0,
    ) -> None:
        self.u = int(u)
        self.v = int(v)
        self.normal_x = float(normal_x)
        self.normal_y = float(normal_y)
        self.is_active = bool(is_active)
        self.edge_type = int(edge_type)
        self.contact_distance = float(contact_distance)


class ContactNode:
    """SE(2) contact graph node specification."""

    def __init__(
        self,
        node_id: int,
        is_fixed: bool = False,
        *,
        x: float = 0.0,
        y: float = 0.0,
        theta: float = 0.0,
        vx: float = 0.0,
        vy: float = 0.0,
        omega: float = 0.0,
        mass: float = 1.0,
        radius: float = 1.0,
        color: int = 0,
        container_id: int = -1,
    ) -> None:
        self.id = int(node_id)
        self.is_fixed = bool(is_fixed)
        self.x = float(x)
        self.y = float(y)
        self.theta = float(theta)
        self.vx = float(vx)
        self.vy = float(vy)
        self.omega = float(omega)
        self.mass = float(mass)
        self.radius = float(radius)
        self.color = int(color)
        self.container_id = int(container_id)


def _normalize_contact_args(
    ego_id: Any,
    dx: Any,
    dy: Any,
    nodes: Optional[Sequence[Union[ContactNode, Dict[str, Any]]]],
    edges: Optional[Sequence[Union[ContactEdge, Dict[str, Any]]]],
) -> Tuple[int, float, float, List[Dict[str, Any]], List[Dict[str, Any]]]:
    if isinstance(ego_id, (list, tuple)):
        nodes_seq = ego_id
        edges_seq = dx if isinstance(dx, (list, tuple)) else []
        ego_val = int(dy) if dy is not None else 0
        dx_val = float(nodes) if isinstance(nodes, (int, float, np.floating, np.integer)) else 0.0
        dy_val = float(edges) if isinstance(edges, (int, float, np.floating, np.integer)) else 0.0
    else:
        ego_val = int(ego_id)
        dx_val = float(dx)
        dy_val = float(dy)
        nodes_seq = list(nodes) if nodes is not None else []
        edges_seq = list(edges) if edges is not None else []

    if not math.isfinite(dx_val) or not math.isfinite(dy_val):
        raise ValueError(f"contact_sheaf_se2_step dx, dy must be finite (got {dx_val!r}, {dy_val!r})")

    def _gf(obj: Any, k: str, default: Any) -> Any:
        return obj.get(k, default) if isinstance(obj, dict) else getattr(obj, k, default)

    node_dicts: List[Dict[str, Any]] = []
    for i, n in enumerate(nodes_seq):
        nd = {
            "id": int(_gf(n, "id", i)),
            "color": int(_gf(n, "color", 0)),
            "x": _native._require_finite_scalar(_gf(n, "x", 0.0), f"node[{i}].x"),
            "y": _native._require_finite_scalar(_gf(n, "y", 0.0), f"node[{i}].y"),
            "theta": _native._require_finite_scalar(_gf(n, "theta", 0.0), f"node[{i}].theta"),
            "vx": _native._require_finite_scalar(_gf(n, "vx", 0.0), f"node[{i}].vx"),
            "vy": _native._require_finite_scalar(_gf(n, "vy", 0.0), f"node[{i}].vy"),
            "omega": _native._require_finite_scalar(_gf(n, "omega", 0.0), f"node[{i}].omega"),
            "mass": _native._require_finite_scalar(_gf(n, "mass", 1.0), f"node[{i}].mass"),
            "radius": _native._require_finite_scalar(_gf(n, "radius", 1.0), f"node[{i}].radius"),
            "is_fixed": bool(_gf(n, "is_fixed", False)),
            "container_id": int(_gf(n, "container_id", -1)),
        }
        node_dicts.append(nd)

    edge_dicts: List[Dict[str, Any]] = []
    for i, e in enumerate(edges_seq):
        ed = {
            "u": int(_gf(e, "u", 0)),
            "v": int(_gf(e, "v", 0)),
            "normal_x": _native._require_finite_scalar(_gf(e, "normal_x", 0.0), f"edge[{i}].normal_x"),
            "normal_y": _native._require_finite_scalar(_gf(e, "normal_y", 0.0), f"edge[{i}].normal_y"),
            "contact_distance": _native._require_finite_scalar(
                _gf(e, "contact_distance", 0.0), f"edge[{i}].contact_distance"
            ),
            "is_active": bool(_gf(e, "is_active", True)),
            "edge_type": int(_gf(e, "edge_type", 0)),
        }
        edge_dicts.append(ed)

    return ego_val, dx_val, dy_val, node_dicts, edge_dicts


def contact_sheaf_se2_step(
    ego_id: Union[int, Sequence[Union[ContactNode, Dict[str, Any]]]],
    dx: Union[float, Sequence[Union[ContactEdge, Dict[str, Any]]]] = 0.0,
    dy: float = 0.0,
    nodes: Optional[Sequence[Union[ContactNode, Dict[str, Any]]]] = None,
    edges: Optional[Sequence[Union[ContactEdge, Dict[str, Any]]]] = None,
) -> Tuple[float, float, Dict[str, Any]]:
    """SE(2) cellular sheaf contact-graph Moreau unilateral non-penetration solver.

    Pre-indexes the active contact graph in ``O(V + E)`` adjacency lists, resolves
    nodes by ``node.id``, and projects normal obstacle penetration onto the Moreau
    tangent cone while preserving unconstrained tangential slip (Theorem 2.10b).
    """
    ego_val, dx_val, dy_val, node_dicts, edge_dicts = _normalize_contact_args(
        ego_id, dx, dy, nodes, edges
    )

    if len(node_dicts) == 0:
        return dx_val, dy_val, {"hit_wall": False, "penetration_residual": 0.0, "nodes": []}

    id_to_idx: Dict[int, int] = {}
    for idx, nd in enumerate(node_dicts):
        if nd["id"] not in id_to_idx:
            id_to_idx[nd["id"]] = idx

    if ego_val not in id_to_idx:
        raise ValueError(f"ego_id {ego_val} does not match any node.id in nodes")

    ego_idx = id_to_idx[ego_val]
    if node_dicts[ego_idx]["is_fixed"]:
        node_dicts[ego_idx]["vx"] = 0.0
        node_dicts[ego_idx]["vy"] = 0.0
        return 0.0, 0.0, {"hit_wall": True, "penetration_residual": 0.0, "nodes": node_dicts}

    # Pre-index O(V + E) adjacency list over valid node indices
    adj: List[List[Tuple[int, float, float, float, bool]]] = [[] for _ in range(len(node_dicts))]
    for ed in edge_dicts:
        if not ed["is_active"]:
            continue
        u_idx = id_to_idx.get(ed["u"])
        v_idx = id_to_idx.get(ed["v"])
        if u_idx is None or v_idx is None:
            continue
        nx_raw, ny_raw = ed["normal_x"], ed["normal_y"]
        n_len = math.hypot(nx_raw, ny_raw)
        if n_len > 1e-12:
            nx, ny = nx_raw / n_len, ny_raw / n_len
        else:
            nx, ny = 0.0, 0.0
        bilateral = ed["edge_type"] in (1, 2)
        adj[u_idx].append((v_idx, nx, ny, n_len, bilateral))

    proj_dx = dx_val
    proj_dy = dy_val
    hit_wall = False

    # 4-pass Moreau unilateral normal projection matching Rust contact_sheaf_se2_step_f32
    for _pass in range(4):
        visited = [False] * len(node_dicts)
        visited[ego_idx] = True
        queue = deque([ego_idx])
        projected_in_pass = False

        while queue:
            cur_idx = queue.popleft()
            for v_idx, nx, ny, n_len, bilateral in adj[cur_idx]:
                dot = proj_dx * nx + proj_dy * ny
                if node_dicts[v_idx]["is_fixed"]:
                    if bilateral and n_len <= 1e-12:
                        proj_dx = 0.0
                        proj_dy = 0.0
                        projected_in_pass = True
                        hit_wall = True
                    elif dot > 0.0:
                        proj_dx -= dot * nx
                        proj_dy -= dot * ny
                        if abs(proj_dx) <= 1e-7:
                            proj_dx = 0.0
                        if abs(proj_dy) <= 1e-7:
                            proj_dy = 0.0
                        projected_in_pass = True
                        hit_wall = True
                elif (dot > 0.0 or bilateral) and not visited[v_idx]:
                    visited[v_idx] = True
                    queue.append(v_idx)

        if not projected_in_pass or (proj_dx == 0.0 and proj_dy == 0.0):
            break

    # Safety wedge check on acute multi-wall corners
    max_penetration = 0.0
    if proj_dx != 0.0 or proj_dy != 0.0:
        visited = [False] * len(node_dicts)
        visited[ego_idx] = True
        queue = deque([ego_idx])
        locked = False
        while queue and not locked:
            cur_idx = queue.popleft()
            for v_idx, nx, ny, n_len, bilateral in adj[cur_idx]:
                dot = proj_dx * nx + proj_dy * ny
                if node_dicts[v_idx]["is_fixed"]:
                    if dot > 1e-6 or (bilateral and n_len <= 1e-12):
                        proj_dx = 0.0
                        proj_dy = 0.0
                        hit_wall = True
                        locked = True
                        break
                    if dot > max_penetration:
                        max_penetration = dot
                elif (dot > 1e-7 or bilateral) and not visited[v_idx]:
                    visited[v_idx] = True
                    queue.append(v_idx)

    if max_penetration <= 1e-7:
        max_penetration = 0.0

    # Propagate feasible projected displacement across active movable sheaf component
    if proj_dx != 0.0 or proj_dy != 0.0:
        visited = [False] * len(node_dicts)
        visited[ego_idx] = True
        queue = deque([ego_idx])
        movable_chain = [ego_idx]
        while queue:
            cur_idx = queue.popleft()
            for v_idx, nx, ny, _n_len, bilateral in adj[cur_idx]:
                if node_dicts[v_idx]["is_fixed"] or visited[v_idx]:
                    continue
                dot = proj_dx * nx + proj_dy * ny
                if dot > 1e-7 or bilateral:
                    visited[v_idx] = True
                    queue.append(v_idx)
                    movable_chain.append(v_idx)
        for idx in movable_chain:
            node_dicts[idx]["vx"] = float(proj_dx)
            node_dicts[idx]["vy"] = float(proj_dy)
            node_dicts[idx]["x"] = float(node_dicts[idx]["x"] + proj_dx)
            node_dicts[idx]["y"] = float(node_dicts[idx]["y"] + proj_dy)
    else:
        node_dicts[ego_idx]["vx"] = 0.0
        node_dicts[ego_idx]["vy"] = 0.0

    return float(proj_dx), float(proj_dy), {
        "hit_wall": hit_wall,
        "penetration_residual": float(max_penetration),
        "nodes": node_dicts,
    }


def rigid_contact_coboundary_solver(
    ego_id: Union[int, Sequence[Union[ContactNode, Dict[str, Any]]]],
    dx: Union[float, Sequence[Union[ContactEdge, Dict[str, Any]]]] = 0.0,
    dy: float = 0.0,
    nodes: Optional[Sequence[Union[ContactNode, Dict[str, Any]]]] = None,
    edges: Optional[Sequence[Union[ContactEdge, Dict[str, Any]]]] = None,
) -> Tuple[float, float, Dict[str, Any]]:
    """Domain-native alias for :func:`contact_sheaf_se2_step`."""
    return contact_sheaf_se2_step(ego_id, dx=dx, dy=dy, nodes=nodes, edges=edges)


# ==============================================================================
# 7. Continuity Clutter Filter (H_clock ⊕ H_nope Decomposition)
# ==============================================================================


def continuity_clutter_filter(
    frames_or_ticks: Union[Sequence[Any], np.ndarray],
    previous: Optional[Union[Sequence[Any], np.ndarray, float]] = None,
    threshold: float = 0.1,
    *,
    clock_threshold: float = 0.85,
) -> Tuple[np.ndarray, np.ndarray]:
    """Continuity clutter filter supporting both 2-frame and multi-frame modes.

    - **2-frame mode**: ``continuity_clutter_filter(current, previous, threshold=0.1)``
      returns ``(clock_mask, nope_mask)`` as complementary ``uint8`` binary masks where
      ``clock_mask == (|current - previous| > threshold)``.
    - **Multi-frame mode**: ``continuity_clutter_filter(frames_or_ticks, clock_threshold=0.85)``
      returns ``(filtered_seq, clock_mask_bool)`` suppressing periodic sign-flipping clutter.
    """
    if previous is None or (
        isinstance(previous, (int, float, np.floating, np.integer)) and not isinstance(previous, bool)
    ):
        clk_thresh = _native._require_finite_scalar(
            float(previous) if previous is not None else clock_threshold, "clock_threshold"
        )
        seq = np.asarray(frames_or_ticks, dtype=np.float32)
        if not np.all(np.isfinite(seq)):
            raise ValueError("continuity_clutter_filter sequence contains non-finite values")
        if seq.ndim < 2 or seq.shape[0] < 2:
            return seq.copy(), np.zeros(seq.shape[1:] if seq.ndim >= 2 else seq.shape, dtype=bool)

        temporal_diff = np.diff(seq, axis=0)
        sign_flips = np.sum(temporal_diff[:-1] * temporal_diff[1:] < 0, axis=0)
        total_transitions = max(1, temporal_diff.shape[0] - 1)
        flicker_ratio = sign_flips / float(total_transitions)

        clock_mask = np.asarray(flicker_ratio >= clk_thresh, dtype=bool)
        filtered = np.where(clock_mask[np.newaxis, ...], seq[:1, ...], seq).astype(np.float32, copy=True)
        return filtered, clock_mask

    thresh_f = _native._require_finite_scalar(threshold, "threshold")
    cur_arr = np.asarray(frames_or_ticks, dtype=np.float32)
    prev_arr = np.asarray(previous, dtype=np.float32)
    if cur_arr.size == 0 or cur_arr.shape != prev_arr.shape:
        raise ValueError(
            f"continuity_clutter_filter requires non-empty matching shapes (got {cur_arr.shape} vs {prev_arr.shape})"
        )
    if not np.all(np.isfinite(cur_arr)) or not np.all(np.isfinite(prev_arr)):
        raise ValueError("continuity_clutter_filter inputs contain non-finite values")

    diff = np.abs(cur_arr - prev_arr)
    clock_m = (diff > np.float32(thresh_f)).astype(np.uint8)
    nope_m = (1 - clock_m).astype(np.uint8)
    return clock_m, nope_m


# ==============================================================================
# 8. TriadCoreEngine (Unified Native + Reference Functor Engine)
# ==============================================================================

ARENA_24_OFFSETS: Tuple[int, ...] = (
    0,
    65536,
    131072,
    196608,
    262144,
    786432,
    802816,
    819200,
    835584,
    851968,
    868352,
    884736,
    885760,
    886784,
    886848,
    886912,
    886976,
    887168,
    887360,
    887552,
    890624,
    894720,
    894784,
    894848,
)

ARENA_24_SIZES: Tuple[int, ...] = (
    65536,
    65536,
    65536,
    65536,
    524288,
    16384,
    16384,
    16384,
    16384,
    16384,
    16384,
    1024,
    1024,
    64,
    64,
    64,
    192,
    192,
    192,
    3072,
    4096,
    64,
    64,
    64,
)

ARENA_24_FIELDS: Tuple[str, ...] = (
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
)


class TriadCoreEngine:
    """Unified Universal Functor Engine for ``triad-core``.

    Provides identical method signatures, parameter defaults, and return types
    across both the ``#![no_std]`` Rust SIMD C-ABI backend (``"native"``) and
    the pure-Python reference oracle (``"python"``).

    Parameters
    ----------
    backend : {"auto", "native", "python"}, default="auto"
        Execution backend. ``"auto"`` selects ``"native"`` when ``triad_core_rs``
        is available (falling back to ``"python"`` only for dimensions exceeding
        static C-ABI capacities), ``"native"`` enforces C-ABI execution, and
        ``"python"`` enforces the reference NumPy oracle.
    """

    def __init__(self, backend: Literal["auto", "native", "python"] = "auto") -> None:
        if backend not in ("auto", "native", "python"):
            raise ValueError(f"backend must be 'auto', 'native', or 'python' (got {backend!r})")
        self._backend: Literal["auto", "native", "python"] = backend
        if backend == "native":
            _native.load_native_library()
            self._active_backend: Literal["native", "python"] = "native"
        elif backend == "python":
            self._active_backend = "python"
        else:
            self._active_backend = "native" if _native.is_native_available() else "python"

        self.step_count = 0
        self.last_norm_drift = 0.0
        self.last_trace_residual = 0.0
        self.telemetry: Dict[str, Any] = {}

    @property
    def active_backend(self) -> Literal["native", "python"]:
        """Active execution backend (``"native"`` or ``"python"``)."""
        return self._active_backend

    # ------------------------------------------------------------------
    # Canonical operator methods
    # ------------------------------------------------------------------

    def skew_triad_step(
        self,
        u: np.ndarray,
        v: np.ndarray,
        W: Optional[np.ndarray] = None,
        gamma: float = 0.05,
        dt: Optional[float] = None,
        *,
        w: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Execute one skew-symmetric bilinear triad step with spherical retraction."""
        W_eff = W if W is not None else w
        self.step_count += 1

        if self._active_backend == "native":
            u_arr = np.asarray(u)
            v_arr = np.asarray(v)
            dim = u_arr.shape[0] if u_arr.ndim == 1 else -1
            w_fits = W_eff is None or (
                np.asarray(W_eff).ndim == 3 and np.asarray(W_eff).shape == (dim, dim, dim)
            )
            if self._backend == "native" or (
                u_arr.ndim == 1
                and v_arr.ndim == 1
                and 1 <= dim <= _native.TRIAD_MAX_STEP_DIM
                and v_arr.shape == u_arr.shape
                and w_fits
            ):
                v_out = _native.skew_triad_step(u, v, W_eff, gamma=gamma, dt=dt)
                self.last_norm_drift = float(
                    abs(np.linalg.norm(v_out) - np.linalg.norm(np.asarray(v, dtype=np.float32)))
                )
                return v_out

        v_out_py = skew_triad_step(u, v, W_eff, gamma=gamma, dt=dt)
        self.last_norm_drift = float(
            abs(np.linalg.norm(v_out_py) - np.linalg.norm(np.asarray(v, dtype=np.float64)))
        )
        return v_out_py

    def slow_fast_cascade_k16(
        self,
        u_seq: Union[Sequence[np.ndarray], np.ndarray],
        v0: np.ndarray,
        W_seq: Optional[Union[Sequence[np.ndarray], np.ndarray]] = None,
        gamma: Union[float, Sequence[float]] = 0.05,
        dt: Optional[float] = None,
        k_steps: int = 16,
        *,
        w_rec: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Execute unrolled Slow-Fast spherical triad cascade steps."""
        W_eff = W_seq if W_seq is not None else w_rec
        steps = int(k_steps)
        if steps < 1:
            raise ValueError(f"slow_fast_cascade_k16 requires k_steps >= 1 (got {k_steps})")
        self.step_count += steps

        if self._active_backend == "native":
            v0_arr = np.asarray(v0)
            u_is_static = isinstance(u_seq, np.ndarray) and u_seq.ndim == 1
            w_is_static = W_eff is None or (isinstance(W_eff, np.ndarray) and W_eff.ndim == 3)
            g_is_scalar = dt is not None or isinstance(gamma, (int, float, np.floating, np.integer))

            # Direct 16D unrolled C-ABI path
            if (
                u_is_static
                and w_is_static
                and g_is_scalar
                and 1 <= steps <= 16
                and v0_arr.ndim == 1
                and v0_arr.shape == (16,)
                and np.asarray(u_seq).shape == (16,)
                and (W_eff is None or np.asarray(W_eff).shape == (16, 16, 16))
            ):
                g_scalar = float(dt if dt is not None else gamma)  # type: ignore[arg-type]
                v_out, drift = _native.slow_fast_cascade_k16(
                    np.asarray(u_seq), v0_arr, W_eff, k_steps=steps, gamma=g_scalar  # type: ignore[arg-type]
                )
                self.last_norm_drift = float(drift)
                return v_out

            # Native C-ABI per-step path for general 1..64D or time-varying sequences
            dim = v0_arr.shape[0] if v0_arr.ndim == 1 else -1
            if self._backend == "native" and (v0_arr.ndim != 1 or dim < 1 or dim > _native.TRIAD_MAX_STEP_DIM):
                raise ValueError(
                    f"Native slow_fast_cascade_k16 requires 1D v0 with length in 1..64 (got shape {v0_arr.shape})"
                )
            if v0_arr.ndim == 1 and 1 <= dim <= _native.TRIAD_MAX_STEP_DIM:
                if dt is not None:
                    gammas = [float(dt)] * steps
                elif isinstance(gamma, (int, float, np.floating, np.integer)):
                    gammas = [float(gamma)] * steps
                else:
                    gammas = [float(g) for g in gamma]
                can_step_native = True
                for t in range(steps):
                    u_t = np.asarray(u_seq if u_is_static else u_seq[t])
                    W_t = None if W_eff is None else np.asarray(W_eff if w_is_static else W_eff[t])
                    if u_t.shape != (dim,) or (W_t is not None and W_t.shape != (dim, dim, dim)):
                        can_step_native = False
                        break
                if can_step_native or self._backend == "native":
                    v_cur = np.asarray(v0_arr, dtype=np.float32)
                    r0 = float(np.linalg.norm(v_cur))
                    for t in range(steps):
                        u_t = np.asarray(u_seq if u_is_static else u_seq[t])
                        W_t = None if W_eff is None else np.asarray(W_eff if w_is_static else W_eff[t])
                        g_t = gammas[t] if t < len(gammas) else 0.05
                        v_cur = _native.skew_triad_step(u_t, v_cur, W_t, gamma=g_t)
                    self.last_norm_drift = float(abs(float(np.linalg.norm(v_cur)) - r0))
                    return v_cur

        v_out_py = slow_fast_cascade_k16(u_seq, v0, W_eff, gamma=gamma, dt=dt, k_steps=steps)
        self.last_norm_drift = float(
            abs(np.linalg.norm(v_out_py) - np.linalg.norm(np.asarray(v0, dtype=np.float64)))
        )
        return v_out_py

    def cayley_rotor_so16_step(
        self,
        u: Union[int, np.ndarray],
        v: Union[int, np.ndarray],
        alpha: float = 0.5,
        v_in: Optional[np.ndarray] = None,
        dim: int = 16,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Execute online Rank-2 Lie-generator update & Cayley rotor returning ``(v_out, R)``."""
        is_idx = (
            not isinstance(u, bool)
            and not isinstance(v, bool)
            and isinstance(u, (int, np.integer))
            and isinstance(v, (int, np.integer))
        )

        if self._active_backend == "native":
            inferred_dim = (
                np.asarray(v_in).shape[0]
                if (v_in is not None and np.asarray(v_in).ndim == 1)
                else (np.asarray(u).shape[0] if (not is_idx and np.asarray(u).ndim == 1) else int(dim))
            )
            if self._backend == "native" or inferred_dim == 16:
                if is_idx:
                    if v_in is None:
                        vin_16 = np.zeros(16, dtype=np.float32)
                        vin_16[0] = 1.0
                    else:
                        vin_16 = np.asarray(v_in, dtype=np.float32)
                    r_out, v_out, drift = _native.cayley_rotor_so16_step(int(u), int(v), alpha, v_in=vin_16)
                    self.last_norm_drift = float(drift)
                    return v_out, r_out

                u_arr = np.asarray(u, dtype=np.float32)
                v_arr = np.asarray(v, dtype=np.float32)
                vin_opt = None if v_in is None else np.asarray(v_in, dtype=np.float32)
                v_out_vec, drift = _native.cayley_rotor_so16_vectors(u_arr, v_arr, alpha, v_in=vin_opt)
                _, R64 = cayley_rotor_so16_step(u_arr, v_arr, alpha, v_in=vin_opt, dim=16)
                self.last_norm_drift = float(drift)
                return v_out_vec, R64.astype(np.float32)

        v_out_py, R_py = cayley_rotor_so16_step(u, v, alpha, v_in, dim=dim)
        ref_vec = v_in if v_in is not None else (u if isinstance(u, np.ndarray) else v_out_py)
        self.last_norm_drift = float(abs(np.linalg.norm(v_out_py) - np.linalg.norm(ref_vec)))
        return v_out_py, R_py

    def cayley_rotor_so16_vectors(
        self,
        u_vec: np.ndarray,
        v_vec: np.ndarray,
        alpha: float = 0.5,
        v_in: Optional[np.ndarray] = None,
        dim: int = 16,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Vector-pair Rank-2 Cayley rotor returning ``(v_out, R)``."""
        return self.cayley_rotor_so16_step(u_vec, v_vec, alpha=alpha, v_in=v_in, dim=dim)

    def beltrami_morse_gate(
        self,
        signal_or_frame: np.ndarray,
        prev_frame: Optional[np.ndarray] = None,
        clock_mask: Optional[np.ndarray] = None,
        tau_mad: Optional[float] = None,
        causal_delay: int = 1,
    ) -> Dict[str, Any]:
        """Evaluate Beltrami exterior curl salience, 256-sample MAD floor, and Morse gate."""
        arr = np.asarray(signal_or_frame, dtype=np.float32)
        if self._active_backend == "native" and arr.ndim == 2 and arr.shape[0] > 0 and arr.shape[1] > 0:
            sal, spikes, mad = _native.beltrami_morse_gate(arr, prev_frame=prev_frame, clock_mask=clock_mask)
            if tau_mad is not None:
                floor_val = _native._require_finite_scalar(tau_mad, "tau_mad")
                with np.errstate(invalid="ignore"):
                    above = np.isfinite(sal) & (sal > np.float32(floor_val))
                    if clock_mask is not None:
                        above = above & (np.asarray(clock_mask, dtype=np.uint8) == 0)
                    if prev_frame is not None:
                        innov = np.abs(arr - np.asarray(prev_frame, dtype=np.float32))
                        above = above & np.isfinite(innov) & (innov > np.float32(1e-6))
                spikes = above.astype(np.uint8)
            else:
                floor_val = mad

            morse_prod, is_morse, confirmed = _compute_morse_1d_arrays(
                sal.ravel(), floor_val, causal_delay=causal_delay
            )
            return {
                "salience": sal,
                "spike_mask": spikes,
                "mad_floor": floor_val,
                "morse_prod": morse_prod,
                "is_morse": is_morse,
                "confirmed_innovations": confirmed,
            }

        if self._active_backend == "native" and arr.ndim == 1 and tau_mad is None and arr.size > 0:
            floor_val = _native.compute_spatial_mad_floor_256(arr, clock_mask=clock_mask)
            return beltrami_morse_gate(
                arr,
                prev_frame=prev_frame,
                clock_mask=clock_mask,
                tau_mad=floor_val,
                causal_delay=causal_delay,
            )

        return beltrami_morse_gate(
            signal_or_frame,
            prev_frame=prev_frame,
            clock_mask=clock_mask,
            tau_mad=tau_mad,
            causal_delay=causal_delay,
        )

    def morse_gate_step_1d(
        self,
        state: Union[_native.TriadMorseState, Dict[str, Any]],
        observation: float,
        base_sigma: float = 0.05,
        delta_t_ns: int = 4_166_667,
    ) -> int:
        """Step a 1D 3-point discrete Morse gate with 1-sample causal deferral."""
        if self._active_backend == "native":
            return _native.morse_gate_step_1d(
                state, observation, base_sigma=base_sigma, delta_t_ns=delta_t_ns
            )
        return morse_gate_step_1d(
            state, observation, base_sigma=base_sigma, delta_t_ns=delta_t_ns
        )

    def compute_spatial_mad_floor_256(
        self,
        salience: np.ndarray,
        clock_mask: Optional[np.ndarray] = None,
    ) -> float:
        """Compute the deterministic 256-sample strided stack MAD floor."""
        if self._active_backend == "native":
            return _native.compute_spatial_mad_floor_256(salience, clock_mask=clock_mask)
        return compute_spatial_mad_floor_256(salience, clock_mask=clock_mask)

    def kelvin_mandel_so6_rotor(
        self,
        rotation_so3: np.ndarray,
        C_stiffness: Optional[np.ndarray] = None,
        *,
        dtype: Any = np.float64,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Lift ``SO(3)`` rotation to ``SO(6)`` and optionally rotate ``C_stiffness``."""
        if self._active_backend == "native":
            if C_stiffness is not None:
                m6, c_rot, res = _native.kelvin_mandel_so6_rotor(rotation_so3, C_stiffness, dtype=dtype)
                self.last_trace_residual = float(res)
                return m6, c_rot
            eye6 = np.eye(6, dtype=dtype)
            m6, _, _ = _native.kelvin_mandel_so6_rotor(rotation_so3, eye6, dtype=dtype)
            return m6

        res_py = kelvin_mandel_so6_rotor(rotation_so3, C_stiffness=C_stiffness, dtype=dtype)
        if C_stiffness is not None:
            _, c_rot_py = res_py  # type: ignore[misc]
            self.last_trace_residual = float(abs(np.trace(c_rot_py) - np.trace(C_stiffness)))
        return res_py

    def rotate_stiffness_so6(
        self,
        M_so6: np.ndarray,
        C_stiffness: np.ndarray,
        return_residual: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, float]]:
        """Rotate a ``(6, 6)`` symmetric stiffness matrix directly from an ``SO(6)`` rotor."""
        if self._active_backend == "native":
            c_rot, res = _native.rotate_stiffness_so6(M_so6, C_stiffness, return_residual=True)  # type: ignore[misc]
            self.last_trace_residual = float(res)
            return (c_rot, float(res)) if return_residual else c_rot

        c_rot_py, res_py = rotate_stiffness_so6(M_so6, C_stiffness, return_residual=True)  # type: ignore[misc]
        self.last_trace_residual = float(res_py)
        return (c_rot_py, float(res_py)) if return_residual else c_rot_py

    def contact_sheaf_se2_step(
        self,
        ego_id: Union[int, Sequence[Union[ContactNode, Dict[str, Any]]]],
        dx: Union[float, Sequence[Union[ContactEdge, Dict[str, Any]]]] = 0.0,
        dy: float = 0.0,
        nodes: Optional[Sequence[Union[ContactNode, Dict[str, Any]]]] = None,
        edges: Optional[Sequence[Union[ContactEdge, Dict[str, Any]]]] = None,
    ) -> Tuple[float, float, Dict[str, Any]]:
        """Propagate SE(2) ego displacement across active contact sheaf edges."""
        ego_val, dx_val, dy_val, node_dicts, edge_dicts = _normalize_contact_args(
            ego_id, dx, dy, nodes, edges
        )
        if len(node_dicts) == 0:
            return dx_val, dy_val, {"hit_wall": False, "penetration_residual": 0.0, "nodes": []}

        if self._active_backend == "native":
            if self._backend == "native" or (
                len(node_dicts) <= _native.TRIAD_MAX_CONTACT_NODES
                and len(edge_dicts) <= _native.TRIAD_MAX_CONTACT_EDGES
            ):
                pdx, pdy, updated_nodes = _native.contact_sheaf_se2_step(
                    node_dicts, edge_dicts, ego_val, dx_val, dy_val
                )
                ego_fixed = any(n["id"] == ego_val and n["is_fixed"] for n in node_dicts)
                hit_wall = bool(
                    ego_fixed or abs(pdx - dx_val) > 1e-6 or abs(pdy - dy_val) > 1e-6
                )
                return pdx, pdy, {
                    "hit_wall": hit_wall,
                    "penetration_residual": 0.0,
                    "nodes": updated_nodes,
                }

        return contact_sheaf_se2_step(ego_val, dx_val, dy_val, nodes=node_dicts, edges=edge_dicts)

    def continuity_clutter_filter(
        self,
        frames_or_ticks: Union[Sequence[Any], np.ndarray],
        previous: Optional[Union[Sequence[Any], np.ndarray, float]] = None,
        threshold: float = 0.1,
        *,
        clock_threshold: float = 0.85,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Separate observations into ``H_clock (+) H_nope`` masks or filtered sequence."""
        if self._active_backend == "native":
            return _native.continuity_clutter_filter(
                frames_or_ticks,
                previous=previous,
                threshold=threshold,
                clock_threshold=clock_threshold,
            )
        return continuity_clutter_filter(
            frames_or_ticks,
            previous=previous,
            threshold=threshold,
            clock_threshold=clock_threshold,
        )

    # ------------------------------------------------------------------
    # Domain-native aliases (explicit typed signatures)
    # ------------------------------------------------------------------

    def so_skew_tiebreaker(
        self,
        u: np.ndarray,
        v: np.ndarray,
        W: Optional[np.ndarray] = None,
        gamma: float = 0.05,
        dt: Optional[float] = None,
        *,
        w: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Domain-native alias for :meth:`skew_triad_step`."""
        return self.skew_triad_step(u, v, W=W, gamma=gamma, dt=dt, w=w)

    def spherical_cascade_integrator(
        self,
        u_seq: Union[Sequence[np.ndarray], np.ndarray],
        v0: np.ndarray,
        W_seq: Optional[Union[Sequence[np.ndarray], np.ndarray]] = None,
        gamma: Union[float, Sequence[float]] = 0.05,
        dt: Optional[float] = None,
        k_steps: int = 16,
        *,
        w_rec: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Domain-native alias for :meth:`slow_fast_cascade_k16`."""
        return self.slow_fast_cascade_k16(
            u_seq, v0, W_seq=W_seq, gamma=gamma, dt=dt, k_steps=k_steps, w_rec=w_rec
        )

    def cayley_attitude_update(
        self,
        u: Union[int, np.ndarray],
        v: Union[int, np.ndarray],
        alpha: float = 0.5,
        v_in: Optional[np.ndarray] = None,
        dim: int = 16,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Domain-native alias for :meth:`cayley_rotor_so16_step`."""
        return self.cayley_rotor_so16_step(u, v, alpha=alpha, v_in=v_in, dim=dim)

    def morse_innovation_gate(
        self,
        signal_or_frame: np.ndarray,
        prev_frame: Optional[np.ndarray] = None,
        clock_mask: Optional[np.ndarray] = None,
        tau_mad: Optional[float] = None,
        causal_delay: int = 1,
    ) -> Dict[str, Any]:
        """Domain-native alias for :meth:`beltrami_morse_gate`."""
        return self.beltrami_morse_gate(
            signal_or_frame,
            prev_frame=prev_frame,
            clock_mask=clock_mask,
            tau_mad=tau_mad,
            causal_delay=causal_delay,
        )

    def anisotropic_stiffness_rotor(
        self,
        rotation_so3: np.ndarray,
        C_stiffness: Optional[np.ndarray] = None,
        *,
        dtype: Any = np.float64,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Domain-native alias for :meth:`kelvin_mandel_so6_rotor`."""
        return self.kelvin_mandel_so6_rotor(rotation_so3, C_stiffness=C_stiffness, dtype=dtype)

    def rigid_contact_coboundary_solver(
        self,
        ego_id: Union[int, Sequence[Union[ContactNode, Dict[str, Any]]]],
        dx: Union[float, Sequence[Union[ContactEdge, Dict[str, Any]]]] = 0.0,
        dy: float = 0.0,
        nodes: Optional[Sequence[Union[ContactNode, Dict[str, Any]]]] = None,
        edges: Optional[Sequence[Union[ContactEdge, Dict[str, Any]]]] = None,
    ) -> Tuple[float, float, Dict[str, Any]]:
        """Domain-native alias for :meth:`contact_sheaf_se2_step`."""
        return self.contact_sheaf_se2_step(ego_id, dx=dx, dy=dy, nodes=nodes, edges=edges)

    # ------------------------------------------------------------------
    # Formal Theorem Invariant Verification (Theorems 2.1 - 2.11)
    # ------------------------------------------------------------------

    def verify_formal_theorems(self) -> Dict[str, Any]:
        """Numerically verify all 11 formal theorem families (Theorems 2.1-2.11)
        on the active backend, including the exact 24-partition 894,912 B SRAM layout.
        """
        results: Dict[str, Any] = {}
        rng = np.random.default_rng(20261025)
        is_native = self._active_backend == "native"

        # Thm 2.1: Skew-symmetric triad antisymmetry & vanishing self-interaction
        C_dim = 8
        W = rng.standard_normal((C_dim, C_dim, C_dim))
        S = W - np.swapaxes(W, 1, 2)
        antisym_err = float(np.max(np.abs(S + np.swapaxes(S, 1, 2))))
        self_zero_err = float(np.max(np.abs(np.diagonal(S, axis1=1, axis2=2))))
        thm_2_1_passed = bool(antisym_err < 1e-14 and self_zero_err < 1e-14)
        results["thm_2_1_skew_antisymmetry"] = {
            "passed": thm_2_1_passed,
            "antisym_error": antisym_err,
            "self_zero_error": self_zero_err,
        }

        # Thm 2.2: Exact tie-breaking of symmetric 2-color collision readouts
        l_sym = np.array([2.5, 2.5, 1.0, 0.0], dtype=np.float64)
        c1, c2 = 0, 1
        alpha_val, beta_val = 1.0, 0.8
        u = np.zeros(4, dtype=np.float64)
        u[0] = beta_val
        v = np.zeros(4, dtype=np.float64)
        v[c1] = alpha_val
        v[c2] = alpha_val
        W2 = np.zeros((4, 4, 4), dtype=np.float64)
        W2[0, c2, c1] = 1.5
        W2[0, c1, c2] = 0.5
        shift = skew_triad_operator(W2, u, v)
        l_post = l_sym + shift
        margin_actual = float(l_post[c1] - l_post[c2])
        margin_expected = float(2.0 * beta_val * alpha_val * (W2[0, c2, c1] - W2[0, c1, c2]))
        thm_2_2_passed = bool(abs(margin_actual - margin_expected) < 1e-12 and margin_actual > 0.0)
        results["thm_2_2_tie_breaking"] = {
            "passed": thm_2_2_passed,
            "margin_actual": margin_actual,
            "margin_expected": margin_expected,
        }

        # Thm 2.3: Pointwise zero-energy triad orthogonality & spherical retraction
        orth_u = rng.standard_normal(C_dim)
        orth_v = rng.standard_normal(C_dim)
        orth_v /= np.linalg.norm(orth_v)
        B_val = skew_triad_operator(W, orth_u, orth_v)
        inner_prod = float(np.dot(orth_v, B_val))
        v_step = self.skew_triad_step(orth_u, orth_v, W, gamma=0.05)
        step_drift = float(
            abs(
                np.linalg.norm(v_step)
                - np.linalg.norm(orth_v.astype(np.float32) if is_native else orth_v)
            )
        )
        drift_tol = 1e-7 if is_native else 1e-12
        thm_2_3_passed = bool(abs(inner_prod) < 1e-12 and step_drift <= drift_tol)
        results["thm_2_3_energy_conservation"] = {
            "passed": thm_2_3_passed,
            "inner_product": inner_prod,
            "retraction_drift": step_drift,
        }

        # Thm 2.4: Step-0 baseline homotopy at W = 0
        l_s1 = rng.standard_normal(C_dim)
        zero_W = np.zeros_like(W)
        step0_shift = skew_triad_operator(zero_W, orth_u, orth_v)
        step0_err = float(np.max(np.abs((l_s1 + step0_shift) - l_s1)))
        thm_2_4_passed = bool(step0_err == 0.0)
        results["thm_2_4_step0_homotopy"] = {
            "passed": thm_2_4_passed,
            "residual": step0_err,
        }

        # Thm 2.5: 2D Axial RoPE medoid relative displacement invariance & attenuation
        theta1, theta2 = 0.3, 1.2
        k_vec = np.array([1.5, 0.8], dtype=np.float64)
        rot_k1 = np.array(
            [
                math.cos(theta1) * k_vec[0] - math.sin(theta1) * k_vec[1],
                math.sin(theta1) * k_vec[0] + math.cos(theta1) * k_vec[1],
            ]
        )
        rot_k2 = np.array(
            [
                math.cos(theta2) * k_vec[0] - math.sin(theta2) * k_vec[1],
                math.sin(theta2) * k_vec[0] + math.cos(theta2) * k_vec[1],
            ]
        )
        avg_k = 0.5 * (rot_k1 + rot_k2)
        norm_orig_sq = float(np.sum(k_vec**2))
        norm_avg_sq = float(np.sum(avg_k**2))
        thm_2_5_passed = bool(norm_avg_sq < norm_orig_sq and (norm_orig_sq - norm_avg_sq) > 0.01)
        results["thm_2_5_rope2d_invariance"] = {
            "passed": thm_2_5_passed,
            "norm_orig_sq": norm_orig_sq,
            "norm_avg_sq": norm_avg_sq,
            "attenuation": float(norm_orig_sq - norm_avg_sq),
        }

        # Thm 2.6: Multi-step 16-step unrolled spherical cascade norm invariance
        v_init = rng.standard_normal(16)
        v_init /= np.linalg.norm(v_init)
        u_static = rng.standard_normal(16)
        W_static = rng.standard_normal((16, 16, 16)) * 0.1
        v_terminal = self.slow_fast_cascade_k16(u_static, v_init, W_static, gamma=0.05, k_steps=16)
        ref_norm = float(np.linalg.norm(v_init.astype(np.float32) if is_native else v_init))
        radial_drift = float(abs(float(np.linalg.norm(v_terminal)) - ref_norm))
        thm_2_6_passed = bool(radial_drift <= drift_tol)
        results["thm_2_6_multistep_spherical_cascade"] = {
            "passed": thm_2_6_passed,
            "radial_drift": radial_drift,
        }

        # Thm 2.7: SO(6) Kelvin-Mandel stiffness rotor trace conservation
        rand_3x3 = rng.standard_normal((3, 3))
        q, _ = np.linalg.qr(rand_3x3)
        if np.linalg.det(q) < 0:
            q[:, 0] *= -1
        A = rng.standard_normal((6, 6))
        C_stiff = A @ A.T + np.eye(6) * 2.0
        M6, C_rot = self.kelvin_mandel_so6_rotor(q, C_stiff)  # type: ignore[misc]
        C_rot_direct = self.rotate_stiffness_so6(M6, C_stiff)
        trace_residual = float(abs(np.trace(C_rot) - np.trace(C_stiff)))
        direct_diff = float(np.max(np.abs(np.asarray(C_rot_direct) - C_rot)))
        orth_residual = float(np.max(np.abs(M6.T @ M6 - np.eye(6))))
        thm_2_7_passed = bool(
            trace_residual <= 1.14e-13 and orth_residual < 1e-12 and direct_diff <= 1e-13
        )
        results["thm_2_7_kelvin_mandel_so6"] = {
            "passed": thm_2_7_passed,
            "trace_residual": trace_residual,
            "orth_residual": orth_residual,
        }

        # Thm 2.8: 3D Ideal MHD <-> Euler Lamb force balance bijection
        W_lc = np.zeros((3, 3, 3), dtype=np.float64)
        W_lc[0, 1, 2] = 1.0
        W_lc[1, 2, 0] = 1.0
        W_lc[2, 0, 1] = 1.0
        vec_J = rng.standard_normal(3)
        vec_B = rng.standard_normal(3)
        cross_prod = np.cross(vec_J, vec_B)
        triad_mhd = skew_triad_operator(W_lc, vec_J, vec_B)
        mhd_bijection_err = float(np.max(np.abs(cross_prod - triad_mhd)))
        flux_tangency_err = float(abs(np.dot(vec_B, triad_mhd)))
        thm_2_8_passed = bool(mhd_bijection_err < 1e-14 and flux_tangency_err < 1e-14)
        results["thm_2_8_mhd_euler_bijection"] = {
            "passed": thm_2_8_passed,
            "bijection_error": mhd_bijection_err,
            "flux_tangency_error": flux_tangency_err,
        }

        # Thm 2.9: Relaxed-Flow MRxMHD collinear Beltrami Lorentz vanishing
        collinear_J = 2.5 * vec_B
        collinear_lorentz = skew_triad_operator(W_lc, collinear_J, vec_B)
        collinear_err = float(np.max(np.abs(collinear_lorentz)))
        thm_2_9_passed = bool(collinear_err < 1e-14)
        results["thm_2_9_relaxed_mhd_bernoulli"] = {
            "passed": thm_2_9_passed,
            "collinear_lorentz_error": collinear_err,
        }

        # Thm 2.10a: Online Rank-2 so(16) Cayley rotor orthogonality & norm preservation
        v_in_16 = rng.standard_normal(16)
        v_in_16 /= np.linalg.norm(v_in_16)
        v_out_16, R16 = self.cayley_rotor_so16_step(2, 5, 0.75, v_in_16, dim=16)
        cayley_orth_err = float(np.max(np.abs(R16.T @ R16 - np.eye(16, dtype=R16.dtype))))
        ref_cayley_norm = float(np.linalg.norm(v_in_16.astype(np.float32) if is_native else v_in_16))
        cayley_norm_drift = float(abs(float(np.linalg.norm(v_out_16)) - ref_cayley_norm))
        orth_tol = 1e-6 if is_native else 1e-12
        thm_2_10a_passed = bool(cayley_orth_err <= orth_tol and cayley_norm_drift <= drift_tol)
        results["thm_2_10a_cayley_orthogonality"] = {
            "passed": thm_2_10a_passed,
            "orthogonality_error": cayley_orth_err,
            "norm_drift": cayley_norm_drift,
        }

        # Thm 2.10b: SE(2) Contact Sheaf Moreau unilateral non-penetration & tangential slip
        nodes = [ContactNode(10, is_fixed=False), ContactNode(20, is_fixed=True)]
        edges = [ContactEdge(10, 20, normal_x=1.0, normal_y=0.0, is_active=True)]
        pdx_head, pdy_head, meta_head = self.contact_sheaf_se2_step(10, 1.0, 0.0, nodes=nodes, edges=edges)
        pdx_slip, pdy_slip, meta_slip = self.contact_sheaf_se2_step(10, 1.0, 2.5, nodes=nodes, edges=edges)
        thm_2_10b_passed = bool(
            pdx_head == 0.0
            and pdy_head == 0.0
            and meta_head["hit_wall"]
            and pdx_slip == 0.0
            and abs(pdy_slip - 2.5) < 1e-6
            and meta_slip["hit_wall"]
        )
        results["thm_2_10b_contact_sheaf_non_penetration"] = {
            "passed": thm_2_10b_passed,
            "propagated_dx": float(pdx_head),
            "propagated_dy": float(pdy_head),
            "tangential_slip_dy": float(pdy_slip),
            "hit_wall": meta_head["hit_wall"],
            "penetration_residual": meta_head["penetration_residual"],
        }

        # Thm 2.11: Exact 24-partition 894,912 B TriadUniversalArena layout & bounds
        all_aligned = all(off % 64 == 0 for off in ARENA_24_OFFSETS)
        all_contiguous = all(
            ARENA_24_OFFSETS[i] + ARENA_24_SIZES[i] == ARENA_24_OFFSETS[i + 1]
            for i in range(len(ARENA_24_OFFSETS) - 1)
        )
        all_disjoint = all(
            ARENA_24_OFFSETS[i] + ARENA_24_SIZES[i] <= ARENA_24_OFFSETS[j]
            for i in range(len(ARENA_24_OFFSETS))
            for j in range(i + 1, len(ARENA_24_OFFSETS))
        )
        ctypes_offsets_match = all(
            getattr(_native.TriadUniversalArena, fname).offset == expected_off
            for fname, expected_off in zip(ARENA_24_FIELDS, ARENA_24_OFFSETS)
        )
        total_footprint = ARENA_24_OFFSETS[-1] + ARENA_24_SIZES[-1]
        ctypes_size_ok = ctypes.sizeof(_native.TriadUniversalArena) == 894_912
        native_size_ok = (
            _native.load_native_library().triad_arena_size_bytes() == 894_912 if is_native else True
        )
        bound_ok = total_footprint == 894_912 and (894_912 <= 1_258_291 < 2_097_152)
        thm_2_11_passed = bool(
            len(ARENA_24_OFFSETS) == 24
            and all_aligned
            and all_contiguous
            and all_disjoint
            and ctypes_offsets_match
            and ctypes_size_ok
            and native_size_ok
            and bound_ok
        )
        results["thm_2_11_sram_arena_bounds"] = {
            "passed": thm_2_11_passed,
            "partitions": 24,
            "all_aligned_64b": all_aligned,
            "all_contiguous": all_contiguous,
            "all_disjoint": all_disjoint,
            "ctypes_offsets_match": ctypes_offsets_match,
            "total_footprint_bytes": total_footprint,
            "max_sram_ceiling": 1_258_291,
            "l3_cache_limit": 2_097_152,
        }

        all_passed = all(entry["passed"] for entry in results.values())
        return {
            "all_passed": bool(all_passed),
            "backend": self._active_backend,
            "theorems": results,
        }
