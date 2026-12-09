"""
Comprehensive Pytest Suite for TriadCore.

Verifies:
1. All 11 Theorem Families (Theorems 2.1-2.11) across BOTH ``TriadCoreEngine(backend="python")``
   and ``TriadCoreEngine(backend="native")``.
2. Public ``triad_core`` ``__all__`` exports, ``py.typed`` marker, and strict ``TRIAD_REQUIRE_NATIVE=1`` gate.
3. Cross-Layer C-ABI & Studio Header Parity across ``rust/triad_core_rs/src/lib.rs``,
   ``rust/triad_core_rs/include/triad_core.h``, ``triad_core/_native.py``, and ``studio/triad_core_studio.html``
   (all 25 exported C-ABI symbols, parameter counts, and ``894,912 B`` arena size).
4. ``NativeTriadArena(use_global=False)`` 64-byte alignment, shaped zero-copy views, and isolation.
5. Non-orthogonal ``cayley_rotor_so16_vectors``, ``morse_gate_step_1d``, ``rotate_stiffness_so6``,
   ``kelvin_mandel_so6_rotor`` (``f32`` & ``f64``), non-sequential ``contact_sheaf_se2_step`` + tangential slip,
   ``continuity_clutter_filter`` 2-frame & multi-frame parity, and malformed/NaN/Inf input rejection.
6. 6-Vertical Domain Workloads, Operator Microbenchmarks, ``--no-write`` / bare ``--output`` CLI flags,
   PE/ELF/Mach-O symbol-table allocator auditing, and path-leak-free ``results/*.json`` receipts.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import struct
import sys
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import numpy as np
import pytest

import triad_core
from triad_core import (
    ContactEdge,
    ContactNode,
    NativeTriadArena,
    TriadCoreEngine,
    TriadMorseState,
    build_kelvin_mandel_so6_rotor,
    is_native_available,
    load_native_library,
    skew_triad_operator,
    verify_native_parity,
)
from triad_core import _native
from triad_core import operators
from triad_core.benchmark import (
    build_so6_kelvin_rotor_from_dip_azimuth,
    cayley_rank2_so16_step,
    main as benchmark_main,
    run_operator_microbenchmarks,
    run_workload_01_eoir_tracking,
    run_workload_02_se2_robotic_contact,
    run_workload_03_lob_microstructure,
    run_workload_04_anisotropic_so6_ebe,
    run_workload_05_seismic_eew_picker,
    run_workload_06_beltrami_mhd_confinement,
)

REQUIRE_NATIVE = os.environ.get("TRIAD_REQUIRE_NATIVE", "0") == "1"
if REQUIRE_NATIVE:
    # Fail immediately at collection time if TRIAD_REQUIRE_NATIVE=1 and library fails to load
    load_native_library()

NATIVE_AVAILABLE = is_native_available()

BACKEND_PARAMS = [
    "python",
    pytest.param(
        "native",
        marks=pytest.mark.skipif(
            not NATIVE_AVAILABLE and not REQUIRE_NATIVE,
            reason="Native library triad_core_rs not compiled",
        ),
    ),
]


# ==============================================================================
# Suite 0: Public Package Exports & TRIAD_REQUIRE_NATIVE Gate
# ==============================================================================


class TestPublicExportsAndEnvironment:
    """Verifies triad_core public exports, py.typed marker, and native requirement gate."""

    def test_require_native_gate_and_availability(self):
        if REQUIRE_NATIVE:
            assert NATIVE_AVAILABLE is True, "TRIAD_REQUIRE_NATIVE=1 set, but native library unavailable"

    def test_public_all_exports_and_py_typed(self):
        expected_exports = {
            "TriadCoreEngine",
            "NativeTriadArena",
            "is_native_available",
            "load_native_library",
            "verify_native_parity",
            "ContactNode",
            "ContactEdge",
            "skew_triad_operator",
            "build_kelvin_mandel_so6_rotor",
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
            "kelvin_mandel_so6_rotor",
            "anisotropic_stiffness_rotor",
            "rotate_stiffness_so6",
            "contact_sheaf_se2_step",
            "rigid_contact_coboundary_solver",
            "continuity_clutter_filter",
            "__version__",
            "__license__",
        }
        assert expected_exports.issubset(set(triad_core.__all__))
        for sym in triad_core.__all__:
            assert hasattr(triad_core, sym), f"triad_core.__all__ symbol '{sym}' missing on module"
        assert triad_core.__version__ == "0.1.2"
        assert triad_core.__license__ == "CC0-1.0"
        assert (REPO_ROOT / "triad_core" / "py.typed").is_file()


# ==============================================================================
# Suite 1: Cross-Layer C-ABI & Studio Header Parity (25 Symbols + 894,912 B)
# ==============================================================================


def _extract_rust_c_abi_symbols(lib_rs_text: str) -> Dict[str, int]:
    pattern = re.compile(
        r"#\[no_mangle\](?:\s*#\[[^\]]*\])*\s*pub\s+(?:unsafe\s+)?extern\s+\"C\"\s+fn\s+([A-Za-z0-9_]+)\s*\((.*?)\)",
        re.DOTALL,
    )
    out: Dict[str, int] = {}
    for m in pattern.finditer(lib_rs_text):
        name = m.group(1)
        params_raw = m.group(2).strip()
        if not params_raw:
            out[name] = 0
        else:
            parts = [p.strip() for p in params_raw.split(",") if p.strip()]
            out[name] = len(parts)
    return out


def _extract_c_header_prototypes(header_text: str) -> Dict[str, int]:
    # Strip C block and line comments
    clean = re.sub(r"/\*.*?\*/", "", header_text, flags=re.DOTALL)
    clean = re.sub(r"//[^\n]*", "", clean)
    clean = re.sub(r"^\s*#.*$", "", clean, flags=re.MULTILINE)
    clean = re.sub(r"typedef\s+struct\s+[^{]*\{.*?\}\s*[A-Za-z0-9_]+\s*;", "", clean, flags=re.DOTALL)
    clean = re.sub(r"TRIAD_STATIC_ASSERT\s*\(.*?\)\s*;", "", clean, flags=re.DOTALL)

    proto_pat = re.compile(
        r"(?:(?:int32_t|float|double|size_t|void)\s+|TriadUniversalArena\s*\*\s*)([A-Za-z0-9_]+)\s*\((.*?)\)\s*;",
        re.DOTALL,
    )
    out: Dict[str, int] = {}
    for m in proto_pat.finditer(clean):
        name = m.group(1)
        params_raw = m.group(2).strip()
        if not params_raw or params_raw == "void":
            out[name] = 0
        else:
            parts = [p.strip() for p in params_raw.split(",") if p.strip()]
            out[name] = len(parts)
    return out


class TestCrossLayerCAbiAndStudioParity:
    """Verifies exact 25-symbol C-ABI & 894,912 B parity across Rust, C header, Python, and Studio HTML."""

    def test_25_c_abi_symbols_and_894912_bytes_across_all_layers(self):
        lib_rs_path = REPO_ROOT / "rust" / "triad_core_rs" / "src" / "lib.rs"
        header_path = REPO_ROOT / "rust" / "triad_core_rs" / "include" / "triad_core.h"
        studio_path = REPO_ROOT / "studio" / "triad_core_studio.html"

        lib_rs_text = lib_rs_path.read_text(encoding="utf-8")
        header_text = header_path.read_text(encoding="utf-8")
        studio_text = studio_path.read_text(encoding="utf-8")

        # 1. Verify 894,912 byte size constant across all 4 layers
        assert "size_of::<TriadUniversalArena>() == 894_912" in lib_rs_text
        assert "#define TRIAD_ARENA_SIZE_BYTES 894912" in header_text
        assert _native.TRIAD_ARENA_SIZE_BYTES == 894_912
        assert "#define TRIAD_ARENA_SIZE_BYTES 894912" in studio_text

        # 2. Extract symbol -> param_count maps from Rust, C header, Python _native, and Studio exportCHeader()
        rust_syms = _extract_rust_c_abi_symbols(lib_rs_text)
        c_syms = _extract_c_header_prototypes(header_text)
        py_syms = {name: len(argtypes) for name, (_, argtypes) in _native.C_ABI_SIGNATURES.items()}

        studio_match = re.search(
            r"function\s+exportCHeader\s*\(\s*\)\s*\{\s*const\s+headerContent\s*=\s*`(.*?)`;",
            studio_text,
            flags=re.DOTALL,
        )
        assert studio_match is not None, "Could not locate exportCHeader() template in triad_core_studio.html"
        studio_header = studio_match.group(1).replace("\\\\", "\\")
        studio_syms = _extract_c_header_prototypes(studio_header)

        assert len(rust_syms) == 34, f"Expected 34 Rust C-ABI symbols (25 core + 9 Bridge 2/arena), got {len(rust_syms)}: {sorted(rust_syms)}"
        assert c_syms == rust_syms, f"triad_core.h mismatch vs lib.rs: {c_syms} vs {rust_syms}"
        assert py_syms == rust_syms, f"_native.py C_ABI_SIGNATURES mismatch vs lib.rs: {py_syms} vs {rust_syms}"
        assert studio_syms == rust_syms, f"Studio exportCHeader() mismatch vs lib.rs: {studio_syms} vs {rust_syms}"


# ==============================================================================
# Suite 2: Parameterized Theorem Families 2.1 - 2.11 Across Both Backends
# ==============================================================================


class TestParameterizedEngineAndTheorems:
    """Runs formal theorem checks and operator invariants across both 'python' and 'native' backends."""

    @pytest.mark.parametrize("backend", BACKEND_PARAMS)
    def test_verify_formal_theorems_all_11_families(self, backend: str):
        engine = TriadCoreEngine(backend=backend)  # type: ignore[arg-type]
        assert engine.active_backend == backend
        audit = engine.verify_formal_theorems()
        assert audit["all_passed"] is True, f"Theorem verification failed on {backend}: {audit}"
        assert audit["theorems"]["thm_2_11_sram_arena_bounds"]["partitions"] == 24
        assert audit["theorems"]["thm_2_11_sram_arena_bounds"]["total_footprint_bytes"] == 894_912

    @pytest.mark.parametrize("backend", BACKEND_PARAMS)
    def test_engine_operator_signatures_and_parity(self, backend: str):
        engine = TriadCoreEngine(backend=backend)  # type: ignore[arg-type]
        rng = np.random.default_rng(1234)

        # 1. skew_triad_step & so_skew_tiebreaker (16D & 64D)
        for dim in (16, 64):
            u = rng.normal(size=dim).astype(np.float32)
            v = rng.normal(size=dim).astype(np.float32)
            v /= np.linalg.norm(v)
            v1 = engine.skew_triad_step(u, v, gamma=0.05)
            v2 = engine.so_skew_tiebreaker(u, v, dt=0.05)
            np.testing.assert_allclose(v1, v2, atol=1e-7)
            assert abs(float(np.linalg.norm(v1)) - float(np.linalg.norm(v))) <= 1e-6

            v_casc = engine.spherical_cascade_integrator(u, v1)
            assert abs(float(np.linalg.norm(v_casc)) - float(np.linalg.norm(v))) <= 1e-6

        # 2. cayley_rotor_so16_step & cayley_attitude_update (index & non-orthogonal vector pair)
        v16 = rng.normal(size=16).astype(np.float32)
        v16 /= np.linalg.norm(v16)
        v_rot, R = engine.cayley_attitude_update(3, 11, 0.35, v16)
        assert v_rot.shape == (16,)
        assert R.shape == (16, 16)
        assert np.max(np.abs(R.T @ R - np.eye(16))) <= 1e-6

        u_vec = rng.normal(size=16).astype(np.float32)
        v_vec = (rng.normal(size=16) + 0.6 * u_vec).astype(np.float32)  # Non-orthogonal!
        v_vec_rot, R_vec = engine.cayley_rotor_so16_vectors(u_vec, v_vec, 0.4, v16)
        assert v_vec_rot.shape == (16,)
        assert R_vec.shape == (16, 16)
        assert np.max(np.abs(R_vec.T @ R_vec - np.eye(16))) <= 1e-5

        # 3. kelvin_mandel_so6_rotor & rotate_stiffness_so6 (f64 & f32)
        R3 = build_so6_kelvin_rotor_from_dip_azimuth(30.0, 60.0)
        assert R3.shape == (6, 6)
        theta = 0.4
        r3_mat = np.array(
            [[math.cos(theta), -math.sin(theta), 0.0], [math.sin(theta), math.cos(theta), 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        c6 = np.diag([20.0, 18.0, 15.0, 7.0, 6.5, 8.0])
        m6_f64, c_rot_f64 = engine.anisotropic_stiffness_rotor(r3_mat, c6, dtype=np.float64)  # type: ignore[misc]
        assert m6_f64.dtype == np.float64 and c_rot_f64.dtype == np.float64
        assert abs(float(np.trace(c_rot_f64)) - float(np.trace(c6))) <= 1.14e-13

        m6_f32, c_rot_f32 = engine.kelvin_mandel_so6_rotor(r3_mat, c6, dtype=np.float32)  # type: ignore[misc]
        assert m6_f32.dtype == np.float32 and c_rot_f32.dtype == np.float32
        assert abs(float(np.trace(c_rot_f32)) - float(np.trace(c6))) <= 1e-4

        c_direct, tr_res = engine.rotate_stiffness_so6(m6_f64, c6, return_residual=True)  # type: ignore[misc]
        assert tr_res <= 1.14e-13
        np.testing.assert_allclose(c_direct, c_rot_f64, atol=1e-13)

        # 4. beltrami_morse_gate on tiny (<3x3) and standard (32x32) 2D frames
        tiny_frame = np.ones((2, 2), dtype=np.float32) * 5.0
        tiny_gate = engine.beltrami_morse_gate(tiny_frame)
        assert np.all(tiny_gate["salience"] == 0.0)
        assert tiny_gate["mad_floor"] == 0.0

        # 5. morse_gate_step_1d glint rejection & step confirmation
        st = TriadMorseState(variance=0.05**2, chi2_threshold=25.0, tau_ref_ns=1_000_000_000)
        assert engine.morse_gate_step_1d(st, 0.0) == 0
        assert engine.morse_gate_step_1d(st, 5.0) == 1  # PENDING_IMPULSE
        assert engine.morse_gate_step_1d(st, 0.01) == 3  # GLINT_REJECTED
        assert st.total_glints == 1

    def test_CoreTriadTheorems_subnormal_and_homotopy(self):
        """Verifies subnormal-scale orthogonality preservation (||v|| ~ 1e-200) and Step-0 homotopy."""
        rng = np.random.default_rng(42)
        W = rng.normal(size=(8, 8, 8))
        u = rng.normal(size=8)
        v_sub = rng.normal(size=8) * 1e-200  # Norm^2 underflows to 0.0 in naive dot(v, v)!
        B_sub = skew_triad_operator(W, u, v_sub)
        norm_v = operators._safe_norm(v_sub)
        norm_B = operators._safe_norm(B_sub)
        v_hat = v_sub / norm_v
        B_hat = B_sub / norm_B
        assert abs(float(np.dot(v_hat, B_hat))) < 1e-14

        v_retracted = operators.skew_triad_step(u, v_sub, W, gamma=0.25)
        assert abs(operators._safe_norm(v_retracted) - norm_v) < 1e-214


# ==============================================================================
# Suite 3: Native FFI Deep Tests (64B Arena, Non-Orthogonal Cayley, Contact IDs, Validation)
# ==============================================================================


class TestNativeFfiDeepParityAndValidation:
    """Tests NativeTriadArena alignment, non-orthogonal Cayley, non-sequential Contact IDs, and error rejection."""

    @pytest.mark.skipif(not NATIVE_AVAILABLE, reason="Native library triad_core_rs not compiled")
    def test_verify_native_parity_without_rng_side_effects(self):
        np.random.seed(98765)
        expected_next = float(np.random.rand())
        np.random.seed(98765)
        res = verify_native_parity()
        actual_next = float(np.random.rand())
        assert res["passed"] is True
        assert actual_next == expected_next, "verify_native_parity() mutated global np.random state!"

    @pytest.mark.skipif(not NATIVE_AVAILABLE, reason="Native library triad_core_rs not compiled")
    def test_native_triad_arena_64b_alignment_views_and_isolation(self):
        arena_a = NativeTriadArena(use_global=False)
        arena_b = NativeTriadArena(use_global=False)

        assert arena_a.address % 64 == 0
        assert arena_b.address % 64 == 0
        assert arena_a.address != arena_b.address

        # Shaped zero-copy views
        assert arena_a.spatial_input.shape == (128, 128)
        assert arena_a.spatial_output.shape == (128, 128)
        assert arena_a.salience_map.shape == (128, 128)
        assert arena_a.curl_buffer.shape == (128, 128)
        assert arena_a.ring_buffer.shape == (8, 128, 128)
        assert arena_a.rotor_so16_r.shape == (16, 16)
        assert arena_a.stiffness_so3_r.shape == (3, 3)
        assert arena_a.stiffness_so6_m.shape == (6, 6)

        # Verify stride-3 SO(3) and stride-6 SO(6) identity initialization
        np.testing.assert_array_equal(arena_a.stiffness_so3_r, np.eye(3, dtype=np.float32))
        np.testing.assert_array_equal(arena_a.stiffness_so6_m, np.eye(6, dtype=np.float32))
        np.testing.assert_array_equal(arena_a.rotor_so16_r, np.eye(16, dtype=np.float32))

        # Mutating arena_a view mutates underlying C struct in-place without touching arena_b
        arena_a.spatial_input[7, 13] = 42.5
        assert arena_a._arena_struct.spatial_input[7 * 128 + 13] == 42.5
        assert arena_b.spatial_input[7, 13] == 0.0

        arena_a.step()
        assert arena_a.step_counter == 1
        assert arena_b.step_counter == 0
        arena_a.reset()
        assert arena_a.step_counter == 0

    @pytest.mark.skipif(not NATIVE_AVAILABLE, reason="Native library triad_core_rs not compiled")
    def test_non_orthogonal_cayley_rotor_so16_vectors_parity(self):
        rng = np.random.default_rng(2026)
        for _ in range(30):
            u_vec = rng.normal(size=16).astype(np.float32)
            # Strongly non-orthogonal second vector (cosine similarity ~ 0.7)
            v_vec = (0.85 * u_vec + 0.55 * rng.normal(size=16)).astype(np.float32)
            v_in = rng.normal(size=16).astype(np.float32)
            v_in /= np.linalg.norm(v_in)
            alpha = float(rng.uniform(-1.2, 1.2))

            nat_v, nat_drift = _native.cayley_rotor_so16_vectors(u_vec, v_vec, alpha, v_in=v_in)
            py_v, py_R = operators.cayley_rotor_so16_vectors(u_vec, v_vec, alpha, v_in=v_in)

            # Direct matrix solve oracle: Omega = alpha * (u_hat v_hat^T - v_hat u_hat^T)
            u_h = u_vec.astype(np.float64) / np.linalg.norm(u_vec.astype(np.float64))
            v_h = v_vec.astype(np.float64) / np.linalg.norm(v_vec.astype(np.float64))
            omega = alpha * (np.outer(u_h, v_h) - np.outer(v_h, u_h))
            exact_v = np.linalg.solve(np.eye(16) - omega, (np.eye(16) + omega) @ v_in.astype(np.float64))

            assert nat_drift <= 1e-7
            assert float(np.max(np.abs(py_v - exact_v))) < 1e-13
            assert float(np.max(np.abs(nat_v - exact_v))) < 1e-5
            assert float(np.max(np.abs(py_R.T @ py_R - np.eye(16)))) < 1e-13

    @pytest.mark.skipif(not NATIVE_AVAILABLE, reason="Native library triad_core_rs not compiled")
    def test_contact_sheaf_non_sequential_ids_tangential_slip_and_field_preservation(self):
        inv_s2 = 1.0 / math.sqrt(2.0)
        nodes = [
            {
                "id": 101,
                "color": 7,
                "x": 1.0,
                "y": 2.0,
                "theta": 0.5,
                "vx": 0.0,
                "vy": 0.0,
                "omega": 0.25,
                "mass": 3.5,
                "radius": 0.75,
                "is_fixed": False,
                "container_id": 42,
            },
            {
                "id": 505,
                "color": 3,
                "x": 2.0,
                "y": 2.0,
                "theta": -0.2,
                "vx": 0.0,
                "vy": 0.0,
                "omega": 0.0,
                "mass": 2.0,
                "radius": 0.5,
                "is_fixed": False,
                "container_id": 42,
            },
            {
                "id": 909,
                "color": 9,
                "x": 3.0,
                "y": 3.0,
                "theta": 0.0,
                "vx": 0.0,
                "vy": 0.0,
                "omega": 0.0,
                "mass": 100.0,
                "radius": 2.0,
                "is_fixed": True,
                "container_id": -1,
            },
        ]
        edges = [
            {"u": 101, "v": 505, "normal_x": 1.0, "normal_y": 0.0, "is_active": True, "edge_type": 0},
            {"u": 505, "v": 909, "normal_x": inv_s2, "normal_y": inv_s2, "is_active": True, "edge_type": 0},
        ]

        # Desired velocity (2.0, 0.0) pushes into 45-deg wall (normal = (1/sqrt(2), 1/sqrt(2))):
        # dot = sqrt(2), so Moreau projection yields (2 - 1, 0 - 1) = (1.0, -1.0) tangential slide!
        nat_dx, nat_dy, nat_nodes = _native.contact_sheaf_se2_step(nodes, edges, 101, 2.0, 0.0)
        py_dx, py_dy, py_meta = operators.contact_sheaf_se2_step(101, 2.0, 0.0, nodes=nodes, edges=edges)

        assert abs(nat_dx - 1.0) < 1e-5 and abs(nat_dy - (-1.0)) < 1e-5
        assert abs(nat_dx - py_dx) < 1e-5 and abs(nat_dy - py_dy) < 1e-5

        # Verify all 12 fields preserved in updated_nodes
        n0 = nat_nodes[0]
        assert set(n0.keys()) == {
            "id",
            "color",
            "x",
            "y",
            "theta",
            "vx",
            "vy",
            "omega",
            "mass",
            "radius",
            "is_fixed",
            "container_id",
        }
        assert n0["id"] == 101
        assert n0["color"] == 7
        assert abs(n0["theta"] - 0.5) < 1e-6
        assert abs(n0["omega"] - 0.25) < 1e-6
        assert abs(n0["mass"] - 3.5) < 1e-6
        assert abs(n0["radius"] - 0.75) < 1e-6
        assert n0["container_id"] == 42
        assert py_meta["nodes"][0]["container_id"] == 42

    @pytest.mark.skipif(not NATIVE_AVAILABLE, reason="Native library triad_core_rs not compiled")
    def test_continuity_clutter_filter_2frame_and_multiframe_parity(self):
        rng = np.random.default_rng(777)
        cur = rng.normal(size=(16, 16)).astype(np.float32)
        prev = cur.copy()
        cur[3:7, 4:9] += 0.5

        nat_clk, nat_nope = _native.continuity_clutter_filter(cur, prev, threshold=0.2)
        py_clk, py_nope = operators.continuity_clutter_filter(cur, prev, threshold=0.2)
        np.testing.assert_array_equal(nat_clk, py_clk)
        np.testing.assert_array_equal(nat_nope, py_nope)
        np.testing.assert_array_equal(nat_clk + nat_nope, np.ones_like(nat_clk))

        # Multi-frame mode across 3D tensor (T, H, W)
        seq = rng.normal(0.0, 0.02, size=(32, 4, 4)).astype(np.float32)
        seq[:, 1, 2] = np.where(np.arange(32) % 2 == 0, 5.0, -5.0).astype(np.float32)
        nat_filt, nat_mask = _native.continuity_clutter_filter(seq, clock_threshold=0.85)
        py_filt, py_mask = operators.continuity_clutter_filter(seq, clock_threshold=0.85)
        np.testing.assert_array_equal(nat_mask, py_mask)
        np.testing.assert_allclose(nat_filt, py_filt, atol=1e-7)
        assert bool(nat_mask[1, 2]) is True

    @pytest.mark.skipif(not NATIVE_AVAILABLE, reason="Native library triad_core_rs not compiled")
    def test_malformed_shapes_and_non_finite_rejection(self):
        # 1. skew_triad_step wrong shapes & NaN
        with pytest.raises(ValueError):
            _native.skew_triad_step(np.ones((4, 4), dtype=np.float32), np.ones(16, dtype=np.float32))
        with pytest.raises(ValueError):
            _native.skew_triad_step(np.ones(4, dtype=np.float32), np.ones(4, dtype=np.float32), np.ones((2, 4, 4), dtype=np.float32))
        with pytest.raises(ValueError):
            _native.skew_triad_step(np.array([1.0, np.nan, 0.0, 0.0], dtype=np.float32), np.ones(4, dtype=np.float32))

        # 2. kelvin_mandel_so6_rotor & rotate_stiffness_so6 strict (3,3) and (6,6) shapes
        with pytest.raises(ValueError):
            _native.kelvin_mandel_so6_rotor(np.eye(3).ravel(), np.eye(6))
        with pytest.raises(ValueError):
            _native.kelvin_mandel_so6_rotor(np.eye(3), np.eye(6).ravel())
        with pytest.raises(ValueError):
            _native.rotate_stiffness_so6(np.eye(3), np.eye(6))
        with pytest.raises(ValueError):
            _native.rotate_stiffness_so6(np.full((6, 6), np.inf), np.eye(6))

        # 3. beltrami_morse_gate 1D/3D/mismatched prev_frame/NaN prev_frame rejection
        with pytest.raises(ValueError):
            _native.beltrami_morse_gate(np.ones(64, dtype=np.float32))
        with pytest.raises(ValueError):
            _native.beltrami_morse_gate(np.ones((4, 4, 4), dtype=np.float32))
        with pytest.raises(ValueError):
            _native.beltrami_morse_gate(
                np.ones((8, 8), dtype=np.float32), prev_frame=np.ones((8, 7), dtype=np.float32)
            )
        bad_prev = np.ones((8, 8), dtype=np.float32)
        bad_prev[0, 0] = np.nan
        with pytest.raises(ValueError):
            _native.beltrami_morse_gate(np.ones((8, 8), dtype=np.float32), prev_frame=bad_prev)

        # 4. cayley_rotor_so16_step / vectors empty or NaN rejection
        with pytest.raises(ValueError):
            operators.cayley_rotor_so16_step(0, 1, 0.5, v_in=np.array([], dtype=np.float64))
        with pytest.raises(ValueError):
            _native.cayley_rotor_so16_vectors(np.zeros(16, dtype=np.float32), np.ones(16, dtype=np.float32), 0.5)

        # 5. contact_sheaf_se2_step missing ego_id, >64 nodes, or NaN dx
        with pytest.raises(ValueError):
            _native.contact_sheaf_se2_step([{"id": 5}], [], ego_id=99, dx=1.0, dy=0.0)
        with pytest.raises(ValueError):
            _native.contact_sheaf_se2_step([{"id": i} for i in range(65)], [], ego_id=0, dx=1.0, dy=0.0)
        with pytest.raises(ValueError):
            _native.contact_sheaf_se2_step([{"id": 0}], [], ego_id=0, dx=float("nan"), dy=0.0)

        # 6. morse_gate_step_1d NaN observation
        with pytest.raises(ValueError):
            _native.morse_gate_step_1d(TriadMorseState(), float("inf"))

    @pytest.mark.skipif(not NATIVE_AVAILABLE, reason="Native library triad_core_rs not compiled")
    def test_ulp_polish_preserves_zero_coordinates_and_2d_beltrami_parity(self):
        v_in = np.zeros(16, dtype=np.float32)
        v_in[0] = 0.37
        v_in[2] = 0.81
        target_sq = float(np.dot(v_in, v_in))
        for alpha in np.linspace(0.01, 2.5, 100):
            _, v_out, drift = _native.cayley_rotor_so16_step(0, 2, float(alpha), v_in=v_in)
            assert drift == 0.0
            assert float(np.dot(v_out, v_out)) == target_sq
            assert v_out[1] == 0.0
            assert np.all(v_out[3:] == 0.0)

        idx = np.arange(65 * 65, dtype=np.float32)
        frame_65 = (((idx * 29 + 7) % 97) * 0.01).reshape(65, 65).astype(np.float32)
        frame_65[10, 9:12] = 0.92  # Horizontal washout
        frame_65[25:28, 25] = 0.92  # Vertical washout (curv_y < 0.04)
        frame_65[20, 20] = np.nan
        frame_65[30, 30] = np.inf
        frame_65[40, 40] = np.float32(3.4e38)
        nat_sal, nat_spikes, nat_mad = _native.beltrami_morse_gate(frame_65)
        py_res = operators.beltrami_morse_gate(frame_65)
        assert np.all(np.isfinite(nat_sal))
        assert np.max(np.abs(nat_sal - py_res["salience"])) <= 1e-7
        assert abs(nat_mad - py_res["mad_floor"]) <= 1e-7
        assert np.array_equal(nat_spikes, py_res["spike_mask"])

    @pytest.mark.skipif(not NATIVE_AVAILABLE, reason="Native library triad_core_rs not compiled")
    def test_bridge2_inv_normal_cdf_morse_batch_arena_lock_and_pathion_q88(self):
        import statistics
        import time

        nd = statistics.NormalDist()
        for p in (0.01, 0.10, 0.50, 0.75, 0.90, 0.92, 0.95, 0.99):
            exact = nd.inv_cdf(p)
            assert abs(_native.inv_normal_cdf_f64(p) - exact) < 1e-8
            assert abs(_native.inv_normal_cdf_f32(p) - exact) < 1e-5

        # Batched 1D Morse gate parity with scalar stepping
        rng = np.random.default_rng(2026)
        obs = rng.normal(0.0, 0.02, size=512).astype(np.float32)
        obs[100] = 5.0  # 1-sample glint
        obs[300:] += 4.0  # sustained step maneuver
        dts = np.full(512, 4_166_667, dtype=np.uint64)

        st_single = TriadMorseState(variance=0.05**2, chi2_threshold=25.0, tau_ref_ns=1_000_000_000)
        st_batch = TriadMorseState(variance=0.05**2, chi2_threshold=25.0, tau_ref_ns=1_000_000_000)
        codes_single = np.array(
            [_native.morse_gate_step_1d(st_single, float(obs[i]), delta_t_ns=int(dts[i])) for i in range(len(obs))],
            dtype=np.int32,
        )
        codes_batch = _native.morse_gate_step_1d_batch(st_batch, obs, delta_t_ns=dts)
        np.testing.assert_array_equal(codes_batch, codes_single)
        assert st_batch.total_glints == st_single.total_glints == 1
        assert st_batch.total_steps == st_single.total_steps == 1

        # Exclusive atomic global arena lock prevents concurrent unsynchronized access
        with NativeTriadArena(use_global=True, lock_global=True) as locked_arena:
            assert locked_arena.address % 64 == 0
            with pytest.raises(RuntimeError, match="locked"):
                NativeTriadArena(use_global=True, lock_global=True)
        # Re-acquiring succeeds after context exit unlocks it
        with NativeTriadArena(use_global=True, lock_global=True) as relocked:
            assert relocked.address % 64 == 0

        # PathionQ88 textbook recursive Cayley-Dickson reference in pure Python
        def cd_mul_rec(x: List[int], y: List[int]) -> List[int]:
            n = len(x)
            if n == 1:
                return [x[0] * y[0]]
            h = n // 2
            a, b = x[:h], x[h:]
            c, d = y[:h], y[h:]
            conj_c = [c[0]] + [-v for v in c[1:]]
            conj_d = [d[0]] + [-v for v in d[1:]]
            ac = cd_mul_rec(a, c)
            db = cd_mul_rec(conj_d, b)
            da = cd_mul_rec(d, a)
            bc = cd_mul_rec(b, conj_c)
            return [ac[i] - db[i] for i in range(h)] + [da[i] + bc[i] for i in range(h)]

        a_batch = rng.integers(-600, 601, size=(64, 32), dtype=np.int16)
        b_batch = rng.integers(-600, 601, size=(64, 32), dtype=np.int16)
        out_sat = _native.pathion_q88_batch_mul(a_batch, b_batch, wrapping=False)
        out_wrap = _native.pathion_q88_batch_mul(a_batch, b_batch, wrapping=True)
        assert out_sat.shape == (64, 32) and out_sat.dtype == np.int16

        for idx in range(8):
            rec = cd_mul_rec(a_batch[idx].tolist(), b_batch[idx].tolist())
            exp_sat = np.array([max(-32768, min(32767, v >> 8)) for v in rec], dtype=np.int16)
            exp_wrap = np.array([((v >> 8) + 32768) % 65536 - 32768 for v in rec], dtype=np.int16)
            np.testing.assert_array_equal(out_sat[idx], exp_sat)
            np.testing.assert_array_equal(out_wrap[idx], exp_wrap)
            np.testing.assert_array_equal(_native.pathion_q88_mul(a_batch[idx], b_batch[idx]), exp_sat)

        # Quick throughput check on 10,000 batched Pathion multiplies (ns/op)
        a_bench = rng.integers(-512, 513, size=(10_000, 32), dtype=np.int16)
        b_bench = rng.integers(-512, 513, size=(10_000, 32), dtype=np.int16)
        t0 = time.perf_counter()
        _ = _native.pathion_q88_batch_mul(a_bench, b_bench)
        elapsed_ns = (time.perf_counter() - t0) * 1e9 / 10_000.0
        assert elapsed_ns < 50_000.0, f"PathionQ88 batch mul unexpectedly slow: {elapsed_ns:.1f} ns/op"


# ==============================================================================
# Suite 4: 6-Vertical Workloads, Microbenchmarks & CLI Flags
# ==============================================================================


class TestSixVerticalWorkloadsAndBenchmarkCli:
    """Verifies all 6 canonical domain workloads, microbenchmarks, and --no-write / bare --output."""

    def test_workload_01_eoir_optical_tracking(self):
        res = run_workload_01_eoir_tracking()
        assert res["passed"] is True
        assert res["track_id_swaps"] == 0
        assert res["glint_rejection_rate"] == 1.0
        assert res["fps"] > 5000.0

    def test_workload_02_se2_robotic_contact_csp(self):
        res = run_workload_02_se2_robotic_contact()
        assert res["passed"] is True
        assert res["normal_interpenetration_residual"] == 0.0
        assert res["angled_moreau_penetration_residual_f32"] <= 1.0e-6
        assert res["so16_cayley_norm_drift"] == 0.0 if NATIVE_AVAILABLE else res["so16_cayley_norm_drift"] < 1e-13

    def test_workload_03_lob_microstructure_spoofing(self):
        res = run_workload_03_lob_microstructure()
        assert res["passed"] is True
        assert res["quote_stuffing_suppression_rate"] == 1.0
        assert res["false_positive_quarantines"] == 0
        assert res["multiframe_channel_detection_exact"] is True

    def test_workload_04_anisotropic_so6_michell_ebe(self):
        res = run_workload_04_anisotropic_so6_ebe()
        assert res["passed"] is True
        assert res["so6_trace_residual_f64"] <= 1.14e-13
        assert res["checkerboard_suppression_rate"] == 1.0

    def test_workload_05_seismic_eew_morse_picker(self):
        res = run_workload_05_seismic_eew_picker()
        assert res["passed"] is True
        assert res["false_triggers"] == 0
        assert res["glare_spikes_rejected"] == res["glare_spikes_tested"]
        assert res["p_wave_step_confirmed"] is True

    def test_workload_06_beltrami_mhd_flux_confinement(self):
        res = run_workload_06_beltrami_mhd_confinement()
        assert res["passed"] is True
        assert res["pointwise_flux_tangency_residual"] <= 1.0e-8
        assert res["radial_flux_escape"] <= 1.0e-7

    def test_operator_microbenchmarks_and_cli_flags(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        micro = run_operator_microbenchmarks(warmup=5, trials=30)
        assert len(micro["operators"]) == 6
        for op_entry in micro["operators"].values():
            assert op_entry["vectorized_numpy"]["median_us"] > 0.0
            if NATIVE_AVAILABLE:
                assert op_entry["native_rust_simd"]["median_us"] > 0.0
                assert op_entry["native_speedup_vs_numpy"] > 1.0

        # --no-write does not create file
        nonexistent = tmp_path / "should_not_exist.json"
        assert benchmark_main(["--no-write", "--warmup", "5", "--trials", "30", "--output", str(nonexistent)]) == 0
        assert not nonexistent.exists()

        # Bare filename in cwd (dirname == "") works cleanly
        monkeypatch.chdir(tmp_path)
        assert benchmark_main(["--warmup", "5", "--trials", "30", "--output", "bare_summary.json"]) == 0
        assert (tmp_path / "bare_summary.json").is_file()


# ==============================================================================
# Suite 5: BCM2712 Cache Verifier, PE/ELF/Mach-O Symbol Audit & Tracked JSONs
# ==============================================================================


class TestBcm2712VerifierAndTrackedReceipts:
    """Tests PE/ELF/Mach-O symbol parsing, fast 200k-ref cache parity, and tracked JSON receipts."""

    def test_tracked_receipts_schema_and_zero_local_path_leaks(self):
        cache_path = REPO_ROOT / "results" / "bcm2712_cache_receipts.json"
        bench_path = REPO_ROOT / "results" / "triad_core_audit_summary.json"
        assert cache_path.is_file(), f"Missing {cache_path}"
        assert bench_path.is_file(), f"Missing {bench_path}"

        cache_raw = cache_path.read_text(encoding="utf-8")
        bench_raw = bench_path.read_text(encoding="utf-8")

        # Zero local path leaks
        for leak_token in ("Users/", "Users\\", "c:/", "C:/", "/home/"):
            assert leak_token not in cache_raw, f"Local path leak '{leak_token}' in bcm2712_cache_receipts.json"
            assert leak_token not in bench_raw, f"Local path leak '{leak_token}' in triad_core_audit_summary.json"

        cache_data = json.loads(cache_raw)
        arena_entry = cache_data["arenas"]["triad_core"]
        assert arena_entry["module"] == "triad-core"
        assert arena_entry["arena_size_bytes"] == 894_912
        assert arena_entry["arena_partitions"] == 24
        assert arena_entry["total_references"] == 50_000_000
        assert arena_entry["lld_miss_rate_pct"] < 0.05
        audit = arena_entry["allocator_static_audit"]
        assert audit["audited"] is True
        assert audit["dynamic_allocations_detected"] == 0
        assert len(audit["stepping_symbols_verified"]) == 17
        assert len(audit["domain_alias_symbols_verified"]) == 8
        assert cache_data["summary"]["overall_verification_status"] == "PASS"

        bench_data = json.loads(bench_raw)
        assert bench_data["summary"]["all_passed"] is True
        assert "operator_microbenchmarks" in bench_data
        assert len(bench_data["operator_microbenchmarks"]["operators"]) == 6

    def test_elf_pe_macho_symbol_audit_and_fast_cache_parity(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        import verify_bcm2712_arena as v

        # 1. Substring immunity vs null-delimited allocator catch
        clean_bin = tmp_path / "libclean.bin"
        clean_bin.write_bytes(b"HEADER\x00Allocation-free #![no_std] arena\x00skew_triad_step_f32\x00")
        assert v.static_audit_binary(str(clean_bin))["dynamic_allocations_detected"] == 0

        dirty_bin = tmp_path / "libdirty.bin"
        dirty_bin.write_bytes(b"HEADER\x00malloc@GLIBC_2.2.5\x00__rust_alloc\x00HeapAlloc\x00")
        res_dirty = v.static_audit_binary(str(dirty_bin))
        assert res_dirty["heap_allocations_detected" if "heap_allocations_detected" in res_dirty else "dynamic_allocations_detected"] == 3
        assert set(res_dirty["heap_allocators_imported"]) == {"__rust_alloc", "heapalloc", "malloc"}

        # 2. Minimal Mach-O 64-bit binary with LC_SYMTAB (defined _skew_triad_step_f32 + undefined _malloc)
        strtab = b"\x00_skew_triad_step_f32\x00_so_skew_tiebreaker_f32\x00_malloc\x00"
        nlist0 = struct.pack("<IBBHQ", 1, 0x0F, 1, 0, 0x1000)   # N_SECT | N_EXT defined
        nlist1 = struct.pack("<IBBHQ", 22, 0x0F, 1, 0, 0x1020)  # N_SECT | N_EXT defined
        nlist2 = struct.pack("<IBBHQ", 46, 0x01, 0, 0, 0)       # N_UNDF | N_EXT undefined (_malloc)
        symtab_bytes = nlist0 + nlist1 + nlist2
        hdr_sz = 32
        cmd_sz = 24
        sym_off = hdr_sz + cmd_sz
        str_off = sym_off + len(symtab_bytes)
        mach_hdr = struct.pack("<IIIIIIII", 0xFEEDFACF, 0x0100000C, 0, 6, 1, cmd_sz, 0, 0)
        lc_symtab = struct.pack("<IIIIII", 0x2, cmd_sz, sym_off, 3, str_off, len(strtab))
        macho_dirty = tmp_path / "libdirty_macho.dylib"
        macho_dirty.write_bytes(mach_hdr + lc_symtab + symtab_bytes + strtab)
        res_macho = v.static_audit_binary(str(macho_dirty))
        assert res_macho["dynamic_allocations_detected"] == 1
        assert res_macho["heap_allocators_imported"] == ["malloc"]
        assert "skew_triad_step_f32" in res_macho["stepping_symbols_verified"]
        assert "so_skew_tiebreaker_f32" in res_macho["domain_alias_symbols_verified"]

        # 3. Minimal ELF64 clean binary
        dynstr = b"\x00skew_triad_step_f32\x00so_skew_tiebreaker_f32\x00memcpy@GLIBC_2.14\x00"
        dynsym = (
            struct.pack("<IBBHQQ", 0, 0, 0, 0, 0, 0)
            + struct.pack("<IBBHQQ", 1, 0x12, 0, 1, 0x1000, 32)
            + struct.pack("<IBBHQQ", 21, 0x12, 0, 1, 0x1020, 32)
            + struct.pack("<IBBHQQ", 44, 0x10, 0, 0, 0, 0)
        )
        ehdr_size = 64
        dynstr_off = ehdr_size
        dynsym_off = dynstr_off + len(dynstr)
        shdr_off = dynsym_off + len(dynsym)
        sh_null = struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        sh_dynstr = struct.pack("<IIQQQQIIQQ", 1, 3, 0, 0, dynstr_off, len(dynstr), 0, 0, 1, 0)
        sh_dynsym = struct.pack("<IIQQQQIIQQ", 2, 11, 0, 0, dynsym_off, len(dynsym), 1, 0, 8, 24)
        ehdr = (
            b"\x7fELF\x02\x01\x01"
            + b"\x00" * 9
            + struct.pack("<HHIQQQIHHHHHH", 3, 62, 1, 0, 0, shdr_off, 0, 64, 0, 0, 64, 3, 0)
        )
        elf_clean = tmp_path / "libtriad_clean.so"
        elf_clean.write_bytes(ehdr + dynstr + dynsym + sh_null + sh_dynstr + sh_dynsym)
        res_elf = v.static_audit_binary(str(elf_clean))
        assert res_elf["dynamic_allocations_detected"] == 0
        assert "skew_triad_step_f32" in res_elf["stepping_symbols_verified"]
        assert "so_skew_tiebreaker_f32" in res_elf["domain_alias_symbols_verified"]

        # 4. PE32+ Win32 HeapAlloc import detection without pefile
        monkeypatch.setattr(v, "PEFILE_AVAILABLE", False)
        pe_buf = bytearray(1024)
        pe_buf[0:2] = b"MZ"
        struct.pack_into("<I", pe_buf, 0x3C, 0x80)
        pe_buf[0x80:0x84] = b"PE\x00\x00"
        struct.pack_into("<HHIIIHH", pe_buf, 0x84, 0x8664, 1, 0, 0, 0, 240, 0x2022)
        opt_off = 0x98
        struct.pack_into("<H", pe_buf, opt_off, 0x20B)
        struct.pack_into("<II", pe_buf, opt_off + 112 + 8, 0x200, 40)
        sec_off = opt_off + 240
        struct.pack_into("<IIII", pe_buf, sec_off + 8, 0x200, 0x200, 0x200, 0x200)
        struct.pack_into("<IIIII", pe_buf, 0x200, 0x230, 0, 0, 0x250, 0x230)
        struct.pack_into("<Q", pe_buf, 0x230, 0x260)
        pe_buf[0x260:0x26C] = b"\x25\x01HeapAlloc\x00"
        pe_dirty = tmp_path / "dirty_win32.dll"
        pe_dirty.write_bytes(bytes(pe_buf))
        res_pe = v.static_audit_binary(str(pe_dirty))
        assert res_pe["dynamic_allocations_detected"] == 1
        assert res_pe["heap_allocators_imported"] == ["heapalloc"]

        # 5. Fast 200,000-ref cache simulation parity (Rust kernel vs Python fallback) + --no-write
        if NATIVE_AVAILABLE:
            rust_kernel = v.build_or_load_rust_kernel()
            rec_nat = None
            if rust_kernel is not None:
                rec_nat = v.verify_bcm2712_arena(
                    num_references=200_000, output_path=str(tmp_path / "no_write.json"), write_output=False
                )
                assert not (tmp_path / "no_write.json").exists()

            monkeypatch.setattr(v, "build_or_load_rust_kernel", lambda: None)
            out_fb = tmp_path / "fb_200k.json"
            rec_fb = v.verify_bcm2712_arena(num_references=200_000, output_path=str(out_fb), write_output=True)
            assert out_fb.is_file()
            if rec_nat is not None:
                # At 200,000 <= 1,000,000 refs, Rust and Python simulators execute the EXACT same stream!
                assert rec_fb["arenas"]["triad_core"]["l1d"]["hits"] == rec_nat["arenas"]["triad_core"]["l1d"]["hits"]
                assert rec_fb["arenas"]["triad_core"]["l2"]["hits"] == rec_nat["arenas"]["triad_core"]["l2"]["hits"]
                assert rec_fb["arenas"]["triad_core"]["l3"]["misses"] == rec_nat["arenas"]["triad_core"]["l3"]["misses"]
