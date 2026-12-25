"""Black-box acceptance and unit tests for SVD compression & multi-res facial wrinkles (M2)."""
from __future__ import annotations

import ast
import json
import math
import re
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import rig
from engine.runtime import HEAD

MODEL_GLB = ROOT / "jobs/ce65837548b14182898c65143c742e58/model.glb"
CACHED_RIG_GLB = ROOT / "tmp/rig-z3vhx4lf/rig.glb"

BASE_REGION_IDS = (
    "01_forehead",
    "02_glabella",
    "03_nasal_bridge",
    "04_crows_feet",
    "05_lower_eyelid",
    "06_bunny_lines",
    "07_nasolabial",
    "08_perioral",
    "09_chin_dimpling",
    "10_labiomental",
)

CHANNEL_IDS = (
    "01_forehead",
    "02_glabella",
    "03_nasal_bridge",
    "04_crows_feet_L",
    "04_crows_feet_R",
    "05_lower_eyelid_L",
    "05_lower_eyelid_R",
    "06_bunny_lines_L",
    "06_bunny_lines_R",
    "07_nasolabial_L",
    "07_nasolabial_R",
    "08_perioral",
    "09_chin_dimpling",
    "10_labiomental",
)


def _rotation_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return Rz @ Ry @ Rx


def _blender_smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 == edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def _eval_simple_expression(expr: str, env: dict[str, float]) -> float:
    """Validate and evaluate a Blender Simple Expression string safely."""
    assert "^" not in expr, f"Invalid '^' operator in Blender Simple Expression: {expr}"
    # Validate AST contains only simple arithmetic/calls/names (no Python subscripts/lambdas/etc.)
    tree = ast.parse(expr, mode="eval")
    allowed_nodes = (
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Call,
        ast.Name,
        ast.Load,
        ast.Constant,
        ast.Add,
        ast.Sub,
        ast.Mult,
        ast.Div,
        ast.UAdd,
        ast.USub,
    )
    allowed_funcs = {
        "pow": pow,
        "exp": math.exp,
        "log": math.log,
        "tanh": math.tanh,
        "smoothstep": _blender_smoothstep,
        "clamp": lambda v, lo=0.0, hi=1.0: max(lo, min(hi, v)),
        "min": min,
        "max": max,
        "abs": abs,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "sqrt": math.sqrt,
        "floor": math.floor,
        "ceil": math.ceil,
        "round": round,
    }
    for node in ast.walk(tree):
        assert isinstance(node, allowed_nodes), f"Disallowed AST node {type(node).__name__} in {expr}"
        if isinstance(node, ast.Call):
            assert isinstance(node.func, ast.Name) and node.func.id in allowed_funcs, (
                f"Disallowed function in Simple Expression: {ast.dump(node.func)}"
            )
    scope = {**allowed_funcs, **env}
    return float(eval(compile(tree, "<simple_expr>", "eval"), {"__builtins__": {}}, scope))


def _region_map(doc: dict) -> dict[str, dict]:
    regions = doc.get("regions", doc.get("channels", {}))
    if isinstance(regions, list):
        return {entry["region_id"]: entry for entry in regions}
    return regions


def _eval_region_activation(entry: dict, ctrl_env: dict[str, float]) -> tuple[float, float]:
    env = dict(ctrl_env)
    for var_name, ctrl_name in entry.get("var_map", {}).items():
        env[var_name] = float(ctrl_env.get(ctrl_name, 0.0))
    act_expr = entry.get("activation_expr") or entry.get("compression_expr")
    act = _eval_simple_expression(act_expr, env)
    env["act"] = act
    env["A"] = act
    raw_w_expr = entry.get("raw_w_expr") or entry.get("comp_driver_expr")
    raw_w = _eval_simple_expression(raw_w_expr, env) if isinstance(raw_w_expr, str) else act
    return act, raw_w


def _collect_driver_expressions(obj) -> list[str]:
    exprs: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, str) and any(op in v for op in ("(", "+", "-", "*", "/")):
                if any(tok in k.lower() for tok in ("expr", "activation", "stretch", "driver", "raw_")):
                    exprs.append(v)
            else:
                exprs.extend(_collect_driver_expressions(v))
    elif isinstance(obj, list):
        for item in obj:
            exprs.extend(_collect_driver_expressions(item))
    return exprs


class TestSVDAndRegularization(unittest.TestCase):
    """Exact analytical checks for per-triangle SVD deformation and nematic regularization."""

    @classmethod
    def setUpClass(cls):
        from engine import face_wrinkles

        cls.fw = face_wrinkles

    def test_svd_pure_tangential_compression_in_3d_tilted_plane(self):
        # 2 triangles forming a square in local XY, rotated in 3D and translated
        v_local = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        )
        tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        R_rest = _rotation_matrix(0.35, -0.55, 0.25)
        R_def = _rotation_matrix(-0.20, 0.40, 0.70)

        # 20% contraction along local X, 0% along local Y
        S_local = np.diag([0.80, 1.00, 1.00])
        v_rest = (v_local @ R_rest.T) + np.array([0.05, 0.25, 0.10])
        v_def = ((v_local @ S_local.T) @ R_def.T) + np.array([-0.10, 0.15, 0.20])

        c, s, v_comp, crest_dir = self.fw.compute_triangle_deformation(v_rest, v_def, tris)
        self.assertEqual(c.shape, (2,))
        self.assertEqual(s.shape, (2,))
        self.assertEqual(v_comp.shape, (2, 3))
        self.assertEqual(crest_dir.shape, (2, 3))

        np.testing.assert_allclose(c, 0.20, atol=1e-5)
        np.testing.assert_allclose(s, 0.00, atol=1e-5)

        expected_comp = R_rest @ np.array([1.0, 0.0, 0.0])
        expected_crest = R_rest @ np.array([0.0, 1.0, 0.0])
        n_tri = R_rest @ np.array([0.0, 0.0, 1.0])

        for i in range(2):
            self.assertAlmostEqual(float(np.linalg.norm(v_comp[i])), 1.0, places=5)
            self.assertAlmostEqual(float(np.linalg.norm(crest_dir[i])), 1.0, places=5)
            self.assertGreater(abs(float(np.dot(v_comp[i], expected_comp))), 0.9999)
            self.assertGreater(abs(float(np.dot(crest_dir[i], expected_crest))), 0.9999)
            self.assertLess(abs(float(np.dot(v_comp[i], crest_dir[i]))), 1e-5)
            self.assertLess(abs(float(np.dot(crest_dir[i], n_tri))), 1e-5)

    def test_svd_combined_diagonal_compression_and_stretch(self):
        v_local = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        )
        tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
        R_rest = _rotation_matrix(0.2, 0.3, -0.4)

        # Contract 15% along (+1, +1)/sqrt(2), stretch 25% along (-1, +1)/sqrt(2)
        d_comp = np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0)
        d_str = np.array([-1.0, 1.0, 0.0]) / math.sqrt(2.0)
        S = 0.85 * np.outer(d_comp, d_comp) + 1.25 * np.outer(d_str, d_str) + np.outer([0, 0, 1], [0, 0, 1])

        v_rest = v_local @ R_rest.T
        v_def = (v_local @ S.T) @ R_rest.T

        c, s, v_comp, crest_dir = self.fw.compute_triangle_deformation(v_rest, v_def, tris)
        np.testing.assert_allclose(c, 0.15, atol=1e-5)
        np.testing.assert_allclose(s, 0.25, atol=1e-5)

        exp_comp_3d = R_rest @ d_comp
        exp_crest_3d = R_rest @ d_str
        for i in range(2):
            self.assertGreater(abs(float(np.dot(v_comp[i], exp_comp_3d))), 0.9999)
            self.assertGreater(abs(float(np.dot(crest_dir[i], exp_crest_3d))), 0.9999)

    def test_svd_rigid_motion_and_isotropic_stretch(self):
        v_local = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        tris = np.array([[0, 1, 2]], dtype=np.int32)
        R = _rotation_matrix(0.5, -0.3, 0.9)

        c_rigid, s_rigid, _, _ = self.fw.compute_triangle_deformation(
            v_local, (v_local @ R.T) + np.array([1.0, -2.0, 0.5]), tris
        )
        np.testing.assert_allclose(c_rigid, 0.0, atol=1e-6)
        np.testing.assert_allclose(s_rigid, 0.0, atol=1e-6)

        c_iso, s_iso, _, _ = self.fw.compute_triangle_deformation(v_local, v_local * 1.30, tris)
        np.testing.assert_allclose(c_iso, 0.0, atol=1e-6)
        np.testing.assert_allclose(s_iso, 0.30, atol=1e-5)

    def test_nematic_regularization_avoids_180_cancellation_and_reduces_variance(self):
        # Build 10x10 subdivided grid on a gently curved patch
        nx, ny = 11, 11
        xs = np.linspace(-0.05, 0.05, nx)
        ys = np.linspace(-0.05, 0.05, ny)
        gx, gy = np.meshgrid(xs, ys)
        gz = -0.5 * (gx**2 + gy**2)
        v_rest = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1).astype(np.float64)

        tris = []
        for j in range(ny - 1):
            for i in range(nx - 1):
                a = j * nx + i
                b = a + 1
                c = a + nx
                d = c + 1
                tris.append([a, b, d])
                tris.append([a, d, c])
        tris = np.array(tris, dtype=np.int32)

        # Triangle normals and local tangent projection of +Y
        e1 = v_rest[tris[:, 1]] - v_rest[tris[:, 0]]
        e2 = v_rest[tris[:, 2]] - v_rest[tris[:, 0]]
        normals = np.cross(e1, e2)
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)

        base_dir = np.tile(np.array([0.0, 1.0, 0.0]), (len(tris), 1))
        base_dir -= np.sum(base_dir * normals, axis=1, keepdims=True) * normals
        base_dir /= np.linalg.norm(base_dir, axis=1, keepdims=True)

        # Inject +/- 35 deg noise AND 50% 180-deg sign flips
        rng = np.random.default_rng(42)
        angles = rng.uniform(-math.radians(35.0), math.radians(35.0), size=len(tris))
        flips = rng.choice([-1.0, 1.0], size=len(tris))
        orth = np.cross(normals, base_dir)
        noisy = (
            np.cos(angles)[:, None] * base_dir + np.sin(angles)[:, None] * orth
        ) * flips[:, None]
        noisy /= np.linalg.norm(noisy, axis=1, keepdims=True)

        tri_weights = np.ones(len(tris), dtype=np.float64)
        smoothed = self.fw.regularize_crest_field(tris, v_rest, noisy, tri_weights, n_iters=25)

        self.assertEqual(smoothed.shape, (len(tris), 3))
        self.assertTrue(np.isfinite(smoothed).all())
        norms = np.linalg.norm(smoothed, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-4)
        # Tangent to each triangle
        self.assertLess(float(np.abs(np.sum(smoothed * normals, axis=1)).max()), 1e-2)

        # Neighbor nematic misalignment must drop sharply
        edge_to_tris: dict[tuple[int, int], list[int]] = {}
        for ti, tri in enumerate(tris.tolist()):
            for k in range(3):
                e = tuple(sorted((tri[k], tri[(k + 1) % 3])))
                edge_to_tris.setdefault(e, []).append(ti)
        adj_pairs = [pair for pair in edge_to_tris.values() if len(pair) == 2]
        raw_misalign = np.mean([1.0 - abs(float(np.dot(noisy[a], noisy[b]))) for a, b in adj_pairs])
        smooth_misalign = np.mean([1.0 - abs(float(np.dot(smoothed[a], smoothed[b]))) for a, b in adj_pairs])
        self.assertLess(smooth_misalign, 0.25 * raw_misalign)

        # Must recover global +Y alignment without 180-deg cancellation
        align_y = np.mean(np.abs(np.sum(smoothed * base_dir, axis=1)))
        self.assertGreater(align_y, 0.96)


class TestWrinkleRegionsAndBundle(unittest.TestCase):
    """End-to-end verification of 10 regions (14 channels), maps, drivers, and temporal filter."""

    @classmethod
    def setUpClass(cls):
        from engine import arkit_rig, face_wrinkles

        cls.fw = face_wrinkles
        cls.arkit_rig = arkit_rig
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls.tmp_path = Path(cls.tmpdir.name)

        if CACHED_RIG_GLB.is_file():
            cls.rig_glb = CACHED_RIG_GLB
        else:
            cls.rig_glb = cls.tmp_path / "rig.glb"
            rig.build(MODEL_GLB, cls.rig_glb, "face", include_wrinkles=False)

        cls.bundle_dir = cls.tmp_path / "wrinkle_bundle"
        cls.bundle_result = cls.fw.generate_wrinkle_bundle(cls.rig_glb, cls.bundle_dir)

        driver_path = cls.bundle_dir / "drivers/wrinkle_drivers.json"
        cls.driver_doc = json.loads(driver_path.read_text(encoding="utf-8"))

    @classmethod
    def tearDownClass(cls):
        cls.tmpdir.cleanup()

    def test_all_10_regions_and_14_channels_defined(self):
        region_ids = [r.id if hasattr(r, "id") else getattr(r, "region_id", str(r)) for r in self.fw.WRINKLE_REGIONS]
        for base in BASE_REGION_IDS:
            self.assertTrue(
                any(rid.startswith(base) for rid in region_ids),
                f"Missing region {base} in WRINKLE_REGIONS: {region_ids}",
            )

        # Check all 14 channel masks & displacement files exist
        mask_files = {p.stem: p for p in (self.bundle_dir / "masks").glob("mask_*.png")}
        disp_files = {p.stem: p for p in (self.bundle_dir / "textures").glob("disp_*.png")}
        for ch in CHANNEL_IDS:
            self.assertTrue(
                any(ch in k for k in mask_files),
                f"Missing mask PNG for channel {ch} in {sorted(mask_files)}",
            )
            self.assertTrue(
                any(ch in k for k in disp_files),
                f"Missing displacement PNG for channel {ch} in {sorted(disp_files)}",
            )

    def test_masks_packed_16bit_dimensions_nonempty_and_no_double_counting(self):
        packed_paths = [self.bundle_dir / f"masks/masks_packed_{i}.png" for i in range(4)]
        for p in packed_paths:
            self.assertTrue(p.is_file(), f"Missing packed mask {p}")

        total_region_mask = np.zeros((3072, 2048), dtype=np.float64)
        channel_coverages: list[tuple[int, int, float]] = []

        for idx, p in enumerate(packed_paths):
            img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
            self.assertIsNotNone(img, f"Failed to read {p}")
            self.assertEqual(img.dtype, np.uint16, f"{p.name} must be 16-bit uint16")
            self.assertEqual(img.shape, (3072, 2048, 4), f"{p.name} must be 2048x3072 RGBA")

            # OpenCV reads BGRA; channels 0..3 of packed image correspond to R,G,B,A
            rgba = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA).astype(np.float64) / 65535.0
            max_ch = 2 if idx == 3 else 4  # masks_packed_3 has [09, 10, sheen_mask, sss_thin_mask]
            for ch in range(max_ch):
                m = rgba[:, :, ch]
                active = int((m > 0.5).sum())
                channel_coverages.append((idx, ch, active))
                self.assertGreater(active, 100, f"Mask packed[{idx}].ch[{ch}] is empty ({active} px)")
                total_region_mask += m

        self.assertEqual(len(channel_coverages), 14)
        self.assertLessEqual(
            float(total_region_mask.max()),
            1.0 + 1e-4,
            f"Region masks sum exceeded 1.0: max={total_region_mask.max():.6f}",
        )

    def test_normals_roughness_cavity_16bit_dimensions_and_neutral_surround(self):
        for fname in ("normal_neutral.png", "normal_compression.png", "normal_stretch.png"):
            path = self.bundle_dir / "textures" / fname
            self.assertTrue(path.is_file(), f"Missing {path}")
            bgr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            self.assertIsNotNone(bgr)
            self.assertEqual(bgr.dtype, np.uint16, f"{fname} must be uint16")
            self.assertEqual(bgr.shape, (3072, 2048, 3), f"{fname} must be 2048x3072 RGB")

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float64) / 65535.0
            vec = rgb * 2.0 - 1.0
            norms = np.linalg.norm(vec, axis=2)
            self.assertTrue(np.isfinite(norms).all())
            self.assertLess(float(np.abs(norms - 1.0).max()), 0.05, f"Non-unit normals in {fname}")

        # Outside all active wrinkle masks, compression & stretch normals must be neutral (0.5, 0.5, 1.0)
        packed = [
            cv2.cvtColor(
                cv2.imread(str(self.bundle_dir / f"masks/masks_packed_{i}.png"), cv2.IMREAD_UNCHANGED),
                cv2.COLOR_BGRA2RGBA,
            ).astype(np.float64)
            / 65535.0
            for i in range(4)
        ]
        active_any = (
            packed[0].sum(axis=2) + packed[1].sum(axis=2) + packed[2].sum(axis=2) + packed[3][:, :, :2].sum(axis=2)
        ) > 1e-3
        inactive = ~active_any
        self.assertGreater(int(inactive.sum()), 100000)

        for fname in ("normal_compression.png", "normal_stretch.png"):
            rgb = (
                cv2.cvtColor(
                    cv2.imread(str(self.bundle_dir / "textures" / fname), cv2.IMREAD_UNCHANGED),
                    cv2.COLOR_BGR2RGB,
                ).astype(np.float64)
                / 65535.0
            )
            bg_rg_err = float(np.abs(rgb[inactive, :2] - 0.5).max())
            bg_b_min = float(rgb[inactive, 2].min())
            self.assertLess(bg_rg_err, 0.02, f"{fname} non-neutral R/G outside masks: {bg_rg_err:.4f}")
            self.assertGreater(bg_b_min, 0.98, f"{fname} non-neutral B outside masks: {bg_b_min:.4f}")

        n_comp_rgb = cv2.cvtColor(cv2.imread(str(self.bundle_dir / "textures/normal_compression.png"), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB).astype(np.float64) / 65535.0
        n_neut_rgb = cv2.cvtColor(cv2.imread(str(self.bundle_dir / "textures/normal_neutral.png"), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB).astype(np.float64) / 65535.0
        n_str_rgb = cv2.cvtColor(cv2.imread(str(self.bundle_dir / "textures/normal_stretch.png"), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGR2RGB).astype(np.float64) / 65535.0
        self.assertGreater(float(np.abs(n_comp_rgb - n_neut_rgb).mean()), 1e-4)
        self.assertGreater(float(np.abs(n_str_rgb - n_neut_rgb).mean()), 1e-4)

        for fname in ("roughness_delta.png", "cavity.png"):
            path = self.bundle_dir / "textures" / fname
            self.assertTrue(path.is_file(), f"Missing {path}")
            img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            self.assertIsNotNone(img)
            self.assertEqual(img.dtype, np.uint16, f"{fname} must be uint16")
            self.assertEqual(img.shape, (3072, 2048), f"{fname} must be 2048x3072 grayscale")
            self.assertGreater(float(img.max()) / 65535.0, 0.05, f"{fname} appears empty")

        low_keys_path = self.bundle_dir / "shape_keys/wrinkle_low_keys.npz"
        self.assertTrue(low_keys_path.is_file(), f"Missing {low_keys_path}")
        with np.load(low_keys_path, allow_pickle=False) as lk:
            self.assertEqual(len(lk["channels"]), 14)
            prim_deltas = lk["prim_deltas"]
            self.assertEqual(prim_deltas.shape[0], 14)
            self.assertTrue(np.isfinite(prim_deltas).all())
            for idx, ch_name in enumerate(lk["channels"].tolist()):
                self.assertGreater(float(np.linalg.norm(prim_deltas[idx], axis=1).max()), 1e-5, f"Empty low-freq delta {ch_name}")

    def test_displacement_maps_trough_and_shoulder_and_lr_asymmetry(self):
        disp_paths = sorted((self.bundle_dir / "textures").glob("disp_*.png"))
        mask_paths = sorted((self.bundle_dir / "masks").glob("mask_*.png"))
        self.assertGreaterEqual(len(disp_paths), 14)

        for ch in CHANNEL_IDS:
            disp_p = next(p for p in disp_paths if ch in p.stem)
            mask_p = next(p for p in mask_paths if ch in p.stem)
            disp_u16 = cv2.imread(str(disp_p), cv2.IMREAD_UNCHANGED)
            mask_u16 = cv2.imread(str(mask_p), cv2.IMREAD_UNCHANGED)
            self.assertEqual(disp_u16.dtype, np.uint16)
            self.assertEqual(disp_u16.shape, (3072, 2048))
            self.assertEqual(mask_u16.dtype, np.uint16)
            self.assertEqual(mask_u16.shape, (3072, 2048))

            disp = disp_u16.astype(np.float64) / 65535.0 - 0.5
            mask = mask_u16.astype(np.float64) / 65535.0

            # Zero displacement outside mask
            outside = mask < 1e-3
            self.assertLess(float(np.abs(disp[outside]).max()), 5e-4, f"Disp outside mask in {ch}")

            # Trough-and-shoulder profile inside mask: negative trough + softer positive shoulders
            inside = mask > 0.5
            trough_min = float(disp[inside].min())
            shoulder_max = float(disp[inside].max())
            self.assertLess(trough_min, -0.04, f"{ch} lacks negative central trough: {trough_min:.4f}")
            self.assertGreater(shoulder_max, 0.01, f"{ch} lacks positive raised shoulders: {shoulder_max:.4f}")
            self.assertGreater(
                abs(trough_min),
                shoulder_max,
                f"{ch} trough ({trough_min:.4f}) should be deeper than shoulder ({shoulder_max:.4f})",
            )

            # Anatomical orientation & multi-dimple regression checks
            if ch == "09_chin_dimpling":
                trough_mask = ((disp < -0.05) & inside).astype(np.uint8)
                n_labels, _ = cv2.connectedComponents(trough_mask)
                n_dimples = n_labels - 1  # exclude background label 0
                self.assertGreaterEqual(
                    n_dimples,
                    8,
                    f"09_chin_dimpling must retain >= 8 distinct negative dimple troughs, got {n_dimples}",
                )
            elif ch in ("01_forehead", "02_glabella", "05_lower_eyelid_L", "05_lower_eyelid_R"):
                gx = cv2.Sobel(disp.astype(np.float32), cv2.CV_64F, 1, 0, ksize=3)
                gy = cv2.Sobel(disp.astype(np.float32), cv2.CV_64F, 0, 1, ksize=3)
                mean_gx = float(np.abs(gx[inside]).mean())
                mean_gy = float(np.abs(gy[inside]).mean())
                if ch == "02_glabella":
                    self.assertGreater(
                        mean_gx,
                        1.2 * mean_gy,
                        f"02_glabella should have vertical '11' creases (|gx|={mean_gx:.5f} <= 1.2*|gy|={1.2 * mean_gy:.5f})",
                    )
                elif ch == "01_forehead":
                    self.assertGreater(
                        mean_gy,
                        1.3 * mean_gx,
                        f"01_forehead should have horizontal arches (|gy|={mean_gy:.5f} <= 1.3*|gx|={1.3 * mean_gx:.5f})",
                    )
                else:
                    self.assertGreater(
                        mean_gy,
                        1.2 * mean_gx,
                        f"{ch} should have horizontal crescent folds (|gy|={mean_gy:.5f} <= 1.2*|gx|={1.2 * mean_gx:.5f})",
                    )

        # Verify Left/Right asymmetry (non-mirror-identical organic patterns)
        for base in ("04_crows_feet", "05_lower_eyelid", "06_bunny_lines", "07_nasolabial"):
            disp_l = cv2.imread(str(next(p for p in disp_paths if f"{base}_L" in p.stem)), cv2.IMREAD_UNCHANGED)
            disp_r = cv2.imread(str(next(p for p in disp_paths if f"{base}_R" in p.stem)), cv2.IMREAD_UNCHANGED)
            dl = disp_l.astype(np.float64) / 65535.0 - 0.5
            dr_flipped = np.fliplr(disp_r.astype(np.float64) / 65535.0 - 0.5)
            active = (np.abs(dl) > 1e-3) | (np.abs(dr_flipped) > 1e-3)
            self.assertTrue(np.any(active))
            mean_asym = float(np.abs(dl[active] - dr_flipped[active]).mean())
            self.assertGreater(
                mean_asym,
                1e-3,
                f"Bilateral {base} is mirror-symmetric instead of organically asymmetric ({mean_asym:.6f})",
            )

    def test_smoothstep_compression_calibration_and_intensity_progression(self):
        # Verify calibrate_compression_thresholds directly on template + solved ARKit deltas
        with np.load(HEAD, allow_pickle=False) as ref:
            v_rest = ref["template_vertex_positions"].astype(np.float64)
            tris = ref["triangles"].astype(np.int32)
            groups = dict(zip(ref["vertex_group_names"].tolist(), ref["vertex_groups"] > 0.5))

        arkit_deltas = self.arkit_rig.solve_arkit_basis(HEAD)

        # Verify driver calibration values satisfy 0 < c_start < c_full <= c_p90 (or calibrated threshold onset)
        regions_meta = _region_map(self.driver_doc)
        found_channels = 0
        for ch in CHANNEL_IDS:
            if ch in regions_meta:
                entry = regions_meta[ch]
                found_channels += 1
                c_start = float(entry["c_start"])
                c_full = float(entry["c_full"])
                self.assertGreater(c_start, 0.0, f"{ch} c_start must be > 0")
                self.assertGreater(c_full, c_start, f"{ch} c_full must be > c_start")
                if "c_p90" in entry:
                    self.assertLessEqual(
                        c_full,
                        float(entry["c_p90"]) + 1e-6,
                        f"{ch} c_full ({c_full}) exceeds c_p90 ({entry['c_p90']})",
                    )
                c_ref = float(entry.get("c_ref", c_full * 1.1))
                # Verify thresholded w = smoothstep(c_start, c_full, c_ref * A) * A across 0/25/50/75/100%
                ws = [_blender_smoothstep(c_start, c_full, c_ref * a) * a for a in (0.0, 0.25, 0.50, 0.75, 1.0)]
                self.assertEqual(ws[0], 0.0)
                self.assertGreater(ws[4], ws[3])
                self.assertGreater(ws[3], ws[2])
                self.assertGreaterEqual(ws[2], ws[1])
                self.assertLess(ws[1] / max(ws[4], 1e-9), 0.25, f"{ch} lacks non-linear threshold gating at 25%")
        self.assertEqual(found_channels, 14, "Expected 14 calibrated channels in wrinkle_drivers.json")

        # Also smoke-test calibrate_compression_thresholds function signature if callable with simple masks
        skin = groups["skin"]
        sample_masks = {
            "01_forehead": (skin & groups["forehead_region"]).astype(np.float64),
            "02_glabella": (skin & (groups["middle_brow_region"] | groups["left_brow_region"] | groups["right_brow_region"])).astype(np.float64),
        }
        cal = self.fw.calibrate_compression_thresholds(v_rest, arkit_deltas, tris, sample_masks)
        self.assertIn("02_glabella", cal)
        glab = cal["02_glabella"]
        self.assertGreater(glab["c_full"], glab["c_start"])
        if "c_p90" in glab:
            self.assertLessEqual(glab["c_full"], glab["c_p90"] + 1e-6)

    def test_driver_definitions_simple_expressions_and_antagonist_gating(self):
        doc = self.driver_doc
        doc_from_fn = self.fw.build_driver_definitions()
        self.assertIsInstance(doc_from_fn, dict)

        # Verify zero '^' power operator anywhere in serialized driver definitions
        raw_text = json.dumps(doc)
        self.assertNotIn("^", raw_text, "Blender Simple Expressions forbid '^'; must use pow(...)")

        exprs = _collect_driver_expressions(doc)
        self.assertGreaterEqual(len(exprs), 14)

        zero_env = {ctrl: 0.0 for ctrl in self.arkit_rig.ARKIT_CONTROLS}
        full_env = {ctrl: 1.0 for ctrl in self.arkit_rig.ARKIT_CONTROLS}
        regions_meta = _region_map(doc)

        # Check every expression evaluates cleanly at 0.0 and stays bounded [0, 1] at 1.0
        for ch in CHANNEL_IDS:
            entry = regions_meta[ch]
            act0, raw_w0 = _eval_region_activation(entry, zero_env)
            self.assertAlmostEqual(act0, 0.0, places=6, msg=f"{ch}.activation non-zero at rest")
            self.assertAlmostEqual(raw_w0, 0.0, places=6, msg=f"{ch}.raw_w non-zero at rest")
            act1, raw_w1 = _eval_region_activation(entry, full_env)
            self.assertGreaterEqual(act1, 0.0)
            self.assertLessEqual(act1, 1.0, f"{ch}.activation exceeded 1.0 at full env")
            self.assertGreaterEqual(raw_w1, 0.0)
            self.assertLessEqual(raw_w1, 1.0, f"{ch}.raw_w exceeded 1.0 at full env")
            if isinstance(entry.get("stretch_expr"), str):
                s_env = {**zero_env, **{k: float(zero_env.get(v, 0.0)) for k, v in entry.get("var_map", {}).items()}}
                s0 = _eval_simple_expression(entry["stretch_expr"], s_env)
                self.assertAlmostEqual(s0, 0.0, places=6, msg=f"{ch}.stretch_expr non-zero at rest")
                s1 = _eval_simple_expression(entry["stretch_expr"], full_env)
                self.assertGreaterEqual(s1, 0.0)
                self.assertLessEqual(s1, 1.0, f"{ch}.stretch_expr exceeded 1.0 at full env")

        # Antagonist gating on 02_glabella: browDown gated by opposing browInnerUp / browOuterUp*
        glab = regions_meta["02_glabella"]
        frown_only = {**zero_env, "browDownLeft": 1.0, "browDownRight": 1.0}
        frown_with_raise = {**frown_only, "browInnerUp": 1.0}
        a_frown, w_frown = _eval_region_activation(glab, frown_only)
        a_antag, w_antag = _eval_region_activation(glab, frown_with_raise)
        self.assertGreater(a_frown, 0.5, f"02_glabella failed to activate on browDown: {a_frown}")
        self.assertGreater(w_frown, 0.5, f"02_glabella raw_w failed on browDown: {w_frown}")
        self.assertGreater(
            a_frown,
            2.5 * max(a_antag, 1e-6),
            f"02_glabella lacked antagonist suppression by browInnerUp: frown={a_frown}, with_raise={a_antag}",
        )
        self.assertGreater(
            w_frown,
            4.0 * max(w_antag, 1e-6),
            f"02_glabella raw_w lacked antagonist suppression: frown={w_frown}, with_raise={w_antag}",
        )

        # L/R independence on bilateral channels
        for ch_l, ch_r, ctrl_l in (
            ("04_crows_feet_L", "04_crows_feet_R", "eyeSquintLeft"),
            ("05_lower_eyelid_L", "05_lower_eyelid_R", "eyeSquintLeft"),
            ("06_bunny_lines_L", "06_bunny_lines_R", "noseSneerLeft"),
            ("07_nasolabial_L", "07_nasolabial_R", "mouthSmileLeft"),
        ):
            env = {**zero_env, ctrl_l: 1.0}
            val_l, _ = _eval_region_activation(regions_meta[ch_l], env)
            val_r, _ = _eval_region_activation(regions_meta[ch_r], env)
            self.assertGreater(val_l, 0.3, f"{ch_l} did not activate on {ctrl_l}=1")
            self.assertAlmostEqual(val_r, 0.0, places=5, msg=f"{ch_r} leaked from {ctrl_l}=1: {val_r}")

    def test_temporal_filter_attack_release_monotonicity_and_smoothing(self):
        tf = self.fw.WrinkleTemporalFilter(tau_attack=0.045, tau_release=0.085)
        dt = 1.0 / 24.0

        def step_one(x: float) -> float:
            if hasattr(tf, "step"):
                return float(tf.step(x, dt))
            if hasattr(tf, "update"):
                return float(tf.update(x, dt))
            return float(tf(x, dt))

        # Step up: 24 frames of 1.0 -> monotonically increasing in (0, 1]
        rise = [step_one(1.0) for _ in range(24)]
        self.assertGreater(rise[0], 0.0)
        self.assertLess(rise[0], 1.0)
        self.assertTrue(all(rise[i] < rise[i + 1] for i in range(len(rise) - 1)), "Attack phase not monotonic")
        self.assertGreater(rise[-1], 0.99)

        # Step down: 24 frames of 0.0 -> monotonically decreasing in [0, 1)
        fall = [step_one(0.0) for _ in range(24)]
        self.assertTrue(all(fall[i] > fall[i + 1] for i in range(len(fall) - 1)), "Release phase not monotonic")
        self.assertLess(fall[-1], 0.01)

        # Attack faster than release (tau_attack=0.045 < tau_release=0.085)
        self.assertGreater(rise[0], 1.0 - fall[0], "Attack should respond faster than release")

        # Rapid blink / jitter sequence: output remains bounded [0, 1] and smoother than input
        tf_rapid = self.fw.WrinkleTemporalFilter(tau_attack=0.045, tau_release=0.085)
        seq = [0.0, 1.0, 0.0, 1.0, 0.0, 0.8, 0.2, 0.9, 0.0]
        if hasattr(tf_rapid, "filter_sequence"):
            out = list(tf_rapid.filter_sequence(seq, dt))
        else:
            out = []
            for x in seq:
                if hasattr(tf_rapid, "step"):
                    out.append(float(tf_rapid.step(x, dt)))
                elif hasattr(tf_rapid, "update"):
                    out.append(float(tf_rapid.update(x, dt)))
                else:
                    out.append(float(tf_rapid(x, dt)))

        self.assertEqual(len(out), len(seq))
        self.assertTrue(all(0.0 <= y <= 1.0 for y in out))
        in_tv = sum(abs(seq[i + 1] - seq[i]) for i in range(len(seq) - 1))
        out_tv = sum(abs(out[i + 1] - out[i]) for i in range(len(out) - 1))
        self.assertLess(out_tv, 0.75 * in_tv, "Temporal filter did not smooth rapid oscillations")

        # Frame-jump and backwards-scrub snap in stateful update()
        tf_jump = self.fw.WrinkleTemporalFilter(tau_attack=0.045, tau_release=0.085)
        self.assertAlmostEqual(tf_jump.update({"02_glabella": 0.0}, frame=1, fps=24.0)["02_glabella"], 0.0)
        y2 = tf_jump.update({"02_glabella": 1.0}, frame=2, fps=24.0)["02_glabella"]
        self.assertLess(y2, 0.9, "Sequential frame should be smoothed, not snapped")
        y_jump = tf_jump.update({"02_glabella": 0.85}, frame=10, fps=24.0)["02_glabella"]
        self.assertAlmostEqual(y_jump, 0.85, places=6, msg="Frame jump did not snap output")
        y_back = tf_jump.update({"02_glabella": 0.15}, frame=4, fps=24.0)["02_glabella"]
        self.assertAlmostEqual(y_back, 0.15, places=6, msg="Backward scrub did not snap output")


if __name__ == "__main__":
    unittest.main()
