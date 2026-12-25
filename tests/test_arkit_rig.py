"""Acceptance and regression tests for Studio face rigging & ARKit controls (M1)."""

import copy
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import rig, rig_delivery  # noqa: E402
from engine.runtime import SHAPES as MODELS  # noqa: E402


MODEL_GLB = ROOT / "jobs" / "ce65837548b14182898c65143c742e58" / "model.glb"
RIG_GLB = ROOT / "tmp" / "rig-z3vhx4lf" / "rig.glb"
HEAD_NPZ = MODELS / "gnm_head.npz"

REQUIRED_ARKIT_CONTROLS = (
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "browDownLeft",
    "browDownRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "cheekSquintLeft",
    "cheekSquintRight",
    "noseSneerLeft",
    "noseSneerRight",
    "jawOpen",
    "mouthClose",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthPucker",
    "mouthFunnel",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthShrugLower",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthStretchLeft",
    "mouthStretchRight",
)


class TestStudioBackwardCompatibility(unittest.TestCase):
    """Verify engine.rig.build preserves Studio's 383+253 GLB & compact_views contract."""

    def test_rig_build_face_preserves_studio_contract_and_compact_views(self):
        self.assertTrue(MODEL_GLB.is_file(), f"Missing reference asset: {MODEL_GLB}")
        with tempfile.TemporaryDirectory() as tmpdir:
            out_glb = Path(tmpdir) / "face_rig.glb"
            res = rig.build(MODEL_GLB, out_glb, "face", include_wrinkles=False)
            self.assertIsNone(res)
            self.assertTrue(out_glb.is_file())
            self.assertFalse((Path(tmpdir) / "face_rig_wrinkle_rig").exists())

            with out_glb.open("rb") as fp:
                doc, origin = rig_delivery.read_header(fp)
                gnm = doc["extras"]["gnm"]
                self.assertEqual(gnm["version"], 1)
                self.assertEqual(gnm["mode"], "face")
                self.assertEqual(gnm["expressionCount"], 383)
                self.assertEqual(gnm["nativeCount"], 17821)
                for key in ("maps", "groups", "groupNames", "parts", "controlWeights", "jointIdentity", "fittedJointIdentity"):
                    self.assertIn(key, gnm)

                self.assertEqual(len(doc["meshes"]), 4)
                for mesh in doc["meshes"]:
                    target_names = mesh["extras"]["targetNames"]
                    self.assertEqual(len(target_names), 636)
                    self.assertEqual(len(set(target_names)), 636)
                    self.assertEqual(len(mesh["weights"]), 636)
                    self.assertTrue(all(w == 0 for w in mesh["weights"]))

                # Verify rig_delivery.compact_views and portable_chunks run cleanly.
                doc_copy = copy.deepcopy(doc)
                gnm_copy = copy.deepcopy(gnm)
                ranges = rig_delivery.compact_views(doc_copy, gnm_copy)
                self.assertGreater(len(ranges), 0)

                chunks = list(rig_delivery.portable_chunks(fp, copy.deepcopy(doc), origin, None))
                portable_bytes = b"".join(chunks)
                self.assertGreater(len(portable_bytes), 1024)
                self.assertEqual(portable_bytes[:4], b"glTF")

    def test_rig_build_face_includes_wrinkle_rig_by_default(self):
        self.assertTrue(MODEL_GLB.is_file(), f"Missing reference asset: {MODEL_GLB}")
        with tempfile.TemporaryDirectory() as tmpdir:
            out_glb = Path(tmpdir) / "face_rig.glb"
            result = rig.build(MODEL_GLB, out_glb, "face")
            self.assertIsInstance(result, dict)
            default_dir = Path(tmpdir) / "face_rig_wrinkle_rig"
            self.assertEqual(Path(result["out_dir"]), default_dir)
            self.assertTrue((default_dir / "head_wrinkle_rig.blend").is_file())
            self.assertTrue((default_dir / "manifest.json").is_file())
            self.assertTrue((default_dir / "drivers" / "wrinkle_drivers.json").is_file())
            self.assertTrue((default_dir / "shape_keys" / "wrinkle_low_keys.npz").is_file())

            fake_result = {"file": "GNM-Face-Rig-test0000-model-deadbeef0000.glb"}
            blend_dest, wrinkle_zip = rig_delivery.wrinkle_targets(fake_result)
            try:
                self.assertIsNone(rig_delivery.deliver_wrinkle_rig(fake_result, None, "reveal"))
                exported = rig_delivery.deliver_wrinkle_rig(fake_result, default_dir, "export")
                self.assertIsNotNone(exported)
                self.assertTrue(blend_dest.is_file())
                self.assertTrue(wrinkle_zip.is_file())
                revealed = rig_delivery.deliver_wrinkle_rig(fake_result, None, "reveal")
                self.assertEqual(revealed["file"], exported["file"])
                self.assertEqual(revealed["bundle"]["file"], exported["bundle"]["file"])
            finally:
                blend_dest.unlink(missing_ok=True)
                wrinkle_zip.unlink(missing_ok=True)

    def test_body_mode_rejects_wrinkle_out(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            dst = Path(tmpdir) / "body_rig.glb"
            with self.assertRaises(ValueError):
                rig.build(MODEL_GLB, dst, "body", wrinkle_out=Path(tmpdir) / "wrinkle_out")
            with self.assertRaises(ValueError):
                rig.build(MODEL_GLB, dst, "body", include_wrinkles=True)
            with self.assertRaises(ValueError):
                rig.build(MODEL_GLB, dst, "face", wrinkle_out=Path(tmpdir) / "wrinkle_out", include_wrinkles=False)


class TestArkitRig(unittest.TestCase):
    """Verify engine/arkit_rig.py biomechanical & geometric invariants."""

    @classmethod
    def setUpClass(cls):
        from engine import arkit_rig  # noqa: E402

        cls.arkit_rig = arkit_rig
        cls.deltas = arkit_rig.solve_arkit_basis(HEAD_NPZ)
        with np.load(HEAD_NPZ, allow_pickle=False) as ref:
            cls.pos = ref["template_vertex_positions"].astype(np.float64)
            cls.tris = ref["triangles"]
            names = ref["vertex_group_names"].tolist()
            vg = ref["vertex_groups"] > 0.5
            cls.groups = dict(zip(names, vg))

    def test_arkit_controls_complete_and_unique(self):
        controls = self.arkit_rig.ARKIT_CONTROLS
        self.assertEqual(len(controls), len(set(controls)), "Duplicate ARKit control names")
        for req in REQUIRED_ARKIT_CONTROLS:
            self.assertIn(req, controls, f"Missing required ARKit control: {req}")

    def test_deltas_shape_dtype_finite_and_rest_invariance(self):
        for name in self.arkit_rig.ARKIT_CONTROLS:
            self.assertIn(name, self.deltas, f"Missing solved basis for {name}")
            d = self.deltas[name]
            self.assertEqual(d.shape, (17821, 3))
            self.assertEqual(d.dtype, np.float32)
            self.assertTrue(np.isfinite(d).all(), f"Non-finite values in {name}")
            max_disp = float(np.linalg.norm(d, axis=1).max())
            self.assertGreater(max_disp, 1e-4, f"{name} produced near-zero motion")
            self.assertLessEqual(max_disp, 0.04, f"{name} produced implausibly large motion ({max_disp:.4f} m)")

        # 0% activation rest invariance across all controls
        zero_weights = {name: 0.0 for name in self.arkit_rig.ARKIT_CONTROLS}
        accum = np.zeros_like(self.pos, dtype=np.float32)
        for name, w in zero_weights.items():
            accum += w * self.deltas[name]
        self.assertEqual(float(np.abs(accum).max()), 0.0)

    def test_lr_asymmetry_and_region_isolation_on_skin(self):
        g = self.groups
        skin = g["skin"]
        strict_right_skin = skin & g["right"] & (~g["left"]) & (self.pos[:, 0] < -0.005)
        strict_left_skin = skin & g["left"] & (~g["right"]) & (self.pos[:, 0] > 0.005)
        self.assertGreater(strict_right_skin.sum(), 1000)
        self.assertGreater(strict_left_skin.sum(), 1000)

        for name in self.arkit_rig.ARKIT_CONTROLS:
            d = self.deltas[name]
            if name.endswith("Left"):
                leak = float(np.linalg.norm(d[strict_right_skin], axis=1).max())
                self.assertLessEqual(leak, 1e-7, f"{name} leaked onto right skin: {leak}")
            elif name.endswith("Right"):
                leak = float(np.linalg.norm(d[strict_left_skin], axis=1).max())
                self.assertLessEqual(leak, 1e-7, f"{name} leaked onto left skin: {leak}")

        # Cross-region isolation: brow controls must not move chin/lower lip; jawOpen must not move forehead
        chin_mask = skin & (g["chin_region"] | g["lower_lip_region"])
        forehead_mask = skin & g["forehead_region"] & (self.pos[:, 1] > 0.320)
        for brow_ctrl in ("browInnerUp", "browOuterUpLeft", "browOuterUpRight", "browDownLeft", "browDownRight"):
            chin_leak = float(np.linalg.norm(self.deltas[brow_ctrl][chin_mask], axis=1).max())
            self.assertLessEqual(chin_leak, 1e-7, f"{brow_ctrl} leaked onto chin/lower lip: {chin_leak}")
        forehead_leak = float(np.linalg.norm(self.deltas["jawOpen"][forehead_mask], axis=1).max())
        self.assertLessEqual(forehead_leak, 1e-7, f"jawOpen leaked onto forehead: {forehead_leak}")

    def test_mouth_tracks_jaw_open_and_remap(self):
        g = self.groups
        jaw = self.deltas["jawOpen"]
        lower_teeth_gums = g["lower_teeth_and_gums"]
        tongue = g["tongue"]
        self.assertGreater(lower_teeth_gums.sum(), 100)
        self.assertGreater(tongue.sum(), 100)

        lower_disp = np.linalg.norm(jaw[lower_teeth_gums], axis=1)
        tongue_disp = np.linalg.norm(jaw[tongue], axis=1)
        self.assertGreater(float(lower_disp.max()), 0.005, "Lower teeth/gums frozen during jawOpen")
        self.assertGreater(float(tongue_disp.max()), 0.005, "Tongue frozen during jawOpen")
        self.assertLess(float(jaw[lower_teeth_gums, 1].mean()), -0.002, "Lower teeth/gums did not drop (-Y) with jawOpen")

        mouth_internal = g["teeth"] | g["tongue"] | g["gums"]
        lips = g["upper_lip"] | g["lower_lip"]
        for ctrl in ("jawOpen", "mouthSmileLeft", "mouthFunnel", "mouthPucker"):
            d_ctrl = self.deltas[ctrl]
            self.assertGreater(float(np.linalg.norm(d_ctrl[lips], axis=1).max()), 5e-4, f"{ctrl} did not move lips")
            self.assertGreater(float(np.linalg.norm(d_ctrl[mouth_internal], axis=1).max()), 2e-4, f"{ctrl} zeroed Mouth")

        # Verify remap_arkit_to_primitive on a real rigged GLB if available
        src_glb = RIG_GLB if RIG_GLB.is_file() else None
        if src_glb is not None:
            pack = rig.Pack(src_glb)
            gnm = pack.doc["extras"]["gnm"]
            mouth_prim = pack.doc["meshes"][3]["primitives"][0]
            pos_key = mouth_prim["attributes"]["POSITION"]
            # maps values are bufferView indices into pack.data
            bv_idx = gnm["maps"].get(str(pos_key), gnm["maps"].get(pos_key))
            bv = pack.doc["bufferViews"][bv_idx]
            off = bv.get("byteOffset", 0)
            remap = np.frombuffer(pack.data, dtype="<u2", count=bv["byteLength"] // 2, offset=off).copy()
            remapped = self.arkit_rig.remap_arkit_to_primitive(self.deltas, remap)
            self.assertEqual(remapped["jawOpen"].shape, (len(remap), 3))
            self.assertGreater(float(np.linalg.norm(remapped["jawOpen"], axis=1).max()), 0.005)

    def test_eye_blink_maintains_cornea_clearance(self):
        g = self.groups
        for side, ctrl in (("left", "eyeBlinkLeft"), ("right", "eyeBlinkRight")):
            cornea_mask = g["eye_exteriors"] & g[f"{side}_eye"]
            cornea_tris = self.tris[cornea_mask[self.tris].all(1)]
            cornea_mesh = trimesh.Trimesh(vertices=self.pos, faces=cornea_tris, process=False)
            self.assertTrue(cornea_mesh.is_watertight)

            orb_idx = np.flatnonzero(g["skin"] & g[f"{side}_orbital_region"])
            delta_orb = self.deltas[ctrl][orb_idx].astype(np.float64)
            # Confirm upper lid actually moves meaningfully during blink
            self.assertGreater(float(np.linalg.norm(delta_orb, axis=1).max()), 0.002, f"{ctrl} did not move eyelid")

            # Compute rest signed clearance outside Corneal surface (outward normals)
            rest_pts = self.pos[orb_idx]
            closest0, _, tid0 = trimesh.proximity.closest_point(cornea_mesh, rest_pts)
            signed0 = np.einsum("ij,ij->i", rest_pts - closest0, cornea_mesh.face_normals[tid0])

            rest_outside = signed0 >= 0.0
            self.assertGreater(int(rest_outside.sum()), 50)
            check_mask = rest_outside | (np.linalg.norm(delta_orb, axis=1) > 2e-4)

            for t in (0.25, 0.5, 0.75, 1.0):
                deformed_pts = rest_pts[check_mask] + t * delta_orb[check_mask]
                closest, _, tid = trimesh.proximity.closest_point(cornea_mesh, deformed_pts)
                signed = np.einsum("ij,ij->i", deformed_pts - closest, cornea_mesh.face_normals[tid])
                floor_per_v = np.minimum(0.0, signed0[check_mask]) - 5e-5
                worst_violation = float((signed - floor_per_v).min())
                self.assertGreaterEqual(
                    worst_violation,
                    0.0,
                    f"{ctrl} at t={t} penetrated Corneal surface (violation={worst_violation:.6f} m)",
                )


if __name__ == "__main__":
    unittest.main()
