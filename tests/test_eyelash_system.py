"""Unit and integration tests for Anatomical Eyelash Attachment, Deformation Transfer,
Blink Collision Solver, Character-Specific Distribution, and GLB Export."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import eye_pipeline, eye_reconstruction, eyelash_system, eyelid_anatomy, rig, rig_delivery  # noqa: E402
from engine.runtime import HEAD  # noqa: E402


class TestAnatomicalEyelashSystem(unittest.TestCase):
    """Verify per-strand barycentric attachment, rotation transport, collision, and GLB export."""

    @classmethod
    def setUpClass(cls):
        with np.load(HEAD, allow_pickle=False) as ref:
            cls.template_m = ref["template_vertex_positions"].astype(np.float32)
            cls.eb = ref["expression_basis"].astype(np.float64)
        cls.fits = eye_reconstruction.fit_character_eyes(cls.template_m, job_dir=None)
        cls.refined_m, _ = eye_reconstruction.refine_eyeball_and_cornea_geometry(cls.template_m, cls.fits)
        cls.lid_sys = eyelid_anatomy.build_eyelid_deformation_system(cls.refined_m, cls.fits)
        cls.proxies = cls.lid_sys["proxies"]
        cls.lash_rig = eyelash_system.build_anatomical_eyelash_rig(
            cls.refined_m, cls.fits, cls.proxies, job_dir=None
        )

    def test_barycentric_root_attachment_and_anatomical_variation(self):
        lr = self.lash_rig
        self.assertGreater(lr.num_strands, 200)
        # Every strand barycentric weight sums strictly to 1.0 and is non-negative
        self.assertTrue(np.all(lr.strand_bary >= -1e-7))
        self.assertTrue(np.allclose(lr.strand_bary.sum(axis=1), 1.0, atol=1e-6))
        # Upper lashes vary organically in length (shorter medially, longer central-laterally!)
        up_m = lr.strand_is_upper & (lr.strand_side == 0)
        u_vals = lr.strand_u_margin[up_m]
        l_vals = lr.strand_length_mm[up_m]
        medial_len = float(l_vals[u_vals < 0.20].mean())
        central_lat_len = float(l_vals[(u_vals > 0.45) & (u_vals < 0.85)].mean())
        self.assertGreater(central_lat_len, medial_len * 1.25)
        # LOD1 subset exists and keeps ~45-85% of strands
        lod_frac = float(lr.strand_lod_keep.mean())
        self.assertGreater(lod_frac, 0.40)
        self.assertLess(lod_frac, 0.90)

    def test_deformation_transfer_across_all_9_validation_poses(self):
        """Root drift < 0.1 mm, zero eyeball penetration, zero flips, < 1% length change across all 9 poses."""
        lr = self.lash_rig
        ed = self.lid_sys["eyelid_deltas_m"]
        pdata = json.loads((ROOT / "presets" / "expressions.json").read_text("utf-8"))
        presets = {p["id"]: np.asarray(p["weights"], dtype=np.float64) for p in pdata["presets"]}
        smile_m = np.tensordot(presets["smile"], self.eb, axes=(0, 0)).astype(np.float32)

        def _curved_blink(tl: float, tr: float) -> np.ndarray:
            return (
                tl * (ed["eyelidBlinkUpperLeft"] + ed["eyelidBlinkLowerLeft"])
                + (4.0 * tl * (1.0 - tl)) * ed["eyelidBlinkArcLeft"]
                + tr * (ed["eyelidBlinkUpperRight"] + ed["eyelidBlinkLowerRight"])
                + (4.0 * tr * (1.0 - tr)) * ed["eyelidBlinkArcRight"]
            )

        poses = {
            "neutral": (self.refined_m, None),
            "partial_blink": (self.refined_m + _curved_blink(0.5, 0.5), None),
            "full_blink": (self.refined_m + _curved_blink(1.0, 1.0), None),
            "squint": (self.refined_m + ed["eyelidSquintTightenLeft"] + ed["eyelidSquintTightenRight"], None),
            "upward_gaze": (self.refined_m + ed["eyelidGazeUpLeft"] + ed["eyelidGazeUpRight"], {s: self.proxies[s].rotated_axis(-20.0, 0.0) for s in ("left", "right")}),
            "downward_gaze": (self.refined_m + ed["eyelidGazeDownLeft"] + ed["eyelidGazeDownRight"], {s: self.proxies[s].rotated_axis(22.0, 0.0) for s in ("left", "right")}),
            "lateral_gaze": (self.refined_m, {s: self.proxies[s].rotated_axis(0.0, 24.0) for s in ("left", "right")}),
            "genuine_smile": (self.refined_m + smile_m + 0.35 * (ed["eyelidSquintTightenLeft"] + ed["eyelidSquintTightenRight"]), None),
            "asymmetric_wink": (self.refined_m + _curved_blink(1.0, 0.05), None),
        }

        for pname, (def_head, g_axes) in poses.items():
            _, _, m = eyelash_system.evaluate_lashes_on_deformed_head(
                lr, self.refined_m, def_head, self.proxies, gaze_axes=g_axes
            )
            self.assertLess(m["lash_root_drift_mm"], 0.1, f"{pname} exceeded 0.1 mm root drift: {m}")
            self.assertLessEqual(m["eyeball_penetration_mm"], 0.01, f"{pname} penetrated eyeball: {m}")
            self.assertLessEqual(m["max_frame_rotation_deg"], 68.5, f"{pname} flipped frame: {m}")
            self.assertLess(m["max_lash_length_change_pct"], 0.5, f"{pname} changed lash length: {m}")

    def test_character_specific_lash_individuality(self):
        """Different characters (Male Example A vs Female Example C) must NOT receive identical lashes."""
        qa_a = ROOT / "qa" / "face" / "example_a"
        qa_c = ROOT / "qa" / "face" / "example_c"
        if not (qa_a.is_dir() and qa_c.is_dir()):
            self.skipTest("Requires qa/face/example_a and example_c")
        fits_a = eye_reconstruction.fit_character_eyes(self.template_m, job_dir=qa_a)
        fits_c = eye_reconstruction.fit_character_eyes(self.template_m, job_dir=qa_c)
        prof_a, _ = eyelash_system.audit_and_fit_character_lashes(fits_a, job_dir=qa_a)
        prof_c, _ = eyelash_system.audit_and_fit_character_lashes(fits_c, job_dir=qa_c)
        # Female Example C has detected eyeliner & longer/denser lashes than Male Example A!
        self.assertGreater(prof_c.eyeliner_detected, prof_a.eyeliner_detected)
        self.assertGreater(prof_c.upper_length_mm, prof_a.upper_length_mm)

    def test_exported_glb_transfers_rotation_transported_lash_morphs(self):
        job_blue = ROOT / "jobs" / "78a89d316e684326976ed77f4ba34951"
        if not job_blue.is_dir():
            self.skipTest(f"Missing {job_blue}")
        with tempfile.TemporaryDirectory() as td:
            jcopy = Path(td) / "job_blue"
            shutil.copytree(job_blue, jcopy)
            rep = eye_pipeline.refine_job_eyes(jcopy, {"atlas_tile_size": 512})
            self.assertIsNotNone(rep["eyelash_audit"])
            self.assertIn("eyelidBlinkUpperLeft", rep["eyelash_metrics"])
            self.assertLess(rep["eyelash_metrics"]["eyelidBlinkUpperLeft"]["lash_root_drift_mm"], 0.1)

            rig_glb = Path(td) / "rig.glb"
            rig.build(jcopy / "model.glb", rig_glb, "face", include_wrinkles=False)
            with rig_glb.open("rb") as fp:
                doc, origin = rig_delivery.read_header(fp)
                lash_mesh = next(m for m in doc["meshes"] if m["name"] == "Eyelashes")
                self.assertEqual(len(lash_mesh["extras"]["targetNames"]), 661)
                # Confirm Eyelashes has barycentric skinning weights AND non-zero blink target
                p0 = lash_mesh["primitives"][0]
                self.assertIn("JOINTS_0", p0["attributes"])
                self.assertIn("WEIGHTS_0", p0["attributes"])
                blink_idx = lash_mesh["extras"]["targetNames"].index("eyelidBlinkUpperLeft")
                blink_acc = doc["accessors"][p0["targets"][blink_idx]["POSITION"]]
                self.assertIn("sparse", blink_acc)
                self.assertGreater(blink_acc["sparse"]["count"], 200)
                portable = b"".join(rig_delivery.portable_chunks(fp, copy.deepcopy(doc), origin, None))
                self.assertGreater(len(portable), 1024)


if __name__ == "__main__":
    unittest.main()

