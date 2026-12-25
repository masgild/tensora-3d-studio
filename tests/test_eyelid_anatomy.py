"""Unit and integration tests for Eyelid Anatomy, Curved Blink, Ocular Contact,
Gaze Follow, Blink Timing, and 9 Pose-Space Combination Correctives."""
from __future__ import annotations

import copy
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import eye_pipeline, eye_reconstruction, eyelid_anatomy, rig, rig_delivery  # noqa: E402
from engine.runtime import HEAD  # noqa: E402

JOB_BLUE = ROOT / "jobs" / "78a89d316e684326976ed77f4ba34951"


class TestEyelidAnatomyAndBlink(unittest.TestCase):
    """Verify curved eyelid deformation, collision proxy, blink timing, and combination correctives."""

    @classmethod
    def setUpClass(cls):
        with np.load(HEAD, allow_pickle=False) as ref:
            cls.template_m = ref["template_vertex_positions"].astype(np.float32)
        cls.fits = eye_reconstruction.fit_character_eyes(cls.template_m, job_dir=None)
        cls.refined_m, _ = eye_reconstruction.refine_eyeball_and_cornea_geometry(cls.template_m, cls.fits)
        cls.sys_out = eyelid_anatomy.build_eyelid_deformation_system(cls.refined_m, cls.fits)

    def test_corneal_bulge_proxy_non_spherical_and_rotates_with_gaze(self):
        proxy = self.sys_out["proxies"]["left"]
        # Anterior apex along +Z must protrude farther than equatorial sclera (+X)
        r_apex = float(proxy.surface_radius(np.array([[0.0, 0.0, 1.0]]))[0])
        r_eq = float(proxy.surface_radius(np.array([[1.0, 0.0, 0.0]]))[0])
        self.assertGreater(r_apex - r_eq, 0.9, "Corneal collision proxy must model anterior corneal bulge")

        # When eye rotates +22 deg left, apex radius shifts along rotated gaze axis!
        gaze_ax = proxy.rotated_axis(pitch_deg=0.0, yaw_deg=22.0)
        r_on_gaze = float(proxy.surface_radius(gaze_ax[None, :], gaze_axis=gaze_ax)[0])
        self.assertAlmostEqual(r_on_gaze, r_apex, delta=0.02)

    def test_all_10_eyelid_regions_and_curved_blink_closure_invariants(self):
        diag = self.sys_out["diagnostics"]
        self.assertEqual(diag["neutral_shape_drift_mm"], 0.0)
        for side in ("left", "right"):
            reg = self.sys_out["regions"][side]
            self.assertGreater(len(reg.upper_margin), 15)
            self.assertGreater(len(reg.lower_margin), 15)
            self.assertGreater(len(reg.tear_line), 10)
            self.assertGreater(len(reg.eyelash_line), 10)
            self.assertGreater(len(reg.upper_tarsal), 10)
            self.assertGreater(len(reg.lower_soft_tissue), 10)
            self.assertGreater(reg.margin_thickness_mm, 1.0)

            stages = diag["sides"][side]["blink_stages"]
            # Zero eyeball penetration across ALL 0%, 25%, 50%, 75%, 100% blink stages!
            for pct in (0, 25, 50, 75, 100):
                st = stages[f"blink_{pct}"]
                self.assertLessEqual(st["penetration_mm"], 0.01, f"{side} blink_{pct} penetrated globe")
                self.assertLessEqual(st["canthal_drift_mm"], 0.01, f"{side} blink_{pct} shifted canthus")
                self.assertGreater(st["eyelid_thickness_mm"], 0.75, f"{side} blink_{pct} collapsed eyelid thickness")
            # Full blink closes completely with ~0 residual gap
            self.assertLessEqual(stages["blink_100"]["aperture_gap_mm"], 0.15)
            # Mid-blink curved arc corrective must be non-zero (proving curved trajectory, not flat vertical translation!)
            cap = "Left" if side == "left" else "Right"
            arc = self.sys_out["eyelid_deltas_m"][f"eyelidBlinkArc{cap}"]
            self.assertGreater(float(np.linalg.norm(arc, axis=1).max() * 1000.0), 0.15)

    def test_all_9_combination_correctives_eliminate_penetration(self):
        combos = self.sys_out["diagnostics"]["combinations"]
        self.assertEqual(set(combos.keys()), set(eyelid_anatomy.COMBINATION_CORRECTIVE_NAMES))
        for cname, cinfo in combos.items():
            self.assertLessEqual(cinfo["penetration_after_mm"], 0.01, f"{cname} left ocular penetration")

    def test_blink_timing_asymmetric_and_non_periodic(self):
        # Closing must be faster than reopening for spontaneous blink
        prof = eyelid_anatomy.BLINK_PROFILES["spontaneous"]
        self.assertGreaterEqual(prof.close_s, 0.060)
        self.assertLessEqual(prof.close_s, 0.100)
        self.assertGreaterEqual(prof.hold_s, 0.020)
        self.assertLessEqual(prof.hold_s, 0.050)
        self.assertGreaterEqual(prof.open_s, 0.080)
        self.assertLessEqual(prof.open_s, 0.150)
        self.assertLess(prof.close_s, prof.open_s)

        # Verify all 7 required blink types evaluate cleanly
        for kind in ("spontaneous", "voluntary", "double", "slow", "partial", "wink_left", "wink_right", "reflexive"):
            p = eyelid_anatomy.BLINK_PROFILES[kind]
            peak_l, peak_r = eyelid_anatomy.evaluate_blink_envelope(p.close_s + 0.5 * p.hold_s, p)
            if kind == "wink_left":
                self.assertGreater(peak_l, 0.95)
                self.assertLess(peak_r, 0.15)
            elif kind == "wink_right":
                self.assertGreater(peak_r, 0.95)
                self.assertLess(peak_l, 0.15)
            elif kind == "partial":
                self.assertGreater(peak_l, 0.55)
                self.assertLess(peak_l, 0.80)
            else:
                self.assertGreater(peak_l, 0.95)

        # Stochastic scheduler must produce non-periodic intervals
        sched = eyelid_anatomy.BlinkScheduler(seed=7)
        intervals = [sched._sample_interval() for _ in range(12)]
        self.assertGreater(float(np.std(intervals)), 0.35, "Blink intervals must not be fixed periodic")

    def test_exported_glb_preserves_gnm_indices_and_exports_eyelid_morphs(self):
        if not JOB_BLUE.is_dir():
            self.skipTest(f"Missing job {JOB_BLUE}")
        with tempfile.TemporaryDirectory() as td:
            jcopy = Path(td) / "job_blue"
            shutil.copytree(JOB_BLUE, jcopy)
            rep = eye_pipeline.refine_job_eyes(jcopy, {"atlas_tile_size": 512})
            self.assertIn("eyelid_diagnostics", rep)

            rig_glb = Path(td) / "rig.glb"
            rig.build(jcopy / "model.glb", rig_glb, "face", include_wrinkles=False)
            with rig_glb.open("rb") as fp:
                doc, origin = rig_delivery.read_header(fp)
                gnm = doc["extras"]["gnm"]
                self.assertEqual(gnm["expressionCount"], 383)
                self.assertEqual(gnm["pupilTargetStart"], 636)
                self.assertEqual(gnm["eyelidTargetStart"], 640)
                expected_total = 636 + 4 + len(eyelid_anatomy.EYELID_MORPH_NAMES) + len(eyelid_anatomy.COMBINATION_CORRECTIVE_NAMES)
                for m in doc["meshes"]:
                    tnames = m["extras"]["targetNames"]
                    self.assertEqual(len(tnames), expected_total)
                    self.assertEqual(tnames[382], "pupils_000")
                    self.assertEqual(tnames[640], "eyelidBlinkUpperLeft")
                # Compact portable GLB succeeds cleanly
                portable = b"".join(rig_delivery.portable_chunks(fp, copy.deepcopy(doc), origin, None))
                self.assertGreater(len(portable), 1024)


if __name__ == "__main__":
    unittest.main()

