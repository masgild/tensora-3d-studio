"""Unit and integration tests for the Human Eye Reconstruction & Animation subsystem."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import eye_details, eye_pipeline, eye_reconstruction, eye_textures, rig, rig_delivery  # noqa: E402
from engine.runtime import HEAD  # noqa: E402


JOB_BLUE = ROOT / "jobs" / "78a89d316e684326976ed77f4ba34951"
JOB_AMBER = ROOT / "jobs" / "223d22b476f44a99aa918811417e5af4"


class TestOcularReconstructionAndDetails(unittest.TestCase):
    """Verify ocular fitting, geometry, textures, pupil dynamics, lashes, gaze, and GLB export."""

    @classmethod
    def setUpClass(cls):
        cls.topo = eye_reconstruction.load_ocular_topology(HEAD)
        with np.load(HEAD, allow_pickle=False) as ref:
            cls.template_m = ref["template_vertex_positions"].astype(np.float32)

    def test_pupil_dynamics_asymmetric_response_and_latency(self):
        """Constriction must be faster than dilation, with physiological reflex delay & hippus."""
        cfg = eye_details.PupilDynamicsConfig(hippus_amplitude_mm=0.0, reflex_delay_s=0.20)
        # Bright flash constriction
        sim_c = eye_details.PupilDynamics(cfg)
        sim_c.left_mm = sim_c.right_mm = 7.2
        # During reflex latency (<0.20s), pupil should barely start moving
        for _ in range(3):
            sim_c.step(0.05, illumination_left=1.0)
        self.assertAlmostEqual(sim_c.left_mm, 7.2, delta=0.05)
        # After 0.65s more, significant fast constriction occurs
        for _ in range(13):
            sim_c.step(0.05, illumination_left=1.0)
        drop = 7.2 - sim_c.left_mm

        # Dark adaptation dilation
        sim_d = eye_details.PupilDynamics(cfg)
        sim_d.left_mm = sim_d.right_mm = 2.2
        for _ in range(16):
            sim_d.step(0.05, illumination_left=0.0)
        rise = sim_d.left_mm - 2.2

        self.assertGreater(drop, rise, f"Expected constriction ({drop:.3f}mm) faster than dilation ({rise:.3f}mm)")
        self.assertGreater(drop, 2.5)
        self.assertGreater(rise, 1.0)

        # Near-focus miosis reduces target diameter for close objects (0.25m vs 2.5m)
        d_far = sim_c.target_diameter_mm(0.5, focus_distance_m=2.5)
        d_near = sim_c.target_diameter_mm(0.5, focus_distance_m=0.25)
        self.assertLess(d_near, d_far - 0.4)

    def test_nonlinear_pupil_morphs_preserve_stationary_limbus_and_range(self):
        """Pupil dilation/constriction morphs must leave outer iris limbus & sclera strictly stationary."""
        fits = eye_reconstruction.fit_character_eyes(self.template_m, job_dir=None)
        refined_m, _ = eye_reconstruction.refine_eyeball_and_cornea_geometry(self.template_m, fits)
        deltas, meta = eye_details.build_pupil_morph_targets(refined_m, fits)

        self.assertEqual(set(deltas.keys()), set(eye_details.PUPIL_TARGET_NAMES))
        g = self.topo.groups

        for side, cap in (("left", "Left"), ("right", "Right")):
            other = "right" if side == "left" else "left"
            dil = deltas[f"eyePupilDilate{cap}"]
            con = deltas[f"eyePupilConstrict{cap}"]

            # Zero leakage to opposite eye, skin, or scleras!
            self.assertEqual(float(np.linalg.norm(dil[g[f"{other}_eye"]], axis=1).max()), 0.0)
            self.assertEqual(float(np.linalg.norm(con[g[f"{other}_eye"]], axis=1).max()), 0.0)
            self.assertEqual(float(np.linalg.norm(dil[g["scleras"]], axis=1).max()), 0.0)
            self.assertEqual(float(np.linalg.norm(con[g["scleras"]], axis=1).max()), 0.0)
            self.assertEqual(float(np.linalg.norm(dil[g["skin"]], axis=1).max()), 0.0)

            # Active dilation expands pupil outward, constriction pulls inward
            p_ids = np.flatnonzero(g[f"{side}_eye"] & g["pupils"])
            c = fits[side].rotation_center_mm / 1000.0
            r0 = np.hypot(refined_m[p_ids, 0] - c[0], refined_m[p_ids, 1] - c[1]).max() * 1000.0
            r_dil = np.hypot((refined_m[p_ids] + dil[p_ids])[:, 0] - c[0], (refined_m[p_ids] + dil[p_ids])[:, 1] - c[1]).max() * 1000.0
            r_con = np.hypot((refined_m[p_ids] + con[p_ids])[:, 0] - c[0], (refined_m[p_ids] + con[p_ids])[:, 1] - c[1]).max() * 1000.0
            self.assertGreater(r_dil, r0 + 1.0)
            self.assertLess(r_con, r0 - 0.5)
            # Outer iris limbus ring stays stationary (< 0.02 mm)
            i_ids = np.flatnonzero(g[f"{side}_eye"] & g["irises"])
            r_all = np.hypot(refined_m[i_ids, 0] - c[0], refined_m[i_ids, 1] - c[1])
            outer_ring = i_ids[r_all >= r_all.max() * 0.99]
            self.assertLess(float(np.linalg.norm(dil[outer_ring], axis=1).max() * 1000.0), 0.02)

    def test_binocular_convergence_produces_distinct_angles_for_near_target(self):
        """Near-object fixation must converge left and right eyes by opposite yaw angles."""
        fits = eye_reconstruction.fit_character_eyes(self.template_m, job_dir=None)
        lc = fits["left"].rotation_center_mm / 1000.0
        rc = fits["right"].rotation_center_mm / 1000.0
        mid = 0.5 * (lc + rc)

        sol_near = eye_details.solve_binocular_gaze(mid + np.array([0.0, 0.0, 0.30]), fits)
        sol_far = eye_details.solve_binocular_gaze(mid + np.array([0.0, 0.0, 5.00]), fits)

        # Left eye (+X) looks inward (-yaw), Right eye (-X) looks inward (+yaw)
        self.assertLess(sol_near["left"]["yaw_deg"], -4.0)
        self.assertGreater(sol_near["right"]["yaw_deg"], 4.0)
        self.assertGreater(sol_near["convergence_deg"], 9.0)
        self.assertLess(sol_far["convergence_deg"], 1.5)

    def test_periocular_compression_detects_squint(self):
        """Principal surface compression c = max(0, 1 - lambda_min) activates on squint."""
        pdata = json.loads((ROOT / "presets" / "expressions.json").read_text("utf-8"))
        squint_w = next(p["weights"] for p in pdata["presets"] if p["id"] == "squint")
        with np.load(HEAD, allow_pickle=False) as ref:
            eb = ref["expression_basis"].astype(np.float64)
        disp = np.tensordot(np.asarray(squint_w, dtype=np.float64), eb, axes=(0, 0))
        v_sq = self.template_m + disp.astype(np.float32)

        _, scores_neutral = eye_details.compute_periocular_compression(self.template_m, self.template_m)
        _, scores_squint = eye_details.compute_periocular_compression(self.template_m, v_sq)
        self.assertEqual(max(scores_neutral.values()), 0.0)
        self.assertGreater(scores_squint["crows_feet_left"], 0.1)
        self.assertGreater(scores_squint["lower_eyelid_left"], 0.1)

    def test_end_to_end_eye_refinement_rig_export_and_revert(self):
        """Full non-destructive Eye Refinement -> Rig -> Portable GLB -> Revert round-trip."""
        if not JOB_BLUE.is_dir():
            self.skipTest(f"Missing reference job: {JOB_BLUE}")
        with tempfile.TemporaryDirectory() as td:
            jcopy = Path(td) / "job_blue"
            shutil.copytree(JOB_BLUE, jcopy)
            orig_bytes = (jcopy / "model.glb").read_bytes()

            rep = eye_pipeline.refine_job_eyes(jcopy, {"atlas_tile_size": 512})
            self.assertTrue(rep["applied"])
            self.assertTrue((jcopy / "eye-before.glb").is_file())
            self.assertTrue((jcopy / "eye-config.json").is_file())
            self.assertTrue((jcopy / "eye-report.json").is_file())
            self.assertTrue((jcopy / "eye-refinement.npz").is_file())
            self.assertEqual(rep["left"]["appearance"]["eye_hue_category"], "blue")
            self.assertEqual(rep["geometry_metrics"]["left"]["penetration_after_mm"], 0.0)
            self.assertEqual(rep["geometry_metrics"]["right"]["penetration_after_mm"], 0.0)

            # Build rigged GLB and verify 383 GNM expressions + 253 identities + 4 pupil targets preserved
            rig_glb = Path(td) / "rig.glb"
            rig.build(jcopy / "model.glb", rig_glb, "face", include_wrinkles=False)
            with rig_glb.open("rb") as fp:
                doc, origin = rig_delivery.read_header(fp)
                gnm = doc["extras"]["gnm"]
                self.assertEqual(gnm["expressionCount"], 383)
                self.assertEqual(gnm["pupilTargetStart"], 636)
                self.assertEqual(gnm["eyelidTargetStart"], 640)
                self.assertEqual(len(doc["meshes"]), 6)
                for m in doc["meshes"]:
                    self.assertEqual(len(m["extras"]["targetNames"]), 661)
                    self.assertEqual(m["extras"]["targetNames"][382], "pupils_000")
                    self.assertEqual(m["extras"]["targetNames"][636:640], list(eye_details.PUPIL_TARGET_NAMES))
                # Verify portable_chunks compacts cleanly
                portable = b"".join(rig_delivery.portable_chunks(fp, copy.deepcopy(doc), origin, None))
                p_glb = Path(td) / "portable.glb"
                p_glb.write_bytes(portable)

            # External glTF loader (trimesh) reads all 6 meshes cleanly
            scene = trimesh.load(str(p_glb))
            for expected_mesh in ("GNM Head", "Eyes", "Corneal surface", "Mouth", "Eyelashes", "TearMeniscus"):
                self.assertIn(expected_mesh, scene.geometry)

            # Non-destructive revert restores exact original GLB
            rev = eye_pipeline.revert_job_eyes(jcopy)
            self.assertTrue(rev["reverted"])
            self.assertEqual((jcopy / "model.glb").read_bytes(), orig_bytes)


if __name__ == "__main__":
    unittest.main()

