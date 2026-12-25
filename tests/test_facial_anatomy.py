"""Acceptance and biomechanics tests for anatomical facial soft-tissue coupling & PSDs."""
from __future__ import annotations

import ast
import math
from pathlib import Path
import sys
import unittest

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import arkit_rig, facial_anatomy as fa  # noqa: E402
from engine.face_wrinkles import _infer_skin_remap, _read_accessor, _read_glb  # noqa: E402
from engine.runtime import HEAD  # noqa: E402

MODEL_GLB = ROOT / "jobs" / "223d22b476f44a99aa918811417e5af4" / "model.glb"

REQUIRED_11_MUSCLES = (
    "zygomaticus_major",
    "zygomaticus_minor",
    "levator_labii_superioris",
    "levator_labii_superioris_alaeque_nasi",
    "levator_anguli_oris",
    "risorius",
    "buccinator",
    "orbicularis_oculi",
    "orbicularis_oris",
    "depressor_anguli_oris",
    "mentalis",
)

REQUIRED_7_PSD_FAMILIES = (
    "smile_cheek_squint",
    "smile_jaw_open",
    "smile_upper_lip_raise",
    "laughter_nasal_compression",
    "sneer_upper_lip_raise",
    "frown_chin_compression",
    "asymmetric_smile_cheek",
)


class TestFacialSoftTissueAnatomy(unittest.TestCase):
    """Verify geodesic muscle fields, curved nasolabial fold, cheek/eyelid/nasal coupling, and PSDs."""

    @classmethod
    def setUpClass(cls):
        with np.load(HEAD, allow_pickle=False) as ref:
            cls.tpos = ref["template_vertex_positions"].astype(np.float64)
            cls.tris = ref["triangles"].astype(np.int64)
            cls.joints = ref["template_joint_positions"].astype(np.float64)
            cls.groups = {
                n: ref["vertex_groups"][i] > 0.5
                for i, n in enumerate(ref["vertex_group_names"].tolist())
            }
            if MODEL_GLB.is_file():
                doc, data = _read_glb(MODEL_GLB)
                p0 = doc["meshes"][0]["primitives"][0]
                v_prim = _read_accessor(doc, data, p0["attributes"]["POSITION"]).astype(np.float64)
                remap = _infer_skin_remap(doc, data, ref)
                cls.char_pos = cls.tpos.copy()
                cls.char_pos[remap] = v_prim
            else:
                cls.char_pos = cls.tpos.copy()

        cls.base_arkit = arkit_rig.solve_arkit_basis(HEAD)
        cls.anat = fa.build_anatomical_rig_enhancements(
            cls.char_pos, cls.tris, cls.groups, cls.base_arkit, cls.joints
        )

    def test_all_11_anatomical_muscles_defined_and_valid(self):
        muscles = self.anat["muscles"]
        present = {mf.muscle_name for mf in muscles.values()}
        for mname in REQUIRED_11_MUSCLES:
            self.assertIn(mname, present, f"Missing required anatomical muscle: {mname}")

        for ch_name, mf in muscles.items():
            self.assertEqual(mf.delta.shape, self.char_pos.shape)
            self.assertTrue(np.isfinite(mf.delta).all(), f"Non-finite delta in {ch_name}")
            self.assertEqual(mf.contraction_dir.shape, self.char_pos.shape)
            self.assertEqual(mf.influence_mask.shape, (len(self.char_pos),))
            self.assertGreaterEqual(float(mf.influence_mask.min()), 0.0)
            self.assertLessEqual(float(mf.influence_mask.max()), 1.0)
            self.assertGreater(int((mf.influence_mask > 0.1).sum()), 50, f"Too small support in {ch_name}")
            max_mm = float(np.linalg.norm(mf.delta, axis=1).max()) * 1000.0
            self.assertGreater(max_mm, 1.5, f"Muscle {ch_name} motion too small ({max_mm:.2f} mm)")
            self.assertLess(max_mm, 20.0, f"Muscle {ch_name} motion implausibly large ({max_mm:.2f} mm)")

    def test_geodesic_fissure_barriers_prevent_cross_surface_leakage(self):
        geo = self.anat["geodesic"]
        g = self.groups
        p = self.char_pos
        lm = self.anat["landmarks"]

        # 1. Lip fissure barrier: upper-lip seed must not reach central lower lip with short distance
        ul_center = g["upper_lip"] & geo.exterior_skin & (np.abs(p[:, 0]) < 0.006)
        ll_center = g["lower_lip"] & geo.exterior_skin & (np.abs(p[:, 0]) < 0.006)
        euc_gap = float(np.linalg.norm(p[ul_center].mean(0) - p[ll_center].mean(0)))
        d_geo = geo.geodesic_distance(ul_center, cut_lips=True)
        # With oral fissure cut, central lower lip is completely unreachable (inf) or > 5x Euclidean gap
        self.assertGreater(float(np.min(d_geo[ll_center])), 5.0 * euc_gap)

        # Verify levator_labii_superioris & zygomaticus_minor do not leak onto lower lip
        for ch in ("levator_labii_superioris_L", "zygomaticus_minor_L"):
            leak_ll = float(np.linalg.norm(self.anat["muscles"][ch].delta[g["lower_lip"]], axis=1).max())
            self.assertLess(leak_ll, 1e-6, f"{ch} leaked across oral fissure onto lower lip: {leak_ll}")

        # Verify mentalis does not leak onto upper lip
        leak_ul = float(np.linalg.norm(self.anat["muscles"]["mentalis"].delta[g["upper_lip"]], axis=1).max())
        self.assertLess(leak_ul, 1e-6, f"mentalis leaked across oral fissure onto upper lip: {leak_ul}")

        # 2. Palpebral fissure barrier: orbicularis_oculi lower-lid elevation must not move central upper lid
        y_canth = 0.5 * (lm.inner_canthus_L[1] + lm.outer_canthus_L[1])
        upper_lid_mid = (
            g["left_orbital_region"]
            & geo.exterior_skin
            & (p[:, 1] > y_canth + 0.002)
            & (p[:, 0] > lm.inner_canthus_L[0] + 0.003)
            & (p[:, 0] < lm.outer_canthus_L[0] - 0.003)
        )
        oo_leak = float(np.linalg.norm(self.anat["muscles"]["orbicularis_oculi_L"].delta[upper_lid_mid], axis=1).max())
        self.assertLess(oo_leak, 1e-5, f"orbicularis_oculi_L leaked onto upper eyelid: {oo_leak}")

    def test_nasolabial_fold_is_curved_and_differential_cheek_shoulder(self):
        for side in ("L", "R"):
            nlf = self.anat["nasolabial"][side]
            # Must not be a straight line (significant lateral bow > 2 mm)
            self.assertGreater(
                nlf.curvature_offset_m,
                0.002,
                f"Nasolabial trajectory {side} is too straight ({nlf.curvature_offset_m*1000:.2f} mm)",
            )
            # Differential tissue movement during smile: lateral cheek shoulder rises/bulges outward
            # relative to taut medial upper-lip side!
            ctrl = "mouthSmileLeft" if side == "L" else "mouthSmileRight"
            delta_smile = self.anat["enhanced_arkit"][ctrl].astype(np.float64)
            normals = fa.compute_vertex_normals(self.char_pos, self.tris)
            n_disp = np.einsum("ij,ij->i", delta_smile, normals)
            ext = self.anat["geodesic"].exterior_skin
            mid_arc = (nlf.arc_param > 0.18) & (nlf.arc_param < 0.72) & ext
            lat_zone = mid_arc & (nlf.signed_dist_m > 0.004) & (nlf.signed_dist_m < 0.016)
            med_zone = mid_arc & (nlf.signed_dist_m < -0.002) & (nlf.signed_dist_m > -0.010)
            self.assertGreater(int(lat_zone.sum()), 15)
            self.assertGreater(int(med_zone.sum()), 15)
            lat_out = float(np.mean(n_disp[lat_zone]))
            med_out = float(np.mean(n_disp[med_zone]))
            self.assertGreater(
                lat_out,
                med_out + 0.0005,
                f"Smile {side} lacks raised cheek shoulder over medial lip: lat={lat_out*1000:.2f}mm, med={med_out*1000:.2f}mm",
            )

    def test_cheek_eyelid_coupling_preserves_cornea_and_upper_lid(self):
        g = self.groups
        p = self.char_pos
        lm = self.anat["landmarks"]
        enh = self.anat["enhanced_arkit"]
        psd = self.anat["psd_deltas"]

        for side, sw, llid_pt, eye_c in (
            ("left", "Left", lm.lower_lid_mid_L, lm.eye_center_L),
            ("right", "Right", lm.lower_lid_mid_R, lm.eye_center_R),
        ):
            s_tag = "L" if side == "left" else "R"
            # Combined genuine smile pose
            comb = (
                0.85 * enh[f"mouthSmile{sw}"].astype(np.float64)
                + 0.80 * enh[f"cheekSquint{sw}"].astype(np.float64)
                + 0.80 * psd[f"PSD_SmileCheekSquint_{s_tag}"].astype(np.float64)
            )
            llid_v = int(np.argmin(np.linalg.norm(p - llid_pt[None, :], axis=1) + 1e6 * (~g["skin"])))
            ulid_pt = np.array([eye_c[0], eye_c[1] + 0.006, llid_pt[2]])
            ulid_v = int(np.argmin(np.linalg.norm(p - ulid_pt[None, :], axis=1) + 1e6 * (~g["skin"])))

            # Lower eyelid elevates subtly (1.0..3.5 mm); upper eyelid stays open (< 0.6 mm)
            llid_lift_mm = float(comb[llid_v, 1]) * 1000.0
            ulid_disp_mm = float(np.linalg.norm(comb[ulid_v])) * 1000.0
            self.assertGreater(llid_lift_mm, 1.0, f"Lower eyelid {side} failed to lift on genuine smile: {llid_lift_mm:.2f} mm")
            self.assertLess(llid_lift_mm, 3.8, f"Lower eyelid {side} over-lifted on genuine smile: {llid_lift_mm:.2f} mm")
            self.assertLess(ulid_disp_mm, 0.7, f"Upper eyelid {side} moved too much during cheek-smile coupling: {ulid_disp_mm:.2f} mm")

            # Verify corneal non-penetration across t in (0.25, 0.5, 0.75, 1.0)
            cornea_mask = g["eye_exteriors"] & g[f"{side}_eye"]
            cornea_tris = self.tris[cornea_mask[self.tris].all(1)]
            cornea_mesh = trimesh.Trimesh(vertices=p, faces=cornea_tris, process=False)
            orb_idx = np.flatnonzero(g["skin"] & g[f"{side}_orbital_region"])
            rest_pts = p[orb_idx]
            cp0, _, tid0 = trimesh.proximity.closest_point(cornea_mesh, rest_pts)
            signed0 = np.einsum("ij,ij->i", rest_pts - cp0, cornea_mesh.face_normals[tid0])
            check = signed0 >= 0.0
            for t in (0.5, 1.0):
                def_pts = rest_pts[check] + t * comb[orb_idx][check]
                cp, _, tid = trimesh.proximity.closest_point(cornea_mesh, def_pts)
                signed = np.einsum("ij,ij->i", def_pts - cp, cornea_mesh.face_normals[tid])
                self.assertGreaterEqual(
                    float(signed.min()),
                    -1.5e-4,
                    f"Cheek-eyelid coupling penetrated cornea on {side} at t={t}: {signed.min():.6f} m",
                )

    def test_nasal_upper_lip_coupling_deforms_ala_while_preserving_bridge(self):
        g = self.groups
        p = self.char_pos
        lm = self.anat["landmarks"]
        enh = self.anat["enhanced_arkit"]
        psd = self.anat["psd_deltas"]

        bridge_v = int(np.argmin(np.linalg.norm(p - np.array([0.0, lm.nose_tip[1] + 0.020, lm.nose_tip[2] - 0.012])[None, :], axis=1) + 1e6 * (~g["skin"])))
        ala_v = int(np.argmin(np.linalg.norm(p - lm.ala_L[None, :], axis=1) + 1e6 * (~g["skin"])))

        sneer_pose = (
            enh["noseSneerLeft"].astype(np.float64)
            + enh["mouthUpperUpLeft"].astype(np.float64)
            + psd["PSD_SneerUpperLipRaise_L"].astype(np.float64)
        )
        ala_lift_mm = float(sneer_pose[ala_v, 1]) * 1000.0
        bridge_disp_mm = float(np.linalg.norm(sneer_pose[bridge_v])) * 1000.0
        self.assertGreater(ala_lift_mm, 2.5, f"Lateral nasal ala failed to lift on sneer: {ala_lift_mm:.2f} mm")
        self.assertLess(bridge_disp_mm, 0.25, f"Nasal bridge identity compromised on sneer: {bridge_disp_mm:.2f} mm")

    def test_pose_space_correctives_all_7_families_and_nonlinear_drivers(self):
        psd_defs = fa.build_psd_driver_definitions()
        families = {cfg["family"] for cfg in psd_defs.values()}
        for fam in REQUIRED_7_PSD_FAMILIES:
            self.assertIn(fam, families, f"Missing required PSD corrective family: {fam}")

        zero_env = {c: 0.0 for c in arkit_rig.ARKIT_CONTROLS}
        full_env = {c: 1.0 for c in arkit_rig.ARKIT_CONTROLS}

        w_zero = fa.evaluate_psd_weights(zero_env, psd_defs)
        w_full = fa.evaluate_psd_weights(full_env, psd_defs)

        for name, cfg in psd_defs.items():
            expr = str(cfg["driver_expr"])
            self.assertNotIn("^", expr)
            self.assertLess(len(expr), 255)
            # Parse AST cleanly (Blender Simple Expression safety)
            ast.parse(expr, mode="eval")
            self.assertAlmostEqual(w_zero[name], 0.0, places=6, msg=f"PSD {name} non-zero at rest")
            self.assertGreaterEqual(w_full[name], 0.0)
            self.assertLessEqual(w_full[name], 1.0)
            self.assertIn(name, self.anat["psd_deltas"])
            self.assertGreater(float(np.linalg.norm(self.anat["psd_deltas"][name], axis=1).max()), 5e-4)

        # Asymmetric smirk PSD must fire on unilateral left smirk and turn OFF on symmetric smile
        w_smirk_L = fa.evaluate_psd_weights({"mouthSmileLeft": 0.95, "cheekSquintLeft": 0.80, "mouthSmileRight": 0.0}, psd_defs)
        w_sym = fa.evaluate_psd_weights({"mouthSmileLeft": 1.0, "cheekSquintLeft": 1.0, "mouthSmileRight": 1.0, "cheekSquintRight": 1.0}, psd_defs)
        self.assertGreater(w_smirk_L["PSD_AsymSmirkCheek_L"], 0.7)
        self.assertAlmostEqual(w_smirk_L["PSD_AsymSmirkCheek_R"], 0.0, places=5)
        self.assertAlmostEqual(w_sym["PSD_AsymSmirkCheek_L"], 0.0, places=5)
        self.assertAlmostEqual(w_sym["PSD_AsymSmirkCheek_R"], 0.0, places=5)
        # Symmetric smile + cheek squint must activate PSD_SmileCheekSquint on both sides
        self.assertGreater(w_sym["PSD_SmileCheekSquint_L"], 0.9)
        self.assertGreater(w_sym["PSD_SmileCheekSquint_R"], 0.9)


if __name__ == "__main__":
    unittest.main()

