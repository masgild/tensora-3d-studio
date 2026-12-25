"""ARKit facial blendshape solver and primitive-remap helpers on GNM v4 head topology."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
from scipy import linalg as sp_linalg
from scipy.spatial import cKDTree

if __package__:
    from .runtime import HEAD
else:
    from runtime import HEAD

ARKIT_CONTROLS: tuple[str, ...] = (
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

_LEFT_EYE_CH = tuple(range(0, 100))
_RIGHT_EYE_CH = tuple(range(100, 200))
_LOWER_FACE_CH = tuple(range(200, 350))

CONTROL_PCA_CHANNELS: dict[str, tuple[int, ...]] = {
    "browInnerUp": _LEFT_EYE_CH + _RIGHT_EYE_CH,
    "browOuterUpLeft": _LEFT_EYE_CH,
    "browOuterUpRight": _RIGHT_EYE_CH,
    "browDownLeft": _LEFT_EYE_CH,
    "browDownRight": _RIGHT_EYE_CH,
    "eyeBlinkLeft": _LEFT_EYE_CH,
    "eyeBlinkRight": _RIGHT_EYE_CH,
    "eyeSquintLeft": _LEFT_EYE_CH,
    "eyeSquintRight": _RIGHT_EYE_CH,
    "cheekSquintLeft": _LEFT_EYE_CH + _LOWER_FACE_CH,
    "cheekSquintRight": _RIGHT_EYE_CH + _LOWER_FACE_CH,
    "noseSneerLeft": _LEFT_EYE_CH + _LOWER_FACE_CH,
    "noseSneerRight": _RIGHT_EYE_CH + _LOWER_FACE_CH,
    "jawOpen": _LOWER_FACE_CH,
    "mouthClose": _LOWER_FACE_CH,
    "mouthUpperUpLeft": _LOWER_FACE_CH,
    "mouthUpperUpRight": _LOWER_FACE_CH,
    "mouthSmileLeft": _LOWER_FACE_CH,
    "mouthSmileRight": _LOWER_FACE_CH,
    "mouthFrownLeft": _LOWER_FACE_CH,
    "mouthFrownRight": _LOWER_FACE_CH,
    "mouthPucker": _LOWER_FACE_CH,
    "mouthFunnel": _LOWER_FACE_CH,
    "mouthPressLeft": _LOWER_FACE_CH,
    "mouthPressRight": _LOWER_FACE_CH,
    "mouthShrugLower": _LOWER_FACE_CH,
    "mouthLowerDownLeft": _LOWER_FACE_CH,
    "mouthLowerDownRight": _LOWER_FACE_CH,
    "mouthDimpleLeft": _LOWER_FACE_CH,
    "mouthDimpleRight": _LOWER_FACE_CH,
    "mouthStretchLeft": _LOWER_FACE_CH,
    "mouthStretchRight": _LOWER_FACE_CH,
}

_UPPER_CONTROLS = frozenset({
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "browDownLeft",
    "browDownRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeSquintLeft",
    "eyeSquintRight",
})


def _smoothstep_c2(edge0: float, edge1: float, x: np.ndarray | float) -> np.ndarray:
    """Quintic C2 smoothstep from 0 at edge0 to 1 at edge1 (supports reversed edges)."""
    span = float(edge1 - edge0)
    if abs(span) < 1e-12:
        return np.zeros_like(x, dtype=np.float64)
    t = np.clip((np.asarray(x, dtype=np.float64) - edge0) / span, 0.0, 1.0)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _gauss(x: np.ndarray | float, center: float, sigma: float) -> np.ndarray:
    d = (np.asarray(x, dtype=np.float64) - center) / sigma
    return np.exp(-0.5 * d * d)


def _dist_envelope(pos: np.ndarray, seed_mask: np.ndarray, radius: float) -> np.ndarray:
    if not np.any(seed_mask):
        return np.zeros(len(pos), dtype=np.float64)
    tree = cKDTree(pos[seed_mask])
    dist, _ = tree.query(pos)
    return 1.0 - _smoothstep_c2(0.0, radius, dist)


def _compute_skin_normals(pos: np.ndarray, tris: np.ndarray) -> np.ndarray:
    v0 = pos[tris[:, 0]]
    v1 = pos[tris[:, 1]]
    v2 = pos[tris[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    vn = np.zeros_like(pos, dtype=np.float64)
    np.add.at(vn, tris[:, 0], fn)
    np.add.at(vn, tris[:, 1], fn)
    np.add.at(vn, tris[:, 2], fn)
    nlen = np.linalg.norm(vn, axis=1, keepdims=True)
    return vn / np.maximum(nlen, 1e-12)


def _build_eyelid_rim_mask(tris: np.ndarray, skin: np.ndarray, sockets: np.ndarray) -> np.ndarray:
    sock_tri = sockets[tris].any(1)
    rim_verts = np.unique(tris[sock_tri])
    rim_mask = np.zeros(len(skin), dtype=bool)
    rim_mask[rim_verts] = True
    return rim_mask & skin & (~sockets)


def _build_control_spec(
    name: str,
    pos: np.ndarray,
    normals: np.ndarray,
    g: dict[str, np.ndarray],
    joints: np.ndarray,
    rim_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (target_xyz, fit_mask, supp_mask, skin_envelope) for control `name`."""
    n_verts = len(pos)
    x = pos[:, 0].astype(np.float64)
    y = pos[:, 1].astype(np.float64)
    z = pos[:, 2].astype(np.float64)
    skin = g["skin"]
    sockets = g["eye_sockets"]
    mouth_interior = g["upper_teeth_and_gums"] | g["lower_teeth_and_gums"] | g["tongue"]
    non_skin_mouth = ~skin & mouth_interior

    T = np.zeros((n_verts, 3), dtype=np.float64)
    fit_w = np.zeros(n_verts, dtype=np.float64)
    supp_w = np.zeros(n_verts, dtype=np.float64)
    env = np.zeros(n_verts, dtype=np.float64)

    # Side sign: +1 for Left (+X), -1 for Right (-X)
    is_left = name.endswith("Left")
    is_right = name.endswith("Right")
    sgn = 1.0 if is_left else (-1.0 if is_right else 0.0)
    sx = sgn * x if sgn != 0.0 else np.abs(x)

    c_left_eye = joints[2].astype(np.float64)
    c_right_eye = joints[3].astype(np.float64)

    # --- BROWS ---
    if name == "browInnerUp":
        active = (
            g["middle_brow_region"]
            | ((g["left_brow_region"] | g["right_brow_region"]) & (np.abs(x) < 0.038))
            | (g["forehead_region"] & (y < 0.348) & (np.abs(x) < 0.045))
        ) & skin
        lift = _smoothstep_c2(0.303, 0.314, y) * (1.0 - _smoothstep_c2(0.338, 0.354, y))
        lat = 1.0 - _smoothstep_c2(0.014, 0.042, np.abs(x))
        w = lift * lat
        T[active, 1] = 0.0052 * w[active]
        T[active, 2] = 0.0
        # Anchor upper forehead to create horizontal frontalis compression.
        anchor = (g["forehead_region"] & (y >= 0.348)) & skin
        fit_w[active] = 1.0
        fit_w[anchor] = 1.5
        supp_w[skin & (~active) & (~anchor)] = 1.0
        env = _dist_envelope(pos, active, 0.022) * _smoothstep_c2(0.295, 0.307, y)

    elif name in ("browOuterUpLeft", "browOuterUpRight"):
        brow_g = g["left_brow_region"] if is_left else g["right_brow_region"]
        orb_g = g["left_orbital_region"] if is_left else g["right_orbital_region"]
        temp_g = g["left_temple_region"] if is_left else g["right_temple_region"]
        active = (
            (brow_g & (sx > 0.016))
            | (g["forehead_region"] & (sx > 0.016) & (y < 0.348))
        ) & skin
        lift = _smoothstep_c2(0.302, 0.313, y) * (1.0 - _smoothstep_c2(0.336, 0.354, y))
        lat = _smoothstep_c2(0.016, 0.030, sx) * (1.0 - _smoothstep_c2(0.056, 0.072, sx))
        w = lift * lat
        T[active, 1] = 0.0055 * w[active]
        T[active, 2] = -0.0010 * w[active]
        anchor = (g["forehead_region"] & (y >= 0.348) & (sx > 0.010)) & skin
        fit_w[active] = 1.0
        fit_w[anchor] = 1.5
        supp_w[skin & (~active) & (~anchor)] = 1.0
        seed = brow_g | (g["forehead_region"] & (sx > 0.012)) | temp_g
        env = (
            _dist_envelope(pos, seed, 0.020)
            * _smoothstep_c2(0.0, 0.010, sx)
            * _smoothstep_c2(0.294, 0.304, y)
        )
        # Keep upper orbital rim softly coupled without touching lower lid
        env = np.maximum(env, 0.4 * orb_g * _smoothstep_c2(0.306, 0.314, y) * _smoothstep_c2(0.0, 0.010, sx))

    elif name in ("browDownLeft", "browDownRight"):
        brow_g = g["left_brow_region"] if is_left else g["right_brow_region"]
        orb_g = g["left_orbital_region"] if is_left else g["right_orbital_region"]
        active = (
            (brow_g | (g["middle_brow_region"] & (sx > 0.001)) | (g["forehead_region"] & (y < 0.338) & (sx > 0.001) & (sx < 0.050)))
        ) & skin
        # Corrugator pulls strongly medially (-sgn * x) and inferiorly (-y), peaking at medial brow (sx ~ 0.012..0.032)
        med_pull = _smoothstep_c2(0.001, 0.009, sx) * (1.0 - _smoothstep_c2(0.028, 0.056, sx))
        vert_band = _smoothstep_c2(0.298, 0.308, y) * (1.0 - _smoothstep_c2(0.326, 0.342, y))
        w = med_pull * vert_band
        T[active, 0] = -sgn * 0.0040 * w[active]
        T[active, 1] = -0.0042 * w[active]
        T[active, 2] = 0.0005 * w[active]
        anchor = ((g["forehead_region"] & (y >= 0.340)) | (g["middle_brow_region"] & (np.abs(x) < 0.002))) & skin
        fit_w[active] = 1.2
        fit_w[anchor] = 1.2
        supp_w[skin & (~active) & (~anchor)] = 1.0
        seed = brow_g | (g["middle_brow_region"] & (sx > 0.0)) | (orb_g & (y > 0.304))
        env = (
            _dist_envelope(pos, seed, 0.018)
            * _smoothstep_c2(0.0, 0.005, sx)
            * _smoothstep_c2(0.292, 0.301, y)
            * (1.0 - _smoothstep_c2(0.336, 0.352, y))
        )

    # --- EYES & CHEEKS ---
    elif name in ("eyeBlinkLeft", "eyeBlinkRight"):
        orb_g = g["left_orbital_region"] if is_left else g["right_orbital_region"]
        c_eye = c_left_eye if is_left else c_right_eye
        eye_mask = orb_g & skin & (~sockets) & (sx > 0.005)
        # Upper lid descends ~6.2 mm at center of aperture; lower lid rises ~1.5 mm
        dx_eye = x - c_eye[0]
        horiz = 1.0 - _smoothstep_c2(0.005, 0.017, np.abs(dx_eye))
        upper = eye_mask & (y >= c_eye[1] - 0.001)
        lower = eye_mask & (y < c_eye[1] - 0.001)
        wu = horiz * _smoothstep_c2(0.313, 0.303, y)
        wl = horiz * _smoothstep_c2(0.292, 0.300, y)
        T[upper, 1] = -0.0085 * wu[upper]
        T[upper, 2] = 0.0020 * wu[upper]
        T[lower, 1] = 0.0022 * wl[lower]
        T[lower, 2] = 0.0006 * wl[lower]
        # Give rim vertices slightly higher weight for clean closure
        fit_w[eye_mask] = 2.0
        fit_w[eye_mask & rim_mask] = 5.0
        supp_w[skin & (~eye_mask)] = 1.0
        env = (
            _dist_envelope(pos, orb_g & skin, 0.012)
            * _smoothstep_c2(0.0, 0.008, sx)
            * _smoothstep_c2(0.278, 0.288, y)
            * (1.0 - _smoothstep_c2(0.314, 0.324, y))
        )

    elif name in ("eyeSquintLeft", "eyeSquintRight"):
        orb_g = g["left_orbital_region"] if is_left else g["right_orbital_region"]
        infra_g = g["left_infraorbital_region"] if is_left else g["right_infraorbital_region"]
        temp_g = g["left_temple_region"] if is_left else g["right_temple_region"]
        c_eye = c_left_eye if is_left else c_right_eye
        # Lower lid & malar rim lift up/medially; lateral canthus & temple gather inward toward eye
        lower_orb = (orb_g | (infra_g & (y > 0.274))) & skin & (~sockets) & (y < c_eye[1] + 0.002)
        lat_canthus = (orb_g | temp_g) & skin & (~sockets) & (sx > c_eye[0] * sgn + 0.008) & (y > 0.278) & (y < 0.316)
        w_low = (1.0 - _smoothstep_c2(0.296, 0.305, y)) * _smoothstep_c2(0.272, 0.285, y)
        T[lower_orb, 0] = -sgn * 0.0018 * w_low[lower_orb]
        T[lower_orb, 1] = 0.0042 * w_low[lower_orb]
        T[lower_orb, 2] = 0.0010 * w_low[lower_orb]
        w_lat = _smoothstep_c2(0.038, 0.048, sx) * (1.0 - _smoothstep_c2(0.060, 0.072, sx)) * _gauss(y, 0.298, 0.012)
        T[lat_canthus, 0] += -sgn * 0.0032 * w_lat[lat_canthus]
        T[lat_canthus, 1] += 0.0012 * w_lat[lat_canthus]
        active = lower_orb | lat_canthus
        anchor = ((orb_g & (y > 0.308)) | (temp_g & (sx > 0.066))) & skin
        fit_w[active] = 1.2
        fit_w[anchor] = 1.0
        supp_w[skin & (~active) & (~anchor)] = 0.8
        seed = orb_g | (infra_g & (y > 0.272)) | (temp_g & (y > 0.278))
        env = (
            _dist_envelope(pos, seed, 0.016)
            * _smoothstep_c2(0.0, 0.008, sx)
            * _smoothstep_c2(0.264, 0.276, y)
            * (1.0 - _smoothstep_c2(0.316, 0.328, y))
        )

    elif name in ("cheekSquintLeft", "cheekSquintRight"):
        infra_g = g["left_infraorbital_region"] if is_left else g["right_infraorbital_region"]
        zyg_g = g["left_zygomatic_region"] if is_left else g["right_zygomatic_region"]
        cheek_g = g["left_cheek_region"] if is_left else g["right_cheek_region"]
        orb_g = g["left_orbital_region"] if is_left else g["right_orbital_region"]
        active = (infra_g | zyg_g | (cheek_g & (y > 0.235)) | (orb_g & (y < 0.298) & (~sockets))) & skin
        w_cheek = _smoothstep_c2(0.232, 0.255, y) * (1.0 - _smoothstep_c2(0.292, 0.306, y))
        T[active, 0] = sgn * 0.0018 * w_cheek[active]
        T[active, 1] = 0.0052 * w_cheek[active]
        T[active, 2] = 0.0018 * w_cheek[active]
        anchor = (orb_g & (y > 0.305)) & skin
        fit_w[active] = 1.0
        fit_w[anchor] = 0.8
        fit_w[non_skin_mouth] = 2.0
        supp_w[skin & (~active) & (~anchor)] = 0.8
        seed = infra_g | zyg_g | (cheek_g & (y > 0.235)) | (orb_g & (y < 0.302))
        env = (
            _dist_envelope(pos, seed, 0.020)
            * _smoothstep_c2(0.0, 0.008, sx)
            * _smoothstep_c2(0.215, 0.235, y)
            * (1.0 - _smoothstep_c2(0.308, 0.322, y))
        )

    # --- NOSE ---
    elif name in ("noseSneerLeft", "noseSneerRight"):
        infra_g = g["left_infraorbital_region"] if is_left else g["right_infraorbital_region"]
        active = (
            (g["nose_region"] & (sx > 0.002) & (y > 0.252) & (y < 0.300))
            | (infra_g & (sx < 0.032) & (y > 0.250))
            | (g["upper_lip_region"] & (sx > 0.003) & (sx < 0.026) & (y > 0.236))
        ) & skin
        # Levator labii superioris alaeque nasi lifts nasal ala and bunches sidewall obliquely up/inward
        w_ala = _gauss(y, 0.268, 0.015) * _smoothstep_c2(0.002, 0.008, sx) * (1.0 - _smoothstep_c2(0.026, 0.036, sx))
        T[active, 0] = -sgn * 0.0022 * w_ala[active]
        T[active, 1] = 0.0075 * w_ala[active]
        T[active, 2] = 0.0018 * w_ala[active]
        anchor = ((g["nose_region"] & (y > 0.301)) | g["middle_brow_region"] | g["chin_region"]) & skin
        fit_w[active] = 3.2
        fit_w[anchor] = 1.0
        fit_w[non_skin_mouth] = 2.0
        supp_w[skin & (~active) & (~anchor)] = 0.6
        seed = (g["nose_region"] & (sx > 0.0)) | (infra_g & (sx < 0.032))
        env = (
            _dist_envelope(pos, seed, 0.018)
            * _smoothstep_c2(0.0, 0.004, sx)
            * _smoothstep_c2(0.232, 0.244, y)
            * (1.0 - _smoothstep_c2(0.306, 0.318, y))
        )

    # --- JAW & MOUTH (lower_face_region 200..349) ---
    elif name == "jawOpen":
        # Temporomandibular pivot rotation (~10.5 degrees opening)
        pivot = np.array([0.0, 0.268, 0.025], dtype=np.float64)
        theta = np.deg2rad(10.5)
        jaw_skin = (
            g["chin_region"]
            | g["lower_lip_region"]
            | (g["mouth_sock"] & (y < 0.234))
            | (g["left_cheek_region"] & (y < 0.228))
            | (g["right_cheek_region"] & (y < 0.228))
        ) & skin
        jaw_mouth = g["lower_teeth_and_gums"] | (g["tongue"] & (y < 0.236))
        jaw_all = jaw_skin | jaw_mouth
        # Smooth jaw weight across lower cheek/chin
        w_jaw = np.where(jaw_all, 1.0, 0.0)
        dy = y - pivot[1]
        dz = z - pivot[2]
        # Positive rotation around +X opens jaw downward (-Y) and slightly backward (-Z)
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        new_dy = cos_t * dy - sin_t * dz
        new_dz = sin_t * dy + cos_t * dz
        T[jaw_all, 1] = (new_dy - dy)[jaw_all] * w_jaw[jaw_all]
        T[jaw_all, 2] = (new_dz - dz)[jaw_all] * w_jaw[jaw_all]
        upper_anchor = (g["upper_lip_region"] & (y > 0.240)) | g["nose_region"] | g["upper_teeth_and_gums"]
        fit_w[jaw_all] = 1.2
        fit_w[upper_anchor] = 0.8
        supp_w[skin & (~jaw_skin) & (~upper_anchor)] = 0.4
        seed = g["chin_region"] | g["lower_lip_region"] | g["upper_lip_region"] | g["left_cheek_region"] | g["right_cheek_region"]
        env = _dist_envelope(pos, seed, 0.032) * (1.0 - _smoothstep_c2(0.258, 0.285, y))

    elif name == "mouthClose":
        active = (g["lower_lip_region"] | g["upper_lip_region"] | g["chin_region"]) & skin
        T[g["lower_lip"] & skin, 1] = 0.0036
        T[g["lower_lip"] & skin, 2] = -0.0014
        T[g["upper_lip"] & skin, 1] = -0.0016
        T[g["upper_lip"] & skin, 2] = -0.0010
        T[g["chin_region"] & skin, 1] = 0.0032
        T[g["chin_region"] & skin, 2] = 0.0010
        fit_w[active] = 1.2
        supp_w[skin & (~active)] = 0.8
        seed = g["lower_lip_region"] | g["upper_lip_region"] | g["chin_region"]
        env = _dist_envelope(pos, seed, 0.022) * (1.0 - _smoothstep_c2(0.255, 0.278, y))

    elif name in ("mouthUpperUpLeft", "mouthUpperUpRight"):
        active = (g["upper_lip_region"] & (sx > 0.001) & (sx < 0.035)) & skin
        lat = _smoothstep_c2(0.001, 0.008, sx) * (1.0 - _smoothstep_c2(0.022, 0.035, sx))
        T[active, 1] = 0.0050 * lat[active]
        T[active, 2] = 0.0012 * lat[active]
        fit_w[active] = 1.5
        fit_w[non_skin_mouth] = 0.4
        supp_w[skin & (~active)] = 0.9
        seed = g["upper_lip_region"] & (sx > 0.0)
        env = (
            _dist_envelope(pos, seed, 0.018)
            * _smoothstep_c2(0.0, 0.005, sx)
            * _smoothstep_c2(0.224, 0.232, y)
            * (1.0 - _smoothstep_c2(0.260, 0.276, y))
        )

    elif name in ("mouthSmileLeft", "mouthSmileRight"):
        cheek_g = g["left_cheek_region"] if is_left else g["right_cheek_region"]
        infra_g = g["left_infraorbital_region"] if is_left else g["right_infraorbital_region"]
        active = (
            ((g["upper_lip_region"] | g["lower_lip_region"] | cheek_g | (infra_g & (y < 0.272))) & (sx > 0.002))
        ) & skin
        # Zygomaticus major peaks near mouth corner (sx ~ 0.024, y ~ 0.232) pulling superolaterally + back
        corner_w = _smoothstep_c2(0.002, 0.015, sx) * (1.0 - _smoothstep_c2(0.038, 0.058, sx)) * _gauss(y, 0.236, 0.022)
        T[active, 0] = sgn * 0.0062 * corner_w[active]
        T[active, 1] = 0.0060 * corner_w[active]
        T[active, 2] = -0.0052 * corner_w[active]
        anchor = (g["nose_region"] | (infra_g & (y > 0.278)) | g["chin_region"]) & skin
        fit_w[active] = 1.1
        fit_w[anchor] = 0.8
        fit_w[non_skin_mouth] = 0.4
        supp_w[skin & (~active) & (~anchor)] = 0.7
        seed = ((g["upper_lip_region"] | g["lower_lip_region"] | cheek_g) & (sx > 0.0)) | (infra_g & (y < 0.270))
        env = (
            _dist_envelope(pos, seed, 0.024)
            * _smoothstep_c2(0.0, 0.006, sx)
            * _smoothstep_c2(0.195, 0.212, y)
            * (1.0 - _smoothstep_c2(0.272, 0.292, y))
        )

    elif name in ("mouthFrownLeft", "mouthFrownRight"):
        cheek_g = g["left_cheek_region"] if is_left else g["right_cheek_region"]
        active = ((g["upper_lip_region"] | g["lower_lip_region"] | (cheek_g & (y < 0.244))) & (sx > 0.003)) & skin
        corner_w = _smoothstep_c2(0.003, 0.016, sx) * (1.0 - _smoothstep_c2(0.036, 0.054, sx)) * _gauss(y, 0.228, 0.016)
        T[active, 0] = -sgn * 0.0012 * corner_w[active]
        T[active, 1] = -0.0052 * corner_w[active]
        T[active, 2] = -0.0018 * corner_w[active]
        fit_w[active] = 1.3
        fit_w[non_skin_mouth] = 0.5
        supp_w[skin & (~active)] = 0.9
        seed = (g["upper_lip_region"] | g["lower_lip_region"] | (cheek_g & (y < 0.245))) & (sx > 0.0)
        env = (
            _dist_envelope(pos, seed, 0.020)
            * _smoothstep_c2(0.0, 0.006, sx)
            * _smoothstep_c2(0.188, 0.204, y)
            * (1.0 - _smoothstep_c2(0.252, 0.270, y))
        )

    elif name == "mouthPucker":
        lips = (g["upper_lip_region"] | g["lower_lip_region"] | g["mouth_sock"]) & skin
        active = lips | (g["chin_region"] & skin)
        # Orbicularis oris pursing: pull inward toward x=0 and protrude forward (+Z)
        lip_focus = _gauss(y, 0.231, 0.014) * (1.0 - _smoothstep_c2(0.022, 0.038, np.abs(x)))
        T[lips, 0] = -np.sign(x[lips]) * 0.0062 * np.minimum(np.abs(x[lips]) / 0.020, 1.0) * _gauss(y[lips], 0.231, 0.016)
        T[lips, 2] = 0.0072 * lip_focus[lips]
        # Slight vertical lip squeeze
        T[g["upper_lip"] & skin, 1] = 0.0012
        T[g["lower_lip"] & skin, 1] = -0.0012
        # Mentalis subtly follows chin upward/inward
        chin_mask = g["chin_region"] & skin
        T[chin_mask, 1] = 0.0015 * (1.0 - _smoothstep_c2(0.015, 0.030, np.abs(x[chin_mask])))
        T[chin_mask, 2] = 0.0010 * (1.0 - _smoothstep_c2(0.015, 0.030, np.abs(x[chin_mask])))
        fit_w[active] = 1.2
        # Keep teeth stationary during pucker so teeth do not clip through pursed lips.
        fit_w[non_skin_mouth] = 2.0
        supp_w[skin & (~active)] = 0.7
        seed = g["upper_lip_region"] | g["lower_lip_region"] | g["chin_region"]
        env = _dist_envelope(pos, seed, 0.026) * (1.0 - _smoothstep_c2(0.258, 0.278, y))

    elif name == "mouthFunnel":
        lips = (g["upper_lip_region"] | g["lower_lip_region"] | g["mouth_sock"]) & skin
        lip_focus = _gauss(y, 0.231, 0.016) * (1.0 - _smoothstep_c2(0.022, 0.038, np.abs(x)))
        T[lips, 0] = -np.sign(x[lips]) * 0.0045 * np.minimum(np.abs(x[lips]) / 0.020, 1.0) * _gauss(y[lips], 0.231, 0.016)
        T[lips, 2] = 0.0060 * lip_focus[lips]
        T[g["upper_lip"] & skin, 1] = 0.0026
        T[g["lower_lip"] & skin, 1] = -0.0034
        fit_w[lips] = 1.3
        fit_w[non_skin_mouth] = 0.5
        supp_w[skin & (~lips)] = 0.7
        seed = g["upper_lip_region"] | g["lower_lip_region"]
        env = _dist_envelope(pos, seed, 0.026) * (1.0 - _smoothstep_c2(0.258, 0.278, y))

    elif name in ("mouthPressLeft", "mouthPressRight"):
        active = ((g["upper_lip_region"] | g["lower_lip_region"]) & (y >= 0.212) & (sx > 0.001)) & skin
        lat = _smoothstep_c2(0.001, 0.008, sx) * (1.0 - _smoothstep_c2(0.025, 0.036, sx))
        up_m = active & (y >= 0.231)
        lo_m = active & (y < 0.231)
        T[up_m, 1] = -0.0040 * lat[up_m]
        T[up_m, 2] = -0.0024 * lat[up_m]
        T[lo_m, 1] = 0.0044 * lat[lo_m]
        T[lo_m, 2] = -0.0022 * lat[lo_m]
        fit_w[active] = 2.2
        fit_w[non_skin_mouth] = 0.8
        supp_w[skin & (~active)] = 0.7
        seed = (g["upper_lip_region"] | g["lower_lip_region"]) & (sx > 0.0)
        env = (
            _dist_envelope(pos, seed, 0.020)
            * _smoothstep_c2(0.0, 0.005, sx)
            * _smoothstep_c2(0.204, 0.214, y)
            * (1.0 - _smoothstep_c2(0.252, 0.268, y))
        )

    elif name == "mouthShrugLower":
        active = (g["chin_region"] | g["lower_lip_region"]) & skin
        lat = 1.0 - _smoothstep_c2(0.016, 0.034, np.abs(x))
        vert = _smoothstep_c2(0.182, 0.192, y) * (1.0 - _smoothstep_c2(0.228, 0.240, y))
        w = lat * vert
        T[active, 1] = 0.0052 * w[active]
        T[active, 2] = 0.0028 * w[active]
        anchor = (g["upper_lip_region"] & (y > 0.236)) & skin
        fit_w[active] = 1.4
        fit_w[anchor] = 0.8
        fit_w[non_skin_mouth] = 0.8
        supp_w[skin & (~active) & (~anchor)] = 0.8
        seed = g["chin_region"] | g["lower_lip_region"]
        env = _dist_envelope(pos, seed, 0.022) * (1.0 - _smoothstep_c2(0.246, 0.264, y))

    elif name in ("mouthLowerDownLeft", "mouthLowerDownRight"):
        active = ((g["lower_lip_region"] | (g["chin_region"] & (y > 0.196))) & (sx > 0.001)) & skin
        lat = _smoothstep_c2(0.001, 0.008, sx) * (1.0 - _smoothstep_c2(0.022, 0.036, sx))
        T[active, 1] = -0.0048 * lat[active]
        T[active, 2] = 0.0016 * lat[active]
        fit_w[active] = 1.4
        fit_w[non_skin_mouth] = 1.0
        supp_w[skin & (~active)] = 0.9
        seed = g["lower_lip_region"] & (sx > 0.0)
        env = (
            _dist_envelope(pos, seed, 0.018)
            * _smoothstep_c2(0.0, 0.005, sx)
            * _smoothstep_c2(0.188, 0.200, y)
            * (1.0 - _smoothstep_c2(0.236, 0.252, y))
        )

    elif name in ("mouthDimpleLeft", "mouthDimpleRight"):
        cheek_g = g["left_cheek_region"] if is_left else g["right_cheek_region"]
        active = ((g["upper_lip_region"] | g["lower_lip_region"] | (cheek_g & (y < 0.250))) & (sx > 0.014)) & skin
        w = _gauss(sx, 0.030, 0.010) * _gauss(y, 0.232, 0.014)
        T[active, 0] = sgn * 0.0032 * w[active]
        T[active, 2] = -0.0035 * w[active]
        fit_w[active] = 1.3
        fit_w[non_skin_mouth] = 1.0
        supp_w[skin & (~active)] = 0.9
        seed = ((g["upper_lip_region"] | g["lower_lip_region"] | cheek_g) & (sx > 0.012))
        env = (
            _dist_envelope(pos, seed, 0.020)
            * _smoothstep_c2(0.0, 0.008, sx)
            * _smoothstep_c2(0.195, 0.212, y)
            * (1.0 - _smoothstep_c2(0.255, 0.272, y))
        )

    elif name in ("mouthStretchLeft", "mouthStretchRight"):
        cheek_g = g["left_cheek_region"] if is_left else g["right_cheek_region"]
        active = ((g["upper_lip_region"] | g["lower_lip_region"] | (cheek_g & (y < 0.248))) & (sx > 0.006)) & skin
        w = _smoothstep_c2(0.006, 0.020, sx) * (1.0 - _smoothstep_c2(0.042, 0.058, sx)) * _gauss(y, 0.228, 0.016)
        T[active, 0] = sgn * 0.0064 * w[active]
        T[active, 1] = -0.0022 * w[active]
        T[active, 2] = -0.0026 * w[active]
        fit_w[active] = 1.3
        fit_w[non_skin_mouth] = 0.8
        supp_w[skin & (~active)] = 0.8
        seed = (g["upper_lip_region"] | g["lower_lip_region"] | (cheek_g & (y < 0.248))) & (sx > 0.004)
        env = (
            _dist_envelope(pos, seed, 0.022)
            * _smoothstep_c2(0.0, 0.008, sx)
            * _smoothstep_c2(0.188, 0.204, y)
            * (1.0 - _smoothstep_c2(0.254, 0.272, y))
        )
    else:
        raise ValueError(f"Unknown ARKit control: {name}")

    # Unused normals parameter kept in signature for potential normal-aware targets
    _ = normals
    return T, fit_w, supp_w, np.clip(env, 0.0, 1.0)


def _closest_points_on_triangles(
    pts: np.ndarray,
    tri_a: np.ndarray,
    tri_b: np.ndarray,
    tri_c: np.ndarray,
    tri_normals: np.ndarray,
    tree: cKDTree,
    k: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized exact closest points and outward normals on a triangle mesh."""
    _, cand = tree.query(pts, k=min(k, len(tri_a)))
    if cand.ndim == 1:
        cand = cand[:, None]
    # Shapes: (N, K, 3)
    p = pts[:, None, :]
    a = tri_a[cand]
    b = tri_b[cand]
    c = tri_c[cand]
    ab = b - a
    ac = c - a
    ap = p - a

    d1 = np.einsum("nkj,nkj->nk", ab, ap)
    d2 = np.einsum("nkj,nkj->nk", ac, ap)
    d3 = np.einsum("nkj,nkj->nk", ab, p - b)
    d4 = np.einsum("nkj,nkj->nk", ac, p - b)
    d5 = np.einsum("nkj,nkj->nk", ab, p - c)
    d6 = np.einsum("nkj,nkj->nk", ac, p - c)

    # Barycentric projection (Ericson, Real-Time Collision Detection)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    denom = va + vb + vc
    safe_denom = np.where(np.abs(denom) > 1e-18, denom, 1.0)
    v_face = vb / safe_denom
    w_face = vc / safe_denom
    u_face = 1.0 - v_face - w_face

    # Clamp to edges/vertices when outside triangle interior
    cp = a * u_face[..., None] + b * v_face[..., None] + c * w_face[..., None]

    # Vertex A
    m_a = (d1 <= 0.0) & (d2 <= 0.0)
    cp = np.where(m_a[..., None], a, cp)
    # Vertex B
    m_b = (d3 >= 0.0) & (d4 <= d3)
    cp = np.where(m_b[..., None], b, cp)
    # Vertex C
    m_c = (d6 >= 0.0) & (d5 <= d6)
    cp = np.where(m_c[..., None], c, cp)
    # Edge AB
    m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0) & (~m_a) & (~m_b)
    v_ab = np.clip(d1 / np.where(np.abs(d1 - d3) > 1e-18, d1 - d3, 1.0), 0.0, 1.0)
    cp = np.where(m_ab[..., None], a + v_ab[..., None] * ab, cp)
    # Edge AC
    m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0) & (~m_a) & (~m_c)
    w_ac = np.clip(d2 / np.where(np.abs(d2 - d6) > 1e-18, d2 - d6, 1.0), 0.0, 1.0)
    cp = np.where(m_ac[..., None], a + w_ac[..., None] * ac, cp)
    # Edge BC
    m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0) & (~m_b) & (~m_c)
    num_bc = d4 - d3
    den_bc = (d4 - d3) + (d5 - d6)
    w_bc = np.clip(num_bc / np.where(np.abs(den_bc) > 1e-18, den_bc, 1.0), 0.0, 1.0)
    cp = np.where(m_bc[..., None], b + w_bc[..., None] * (c - b), cp)

    dist2 = np.sum((p - cp) ** 2, axis=-1)
    best = np.argmin(dist2, axis=1)
    row = np.arange(len(pts))
    closest = cp[row, best]
    best_tid = cand[row, best]
    return closest, tri_normals[best_tid]


def _enforce_corneal_clearance(
    delta: np.ndarray,
    pos: np.ndarray,
    tris: np.ndarray,
    cornea_mask: np.ndarray,
    orb_skin_mask: np.ndarray,
    eye_center: np.ndarray,
    min_clearance: float = 0.00015,
) -> np.ndarray:
    """Ensure orbital eyelid skin never penetrates ``eye_exteriors`` across t in [0, 1]."""
    _ = eye_center
    out = delta.copy()
    idx_lid = np.flatnonzero(orb_skin_mask)
    if len(idx_lid) == 0:
        return out

    cornea_tris = tris[cornea_mask[tris].all(1)]
    tri_a = pos[cornea_tris[:, 0]]
    tri_b = pos[cornea_tris[:, 1]]
    tri_c = pos[cornea_tris[:, 2]]
    fn = np.cross(tri_b - tri_a, tri_c - tri_a)
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    tree = cKDTree((tri_a + tri_b + tri_c) / 3.0)

    rest_pts = pos[idx_lid]
    closest0, n0 = _closest_points_on_triangles(rest_pts, tri_a, tri_b, tri_c, fn, tree)
    signed0 = np.einsum("ij,ij->i", rest_pts - closest0, n0)
    floor_per_v = np.where(signed0 >= 0.0, np.minimum(signed0, min_clearance) * 0.5, 0.0)

    alphas = np.linspace(0.10, 1.0, 19)
    total_push = np.zeros((len(idx_lid), 3), dtype=np.float64)
    for _ in range(4):
        worst_push = np.zeros((len(idx_lid), 3), dtype=np.float64)
        worst_mag = np.zeros(len(idx_lid), dtype=np.float64)
        any_fix = False
        for t in alphas:
            deformed = rest_pts + t * (out[idx_lid] + total_push)
            closest, normals = _closest_points_on_triangles(deformed, tri_a, tri_b, tri_c, fn, tree)
            signed = np.einsum("ij,ij->i", deformed - closest, normals)
            deficit = (floor_per_v + 2e-5) - signed
            moving = np.linalg.norm(out[idx_lid], axis=1) > 1e-5
            fix = moving & (deficit > 0.0)
            if np.any(fix):
                any_fix = True
                mag = np.minimum(deficit[fix] / t, 0.0025)
                better = mag > worst_mag[fix]
                idx_fix = np.flatnonzero(fix)[better]
                worst_mag[idx_fix] = mag[better]
                worst_push[idx_fix] = normals[fix][better] * mag[better, None]
        if not any_fix:
            break
        total_push = total_push + worst_push
        push_norms = np.linalg.norm(total_push, axis=1, keepdims=True)
        total_push = np.where(push_norms > 0.003, total_push * (0.003 / np.maximum(push_norms, 1e-12)), total_push)
    out[idx_lid] += total_push
    return out


def _solve_arkit_core(
    head_npz: Path = HEAD,
    *,
    reg_scale: float = 0.032,
    gamma: float = 0.10,
    eps: float = 2.5e-3,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Solve all 32 ARKit controls into (deltas_out, weights_mat) on GNM head topology."""
    with np.load(head_npz, allow_pickle=False) as ref:
        pos = ref["template_vertex_positions"].astype(np.float64)
        tris = ref["triangles"]
        eb_f32 = ref["expression_basis"]
        gnames = ref["vertex_group_names"].tolist()
        groups = ref["vertex_groups"]
        joints = ref["template_joint_positions"].astype(np.float64)

    g = {name: groups[i] > 0.5 for i, name in enumerate(gnames)}
    skin = g["skin"]
    sockets = g["eye_sockets"]
    eye_ext = g["eye_exteriors"]
    left_eye_g = g["left_eye"]
    right_eye_g = g["right_eye"]
    normals = _compute_skin_normals(pos, tris)
    rim_mask = _build_eyelid_rim_mask(tris, skin, sockets)

    channel_energy = np.sum(eb_f32.astype(np.float64) ** 2, axis=(1, 2))
    lead_energy = {
        "left_eye": float(channel_energy[0]),
        "right_eye": float(channel_energy[100]),
        "lower_face": float(channel_energy[200]),
    }

    # Pre-slice contiguous active vertex subsets per PCA channel block
    nz_l = np.flatnonzero(np.any(eb_f32[:100] != 0.0, axis=(0, 2)))
    nz_r = np.flatnonzero(np.any(eb_f32[100:200] != 0.0, axis=(0, 2)))
    nz_m = np.flatnonzero(np.any(eb_f32[200:350] != 0.0, axis=(0, 2)))
    nz_lr = np.union1d(nz_l, nz_r)
    nz_lm = np.union1d(nz_l, nz_m)
    nz_rm = np.union1d(nz_r, nz_m)

    blk_cache = {
        "L": (np.arange(0, 100), nz_l, np.ascontiguousarray(eb_f32[0:100][:, nz_l, :].reshape(100, -1))),
        "R": (np.arange(100, 200), nz_r, np.ascontiguousarray(eb_f32[100:200][:, nz_r, :].reshape(100, -1))),
        "LR": (np.arange(0, 200), nz_lr, np.ascontiguousarray(eb_f32[0:200][:, nz_lr, :].reshape(200, -1))),
        "M": (np.arange(200, 350), nz_m, np.ascontiguousarray(eb_f32[200:350][:, nz_m, :].reshape(150, -1))),
        "LM": (
            np.concatenate([np.arange(0, 100), np.arange(200, 350)]),
            nz_lm,
            np.ascontiguousarray(np.concatenate([eb_f32[0:100][:, nz_lm, :], eb_f32[200:350][:, nz_lm, :]], axis=0).reshape(250, -1)),
        ),
        "RM": (
            np.concatenate([np.arange(100, 200), np.arange(200, 350)]),
            nz_rm,
            np.ascontiguousarray(np.concatenate([eb_f32[100:200][:, nz_rm, :], eb_f32[200:350][:, nz_rm, :]], axis=0).reshape(250, -1)),
        ),
    }

    def _block_key(ch_list: tuple[int, ...]) -> str:
        has_l = 0 in ch_list
        has_r = 100 in ch_list
        has_m = 200 in ch_list
        if has_l and has_r:
            return "LR"
        if has_l and has_m:
            return "LM"
        if has_r and has_m:
            return "RM"
        if has_l:
            return "L"
        if has_r:
            return "R"
        return "M"

    n_pca = eb_f32.shape[0]
    deltas_out: dict[str, np.ndarray] = {}
    weights_mat = np.zeros((len(ARKIT_CONTROLS), n_pca), dtype=np.float32)

    for row_idx, name in enumerate(ARKIT_CONTROLS):
        ch_arr, nz_idx, B_f32 = blk_cache[_block_key(CONTROL_PCA_CHANNELS[name])]
        T, fit_w, supp_w, skin_env = _build_control_spec(name, pos, normals, g, joints, rim_mask)
        w_tot = fit_w[nz_idx] + gamma * supp_w[nz_idx]
        w_fit3 = np.repeat(fit_w[nz_idx], 3).astype(np.float32)
        w_tot3 = np.repeat(w_tot, 3).astype(np.float32)
        T_sub = T[nz_idx].reshape(-1).astype(np.float32)

        Bw = B_f32 * w_tot3[None, :]
        A = (Bw @ B_f32.T).astype(np.float64)
        diag_A = np.diag(A)

        is_l = ch_arr < 100
        is_r = (ch_arr >= 100) & (ch_arr < 200)
        is_m = ch_arr >= 200
        max_l = max(float(np.max(diag_A[is_l])) if np.any(is_l) else 1.0, 1e-12)
        max_r = max(float(np.max(diag_A[is_r])) if np.any(is_r) else 1.0, 1e-12)
        max_m = max(float(np.max(diag_A[is_m])) if np.any(is_m) else 1.0, 1e-12)

        rs = 0.008 if name.startswith("eyeBlink") else reg_scale
        lambda_c = np.empty(len(ch_arr), dtype=np.float64)
        for i, c in enumerate(ch_arr):
            if c < 100:
                blk_gram, s2 = max_l, channel_energy[c] / lead_energy["left_eye"]
            elif c < 200:
                blk_gram, s2 = max_r, channel_energy[c] / lead_energy["right_eye"]
            else:
                blk_gram, s2 = max_m, channel_energy[c] / lead_energy["lower_face"]
            lambda_c[i] = (rs * blk_gram) / (s2 + eps)
        A[np.diag_indices_from(A)] += lambda_c

        rhs = ((B_f32 * w_fit3[None, :]) @ T_sub).astype(np.float64)
        alpha = sp_linalg.solve(A, rhs, assume_a="pos")

        weights_mat[row_idx, ch_arr] = alpha.astype(np.float32)
        delta = np.zeros_like(pos)
        delta[nz_idx] = (alpha.astype(np.float32) @ B_f32).reshape(-1, 3).astype(np.float64)

        # Gate skin vertices by smooth C2 anatomical support envelope; preserve Mouth (~skin)
        delta[skin] *= skin_env[skin, None]
        if name in _UPPER_CONTROLS:
            delta[~skin] = 0.0

        # Corneal non-penetration for eye blinks over eye_exteriors across 0..100%
        if name == "eyeBlinkLeft":
            delta = _enforce_corneal_clearance(
                delta, pos, tris, eye_ext & left_eye_g, skin & g["left_orbital_region"], joints[2]
            )
        elif name == "eyeBlinkRight":
            delta = _enforce_corneal_clearance(
                delta, pos, tris, eye_ext & right_eye_g, skin & g["right_orbital_region"], joints[3]
            )

        deltas_out[name] = delta.astype(np.float32)

    return deltas_out, weights_mat


def solve_arkit_pca_weights(
    head_npz: Path = HEAD,
    *,
    reg_scale: float = 0.032,
    gamma: float = 0.10,
    eps: float = 2.5e-3,
) -> dict[str, np.ndarray]:
    """Return ``{control_name: alpha_383}`` PCA weights on GNM ``expression_basis``."""
    _, weights_mat = _solve_arkit_core(head_npz, reg_scale=reg_scale, gamma=gamma, eps=eps)
    return {name: weights_mat[i].copy() for i, name in enumerate(ARKIT_CONTROLS)}


def solve_arkit_basis(
    head_npz: Path = HEAD,
    *,
    cache_path: Path | None = None,
    reg_scale: float = 0.032,
    gamma: float = 0.10,
    eps: float = 2.5e-3,
) -> dict[str, np.ndarray]:
    """Solve all 32 ARKit control deltas (17821, 3) float32 on GNM head topology.

    Uses masked inverse-variance ridge regression onto region-matched GNM
    ``expression_basis`` PCA channels, followed by C2 skin support envelopes
    (preserving ``Mouth`` deltas) and corneal non-penetration projection.
    """
    head_npz = Path(head_npz)
    head_name = head_npz.name
    if cache_path is not None:
        cache_path = Path(cache_path)
        if cache_path.exists():
            with np.load(cache_path, allow_pickle=False) as cached:
                meta_ok = (
                    "reg_scale" in cached
                    and "gamma" in cached
                    and "eps" in cached
                    and "head_name" in cached
                    and np.isclose(float(cached["reg_scale"].item()), float(reg_scale), rtol=0.0, atol=1e-12)
                    and np.isclose(float(cached["gamma"].item()), float(gamma), rtol=0.0, atol=1e-12)
                    and np.isclose(float(cached["eps"].item()), float(eps), rtol=0.0, atol=1e-12)
                    and str(cached["head_name"].item()) == head_name
                )
                if (
                    meta_ok
                    and "controls" in cached
                    and cached["controls"].tolist() == list(ARKIT_CONTROLS)
                    and "deltas" in cached
                    and cached["deltas"].shape[0] == len(ARKIT_CONTROLS)
                ):
                    deltas_arr = cached["deltas"].astype(np.float32)
                    return {name: deltas_arr[i].copy() for i, name in enumerate(ARKIT_CONTROLS)}

    deltas_out, weights_mat = _solve_arkit_core(
        head_npz, reg_scale=reg_scale, gamma=gamma, eps=eps
    )

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        stacked = np.stack([deltas_out[c] for c in ARKIT_CONTROLS], axis=0).astype(np.float32)
        np.savez_compressed(
            cache_path,
            controls=np.asarray(ARKIT_CONTROLS),
            deltas=stacked,
            weights=weights_mat,
            reg_scale=np.asarray(float(reg_scale), dtype=np.float64),
            gamma=np.asarray(float(gamma), dtype=np.float64),
            eps=np.asarray(float(eps), dtype=np.float64),
            head_name=np.asarray(head_name),
        )

    return deltas_out


def remap_arkit_to_primitive(
    deltas_native: dict[str, np.ndarray],
    remap: np.ndarray,
) -> dict[str, np.ndarray]:
    """Map native (17821, 3) ARKit deltas onto a glTF primitive's vertex order."""
    remap_idx = np.asarray(remap, dtype=np.int64).reshape(-1)
    if remap_idx.size == 0:
        raise ValueError("remap must be non-empty")
    return {
        name: np.asarray(delta, dtype=np.float32)[remap_idx].copy()
        for name, delta in deltas_native.items()
    }


def _read_glb(rig_glb: Path) -> tuple[dict, bytes]:
    raw = Path(rig_glb).read_bytes()
    magic, version, length, size, kind = struct.unpack_from("<4sIII4s", raw)
    if magic != b"glTF" or version != 2 or length != len(raw) or kind != b"JSON":
        raise ValueError(f"Invalid GLB header: {rig_glb}")
    doc = json.loads(raw[20:20 + size])
    bin_len, bin_kind = struct.unpack_from("<I4s", raw, 20 + size)
    if bin_kind != b"BIN\0":
        raise ValueError(f"Invalid BIN chunk: {rig_glb}")
    bin_data = raw[28 + size:28 + size + bin_len]
    return doc, bin_data


def extract_glb_remaps(rig_glb: Path) -> dict[str, np.ndarray]:
    """Extract native-vertex remaps keyed by mesh name from a rigged Studio GLB."""
    doc, bin_data = _read_glb(rig_glb)
    meta = doc.get("extras", {}).get("gnm")
    if not meta or "maps" not in meta:
        raise ValueError(f"Missing extras.gnm.maps in rigged GLB: {rig_glb}")

    views = doc["bufferViews"]
    remaps: dict[str, np.ndarray] = {}
    for mesh in doc.get("meshes", []):
        mname = mesh.get("name", f"mesh_{len(remaps)}")
        for p_idx, prim in enumerate(mesh.get("primitives", [])):
            pos_acc = prim["attributes"]["POSITION"]
            bv_idx = meta["maps"].get(str(pos_acc))
            if bv_idx is None:
                bv_idx = meta["maps"].get(pos_acc)
            if bv_idx is None:
                raise ValueError(f"Missing map for POSITION accessor {pos_acc}")
            bv = views[int(bv_idx)]
            off = bv.get("byteOffset", 0)
            arr = np.frombuffer(bin_data, dtype="<u2", count=bv["byteLength"] // 2, offset=off).copy()
            key = mname if p_idx == 0 else f"{mname}_{p_idx}"
            remaps[key] = arr
    return remaps


def extract_glb_atlas_info(rig_glb: Path) -> dict:
    """Return embedded skin atlas image dimensions and primitive counts from a Studio GLB."""
    doc, bin_data = _read_glb(rig_glb)
    images_info = []
    for img in doc.get("images", []):
        bv = doc["bufferViews"][img["bufferView"]]
        off = bv.get("byteOffset", 0)
        blob = bin_data[off:off + bv["byteLength"]]
        w = h = None
        if blob[:8] == b"\x89PNG\r\n\x1a\n" and len(blob) >= 24:
            w, h = struct.unpack(">II", blob[16:24])
        images_info.append({"mimeType": img.get("mimeType"), "width": w, "height": h})
    return {"images": images_info, "meshNames": [m.get("name") for m in doc.get("meshes", [])]}


def extract_character_native_positions(
    rig_glb: Path,
    head_npz: Path = HEAD,
) -> np.ndarray:
    """Reconstruct full native (17821, 3) fitted character vertex positions from a rigged GLB."""
    doc, bin_data = _read_glb(rig_glb)
    meta = doc.get("extras", {}).get("gnm")
    if not meta or "maps" not in meta:
        raise ValueError(f"Missing extras.gnm.maps in rigged GLB: {rig_glb}")

    with np.load(head_npz, allow_pickle=False) as ref:
        full = ref["template_vertex_positions"].astype(np.float64).copy()

    views = doc["bufferViews"]
    accessors = doc["accessors"]
    for mesh in doc.get("meshes", []):
        for prim in mesh.get("primitives", []):
            pos_acc_idx = prim["attributes"]["POSITION"]
            bv_idx = meta["maps"].get(str(pos_acc_idx), meta["maps"].get(pos_acc_idx))
            if bv_idx is None:
                continue
            bv_map = views[int(bv_idx)]
            remap = np.frombuffer(
                bin_data, dtype="<u2", count=bv_map["byteLength"] // 2, offset=bv_map.get("byteOffset", 0)
            )
            acc = accessors[pos_acc_idx]
            bv_pos = views[acc["bufferView"]]
            off = bv_pos.get("byteOffset", 0) + acc.get("byteOffset", 0)
            pos = np.frombuffer(bin_data, dtype="<f4", count=acc["count"] * 3, offset=off).reshape(-1, 3)
            full[remap] = pos.astype(np.float64)
    return full


def solve_anatomical_arkit_and_psd(
    head_npz: Path = HEAD,
    *,
    rig_glb: Path | None = None,
    character_pos: np.ndarray | None = None,
    cache_path: Path | None = None,
    reg_scale: float = 0.032,
    gamma: float = 0.10,
    eps: float = 2.5e-3,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    """Solve character-adapted ARKit controls + residual Pose-Space Correctives (PSD).

    Applies geodesic muscle deformation fields, curved nasolabial fold mechanics,
    volume-preserving cheek fat-pad displacement, cheek-eyelid coupling, and
    LLSAN/LLS nasal-upper-lip coupling directly on the generated character mesh.
    """
    if __package__:
        from . import facial_anatomy
    else:
        import facial_anatomy

    base_deltas = solve_arkit_basis(
        head_npz, cache_path=cache_path, reg_scale=reg_scale, gamma=gamma, eps=eps
    )
    with np.load(head_npz, allow_pickle=False) as ref:
        tpos = ref["template_vertex_positions"].astype(np.float64)
        tris = ref["triangles"]
        eb = ref["expression_basis"]
        gnames = ref["vertex_group_names"].tolist()
        groups = {name: ref["vertex_groups"][i] > 0.5 for i, name in enumerate(gnames)}
        joints = ref["template_joint_positions"].astype(np.float64)

    if character_pos is not None:
        char_pos = np.asarray(character_pos, dtype=np.float64)
    elif rig_glb is not None:
        char_pos = extract_character_native_positions(Path(rig_glb), head_npz=head_npz)
    else:
        char_pos = tpos

    # Recompute character eye joint centers from fitted eye geometry when available
    char_joints = joints.copy()
    for j_idx, side_key in ((2, "left_eye"), (3, "right_eye")):
        eye_mask = groups.get(side_key)
        if eye_mask is not None and np.any(eye_mask):
            char_joints[j_idx] = char_pos[eye_mask].mean(axis=0)

    anat = facial_anatomy.build_anatomical_rig_enhancements(
        char_pos, tris, groups, base_deltas, joints=char_joints, expression_basis=eb, head_npz=head_npz
    )
    return anat["enhanced_arkit"], anat["psd_deltas"], anat


def save_arkit_bundle(
    bundle_path: Path,
    deltas_native: dict[str, np.ndarray],
    *,
    rig_glb: Path | None = None,
    psd_deltas: dict[str, np.ndarray] | None = None,
    metadata: dict | None = None,
) -> Path:
    """Save ARKit native deltas, optional PSD correctives, and GLB remap/atlas metadata."""
    bundle_path = Path(bundle_path)
    bundle_path.parent.mkdir(parents=True, exist_ok=True)
    controls = [name for name in ARKIT_CONTROLS if name in deltas_native]
    if len(controls) != len(ARKIT_CONTROLS):
        missing = sorted(set(ARKIT_CONTROLS) - set(deltas_native))
        raise ValueError(f"Missing ARKit controls in bundle: {missing}")

    payload: dict[str, np.ndarray] = {
        "controls": np.asarray(controls),
        "deltas": np.stack([np.asarray(deltas_native[c], dtype=np.float32) for c in controls], axis=0),
    }
    meta_out = dict(metadata or {})
    if psd_deltas:
        psd_names = list(psd_deltas.keys())
        payload["psd_controls"] = np.asarray(psd_names)
        payload["psd_deltas"] = np.stack(
            [np.asarray(psd_deltas[k], dtype=np.float32) for k in psd_names], axis=0
        )
        meta_out["psd_controls"] = psd_names
    if rig_glb is not None:
        rig_glb = Path(rig_glb)
        remaps = extract_glb_remaps(rig_glb)
        atlas_info = extract_glb_atlas_info(rig_glb)
        meta_out["rig_glb"] = str(rig_glb)
        meta_out["remap_keys"] = list(remaps.keys())
        meta_out["atlas_info"] = atlas_info
        for rname, rarr in remaps.items():
            payload[f"remap__{rname}"] = np.asarray(rarr, dtype=np.uint16)

    payload["metadata_json"] = np.asarray(json.dumps(meta_out, sort_keys=True))
    np.savez_compressed(bundle_path, **payload)
    return bundle_path


def load_arkit_bundle(bundle_path: Path) -> tuple[dict[str, np.ndarray], dict]:
    """Load ARKit native deltas, optional PSD correctives, and metadata/remaps from an .npz bundle."""
    with np.load(Path(bundle_path), allow_pickle=False) as data:
        controls = data["controls"].tolist()
        deltas_arr = data["deltas"].astype(np.float32)
        deltas = {name: deltas_arr[i].copy() for i, name in enumerate(controls)}
        meta = json.loads(str(data["metadata_json"].item())) if "metadata_json" in data else {}
        remaps: dict[str, np.ndarray] = {}
        for key in data.files:
            if key.startswith("remap__"):
                remaps[key[len("remap__"):]] = data[key].copy()
        psd_deltas: dict[str, np.ndarray] = {}
        if "psd_controls" in data and "psd_deltas" in data:
            p_names = data["psd_controls"].tolist()
            p_arr = data["psd_deltas"].astype(np.float32)
            psd_deltas = {name: p_arr[i].copy() for i, name in enumerate(p_names)}
        info = {"metadata": meta, "remaps": remaps, "psd_deltas": psd_deltas}
    return deltas, info
