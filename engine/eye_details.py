"""Dynamic pupil dilation/animation, eyelid contact, tear meniscus/caruncle,
barycentrically attached 3D eyelashes, binocular gaze, and periocular compression wrinkles.

All components operate strictly on native Google GNM topology & joints:
- Does NOT change the meaning or indexing of GNM's 383 expression channels.
- Appends 4 independent supplementary pupil targets on `eye_interiors`:
    `eyePupilDilateLeft`, `eyePupilConstrictLeft`,
    `eyePupilDilateRight`, `eyePupilConstrictRight`
- Generates lightweight barycentrically attached `Eyelashes` and `TearMeniscus`
  meshes whose morph targets transfer directly from `GNM Head` so they follow
  every GNM expression in both Studio WebGL and exported rigged GLBs.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

import numpy as np

from .eye_reconstruction import (
    DEFAULT_CORNEA_IOR,
    MAX_PUPIL_DIAMETER_MM,
    MIN_PUPIL_DIAMETER_MM,
    MIN_SCLERAL_SHELL_GAP_MM,
    OcularTopology,
    SingleEyeFit,
    load_ocular_topology,
)


PUPIL_TARGET_NAMES = (
    "eyePupilDilateLeft",
    "eyePupilConstrictLeft",
    "eyePupilDilateRight",
    "eyePupilConstrictRight",
)


# ---------------------------------------------------------------------------
# 1. Dynamic Nonlinear Radial Pupil Morph Targets (Section 6)
# ---------------------------------------------------------------------------

def build_pupil_morph_targets(
    refined_vertices_m: np.ndarray,
    fits: dict[str, SingleEyeFit],
    head_npz: Path | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Compute 4 independent nonlinear radial pupil dilation/constriction morph deltas.

    Radial mapping:
        u = (r - r_p0) / (r_i - r_p0)
        u_nl(u) = clamp(u + alpha * sin(pi * u) * (1 - u)^0.7, 0, 1)
        r'(u) = r_p + u_nl(u) * (r_i - r_p)

    - Keeps outer iris boundary r_i strictly stationary (0 displacement on limbus & sclera).
    - Preserves collarette proportion via nonlinear radial redistribution.
    - Introduces subtle peripheral z-corrugation (contraction folds) during dilation.
    - Vertices carry their native polar UVs seamlessly with zero texture sliding.
    """
    topo = load_ocular_topology(head_npz)
    g = topo.groups
    v_mm = np.asarray(refined_vertices_m, dtype=np.float64) * 1000.0
    n_verts = len(v_mm)

    deltas: dict[str, np.ndarray] = {
        name: np.zeros((n_verts, 3), dtype=np.float32) for name in PUPIL_TARGET_NAMES
    }
    meta: dict[str, Any] = {}

    for side, cap in (("left", "Left"), ("right", "Right")):
        fit = fits[side]
        eyekey = f"{side}_eye"
        c = fit.rotation_center_mm

        int_ids = np.flatnonzero(g[eyekey] & g["eye_interiors"])
        is_pupil = g["pupils"][int_ids]
        is_iris = g["irises"][int_ids]

        rel = v_mm[int_ids] - c
        rxy = np.hypot(rel[:, 0], rel[:, 1])
        ang = np.arctan2(rel[:, 1], rel[:, 0])

        r_p0 = float(rxy[is_pupil].max())
        r_i = float(rxy[is_iris].max())
        # Scale physiological 2.0..8.0 mm range safely to this character's iris diameter
        # (never exceeding 0.80 * r_i so the peripheral iris stroma remains visible & fold-free)
        scale_iris = (r_i * 2.0) / 11.6
        r_min = float(np.clip((MIN_PUPIL_DIAMETER_MM * 0.5) * scale_iris, 0.85, r_p0 * 0.80))
        r_max = float(np.clip((MAX_PUPIL_DIAMETER_MM * 0.5) * scale_iris, r_p0 * 1.25, r_i * 0.78))

        def _compute_delta(target_rp: float, is_dilate: bool) -> np.ndarray:
            d = np.zeros((n_verts, 3), dtype=np.float64)
            # Collarette-preserving nonlinearity: positive alpha pushes stroma outward slightly
            # near the collarette during dilation and stretches smoothly during constriction.
            alpha = 0.14 if is_dilate else -0.09
            for k, vid in enumerate(int_ids):
                r = rxy[k]
                if not is_iris[k]:
                    # Sclera stays 100% stationary
                    continue
                if r < 1e-4:
                    continue
                ca, sa = math.cos(ang[k]), math.sin(ang[k])
                if is_pupil[k]:
                    # Scale pupil interior rings proportionally from 0..r_p0 -> 0..target_rp
                    frac = r / max(r_p0, 1e-5)
                    r_new = frac * target_rp
                    # Optical cavity widens smoothly when dilated
                    dz = -0.08 * (1.0 - frac) if is_dilate else 0.05 * (1.0 - frac)
                else:
                    # Iris stroma annulus [r_p0, r_i] -> [target_rp, r_i]
                    u = float(np.clip((r - r_p0) / max(r_i - r_p0, 1e-5), 0.0, 1.0))
                    if u >= 0.975:
                        # Outer limbus boundary strictly stationary!
                        continue
                    u_nl = float(np.clip(u + alpha * math.sin(math.pi * u) * ((1.0 - u) ** 0.7), 0.0, 1.0))
                    # Smoothly clamp to 1.0 as u approaches 0.975 so no jump occurs at limbus ring
                    r_new = target_rp + u_nl * (r_i - target_rp)
                    # Peripheral contraction folds: subtle concentric z-corrugation in outer iris (u in 0.45..0.92)
                    if is_dilate:
                        fold_env = math.sin(math.pi * np.clip((u - 0.35) / 0.60, 0.0, 1.0))
                        dz = 0.085 * fold_env * math.sin(3.0 * math.pi * u)
                    else:
                        # Stretched iris flattens slightly anteriorly
                        dz = -0.03 * math.sin(math.pi * u)
                d[vid, 0] = (r_new - r) * ca
                d[vid, 1] = (r_new - r) * sa
                d[vid, 2] = dz
            return (d / 1000.0).astype(np.float32)

        deltas[f"eyePupilDilate{cap}"] = _compute_delta(r_max, is_dilate=True)
        deltas[f"eyePupilConstrict{cap}"] = _compute_delta(r_min, is_dilate=False)
        meta[side] = {
            "neutral_pupil_diameter_mm": round(r_p0 * 2.0, 3),
            "min_pupil_diameter_mm": round(r_min * 2.0, 3),
            "max_pupil_diameter_mm": round(r_max * 2.0, 3),
            "iris_diameter_mm": round(r_i * 2.0, 3),
        }

    return deltas, meta


def pupil_diameter_to_morph_weights(
    diameter_mm: float,
    neutral_mm: float,
    min_mm: float,
    max_mm: float,
) -> tuple[float, float]:
    """Convert target pupil diameter (mm) to (dilate_weight, constrict_weight) in [0, 1]."""
    d = float(np.clip(diameter_mm, min_mm, max_mm))
    if d >= neutral_mm:
        w_dil = (d - neutral_mm) / max(max_mm - neutral_mm, 1e-4)
        return float(np.clip(w_dil, 0.0, 1.0)), 0.0
    w_con = (neutral_mm - d) / max(neutral_mm - min_mm, 1e-4)
    return 0.0, float(np.clip(w_con, 0.0, 1.0))


# ---------------------------------------------------------------------------
# 2. Physiological Pupil Animation Dynamics (Section 7)
# ---------------------------------------------------------------------------

@dataclass
class PupilDynamicsConfig:
    """Parameters for physiologically plausible asymmetric pupil dynamics."""
    min_diameter_mm: float = 2.0
    max_diameter_mm: float = 7.8
    neutral_diameter_mm: float = 3.8
    tau_constrict_s: float = 0.22     # fast parasympathetic sphincter constriction
    tau_dilate_s: float = 0.85        # slower sympathetic dilator redilation
    reflex_delay_s: float = 0.20      # physiological pupillary light reflex latency
    hippus_amplitude_mm: float = 0.10 # subtle physiological pupil oscillation
    hippus_freq_hz: float = 0.24
    consensual_coupling: float = 0.92 # bilateral consensual reflex coupling (0..1)
    near_miosis_max_mm: float = 1.15  # near-focus accommodation/convergence constriction
    arousal_max_mm: float = 0.95      # emotional/cognitive sympathetic dilation


class PupilDynamics:
    """Stateful ODE integrator for binocular physiological pupil response.

    Implements:
        dD/dt = (D_target(t - delay) - D) / tau
    with tau = tau_constrict when D_target < D and tau = tau_dilate when D_target > D.

    Scene illumination is parameterized as normalized luminance L in [0, 1]
    (0 = dark-adapted scotopic ~0.01 cd/m^2, 0.5 = indoor studio ~120 cd/m^2,
     1.0 = bright daylight/key light ~4000 cd/m^2).
    """

    def __init__(self, config: PupilDynamicsConfig | None = None):
        self.cfg = config or PupilDynamicsConfig()
        self.time_s: float = 0.0
        self.left_mm: float = self.cfg.neutral_diameter_mm
        self.right_mm: float = self.cfg.neutral_diameter_mm
        self._queue: deque[tuple[float, float, float]] = deque()

    def target_diameter_mm(
        self,
        illumination: float,
        *,
        focus_distance_m: float = 2.5,
        arousal: float = 0.0,
    ) -> float:
        """Compute steady-state physiological target pupil diameter for normalized illumination."""
        cfg = self.cfg
        lum = float(np.clip(illumination, 0.0, 1.0))
        # Log-sigmoidal Stanley-Davies / Watson-Yellott luminance response curve:
        # maps lum=0 -> max_diameter, lum=0.5 -> ~3.6 mm, lum=1 -> min_diameter
        log_l = (lum - 0.38) * 5.2
        sig = 1.0 / (1.0 + math.exp(log_l))
        d_lum = cfg.min_diameter_mm + (cfg.max_diameter_mm - cfg.min_diameter_mm) * sig

        # Near-focus miosis (near triad: accommodation + convergence + miosis, active below 1.2 m)
        dist = max(0.15, float(focus_distance_m))
        diopters = max(0.0, (1.0 / dist) - (1.0 / 1.5))
        near_factor = float(np.clip(diopters / 4.0, 0.0, 1.0))
        d_near = -cfg.near_miosis_max_mm * near_factor

        # Sympathetic emotional/cognitive arousal dilation
        d_arousal = cfg.arousal_max_mm * float(np.clip(arousal, 0.0, 1.0))

        return float(np.clip(d_lum + d_near + d_arousal, cfg.min_diameter_mm, cfg.max_diameter_mm))

    def step(
        self,
        dt_s: float,
        *,
        illumination_left: float = 0.5,
        illumination_right: float | None = None,
        focus_distance_m: float = 2.5,
        arousal: float = 0.0,
        manual_left_mm: float | None = None,
        manual_right_mm: float | None = None,
    ) -> tuple[float, float]:
        """Advance pupil diameters by dt_s seconds and return (left_mm, right_mm)."""
        dt = float(np.clip(dt_s, 1e-4, 0.25))
        self.time_s += dt
        cfg = self.cfg

        lum_r = illumination_left if illumination_right is None else illumination_right
        # Consensual reflex averages afferent luminance across both retinae
        c = cfg.consensual_coupling
        eff_l = (1.0 - 0.5 * c) * illumination_left + (0.5 * c) * lum_r
        eff_r = (1.0 - 0.5 * c) * lum_r + (0.5 * c) * illumination_left

        tgt_l_now = (
            float(np.clip(manual_left_mm, cfg.min_diameter_mm, cfg.max_diameter_mm))
            if manual_left_mm is not None
            else self.target_diameter_mm(eff_l, focus_distance_m=focus_distance_m, arousal=arousal)
        )
        tgt_r_now = (
            float(np.clip(manual_right_mm, cfg.min_diameter_mm, cfg.max_diameter_mm))
            if manual_right_mm is not None
            else self.target_diameter_mm(eff_r, focus_distance_m=focus_distance_m, arousal=arousal)
        )

        # Reflex latency buffer (bypass latency for direct manual slider dragging)
        if manual_left_mm is None and manual_right_mm is None and cfg.reflex_delay_s > 0.0:
            self._queue.append((self.time_s, tgt_l_now, tgt_r_now))
            delayed_l, delayed_r = tgt_l_now, tgt_r_now
            while self._queue and (self.time_s - self._queue[0][0]) >= cfg.reflex_delay_s:
                _, delayed_l, delayed_r = self._queue.popleft()
            if self._queue:
                # Use oldest queued sample if latency hasn't elapsed yet on first frames
                _, oldest_l, oldest_r = self._queue[0]
                if (self.time_s - self._queue[0][0]) < cfg.reflex_delay_s and self.time_s <= cfg.reflex_delay_s:
                    delayed_l, delayed_r = self.left_mm, self.right_mm
            tgt_l, tgt_r = delayed_l, delayed_r
        else:
            self._queue.clear()
            tgt_l, tgt_r = tgt_l_now, tgt_r_now

        # Subtle physiological hippus oscillation (two incommensurate low frequencies)
        hippus = cfg.hippus_amplitude_mm * (
            0.65 * math.sin(2.0 * math.pi * cfg.hippus_freq_hz * self.time_s)
            + 0.35 * math.sin(2.0 * math.pi * (cfg.hippus_freq_hz * 1.47) * self.time_s + 1.1)
        )
        if manual_left_mm is None:
            tgt_l = float(np.clip(tgt_l + hippus, cfg.min_diameter_mm, cfg.max_diameter_mm))
        if manual_right_mm is None:
            tgt_r = float(np.clip(tgt_r + hippus, cfg.min_diameter_mm, cfg.max_diameter_mm))

        # Asymmetric exponential integration (exact unconditionally stable step)
        def _advance(cur: float, tgt: float) -> float:
            tau = cfg.tau_constrict_s if tgt < cur else cfg.tau_dilate_s
            alpha = 1.0 - math.exp(-dt / max(tau, 1e-3))
            return float(np.clip(cur + (tgt - cur) * alpha, cfg.min_diameter_mm, cfg.max_diameter_mm))

        self.left_mm = _advance(self.left_mm, tgt_l)
        self.right_mm = _advance(self.right_mm, tgt_r)
        return self.left_mm, self.right_mm


# ---------------------------------------------------------------------------
# 3. Barycentric Auxiliary Ocular Mesh Structures (Sections 11 & 12)
# ---------------------------------------------------------------------------

@dataclass
class BarycentricMesh:
    """Auxiliary mesh whose vertices deform via barycentric attachment to `GNM Head`."""
    name: str
    vertices_m: np.ndarray          # (M, 3) float32
    normals: np.ndarray             # (M, 3) float32
    uvs: np.ndarray                 # (M, 2) float32
    triangles: np.ndarray           # (T, 3) int32
    parent_tris: np.ndarray         # (M,) int32 triangle index into GNM head triangles
    bary_coords: np.ndarray         # (M, 3) float32 barycentric weights (w0, w1, w2)
    local_offsets_m: np.ndarray     # (M, 3) float32 offset in parent triangle's local (T, B, N) frame
    material_params: dict[str, Any] = field(default_factory=dict)

    def deform_with_head(
        self,
        neutral_head_m: np.ndarray,
        deformed_head_m: np.ndarray,
        head_tris: np.ndarray,
        eye_collision_spheres: list[tuple[np.ndarray, float]] | None = None,
    ) -> np.ndarray:
        """Evaluate auxiliary mesh vertices under ANY deformed GNM head pose."""
        tri_verts_0 = neutral_head_m[head_tris[self.parent_tris]]   # (M, 3, 3)
        tri_verts_1 = deformed_head_m[head_tris[self.parent_tris]]  # (M, 3, 3)

        # Compute local orthonormal frame (T, B, N) on each deformed parent triangle
        def _frame(tv: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            e1 = tv[:, 1] - tv[:, 0]
            e2 = tv[:, 2] - tv[:, 0]
            t_vec = e1 / np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-9)
            n_raw = np.cross(e1, e2)
            n_vec = n_raw / np.maximum(np.linalg.norm(n_raw, axis=1, keepdims=True), 1e-9)
            b_vec = np.cross(n_vec, t_vec)
            return t_vec, b_vec, n_vec

        t1, b1, n1 = _frame(tri_verts_1)
        w = self.bary_coords
        base_pos = w[:, 0:1] * tri_verts_1[:, 0] + w[:, 1:2] * tri_verts_1[:, 1] + w[:, 2:3] * tri_verts_1[:, 2]
        off = self.local_offsets_m
        pos = base_pos + off[:, 0:1] * t1 + off[:, 1:2] * b1 + off[:, 2:3] * n1

        # Optional collision clamping against eyeball/cornea spheres (prevents lash-globe penetration)
        if eye_collision_spheres:
            for center_m, min_r_m in eye_collision_spheres:
                rel = pos - center_m[None, :]
                dist = np.linalg.norm(rel, axis=1)
                inside = dist < min_r_m
                if np.any(inside):
                    u = rel[inside] / np.maximum(dist[inside, None], 1e-8)
                    pos[inside] = center_m[None, :] + u * min_r_m

        return pos.astype(np.float32)


def _compute_normals(v: np.ndarray, tris: np.ndarray) -> np.ndarray:
    a, b, c = v[tris].transpose(1, 0, 2)
    fn = np.cross(b - a, c - a)
    vn = np.zeros_like(v, dtype=np.float64)
    for i in range(3):
        np.add.at(vn, tris[:, i], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-10)
    return vn.astype(np.float32)


def _bind_points_to_skin_triangles(
    points_m: np.ndarray,
    head_m: np.ndarray,
    head_tris: np.ndarray,
    candidate_tri_indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Attach each 3D point to its nearest candidate skin triangle with barycentric coords + local TBN offset."""
    cand_tris = head_tris[candidate_tri_indices]
    v0 = head_m[cand_tris[:, 0]]
    v1 = head_m[cand_tris[:, 1]]
    v2 = head_m[cand_tris[:, 2]]
    centroids = (v0 + v1 + v2) / 3.0

    # For each point, find closest centroid among candidate skin triangles (fast & exact locally)
    m = len(points_m)
    parent_tris = np.empty(m, dtype=np.int32)
    bary_coords = np.empty((m, 3), dtype=np.float32)
    local_offsets = np.empty((m, 3), dtype=np.float32)

    for i in range(m):
        p = points_m[i]
        dists = np.einsum("ij,ij->i", centroids - p, centroids - p)
        best = int(np.argmin(dists))
        tri_id = int(candidate_tri_indices[best])
        a, b, c = v0[best], v1[best], v2[best]

        # Project p onto triangle plane to obtain clamped barycentric coords
        e1 = b - a
        e2 = c - a
        t_vec = e1 / max(float(np.linalg.norm(e1)), 1e-9)
        n_raw = np.cross(e1, e2)
        n_vec = n_raw / max(float(np.linalg.norm(n_raw)), 1e-9)
        b_vec = np.cross(n_vec, t_vec)

        ap = p - a
        d00 = float(np.dot(e1, e1))
        d01 = float(np.dot(e1, e2))
        d11 = float(np.dot(e2, e2))
        d20 = float(np.dot(ap, e1))
        d21 = float(np.dot(ap, e2))
        denom = d00 * d11 - d01 * d01
        if abs(denom) > 1e-12:
            bv = (d11 * d20 - d01 * d21) / denom
            bw = (d00 * d21 - d01 * d20) / denom
            bu = 1.0 - bv - bw
            # Clamp to simplex
            bary = np.clip(np.array([bu, bv, bw], dtype=np.float64), 0.0, 1.0)
            bary /= max(float(bary.sum()), 1e-8)
        else:
            bary = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64)

        anchor = bary[0] * a + bary[1] * b + bary[2] * c
        delta = p - anchor
        parent_tris[i] = tri_id
        bary_coords[i] = bary.astype(np.float32)
        local_offsets[i] = np.array([np.dot(delta, t_vec), np.dot(delta, b_vec), np.dot(delta, n_vec)], dtype=np.float32)

    return parent_tris, bary_coords, local_offsets


def build_tear_meniscus_and_caruncle(
    refined_vertices_m: np.ndarray,
    fits: dict[str, SingleEyeFit],
    head_npz: Path | None = None,
) -> BarycentricMesh:
    """Construct localized wet tear meniscus + medial lacrimal caruncle / plica semilunaris geometry.

    - Lower tear meniscus: delicate ~0.55 mm concave wet strip nestled directly along
      the lower eyelid waterline against the eyeball for crisp moisture highlight.
    - Lacrimal caruncle & plica semilunaris: subtle anatomical pink fleshy mound & crescent
      fold seated cleanly in the medial canthus nook.
    - Attached via barycentric coordinates to `GNM Head` rim triangles so it tracks all expressions.
    """
    topo = load_ocular_topology(head_npz)
    g = topo.groups
    v_mm = np.asarray(refined_vertices_m, dtype=np.float64) * 1000.0
    tris = topo.triangles

    all_verts: list[np.ndarray] = []
    all_uvs: list[np.ndarray] = []
    all_faces: list[list[int]] = []
    # Keep track of root anchor points for clean barycentric binding
    anchor_pts_mm: list[np.ndarray] = []

    skin_tris_idx = np.flatnonzero(g["skin"][tris].all(1))
    # Restrict candidate binding triangles to immediate periocular rim/socket skin
    orb_mask = g["eye_sockets"] | g["left_orbital_region"] | g["right_orbital_region"]
    cand_tris = skin_tris_idx[orb_mask[tris[skin_tris_idx]].any(1)]

    for side in ("left", "right"):
        fit = fits[side]
        c_eye = fit.rotation_center_mm
        R_shell = fit.eyeball_radius_mm + MIN_SCLERAL_SHELL_GAP_MM
        lo_rim = topo.lower_lid_rim[side]  # medial -> lateral
        up_rim = topo.upper_lid_rim[side]

        # ---- A. Delicate Lower Tear Meniscus Ribbon (spans 8%..94% of lower lid waterline) ----
        pts_lo = v_mm[lo_rim]
        n_seg = len(pts_lo)
        # Resample smoothly to 22 stations along the lower lid waterline
        t_orig = np.linspace(0.0, 1.0, n_seg)
        t_samp = np.linspace(0.06, 0.94, 22)
        curve = np.column_stack([np.interp(t_samp, t_orig, pts_lo[:, d]) for d in range(3)])

        base_idx = len(all_verts)
        for i, p in enumerate(curve):
            u_s = i / max(len(curve) - 1, 1)
            # Taper meniscus height gently to 0 at medial & lateral canthi
            taper = math.sin(math.pi * u_s) ** 0.55
            h_mm = 0.52 * taper

            # Radial direction from eyeball center -> waterline point
            rad = p - c_eye
            rad_n = rad / max(float(np.linalg.norm(rad)), 1e-6)
            # Tangent along lid and approximate upward normal on globe surface
            if i < len(curve) - 1:
                tang = curve[i + 1] - p
            else:
                tang = p - curve[i - 1]
            tang /= max(float(np.linalg.norm(tang)), 1e-6)
            up_surf = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            up_surf = up_surf - np.dot(up_surf, rad_n) * rad_n
            up_surf /= max(float(np.linalg.norm(up_surf)), 1e-6)

            # 3-vertex cross section:
            #  0: resting cleanly on eyeball tear film just above lid margin
            #  1: concave wet trough midpoint
            #  2: seated on inner lower lid waterline margin
            p_globe = c_eye + rad_n * (R_shell + 0.14) + up_surf * h_mm
            p_mid = 0.5 * (p_globe + p) - rad_n * (0.08 * taper) + np.array([0.0, 0.0, 0.10 * taper])
            p_lid = p + np.array([0.0, 0.08 * taper, -0.05])

            for k_row, pt in enumerate((p_globe, p_mid, p_lid)):
                all_verts.append(pt)
                # UV.y in [0.0, 0.45] marks translucent wet tear film
                all_uvs.append(np.array([u_s, 0.05 + 0.18 * k_row], dtype=np.float32))
                anchor_pts_mm.append(p)

        for i in range(len(curve) - 1):
            r0 = base_idx + i * 3
            r1 = base_idx + (i + 1) * 3
            for k in range(2):
                a0, a1 = r0 + k, r0 + k + 1
                b0, b1 = r1 + k, r1 + k + 1
                if side == "left":
                    all_faces.append([a0, b0, b1])
                    all_faces.append([a0, b1, a1])
                else:
                    all_faces.append([a0, b1, b0])
                    all_faces.append([a0, a1, b1])

        # ---- B. Lacrimal Caruncle & Plica Semilunaris (medial canthus pink tissue) ----
        med_p = v_mm[topo.medial_canthus_vid[side]]
        lat_p = v_mm[topo.lateral_canthus_vid[side]]
        to_lat = lat_p - med_p
        to_lat /= max(float(np.linalg.norm(to_lat)), 1e-6)
        up_v = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        fwd_v = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        # Caruncle sits ~1.3 mm laterally inside the medial canthus nook, hugging the globe
        car_center = med_p + to_lat * 1.45 - fwd_v * 0.45
        # Push caruncle gently onto the globe surface (+0.15 mm) so it never sinks inside the eyeball
        rel_car = car_center - c_eye
        d_car = float(np.linalg.norm(rel_car))
        if d_car < R_shell + 0.18:
            car_center = c_eye + (rel_car / max(d_car, 1e-6)) * (R_shell + 0.18)

        # Build a clean 10x7 ellipsoid dome (caruncle + plica crescent) facing +Z
        nu, nv = 10, 6
        c_base = len(all_verts)
        rx_mm, ry_mm, rz_mm = 1.65, 1.25, 0.85
        for iv in range(nv):
            phi = (iv / (nv - 1)) * (math.pi * 0.52)  # 0 at apex, ~pi/2 at base
            for iu in range(nu):
                th = (iu / nu) * 2.0 * math.pi
                lx = rx_mm * math.sin(phi) * math.cos(th)
                ly = ry_mm * math.sin(phi) * math.sin(th)
                lz = rz_mm * math.cos(phi)
                # Slight lateral tail for plica semilunaris crescent fold
                if lx > 0:
                    lx *= 1.22
                pt = car_center + to_lat * lx + up_v * ly + fwd_v * lz
                # Enforce non-penetration with eyeball
                rel_p = pt - c_eye
                dp = float(np.linalg.norm(rel_p))
                if dp < R_shell + 0.12:
                    pt = c_eye + (rel_p / max(dp, 1e-6)) * (R_shell + 0.12)
                all_verts.append(pt)
                # UV.y in [0.55, 0.95] marks moist pink caruncle tissue
                all_uvs.append(np.array([iu / nu, 0.58 + 0.34 * (iv / (nv - 1))], dtype=np.float32))
                anchor_pts_mm.append(med_p)

        for iv in range(nv - 1):
            for iu in range(nu):
                iu2 = (iu + 1) % nu
                a = c_base + iv * nu + iu
                b = c_base + iv * nu + iu2
                c = c_base + (iv + 1) * nu + iu2
                d = c_base + (iv + 1) * nu + iu
                all_faces.append([a, b, c])
                all_faces.append([a, c, d])

    verts_m = (np.asarray(all_verts, dtype=np.float64) / 1000.0).astype(np.float32)
    uvs = np.asarray(all_uvs, dtype=np.float32)
    faces = np.asarray(all_faces, dtype=np.int32)
    normals = _compute_normals(verts_m.astype(np.float64), faces)

    # Bind every tear-meniscus & caruncle vertex to its closest eyelid/socket skin triangle
    anchor_m = (np.asarray(anchor_pts_mm, dtype=np.float64) / 1000.0)
    parent_tris, bary_coords, _ = _bind_points_to_skin_triangles(
        anchor_m, refined_vertices_m.astype(np.float64), tris, cand_tris
    )
    # Recompute exact local offsets from each actual vertex to its parent triangle anchor
    tv = refined_vertices_m.astype(np.float64)[tris[parent_tris]]
    e1 = tv[:, 1] - tv[:, 0]
    e2 = tv[:, 2] - tv[:, 0]
    t_vec = e1 / np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-9)
    n_raw = np.cross(e1, e2)
    n_vec = n_raw / np.maximum(np.linalg.norm(n_raw, axis=1, keepdims=True), 1e-9)
    b_vec = np.cross(n_vec, t_vec)
    anchors_exact = (
        bary_coords[:, 0:1] * tv[:, 0]
        + bary_coords[:, 1:2] * tv[:, 1]
        + bary_coords[:, 2:3] * tv[:, 2]
    )
    delta = verts_m.astype(np.float64) - anchors_exact
    local_offsets = np.column_stack([
        np.einsum("ij,ij->i", delta, t_vec),
        np.einsum("ij,ij->i", delta, b_vec),
        np.einsum("ij,ij->i", delta, n_vec),
    ]).astype(np.float32)

    return BarycentricMesh(
        name="TearMeniscus",
        vertices_m=verts_m,
        normals=normals,
        uvs=uvs,
        triangles=faces,
        parent_tris=parent_tris,
        bary_coords=bary_coords,
        local_offsets_m=local_offsets,
        material_params={
            "baseColorFactor": [0.84, 0.56, 0.54, 0.58],
            "roughnessFactor": 0.055,
            "metallicFactor": 0.0,
            "specularFactor": 0.85,
            "ior": 1.34,
            "alphaMode": "BLEND",
            "doubleSided": True,
        },
    )


def build_barycentric_eyelashes(
    refined_vertices_m: np.ndarray,
    fits: dict[str, SingleEyeFit],
    head_npz: Path | None = None,
    *,
    density_scale: float = 1.0,
    length_scale: float = 1.0,
    curl_scale: float = 1.0,
    seed: int = 108,
) -> BarycentricMesh:
    """Generate lightweight tapered 3D eyelashes barycentrically attached to GNM eyelid margins.

    - Fitted to each character's measured lash density, length, and color.
    - Upper lashes: ~52–72 staggered tapered strands per eye (shorter & straighter medially,
      longer & elegantly swept laterally with natural micro-clumping & curl).
    - Lower lashes: ~26–36 delicate, shorter, sparser strands along outer 80% of lower lid.
    - Every lash vertex shares the barycentric triangle binding of its exact root on the
      GNM eyelid rim, so all 383 GNM expression morphs carry the lashes cleanly with zero drift.
    """
    topo = load_ocular_topology(head_npz)
    g = topo.groups
    v_mm = np.asarray(refined_vertices_m, dtype=np.float64) * 1000.0
    tris = topo.triangles
    rng = np.random.default_rng(seed)

    skin_tris_idx = np.flatnonzero(g["skin"][tris].all(1))
    orb_mask = g["eye_sockets"] | g["left_orbital_region"] | g["right_orbital_region"]
    cand_tris = skin_tris_idx[orb_mask[tris[skin_tris_idx]].any(1)]

    all_verts: list[np.ndarray] = []
    all_uvs: list[np.ndarray] = []
    all_faces: list[list[int]] = []
    root_pts_mm: list[np.ndarray] = []

    n_seg_u = 4  # 4 length segments per tapered lash ribbon (lightweight & smooth curl)

    avg_lash_rgb = np.mean([fits["left"].appearance.lash_rgb, fits["right"].appearance.lash_rgb], axis=0)

    for side in ("left", "right"):
        fit = fits[side]
        c_eye = fit.rotation_center_mm
        R_shell = fit.eyeball_radius_mm + MIN_SCLERAL_SHELL_GAP_MM
        sign_x = 1.0 if side == "left" else -1.0
        app = fit.appearance

        n_upper = int(np.clip(round((46 + 24 * app.lash_density) * density_scale), 32, 86))
        n_lower = int(np.clip(round((22 + 12 * app.lash_density) * density_scale), 16, 44))
        up_len_base = float(np.clip(app.lash_length_mm * length_scale, 4.5, 11.5))
        lo_len_base = float(np.clip(app.lower_lash_length_mm * length_scale, 2.2, 6.2))

        for is_upper, rim_ids, n_lashes, len_base in (
            (True, topo.upper_lid_rim[side], n_upper, up_len_base),
            (False, topo.lower_lid_rim[side], n_lower, lo_len_base),
        ):
            rim_pts = v_mm[rim_ids]
            t_orig = np.linspace(0.0, 1.0, len(rim_pts))

            # Subtle organic clumping centers along the lid margin
            n_clumps = max(6, n_lashes // 5)
            clump_u = np.linspace(0.08, 0.94, n_clumps) + rng.normal(0.0, 0.015, n_clumps)

            u_start = 0.07 if is_upper else 0.14
            u_end = 0.95 if is_upper else 0.91
            u_vals = np.linspace(u_start, u_end, n_lashes)

            for idx_l, u_raw in enumerate(u_vals):
                u = float(np.clip(u_raw + rng.normal(0.0, 0.0055), u_start, u_end))
                root = np.array([np.interp(u, t_orig, rim_pts[:, d]) for d in range(3)], dtype=np.float64)

                # Stagger roots slightly across two natural lash rows (anterior margin of eyelid)
                row_off = rng.uniform(-0.18, 0.22) if is_upper else rng.uniform(-0.10, 0.14)
                root_shifted = root + np.array([0.0, (0.35 + row_off) if is_upper else (-0.32 - row_off), 0.35])

                # Keep root outside eyeball/cornea surface
                rel_r = root_shifted - c_eye
                dr = float(np.linalg.norm(rel_r))
                if dr < R_shell + 0.35:
                    root_shifted = c_eye + (rel_r / max(dr, 1e-6)) * (R_shell + 0.35)

                # Natural length envelope: shorter medially, longest at 60..82% lateral, tapering at outer corner
                if is_upper:
                    len_env = 0.42 + 0.62 * math.sin(math.pi * (u ** 0.78)) + 0.14 * math.exp(-((u - 0.78) / 0.16) ** 2)
                else:
                    len_env = 0.45 + 0.55 * math.sin(math.pi * u)
                length = len_base * len_env * float(rng.uniform(0.84, 1.16))

                # Direction: project forward (+Z) + outward radial + lateral sweep + upward/downward curl
                # Pull tip gently toward nearest clump center for organic lash grouping
                nearest_c = clump_u[int(np.argmin(np.abs(clump_u - u)))]
                clump_bias = float(np.clip((nearest_c - u) * 3.5, -0.22, 0.22))

                lateral_sweep = (0.14 + 0.52 * (u ** 1.35) + clump_bias) * sign_x
                pitch_init = (0.12 + 0.18 * u) if is_upper else (-0.42 - 0.15 * u)
                curl_amount = (0.68 if is_upper else -0.38) * float(np.clip(curl_scale, 0.4, 1.6)) * float(rng.uniform(0.85, 1.18))

                # Tapered ribbon half-width (mm): ~0.075 mm at root -> 0.008 mm at tip
                w_root = (0.075 if is_upper else 0.052) * float(rng.uniform(0.85, 1.18))

                # Build curved centerline of lash strand
                pts_center = [root_shifted]
                cur = root_shifted.copy()
                # Initial tangent unit vector
                d0 = np.array([lateral_sweep, pitch_init, 0.92], dtype=np.float64)
                d0 /= max(float(np.linalg.norm(d0)), 1e-6)
                ds = length / n_seg_u
                for s in range(1, n_seg_u + 1):
                    frac = s / n_seg_u
                    # Progressive vertical curl (upward for upper lashes, downward for lower)
                    d_step = d0.copy()
                    d_step[1] += curl_amount * (frac ** 1.35)
                    d_step[2] = max(0.22, d_step[2] - 0.35 * abs(curl_amount) * (frac ** 1.6))
                    d_step /= max(float(np.linalg.norm(d_step)), 1e-6)
                    cur = cur + d_step * ds
                    # Collision guard against cornea/globe
                    rel_c = cur - c_eye
                    dc = float(np.linalg.norm(rel_c))
                    if dc < R_shell + 0.30:
                        cur = c_eye + (rel_c / max(dc, 1e-6)) * (R_shell + 0.30)
                    pts_center.append(cur.copy())

                # Extrude tapered ribbon perpendicular to lash tangent & forward vector
                base_v = len(all_verts)
                for s in range(n_seg_u + 1):
                    frac = s / n_seg_u
                    t_seg = pts_center[min(s + 1, n_seg_u)] - pts_center[max(s - 1, 0)]
                    t_seg /= max(float(np.linalg.norm(t_seg)), 1e-6)
                    side_vec = np.cross(t_seg, np.array([0.0, 1.0, 0.25]))
                    if np.linalg.norm(side_vec) < 1e-4:
                        side_vec = np.array([1.0, 0.0, 0.0])
                    else:
                        side_vec /= float(np.linalg.norm(side_vec))
                    hw = w_root * ((1.0 - frac) ** 0.85) + 0.006
                    p_l = pts_center[s] - side_vec * hw
                    p_r = pts_center[s] + side_vec * hw
                    all_verts.append(p_l)
                    all_verts.append(p_r)
                    all_uvs.append(np.array([0.0, frac], dtype=np.float32))
                    all_uvs.append(np.array([1.0, frac], dtype=np.float32))
                    # Anchor entire lash strand to its root on the eyelid rim!
                    root_pts_mm.append(root)
                    root_pts_mm.append(root)

                for s in range(n_seg_u):
                    a0 = base_v + s * 2
                    a1 = base_v + s * 2 + 1
                    b0 = base_v + (s + 1) * 2
                    b1 = base_v + (s + 1) * 2 + 1
                    all_faces.append([a0, a1, b1])
                    all_faces.append([a0, b1, b0])

    verts_m = (np.asarray(all_verts, dtype=np.float64) / 1000.0).astype(np.float32)
    uvs = np.asarray(all_uvs, dtype=np.float32)
    faces = np.asarray(all_faces, dtype=np.int32)
    normals = _compute_normals(verts_m.astype(np.float64), faces)

    root_m = (np.asarray(root_pts_mm, dtype=np.float64) / 1000.0)
    parent_tris, bary_coords, _ = _bind_points_to_skin_triangles(
        root_m, refined_vertices_m.astype(np.float64), tris, cand_tris
    )
    tv = refined_vertices_m.astype(np.float64)[tris[parent_tris]]
    e1 = tv[:, 1] - tv[:, 0]
    e2 = tv[:, 2] - tv[:, 0]
    t_vec = e1 / np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-9)
    n_raw = np.cross(e1, e2)
    n_vec = n_raw / np.maximum(np.linalg.norm(n_raw, axis=1, keepdims=True), 1e-9)
    b_vec = np.cross(n_vec, t_vec)
    anchors = (
        bary_coords[:, 0:1] * tv[:, 0]
        + bary_coords[:, 1:2] * tv[:, 1]
        + bary_coords[:, 2:3] * tv[:, 2]
    )
    delta = verts_m.astype(np.float64) - anchors
    local_offsets = np.column_stack([
        np.einsum("ij,ij->i", delta, t_vec),
        np.einsum("ij,ij->i", delta, b_vec),
        np.einsum("ij,ij->i", delta, n_vec),
    ]).astype(np.float32)

    return BarycentricMesh(
        name="Eyelashes",
        vertices_m=verts_m,
        normals=normals,
        uvs=uvs,
        triangles=faces,
        parent_tris=parent_tris,
        bary_coords=bary_coords,
        local_offsets_m=local_offsets,
        material_params={
            "baseColorFactor": [
                round(float(avg_lash_rgb[0]), 4),
                round(float(avg_lash_rgb[1]), 4),
                round(float(avg_lash_rgb[2]), 4),
                1.0,
            ],
            "roughnessFactor": 0.42,
            "metallicFactor": 0.0,
            "doubleSided": True,
        },
    )


# ---------------------------------------------------------------------------
# 4. Collision-Aware Eyelid Contact During Blink/Squint/Combined Poses (Section 10)
# ---------------------------------------------------------------------------

def enforce_eyelid_globe_contact(
    neutral_m: np.ndarray,
    deformed_m: np.ndarray,
    fits: dict[str, SingleEyeFit],
    head_npz: Path | None = None,
    *,
    min_clearance_mm: float = 0.22,
) -> tuple[np.ndarray, dict[str, float]]:
    """Enforce collision-aware curved globe-hugging eyelid paths on any deformed GNM pose.

    Ensures eyelids travel smoothly over the corneal dome without penetrating the
    eyeball/cornea during blink, squint, smile+squint, or gaze-coupled eyelid movement.
    """
    topo = load_ocular_topology(head_npz)
    g = topo.groups
    out_mm = np.asarray(deformed_m, dtype=np.float64).copy() * 1000.0
    worst_pen_before = 0.0
    worst_pen_after = 0.0
    max_corr_mm = 0.0

    for side in ("left", "right"):
        fit = fits[side]
        c = fit.rotation_center_mm
        R_shell = fit.eyeball_radius_mm + MIN_SCLERAL_SHELL_GAP_MM
        bulge_amp = float(np.clip(fit.cornea_apex_offset_mm - fit.eyeball_radius_mm, 0.9, 2.35))
        theta_limbus = math.asin(min(0.95, (fit.iris_radius_mm * 1.04) / fit.eyeball_radius_mm))

        orb_ids = np.flatnonzero(
            g["skin"] & (g[f"{side}_orbital_region"] | g["eye_sockets"])
            & ((topo.template_mm[:, 0] > 0) == (side == "left"))
        )
        pts = out_mm[orb_ids]
        rel = pts - c
        dist = np.linalg.norm(rel, axis=1)
        u_dir = rel / np.maximum(dist[:, None], 1e-6)
        th = np.arccos(np.clip(u_dir[:, 2], -1.0, 1.0))
        tc = np.clip(th / (theta_limbus * 1.18), 0.0, 1.0)
        cb = (0.5 * (1.0 + np.cos(math.pi * tc))) ** 1.35
        surf_r = R_shell + bulge_amp * cb

        anterior = u_dir[:, 2] > -0.15
        pen = np.maximum(0.0, (surf_r + min_clearance_mm) - dist) * anterior
        if pen.size:
            worst_pen_before = max(worst_pen_before, float(np.maximum(0.0, surf_r - dist)[anterior].max(initial=0.0)))
            max_corr_mm = max(max_corr_mm, float(pen.max()))
            out_mm[orb_ids] += u_dir * pen[:, None]
            # Verify post-push clearance
            dist2 = np.linalg.norm(out_mm[orb_ids] - c, axis=1)
            worst_pen_after = max(worst_pen_after, float(np.maximum(0.0, surf_r - dist2)[anterior].max(initial=0.0)))

    return (out_mm / 1000.0).astype(np.float32), {
        "penetration_before_mm": round(worst_pen_before, 4),
        "penetration_after_mm": round(worst_pen_after, 4),
        "max_correction_mm": round(max_corr_mm, 4),
    }


def measure_eyelid_closure_gap_mm(
    deformed_m: np.ndarray,
    head_npz: Path | None = None,
) -> dict[str, float]:
    """Measure residual vertical aperture gap between upper and lower eyelid margins (mm)."""
    topo = load_ocular_topology(head_npz)
    v_mm = np.asarray(deformed_m, dtype=np.float64) * 1000.0
    out: dict[str, float] = {}
    for side in ("left", "right"):
        up = v_mm[topo.upper_lid_rim[side]]
        lo = v_mm[topo.lower_lid_rim[side]]
        # Compare central 60% of lid margins
        u_mid = up[len(up) // 5 : len(up) - len(up) // 5]
        l_mid = lo[len(lo) // 5 : len(lo) - len(lo) // 5]
        gap = max(0.0, float(u_mid[:, 1].mean() - l_mid[:, 1].mean()))
        out[side] = round(gap, 3)
    return out


# ---------------------------------------------------------------------------
# 5. Binocular Gaze, Convergence, Saccades & Gaze-Coupled Eyelids (Section 13)
# ---------------------------------------------------------------------------

def solve_binocular_gaze(
    target_world_m: np.ndarray,
    fits: dict[str, SingleEyeFit],
    *,
    max_yaw_deg: float = 34.0,
    max_pitch_deg: float = 24.0,
) -> dict[str, Any]:
    """Compute true 3D binocular fixation angles from each eye's actual fitted rotation center.

    Avoids rotating both eyes by identical angles on near targets — automatically produces
    anatomically accurate binocular convergence, vertical vergence alignment, head-follow
    suggestion, and gaze-dependent upper/lower eyelid tracking factors.
    """
    tgt = np.asarray(target_world_m, dtype=np.float64)
    result: dict[str, Any] = {}

    yaws = []
    pitches = []
    for side in ("left", "right"):
        c_m = fits[side].rotation_center_mm / 1000.0
        vec = tgt - c_m
        dist = float(np.linalg.norm(vec))
        # Local head coordinates: +X is character's left, +Y is up, +Z is forward
        vx, vy, vz = vec[0], vec[1], max(vec[2], 0.02)
        yaw_deg = float(np.clip(math.degrees(math.atan2(vx, vz)), -max_yaw_deg, max_yaw_deg))
        # Pitch: positive Euler X tilts forward (+Z) downward (-Y) in right-handed Y-up!
        # Wait: R_x(theta) * (0, 0, 1) = (0, -sin(theta), cos(theta)), so looking UP (+Y) is negative X!
        horiz = math.hypot(vx, vz)
        pitch_deg = float(np.clip(-math.degrees(math.atan2(vy, max(horiz, 1e-4))), -max_pitch_deg, max_pitch_deg))
        yaws.append(yaw_deg)
        pitches.append(pitch_deg)
        result[side] = {
            "euler_deg": [round(pitch_deg, 3), round(yaw_deg, 3), 0.0],
            "yaw_deg": round(yaw_deg, 3),
            "pitch_deg": round(pitch_deg, 3),
            "distance_m": round(dist, 4),
        }

    # Convergence angle = difference between right-eye yaw and left-eye yaw (positive when crossing inward)
    # Right eye (-X) looking toward center turns +Y (yaw > 0); Left eye (+X) turns -Y (yaw < 0)
    convergence_deg = float(result["right"]["yaw_deg"] - result["left"]["yaw_deg"])
    avg_pitch = 0.5 * (pitches[0] + pitches[1])  # >0 = looking down, <0 = looking up
    avg_yaw = 0.5 * (yaws[0] + yaws[1])

    # Gaze-dependent eyelid coupling:
    # - Looking down (avg_pitch > 0) lowers upper eyelid smoothly (up to ~0.48 blink equivalent)
    # - Looking up (avg_pitch < 0) subtly widens upper eyelid (negative blink / lid lift)
    # - Lower lid tracks downward gaze gently
    lid_follow_down = float(np.clip(avg_pitch / 26.0, 0.0, 0.65))
    lid_follow_up = float(np.clip(-avg_pitch / 24.0, 0.0, 0.45))

    # Coordinated head follow-through (typically ~30% of eccentric gaze beyond +/-10 deg)
    head_yaw_deg = float(np.sign(avg_yaw) * max(0.0, abs(avg_yaw) - 8.0) * 0.38)
    head_pitch_deg = float(np.sign(avg_pitch) * max(0.0, abs(avg_pitch) - 6.0) * 0.32)

    result["convergence_deg"] = round(convergence_deg, 3)
    result["focus_distance_m"] = round(0.5 * (result["left"]["distance_m"] + result["right"]["distance_m"]), 4)
    result["eyelid_coupling"] = {
        "upper_lid_drop": round(lid_follow_down, 3),
        "upper_lid_lift": round(lid_follow_up, 3),
        "lower_lid_drop": round(lid_follow_down * 0.28, 3),
    }
    result["head_follow_euler_deg"] = [round(head_pitch_deg, 3), round(head_yaw_deg, 3), 0.0]
    return result


# ---------------------------------------------------------------------------
# 6. Dynamic Periocular Surface Compression Wrinkles (Section 14)
# ---------------------------------------------------------------------------

def compute_periocular_compression(
    neutral_m: np.ndarray,
    deformed_m: np.ndarray,
    head_npz: Path | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Compute local principal surface stretch compression c = max(0, 1 - lambda_min)
    around the periocular skin (crow's feet, lower-lid folds, upper-lid crease,
    infraorbital folds, glabella, and cheek-induced eyelid compression).
    """
    topo = load_ocular_topology(head_npz)
    g = topo.groups
    tris = topo.triangles
    v0 = np.asarray(neutral_m, dtype=np.float64)
    v1 = np.asarray(deformed_m, dtype=np.float64)

    skin_tri_mask = g["skin"][tris].all(1)
    peri_mask = (
        g["left_orbital_region"]
        | g["right_orbital_region"]
        | g["left_brow_region"]
        | g["right_brow_region"]
        | g["middle_brow_region"]
        | g["left_infraorbital_region"]
        | g["right_infraorbital_region"]
        | g["left_zygomatic_region"]
        | g["right_zygomatic_region"]
    )
    active_tri_idx = np.flatnonzero(skin_tri_mask & peri_mask[tris].any(1))

    v_comp = np.zeros(len(v0), dtype=np.float64)
    v_weight = np.zeros(len(v0), dtype=np.float64)

    # Exact 2x2 deformation gradient F^T F on each triangle -> smallest singular value lambda_min
    for tid in active_tri_idx:
        ia, ib, ic = tris[tid]
        # Rest 2D orthonormal basis on triangle
        e1_0 = v0[ib] - v0[ia]
        e2_0 = v0[ic] - v0[ia]
        l1 = float(np.linalg.norm(e1_0))
        if l1 < 1e-8:
            continue
        u1 = e1_0 / l1
        proj = float(np.dot(e2_0, u1))
        perp = e2_0 - proj * u1
        l2 = float(np.linalg.norm(perp))
        if l2 < 1e-8:
            continue

        # Inverse of rest 2D edge matrix [[l1, proj], [0, l2]]
        # Deformed edges in 3D: d1 = v1[ib] - v1[ia], d2 = v1[ic] - v1[ia]
        d1 = v1[ib] - v1[ia]
        d2 = v1[ic] - v1[ia]
        # Columns of deformation gradient F (3x2): f1 = d1 / l1, f2 = (d2 - proj * f1) / l2
        f1 = d1 / l1
        f2 = (d2 - proj * f1) / l2
        # Right Cauchy-Green tensor C = F^T F (2x2 symmetric)
        c11 = float(np.dot(f1, f1))
        c12 = float(np.dot(f1, f2))
        c22 = float(np.dot(f2, f2))
        tr = c11 + c22
        disc = math.sqrt(max(0.0, (c11 - c22) ** 2 + 4.0 * c12 * c12))
        eig_min = max(0.0, 0.5 * (tr - disc))
        lambda_min = math.sqrt(eig_min)
        comp = max(0.0, 1.0 - lambda_min)

        area = 0.5 * l1 * l2
        for vid in (ia, ib, ic):
            v_comp[vid] += comp * area
            v_weight[vid] += area

    per_vertex_c = np.where(v_weight > 0, v_comp / np.maximum(v_weight, 1e-12), 0.0).astype(np.float32)

    # Aggregate anatomical periocular region activations (normalized to 0..1 wrinkle driver strength)
    t_mm = topo.template_mm
    x, y = t_mm[:, 0], t_mm[:, 1]
    regions = {
        "crows_feet_left": g["left_orbital_region"] & (x > 40.0),
        "crows_feet_right": g["right_orbital_region"] & (x < -40.0),
        "lower_eyelid_left": g["left_orbital_region"] & (y < 300.0),
        "lower_eyelid_right": g["right_orbital_region"] & (y < 300.0),
        "upper_crease_left": g["left_orbital_region"] & (y > 303.0),
        "upper_crease_right": g["right_orbital_region"] & (y > 303.0),
        "infraorbital_left": g["left_infraorbital_region"],
        "infraorbital_right": g["right_infraorbital_region"],
        "glabella": g["middle_brow_region"],
    }
    region_scores: dict[str, float] = {}
    for rname, rmask in regions.items():
        vals = per_vertex_c[rmask]
        if vals.size:
            # 90th percentile compression scaled gently (10% compression -> ~1.0 wrinkle weight)
            region_scores[rname] = round(float(np.clip(np.percentile(vals, 90) / 0.10, 0.0, 1.0)), 4)
        else:
            region_scores[rname] = 0.0

    return per_vertex_c, region_scores
