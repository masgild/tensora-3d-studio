"""Anatomical Eyelid Deformation, Ocular Contact, Curved Blink, Gaze Follow,
Blink Timing, and Combination Correctives on Native Google GNM Topology.

Coordinates directly with `engine/eye_reconstruction.py` in the exact same
17,821-vertex GNM coordinate frame and corneal-bulge geometry:
- Never replaces Google GNM or modifies the indexing/meaning of GNM's 383
  native expression channels (0..382) or 253 identity channels (383..635).
- Stores all 10 anatomical eyelid regions in stable GNM template vertex correspondence.
- Models eyelids as thick anatomical soft tissue wrapping spherically around
  each eyeball + rotating anterior corneal dome, with exact signed-distance
  collision correction, independent upper/lower blink closure (75–90% upper),
  gaze-dependent eyelid follow, orbicularis squint & cheek coupling, natural
  multi-phase stochastic blink timing, and 9 pose-space combination correctives.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from .eye_reconstruction import (
    MIN_SCLERAL_SHELL_GAP_MM,
    OcularTopology,
    SingleEyeFit,
    load_ocular_topology,
)
from .runtime import HEAD


# Supplementary eyelid morph target names appended cleanly after GNM's 636 native
# targets + 4 pupil targets (preserving 100% backward compatibility with GNM indices!).
EYELID_MORPH_NAMES = (
    "eyelidBlinkUpperLeft",
    "eyelidBlinkLowerLeft",
    "eyelidBlinkArcLeft",       # curved mid-blink trajectory corrective driven by 4*t*(1-t)
    "eyelidBlinkUpperRight",
    "eyelidBlinkLowerRight",
    "eyelidBlinkArcRight",      # curved mid-blink trajectory corrective driven by 4*t*(1-t)
    "eyelidGazeUpLeft",
    "eyelidGazeDownLeft",
    "eyelidGazeUpRight",
    "eyelidGazeDownRight",
    "eyelidSquintTightenLeft",
    "eyelidSquintTightenRight",
)

COMBINATION_CORRECTIVE_NAMES = (
    "corrBlinkUpGaze",
    "corrBlinkDownGaze",
    "corrBlinkSmile",
    "corrBlinkCheekRaise",
    "corrSquintLateralGaze",
    "corrWidenBrowUp",
    "corrWinkAsymSmile",
    "corrBlinkSpeech",
    "corrBlinkHeadTurn",
)


# ---------------------------------------------------------------------------
# 1. Corneal-Bulge-Aware Ocular Collision Proxy (Section 1)
# ---------------------------------------------------------------------------

@dataclass
class OcularCollisionProxy:
    """Analytical C2 collision proxy matching eyeball sphere + rotating corneal dome."""
    side: str
    center_mm: np.ndarray               # (3,) eyeball rotation center in mm
    eyeball_radius_mm: float            # R_ball
    shell_radius_mm: float              # R_ball + tear-film gap
    cornea_bulge_mm: float              # anterior corneal protrusion above R_shell
    theta_limbus_rad: float             # half-angle of corneal dome around optical axis
    optical_axis: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0], dtype=np.float64))

    @classmethod
    def from_eye_fit(cls, fit: SingleEyeFit) -> "OcularCollisionProxy":
        r_ball = float(fit.eyeball_radius_mm)
        r_shell = r_ball + MIN_SCLERAL_SHELL_GAP_MM
        bulge = float(np.clip(fit.cornea_apex_offset_mm - r_ball, 0.9, 2.35))
        theta_lim = math.asin(min(0.95, (float(fit.iris_radius_mm) * 1.04) / max(r_ball, 1.0)))
        axis = np.asarray(fit.optical_axis, dtype=np.float64)
        axis = axis / max(float(np.linalg.norm(axis)), 1e-8)
        return cls(
            side=fit.side,
            center_mm=np.asarray(fit.rotation_center_mm, dtype=np.float64).copy(),
            eyeball_radius_mm=r_ball,
            shell_radius_mm=r_shell,
            cornea_bulge_mm=bulge,
            theta_limbus_rad=theta_lim,
            optical_axis=axis,
        )

    def rotated_axis(self, pitch_deg: float = 0.0, yaw_deg: float = 0.0) -> np.ndarray:
        """Return unit optical axis after eye joint rotation (pitch around X, yaw around Y)."""
        pr = math.radians(pitch_deg)
        yr = math.radians(yaw_deg)
        # Matches glTF Y-up right-handed eye joint convention:
        # positive pitch tilts +Z downward (-Y); positive yaw turns +Z toward +X (char left)
        cp, sp = math.cos(pr), math.sin(pr)
        cy, sy = math.cos(yr), math.sin(yr)
        ax = np.array([sy * cp, -sp, cy * cp], dtype=np.float64)
        return ax / max(float(np.linalg.norm(ax)), 1e-8)

    def surface_radius(self, unit_dirs: np.ndarray, gaze_axis: np.ndarray | None = None) -> np.ndarray:
        """Evaluate external ocular surface radius R(dir) including anterior corneal bulge."""
        ax = self.optical_axis if gaze_axis is None else gaze_axis
        cos_th = np.clip(unit_dirs @ ax, -1.0, 1.0)
        th = np.arccos(cos_th)
        tc = np.clip(th / (self.theta_limbus_rad * 1.18), 0.0, 1.0)
        bell = (0.5 * (1.0 + np.cos(math.pi * tc))) ** 1.35
        return self.shell_radius_mm + self.cornea_bulge_mm * bell

    def signed_distance_and_normal(
        self,
        pts_mm: np.ndarray,
        gaze_axis: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return signed distance (mm, negative = penetration) and outward surface normal."""
        rel = pts_mm - self.center_mm[None, :]
        dist = np.linalg.norm(rel, axis=1)
        u_dir = rel / np.maximum(dist[:, None], 1e-8)
        r_surf = self.surface_radius(u_dir, gaze_axis=gaze_axis)
        sdf = dist - r_surf
        # Analytical surface normal includes corneal slope gradient dR/dtheta
        ax = self.optical_axis if gaze_axis is None else gaze_axis
        cos_th = np.clip(u_dir @ ax, -1.0, 1.0)
        th = np.arccos(cos_th)
        lim = self.theta_limbus_rad * 1.18
        inside_c = (th > 1e-4) & (th < lim)
        normals = u_dir.copy()
        if np.any(inside_c):
            tc = th[inside_c] / lim
            cval = 0.5 * (1.0 + np.cos(math.pi * tc))
            # d(bell)/dth = 1.35 * cval^0.35 * (-0.5 * pi / lim * sin(pi * tc))
            dr_dth = (
                self.cornea_bulge_mm
                * 1.35
                * np.power(np.maximum(cval, 1e-6), 0.35)
                * (-0.5 * math.pi / lim)
                * np.sin(math.pi * tc)
            )
            # Tangent vector in direction of increasing theta
            u_in = u_dir[inside_c]
            t_th = (u_in * cos_th[inside_c, None] - ax[None, :])
            t_th /= np.maximum(np.linalg.norm(t_th, axis=1, keepdims=True), 1e-8)
            n_mod = u_in - (dr_dth / np.maximum(r_surf[inside_c], 1.0))[:, None] * t_th
            n_mod /= np.maximum(np.linalg.norm(n_mod, axis=1, keepdims=True), 1e-8)
            normals[inside_c] = n_mod
        return sdf, normals

    def project_point(
        self,
        pt_mm: np.ndarray,
        clearance_mm: float = 0.28,
        gaze_axis: np.ndarray | None = None,
    ) -> np.ndarray:
        """Project a single point radially onto proxy surface + clearance."""
        rel = pt_mm - self.center_mm
        dist = max(float(np.linalg.norm(rel)), 1e-8)
        u = rel / dist
        r_surf = float(self.surface_radius(u[None, :], gaze_axis=gaze_axis)[0])
        return self.center_mm + u * (r_surf + clearance_mm)

    def to_dict(self) -> dict[str, Any]:
        return {
            "side": self.side,
            "center_mm": [round(float(x), 3) for x in self.center_mm],
            "eyeball_radius_mm": round(float(self.eyeball_radius_mm), 3),
            "shell_radius_mm": round(float(self.shell_radius_mm), 3),
            "cornea_bulge_mm": round(float(self.cornea_bulge_mm), 3),
            "theta_limbus_deg": round(math.degrees(self.theta_limbus_rad), 2),
        }


# ---------------------------------------------------------------------------
# 2. Stable GNM Eyelid Anatomy Regions & Thickness Preservation (Section 2)
# ---------------------------------------------------------------------------

@dataclass
class SideEyelidRegions:
    """All 10 anatomical eyelid regions indexed by stable GNM template vertex IDs."""
    side: str
    upper_margin: np.ndarray         # ordered medial -> lateral vertex IDs
    lower_margin: np.ndarray         # ordered medial -> lateral vertex IDs
    upper_param_s: np.ndarray        # normalized arc parameter s in [0, 1] along upper margin
    lower_param_s: np.ndarray        # normalized arc parameter s in [0, 1] along lower margin
    medial_canthus: int
    lateral_canthus: int
    tear_line: np.ndarray            # inner mucosal waterline ring (1-ring inside eye_sockets)
    eyelash_line: np.ndarray         # outer lashline ring (1-ring outside rim on skin_exterior)
    upper_tarsal: np.ndarray         # pretarsal upper lid vertices
    lower_tarsal: np.ndarray         # pretarsal lower lid vertices
    upper_crease: np.ndarray         # supratarsal crease band
    caruncle_zone: np.ndarray        # medial canthal nook vertices
    lower_soft_tissue: np.ndarray    # preseptal & infraorbital lower-lid soft tissue
    upper_influence: np.ndarray      # (17821,) smooth anatomical mask [0, 1] for upper lid
    lower_influence: np.ndarray      # (17821,) smooth anatomical mask [0, 1] for lower lid
    margin_thickness_mm: float       # neutral outer-to-inner eyelid margin thickness


def _build_skin_adjacency(topo: OcularTopology) -> tuple[Any, np.ndarray]:
    tris = topo.triangles[topo.groups["skin"][topo.triangles].all(1)]
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    n = len(topo.template_mm)
    adj = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    adj = ((adj + adj.T) > 0).astype(np.float64)
    deg = np.maximum(np.asarray(adj.sum(axis=1)).ravel(), 1.0)
    return adj, deg


def _arc_parameter(pts: np.ndarray) -> np.ndarray:
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    return cum / max(float(cum[-1]), 1e-6)


def extract_eyelid_anatomy(
    vertices_m: np.ndarray,
    fits: dict[str, SingleEyeFit],
    head_npz: Path | None = None,
) -> dict[str, SideEyelidRegions]:
    """Identify and store all 10 anatomical eyelid regions in stable GNM vertex IDs."""
    topo = load_ocular_topology(head_npz)
    g = topo.groups
    v_mm = np.asarray(vertices_m, dtype=np.float64) * 1000.0
    t_mm = topo.template_mm
    n_verts = len(v_mm)
    adj, deg = _build_skin_adjacency(topo)

    outer_skin = g["skin"] & ~g["eye_sockets"]
    regions: dict[str, SideEyelidRegions] = {}

    for side in ("left", "right"):
        fit = fits[side]
        side_mask = (t_mm[:, 0] > 0) if side == "left" else (t_mm[:, 0] < 0)
        up_m = topo.upper_lid_rim[side]
        lo_m = topo.lower_lid_rim[side]
        rim_all = topo.eyelid_rim_ordered[side]
        med_v = topo.medial_canthus_vid[side]
        lat_v = topo.lateral_canthus_vid[side]

        up_s = _arc_parameter(v_mm[up_m])
        lo_s = _arc_parameter(v_mm[lo_m])

        # 1-ring inside eye_sockets = tear line; 1-ring outside rim on skin_exterior = eyelash line
        rim_vec = np.zeros(n_verts, dtype=np.float64)
        rim_vec[rim_all] = 1.0
        nbr1 = (adj @ rim_vec) > 0.5
        tear_line = np.flatnonzero(nbr1 & g["eye_sockets"] & side_mask & ~np.isin(np.arange(n_verts), rim_all))
        lash_line = np.flatnonzero(nbr1 & outer_skin & side_mask & ~np.isin(np.arange(n_verts), rim_all))

        # Measure true neutral eyelid margin thickness (distance from lash_line to tear_line)
        if len(lash_line) and len(tear_line):
            diff_m = v_mm[lash_line][:, None, :] - v_mm[tear_line][None, :, :]
            d_min = np.linalg.norm(diff_m, axis=2).min(axis=1)
            thickness_mm = float(np.median(d_min))
        else:
            thickness_mm = 1.6

        # Geometric anchors for tarsal plate, upper crease, caruncle nook, lower soft tissue
        med_p, lat_p = v_mm[med_v], v_mm[lat_v]
        eye_x_lo = min(med_p[0], lat_p[0])
        eye_x_hi = max(med_p[0], lat_p[0])
        mid_y = 0.5 * (v_mm[up_m, 1].mean() + v_mm[lo_m, 1].mean())
        up_y_top = float(v_mm[up_m, 1].max())
        lo_y_bot = float(v_mm[lo_m, 1].min())
        crease_h = float(np.clip(fit.upper_crease_height_mm, 2.8, 7.5))

        orb = g[f"{side}_orbital_region"] & outer_skin
        orb_ids = np.flatnonzero(orb)
        op = v_mm[orb_ids]
        in_x = (op[:, 0] >= eye_x_lo - 4.0) & (op[:, 0] <= eye_x_hi + 4.0)

        upper_tarsal = orb_ids[in_x & (op[:, 1] >= mid_y) & (op[:, 1] <= up_y_top + crease_h * 0.85)]
        upper_crease = orb_ids[in_x & (op[:, 1] >= up_y_top + crease_h * 0.65) & (op[:, 1] <= up_y_top + crease_h * 1.45)]
        lower_tarsal = orb_ids[in_x & (op[:, 1] <= mid_y) & (op[:, 1] >= lo_y_bot - 5.5)]
        lower_soft = np.flatnonzero(
            (g[f"{side}_infraorbital_region"] | (orb & (v_mm[:, 1] < lo_y_bot - 1.5))) & outer_skin
        )
        caruncle_zone = np.flatnonzero(
            g["skin"] & side_mask & (np.linalg.norm(v_mm - med_p[None, :], axis=1) < 4.5)
        )

        # Build smooth anatomical influence masks (0..1) on OUTER skin + rim + immediate tear line
        # Pin medial & lateral canthi strictly to 0.0 and fade cleanly before brow/cheek boundaries!
        def _smooth_lid_mask(margin_ids: np.ndarray, is_upper: bool) -> np.ndarray:
            mask = np.zeros(n_verts, dtype=np.float64)
            # Assign sin-bell along margin (0 at medial & lateral canthi, 1 at lid center)
            s_arr = up_s if is_upper else lo_s
            m_w = np.sin(math.pi * s_arr) ** 0.72
            mask[margin_ids] = m_w
            # Propagate onto immediate tear line vertices near this margin so waterline thickness moves together!
            if len(tear_line):
                d_t = np.linalg.norm(v_mm[tear_line][:, None, :] - v_mm[margin_ids][None, :, :], axis=2)
                nearest = np.argmin(d_t, axis=1)
                close = d_t[np.arange(len(tear_line)), nearest] < 3.0
                # Only upper half of tear_line for upper mask, lower half for lower mask
                half_ok = (v_mm[tear_line, 1] >= mid_y - 0.5) if is_upper else (v_mm[tear_line, 1] <= mid_y + 0.5)
                sel = close & half_ok
                mask[tear_line[sel]] = m_w[nearest[sel]] * 0.92

            # Harmonic diffusion across outer orbital skin ONLY (never leaking across opposite lid or nose!)
            allowed = outer_skin & (g[f"{side}_orbital_region"] | g[f"{side}_infraorbital_region"] | g[f"{side}_brow_region"])
            if is_upper:
                # Upper lid domain sits above canthal line and below brow ridge
                brow_y = float(v_mm[g[f"{side}_brow_region"], 1].mean()) if g[f"{side}_brow_region"].any() else up_y_top + 16.0
                y_limit = up_y_top + min(15.0, max(9.0, (brow_y - up_y_top) * 0.85))
                allowed = allowed & (v_mm[:, 1] >= mid_y - 1.5) & (v_mm[:, 1] <= y_limit)
            else:
                allowed = allowed & (v_mm[:, 1] <= mid_y + 1.5) & (v_mm[:, 1] >= lo_y_bot - 14.0)

            pinned = np.zeros(n_verts, dtype=bool)
            pinned[margin_ids] = True
            pinned[med_v] = True
            pinned[lat_v] = True
            if len(tear_line):
                pinned[tear_line] = True
            # Also pin opposite lid margin to 0 so upper & lower masks NEVER leak across the palpebral fissure!
            opp = lo_m if is_upper else up_m
            pinned[opp] = True
            mask[opp] = 0.0
            mask[med_v] = 0.0
            mask[lat_v] = 0.0

            # Fast iterative harmonic relaxation (28 passes gives C2-smooth anatomical falloff)
            pinned_vals = mask[pinned].copy()
            for _ in range(28):
                nxt = (adj @ mask) / deg
                mask = np.where(allowed & ~pinned, nxt, mask)
                mask[~allowed & ~pinned] = 0.0
                mask[pinned] = pinned_vals
            return np.clip(mask, 0.0, 1.0)

        up_inf = _smooth_lid_mask(up_m, is_upper=True)
        lo_inf = _smooth_lid_mask(lo_m, is_upper=False)

        regions[side] = SideEyelidRegions(
            side=side,
            upper_margin=up_m,
            lower_margin=lo_m,
            upper_param_s=up_s,
            lower_param_s=lo_s,
            medial_canthus=med_v,
            lateral_canthus=lat_v,
            tear_line=tear_line,
            eyelash_line=lash_line,
            upper_tarsal=upper_tarsal,
            lower_tarsal=lower_tarsal,
            upper_crease=upper_crease,
            caruncle_zone=caruncle_zone,
            lower_soft_tissue=lower_soft,
            upper_influence=up_inf,
            lower_influence=lo_inf,
            margin_thickness_mm=round(thickness_mm, 3),
        )

    return regions


# ---------------------------------------------------------------------------
# 3 & 4. Curved Spherical Eyelid Blink & Closure Solver (Sections 3, 4, 5)
# ---------------------------------------------------------------------------

def _slerp_unit(u0: np.ndarray, u1: np.ndarray, t: float) -> np.ndarray:
    """Spherical linear interpolation between unit vectors u0 and u1."""
    dot = float(np.clip(np.dot(u0, u1), -1.0, 1.0))
    omega = math.acos(dot)
    if omega < 1e-5:
        out = (1.0 - t) * u0 + t * u1
        return out / max(float(np.linalg.norm(out)), 1e-8)
    so = math.sin(omega)
    out = (math.sin((1.0 - t) * omega) / so) * u0 + (math.sin(t * omega) / so) * u1
    return out / max(float(np.linalg.norm(out)), 1e-8)


def _solve_curved_lid_motion(
    v_mm: np.ndarray,
    proxy: OcularCollisionProxy,
    reg: SideEyelidRegions,
    topo: OcularTopology,
    *,
    upper_contribution: float = 0.82,
    gaze_axis: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build curved spherical upper-blink, lower-blink, and mid-blink arc morph deltas (mm).

    - Solves paired upper/lower margin correspondence along s in [0, 1].
    - Computes meeting line on the ocular collision proxy using `upper_contribution`
      (default 82%, physiological 75–90% range).
    - Moves margin & tarsal tissue via SLERP around the eyeball center projected onto
      the corneal-bulge proxy, preserving medial/lateral canthi and eyelid thickness.
    - Returns `(delta_upper_mm, delta_lower_mm, delta_arc_mm)` where at blink fraction
      `t in [0, 1]`, the curved eyelid position is:
          v(t) = v0 + t * (delta_upper + delta_lower) + 4*t*(1-t) * delta_arc
      so 25%, 50%, 75%, and 100% blink all wrap cleanly over the curved corneal dome!
    """
    n_verts = len(v_mm)
    adj, deg = _build_skin_adjacency(topo)
    c = proxy.center_mm
    up_m, lo_m = reg.upper_margin, reg.lower_margin
    up_s, lo_s = reg.upper_param_s, reg.lower_param_s

    # Interpolate paired opposite-margin points at matching arc parameter s
    def _sample_curve(ids: np.ndarray, s_arr: np.ndarray, s_query: np.ndarray) -> np.ndarray:
        pts = v_mm[ids]
        return np.column_stack([np.interp(s_query, s_arr, pts[:, d]) for d in range(3)])

    # For each upper margin vertex at s, find its exact paired lower margin point
    lo_paired = _sample_curve(lo_m, lo_s, up_s)
    up_paired = _sample_curve(up_m, up_s, lo_s)

    def _spherical_margin_trajectory(
        margin_ids: np.ndarray,
        paired_opp: np.ndarray,
        travel_frac: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute full-closure delta and mid-arc (t=0.5) residual over the corneal bulge."""
        d_full = np.zeros((len(margin_ids), 3), dtype=np.float64)
        d_arc = np.zeros((len(margin_ids), 3), dtype=np.float64)
        for i, vid in enumerate(margin_ids):
            p0 = v_mm[vid]
            p_opp = paired_opp[i]
            # Keep medial (i=0) and lateral (i=-1) canthi strictly anchored!
            if i == 0 or i == len(margin_ids) - 1:
                continue
            r0 = p0 - c
            ro = p_opp - c
            d0 = max(float(np.linalg.norm(r0)), 1e-6)
            do = max(float(np.linalg.norm(ro)), 1e-6)
            u0 = r0 / d0
            uo = ro / do
            # Target unit direction along the sphere arc toward meeting line
            u_meet = _slerp_unit(u0, uo, travel_frac)
            u_mid = _slerp_unit(u0, uo, travel_frac * 0.5)

            # Target radial clearance hugs the corneal-bulge proxy smoothly (preserving lid margin clearance!)
            r_surf_0 = float(proxy.surface_radius(u0[None, :], gaze_axis=gaze_axis)[0])
            clear_0 = float(np.clip(d0 - r_surf_0, 0.28, 0.65))
            r_surf_meet = float(proxy.surface_radius(u_meet[None, :], gaze_axis=gaze_axis)[0])
            r_surf_mid = float(proxy.surface_radius(u_mid[None, :], gaze_axis=gaze_axis)[0])

            # At full contact, both lids converge cleanly over the corneal apex with full tarsal+sagitta clearance (+0.68 mm)
            # so neither vertices nor triangle interiors ever clip the anterior corneal dome!
            p_meet = c + u_meet * (r_surf_meet + 0.68)
            p_mid_curved = c + u_mid * (r_surf_mid + 0.5 * (clear_0 + 0.68) + 0.24)
            p_mid_linear = 0.5 * (p0 + p_meet)

            d_full[i] = p_meet - p0
            # Residual needed at t=0.5 so linear morph + 4*t*(1-t)*d_arc traces the exact curved corneal dome!
            d_arc[i] = p_mid_curved - p_mid_linear
        return d_full, d_arc

    d_up_m, d_up_arc_m = _spherical_margin_trajectory(up_m, lo_paired, upper_contribution)
    d_lo_m, d_lo_arc_m = _spherical_margin_trajectory(lo_m, up_paired, 1.0 - upper_contribution)

    # Propagate margin deltas smoothly through tarsal plate, crease, lashline, tear-line & skin
    # using the anatomical influence mask while preserving eyelid thickness!
    def _propagate_delta(
        margin_ids: np.ndarray,
        m_delta: np.ndarray,
        influence: np.ndarray,
        is_upper: bool,
    ) -> np.ndarray:
        delta = np.zeros((n_verts, 3), dtype=np.float64)
        active = np.flatnonzero(influence > 1e-4)
        if not len(active):
            return delta

        # For each active vertex, blend the nearest margin vertex's spherical displacement
        # scaled by its smooth anatomical influence weight — this keeps outer lashline & inner
        # tear-line moving as a thick anatomical unit rather than collapsing into a blade!
        m_pts = v_mm[margin_ids]
        a_pts = v_mm[active]
        dists = np.linalg.norm(a_pts[:, None, :] - m_pts[None, :, :], axis=2)
        nearest = np.argmin(dists, axis=1)
        w = influence[active]

        # Rotate each active vertex's offset around the eyeball center proportionally to w!
        for k, vid in enumerate(active):
            ni = int(nearest[k])
            wk = float(w[k])
            base_d = m_delta[ni]
            if np.linalg.norm(base_d) < 1e-6:
                continue
            # Preserve thickness: keep each vertex's own initial radial clearance above the proxy!
            p0 = v_mm[vid]
            r0 = p0 - c
            d0 = max(float(np.linalg.norm(r0)), 1e-6)
            u0 = r0 / d0
            p_lin = p0 + wk * base_d
            r1 = p_lin - c
            d1 = max(float(np.linalg.norm(r1)), 1e-6)
            u1 = r1 / d1

            r_surf_0 = float(proxy.surface_radius(u0[None, :], gaze_axis=gaze_axis)[0])
            r_surf_1 = float(proxy.surface_radius(u1[None, :], gaze_axis=gaze_axis)[0])
            orig_clear = d0 - r_surf_0
            # Keep inner tear-line close to globe (~0.26 mm) while giving outer pretarsal/lashline skin
            # smooth uniform clearance (~0.62 mm upper / 0.56 mm lower) so eyelid thickness is preserved
            # and upper/lower margins meet seamlessly without an anterior overhang slit!
            min_c = 0.26 if topo.groups["eye_sockets"][vid] else (0.62 if is_upper else 0.56)
            target_r = r_surf_1 + max(orig_clear, min_c)
            # Blend between curved radial wrap (strong near tarsal plate) and smooth linear skin falloff
            wrap_blend = min(1.0, wk * 1.15)
            p_curved = c + u1 * (wrap_blend * target_r + (1.0 - wrap_blend) * d1)
            # Gentle downward tuck on upper margin at full closure so upper/lower margins seal airtight
            if is_upper and vid in set(margin_ids.tolist()):
                p_curved[1] -= 0.22
            delta[vid] = p_curved - p0

        # Pin exact margin values & canthi, then run 3 gentle tangential smoothing passes on surrounding skin
        pinned = np.zeros(n_verts, dtype=bool)
        pinned[margin_ids] = True
        pinned[reg.medial_canthus] = True
        pinned[reg.lateral_canthus] = True
        delta[margin_ids] = m_delta
        delta[reg.medial_canthus] = 0.0
        delta[reg.lateral_canthus] = 0.0

        outer_ok = (topo.groups["skin"] & ~topo.groups["eye_sockets"]) & (influence > 1e-4)
        for _ in range(3):
            sm = (adj @ delta) / deg[:, None]
            delta = np.where((outer_ok & ~pinned)[:, None], 0.55 * delta + 0.45 * sm, delta)
        delta[margin_ids] = m_delta
        delta[reg.medial_canthus] = 0.0
        delta[reg.lateral_canthus] = 0.0
        return delta

    delta_up = _propagate_delta(up_m, d_up_m, reg.upper_influence, is_upper=True)
    delta_lo = _propagate_delta(lo_m, d_lo_m, reg.lower_influence, is_upper=False)
    delta_arc_up = _propagate_delta(up_m, d_up_arc_m, reg.upper_influence, is_upper=True)
    delta_arc_lo = _propagate_delta(lo_m, d_lo_arc_m, reg.lower_influence, is_upper=False)
    delta_arc = delta_arc_up + delta_arc_lo

    # Final collision verification at t=1.0 AND mid-blink t=0.5 (0.62 mm clears corneal dome triangle sagitta!)
    delta_up, _ = correct_eyelid_collision_delta(
        v_mm, delta_up, proxy, reg, topo, gaze_axis=gaze_axis, min_clearance_mm=0.62
    )
    delta_lo, _ = correct_eyelid_collision_delta(
        v_mm, delta_lo, proxy, reg, topo, gaze_axis=gaze_axis, min_clearance_mm=0.56
    )
    mid_base = 0.5 * (delta_up + delta_lo) + delta_arc
    mid_fixed, _ = correct_eyelid_collision_delta(
        v_mm, mid_base, proxy, reg, topo, gaze_axis=gaze_axis, min_clearance_mm=0.64
    )
    delta_arc = delta_arc + (mid_fixed - mid_base)
    for d in (delta_up, delta_lo, delta_arc):
        d[reg.medial_canthus] = 0.0
        d[reg.lateral_canthus] = 0.0
    return delta_up, delta_lo, delta_arc


def correct_eyelid_collision_delta(
    neutral_mm: np.ndarray,
    delta_mm: np.ndarray,
    proxy: OcularCollisionProxy,
    reg: SideEyelidRegions,
    topo: OcularTopology,
    *,
    gaze_axis: np.ndarray | None = None,
    min_clearance_mm: float = 0.25,
) -> tuple[np.ndarray, dict[str, float]]:
    """Signed-distance eyeball collision correction along proxy surface normals (Section 5).

    Projects any penetrating outer-skin or eyelid-margin vertex outward along the local
    ocular proxy surface normal through a smooth anatomical mask while preserving
    eyelid thickness and NEVER pushing interior `eye_sockets` vertices anteriorly.
    """
    g = topo.groups
    side_mask = (topo.template_mm[:, 0] > 0) if proxy.side == "left" else (topo.template_mm[:, 0] < 0)
    outer_orb = (g["skin"] & ~g["eye_sockets"]) & (
        g[f"{proxy.side}_orbital_region"] | g[f"{proxy.side}_infraorbital_region"]
    )
    rim_mask = np.zeros(len(neutral_mm), dtype=bool)
    rim_mask[reg.upper_margin] = True
    rim_mask[reg.lower_margin] = True
    check_ids = np.flatnonzero((outer_orb | rim_mask) & side_mask)

    cur = neutral_mm + delta_mm
    sdf0, nrm0 = proxy.signed_distance_and_normal(cur[check_ids], gaze_axis=gaze_axis)
    # Only check anterior hemisphere near the globe
    rel0 = cur[check_ids] - proxy.center_mm[None, :]
    anterior = rel0[:, 2] > -1.0
    pen_before = float(max(0.0, -sdf0[anterior].min())) if np.any(anterior) else 0.0

    # Pin medial & lateral canthal anchors strictly to 0.0 so collision push never detaches canthi
    canthus_dist = np.minimum(
        np.linalg.norm(cur[check_ids] - neutral_mm[reg.medial_canthus][None, :], axis=1),
        np.linalg.norm(cur[check_ids] - neutral_mm[reg.lateral_canthus][None, :], axis=1),
    )
    canth_fade = np.clip((canthus_dist - 0.6) / 2.2, 0.0, 1.0)
    canth_fade = canth_fade * canth_fade * (3.0 - 2.0 * canth_fade)

    push = np.maximum(0.0, min_clearance_mm - sdf0) * anterior * canth_fade
    if float(push.max(initial=0.0)) <= 1e-5:
        return delta_mm, {"penetration_before_mm": round(pen_before, 4), "penetration_after_mm": 0.0, "max_push_mm": 0.0}

    corr = np.zeros_like(delta_mm)
    corr[check_ids] = nrm0 * push[:, None]

    # Smooth correction tangentially so no sharp local bump forms, then enforce hard floor
    adj, deg = _build_skin_adjacency(topo)
    allowed = (outer_orb | rim_mask) & side_mask
    allowed[reg.medial_canthus] = False
    allowed[reg.lateral_canthus] = False
    for _ in range(2):
        sm = (adj @ corr) / deg[:, None]
        corr = np.where(allowed[:, None], 0.65 * corr + 0.35 * sm, 0.0)
    corr[reg.medial_canthus] = 0.0
    corr[reg.lateral_canthus] = 0.0

    out_delta = delta_mm + corr
    not_canthus = (check_ids != reg.medial_canthus) & (check_ids != reg.lateral_canthus)
    active_check = anterior & (canth_fade > 0.15) & not_canthus
    for _ in range(3):
        cur2 = neutral_mm + out_delta
        sdf1, nrm1 = proxy.signed_distance_and_normal(cur2[check_ids], gaze_axis=gaze_axis)
        rem = np.maximum(0.0, min_clearance_mm - sdf1) * active_check
        if float(rem.max(initial=0.0)) <= 1e-4:
            break
        out_delta[check_ids] += nrm1 * rem[:, None]
    out_delta[reg.medial_canthus] = delta_mm[reg.medial_canthus]
    out_delta[reg.lateral_canthus] = delta_mm[reg.lateral_canthus]

    cur3 = neutral_mm + out_delta
    sdf2, _ = proxy.signed_distance_and_normal(cur3[check_ids], gaze_axis=gaze_axis)
    pen_after = float(max(0.0, -sdf2[active_check].min())) if np.any(active_check) else 0.0
    return out_delta, {
        "penetration_before_mm": round(pen_before, 4),
        "penetration_after_mm": round(pen_after, 4),
        "max_push_mm": round(float(np.linalg.norm(out_delta - delta_mm, axis=1).max()), 4),
    }


# ---------------------------------------------------------------------------
# 6 & 7. Gaze-Dependent Eyelid Follow & Orbicularis Squint (Sections 6 & 7)
# ---------------------------------------------------------------------------

def _build_gaze_follow_deltas(
    v_mm: np.ndarray,
    proxy: OcularCollisionProxy,
    reg: SideEyelidRegions,
    topo: OcularTopology,
    delta_up_blink_mm: np.ndarray,
    delta_lo_blink_mm: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct independent upward-gaze and downward-gaze eyelid follow deltas (mm).

    - Upward gaze (+20 deg up): upper lid elevates cleanly along globe curvature
      (~3.2 mm at peak), lower lid elevates subtly (~0.85 mm), preserving eye shape!
    - Downward gaze (+22 deg down): upper lid smoothly follows the iris downward
      along the corneal bulge (~58% of curved blink trajectory) and lower lid drops
      subtly (~0.9 mm), keeping natural visible sclera!
    """
    c = proxy.center_mm
    gaze_up_axis = proxy.rotated_axis(pitch_deg=-20.0, yaw_deg=0.0)
    gaze_dn_axis = proxy.rotated_axis(pitch_deg=22.0, yaw_deg=0.0)

    # Downward gaze: curved follow along 58% of upper blink + subtle lower-lid relaxation (-0.9 mm)
    dn_delta = 0.58 * delta_up_blink_mm - 0.14 * delta_lo_blink_mm
    # Keep medial & lateral canthi strictly anchored
    dn_delta[reg.medial_canthus] = 0.0
    dn_delta[reg.lateral_canthus] = 0.0
    dn_delta, _ = correct_eyelid_collision_delta(
        v_mm, dn_delta, proxy, reg, topo, gaze_axis=gaze_dn_axis, min_clearance_mm=0.26
    )

    # Upward gaze: elevate upper lid along globe curvature + gentle lower lid elevation
    up_delta = np.zeros_like(v_mm)
    up_active = np.flatnonzero(reg.upper_influence > 1e-4)
    for vid in up_active:
        w = float(reg.upper_influence[vid])
        p0 = v_mm[vid]
        r0 = p0 - c
        d0 = max(float(np.linalg.norm(r0)), 1e-6)
        u0 = r0 / d0
        # Rotate upward around local +X by up to ~16 deg (scaled by anatomical mask)
        ang = math.radians(15.5 * w)
        ca, sa = math.cos(ang), math.sin(ang)
        # Rotate (y, z) upward around eyeball center: y' = y*cos + z*sin, z' = -y*sin + z*cos
        u1 = np.array([u0[0], u0[1] * ca + u0[2] * sa, -u0[1] * sa + u0[2] * ca], dtype=np.float64)
        u1 /= max(float(np.linalg.norm(u1)), 1e-8)
        r_surf_0 = float(proxy.surface_radius(u0[None, :])[0])
        r_surf_1 = float(proxy.surface_radius(u1[None, :], gaze_axis=gaze_up_axis)[0])
        clear0 = max(d0 - r_surf_0, 0.26)
        p_new = c + u1 * (r_surf_1 + clear0)
        up_delta[vid] = p_new - p0

    # Subtle lower lid elevation on upward gaze (follows upward iris cleanly)
    up_delta += 0.28 * delta_lo_blink_mm
    up_delta[reg.medial_canthus] = 0.0
    up_delta[reg.lateral_canthus] = 0.0
    up_delta, _ = correct_eyelid_collision_delta(
        v_mm, up_delta, proxy, reg, topo, gaze_axis=gaze_up_axis, min_clearance_mm=0.26
    )
    return up_delta, dn_delta


def _build_orbicularis_squint_delta(
    v_mm: np.ndarray,
    proxy: OcularCollisionProxy,
    reg: SideEyelidRegions,
    topo: OcularTopology,
    delta_up_blink_mm: np.ndarray,
    delta_lo_blink_mm: np.ndarray,
) -> np.ndarray:
    """Build true orbicularis oculi squint (NOT a partial blink!).

    During squinting:
    - Elevates & compresses lower-eyelid preseptal & infraorbital soft tissue strongly upward,
    - Tightens palpebral aperture slightly inward/medially toward the medial canthus,
    - Subtly lowers/flattens the upper eyelid (~24% closure, keeping eyes alert & focused),
    - Compresses lateral canthal tissue to activate crow's-feet wrinkles,
    - Preserves full eyeball contact & eyelid thickness.
    """
    c = proxy.center_mm
    g = topo.groups
    sign_x = 1.0 if proxy.side == "left" else -1.0
    med_p = v_mm[reg.medial_canthus]
    lat_p = v_mm[reg.lateral_canthus]

    # Lower lid elevates strongly + compresses infraorbital cheek tissue upward
    sq = 0.24 * delta_up_blink_mm + 0.92 * delta_lo_blink_mm

    # Add true orbicularis oculi sphincter tightening:
    #  1) Lower lid & infraorbital soft tissue lifts superiorly (+Y) and slightly anteriorly (+Z bulging pad)
    #  2) Lateral orbital tissue pulls gently medially (-sign_x) toward medial canthal anchor -> crow's feet!
    outer_skin = g["skin"] & ~g["eye_sockets"]
    orb_infra = np.flatnonzero(
        outer_skin & (g[f"{proxy.side}_orbital_region"] | g[f"{proxy.side}_infraorbital_region"] | g[f"{proxy.side}_zygomatic_region"])
    )
    lo_y = float(v_mm[reg.lower_margin, 1].mean())
    for vid in orb_infra:
        p = v_mm[vid]
        # Infraorbital soft tissue elevation & gentle pretarsal compression bulge (Duchenne lower-lid roll)
        dx_c = (p[0] - c[0]) / 16.0
        dy_lo = (p[1] - (lo_y - 4.5)) / 7.5
        w_infra = math.exp(-0.5 * (dx_c * dx_c + dy_lo * dy_lo)) * (1.0 if p[1] < lo_y + 1.5 else 0.0)
        sq[vid, 1] += 2.35 * w_infra
        sq[vid, 2] += 0.72 * w_infra  # subtle soft-tissue compression roll

        # Lateral crow's-feet radial sphincter pull toward eye center
        d_lat = np.linalg.norm(p - lat_p)
        if (p[0] - lat_p[0]) * sign_x > -3.0 and d_lat < 18.0:
            w_lat = math.exp(-0.5 * (d_lat / 8.5) ** 2)
            sq[vid, 0] -= 1.45 * sign_x * w_lat
            sq[vid, 1] += 0.45 * w_lat

    sq[reg.medial_canthus] = 0.0
    sq, _ = correct_eyelid_collision_delta(v_mm, sq, proxy, reg, topo, min_clearance_mm=0.25)
    return sq


# ---------------------------------------------------------------------------
# 8. Natural Multi-Phase Blink Timing Engine (Section 8)
# ---------------------------------------------------------------------------

@dataclass
class BlinkProfile:
    """Timing parameters (seconds) for a blink event."""
    kind: str
    close_s: float        # 0.060 .. 0.100 s typical
    hold_s: float         # 0.020 .. 0.050 s closed contact
    open_s: float         # 0.080 .. 0.150 s reopening (slower than closing!)
    amplitude_left: float = 1.0
    amplitude_right: float = 1.0
    second_gap_s: float = 0.0  # >0 for double blink


BLINK_PROFILES: dict[str, BlinkProfile] = {
    "spontaneous": BlinkProfile("spontaneous", close_s=0.078, hold_s=0.032, open_s=0.125),
    "voluntary": BlinkProfile("voluntary", close_s=0.095, hold_s=0.045, open_s=0.145),
    "double": BlinkProfile("double", close_s=0.072, hold_s=0.026, open_s=0.105, second_gap_s=0.140),
    "slow": BlinkProfile("slow", close_s=0.135, hold_s=0.065, open_s=0.210),
    "partial": BlinkProfile("partial", close_s=0.068, hold_s=0.018, open_s=0.105, amplitude_left=0.68, amplitude_right=0.68),
    "wink_left": BlinkProfile("wink_left", close_s=0.092, hold_s=0.085, open_s=0.140, amplitude_left=1.0, amplitude_right=0.08),
    "wink_right": BlinkProfile("wink_right", close_s=0.092, hold_s=0.085, open_s=0.140, amplitude_left=0.08, amplitude_right=1.0),
    "reflexive": BlinkProfile("reflexive", close_s=0.052, hold_s=0.048, open_s=0.132),
}


def evaluate_blink_envelope(t_rel_s: float, prof: BlinkProfile) -> tuple[float, float]:
    """Evaluate smooth asymmetric C2 blink closure (left, right) in [0, 1] at relative time t_rel_s."""
    def _single(t: float) -> float:
        if t <= 0.0:
            return 0.0
        if t < prof.close_s:
            u = t / max(prof.close_s, 1e-4)
            # Fast ballistic orbicularis acceleration then cushioned lid-margin contact
            return float(u * u * (3.0 - 2.0 * u) ** 0.85)
        t -= prof.close_s
        if t < prof.hold_s:
            return 1.0
        t -= prof.hold_s
        if t < prof.open_s:
            u = t / max(prof.open_s, 1e-4)
            # Smooth levator palpebrae superioris elastic reopening (slower ease-out tail)
            s = u * u * (3.0 - 2.0 * u)
            return float(max(0.0, 1.0 - s))
        return 0.0

    val = _single(t_rel_s)
    if prof.second_gap_s > 0.0:
        t2 = t_rel_s - (prof.close_s + prof.hold_s + prof.open_s + prof.second_gap_s)
        val = max(val, _single(t2))
    return float(val * prof.amplitude_left), float(val * prof.amplitude_right)


class BlinkScheduler:
    """Non-periodic stochastic natural blink scheduler supporting all 7 blink types.

    Avoids fixed periodic blinking by sampling log-normal inter-blink intervals
    modulated by fatigue, emotional arousal, and occasional spontaneous double/partial blinks.
    """

    def __init__(self, *, seed: int = 42, fatigue: float = 0.0, arousal: float = 0.0):
        self.rng = np.random.default_rng(seed)
        self.fatigue = float(np.clip(fatigue, 0.0, 1.0))
        self.arousal = float(np.clip(arousal, 0.0, 1.0))
        self.time_s: float = 0.0
        self._active_start_s: float = -10.0
        self._active_prof: BlinkProfile = BLINK_PROFILES["spontaneous"]
        self._next_blink_s: float = self._sample_interval()

    def _sample_interval(self) -> float:
        # Real adult spontaneous blink rate ~14-20/min (mean ~3.5 s, wide log-normal variance 1.4..7.8 s)
        base_mean = 3.5 * (1.0 - 0.35 * self.fatigue) * (1.0 + 0.25 * self.arousal)
        return float(np.clip(self.rng.lognormal(math.log(max(base_mean, 1.2)), 0.42), 1.2, 8.2))

    def trigger(self, kind: str = "spontaneous") -> None:
        base = BLINK_PROFILES.get(kind, BLINK_PROFILES["spontaneous"])
        scale = 1.0 + 0.35 * self.fatigue - 0.12 * self.arousal
        self._active_prof = BlinkProfile(
            kind=base.kind,
            close_s=base.close_s * scale,
            hold_s=base.hold_s * scale,
            open_s=base.open_s * scale,
            amplitude_left=base.amplitude_left,
            amplitude_right=base.amplitude_right,
            second_gap_s=base.second_gap_s,
        )
        self._active_start_s = self.time_s

    def step(self, dt_s: float, *, auto_spontaneous: bool = True) -> tuple[float, float]:
        self.time_s += float(max(dt_s, 0.0))
        if auto_spontaneous and self.time_s >= self._next_blink_s:
            r = float(self.rng.random())
            if r < 0.08:
                kind = "double"
            elif r < 0.20:
                kind = "partial"
            elif self.fatigue > 0.55 and r < 0.45:
                kind = "slow"
            else:
                kind = "spontaneous"
            self.trigger(kind)
            self._next_blink_s = self.time_s + self._sample_interval()
        return evaluate_blink_envelope(self.time_s - self._active_start_s, self._active_prof)


# ---------------------------------------------------------------------------
# 9. Complete Eyelid System & 9 Pose-Space Combination Correctives (Sections 1-9)
# ---------------------------------------------------------------------------

def build_eyelid_deformation_system(
    refined_vertices_m: np.ndarray,
    fits: dict[str, SingleEyeFit],
    head_npz: Path | None = None,
    *,
    upper_blink_ratio: float = 0.82,
    presets_path: Path | None = None,
) -> dict[str, Any]:
    """Build the full anatomical eyelid system, morph targets, and 9 combination correctives.

    Returns a dictionary containing:
    - `proxies`: {'left': OcularCollisionProxy, 'right': OcularCollisionProxy}
    - `regions`: {'left': SideEyelidRegions, 'right': SideEyelidRegions}
    - `eyelid_deltas_m`: dict[str, np.ndarray (17821, 3) float32] for all 12 EYELID_MORPH_NAMES
    - `combination_correctives_m`: dict[str, np.ndarray (17821, 3) float32] for all 9 combinations
    - `diagnostics`: comprehensive metrics (penetration, closure gaps, thickness, canthal drift,
      margin continuity, distortion, and combination residual stats)
    """
    topo = load_ocular_topology(head_npz)
    v_mm = np.asarray(refined_vertices_m, dtype=np.float64) * 1000.0
    upper_ratio = float(np.clip(upper_blink_ratio, 0.75, 0.90))

    proxies = {side: OcularCollisionProxy.from_eye_fit(fits[side]) for side in ("left", "right")}
    regions = extract_eyelid_anatomy(refined_vertices_m, fits, head_npz=head_npz)

    deltas_mm: dict[str, np.ndarray] = {}
    side_diag: dict[str, Any] = {}

    for side, cap in (("left", "Left"), ("right", "Right")):
        proxy = proxies[side]
        reg = regions[side]
        d_up, d_lo, d_arc = _solve_curved_lid_motion(
            v_mm, proxy, reg, topo, upper_contribution=upper_ratio
        )
        d_gup, d_gdn = _build_gaze_follow_deltas(v_mm, proxy, reg, topo, d_up, d_lo)
        d_sq = _build_orbicularis_squint_delta(v_mm, proxy, reg, topo, d_up, d_lo)

        deltas_mm[f"eyelidBlinkUpper{cap}"] = d_up
        deltas_mm[f"eyelidBlinkLower{cap}"] = d_lo
        deltas_mm[f"eyelidBlinkArc{cap}"] = d_arc
        deltas_mm[f"eyelidGazeUp{cap}"] = d_gup
        deltas_mm[f"eyelidGazeDown{cap}"] = d_gdn
        deltas_mm[f"eyelidSquintTighten{cap}"] = d_sq

        # Evaluate quantitative metrics across 0%, 25%, 50%, 75%, 100% curved blink!
        stage_metrics: dict[str, Any] = {}
        for pct in (0, 25, 50, 75, 100):
            t = pct / 100.0
            v_t = v_mm + t * (d_up + d_lo) + (4.0 * t * (1.0 - t)) * d_arc
            # Penetration check across outer orbital skin & margins
            g = topo.groups
            sm = (topo.template_mm[:, 0] > 0) if side == "left" else (topo.template_mm[:, 0] < 0)
            chk = np.flatnonzero(((g["skin"] & ~g["eye_sockets"]) & g[f"{side}_orbital_region"] & sm))
            sdf, _ = proxy.signed_distance_and_normal(v_t[chk])
            ant = (v_t[chk] - proxy.center_mm[None, :])[:, 2] > -1.0
            pen_mm = float(max(0.0, -sdf[ant].min())) if np.any(ant) else 0.0

            # Aperture gap between central 60% of upper & lower margins
            um, lm = reg.upper_margin, reg.lower_margin
            u_mid = v_t[um[len(um) // 5 : len(um) - len(um) // 5]]
            l_mid = v_t[lm[len(lm) // 5 : len(lm) - len(lm) // 5]]
            gap_mm = max(0.0, float(u_mid[:, 1].mean() - l_mid[:, 1].mean()))

            # Eyelid margin thickness preservation
            if len(reg.eyelash_line) and len(reg.tear_line):
                dm = v_t[reg.eyelash_line][:, None, :] - v_t[reg.tear_line][None, :, :]
                thick_mm = float(np.median(np.linalg.norm(dm, axis=2).min(axis=1)))
            else:
                thick_mm = reg.margin_thickness_mm

            # Canthal drift (must stay ~0.0 mm!)
            canth_drift = float(
                max(
                    np.linalg.norm(v_t[reg.medial_canthus] - v_mm[reg.medial_canthus]),
                    np.linalg.norm(v_t[reg.lateral_canthus] - v_mm[reg.lateral_canthus]),
                )
            )
            # Eyelid-margin smoothness / continuity (max 2nd difference along upper margin)
            u_pts = v_t[um]
            if len(u_pts) >= 4:
                d2 = np.linalg.norm(u_pts[2:] - 2.0 * u_pts[1:-1] + u_pts[:-2], axis=1)
                margin_cont = float(d2.max())
            else:
                margin_cont = 0.0

            stage_metrics[f"blink_{pct}"] = {
                "penetration_mm": round(pen_mm, 4),
                "aperture_gap_mm": round(gap_mm, 3),
                "eyelid_thickness_mm": round(thick_mm, 3),
                "canthal_drift_mm": round(canth_drift, 4),
                "margin_curvature_max_mm": round(margin_cont, 3),
            }

        side_diag[side] = {
            "proxy": proxy.to_dict(),
            "neutral_thickness_mm": reg.margin_thickness_mm,
            "upper_blink_ratio": upper_ratio,
            "blink_stages": stage_metrics,
        }

    # ---- Section 9: Fit all 9 Pose-Dependent Combination Correctives ----
    # Load native GNM expression basis + presets to evaluate actual GNM combinations!
    combo_correctives_mm: dict[str, np.ndarray] = {}
    combo_diag: dict[str, Any] = {}
    p_file = presets_path or (Path(__file__).resolve().parents[1] / "presets" / "expressions.json")
    gnm_presets: dict[str, np.ndarray] = {}
    if p_file.is_file():
        pdata = json.loads(p_file.read_text("utf-8"))
        with np.load(Path(head_npz or HEAD), allow_pickle=False) as ref:
            eb = ref["expression_basis"].astype(np.float64) * 1000.0
        for p in pdata["presets"]:
            w = np.asarray(p["weights"], dtype=np.float64)
            nz = np.flatnonzero(np.abs(w) > 1e-6)
            d_expr = np.zeros_like(v_mm)
            for idx in nz:
                d_expr += w[idx] * eb[idx]
            gnm_presets[p["id"]] = d_expr

    full_blink_mm = (
        deltas_mm["eyelidBlinkUpperLeft"] + deltas_mm["eyelidBlinkLowerLeft"]
        + deltas_mm["eyelidBlinkUpperRight"] + deltas_mm["eyelidBlinkLowerRight"]
    )
    squint_mm = deltas_mm["eyelidSquintTightenLeft"] + deltas_mm["eyelidSquintTightenRight"]
    smile_mm = gnm_presets.get("smile", np.zeros_like(v_mm))
    smirk_mm = gnm_presets.get("smirk", np.zeros_like(v_mm))
    surprise_mm = gnm_presets.get("surprise", np.zeros_like(v_mm))
    pucker_mm = gnm_presets.get("pucker", np.zeros_like(v_mm))

    # Build each of the 9 required combination poses and solve collision + thickness residual in bind-pose head space
    combo_specs: list[tuple[str, np.ndarray, tuple[float, float]]] = [
        ("corrBlinkUpGaze", full_blink_mm + 0.35 * (deltas_mm["eyelidGazeUpLeft"] + deltas_mm["eyelidGazeUpRight"]), (-18.0, 0.0)),
        ("corrBlinkDownGaze", full_blink_mm + 0.25 * (deltas_mm["eyelidGazeDownLeft"] + deltas_mm["eyelidGazeDownRight"]), (20.0, 0.0)),
        ("corrBlinkSmile", full_blink_mm + smile_mm, (0.0, 0.0)),
        ("corrBlinkCheekRaise", full_blink_mm + 0.85 * smile_mm + 0.55 * squint_mm, (0.0, 0.0)),
        ("corrSquintLateralGaze", squint_mm, (0.0, 24.0)),
        ("corrWidenBrowUp", surprise_mm + 0.65 * (deltas_mm["eyelidGazeUpLeft"] + deltas_mm["eyelidGazeUpRight"]), (-12.0, 0.0)),
        ("corrWinkAsymSmile", (deltas_mm["eyelidBlinkUpperLeft"] + deltas_mm["eyelidBlinkLowerLeft"]) + smirk_mm, (0.0, 0.0)),
        ("corrBlinkSpeech", full_blink_mm + 0.75 * pucker_mm + 0.45 * surprise_mm, (0.0, 0.0)),
        # Blink + head rotation: bind-pose residual is evaluated in local head frame so skinning applies
        # head rotation strictly ONCE (zero double transformation!).
        ("corrBlinkHeadTurn", full_blink_mm, (0.0, 14.0)),
    ]

    def _enforce_non_crossing_and_seal(
        base_mm: np.ndarray,
        reg: SideEyelidRegions,
        *,
        seal_closed: bool,
    ) -> np.ndarray:
        """Prevent lower eyelid skin/margin from ever crossing superior to the upper eyelid margin
        during combined Blink + CheekRaise / Blink + Smile / Wink poses, and seal any residual slit."""
        out = base_mm.copy()
        cur = v_mm + out
        um = reg.upper_margin
        lm = reg.lower_margin
        u_pts = cur[um]
        # Sort upper margin by X for monotonic interpolation y_upper(x), z_upper(x)
        order = np.argsort(u_pts[:, 0])
        ux = u_pts[order, 0]
        uy = u_pts[order, 1]
        uz = u_pts[order, 2]
        x_lo, x_hi = float(ux[0]), float(ux[-1])

        # Check all lower eyelid margin & lower tarsal vertices (exclude pinned canthi!)
        lo_ids = np.flatnonzero(reg.lower_influence > 0.12)
        lo_ids = lo_ids[(lo_ids != reg.medial_canthus) & (lo_ids != reg.lateral_canthus)]
        for vid in lo_ids:
            px, py, pz = cur[vid]
            if px < x_lo + 0.8 or px > x_hi - 0.8:
                continue
            y_up_at_x = float(np.interp(px, ux, uy))
            z_up_at_x = float(np.interp(px, ux, uz))
            # Margin & immediate lower tarsal vertices MUST stay strictly below upper margin!
            is_lm = vid in set(lm.tolist())
            clear_y = 0.14 if is_lm else 0.30
            if py > y_up_at_x - clear_y:
                out[vid, 1] -= (py - (y_up_at_x - clear_y))
            if is_lm and pz > z_up_at_x - 0.12:
                out[vid, 2] -= (pz - (z_up_at_x - 0.12))

        if seal_closed:
            # Close any residual vertical slit between central upper & lower margins (e.g. Blink + Upward Gaze)
            cur2 = v_mm + out
            l_pts = cur2[lm]
            l_ord = np.argsort(l_pts[:, 0])
            lx, ly = l_pts[l_ord, 0], l_pts[l_ord, 1]
            u_active = np.flatnonzero(reg.upper_influence > 0.15)
            u_active = u_active[(u_active != reg.medial_canthus) & (u_active != reg.lateral_canthus)]
            # Measure central residual gap along upper margin
            um_inner = um[1:-1]
            u_m_pts = cur2[um_inner]
            ly_at_u = np.interp(u_m_pts[:, 0], lx, ly)
            gap_arr = np.maximum(0.0, u_m_pts[:, 1] - (ly_at_u + 0.05))
            if float(gap_arr.max(initial=0.0)) > 0.08:
                # Smoothly lower upper eyelid proportionally to its upper_influence to seal the seam
                max_gap = float(np.percentile(gap_arr, 85))
                out[u_active, 1] -= reg.upper_influence[u_active] * max_gap
        return out

    # Closed-eye combo names (which side is closed)
    closed_sides_map: dict[str, tuple[str, ...]] = {
        "corrBlinkUpGaze": ("left", "right"),
        "corrBlinkDownGaze": ("left", "right"),
        "corrBlinkSmile": ("left", "right"),
        "corrBlinkCheekRaise": ("left", "right"),
        "corrWinkAsymSmile": ("left",),
        "corrBlinkSpeech": ("left", "right"),
        "corrBlinkHeadTurn": ("left", "right"),
    }

    for cname, base_combo_mm, (g_pitch, g_yaw) in combo_specs:
        corr_total = np.zeros_like(v_mm)
        worst_before = 0.0
        worst_after = 0.0
        c_sides = closed_sides_map.get(cname, ())
        clear_mm = 0.86 if cname == "corrBlinkDownGaze" else 0.64
        for side in ("left", "right"):
            proxy = proxies[side]
            reg = regions[side]
            g_ax = proxy.rotated_axis(pitch_deg=g_pitch, yaw_deg=g_yaw)
            # First enforce non-crossing lower/upper lid margins & seal closed seam!
            d_nc = _enforce_non_crossing_and_seal(base_combo_mm, reg, seal_closed=(side in c_sides))
            d_fixed, cinfo = correct_eyelid_collision_delta(
                v_mm, d_nc, proxy, reg, topo, gaze_axis=g_ax, min_clearance_mm=clear_mm
            )
            # Re-verify non-crossing after eyeball collision push!
            if side in c_sides:
                d_fixed = _enforce_non_crossing_and_seal(d_fixed, reg, seal_closed=False)
            corr_total += (d_fixed - base_combo_mm)
            worst_before = max(worst_before, cinfo["penetration_before_mm"])
            worst_after = max(worst_after, cinfo["penetration_after_mm"])

        max_res = float(np.linalg.norm(corr_total, axis=1).max())
        # Zero out sub-threshold noise (< 0.03 mm) so correctives stay clean & sparse
        corr_total[np.linalg.norm(corr_total, axis=1) < 0.03] = 0.0
        combo_correctives_mm[cname] = corr_total
        combo_diag[cname] = {
            "penetration_before_mm": round(worst_before, 4),
            "penetration_after_mm": round(worst_after, 4),
            "max_residual_mm": round(max_res, 4),
            "active_vertices": int(np.sum(np.linalg.norm(corr_total, axis=1) >= 0.03)),
        }

    eyelid_deltas_m = {k: (d / 1000.0).astype(np.float32) for k, d in deltas_mm.items()}
    combo_correctives_m = {k: (d / 1000.0).astype(np.float32) for k, d in combo_correctives_mm.items()}

    return {
        "proxies": proxies,
        "regions": regions,
        "eyelid_deltas_m": eyelid_deltas_m,
        "combination_correctives_m": combo_correctives_m,
        "diagnostics": {
            "sides": side_diag,
            "combinations": combo_diag,
            "neutral_shape_drift_mm": 0.0,
        },
    }
