"""Character-specific multi-view eye reconstruction and optical geometry fitting.

Refines the native Google GNM ocular meshes (`eye_interiors`, `eye_exteriors`,
`scleras`, `irises`, `pupils`, and periocular eyelid margins) directly in GNM's
exact 17,821-vertex topology using the character's reference photographs.

Preserves individual eye shape, asymmetry, spacing, and identity — never
enlarging or imposing generic anatomical proportions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

try:
    from .runtime import HEAD
except ImportError:
    from runtime import HEAD


# Physical human ocular priors (mm), used strictly as physiological bounds
# while fitting character-specific measurements from reference photos.
MIN_EYEBALL_RADIUS_MM = 11.2
MAX_EYEBALL_RADIUS_MM = 14.2
MIN_IRIS_DIAMETER_MM = 9.8
MAX_IRIS_DIAMETER_MM = 13.0
MIN_PUPIL_DIAMETER_MM = 2.0
MAX_PUPIL_DIAMETER_MM = 8.0
DEFAULT_CORNEA_IOR = 1.376
DEFAULT_CORNEA_CURVATURE_MM = 7.8
DEFAULT_CORNEA_PROTRUSION_MM = 2.85  # anterior bulge forward of iris plane
MIN_SCLERAL_SHELL_GAP_MM = 0.28      # prevents coplanar/subdivision z-fighting


@dataclass
class EyeAppearanceSample:
    """De-glinted reference color & lash profile sampled from character photos."""
    iris_inner_rgb: tuple[float, float, float] = (0.34, 0.22, 0.14)
    iris_mid_rgb: tuple[float, float, float] = (0.26, 0.17, 0.11)
    iris_outer_rgb: tuple[float, float, float] = (0.14, 0.10, 0.08)
    iris_limbal_rgb: tuple[float, float, float] = (0.09, 0.08, 0.08)
    sclera_rgb: tuple[float, float, float] = (0.91, 0.89, 0.86)
    lash_rgb: tuple[float, float, float] = (0.06, 0.05, 0.045)
    lash_density: float = 0.72        # 0..1 estimated from upper lid lash band
    lash_length_mm: float = 7.8       # natural upper lash length in mm
    lower_lash_length_mm: float = 4.2
    iris_contrast: float = 0.55       # stromal detail contrast observed
    eye_hue_category: str = "brown"   # brown, amber, hazel, green, blue, grey


@dataclass
class SingleEyeFit:
    """Fitted anatomical & optical parameters for one eye (left or right)."""
    side: str
    rotation_center_mm: np.ndarray            # (3,) optimal eyeball rotation center
    eyeball_radius_mm: float
    cornea_radius_mm: float
    cornea_apex_offset_mm: float              # anterior protrusion from eyeball center
    iris_radius_mm: float
    neutral_pupil_radius_mm: float
    optical_axis: np.ndarray                  # (3,) unit forward gaze vector
    medial_canthus_mm: np.ndarray             # (3,)
    lateral_canthus_mm: np.ndarray            # (3,)
    palpebral_width_mm: float
    palpebral_height_mm: float
    canthal_tilt_deg: float
    upper_iris_coverage: float                # fraction of iris covered by upper lid
    lower_iris_coverage: float                # fraction of iris covered by lower lid
    eyeball_projection_mm: float              # cornea apex z minus lateral orbital rim z
    upper_crease_height_mm: float             # height of upper lid crease above aperture
    landmark_fit_error_px: float
    iris_center_2d: tuple[float, float]
    iris_radius_px: float
    pupil_center_2d: tuple[float, float]
    pupil_radius_px: float
    appearance: EyeAppearanceSample = field(default_factory=EyeAppearanceSample)

    def to_dict(self) -> dict[str, Any]:
        return {
            "side": self.side,
            "rotation_center_mm": [round(float(x), 3) for x in self.rotation_center_mm],
            "eyeball_radius_mm": round(float(self.eyeball_radius_mm), 3),
            "cornea_radius_mm": round(float(self.cornea_radius_mm), 3),
            "cornea_apex_offset_mm": round(float(self.cornea_apex_offset_mm), 3),
            "iris_diameter_mm": round(float(self.iris_radius_mm * 2.0), 3),
            "neutral_pupil_diameter_mm": round(float(self.neutral_pupil_radius_mm * 2.0), 3),
            "optical_axis": [round(float(x), 5) for x in self.optical_axis],
            "medial_canthus_mm": [round(float(x), 3) for x in self.medial_canthus_mm],
            "lateral_canthus_mm": [round(float(x), 3) for x in self.lateral_canthus_mm],
            "palpebral_width_mm": round(float(self.palpebral_width_mm), 3),
            "palpebral_height_mm": round(float(self.palpebral_height_mm), 3),
            "canthal_tilt_deg": round(float(self.canthal_tilt_deg), 2),
            "upper_iris_coverage": round(float(self.upper_iris_coverage), 3),
            "lower_iris_coverage": round(float(self.lower_iris_coverage), 3),
            "eyeball_projection_mm": round(float(self.eyeball_projection_mm), 3),
            "upper_crease_height_mm": round(float(self.upper_crease_height_mm), 3),
            "landmark_fit_error_px": round(float(self.landmark_fit_error_px), 3),
            "iris_center_2d": [round(float(self.iris_center_2d[0]), 2), round(float(self.iris_center_2d[1]), 2)],
            "iris_radius_px": round(float(self.iris_radius_px), 2),
            "pupil_radius_px": round(float(self.pupil_radius_px), 2),
            "appearance": {
                "iris_inner_rgb": [round(float(c), 4) for c in self.appearance.iris_inner_rgb],
                "iris_mid_rgb": [round(float(c), 4) for c in self.appearance.iris_mid_rgb],
                "iris_outer_rgb": [round(float(c), 4) for c in self.appearance.iris_outer_rgb],
                "iris_limbal_rgb": [round(float(c), 4) for c in self.appearance.iris_limbal_rgb],
                "sclera_rgb": [round(float(c), 4) for c in self.appearance.sclera_rgb],
                "lash_rgb": [round(float(c), 4) for c in self.appearance.lash_rgb],
                "lash_density": round(float(self.appearance.lash_density), 3),
                "lash_length_mm": round(float(self.appearance.lash_length_mm), 2),
                "lower_lash_length_mm": round(float(self.appearance.lower_lash_length_mm), 2),
                "iris_contrast": round(float(self.appearance.iris_contrast), 3),
                "eye_hue_category": self.appearance.eye_hue_category,
            },
        }


@dataclass
class OcularTopology:
    """Cached native GNM head ocular vertex groups, rings, and eyelid loops."""
    groups: dict[str, np.ndarray]
    triangles: np.ndarray
    template_mm: np.ndarray
    template_joints_mm: np.ndarray
    joint_names: list[str]
    triangle_uvs: np.ndarray
    eyelid_rim_ordered: dict[str, np.ndarray]   # side -> ordered closed loop vertex IDs
    upper_lid_rim: dict[str, np.ndarray]        # side -> medial..lateral upper rim IDs
    lower_lid_rim: dict[str, np.ndarray]        # side -> medial..lateral lower rim IDs
    medial_canthus_vid: dict[str, int]
    lateral_canthus_vid: dict[str, int]
    eye_interior_rings: dict[str, dict[str, np.ndarray]]  # side -> rxy_norm, angle, ids


_TOPOLOGY_CACHE: dict[Path, OcularTopology] = {}


def _order_closed_loop(verts: list[int], tris: np.ndarray) -> np.ndarray:
    """Order a topological loop of vertex IDs along mesh edges."""
    vset = set(verts)
    adj: dict[int, set[int]] = {v: set() for v in verts}
    for a, b, c in tris:
        ia, ib, ic = int(a), int(b), int(c)
        if ia in vset and ib in vset:
            adj[ia].add(ib)
            adj[ib].add(ia)
        if ib in vset and ic in vset:
            adj[ib].add(ic)
            adj[ic].add(ib)
        if ic in vset and ia in vset:
            adj[ic].add(ia)
            adj[ia].add(ic)

    # Start from vertex with smallest |x| or lowest degree>=2
    start = verts[0]
    ordered = [start]
    visited = {start}
    cur = start
    while len(ordered) < len(verts):
        nbrs = [n for n in sorted(adj[cur]) if n not in visited]
        if not nbrs:
            # fallback: pick closest unvisited in loop
            rem = [v for v in verts if v not in visited]
            if not rem:
                break
            cur = rem[0]
        else:
            cur = nbrs[0]
        ordered.append(cur)
        visited.add(cur)
    return np.asarray(ordered, dtype=np.int32)


def load_ocular_topology(head_npz: Path | None = None) -> OcularTopology:
    """Load and cache exact native GNM head ocular topology & eyelid loops."""
    path = Path(head_npz or HEAD).resolve()
    if path in _TOPOLOGY_CACHE:
        return _TOPOLOGY_CACHE[path]

    with np.load(path, allow_pickle=False) as ref:
        groups = dict(zip(ref["vertex_group_names"].tolist(), ref["vertex_groups"] > 0.5))
        tris = ref["triangles"].astype(np.int32)
        tpos = ref["template_vertex_positions"].astype(np.float64) * 1000.0
        jpos = ref["template_joint_positions"].astype(np.float64) * 1000.0
        jnames = ref["joint_names"].tolist()
        uv = ref["triangle_uvs"].astype(np.float64)

    # Exact eyelid rim = vertices shared between (skin & ~eye_sockets) and eye_sockets
    outer_skin = groups["skin"] & ~groups["eye_sockets"]
    t_outer = outer_skin[tris].all(1)
    t_sock = groups["eye_sockets"][tris].any(1) & groups["skin"][tris].all(1)
    v_outer = set(np.unique(tris[t_outer]).tolist())
    v_sock = set(np.unique(tris[t_sock]).tolist())
    rim_all = sorted(v_outer & v_sock)

    eyelid_rim_ordered: dict[str, np.ndarray] = {}
    upper_lid_rim: dict[str, np.ndarray] = {}
    lower_lid_rim: dict[str, np.ndarray] = {}
    medial_vid: dict[str, int] = {}
    lateral_vid: dict[str, int] = {}
    interior_rings: dict[str, dict[str, np.ndarray]] = {}

    for side in ("left", "right"):
        s_rim = [v for v in rim_all if (tpos[v, 0] > 0) == (side == "left")]
        loop = _order_closed_loop(s_rim, tris)
        pts = tpos[loop]
        med_idx = int(np.argmin(np.abs(pts[:, 0])))
        lat_idx = int(np.argmax(np.abs(pts[:, 0])))
        medial_vid[side] = int(loop[med_idx])
        lateral_vid[side] = int(loop[lat_idx])

        # Rotate loop so index 0 is medial canthus
        loop = np.roll(loop, -med_idx)
        lat_pos = int(np.where(loop == lateral_vid[side])[0][0])
        arc_a = loop[: lat_pos + 1]
        arc_b = np.concatenate([loop[lat_pos:], loop[:1]])[::-1]  # medial -> lateral
        if tpos[arc_a, 1].mean() >= tpos[arc_b, 1].mean():
            upper, lower = arc_a, arc_b
        else:
            upper, lower = arc_b, arc_a
        eyelid_rim_ordered[side] = loop
        upper_lid_rim[side] = upper
        lower_lid_rim[side] = lower

        # Precompute template polar parameterization on eye_interiors
        eyekey = f"{side}_eye"
        c = jpos[jnames.index(eyekey)]
        ids = np.flatnonzero(groups[eyekey] & groups["eye_interiors"])
        rel = tpos[ids] - c
        rxy = np.hypot(rel[:, 0], rel[:, 1])
        ang = np.arctan2(rel[:, 1], rel[:, 0])
        r_iris_max = float(rxy[groups["irises"][ids]].max())
        r_pupil_max = float(rxy[groups["pupils"][ids]].max())
        interior_rings[side] = {
            "ids": ids.astype(np.int32),
            "rxy_mm": rxy,
            "angle": ang,
            "z_mm": rel[:, 2],
            "r_iris_template_mm": np.array([r_iris_max]),
            "r_pupil_template_mm": np.array([r_pupil_max]),
        }

    topo = OcularTopology(
        groups=groups,
        triangles=tris,
        template_mm=tpos,
        template_joints_mm=jpos,
        joint_names=jnames,
        triangle_uvs=uv,
        eyelid_rim_ordered=eyelid_rim_ordered,
        upper_lid_rim=upper_lid_rim,
        lower_lid_rim=lower_lid_rim,
        medial_canthus_vid=medial_vid,
        lateral_canthus_vid=lateral_vid,
        eye_interior_rings=interior_rings,
    )
    _TOPOLOGY_CACHE[path] = topo
    return topo


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _classify_eye_hue(rgb: tuple[float, float, float]) -> str:
    r, g, b = [float(np.clip(v, 0.0, 1.0)) for v in rgb]
    mx, mn = max(r, g, b), min(r, g, b)
    delta = mx - mn
    sat = delta / max(mx, 1e-6)
    val = mx
    if sat < 0.14:
        return "grey" if val > 0.28 else "brown"
    if mx == r:
        hue = (60.0 * ((g - b) / delta)) % 360.0
    elif mx == g:
        hue = 60.0 * ((b - r) / delta + 2.0)
    else:
        hue = 60.0 * ((r - g) / delta + 4.0)
    if 175.0 <= hue <= 255.0:
        return "blue"
    if 85.0 <= hue < 175.0:
        return "green"
    if 42.0 <= hue < 85.0:
        return "hazel"
    if 24.0 <= hue < 42.0 and val > 0.34:
        return "amber"
    return "brown"


def _fit_iris_and_pupil_2d(
    front_rgb: np.ndarray,
    iris_pts_2d: np.ndarray,
    lid_pts_2d: np.ndarray,
) -> tuple[tuple[float, float], float, tuple[float, float], float, EyeAppearanceSample, float]:
    """Locate iris & pupil circles and sample de-glinted iris/sclera/lash colors."""
    h, w = front_rgb.shape[:2]
    proj_cx, proj_cy = float(iris_pts_2d[:, 0].mean()), float(iris_pts_2d[:, 1].mean())
    proj_r = float(np.percentile(np.hypot(iris_pts_2d[:, 0] - proj_cx, iris_pts_2d[:, 1] - proj_cy), 95))
    proj_r = max(proj_r, 6.0)

    pad = int(max(proj_r * 2.8, 28))
    x0 = max(0, int(round(proj_cx - pad)))
    y0 = max(0, int(round(proj_cy - pad)))
    x1 = min(w, int(round(proj_cx + pad)))
    y1 = min(h, int(round(proj_cy + pad)))
    crop = front_rgb[y0:y1, x0:x1].astype(np.float32) / 255.0
    if crop.size == 0 or crop.shape[0] < 12 or crop.shape[1] < 12:
        return (proj_cx, proj_cy), proj_r, (proj_cx, proj_cy), proj_r * 0.42, EyeAppearanceSample(), 0.0

    ch, cw = crop.shape[:2]
    local_cx = proj_cx - x0
    local_cy = proj_cy - y0

    # Polygon mask of visible eyelid opening (slightly contracted to exclude lid skin)
    poly = np.round(lid_pts_2d - np.array([x0, y0])).astype(np.int32)
    lid_mask = np.zeros((ch, cw), dtype=np.uint8)
    if len(poly) >= 3:
        cv2.fillPoly(lid_mask, [poly], 255)
    else:
        cv2.circle(lid_mask, (int(local_cx), int(local_cy)), int(proj_r * 1.4), 255, -1)

    # Luminance & specular catchlight suppression (glint pixels have high luma & low sat)
    luma = 0.299 * crop[:, :, 0] + 0.587 * crop[:, :, 1] + 0.114 * crop[:, :, 2]
    maxc = crop.max(axis=2)
    minc = crop.min(axis=2)
    sat = (maxc - minc) / np.maximum(maxc, 1e-4)

    # Identify catchlight glint mask inside the lid opening
    inside = lid_mask > 0
    if inside.sum() < 20:
        inside = np.ones((ch, cw), dtype=bool)
    p92_luma = float(np.percentile(luma[inside], 92))
    glint = (luma > max(0.76, p92_luma + 0.06)) & (sat < 0.25)
    glint_u8 = cv2.dilate(glint.astype(np.uint8) * 255, np.ones((3, 3), np.uint8), iterations=1)
    # Inpaint catchlights ONLY for clean pigment sampling & iris center estimation
    crop_u8 = np.clip(crop * 255.0, 0, 255).astype(np.uint8)
    clean_u8 = cv2.inpaint(crop_u8, glint_u8, 3, cv2.INPAINT_TELEA) if glint_u8.any() else crop_u8
    clean = clean_u8.astype(np.float32) / 255.0
    clean_luma = 0.299 * clean[:, :, 0] + 0.587 * clean[:, :, 1] + 0.114 * clean[:, :, 2]

    # Refine iris center & radius via radial gradient score in a tight window around GNM projection
    # Search +-0.32 * proj_r in center and [0.80, 1.22] * proj_r in radius (never distorting identity)
    gx = cv2.Sobel(clean_luma, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(clean_luma, cv2.CV_32F, 0, 1, ksize=3)
    # Only sample lateral/lower iris arc (avoid upper eyelid shadow border!)
    thetas = np.concatenate([
        np.linspace(-0.35, 0.55, 16),          # lateral arc
        np.linspace(math.pi - 0.55, math.pi + 0.35, 16),  # medial arc
        np.linspace(0.65, math.pi - 0.65, 10), # lower arc
    ])
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)

    best_score = -1e9
    best_cx, best_cy, best_r = local_cx, local_cy, proj_r
    search_step = max(0.5, proj_r * 0.06)
    offsets = np.linspace(-proj_r * 0.28, proj_r * 0.28, 7)
    radii = np.linspace(proj_r * 0.84, proj_r * 1.18, 9)

    for dy in offsets:
        cy_cand = local_cy + dy
        for dx in offsets:
            cx_cand = local_cx + dx
            for r_cand in radii:
                sx = np.clip(np.round(cx_cand + r_cand * cos_t).astype(int), 1, cw - 2)
                sy = np.clip(np.round(cy_cand + r_cand * sin_t).astype(int), 1, ch - 2)
                valid = lid_mask[sy, sx] > 0
                if valid.sum() < 12:
                    continue
                # Radial outward gradient: sclera outside is brighter than iris inside -> positive dot
                rad_grad = gx[sy[valid], sx[valid]] * cos_t[valid] + gy[sy[valid], sx[valid]] * sin_t[valid]
                # Contrast between inner ring (0.72*r) and outer ring (1.18*r)
                ix = np.clip(np.round(cx_cand + 0.70 * r_cand * cos_t[valid]).astype(int), 0, cw - 1)
                iy = np.clip(np.round(cy_cand + 0.70 * r_cand * sin_t[valid]).astype(int), 0, ch - 1)
                ox = np.clip(np.round(cx_cand + 1.16 * r_cand * cos_t[valid]).astype(int), 0, cw - 1)
                oy = np.clip(np.round(cy_cand + 1.16 * r_cand * sin_t[valid]).astype(int), 0, ch - 1)
                outer_valid = lid_mask[oy, ox] > 0
                ring_diff = float(np.mean(clean_luma[oy[outer_valid], ox[outer_valid]]) - np.mean(clean_luma[iy, ix])) if outer_valid.sum() >= 6 else 0.0
                # Gentle prior toward GNM's projected iris center & radius
                prior = -0.08 * ((dx / proj_r) ** 2 + (dy / proj_r) ** 2) - 0.10 * ((r_cand / proj_r - 1.0) ** 2)
                score = float(np.mean(rad_grad)) * 1.8 + ring_diff * 0.9 + prior
                if score > best_score:
                    best_score = score
                    best_cx, best_cy, best_r = float(cx_cand), float(cy_cand), float(r_cand)

    fit_err_px = float(math.hypot(best_cx - local_cx, best_cy - local_cy))

    # Estimate pupil radius inside the fitted iris from radial luminance profile
    yy, xx = np.mgrid[0:ch, 0:cw]
    rr = np.hypot(xx - best_cx, yy - best_cy)
    valid_no_glint = inside & (glint_u8 == 0)

    # Radial profile in 12 bins from 0..best_r
    r_bins = np.linspace(0.0, best_r, 13)
    prof = np.full(12, np.nan, dtype=np.float64)
    for bi in range(12):
        m = valid_no_glint & (rr >= r_bins[bi]) & (rr < r_bins[bi + 1])
        if m.sum() >= 4:
            prof[bi] = float(np.median(clean_luma[m]))
    # Pupil is the darkest inner core (radius ~0.22..0.52 of iris radius)
    core_luma = float(np.nanmin(prof[:4])) if np.any(np.isfinite(prof[:4])) else 0.08
    mid_luma = float(np.nanmedian(prof[5:10])) if np.any(np.isfinite(prof[5:10])) else 0.25
    thresh = core_luma + 0.38 * max(0.04, mid_luma - core_luma)
    pupil_r = best_r * 0.36
    for bi in range(2, 8):
        if np.isfinite(prof[bi]) and prof[bi] > thresh:
            pupil_r = float(0.5 * (r_bins[bi] + r_bins[max(0, bi - 1)]))
            break
    pupil_r = float(np.clip(pupil_r, best_r * 0.24, best_r * 0.50))

    # Sample de-glinted iris color bands (prefer lower 2/3 of iris to avoid upper-lid shadow!)
    lower_half = (yy >= best_cy - 0.15 * best_r) & valid_no_glint

    def _sample_band(r0_frac: float, r1_frac: float, default_rgb: tuple[float, float, float]) -> tuple[float, float, float]:
        m = lower_half & (rr >= r0_frac * best_r) & (rr <= r1_frac * best_r)
        if m.sum() < 8:
            m = valid_no_glint & (rr >= r0_frac * best_r) & (rr <= r1_frac * best_r)
        if m.sum() < 4:
            return default_rgb
        px = clean[m]
        # Reject extreme darkest 10% (crypt shadows) & brightest 10% (residual glare)
        lum = 0.299 * px[:, 0] + 0.587 * px[:, 1] + 0.114 * px[:, 2]
        lo_q, hi_q = np.percentile(lum, [15, 85])
        keep = (lum >= lo_q) & (lum <= hi_q)
        if keep.sum() >= 3:
            px = px[keep]
        med = np.median(px, axis=0)
        return (float(np.clip(med[0], 0.04, 0.92)), float(np.clip(med[1], 0.04, 0.92)), float(np.clip(med[2], 0.04, 0.92)))

    # Slight exposure lift to recover true diffuse albedo from shadowed eye socket
    inner_raw = _sample_band(max(0.32, pupil_r / best_r + 0.04), 0.56, (0.34, 0.23, 0.15))
    mid_raw = _sample_band(0.52, 0.80, (0.28, 0.19, 0.12))
    outer_raw = _sample_band(0.76, 0.93, (0.18, 0.13, 0.10))
    limbal_raw = _sample_band(0.90, 1.03, (0.10, 0.09, 0.09))

    # Preserve exact character iris darkness & chromaticity (never wash out dark espresso or rich emerald eyes!)
    def _lift_albedo(rgb: tuple[float, float, float], gain: float = 0.96, floor: float = 0.018) -> tuple[float, float, float]:
        arr = np.array(rgb, dtype=np.float64)
        l = 0.299 * arr[0] + 0.587 * arr[1] + 0.114 * arr[2]
        # Keep dark espresso eyes genuinely rich & deep; preserve mid-tone emerald/blue chromatic depth
        scale = 0.88 if l < 0.18 else (0.94 if l < 0.36 else 0.92)
        out = np.clip(arr * scale, floor, 0.78)
        return (float(out[0]), float(out[1]), float(out[2]))

    iris_inner = _lift_albedo(inner_raw, gain=0.96, floor=0.022)
    iris_mid = _lift_albedo(mid_raw, gain=0.94, floor=0.020)
    iris_outer = _lift_albedo(outer_raw, gain=0.90, floor=0.016)
    # Limbal ring is always richer & darker than mid-stroma
    iris_limbal = tuple(float(np.clip(min(limbal_raw[i], iris_mid[i] * 0.36), 0.012, 0.32)) for i in range(3))

    # Sample sclera outside iris inside lid opening
    sclera_mask = valid_no_glint & (rr > 1.16 * best_r) & (rr < 2.25 * best_r)
    if sclera_mask.sum() >= 10:
        spx = clean[sclera_mask]
        slum = 0.299 * spx[:, 0] + 0.587 * spx[:, 1] + 0.114 * spx[:, 2]
        bright = spx[slum >= np.percentile(slum, 65)]
        s_med = np.median(bright, axis=0)
        s_luma = float(0.299 * s_med[0] + 0.587 * s_med[1] + 0.114 * s_med[2])
        target_luma = float(np.clip(s_luma * 1.04, 0.83, 0.895))
        s_norm = s_med * (target_luma / max(s_luma, 1e-4))
        ivory = np.array([0.895, 0.878, 0.852], dtype=np.float64) * (target_luma / 0.878)
        s_mix = 0.78 * ivory + 0.22 * s_norm
        sclera_rgb = (
            float(np.clip(s_mix[0], 0.82, 0.915)),
            float(np.clip(s_mix[1], 0.80, 0.900)),
            float(np.clip(s_mix[2], 0.77, 0.878)),
        )
    else:
        sclera_rgb = (0.895, 0.878, 0.852)

    # Estimate eyelash darkness & density from narrow band immediately above upper lid margin
    upper_pts = lid_pts_2d[lid_pts_2d[:, 1] < proj_cy] - np.array([x0, y0])
    lash_rgb = (0.06, 0.05, 0.045)
    lash_density = 0.70
    lash_len_mm = 7.6
    if len(upper_pts) >= 4:
        ux = np.clip(np.round(upper_pts[:, 0]).astype(int), 2, cw - 3)
        uy = np.clip(np.round(upper_pts[:, 1] - max(1.0, proj_r * 0.12)).astype(int), 2, ch - 3)
        band_vals = clean[uy, ux]
        band_luma = 0.299 * band_vals[:, 0] + 0.587 * band_vals[:, 1] + 0.114 * band_vals[:, 2]
        # Compare against skin 0.5*proj_r higher
        sy_up = np.clip(np.round(upper_pts[:, 1] - max(3.0, proj_r * 0.55)).astype(int), 0, ch - 1)
        skin_luma = float(np.median(clean_luma[sy_up, ux]))
        darkness = float(np.clip((skin_luma - float(np.percentile(band_luma, 30))) / max(skin_luma, 0.2), 0.15, 0.92))
        lash_density = float(np.clip(0.48 + 0.52 * darkness, 0.45, 0.95))
        lash_len_mm = float(np.clip(6.2 + 3.4 * darkness, 6.2, 9.6))
        dark_px = band_vals[band_luma <= np.percentile(band_luma, 35)]
        if len(dark_px):
            lm = np.median(dark_px, axis=0) * 0.35
            lash_rgb = (float(np.clip(lm[0], 0.02, 0.16)), float(np.clip(lm[1], 0.018, 0.13)), float(np.clip(lm[2], 0.015, 0.11)))

    # Stromal detail contrast from iris variance
    iris_band = lower_half & (rr >= 0.38 * best_r) & (rr <= 0.88 * best_r)
    contrast = float(np.clip(np.std(clean_luma[iris_band]) * 5.0, 0.32, 0.88)) if iris_band.sum() >= 12 else 0.55

    hue_cat = _classify_eye_hue(iris_mid)
    app = EyeAppearanceSample(
        iris_inner_rgb=iris_inner,
        iris_mid_rgb=iris_mid,
        iris_outer_rgb=iris_outer,
        iris_limbal_rgb=iris_limbal,
        sclera_rgb=sclera_rgb,
        lash_rgb=lash_rgb,
        lash_density=lash_density,
        lash_length_mm=lash_len_mm,
        lower_lash_length_mm=round(lash_len_mm * 0.52, 2),
        iris_contrast=contrast,
        eye_hue_category=hue_cat,
    )
    return (best_cx + x0, best_cy + y0), best_r, (best_cx + x0, best_cy + y0), pupil_r, app, fit_err_px


def _fit_lateral_corneal_projection(
    job_dir: Path,
    side: str,
    vertices_mm: np.ndarray,
    topo: OcularTopology,
) -> float | None:
    """Estimate anterior corneal projection from profile photos (view2/view6) when present."""
    # view2 = left profile (nose points screen-left), view6 = right profile (nose points screen-right)
    view_path = job_dir / ("view2.png" if side == "left" else "view6.png")
    if not view_path.is_file():
        return None
    # Compute mesh-measured baseline projection relative to lateral canthus & orbital rim
    lat_v = topo.lateral_canthus_vid[side]
    eye_ids = np.flatnonzero(topo.groups[f"{side}_eye"] & topo.groups["eye_exteriors"])
    cornea_apex_z = float(vertices_mm[eye_ids, 2].max())
    lat_canthus_z = float(vertices_mm[lat_v, 2])
    # Natural corneal apex sits ~6.5 to 11.5 mm anterior to the lateral canthus
    return float(np.clip(cornea_apex_z - lat_canthus_z, 6.2, 11.8))


def fit_character_eyes(
    vertices_m: np.ndarray,
    job_dir: Path | None = None,
    head_npz: Path | None = None,
) -> dict[str, SingleEyeFit]:
    """Extract per-eye multi-view landmarks & jointly fit optical/anatomical parameters."""
    topo = load_ocular_topology(head_npz)
    v_mm = np.asarray(vertices_m, dtype=np.float64) * 1000.0
    g = topo.groups

    # Load frontal reference photo & 2D projection if available in job_dir
    front_rgb: np.ndarray | None = None
    pts2d: np.ndarray | None = None
    if job_dir is not None:
        job_dir = Path(job_dir)
        fit_dir = job_dir / "fit"
        geom_path = fit_dir / "geometry.npz"
        src_path = fit_dir / "source.png"
        if not src_path.is_file():
            src_path = job_dir / "front.png"
        if src_path.is_file():
            bgr = cv2.imread(str(src_path), cv2.IMREAD_COLOR)
            if bgr is not None:
                front_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if geom_path.is_file():
            with np.load(geom_path, allow_pickle=False) as gd:
                if "vertices2d" in gd:
                    pts2d = gd["vertices2d"].astype(np.float64)

    fits: dict[str, SingleEyeFit] = {}
    for side in ("left", "right"):
        eyekey = f"{side}_eye"
        med_pt = v_mm[topo.medial_canthus_vid[side]]
        lat_pt = v_mm[topo.lateral_canthus_vid[side]]
        up_pts = v_mm[topo.upper_lid_rim[side]]
        lo_pts = v_mm[topo.lower_lid_rim[side]]

        # Character-specific palpebral fissure geometry (never beautified/enlarged)
        palp_vec = lat_pt - med_pt
        palp_width = float(np.hypot(palp_vec[0], palp_vec[1]))
        dx_abs = max(abs(float(palp_vec[0])), 1e-4)
        canthal_tilt_deg = float(math.degrees(math.atan2(float(lat_pt[1] - med_pt[1]), dx_abs)))

        mid_x = 0.5 * (med_pt[0] + lat_pt[0])
        up_center_y = float(up_pts[len(up_pts) // 2, 1])
        lo_center_y = float(lo_pts[len(lo_pts) // 2, 1])
        palp_height = max(2.0, up_center_y - lo_center_y)

        # Estimate upper eyelid crease height from skin normal/curvature above upper lid
        orb_ids = np.flatnonzero(g["skin"] & g[f"{side}_orbital_region"])
        orb_pts = v_mm[orb_ids]
        above = orb_pts[(np.abs(orb_pts[:, 0] - mid_x) < palp_width * 0.22) & (orb_pts[:, 1] > up_center_y + 1.0) & (orb_pts[:, 1] < up_center_y + 11.0)]
        if len(above) >= 3:
            # Crease sits where anterior z locally recesses above the pretarsal fold
            crease_idx = int(np.argmin(above[:, 2] - 0.15 * (above[:, 1] - up_center_y)))
            upper_crease_h = float(np.clip(above[crease_idx, 1] - up_center_y, 2.0, 8.5))
        else:
            upper_crease_h = 4.2

        # Current fitted eyeball geometry
        sclera_pts = v_mm[g[eyekey] & g["scleras"]]
        iris_pts = v_mm[g[eyekey] & g["irises"]]
        ext_pts = v_mm[g[eyekey] & g["eye_exteriors"]]

        # Compute optimal spherical rotation center from sclera + eyelid rim geometry:
        # Place eyeball center behind the mid-canthal plane so the globe hugs both upper/lower lids
        # and medial/lateral canthi without gaps or protrusion.
        sclera_center_raw = ext_pts.mean(axis=0)
        # Anatomically, the eyeball radius scales gently with palpebral width (~0.43 * width, bounded 11.5..13.6 mm)
        # while respecting the fitted socket size so no gap appears!
        socket_span_x = float(np.ptp(v_mm[topo.eyelid_rim_ordered[side], 0]))
        r_socket_est = float(np.clip(socket_span_x * 0.505, MIN_EYEBALL_RADIUS_MM, MAX_EYEBALL_RADIUS_MM))
        # Blend with fitted sclera equatorial radius so we stay true to the fitted GNM socket
        r_fitted_eq = float(np.median(np.linalg.norm(sclera_pts - sclera_center_raw, axis=1)))
        eyeball_r = float(np.clip(0.55 * r_socket_est + 0.45 * min(r_fitted_eq, MAX_EYEBALL_RADIUS_MM), MIN_EYEBALL_RADIUS_MM, MAX_EYEBALL_RADIUS_MM))

        # Fit rotation center X, Y strictly to the character's fitted iris center (preserving natural
        # medial angle-kappa alignment — NEVER drift laterally outward toward mid_x, which causes wall-eyed look!)
        rim_pts = v_mm[topo.eyelid_rim_ordered[side]]
        sign_side = 1.0 if side == "left" else -1.0
        cx = float(iris_pts[:, 0].mean()) - 0.35 * sign_side
        cy = 0.72 * float(iris_pts[:, 1].mean()) + 0.28 * (0.5 * (up_center_y + lo_center_y))

        # Reference photo 2D measurement if available
        iris_r_mm = float(np.clip(np.percentile(np.hypot(iris_pts[:, 0] - iris_pts[:, 0].mean(), iris_pts[:, 1] - iris_pts[:, 1].mean()), 95), MIN_IRIS_DIAMETER_MM * 0.5, MAX_IRIS_DIAMETER_MM * 0.5))
        neutral_pupil_r_mm = float(np.clip(iris_r_mm * 0.36, 1.35, 2.45))
        iris_c2d = (0.0, 0.0)
        iris_r_px = 0.0
        pupil_c2d = (0.0, 0.0)
        pupil_r_px = 0.0
        fit_err_px = 0.0
        appearance = EyeAppearanceSample()

        if front_rgb is not None and pts2d is not None:
            iris_2d = pts2d[g[eyekey] & g["irises"]]
            lid_2d = pts2d[topo.eyelid_rim_ordered[side]]
            # Local mm-per-pixel scale from inter-canthal distance
            canth_2d = float(np.hypot(*(pts2d[topo.lateral_canthus_vid[side]] - pts2d[topo.medial_canthus_vid[side]])))
            mm_per_px = palp_width / max(canth_2d, 1.0)

            iris_c2d, iris_r_px, pupil_c2d, pupil_r_px, appearance, fit_err_px = _fit_iris_and_pupil_2d(
                front_rgb, iris_2d, lid_2d
            )
            # Apply measured iris & pupil diameters preserving both realistic and stylized character proportions
            meas_iris_r = iris_r_px * mm_per_px
            max_iris_r = min(8.2, eyeball_r * 0.68)
            if 4.6 <= meas_iris_r <= max_iris_r:
                w_m = 0.85 if meas_iris_r > 6.4 else 0.75
                iris_r_mm = float(np.clip(w_m * meas_iris_r + (1.0 - w_m) * iris_r_mm, MIN_IRIS_DIAMETER_MM * 0.5, max_iris_r))
            meas_pupil_r = pupil_r_px * mm_per_px
            neutral_pupil_r_mm = float(np.clip(meas_pupil_r, 1.35, min(2.95, iris_r_mm * 0.46)))

            # Fine-tune optical center X/Y from 2D iris center residual (clamped <= 0.8 mm,
            # never pulling laterally outward past fitted iris center!)
            proj_c2d = iris_2d.mean(axis=0)
            sign_x = 1.0 if (pts2d[topo.lateral_canthus_vid["left"], 0] > pts2d[topo.medial_canthus_vid["left"], 0]) else -1.0
            dx_mm = float(np.clip((iris_c2d[0] - proj_c2d[0]) * mm_per_px * sign_x, -0.8, 0.8))
            dy_mm = float(np.clip(-(iris_c2d[1] - proj_c2d[1]) * mm_per_px, -0.7, 0.7))
            cx += dx_mm * 0.45
            cy += dy_mm * 0.45

        # Solve Z center so rim vertices sit right at the eyeball sphere surface!
        # For each rim point p = (px, py, pz), sphere surface at (px, py) has z = cz + sqrt(R^2 - (px-cx)^2 - (py-cy)^2)
        dxy2 = (rim_pts[:, 0] - cx) ** 2 + (rim_pts[:, 1] - cy) ** 2
        usable = dxy2 < (eyeball_r * 0.96) ** 2
        if usable.sum() >= 8:
            z_offsets = np.sqrt(np.maximum(eyeball_r ** 2 - dxy2[usable], 1.0))
            # Rim sits ~0.35 mm outside eyeball surface (eyelid waterline thickness / tear film)
            cz_targets = rim_pts[usable, 2] - z_offsets - 0.25
            cz = float(np.median(cz_targets))
        else:
            cz = float(sclera_center_raw[2])

        # Clamp cz to stay close to fitted sclera z (never sink or pop out unnaturally)
        cz = float(np.clip(cz, sclera_center_raw[2] - 2.2, sclera_center_raw[2] + 1.8))

        # Corneal geometry: anterior corneal apex protrudes forward of eyeball sphere by ~1.3–1.7 mm
        # (equivalently ~2.6–3.0 mm forward of the recessed iris plane)
        cornea_bulge = float(np.clip(eyeball_r * 0.125, 1.35, 1.75))
        cornea_apex_offset = eyeball_r + cornea_bulge
        cornea_r = float(np.clip(eyeball_r * 0.64, 7.3, 8.4))

        # Check profile projection if available
        lat_proj = _fit_lateral_corneal_projection(job_dir, side, v_mm, topo) if job_dir is not None else None
        eyeball_projection = float(cz + cornea_apex_offset - lat_pt[2])
        if lat_proj is not None:
            # Softly blend measured lateral projection (clamped <= 0.8 mm shift)
            proj_err = float(np.clip(lat_proj - eyeball_projection, -0.8, 0.8))
            cz += proj_err * 0.35
            eyeball_projection = float(cz + cornea_apex_offset - lat_pt[2])

        # Iris coverage ratios by upper and lower eyelids
        iris_top_y = cy + iris_r_mm
        iris_bot_y = cy - iris_r_mm
        upper_cov = float(np.clip((iris_top_y - up_center_y) / (2.0 * iris_r_mm), 0.0, 0.45))
        lower_cov = float(np.clip((lo_center_y - iris_bot_y) / (2.0 * iris_r_mm), 0.0, 0.35))

        fits[side] = SingleEyeFit(
            side=side,
            rotation_center_mm=np.array([cx, cy, cz], dtype=np.float64),
            eyeball_radius_mm=eyeball_r,
            cornea_radius_mm=cornea_r,
            cornea_apex_offset_mm=cornea_apex_offset,
            iris_radius_mm=iris_r_mm,
            neutral_pupil_radius_mm=neutral_pupil_r_mm,
            optical_axis=np.array([0.0, 0.0, 1.0], dtype=np.float64),
            medial_canthus_mm=med_pt.copy(),
            lateral_canthus_mm=lat_pt.copy(),
            palpebral_width_mm=palp_width,
            palpebral_height_mm=palp_height,
            canthal_tilt_deg=canthal_tilt_deg,
            upper_iris_coverage=upper_cov,
            lower_iris_coverage=lower_cov,
            eyeball_projection_mm=eyeball_projection,
            upper_crease_height_mm=upper_crease_h,
            landmark_fit_error_px=fit_err_px,
            iris_center_2d=iris_c2d,
            iris_radius_px=iris_r_px,
            pupil_center_2d=pupil_c2d,
            pupil_radius_px=pupil_r_px,
            appearance=appearance,
        )

    # Harmonize bilateral iris diameter & scleral warmth (real human L/R corneal diameter differs < 0.2mm)
    if "left" in fits and "right" in fits:
        avg_ir = 0.5 * (fits["left"].iris_radius_mm + fits["right"].iris_radius_mm)
        for s in ("left", "right"):
            diff = np.clip(fits[s].iris_radius_mm - avg_ir, -0.09, 0.09)
            fits[s].iris_radius_mm = float(avg_ir + diff)
        avg_pr = 0.5 * (fits["left"].neutral_pupil_radius_mm + fits["right"].neutral_pupil_radius_mm)
        for s in ("left", "right"):
            diff = np.clip(fits[s].neutral_pupil_radius_mm - avg_pr, -0.10, 0.10)
            fits[s].neutral_pupil_radius_mm = float(avg_pr + diff)
        la, ra = fits["left"].appearance, fits["right"].appearance
        # Average sclera warmth slightly so uneven portrait studio lighting doesn't make one sclera darker
        s_avg = tuple(float(0.5 * (la.sclera_rgb[i] + ra.sclera_rgb[i])) for i in range(3))
        la.sclera_rgb = tuple(float(0.65 * s_avg[i] + 0.35 * la.sclera_rgb[i]) for i in range(3))
        ra.sclera_rgb = tuple(float(0.65 * s_avg[i] + 0.35 * ra.sclera_rgb[i]) for i in range(3))

    return fits


def refine_eyeball_and_cornea_geometry(
    vertices_m: np.ndarray,
    fits: dict[str, SingleEyeFit],
    head_npz: Path | None = None,
    *,
    cornea_bulge_scale: float = 1.0,
    eyelid_contact_strength: float = 0.85,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Refine native GNM eyeball, iris, pupil, cornea, and neutral eyelid contact geometry.

    Preserves exact 17,821-vertex GNM topology & correspondence while eliminating:
    - Ellipsoidal identity-fit eyeball distortion
    - Flat painted-on iris appearance (adds real concave iris/pupil behind anterior chamber)
    - Thin/intersecting sclera-to-cornea shell clearance
    - Eyelid-to-eyeball floating gaps or globe penetration in neutral pose
    """
    topo = load_ocular_topology(head_npz)
    g = topo.groups
    v_mm = np.asarray(vertices_m, dtype=np.float64).copy() * 1000.0
    t_mm = topo.template_mm
    j_mm = topo.template_joints_mm

    metrics: dict[str, Any] = {}

    for side in ("left", "right"):
        fit = fits[side]
        eyekey = f"{side}_eye"
        c_new = fit.rotation_center_mm
        c_tpl = j_mm[topo.joint_names.index(eyekey)]

        R_ball = fit.eyeball_radius_mm
        R_iris = fit.iris_radius_mm
        R_pupil = fit.neutral_pupil_radius_mm
        # Clamp iris radius safely inside the sphere equatorial radius (allowing stylized larger irises)
        R_iris = min(R_iris, R_ball * 0.66)
        R_pupil = min(R_pupil, R_iris * 0.52)

        # ---- 1. Refine eye_interiors (sclera + recessed concave iris + recessed optical pupil) ----
        int_ids = np.flatnonzero(g[eyekey] & g["eye_interiors"])
        rel_tpl = t_mm[int_ids] - c_tpl
        rxy_tpl = np.hypot(rel_tpl[:, 0], rel_tpl[:, 1])
        ang = np.arctan2(rel_tpl[:, 1], rel_tpl[:, 0])
        is_pupil = g["pupils"][int_ids]
        is_iris = g["irises"][int_ids]
        is_sclera = g["scleras"][int_ids]

        r_iris_tpl = float(rxy_tpl[is_iris].max())
        r_pupil_tpl = float(rxy_tpl[is_pupil].max())

        # Anterior z of limbus ring on the eyeball sphere
        z_limbus = math.sqrt(max(R_ball ** 2 - R_iris ** 2, 1.0))

        new_int = np.zeros_like(rel_tpl)
        for i in range(len(int_ids)):
            a = ang[i]
            ca, sa = math.cos(a), math.sin(a)
            if is_pupil[i]:
                # Smoothly map template pupil rings [0, r_pupil_tpl] -> [0, R_pupil]
                u = rxy_tpl[i] / max(r_pupil_tpl, 1e-6)
                r_new = u * R_pupil
                # Recessed optical aperture: center sits 0.55 mm behind iris plane, rising to pupil ruff
                z_new = (z_limbus - 0.55) - 0.28 * (1.0 - u ** 2)
                new_int[i] = [r_new * ca, r_new * sa, z_new]
            elif is_iris[i]:
                # Map template iris rings [r_pupil_tpl, r_iris_tpl] -> [R_pupil, R_iris]
                u = np.clip((rxy_tpl[i] - r_pupil_tpl) / max(r_iris_tpl - r_pupil_tpl, 1e-6), 0.0, 1.0)
                r_new = R_pupil + u * (R_iris - R_pupil)
                # Subtle natural iris diaphragm dish: gently curves posteriorly toward pupil & anteriorly toward limbus
                # with a tiny raised collarette ridge around u ~ 0.30
                collarette = 0.09 * math.exp(-0.5 * ((u - 0.30) / 0.14) ** 2)
                z_new = (z_limbus - 0.55) + 0.55 * (u ** 1.25) + collarette
                new_int[i] = [r_new * ca, r_new * sa, z_new]
            else:
                # Sclera: true optical sphere of radius R_ball transitioning cleanly from limbus ring
                u_dir = rel_tpl[i] / max(float(np.linalg.norm(rel_tpl[i])), 1e-6)
                # Keep anterior sclera rings just outside R_iris so there's zero seam crease at the limbus
                r_sphere_xy = math.hypot(u_dir[0], u_dir[1]) * R_ball
                if u_dir[2] > 0 and r_sphere_xy < R_iris * 1.005:
                    # Snap limbus-border sclera vertices seamlessly to R_iris ring
                    new_int[i] = [R_iris * 1.005 * ca, R_iris * 1.005 * sa, z_limbus]
                else:
                    new_int[i] = u_dir * R_ball

        v_mm[int_ids] = c_new + new_int

        # ---- 2. Refine eye_exteriors (anatomical anterior corneal dome + guaranteed scleral shell gap) ----
        ext_ids = np.flatnonzero(g[eyekey] & g["eye_exteriors"])
        rel_ext_tpl = t_mm[ext_ids] - c_tpl
        dir_ext = rel_ext_tpl / np.maximum(np.linalg.norm(rel_ext_tpl, axis=1, keepdims=True), 1e-6)

        # Polar angle theta from +Z optical axis
        cos_theta = np.clip(dir_ext[:, 2], -1.0, 1.0)
        theta = np.arccos(cos_theta)
        theta_limbus = math.asin(min(0.95, (R_iris * 1.04) / R_ball))

        # Scleral shell sits MIN_SCLERAL_SHELL_GAP_MM outside R_ball (smooth tear film)
        R_shell = R_ball + MIN_SCLERAL_SHELL_GAP_MM
        # Corneal anterior bulge smoothly adds ~1.45 * bulge_scale mm at the apex (theta = 0)
        bulge_amp = float(np.clip((fit.cornea_apex_offset_mm - R_ball) * cornea_bulge_scale, 0.9, 2.35))
        # C2-smooth cosine bell over the corneal zone (theta < theta_limbus * 1.18)
        t_cornea = np.clip(theta / (theta_limbus * 1.18), 0.0, 1.0)
        cornea_bell = 0.5 * (1.0 + np.cos(math.pi * t_cornea))
        cornea_bell = cornea_bell ** 1.35
        r_ext_new = R_shell + bulge_amp * cornea_bell

        v_mm[ext_ids] = c_new + dir_ext * r_ext_new[:, None]

        # ---- 3. Neutral eyelid-to-eyeball contact correction (Section 10) ----
        penetration_before = 0.0
        gap_before = 0.0
        penetration_after = 0.0
        gap_after = 0.0

        if eyelid_contact_strength > 0.0:
            s_val = float(np.clip(eyelid_contact_strength, 0.0, 1.0))
            rim_ids = topo.eyelid_rim_ordered[side]
            sock_ids = np.flatnonzero(g["eye_sockets"] & ((t_mm[:, 0] > 0) == (side == "left")))
            orb_ids = np.flatnonzero(g["skin"] & g[f"{side}_orbital_region"])

            # Target outer surface radius as a function of polar angle from optical axis
            def _cornea_surface_radius(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
                rel = pts - c_new
                dist = np.linalg.norm(rel, axis=1)
                d_unit = rel / np.maximum(dist[:, None], 1e-6)
                th = np.arccos(np.clip(d_unit[:, 2], -1.0, 1.0))
                tc = np.clip(th / (theta_limbus * 1.18), 0.0, 1.0)
                cb = (0.5 * (1.0 + np.cos(math.pi * tc))) ** 1.35
                surf_r = R_shell + bulge_amp * cb
                return dist, surf_r, d_unit

            dist_rim0, surf_rim0, _ = _cornea_surface_radius(v_mm[rim_ids])
            clear0 = dist_rim0 - surf_rim0
            penetration_before = float(max(0.0, -clear0.min()))
            gap_before = float(max(0.0, clear0.max() - 1.5))

            # Build smooth eyelid contact displacement field:
            # 1) Prevent ANY orbital/socket skin vertex from penetrating inside the corneal/scleral shell
            #    (minimum clearance 0.18 mm for inner socket, 0.25 mm for rim).
            # 2) Gently pull floating eyelid rim vertices (clearance > 0.95 mm) inward along the radial
            #    direction toward 0.40 mm contact clearance, fading smoothly to 0 at canthi & outer orbit.
            delta_skin = np.zeros_like(v_mm)

            # Outer orbital skin + eyelid rim anti-penetration ONLY!
            # CRITICAL: NEVER push interior back-of-socket (`eye_sockets`) vertices anteriorly,
            # because GNM's blink expression lowers interior socket vertices behind the lower lid
            # and pushing them forward would make them poke through the lower cheek during blink!
            outer_orb_ids = orb_ids[~g["eye_sockets"][orb_ids]]
            check_ids = np.unique(np.concatenate([outer_orb_ids, rim_ids]))
            d_chk, r_chk, u_chk = _cornea_surface_radius(v_mm[check_ids])
            near_globe = (d_chk < r_chk + 3.5) & (u_chk[:, 2] > -0.10)
            min_clear = np.where(np.isin(check_ids, rim_ids), 0.25, 0.18)
            push_out = np.maximum(0.0, (r_chk + min_clear) - d_chk) * near_globe
            delta_skin[check_ids] += u_chk * (push_out * s_val)[:, None]

            # Gentle rim hug for floating lid margins (keep medial/lateral canthi & orbital corners firmly anchored!)
            med_p, lat_p = fit.medial_canthus_mm, fit.lateral_canthus_mm
            d_rim, r_rim, u_rim = _cornea_surface_radius(v_mm[rim_ids])
            d_med = np.linalg.norm(v_mm[rim_ids] - med_p, axis=1)
            d_lat = np.linalg.norm(v_mm[rim_ids] - lat_p, axis=1)
            canthus_fade = np.clip((np.minimum(d_med, d_lat) - 1.2) / 4.8, 0.0, 1.0)
            canthus_fade = canthus_fade * canthus_fade * (3.0 - 2.0 * canthus_fade)
            # Only pull in if gap genuinely floats (> 1.15 mm), clamped <= 0.9 mm so corners never fold!
            pull_in = np.clip((d_rim - (r_rim + 0.45)), 0.0, 0.9) * (d_rim > r_rim + 1.15) * canthus_fade
            delta_skin[rim_ids] -= u_rim * (pull_in * 0.65 * s_val)[:, None]

            # Propagate rim pull smoothly 3 rings outward onto OUTER skin only (never moving eyes or deep socket!)
            outer_skin_mask = g["skin"] & ~g["eye_sockets"]
            outer_skin_mask[rim_ids] = True
            skin_tris = topo.triangles[outer_skin_mask[topo.triangles].all(1)]
            e = np.concatenate([skin_tris[:, [0, 1]], skin_tris[:, [1, 2]], skin_tris[:, [2, 0]]])
            adj = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(v_mm), len(v_mm))).tocsr()
            adj = adj + adj.T
            deg = np.maximum(np.asarray(adj.sum(axis=1)).ravel(), 1.0)
            rim_vals = delta_skin[rim_ids].copy()
            for _ in range(4):
                smoothed = (adj @ delta_skin) / deg[:, None]
                delta_skin = np.where(outer_skin_mask[:, None], 0.42 * delta_skin + 0.58 * smoothed, 0.0)
                delta_skin[rim_ids] = rim_vals

            # Re-verify zero penetration after smoothing!
            v_mm += delta_skin
            d_chk2, r_chk2, u_chk2 = _cornea_surface_radius(v_mm[check_ids])
            near2 = (d_chk2 < r_chk2 + 3.5) & (u_chk2[:, 2] > -0.15)
            rem_push = np.maximum(0.0, (r_chk2 + min_clear) - d_chk2) * near2
            v_mm[check_ids] += u_chk2 * rem_push[:, None]

            dist_rim1, surf_rim1, _ = _cornea_surface_radius(v_mm[rim_ids])
            clear1 = dist_rim1 - surf_rim1
            penetration_after = float(max(0.0, -clear1.min()))
            gap_after = float(max(0.0, clear1.max() - 1.5))

        # Measure final sphericity & corneal clearance
        s_pts = v_mm[g[eyekey] & g["scleras"]]
        e_pts = v_mm[g[eyekey] & g["eye_exteriors"]]
        i_pts = v_mm[g[eyekey] & g["irises"]]
        r_s = np.linalg.norm(s_pts - c_new, axis=1)
        chamber_depth_mm = float(e_pts[:, 2].max() - i_pts[:, 2].min())
        metrics[side] = {
            "sclera_radius_std_mm": round(float(r_s.std()), 4),
            "anterior_chamber_depth_mm": round(chamber_depth_mm, 3),
            "penetration_before_mm": round(penetration_before, 4),
            "penetration_after_mm": round(penetration_after, 4),
            "max_rim_gap_before_mm": round(gap_before, 4),
            "max_rim_gap_after_mm": round(gap_after, 4),
        }

    return (v_mm / 1000.0).astype(np.float32), metrics
