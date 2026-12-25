"""Expression-driven multi-resolution facial wrinkle synthesis and calibration.

Implements the 10 anatomical wrinkle regions (14 independent L/R channels)
for GNM v4 fitted Studio heads:
  - Per-triangle surface deformation gradient F and SVD (c, s, v_comp, crest_dir)
  - 2-angle nematic crest direction regularization across mesh 1-rings
  - Calibration of (c_start, c_full, c_ref) against canonical ARKit poses
  - Irregular curved trough-and-shoulder streamline synthesis (non-sinusoidal,
    asymmetric L/R) separated into low-freq corrective shape keys, medium-freq
    (lambda >= 1.5 mm) 16-bit UV displacement maps, and high-freq 16-bit tangent
    normal maps (neutral, compression, stretch) + roughness/cavity + packed RGBA
    masks with UV-island border dilation
  - Two-stage Blender 4.3.2 Simple-Expression driver definitions and causal
    asymmetric temporal smoothing (WrinkleTemporalFilter)
"""
from __future__ import annotations

from dataclasses import dataclass
import io
import json
import math
import struct
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter

if __package__:
    from .runtime import HEAD
else:
    from runtime import HEAD


TAU_ATTACK_DEFAULT = 0.045
TAU_RELEASE_DEFAULT = 0.085


@dataclass(frozen=True)
class WrinkleRegionSpec:
    """Anatomical and biomechanical specification for one wrinkle region."""

    region_id: str
    index: int
    bilateral: bool
    channels: tuple[str, ...]
    vertex_groups: tuple[str, ...]
    disp_min_m: float
    disp_max_m: float
    disp_amp_m: float
    low_freq_amp_m: float
    default_c_start: float
    default_c_full: float
    crest_prior_mode: str
    trough_sigma_mm: float
    crease_spacing_mm: float
    shoulder_ratio: float
    roughness_base: float
    roughness_comp_delta: float
    cavity_strength: float
    arkit_inputs_mid: tuple[str, ...] = ()
    arkit_inputs_side: tuple[str, ...] = ()


WRINKLE_REGIONS: tuple[WrinkleRegionSpec, ...] = (
    WrinkleRegionSpec(
        region_id="01_forehead",
        index=1,
        bilateral=False,
        channels=("01_forehead",),
        vertex_groups=("forehead_region",),
        disp_min_m=0.00010,
        disp_max_m=0.00028,
        disp_amp_m=0.00024,
        low_freq_amp_m=0.00072,
        default_c_start=0.015,
        default_c_full=0.095,
        crest_prior_mode="forehead_arch",
        trough_sigma_mm=1.65,
        crease_spacing_mm=7.2,
        shoulder_ratio=0.48,
        roughness_base=0.43,
        roughness_comp_delta=0.75,
        cavity_strength=0.62,
        arkit_inputs_mid=("browInnerUp", "browOuterUpLeft", "browOuterUpRight", "browDownLeft", "browDownRight"),
    ),
    WrinkleRegionSpec(
        region_id="02_glabella",
        index=2,
        bilateral=False,
        channels=("02_glabella",),
        vertex_groups=("middle_brow_region", "left_brow_region", "right_brow_region"),
        disp_min_m=0.00014,
        disp_max_m=0.00035,
        disp_amp_m=0.00032,
        low_freq_amp_m=0.00072,
        default_c_start=0.012,
        default_c_full=0.065,
        crest_prior_mode="glabella_vertical",
        trough_sigma_mm=1.78,
        crease_spacing_mm=6.4,
        shoulder_ratio=0.52,
        roughness_base=0.45,
        roughness_comp_delta=0.82,
        cavity_strength=0.72,
        arkit_inputs_mid=("browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight"),
    ),
    WrinkleRegionSpec(
        region_id="03_nasal_bridge",
        index=3,
        bilateral=False,
        channels=("03_nasal_bridge",),
        vertex_groups=("nose_region", "middle_brow_region"),
        disp_min_m=0.00008,
        disp_max_m=0.00020,
        disp_amp_m=0.00019,
        low_freq_amp_m=0.00048,
        default_c_start=0.012,
        default_c_full=0.070,
        crest_prior_mode="nasal_horizontal",
        trough_sigma_mm=0.90,
        crease_spacing_mm=4.6,
        shoulder_ratio=0.42,
        roughness_base=0.43,
        roughness_comp_delta=0.85,
        cavity_strength=0.88,
        arkit_inputs_mid=("noseSneerLeft", "noseSneerRight", "browDownLeft", "browDownRight", "eyeSquintLeft", "eyeSquintRight", "browInnerUp"),
    ),
    WrinkleRegionSpec(
        region_id="04_crows_feet",
        index=4,
        bilateral=True,
        channels=("04_crows_feet_L", "04_crows_feet_R"),
        vertex_groups=("{side}_orbital_region", "{side}_temple_region"),
        disp_min_m=0.00004,
        disp_max_m=0.00018,
        disp_amp_m=0.00007,
        low_freq_amp_m=0.00024,
        default_c_start=0.014,
        default_c_full=0.080,
        crest_prior_mode="crows_radial",
        trough_sigma_mm=1.65,
        crease_spacing_mm=6.2,
        shoulder_ratio=0.48,
        roughness_base=0.52,
        roughness_comp_delta=0.45,
        cavity_strength=0.20,
        arkit_inputs_mid=("jawOpen",),
        arkit_inputs_side=("eyeSquint", "cheekSquint", "mouthSmile", "browOuterUp"),
    ),
    WrinkleRegionSpec(
        region_id="05_lower_eyelid",
        index=5,
        bilateral=True,
        channels=("05_lower_eyelid_L", "05_lower_eyelid_R"),
        vertex_groups=("{side}_orbital_region", "{side}_infraorbital_region"),
        disp_min_m=0.00003,
        disp_max_m=0.00010,
        disp_amp_m=0.00009,
        low_freq_amp_m=0.00035,
        default_c_start=0.012,
        default_c_full=0.072,
        crest_prior_mode="eyelid_concentric",
        trough_sigma_mm=0.82,
        crease_spacing_mm=3.8,
        shoulder_ratio=0.38,
        roughness_base=0.53,
        roughness_comp_delta=0.75,
        cavity_strength=0.55,
        arkit_inputs_mid=("jawOpen",),
        arkit_inputs_side=("eyeSquint", "cheekSquint", "mouthSmile", "eyeBlink"),
    ),
    WrinkleRegionSpec(
        region_id="06_bunny_lines",
        index=6,
        bilateral=True,
        channels=("06_bunny_lines_L", "06_bunny_lines_R"),
        vertex_groups=("nose_region",),
        disp_min_m=0.00005,
        disp_max_m=0.00015,
        disp_amp_m=0.00015,
        low_freq_amp_m=0.00082,
        default_c_start=0.012,
        default_c_full=0.072,
        crest_prior_mode="bunny_oblique",
        trough_sigma_mm=1.70,
        crease_spacing_mm=5.2,
        shoulder_ratio=0.58,
        roughness_base=0.44,
        roughness_comp_delta=0.92,
        cavity_strength=0.92,
        arkit_inputs_mid=("mouthPucker", "jawOpen"),
        arkit_inputs_side=("noseSneer", "cheekSquint", "mouthUpperUp", "mouthSmile"),
    ),
    WrinkleRegionSpec(
        region_id="07_nasolabial",
        index=7,
        bilateral=True,
        channels=("07_nasolabial_L", "07_nasolabial_R"),
        vertex_groups=("{side}_infraorbital_region", "{side}_cheek_region", "upper_lip_region"),
        disp_min_m=0.00015,
        disp_max_m=0.00038,
        disp_amp_m=0.00015,
        low_freq_amp_m=0.00018,
        default_c_start=0.015,
        default_c_full=0.090,
        crest_prior_mode="nasolabial_arc",
        trough_sigma_mm=3.20,
        crease_spacing_mm=13.0,
        shoulder_ratio=0.78,
        roughness_base=0.48,
        roughness_comp_delta=0.25,
        cavity_strength=0.06,
        arkit_inputs_mid=("mouthPucker", "jawOpen"),
        arkit_inputs_side=("mouthSmile", "cheekSquint", "noseSneer", "mouthUpperUp"),
    ),
    WrinkleRegionSpec(
        region_id="08_perioral",
        index=8,
        bilateral=False,
        channels=("08_perioral",),
        vertex_groups=("upper_lip_region", "lower_lip_region"),
        disp_min_m=0.00004,
        disp_max_m=0.00012,
        disp_amp_m=0.00010,
        low_freq_amp_m=0.00045,
        default_c_start=0.014,
        default_c_full=0.085,
        crest_prior_mode="perioral_radial",
        trough_sigma_mm=0.72,
        crease_spacing_mm=3.5,
        shoulder_ratio=0.36,
        roughness_base=0.49,
        roughness_comp_delta=0.80,
        cavity_strength=0.72,
        arkit_inputs_mid=(
            "mouthPucker", "mouthFunnel", "mouthPressLeft", "mouthPressRight",
            "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight",
        ),
    ),
    WrinkleRegionSpec(
        region_id="09_chin_dimpling",
        index=9,
        bilateral=False,
        channels=("09_chin_dimpling",),
        vertex_groups=("chin_region",),
        disp_min_m=0.00003,
        disp_max_m=0.00011,
        disp_amp_m=0.00011,
        low_freq_amp_m=0.00055,
        default_c_start=0.012,
        default_c_full=0.072,
        crest_prior_mode="chin_dimple",
        trough_sigma_mm=0.80,
        crease_spacing_mm=3.6,
        shoulder_ratio=0.42,
        roughness_base=0.53,
        roughness_comp_delta=0.88,
        cavity_strength=0.88,
        arkit_inputs_mid=(
            "mouthShrugLower", "mouthPressLeft", "mouthPressRight", "mouthClose",
            "mouthPucker", "jawOpen", "mouthLowerDownLeft", "mouthLowerDownRight",
        ),
    ),
    WrinkleRegionSpec(
        region_id="10_labiomental",
        index=10,
        bilateral=False,
        channels=("10_labiomental",),
        vertex_groups=("lower_lip_region", "chin_region"),
        disp_min_m=0.00005,
        disp_max_m=0.00016,
        disp_amp_m=0.00016,
        low_freq_amp_m=0.00060,
        default_c_start=0.012,
        default_c_full=0.075,
        crest_prior_mode="labiomental_arc",
        trough_sigma_mm=1.05,
        crease_spacing_mm=5.5,
        shoulder_ratio=0.44,
        roughness_base=0.50,
        roughness_comp_delta=0.88,
        cavity_strength=0.88,
        arkit_inputs_mid=(
            "mouthPressLeft", "mouthPressRight", "mouthShrugLower",
            "mouthClose", "mouthFrownLeft", "mouthFrownRight", "jawOpen",
        ),
    ),
)

WRINKLE_CHANNELS: tuple[str, ...] = tuple(
    ch for spec in WRINKLE_REGIONS for ch in spec.channels
)

REGION_BY_CHANNEL: dict[str, WrinkleRegionSpec] = {
    ch: spec for spec in WRINKLE_REGIONS for ch in spec.channels
}

MASK_PACK_LAYOUT: tuple[tuple[str, str, str, str], ...] = (
    ("01_forehead", "02_glabella", "03_nasal_bridge", "04_crows_feet_L"),
    ("04_crows_feet_R", "05_lower_eyelid_L", "05_lower_eyelid_R", "06_bunny_lines_L"),
    ("06_bunny_lines_R", "07_nasolabial_L", "07_nasolabial_R", "08_perioral"),
    ("09_chin_dimpling", "10_labiomental", "sheen_mask", "sss_thin_mask"),
)


@dataclass
class RegionBakeResult:
    """Synthesized multi-resolution wrinkle fields for a single channel."""

    channel: str
    region_id: str
    c_start: float
    c_full: float
    c_ref: float
    c_tri: np.ndarray
    t_crest_tri: np.ndarray
    mask_uv: np.ndarray
    disp_uv: np.ndarray
    hf_comp_height_uv: np.ndarray
    hf_stretch_height_uv: np.ndarray
    cavity_uv: np.ndarray
    roughness_delta_uv: np.ndarray
    low_freq_delta_prim: np.ndarray
    low_freq_delta_native: np.ndarray
    uv_bbox: tuple[int, int, int, int]
    crease_count: int


# ---------------------------------------------------------------------------
# Basic smooth math & noise utilities
# ---------------------------------------------------------------------------

def _smoothstep(edge0: np.ndarray | float, edge1: np.ndarray | float, x: np.ndarray | float) -> np.ndarray:
    denom = np.where(np.abs(np.asarray(edge1) - np.asarray(edge0)) < 1e-12, 1.0, np.asarray(edge1) - np.asarray(edge0))
    t = np.clip((np.asarray(x, dtype=np.float64) - edge0) / denom, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(norm, eps)


def _hash_noise_3d(pts: np.ndarray, seed: int) -> np.ndarray:
    """Smooth trilinear value noise in [-1, 1] over 3D coordinates."""
    p = np.asarray(pts, dtype=np.float64)
    i0 = np.floor(p).astype(np.int64)
    f = p - i0
    u = f * f * (3.0 - 2.0 * f)

    def _h(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray) -> np.ndarray:
        n = (ix * 73856093) ^ (iy * 19349663) ^ (iz * 83492791) ^ (seed * 2654435761)
        n = (n ^ (n >> 13)) * 1274126177
        n = n ^ (n >> 16)
        return ((n & 0xFFFF) / 32767.5) - 1.0

    x0, y0, z0 = i0[..., 0], i0[..., 1], i0[..., 2]
    x1, y1, z1 = x0 + 1, y0 + 1, z0 + 1
    ux, uy, uz = u[..., 0], u[..., 1], u[..., 2]

    c000 = _h(x0, y0, z0)
    c100 = _h(x1, y0, z0)
    c010 = _h(x0, y1, z0)
    c110 = _h(x1, y1, z0)
    c001 = _h(x0, y0, z1)
    c101 = _h(x1, y0, z1)
    c011 = _h(x0, y1, z1)
    c111 = _h(x1, y1, z1)

    c00 = c000 * (1.0 - ux) + c100 * ux
    c10 = c010 * (1.0 - ux) + c110 * ux
    c01 = c001 * (1.0 - ux) + c101 * ux
    c11 = c011 * (1.0 - ux) + c111 * ux
    c0 = c00 * (1.0 - uy) + c10 * uy
    c1 = c01 * (1.0 - uy) + c11 * uy
    return c0 * (1.0 - uz) + c1 * uz


def _fbm_3d(pts: np.ndarray, seed: int, octaves: int = 3) -> np.ndarray:
    """Multi-octave 3D fractional Brownian motion in [-1, 1]."""
    val = np.zeros(pts.shape[:-1], dtype=np.float64)
    amp = 0.55
    freq = 1.0
    norm = 0.0
    for o in range(octaves):
        val += amp * _hash_noise_3d(pts * freq + o * 17.31, seed + o * 97)
        norm += amp
        amp *= 0.5
        freq *= 2.07
    return val / max(norm, 1e-12)


# ---------------------------------------------------------------------------
# 1. Surface Deformation Gradient F & SVD
# ---------------------------------------------------------------------------

def compute_triangle_deformation(
    v_rest: np.ndarray,
    v_def: np.ndarray,
    tris: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-triangle 2x2 surface deformation gradient F and its SVD.

    Args:
        v_rest: (N, 3) neutral rest vertex positions in meters.
        v_def: (N, 3) deformed vertex positions in meters.
        tris: (T, 3) triangle vertex index array.

    Returns:
        c: (T,) tangential compression = max(0.0, 1.0 - lambda_min).
        s: (T,) tangential stretch = max(0.0, lambda_max - 1.0).
        v_comp: (T, 3) dominant compression unit vector in neutral tangent plane.
        crest_dir_3d: (T, 3) crest unit tangent = normalize(n_tri x v_comp).
    """
    v0 = np.asarray(v_rest, dtype=np.float64)
    v1 = np.asarray(v_def, dtype=np.float64)
    t = np.asarray(tris, dtype=np.int64)

    p0, p1, p2 = v0[t[:, 0]], v0[t[:, 1]], v0[t[:, 2]]
    q0, q1, q2 = v1[t[:, 0]], v1[t[:, 1]], v1[t[:, 2]]

    d1 = p1 - p0
    d2 = p2 - p0
    n_raw = np.cross(d1, d2)
    n_len = np.linalg.norm(n_raw, axis=1, keepdims=True)
    n_tri = n_raw / np.maximum(n_len, 1e-14)

    d1_len = np.linalg.norm(d1, axis=1, keepdims=True)
    e1 = d1 / np.maximum(d1_len, 1e-14)
    e2 = _normalize(np.cross(n_tri, e1))

    dm = np.empty((len(t), 2, 2), dtype=np.float64)
    dm[:, 0, 0] = np.einsum("ij,ij->i", d1, e1)
    dm[:, 0, 1] = np.einsum("ij,ij->i", d2, e1)
    dm[:, 1, 0] = np.einsum("ij,ij->i", d1, e2)
    dm[:, 1, 1] = np.einsum("ij,ij->i", d2, e2)

    dp1 = q1 - q0
    dp2 = q2 - q0
    np_raw = np.cross(dp1, dp2)
    np_len = np.linalg.norm(np_raw, axis=1, keepdims=True)
    np_tri = np_raw / np.maximum(np_len, 1e-14)

    dp1_len = np.linalg.norm(dp1, axis=1, keepdims=True)
    ep1 = dp1 / np.maximum(dp1_len, 1e-14)
    ep2 = _normalize(np.cross(np_tri, ep1))

    ds = np.empty((len(t), 2, 2), dtype=np.float64)
    ds[:, 0, 0] = np.einsum("ij,ij->i", dp1, ep1)
    ds[:, 0, 1] = np.einsum("ij,ij->i", dp2, ep1)
    ds[:, 1, 0] = np.einsum("ij,ij->i", dp1, ep2)
    ds[:, 1, 1] = np.einsum("ij,ij->i", dp2, ep2)

    det_dm = dm[:, 0, 0] * dm[:, 1, 1] - dm[:, 0, 1] * dm[:, 1, 0]
    det_ds = ds[:, 0, 0] * ds[:, 1, 1] - ds[:, 0, 1] * ds[:, 1, 0]
    valid = (np.abs(det_dm) > 1e-14) & (np.abs(det_ds) > 1e-14) & (n_len[:, 0] > 1e-14)

    F = np.broadcast_to(np.eye(2, dtype=np.float64), (len(t), 2, 2)).copy()
    if np.any(valid):
        inv_det = 1.0 / det_dm[valid]
        dm_inv = np.empty((np.count_nonzero(valid), 2, 2), dtype=np.float64)
        dm_inv[:, 0, 0] = dm[valid, 1, 1] * inv_det
        dm_inv[:, 0, 1] = -dm[valid, 0, 1] * inv_det
        dm_inv[:, 1, 0] = -dm[valid, 1, 0] * inv_det
        dm_inv[:, 1, 1] = dm[valid, 0, 0] * inv_det
        F[valid] = np.einsum("tij,tjk->tik", ds[valid], dm_inv)

    _, sig, vt = np.linalg.svd(F)
    lambda_max = sig[:, 0]
    lambda_min = sig[:, 1]

    c = np.where(valid, np.maximum(0.0, 1.0 - lambda_min), 0.0)
    s = np.where(valid, np.maximum(0.0, lambda_max - 1.0), 0.0)

    v_comp_2d = vt[:, 1, :]
    v_comp = _normalize(v_comp_2d[:, 0:1] * e1 + v_comp_2d[:, 1:2] * e2)
    crest_dir_3d = _normalize(np.cross(n_tri, v_comp))
    return c.astype(np.float64), s.astype(np.float64), v_comp.astype(np.float64), crest_dir_3d.astype(np.float64)


# ---------------------------------------------------------------------------
# 2. Nematic (cos 2theta, sin 2theta) Crest Direction Regularization
# ---------------------------------------------------------------------------

def _rodrigues_align_normals(n_src: np.ndarray, n_dst: np.ndarray) -> np.ndarray:
    """Return (K, 3, 3) minimal-twist rotation matrices mapping unit n_src -> n_dst."""
    k = np.cross(n_src, n_dst)
    c = np.einsum("ij,ij->i", n_src, n_dst)
    R = np.broadcast_to(np.eye(3, dtype=np.float64), (len(n_src), 3, 3)).copy()

    K = np.zeros((len(n_src), 3, 3), dtype=np.float64)
    K[:, 0, 1] = -k[:, 2]
    K[:, 0, 2] = k[:, 1]
    K[:, 1, 0] = k[:, 2]
    K[:, 1, 2] = -k[:, 0]
    K[:, 2, 0] = -k[:, 1]
    K[:, 2, 1] = k[:, 0]

    non_anti = c > -0.99999
    if np.any(non_anti):
        denom = np.maximum(1.0 + c[non_anti], 1e-12)[:, None, None]
        Kn = K[non_anti]
        R[non_anti] = np.eye(3) + Kn + (Kn @ Kn) / denom

    anti = ~non_anti
    if np.any(anti):
        ref = np.where(np.abs(n_src[anti, 0:1]) < 0.8, np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]]))
        ax = _normalize(np.cross(n_src[anti], ref))
        R[anti] = 2.0 * np.einsum("ij,ik->ijk", ax, ax) - np.eye(3)
    return R


def regularize_crest_field(
    tris: np.ndarray,
    v_rest: np.ndarray,
    crest_dir_3d: np.ndarray,
    tri_weights: np.ndarray,
    n_iters: int = 25,
) -> np.ndarray:
    """Smooth undirected crest tangents via 2-angle nematic parallel-transport diffusion.

    Uses (cos 2theta, sin 2theta) in per-triangle orthonormal tangent frames so
    180-degree sign flips never cancel, diffusing across shared-edge 1-ring neighbors.
    """
    t = np.asarray(tris, dtype=np.int64)
    v = np.asarray(v_rest, dtype=np.float64)
    w_in = np.maximum(0.0, np.asarray(tri_weights, dtype=np.float64))
    T = len(t)
    if T == 0:
        return np.zeros((0, 3), dtype=np.float64)

    p0, p1, p2 = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    d1 = p1 - p0
    d2 = p2 - p0
    n_raw = np.cross(d1, d2)
    area = 0.5 * np.linalg.norm(n_raw, axis=1)
    n_tri = n_raw / np.maximum(2.0 * area[:, None], 1e-14)

    u_basis = _normalize(d1)
    v_basis = _normalize(np.cross(n_tri, u_basis))

    c_proj = crest_dir_3d - np.einsum("ij,ij->i", crest_dir_3d, n_tri)[:, None] * n_tri
    c_norm = np.linalg.norm(c_proj, axis=1)
    valid_dir = c_norm > 1e-10
    c_unit = np.where(valid_dir[:, None], c_proj / np.maximum(c_norm[:, None], 1e-14), u_basis)

    cu = np.einsum("ij,ij->i", c_unit, u_basis)
    cv = np.einsum("ij,ij->i", c_unit, v_basis)
    z_init = np.column_stack((cu * cu - cv * cv, 2.0 * cu * cv))

    e0 = np.sort(t[:, [0, 1]], axis=1)
    e1 = np.sort(t[:, [1, 2]], axis=1)
    e2 = np.sort(t[:, [2, 0]], axis=1)
    edges = np.vstack((e0, e1, e2))
    tri_ids = np.tile(np.arange(T, dtype=np.int64), 3)

    order = np.lexsort((edges[:, 1], edges[:, 0]))
    edges_s = edges[order]
    tris_s = tri_ids[order]
    same = (edges_s[:-1, 0] == edges_s[1:, 0]) & (edges_s[:-1, 1] == edges_s[1:, 1])
    pair_a = tris_s[:-1][same]
    pair_b = tris_s[1:][same]

    if len(pair_a) == 0 or n_iters <= 0:
        return c_unit

    dst = np.concatenate((pair_a, pair_b))
    src = np.concatenate((pair_b, pair_a))

    R_align = _rodrigues_align_normals(n_tri[src], n_tri[dst])
    u_src_in_dst = np.einsum("eab,eb->ea", R_align, u_basis[src])
    cos_phi = np.einsum("ea,ea->e", u_basis[dst], u_src_in_dst)
    sin_phi = np.einsum("ea,ea->e", v_basis[dst], u_src_in_dst)
    cos_2phi = cos_phi * cos_phi - sin_phi * sin_phi
    sin_2phi = 2.0 * cos_phi * sin_phi

    geom_w = np.maximum(area[src], 1e-12)
    w_scale = float(np.max(w_in)) if np.any(w_in > 0) else 1.0
    w_norm = w_in / max(w_scale, 1e-12)
    z_anchor = z_init * w_norm[:, None]
    z = z_anchor.copy()

    edge_w = geom_w * (0.05 + 0.95 * w_norm[src])
    w_sum_dst = np.zeros(T, dtype=np.float64)
    np.add.at(w_sum_dst, dst, edge_w)
    inv_w_sum = 1.0 / np.maximum(w_sum_dst, 1e-14)
    alpha_anchor = 0.14 * w_norm[:, None]

    for _ in range(n_iters):
        zx = z[src, 0]
        zy = z[src, 1]
        rot_zx = cos_2phi * zx - sin_2phi * zy
        rot_zy = sin_2phi * zx + cos_2phi * zy

        acc = np.zeros((T, 2), dtype=np.float64)
        np.add.at(acc[:, 0], dst, edge_w * rot_zx)
        np.add.at(acc[:, 1], dst, edge_w * rot_zy)
        z_nbr = acc * inv_w_sum[:, None]

        z = alpha_anchor * z_anchor + (1.0 - alpha_anchor) * z_nbr

    z_mag = np.linalg.norm(z, axis=1)
    theta = 0.5 * np.arctan2(z[:, 1], z[:, 0])
    t_out = np.cos(theta)[:, None] * u_basis + np.sin(theta)[:, None] * v_basis
    t_out = _normalize(t_out)
    return np.where((z_mag > 1e-12)[:, None], t_out, c_unit)


# ---------------------------------------------------------------------------
# 3. Anatomical Region Masks (14 channels + sheen + sss_thin)
# ---------------------------------------------------------------------------

def _side_sign(side: str) -> float:
    return 1.0 if side == "L" else -1.0


def _canonical_pose_for_channel(spec: WrinkleRegionSpec, channel: str) -> tuple[dict[str, float], dict[str, float]]:
    """Return (canonical_compression_pose, canonical_stretch_pose) ARKit weights."""
    rid = spec.region_id
    side = "Left" if channel.endswith("_L") else ("Right" if channel.endswith("_R") else "")

    if rid == "01_forehead":
        return (
            {"browInnerUp": 1.0, "browOuterUpLeft": 1.0, "browOuterUpRight": 1.0},
            {"browDownLeft": 1.0, "browDownRight": 1.0},
        )
    if rid == "02_glabella":
        return (
            {"browDownLeft": 1.0, "browDownRight": 1.0},
            {"browInnerUp": 1.0},
        )
    if rid == "03_nasal_bridge":
        return (
            {"noseSneerLeft": 1.0, "noseSneerRight": 1.0, "browDownLeft": 0.7, "browDownRight": 0.7},
            {"browInnerUp": 1.0},
        )
    if rid == "04_crows_feet":
        return (
            {f"eyeSquint{side}": 1.0, f"cheekSquint{side}": 0.7},
            {f"browOuterUp{side}": 1.0, "jawOpen": 0.5},
        )
    if rid == "05_lower_eyelid":
        return (
            {f"eyeSquint{side}": 1.0, f"cheekSquint{side}": 0.6},
            {"jawOpen": 1.0},
        )
    if rid == "06_bunny_lines":
        return (
            {f"noseSneer{side}": 1.0},
            {"mouthPucker": 1.0, "jawOpen": 0.5},
        )
    if rid == "07_nasolabial":
        return (
            {f"mouthSmile{side}": 1.0, f"cheekSquint{side}": 0.6},
            {"jawOpen": 1.0},
        )
    if rid == "08_perioral":
        return (
            {"mouthPucker": 1.0, "mouthFunnel": 0.4},
            {"mouthSmileLeft": 1.0, "mouthSmileRight": 1.0},
        )
    if rid == "09_chin_dimpling":
        return (
            {"mouthShrugLower": 1.0, "mouthPressLeft": 0.7, "mouthPressRight": 0.7},
            {"jawOpen": 1.0},
        )
    if rid == "10_labiomental":
        return (
            {"mouthPressLeft": 1.0, "mouthPressRight": 1.0, "mouthShrugLower": 0.6},
            {"jawOpen": 1.0},
        )
    raise KeyError(f"Unknown region_id: {rid}")


def build_region_masks(
    template_pos: np.ndarray,
    groups: dict[str, np.ndarray],
    *,
    nasolabial_trajectories: dict[str, object] | None = None,
    remap_prim: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Construct smooth, overlap-partitioned anatomical masks on vertex positions."""
    pos = np.asarray(template_pos, dtype=np.float64)
    x, y, z = pos[:, 0], pos[:, 1], pos[:, 2]
    ax = np.abs(x)

    def grp(name: str) -> np.ndarray:
        g = groups.get(name)
        if g is None:
            return np.zeros(len(pos), dtype=np.float64)
        return np.asarray(g, dtype=np.float64)

    skin = grp("skin") > 0.5
    if not np.any(skin):
        skin = np.ones(len(pos), dtype=bool)
    non_cavity = (~(grp("eye_sockets") > 0.5)) & (~(grp("upper_lip") > 0.5)) & (~(grp("lower_lip") > 0.5))
    non_cavity &= (~(grp("mouth_sock") > 0.5)) & (~(grp("ears") > 0.5))
    valid_skin = (skin & non_cavity).astype(np.float64)

    raw: dict[str, np.ndarray] = {}

    raw["01_forehead"] = (
        _smoothstep(0.314, 0.323, y)
        * _smoothstep(0.357, 0.347, y)
        * _smoothstep(0.064, 0.048, ax)
        * _smoothstep(0.072, 0.088, z)
    )
    raw["02_glabella"] = (
        _smoothstep(0.021, 0.012, ax)
        * _smoothstep(0.301, 0.308, y)
        * _smoothstep(0.327, 0.318, y)
        * _smoothstep(0.112, 0.120, z)
    )
    raw["03_nasal_bridge"] = (
        _smoothstep(0.017, 0.009, ax)
        * _smoothstep(0.284, 0.290, y)
        * _smoothstep(0.310, 0.303, y)
        * _smoothstep(0.116, 0.122, z)
    )
    for side in ("L", "R"):
        sx = x * _side_sign(side)
        raw[f"04_crows_feet_{side}"] = (
            _smoothstep(0.041, 0.046, sx)
            * _smoothstep(0.058, 0.052, sx)
            * _smoothstep(0.288, 0.295, y)
            * _smoothstep(0.312, 0.306, y)
            * _smoothstep(0.080, 0.092, z)
        )
        raw[f"05_lower_eyelid_{side}"] = (
            _smoothstep(0.012, 0.019, sx)
            * _smoothstep(0.046, 0.038, sx)
            * _smoothstep(0.274, 0.281, y)
            * _smoothstep(0.298, 0.291, y)
            * _smoothstep(0.098, 0.110, z)
        )
        raw[f"06_bunny_lines_{side}"] = (
            _smoothstep(0.005, 0.010, sx)
            * _smoothstep(0.024, 0.018, sx)
            * _smoothstep(0.260, 0.268, y)
            * _smoothstep(0.295, 0.288, y)
            * _smoothstep(0.115, 0.124, z)
        )
        if nasolabial_trajectories is not None and side in nasolabial_trajectories:
            traj = nasolabial_trajectories[side]
            d_nlf = traj.signed_dist_m[remap_prim] if remap_prim is not None else traj.signed_dist_m
            s_nlf = traj.arc_param[remap_prim] if remap_prim is not None else traj.arc_param
            # Compact anatomical parenthesis envelope: soft cheek shoulder (+14 mm), subtle medial lip (-7 mm),
            # tapering cleanly to zero 5-8 mm superolateral to the mouth corner!
            lat_fall = _smoothstep(0.015, 0.006, d_nlf)
            med_fall = _smoothstep(-0.008, -0.002, d_nlf)
            arc_fall = _smoothstep(-0.06, 0.12, s_nlf) * _smoothstep(0.94, 0.58, s_nlf)
            raw[f"07_nasolabial_{side}"] = (
                lat_fall * med_fall * arc_fall * _smoothstep(0.006, 0.012, sx) * _smoothstep(0.098, 0.112, z)
            )
        else:
            t_y = np.clip((0.268 - y) / 0.044, 0.0, 1.0)
            # Anatomically curved lateral bow (convex around mid-upper lip, tapering toward mouth)
            x_center = 0.018 + 0.012 * t_y + 0.0045 * np.sin(math.pi * t_y)
            dist_fold = np.abs(sx - x_center)
            raw[f"07_nasolabial_{side}"] = (
                _smoothstep(0.017, 0.007, dist_fold)
                * _smoothstep(0.220, 0.230, y)
                * _smoothstep(0.276, 0.265, y)
                * _smoothstep(0.098, 0.112, z)
            )

    ell_r = np.sqrt((ax / 0.031) ** 2 + ((y - 0.2315) / 0.0155) ** 2)
    raw["08_perioral"] = (
        _smoothstep(0.55, 0.80, ell_r)
        * _smoothstep(1.38, 1.08, ell_r)
        * _smoothstep(0.112, 0.122, z)
    )
    raw["09_chin_dimpling"] = (
        _smoothstep(0.018, 0.010, ax)
        * _smoothstep(0.184, 0.190, y)
        * _smoothstep(0.209, 0.203, y)
        * _smoothstep(0.104, 0.116, z)
    )
    raw["10_labiomental"] = (
        _smoothstep(0.030, 0.019, ax)
        * _smoothstep(0.200, 0.206, y)
        * _smoothstep(0.220, 0.214, y)
        * _smoothstep(0.108, 0.118, z)
    )

    total = np.zeros(len(pos), dtype=np.float64)
    for ch in WRINKLE_CHANNELS:
        raw[ch] = np.clip(raw[ch] * valid_skin, 0.0, 1.0)
        total += raw[ch]

    scale = np.where(total > 1.0, 1.0 / np.maximum(total, 1e-12), 1.0)
    masks: dict[str, np.ndarray] = {
        ch: (raw[ch] * scale).astype(np.float32) for ch in WRINKLE_CHANNELS
    }

    lip_supp = _smoothstep(0.65, 1.05, np.sqrt((ax / 0.027) ** 2 + ((y - 0.231) / 0.011) ** 2))
    eye_supp = _smoothstep(0.008, 0.016, np.sqrt((ax - 0.031) ** 2 + ((y - 0.303) * 1.6) ** 2))
    nose_tip_supp = _smoothstep(0.010, 0.022, np.sqrt(ax ** 2 + (y - 0.262) ** 2))
    sheen = skin.astype(np.float64) * (~(grp("ears") > 0.5)) * lip_supp * eye_supp * (0.25 + 0.75 * nose_tip_supp)
    sheen *= _smoothstep(0.035, 0.060, z)
    masks["sheen_mask"] = np.clip(sheen, 0.0, 1.0).astype(np.float32)

    thin_lid = _smoothstep(0.022, 0.010, np.sqrt((ax - 0.031) ** 2 + ((y - 0.300) * 1.4) ** 2))
    thin_ala = _smoothstep(0.018, 0.009, np.sqrt((ax - 0.014) ** 2 + (y - 0.265) ** 2))
    sss_thin = np.where(skin, 1.0 - 0.28 * np.maximum(thin_lid, thin_ala), 0.72)
    masks["sss_thin_mask"] = np.clip(sss_thin, 0.70, 1.0).astype(np.float32)
    return masks


# ---------------------------------------------------------------------------
# 4. Compression Threshold Calibration
# ---------------------------------------------------------------------------

def calibrate_compression_thresholds(
    v_rest: np.ndarray,
    arkit_deltas: dict[str, np.ndarray],
    tris: np.ndarray,
    region_masks: dict[str, np.ndarray],
) -> dict[str, dict[str, float]]:
    """Measure c_p20, c_p90 on each channel's canonical pose and calibrate c_start/c_full."""
    v0 = np.asarray(v_rest, dtype=np.float64)
    t = np.asarray(tris, dtype=np.int64)
    results: dict[str, dict[str, float]] = {}

    for ch in WRINKLE_CHANNELS:
        spec = REGION_BY_CHANNEL[ch]
        comp_pose, stretch_pose = _canonical_pose_for_channel(spec, ch)

        m = region_masks.get(ch)
        if m is None:
            m = region_masks.get(spec.region_id)
        if m is None:
            tri_m = np.ones(len(t), dtype=np.float64)
        else:
            m_arr = np.asarray(m, dtype=np.float64)
            tri_m = m_arr if m_arr.shape == (len(t),) else m_arr[t].mean(axis=1)

        sel = tri_m > 0.5
        if np.count_nonzero(sel) < 8:
            sel = tri_m > 0.1
        if np.count_nonzero(sel) == 0:
            sel = np.ones(len(t), dtype=bool)

        v_comp_def = v0.copy()
        for ctrl, weight in comp_pose.items():
            if ctrl in arkit_deltas:
                v_comp_def += float(weight) * np.asarray(arkit_deltas[ctrl], dtype=np.float64)

        c, _, _, _ = compute_triangle_deformation(v0, v_comp_def, t)
        c_sel = c[sel]

        v_stretch_def = v0.copy()
        for ctrl, weight in stretch_pose.items():
            if ctrl in arkit_deltas:
                v_stretch_def += float(weight) * np.asarray(arkit_deltas[ctrl], dtype=np.float64)
        _, s, _, _ = compute_triangle_deformation(v0, v_stretch_def, t)
        s_sel = s[sel]

        c_p20 = float(np.percentile(c_sel, 20))
        c_p90 = float(np.percentile(c_sel, 90))
        c_max = float(np.max(c_sel))
        s_p90 = float(np.percentile(s_sel, 90))

        if c_p90 > 1e-5:
            c_start = max(1e-4, 0.15 * c_p90)
            c_full = 0.90 * c_p90
            if c_full <= c_start:
                c_start = 0.15 * c_p90
                c_full = 0.90 * c_p90
            c_ref = c_p90
        else:
            c_start = spec.default_c_start
            c_full = spec.default_c_full
            c_ref = max(spec.default_c_full / 0.90, c_p90)

        results[ch] = {
            "c_p20": round(c_p20, 6),
            "c_p90": round(c_p90, 6),
            "c_max": round(c_max, 6),
            "s_p90": round(s_p90, 6),
            "c_start": round(float(c_start), 6),
            "c_full": round(float(c_full), 6),
            "c_ref": round(float(c_ref), 6),
        }

    return results


# ---------------------------------------------------------------------------
# 5. UV Grid Rasterization, UV-Seam Dilation & Tangent-Space Normals
# ---------------------------------------------------------------------------

def build_dilation_cache(island_mask: np.ndarray, margin_px: int = 24) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute nearest-island EDT indices once for fast repeated UV seam dilation."""
    valid = np.asarray(island_mask, dtype=bool)
    dist, indices = distance_transform_edt(~valid, return_indices=True)
    fill_zone = (~valid) & (dist <= margin_px)
    far_zone = (~valid) & (dist > margin_px)
    return fill_zone, far_zone, indices


def dilate_uv_islands(
    img: np.ndarray,
    island_mask: np.ndarray,
    margin_px: int = 24,
    fill_default: float | tuple[float, ...] = 0.0,
    dilation_cache: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> np.ndarray:
    """Pad valid UV-island pixels outward across seams so mipmaps never sample black."""
    valid = np.asarray(island_mask, dtype=bool)
    if np.all(valid) or not np.any(valid):
        return img.copy()
    if dilation_cache is None:
        fill_zone, far_zone, indices = build_dilation_cache(valid, margin_px=margin_px)
    else:
        fill_zone, far_zone, indices = dilation_cache
    out = img.copy()
    if np.any(fill_zone):
        out[fill_zone] = img[indices[0][fill_zone], indices[1][fill_zone]]
    if np.any(far_zone):
        out[far_zone] = fill_default
    return out


def build_uv_grid_cache(
    v_rest: np.ndarray,
    template_pos: np.ndarray,
    tris: np.ndarray,
    uv: np.ndarray,
    tex_w: int,
    tex_h: int,
) -> dict:
    """Rasterize prim[0] TEXCOORD_0 triangles and precompute 3D/UV geometric fields."""
    t = np.asarray(tris, dtype=np.int64)
    v0 = np.asarray(v_rest, dtype=np.float64)
    tpos = np.asarray(template_pos, dtype=np.float64)
    uv_arr = np.asarray(uv, dtype=np.float64)

    p0, p1, p2 = v0[t[:, 0]], v0[t[:, 1]], v0[t[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    vnorm = np.zeros_like(v0)
    np.add.at(vnorm, t[:, 0], fn)
    np.add.at(vnorm, t[:, 1], fn)
    np.add.at(vnorm, t[:, 2], fn)
    vnorm = _normalize(vnorm)

    uv0, uv1, uv2 = uv_arr[t[:, 0]], uv_arr[t[:, 1]], uv_arr[t[:, 2]]
    duv1 = uv1 - uv0
    duv2 = uv2 - uv0
    det_uv = duv1[:, 0] * duv2[:, 1] - duv1[:, 1] * duv2[:, 0]
    valid_uv = np.abs(det_uv) > 1e-12
    inv_det_uv = np.where(valid_uv, 1.0 / np.where(valid_uv, det_uv, 1.0), 0.0)
    dp1 = p1 - p0
    dp2 = p2 - p0
    dP_du = (dp1 * duv2[:, 1:2] - dp2 * duv1[:, 1:2]) * inv_det_uv[:, None]
    dP_dv = (dp2 * duv1[:, 0:1] - dp1 * duv2[:, 0:1]) * inv_det_uv[:, None]
    m_per_px_u_tri = np.clip(
        np.where(valid_uv, np.linalg.norm(dP_du, axis=1) / tex_w, 0.00025), 1e-5, 0.005
    )
    m_per_px_v_tri = np.clip(
        np.where(valid_uv, np.linalg.norm(dP_dv, axis=1) / tex_h, 0.00025), 1e-5, 0.005
    )

    coords = np.column_stack((uv_arr[:, 0] * tex_w - 0.5, uv_arr[:, 1] * tex_h - 0.5)).astype(np.float32)
    tri_ids = np.full((tex_h, tex_w), -1, dtype=np.int32)
    scaled = np.rint(coords[t] * 16.0).astype(np.int32)
    for i, tri_pts in enumerate(scaled):
        cv2.fillConvexPoly(tri_ids, tri_pts, i, shift=4)

    c0, c1, c2 = coords[t[:, 0]], coords[t[:, 1]], coords[t[:, 2]]
    a = (c1 - c0).astype(np.float64)
    b = (c2 - c0).astype(np.float64)
    det_px = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    det_px = np.where(np.abs(det_px) < 1e-7, 1.0, det_px)

    island_mask = tri_ids >= 0
    pos_3d_uv = np.zeros((tex_h, tex_w, 3), dtype=np.float32)
    tpos_uv = np.zeros((tex_h, tex_w, 3), dtype=np.float32)
    norm_uv = np.zeros((tex_h, tex_w, 3), dtype=np.float32)
    m_px_u_uv = np.full((tex_h, tex_w), 0.00025, dtype=np.float32)
    m_px_v_uv = np.full((tex_h, tex_w), 0.00025, dtype=np.float32)
    bary_uv = np.zeros((tex_h, tex_w, 3), dtype=np.float32)

    for row0 in range(0, tex_h, 256):
        row1 = min(tex_h, row0 + 256)
        tile = tri_ids[row0:row1]
        mask = tile >= 0
        if not np.any(mask):
            continue
        iy_local, ix = np.where(mask)
        iy = iy_local + row0
        idx = tile[mask]
        d = np.column_stack((ix, iy)).astype(np.float64) - c0[idx]
        bu = (d[:, 0] * b[idx, 1] - d[:, 1] * b[idx, 0]) / det_px[idx]
        bv = (d[:, 1] * a[idx, 0] - d[:, 0] * a[idx, 1]) / det_px[idx]
        w0 = np.clip(1.0 - bu - bv, 0.0, 1.0)
        w1 = np.clip(bu, 0.0, 1.0)
        w2 = np.clip(bv, 0.0, 1.0)
        ws = np.maximum(w0 + w1 + w2, 1e-12)
        w = np.column_stack((w0 / ws, w1 / ws, w2 / ws))

        bary_uv[iy, ix] = w.astype(np.float32)
        pos_3d_uv[iy, ix] = np.einsum("ij,ijk->ik", w, v0[t[idx]]).astype(np.float32)
        tpos_uv[iy, ix] = np.einsum("ij,ijk->ik", w, tpos[t[idx]]).astype(np.float32)
        norm_uv[iy, ix] = _normalize(np.einsum("ij,ijk->ik", w, vnorm[t[idx]])).astype(np.float32)
        m_px_u_uv[iy, ix] = m_per_px_u_tri[idx].astype(np.float32)
        m_px_v_uv[iy, ix] = m_per_px_v_tri[idx].astype(np.float32)

    return {
        "tex_w": int(tex_w),
        "tex_h": int(tex_h),
        "tris": t,
        "coords": coords,
        "tri_ids": tri_ids,
        "island_mask": island_mask,
        "dilation_cache": build_dilation_cache(island_mask, margin_px=24),
        "bary_uv": bary_uv,
        "pos_3d_uv": pos_3d_uv,
        "tpos_uv": tpos_uv,
        "norm_uv": norm_uv,
        "m_px_u_uv": m_px_u_uv,
        "m_px_v_uv": m_px_v_uv,
        "dP_du_tri": dP_du,
        "dP_dv_tri": dP_dv,
        "vnorm": vnorm,
    }


def _rasterize_vertex_scalar(cache: dict, values: np.ndarray, bbox: tuple[int, int, int, int] | None = None) -> np.ndarray:
    """Barycentrically rasterize a per-vertex scalar array onto UV grid (or bbox slice)."""
    tex_w, tex_h = cache["tex_w"], cache["tex_h"]
    x0, y0, x1, y1 = bbox if bbox is not None else (0, 0, tex_w, tex_h)
    tile = cache["tri_ids"][y0:y1, x0:x1]
    out = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
    mask = tile >= 0
    if not np.any(mask):
        return out
    idx = tile[mask]
    w = cache["bary_uv"][y0:y1, x0:x1][mask]
    vals_tri = np.asarray(values, dtype=np.float32)[cache["tris"][idx]]
    out[mask] = np.einsum("ij,ij->i", w, vals_tri)
    return out


def _height_to_tangent_normal(
    height_m: np.ndarray,
    m_px_u: np.ndarray,
    m_px_v: np.ndarray,
    strength: float = 1.0,
) -> np.ndarray:
    """Convert physical heightfield (meters) to [0, 1] RGB tangent-space normal map."""
    h = np.asarray(height_m, dtype=np.float64) * float(strength)
    dh_dx = cv2.Sobel(h, cv2.CV_64F, 1, 0, ksize=3) / 8.0
    dh_dy = cv2.Sobel(h, cv2.CV_64F, 0, 1, ksize=3) / 8.0

    nx = -dh_dx / np.maximum(m_px_u, 1e-6)
    ny = dh_dy / np.maximum(m_px_v, 1e-6)
    nz = np.ones_like(nx)
    n = _normalize(np.stack((nx, ny, nz), axis=-1))
    return np.clip(0.5 * n + 0.5, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# 6. Anatomical Crest Priors & Irregular Streamline Wrinkle Synthesis
# ---------------------------------------------------------------------------

def _anatomical_crest_prior(
    tpos_tri: np.ndarray,
    n_tri: np.ndarray,
    mode: str,
    side_sign: float = 1.0,
) -> np.ndarray:
    """Smooth anatomical fallback tangent prior projected onto each triangle plane."""
    x, y = tpos_tri[:, 0], tpos_tri[:, 1]
    dir3 = np.zeros_like(tpos_tri)

    if mode == "forehead_arch":
        dir3[:, 0] = 1.0
        dir3[:, 1] = -2.2 * x
    elif mode == "glabella_vertical":
        dir3[:, 0] = 0.14 * np.tanh(x / 0.010) * np.clip((y - 0.312) / 0.018, 0.0, 1.0)
        dir3[:, 1] = 1.0
    elif mode == "nasal_horizontal":
        dir3[:, 0] = 1.0
        dir3[:, 1] = -1.2 * x
    elif mode == "crows_radial":
        dir3[:, 0] = x - side_sign * 0.0435
        dir3[:, 1] = y - 0.300
    elif mode == "eyelid_concentric":
        dx = x - side_sign * 0.0308
        dy = (y - 0.3031) * 1.4
        dir3[:, 0] = -dy
        dir3[:, 1] = dx
    elif mode == "bunny_oblique":
        # True 3D diagonal across steeply tilted lateral nasal sidewall (includes -Z so projection
        # onto sidewall normal runs ~40 deg obliquely from nasal root down-back toward cheek, NEVER vertical!)
        dir3[:, 0] = side_sign * 0.52
        dir3[:, 1] = -0.56
        dir3[:, 2] = -0.64
    elif mode == "nasolabial_arc":
        # Steep anatomical parenthesis (  ) tangent: descends ~60 deg from alar crease and curves
        # smoothly downward toward the lateral mouth corner (never handlebar/horizontal!).
        t_arc = np.clip((0.266 - y) / 0.040, 0.0, 1.0)
        dir3[:, 0] = side_sign * (0.36 * (1.0 - t_arc) + 0.02 * t_arc)
        dir3[:, 1] = -(0.93 * (1.0 - t_arc) + 1.00 * t_arc)
    elif mode == "perioral_radial":
        dir3[:, 0] = x
        dir3[:, 1] = (y - 0.2315) * 1.4
    elif mode == "chin_dimple":
        dir3[:, 0] = 1.0
        dir3[:, 1] = 0.2 * np.sin(x * 80.0)
    elif mode == "labiomental_arc":
        dir3[:, 0] = 1.0
        dir3[:, 1] = 3.5 * x
    else:
        dir3[:, 0] = 1.0

    proj = dir3 - np.einsum("ij,ij->i", dir3, n_tri)[:, None] * n_tri
    norm = np.linalg.norm(proj, axis=1, keepdims=True)
    fallback = _normalize(np.cross(n_tri, np.array([[0.0, 1.0, 0.0]])))
    return np.where(norm > 1e-8, proj / np.maximum(norm, 1e-12), fallback)


def _trace_streamlines_and_eval(
    patch_mask: np.ndarray,
    patch_c: np.ndarray,
    patch_tpos: np.ndarray,
    patch_pos3d: np.ndarray,
    patch_norm: np.ndarray,
    patch_tcrest: np.ndarray,
    patch_duv_inv: np.ndarray,
    spec: WrinkleRegionSpec,
    side_sign: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Trace curved irregular streamlines along t_crest and evaluate P(d, s)."""
    H, W = patch_mask.shape
    rng = np.random.default_rng(seed)

    warp_noise = _fbm_3d(patch_tpos * 140.0 + np.array([side_sign * 3.7, 1.1, 0.0]), seed=seed + 11, octaves=3)
    width_noise = _fbm_3d(patch_tpos * 180.0 + np.array([0.0, side_sign * 2.3, 4.1]), seed=seed + 29, octaves=2)

    active = patch_mask > 0.28
    if not np.any(active):
        z = np.zeros((H, W), dtype=np.float32)
        return z, z, z, 0

    if spec.crest_prior_mode == "chin_dimple":
        return _synthesize_chin_dimples(
            patch_mask, patch_c, patch_tpos, patch_pos3d, warp_noise, spec, rng
        )

    c_scale = max(float(np.percentile(patch_c[active], 85)), 1e-4)
    priority = patch_mask * (0.35 + 0.65 * np.clip(patch_c / c_scale, 0.0, 1.0))
    if spec.region_id == "02_glabella":
        # Anchor the two vertical "11" corrugator creases flanking X=0 (never a single knife crack at X=0!)
        priority = priority * _smoothstep(0.0020, 0.0045, np.abs(patch_tpos[..., 0]))
    occupied = ~active
    polylines_3d: list[np.ndarray] = []
    crease_sigmas: list[float] = []
    crease_amps: list[float] = []

    if spec.region_id == "02_glabella":
        max_creases = 3
    elif spec.region_id == "04_crows_feet":
        max_creases = 4
    elif spec.region_id == "06_bunny_lines":
        max_creases = 4
    elif spec.region_id == "08_perioral":
        max_creases = 16
    elif spec.region_id == "01_forehead":
        max_creases = 5
    elif spec.region_id == "07_nasolabial":
        max_creases = 1
    else:
        max_creases = 6
    step_mm = 1.0
    step_m = step_mm * 0.001

    is_nasolabial = spec.region_id == "07_nasolabial"
    is_glabella = spec.region_id == "02_glabella"

    def _trace_dir(sy: int, sx: int, init_dir: np.ndarray, max_len_mm: float) -> list[np.ndarray]:
        pts: list[np.ndarray] = []
        cy_f, cx_f = float(sy), float(sx)
        d_prev = init_dir.copy()
        traveled = 0.0
        while traveled < max_len_mm:
            iy = int(round(cy_f))
            ix = int(round(cx_f))
            if not (0 <= iy < H and 0 <= ix < W) or patch_mask[iy, ix] < 0.06:
                break
            pts.append(patch_pos3d[iy, ix].copy())
            t_loc = patch_tcrest[iy, ix].astype(np.float64)
            if np.linalg.norm(t_loc) < 1e-6:
                break
            if np.dot(t_loc, d_prev) < 0.0:
                t_loc = -t_loc
            n_loc = patch_norm[iy, ix].astype(np.float64)
            perp = np.cross(n_loc, t_loc)
            ang = 0.24 * float(warp_noise[iy, ix])
            d_step = _normalize(t_loc + ang * perp)
            d_prev = d_step

            dpx = patch_duv_inv[iy, ix] @ (d_step * step_m)
            if not np.all(np.isfinite(dpx)) or np.linalg.norm(dpx) < 1e-4:
                break
            cx_f += float(dpx[0])
            cy_f += float(dpx[1])
            traveled += step_mm
        return pts

    for c_idx in range(max_creases):
        cand_score = np.where(~occupied, priority, -1.0)
        best = int(np.argmax(cand_score))
        if cand_score.flat[best] <= 0.05:
            break
        sy, sx = divmod(best, W)
        jy = int(np.clip(sy + rng.integers(-3, 4), 0, H - 1))
        jx = int(np.clip(sx + rng.integers(-3, 4), 0, W - 1))
        if not occupied[jy, jx]:
            sy, sx = jy, jx

        t0 = patch_tcrest[sy, sx].astype(np.float64)
        if np.linalg.norm(t0) < 1e-6:
            occupied[sy, sx] = True
            continue

        base_len = 28.0 if spec.region_id in ("01_forehead", "07_nasolabial") else 16.0
        target_half_len = base_len * rng.uniform(0.38, 0.78)
        if is_nasolabial and c_idx == 0:
            target_half_len = 36.0
        elif is_glabella and c_idx < 2:
            target_half_len = 14.5 * rng.uniform(0.88, 1.12)

        fwd = _trace_dir(sy, sx, t0, target_half_len)
        bwd = _trace_dir(sy, sx, -t0, target_half_len * rng.uniform(0.75, 1.15))
        full_pts = list(reversed(bwd[1:])) + fwd
        if len(full_pts) >= 4:
            poly = np.asarray(full_pts, dtype=np.float64)
            polylines_3d.append(poly)
            sig_scale = rng.uniform(0.85, 1.22)
            if is_nasolabial and c_idx > 0:
                sig_scale *= 0.65
            crease_sigmas.append(spec.trough_sigma_mm * sig_scale)
            amp = rng.uniform(0.68, 1.05) if c_idx > 0 else 1.0
            if is_nasolabial and c_idx > 0:
                amp *= 0.45
            crease_amps.append(amp)

        p_seed = patch_pos3d[sy, sx]
        if len(full_pts) >= 4:
            poly_arr = np.asarray(full_pts, dtype=np.float32)
            sub = poly_arr[::3]
            d2 = ((patch_pos3d[:, :, None, :] - sub[None, None, :, :]) ** 2).sum(axis=-1).min(axis=-1)
            local_sp = spec.crease_spacing_mm * (0.72 + 0.56 * rng.random() + 0.25 * width_noise)
            occupied |= (d2 * 1e6) < (local_sp ** 2)
        else:
            d2 = ((patch_pos3d - p_seed) ** 2).sum(axis=-1)
            occupied |= (d2 * 1e6) < (spec.crease_spacing_mm ** 2)

    if not polylines_3d:
        z = np.zeros((H, W), dtype=np.float32)
        return z, z, z, 0

    eval_mask = patch_mask > 0.01
    ey, ex = np.where(eval_mask)
    P_eval = patch_pos3d[ey, ex].astype(np.float64)
    N_eval = patch_norm[ey, ex].astype(np.float64)
    w_noise_eval = width_noise[ey, ex]

    disp_accum = np.zeros(len(ey), dtype=np.float64)
    hf_bevel_accum = np.zeros(len(ey), dtype=np.float64)
    cavity_accum = np.zeros(len(ey), dtype=np.float64)

    for poly, sig_t_mm, amp in zip(polylines_3d, crease_sigmas, crease_amps):
        seg_a = poly[:-1]
        seg_b = poly[1:]
        ab = seg_b - seg_a
        ab_len = np.linalg.norm(ab, axis=1)
        keep_seg = ab_len > 1e-6
        if not np.any(keep_seg):
            continue
        seg_a = seg_a[keep_seg]
        ab = ab[keep_seg]
        ab_len = ab_len[keep_seg]
        ab_len2 = ab_len * ab_len
        cum_len = np.concatenate(([0.0], np.cumsum(ab_len)))
        total_len = max(float(cum_len[-1]), 1e-6)

        min_d_mm = np.full(len(ey), 1e6, dtype=np.float64)
        best_s = np.zeros(len(ey), dtype=np.float64)
        best_sign = np.ones(len(ey), dtype=np.float64)

        for i0 in range(0, len(ey), 16384):
            i1 = min(len(ey), i0 + 16384)
            pts_c = P_eval[i0:i1]
            n_c = N_eval[i0:i1]
            pa = pts_c[:, None, :] - seg_a[None, :, :]
            t_proj = np.clip(np.einsum("psj,sj->ps", pa, ab) / ab_len2[None, :], 0.0, 1.0)
            closest = seg_a[None, :, :] + t_proj[:, :, None] * ab[None, :, :]
            diff = pts_c[:, None, :] - closest
            diff_n = np.einsum("psj,pj->ps", diff, n_c)[:, :, None] * n_c[:, None, :]
            diff_tan = diff - diff_n
            dist2 = np.einsum("psj,psj->ps", diff_tan, diff_tan) + 0.25 * np.einsum("psj,psj->ps", diff_n, diff_n)
            idx_best = np.argmin(dist2, axis=1)
            rows = np.arange(i1 - i0)
            min_d_mm[i0:i1] = np.sqrt(dist2[rows, idx_best]) * 1000.0
            t_b = t_proj[rows, idx_best]
            best_s[i0:i1] = (cum_len[idx_best] + t_b * ab_len[idx_best]) / total_len

            tangent_seg = ab[idx_best] / ab_len[idx_best, None]
            side_vec = np.cross(n_c, tangent_seg)
            best_sign[i0:i1] = np.where(np.einsum("pj,pj->p", diff_tan[rows, idx_best], side_vec) >= 0.0, 1.0, -1.0)

        tau = _smoothstep(0.0, 0.18, best_s) * _smoothstep(1.0, 0.82, best_s)
        sigma_t = sig_t_mm * (0.85 + 0.25 * tau) * (1.0 + 0.16 * w_noise_eval)
        sigma_s = (2.6 if is_nasolabial else 2.2) * sigma_t
        kappa = spec.shoulder_ratio
        if is_nasolabial:
            # Soft, broader raised shoulder on the lateral cheek fat-pad side; gentle minimal lip side
            kappa = np.where(best_sign * side_sign > 0.0, spec.shoulder_ratio * 1.45, spec.shoulder_ratio * 0.42)
            # Taper crease depth smoothly toward the mouth corner
            mouth_taper = _smoothstep(1.0, 0.58, best_s) * 0.65 + 0.35
            tau = tau * mouth_taper

        dt_ratio = min_d_mm / np.maximum(sigma_t, 0.25)
        ds_ratio = min_d_mm / np.maximum(sigma_s, 0.55)
        trough = np.exp(-(dt_ratio ** 2))
        shoulder = kappa * (ds_ratio ** 2) * np.exp(-(ds_ratio ** 2))
        prof = tau * amp * (-trough + shoulder)

        neg = np.minimum(prof, 0.0)
        pos = np.maximum(prof, 0.0)
        disp_neg = np.minimum(disp_accum, 0.0)
        disp_pos = np.maximum(disp_accum, 0.0)
        merged_neg = -np.sqrt(disp_neg ** 2 + neg ** 2)
        merged_pos = np.maximum(disp_pos, pos)
        disp_accum = merged_neg + merged_pos * (1.0 - np.clip(-merged_neg, 0.0, 1.0))

        bevel_ratio = min_d_mm / (0.24 * (0.8 + 0.2 * tau))
        hf_bevel_accum -= tau * amp * 0.35 * np.exp(-(bevel_ratio ** 2))
        cavity_accum = np.maximum(cavity_accum, tau * amp * np.exp(-((min_d_mm / np.maximum(sigma_t * 1.15, 0.3)) ** 2)))

    tpos_eval = patch_tpos[ey, ex]
    micro_wave = _fbm_3d(tpos_eval * 520.0 + np.array([side_sign * 5.3, 2.7, 1.9]), seed=seed + 71, octaves=3)
    cross_wave = _fbm_3d(tpos_eval * 780.0 + np.array([1.2, side_sign * 4.1, 3.3]), seed=seed + 103, octaves=2)
    micro_furrows = -((1.0 - np.abs(micro_wave)) ** 3) * 0.45 - ((1.0 - np.abs(cross_wave)) ** 4) * 0.25

    disp_uv = np.zeros((H, W), dtype=np.float32)
    cav_uv = np.zeros((H, W), dtype=np.float32)

    disp_uv[ey, ex] = disp_accum.astype(np.float32)
    min_val = float(np.min(disp_uv))
    if min_val < -1e-5:
        disp_uv = np.clip(disp_uv / abs(min_val), -1.0, 0.65)

    bevel_grid = np.zeros((H, W), dtype=np.float64)
    bevel_grid[ey, ex] = hf_bevel_accum
    bevel_hp = bevel_grid - gaussian_filter(bevel_grid, sigma=3.5)

    comp_gain = 0.25 + 0.75 * np.clip(patch_c[ey, ex] / max(float(np.percentile(patch_c[ey, ex], 85)), 1e-4), 0.0, 1.0)
    hf_scale = 0.02 if is_nasolabial else (0.30 if spec.region_id == "04_crows_feet" else 0.72)
    # Soft, youthful broad-roll normal relief (ZERO razor-thin etched lines or aged spiderweb!)
    disp_norm_gain = {
        "01_forehead": 0.58,
        "02_glabella": 0.62,
        "03_nasal_bridge": 0.95,
        "04_crows_feet": 0.24,
        "05_lower_eyelid": 0.35,
        "06_bunny_lines": 2.05,
        "07_nasolabial": 0.0,
        "08_perioral": 0.55,
        "10_labiomental": 0.95,
    }.get(spec.region_id, 0.55)
    blur_sig = {
        "07_nasolabial": 4.2,
        "04_crows_feet": 2.4,
        "02_glabella": 2.3,
        "06_bunny_lines": 2.2,
        "01_forehead": 2.1,
    }.get(spec.region_id, 1.3)
    disp_uv = gaussian_filter(disp_uv, sigma=blur_sig).astype(np.float32)
    min_after = float(np.min(disp_uv))
    if min_after < -1e-5:
        disp_uv = np.clip(disp_uv / abs(min_after), -1.0, 0.65)
    hf_grid = np.zeros((H, W), dtype=np.float64)
    hf_grid[ey, ex] = (
        (bevel_hp[ey, ex] + 0.35 * micro_furrows) * comp_gain * spec.disp_amp_m * hf_scale
        + disp_uv[ey, ex].astype(np.float64) * spec.disp_amp_m * disp_norm_gain
    )
    hf_uv = hf_grid.astype(np.float32)

    cav_uv[ey, ex] = np.clip(cavity_accum * spec.cavity_strength, 0.0, 1.0).astype(np.float32)
    disp_uv = np.where(patch_mask >= 1e-3, disp_uv * patch_mask, 0.0).astype(np.float32)
    hf_uv = np.where(patch_mask >= 1e-3, hf_uv * patch_mask, 0.0).astype(np.float32)
    cav_uv = np.where(patch_mask >= 1e-3, cav_uv * patch_mask, 0.0).astype(np.float32)

    return disp_uv, hf_uv, cav_uv, len(polylines_3d)


def _synthesize_chin_dimples(
    patch_mask: np.ndarray,
    patch_c: np.ndarray,
    patch_tpos: np.ndarray,
    patch_pos3d: np.ndarray,
    warp_noise: np.ndarray,
    spec: WrinkleRegionSpec,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Synthesize irregular cobblestone/peau-d'orange dimples for 09_chin_dimpling."""
    H, W = patch_mask.shape
    active = patch_mask > 0.30
    ey_act, ex_act = np.where(active)
    if len(ey_act) == 0:
        z = np.zeros((H, W), dtype=np.float32)
        return z, z, z, 0

    centers: list[np.ndarray] = []
    radii: list[float] = []
    amps: list[float] = []
    order = rng.permutation(len(ey_act))
    for idx in order:
        p = patch_pos3d[ey_act[idx], ex_act[idx]].astype(np.float64)
        if centers:
            d2 = np.sum((np.asarray(centers) - p[None, :]) ** 2, axis=1)
            if np.min(d2) * 1e6 < (2.8 ** 2):
                continue
        centers.append(p)
        radii.append(float(rng.uniform(1.05, 1.65)))
        amps.append(float(rng.uniform(0.75, 1.15)))
        if len(centers) >= 34:
            break

    eval_mask = patch_mask > 0.01
    ey, ex = np.where(eval_mask)
    P_eval = patch_pos3d[ey, ex].astype(np.float64)
    w_eval = warp_noise[ey, ex]

    disp_accum = np.zeros(len(ey), dtype=np.float64)
    hf_accum = np.zeros(len(ey), dtype=np.float64)
    cav_accum = np.zeros(len(ey), dtype=np.float64)

    for c_pt, rad_mm, amp in zip(centers, radii, amps):
        d_mm = np.linalg.norm(P_eval - c_pt[None, :], axis=1) * 1000.0
        d_warped = d_mm * (1.0 + 0.18 * w_eval)
        rt = d_warped / rad_mm
        rs = d_warped / (2.1 * rad_mm)
        prof = amp * (-np.exp(-(rt ** 2)) + spec.shoulder_ratio * (rs ** 2) * np.exp(-(rs ** 2)))
        neg = np.minimum(prof, 0.0)
        pos = np.maximum(prof, 0.0)
        disp_neg = np.minimum(disp_accum, 0.0)
        disp_pos = np.maximum(disp_accum, 0.0)
        merged_neg = -np.sqrt(disp_neg ** 2 + neg ** 2)
        merged_pos = np.maximum(disp_pos, pos)
        disp_accum = merged_neg + merged_pos * (1.0 - np.clip(-merged_neg, 0.0, 1.0))
        hf_accum -= amp * 0.45 * np.exp(-((d_warped / (0.45 * rad_mm)) ** 2))
        cav_accum = np.maximum(cav_accum, amp * np.exp(-((d_warped / (1.1 * rad_mm)) ** 2)))

    disp_uv = np.zeros((H, W), dtype=np.float32)
    cav_uv = np.zeros((H, W), dtype=np.float32)
    disp_uv[ey, ex] = disp_accum.astype(np.float32)
    min_v = float(np.min(disp_uv))
    if min_v < -1e-5:
        disp_uv = np.clip(disp_uv / abs(min_v), -1.0, 0.65)
    disp_uv = gaussian_filter(disp_uv, sigma=1.1).astype(np.float32)
    disp_uv = np.where(patch_mask >= 1e-3, disp_uv * patch_mask, 0.0).astype(np.float32)

    hf_grid = np.zeros((H, W), dtype=np.float64)
    hf_grid[ey, ex] = hf_accum
    hf_hp = hf_grid - gaussian_filter(hf_grid, sigma=3.5)
    hf_uv = np.where(
        patch_mask >= 1e-3,
        (hf_hp * 1.15 + disp_uv.astype(np.float64) * 2.10) * spec.disp_amp_m * patch_mask,
        0.0,
    ).astype(np.float32)
    cav_uv[ey, ex] = np.clip(cav_accum * spec.cavity_strength, 0.0, 1.0).astype(np.float32)
    cav_uv = np.where(patch_mask >= 1e-3, cav_uv * patch_mask, 0.0).astype(np.float32)
    return disp_uv, hf_uv, cav_uv, len(centers)


# ---------------------------------------------------------------------------
# 7. Region Field Synthesis (Low + Mid + High Freq)
# ---------------------------------------------------------------------------

def synthesize_region_fields(
    channel: str,
    spec: WrinkleRegionSpec,
    v_rest: np.ndarray,
    template_pos: np.ndarray,
    tris: np.ndarray,
    uv_grid_cache: dict,
    arkit_deltas_prim: dict[str, np.ndarray],
    vertex_mask: np.ndarray,
    calibration_entry: dict[str, float],
    remap_prim: np.ndarray | None = None,
    n_native: int = 17821,
    seed: int = 0,
) -> RegionBakeResult:
    """Synthesize low-freq shape key, mid-freq disp, and high-freq micro-relief for one channel."""
    tex_w, tex_h = uv_grid_cache["tex_w"], uv_grid_cache["tex_h"]
    v0 = np.asarray(v_rest, dtype=np.float64)
    t = np.asarray(tris, dtype=np.int64)
    vmask = np.asarray(vertex_mask, dtype=np.float64)
    side_sign = -1.0 if channel.endswith("_R") else 1.0

    comp_pose, stretch_pose = _canonical_pose_for_channel(spec, channel)
    v_comp_def = v0.copy()
    for ctrl, weight in comp_pose.items():
        if ctrl in arkit_deltas_prim:
            v_comp_def += float(weight) * np.asarray(arkit_deltas_prim[ctrl], dtype=np.float64)

    c_tri, _, _, crest_svd = compute_triangle_deformation(v0, v_comp_def, t)
    tri_mask = vmask[t].mean(axis=1)

    tpos_tri = np.asarray(template_pos, dtype=np.float64)[t].mean(axis=1)
    p0, p1, p2 = v0[t[:, 0]], v0[t[:, 1]], v0[t[:, 2]]
    n_tri = _normalize(np.cross(p1 - p0, p2 - p0))
    t_prior = _anatomical_crest_prior(tpos_tri, n_tri, spec.crest_prior_mode, side_sign=side_sign)

    dot_sign = np.where(np.einsum("ij,ij->i", crest_svd, t_prior) >= 0.0, 1.0, -1.0)[:, None]
    c_scale = max(calibration_entry.get("c_p90", 0.04), 1e-4)
    svd_cap = {
        "01_forehead": 0.25,
        "02_glabella": 0.18,
        "04_crows_feet": 0.20,
        "05_lower_eyelid": 0.20,
        "06_bunny_lines": 0.08,
        "07_nasolabial": 0.05,
    }.get(spec.region_id, 1.0)
    svd_conf = np.clip(c_tri / (0.25 * c_scale), 0.0, svd_cap)[:, None]
    crest_blended = _normalize(svd_conf * (crest_svd * dot_sign) + (1.0 - svd_conf) * t_prior)
    t_crest_tri = regularize_crest_field(t, v0, crest_blended, c_tri * tri_mask + 0.05 * tri_mask, n_iters=25)

    pose_delta = v_comp_def - v0
    vnorm = uv_grid_cache["vnorm"]
    norm_disp = np.einsum("ij,ij->i", pose_delta, vnorm)[:, None] * vnorm
    edges_a = np.concatenate((t[:, 0], t[:, 1], t[:, 2], t[:, 1], t[:, 2], t[:, 0]))
    edges_b = np.concatenate((t[:, 1], t[:, 2], t[:, 0], t[:, 0], t[:, 1], t[:, 2]))
    deg = np.maximum(1.0, np.bincount(edges_a, minlength=len(v0)).astype(np.float64))[:, None]
    smooth_d = norm_disp.copy()
    n_smooth = 24 if spec.region_id == "07_nasolabial" else (16 if spec.region_id in ("01_forehead", "02_glabella", "09_chin_dimpling") else 8)
    for _ in range(n_smooth):
        acc = np.zeros_like(smooth_d)
        np.add.at(acc, edges_a, smooth_d[edges_b])
        smooth_d = 0.45 * smooth_d + 0.55 * (acc / deg)

    if np.max(np.linalg.norm(smooth_d * vmask[:, None], axis=1)) < 1e-5:
        smooth_d = vnorm * (0.0005 * vmask[:, None])

    low_prim = smooth_d * vmask[:, None]
    peak_low = float(np.max(np.linalg.norm(low_prim, axis=1)))
    if peak_low > 1e-8:
        low_prim = low_prim * (spec.low_freq_amp_m / peak_low)
    low_prim = low_prim.astype(np.float32)

    low_native = np.zeros((n_native, 3), dtype=np.float32)
    if remap_prim is not None:
        low_native[np.asarray(remap_prim, dtype=np.int64)] = low_prim

    active_verts = np.flatnonzero(vmask > 0.005)
    coords = uv_grid_cache["coords"]
    if len(active_verts) > 0:
        vc = coords[active_verts]
        pad = 36
        x0 = max(0, int(np.floor(vc[:, 0].min())) - pad)
        y0 = max(0, int(np.floor(vc[:, 1].min())) - pad)
        x1 = min(tex_w, int(np.ceil(vc[:, 0].max())) + pad)
        y1 = min(tex_h, int(np.ceil(vc[:, 1].max())) + pad)
    else:
        x0, y0, x1, y1 = 0, 0, tex_w, tex_h
    bbox = (x0, y0, x1, y1)
    ph, pw = y1 - y0, x1 - x0

    patch_mask = _rasterize_vertex_scalar(uv_grid_cache, vmask.astype(np.float32), bbox)
    tri_slice = uv_grid_cache["tri_ids"][y0:y1, x0:x1]
    in_tri = tri_slice >= 0

    patch_c = np.zeros((ph, pw), dtype=np.float32)
    patch_tcrest = np.zeros((ph, pw, 3), dtype=np.float32)
    patch_duv_inv = np.zeros((ph, pw, 2, 3), dtype=np.float64)

    if np.any(in_tri):
        tidx = tri_slice[in_tri]
        patch_c[in_tri] = c_tri[tidx].astype(np.float32)
        patch_tcrest[in_tri] = t_crest_tri[tidx].astype(np.float32)

        dP_du_px = uv_grid_cache["dP_du_tri"][tidx] / tex_w
        dP_dv_px = uv_grid_cache["dP_dv_tri"][tidx] / tex_h
        g00 = np.einsum("ij,ij->i", dP_du_px, dP_du_px)
        g01 = np.einsum("ij,ij->i", dP_du_px, dP_dv_px)
        g11 = np.einsum("ij,ij->i", dP_dv_px, dP_dv_px)
        det_g = np.maximum(g00 * g11 - g01 * g01, 1e-18)
        inv_g00 = g11 / det_g
        inv_g01 = -g01 / det_g
        inv_g11 = g00 / det_g
        patch_duv_inv[in_tri, 0, :] = inv_g00[:, None] * dP_du_px + inv_g01[:, None] * dP_dv_px
        patch_duv_inv[in_tri, 1, :] = inv_g01[:, None] * dP_du_px + inv_g11[:, None] * dP_dv_px

    patch_tpos = uv_grid_cache["tpos_uv"][y0:y1, x0:x1]
    patch_pos3d = uv_grid_cache["pos_3d_uv"][y0:y1, x0:x1]
    patch_norm = uv_grid_cache["norm_uv"][y0:y1, x0:x1]

    disp_p, hf_p, cav_p, crease_count = _trace_streamlines_and_eval(
        patch_mask=patch_mask,
        patch_c=patch_c,
        patch_tpos=patch_tpos,
        patch_pos3d=patch_pos3d,
        patch_norm=patch_norm,
        patch_tcrest=patch_tcrest,
        patch_duv_inv=patch_duv_inv,
        spec=spec,
        side_sign=side_sign,
        seed=seed,
    )

    v_stretch_def = v0.copy()
    for ctrl, weight in stretch_pose.items():
        if ctrl in arkit_deltas_prim:
            v_stretch_def += float(weight) * np.asarray(arkit_deltas_prim[ctrl], dtype=np.float64)
    _, s_tri, _, _ = compute_triangle_deformation(v0, v_stretch_def, t)
    patch_s = np.zeros((ph, pw), dtype=np.float32)
    if np.any(in_tri):
        patch_s[in_tri] = s_tri[tri_slice[in_tri]].astype(np.float32)
    stretch_noise = _fbm_3d(patch_tpos.astype(np.float64) * 440.0 + seed * 1.7, seed=seed + 313, octaves=2)
    hf_stretch_p = np.where(
        patch_mask >= 1e-3,
        stretch_noise * (0.25 + 0.75 * np.clip(patch_s * 6.0, 0.0, 1.0)) * patch_mask * spec.disp_amp_m * 0.18,
        0.0,
    ).astype(np.float32)

    rough_p = np.clip((0.35 + 0.65 * cav_p) * spec.roughness_comp_delta * patch_mask, 0.0, 1.0).astype(np.float32)

    mask_full = np.zeros((tex_h, tex_w), dtype=np.float32)
    disp_full = np.full((tex_h, tex_w), 0.5, dtype=np.float32)
    hf_comp_full = np.zeros((tex_h, tex_w), dtype=np.float32)
    hf_stretch_full = np.zeros((tex_h, tex_w), dtype=np.float32)
    cav_full = np.zeros((tex_h, tex_w), dtype=np.float32)
    rough_full = np.zeros((tex_h, tex_w), dtype=np.float32)

    mask_full[y0:y1, x0:x1] = patch_mask
    disp_full[y0:y1, x0:x1] = np.clip(0.5 + 0.5 * disp_p, 0.0, 1.0)
    hf_comp_full[y0:y1, x0:x1] = hf_p
    hf_stretch_full[y0:y1, x0:x1] = hf_stretch_p
    cav_full[y0:y1, x0:x1] = cav_p
    rough_full[y0:y1, x0:x1] = rough_p

    return RegionBakeResult(
        channel=channel,
        region_id=spec.region_id,
        c_start=float(calibration_entry["c_start"]),
        c_full=float(calibration_entry["c_full"]),
        c_ref=float(calibration_entry["c_ref"]),
        c_tri=c_tri,
        t_crest_tri=t_crest_tri,
        mask_uv=mask_full,
        disp_uv=disp_full,
        hf_comp_height_uv=hf_comp_full,
        hf_stretch_height_uv=hf_stretch_full,
        cavity_uv=cav_full,
        roughness_delta_uv=rough_full,
        low_freq_delta_prim=low_prim,
        low_freq_delta_native=low_native,
        uv_bbox=bbox,
        crease_count=crease_count,
    )


# ---------------------------------------------------------------------------
# 8. Neutral Micro-Pores & Texture Map Saving (16-bit PNG)
# ---------------------------------------------------------------------------

def _synthesize_neutral_pores(uv_grid_cache: dict) -> np.ndarray:
    """Generate anatomically zoned neutral pore & micro-skin heightfield (meters)."""
    tex_w, tex_h = uv_grid_cache["tex_w"], uv_grid_cache["tex_h"]
    island = uv_grid_cache["island_mask"]
    height_m = np.zeros((tex_h, tex_w), dtype=np.float32)

    pts = uv_grid_cache["tpos_uv"][island].astype(np.float64)
    if len(pts) == 0:
        return height_m

    x = np.abs(pts[:, 0])
    y = pts[:, 1]
    t_zone = (
        _smoothstep(0.055, 0.015, x)
        * _smoothstep(0.220, 0.255, y)
        * _smoothstep(0.355, 0.315, y)
    )
    pore_amp_m = 0.000018 * (0.45 + 0.85 * t_zone)

    p1 = _fbm_3d(pts * 1150.0, seed=501, octaves=2)
    p2 = _fbm_3d(pts * 1850.0 + 7.4, seed=607, octaves=2)
    pores = -np.maximum(0.0, p1 - 0.32) ** 1.4 - 0.5 * np.maximum(0.0, p2 - 0.36) ** 1.4
    micro_grain = 0.22 * _fbm_3d(pts * 2400.0 + 13.1, seed=709, octaves=2)

    height_m[island] = ((pores + micro_grain) * pore_amp_m).astype(np.float32)
    return height_m


def _to_u16(arr: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(np.asarray(arr, dtype=np.float64) * 65535.0), 0, 65535).astype(np.uint16)


def _write_png16_gray(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), _to_u16(arr), [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise IOError(f"Failed to write 16-bit grayscale PNG: {path}")


def _write_png16_rgb(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rgb16 = _to_u16(arr)
    ok = cv2.imwrite(str(path), rgb16[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise IOError(f"Failed to write 16-bit RGB PNG: {path}")


def _write_png16_rgba(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rgba16 = _to_u16(arr)
    ok = cv2.imwrite(str(path), rgba16[..., [2, 1, 0, 3]], [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise IOError(f"Failed to write 16-bit RGBA PNG: {path}")


# ---------------------------------------------------------------------------
# 9. Temporal Filter & Two-Stage Blender 4.3.2 Simple-Expression Drivers
# ---------------------------------------------------------------------------

class WrinkleTemporalFilter:
    """Causal asymmetric exponential temporal filter for wrinkle onset/relaxation.

    Implements:
        y[t] = y[t-1] + (1 - exp(-dt / tau)) * (x[t] - y[t-1])
    where tau = tau_attack (0.045 s) when x >= y[t-1], and tau_release (0.085 s)
    when x < y[t-1]. Automatically snaps y = x on non-sequential frame jumps.
    """

    def __init__(
        self,
        tau_attack: float = TAU_ATTACK_DEFAULT,
        tau_release: float = TAU_RELEASE_DEFAULT,
    ) -> None:
        if tau_attack <= 0.0 or tau_release <= 0.0:
            raise ValueError("tau_attack and tau_release must be positive")
        self.tau_attack = float(tau_attack)
        self.tau_release = float(tau_release)
        self._y: float = 0.0
        self._prev_frame: int | None = None
        self._state: dict[str, float] = {}

    def reset(self) -> None:
        self._y = 0.0
        self._prev_frame = None
        self._state.clear()

    def step(
        self,
        x: np.ndarray | float,
        dt: float,
        prev_y: np.ndarray | float | None = None,
    ) -> np.ndarray | float:
        use_internal = prev_y is None and np.ndim(x) == 0
        if use_internal:
            y_prev_val = self._y
            x_val = float(x)
            if dt <= 0.0:
                self._y = x_val
                return x_val
            tau = self.tau_attack if x_val >= y_prev_val else self.tau_release
            alpha = 1.0 - math.exp(-float(dt) / tau)
            y_val = y_prev_val + alpha * (x_val - y_prev_val)
            self._y = y_val
            return y_val

        is_scalar = np.ndim(x) == 0 and np.ndim(prev_y) == 0
        x_arr = np.asarray(x, dtype=np.float64)
        if prev_y is None or dt <= 0.0:
            return float(x_arr) if is_scalar else x_arr.copy()
        y_prev = np.asarray(prev_y, dtype=np.float64)
        tau = np.where(x_arr >= y_prev, self.tau_attack, self.tau_release)
        alpha = 1.0 - np.exp(-float(dt) / tau)
        y = y_prev + alpha * (x_arr - y_prev)
        return float(y) if is_scalar else y

    def filter_sequence(
        self,
        raw_series: np.ndarray | list[float],
        dt: float | None = None,
        *,
        fps: float = 24.0,
        frame_indices: np.ndarray | None = None,
    ) -> np.ndarray:
        arr = np.asarray(raw_series, dtype=np.float64)
        if len(arr) == 0:
            return arr.copy()
        if dt is None:
            step_dt = 1.0 / float(fps)
        else:
            step_dt = (1.0 / float(dt)) if float(dt) >= 2.0 else float(dt)
        out = np.empty_like(arr, dtype=np.float64)
        out[0] = arr[0]
        for t in range(1, len(arr)):
            if frame_indices is not None and int(frame_indices[t]) != int(frame_indices[t - 1]) + 1:
                out[t] = arr[t]
            else:
                out[t] = self.step(arr[t], step_dt, out[t - 1])
        return out

    def bake_filtered_tracks(
        self,
        raw_tracks: dict[str, np.ndarray],
        fps: float = 24.0,
        frame_indices: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        return {
            k: self.filter_sequence(v, fps=fps, frame_indices=frame_indices)
            for k, v in raw_tracks.items()
        }

    def update(self, raw_values: dict[str, float], frame: int, fps: float = 24.0) -> dict[str, float]:
        """Stateful per-frame update with jump-snap when frame != prev_frame + 1."""
        snap = self._prev_frame is None or int(frame) != int(self._prev_frame) + 1
        dt = 1.0 / float(fps)
        out: dict[str, float] = {}
        for k, x in raw_values.items():
            if snap or k not in self._state:
                y = float(x)
            else:
                y = float(self.step(float(x), dt, self._state[k]))
            self._state[k] = y
            out[k] = y
        self._prev_frame = int(frame)
        return out


def _channel_driver_formulas(channel: str) -> dict[str, object]:
    """Build Blender 4.3.2 Simple-Expression strings (< 255 chars, no '^').

    Uses pow-saturation `clamp((1.0 - pow(1.0 + k*u, -2.0)) / norm, 0.0, 1.0)`
    which uses ONLY +, -, *, /, clamp, pow, min, max, smoothstep — guaranteed
    `driver.is_simple_expression == True` in Blender 4.3.2 without autoexec,
    while remaining directly evaluable from ARKit controls in Python.
    """
    spec = REGION_BY_CHANNEL[channel]
    rid = spec.region_id
    s = "Left" if channel.endswith("_L") else ("Right" if channel.endswith("_R") else "")

    if rid == "01_forehead":
        u_str = "0.55*browInnerUp+0.225*(browOuterUpLeft+browOuterUpRight)"
        a_expr = f"clamp((1.0-pow(1.0+1.6*({u_str}),-2.0))/0.852071,0.0,1.0)*(1.0-0.65*max(browDownLeft,browDownRight))"
        s_expr = "clamp(0.60*max(browDownLeft,browDownRight),0.0,1.0)"
        inputs = ["browInnerUp", "browOuterUpLeft", "browOuterUpRight", "browDownLeft", "browDownRight"]
    elif rid == "02_glabella":
        bd = "(0.20*(browDownLeft+browDownRight)+0.60*min(browDownLeft,browDownRight))"
        raise_ctrl = "max(browInnerUp,0.5*(browOuterUpLeft+browOuterUpRight))"
        a_expr = f"pow(clamp({bd}*(1.0-0.75*{raise_ctrl}),0.0,1.0),0.85)"
        s_expr = "clamp(0.80*browInnerUp+0.15*(browOuterUpLeft+browOuterUpRight),0.0,1.0)"
        inputs = ["browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight"]
    elif rid == "03_nasal_bridge":
        u_str = "0.45*max(noseSneerLeft,noseSneerRight)+0.35*min(browDownLeft,browDownRight)+0.10*(eyeSquintLeft+eyeSquintRight)"
        a_expr = f"smoothstep(0.0,1.0,min(1.0,{u_str}))*(1.0-0.40*browInnerUp)"
        s_expr = "clamp(0.60*browInnerUp,0.0,1.0)"
        inputs = ["noseSneerLeft", "noseSneerRight", "browDownLeft", "browDownRight", "eyeSquintLeft", "eyeSquintRight", "browInnerUp"]
    elif rid == "04_crows_feet":
        es, cs, ms, bo = f"eyeSquint{s}", f"cheekSquint{s}", f"mouthSmile{s}", f"browOuterUp{s}"
        u_str = f"0.55*{es}+0.32*{cs}+0.22*{ms}+0.18*{ms}*{cs}"
        a_expr = f"clamp((1.0-pow(1.0+1.5*({u_str}),-2.0))/0.84,0.0,1.0)*(1.0-0.25*{bo})"
        s_expr = f"clamp(0.50*{bo}+0.30*jawOpen,0.0,1.0)"
        inputs = [es, cs, ms, bo, "jawOpen"]
    elif rid == "05_lower_eyelid":
        es, cs, ms, eb = f"eyeSquint{s}", f"cheekSquint{s}", f"mouthSmile{s}", f"eyeBlink{s}"
        u_str = f"0.58*{es}+0.38*{cs}+0.16*{ms}+0.18*{ms}*{cs}+0.12*{eb}"
        a_expr = f"pow(clamp({u_str},0.0,1.0),0.90)"
        s_expr = f"clamp(0.40*jawOpen*(1.0-{es}),0.0,1.0)"
        inputs = [es, cs, ms, eb, "jawOpen"]
    elif rid == "06_bunny_lines":
        ns, cs, mu, ms = f"noseSneer{s}", f"cheekSquint{s}", f"mouthUpperUp{s}", f"mouthSmile{s}"
        u_str = f"0.72*{ns}+0.22*{cs}+0.18*{mu}+0.16*{ms}*{ns}"
        a_expr = f"clamp((1.0-pow(1.0+1.6*({u_str}),-2.0))/0.852071,0.0,1.0)"
        s_expr = "clamp(0.50*mouthPucker+0.30*jawOpen,0.0,1.0)"
        inputs = [ns, cs, mu, ms, "mouthPucker", "jawOpen"]
    elif rid == "07_nasolabial":
        ms, cs, ns, mu = f"mouthSmile{s}", f"cheekSquint{s}", f"noseSneer{s}", f"mouthUpperUp{s}"
        u_str = f"0.52*{ms}+0.32*{cs}+0.26*{ns}+0.22*{mu}+0.18*{ms}*{cs}"
        a_expr = f"clamp((1.0-pow(1.0+1.5*({u_str}),-2.0))/0.84,0.0,1.0)*(1.0-0.30*mouthPucker)"
        s_expr = "clamp(0.75*jawOpen+0.40*mouthPucker,0.0,1.0)"
        inputs = [ms, cs, ns, mu, "mouthPucker", "jawOpen"]
    elif rid == "08_perioral":
        u_str = "0.60*mouthPucker+0.35*mouthFunnel+0.125*(mouthPressLeft+mouthPressRight)"
        a_expr = f"clamp((1.0-pow(1.0+1.6*({u_str}),-2.0))/0.852071,0.0,1.0)*(1.0-0.175*(mouthSmileLeft+mouthSmileRight))"
        s_expr = "clamp(0.35*(mouthSmileLeft+mouthSmileRight)+0.20*(mouthStretchLeft+mouthStretchRight),0.0,1.0)"
        inputs = ["mouthPucker", "mouthFunnel", "mouthPressLeft", "mouthPressRight", "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight"]
    elif rid == "09_chin_dimpling":
        u_str = "0.55*mouthShrugLower+0.175*(mouthPressLeft+mouthPressRight)+0.25*mouthClose+0.20*mouthPucker"
        a_expr = f"clamp((1.0-pow(1.0+1.5*({u_str}),-2.0))/0.84,0.0,1.0)*(1.0-0.55*jawOpen)"
        s_expr = "clamp(0.80*jawOpen+0.15*(mouthLowerDownLeft+mouthLowerDownRight),0.0,1.0)"
        inputs = ["mouthShrugLower", "mouthPressLeft", "mouthPressRight", "mouthClose", "mouthPucker", "jawOpen", "mouthLowerDownLeft", "mouthLowerDownRight"]
    elif rid == "10_labiomental":
        u_str = "0.225*(mouthPressLeft+mouthPressRight)+0.40*mouthShrugLower+0.30*mouthClose+0.10*(mouthFrownLeft+mouthFrownRight)"
        a_expr = f"clamp((1.0-pow(1.0+1.5*({u_str}),-2.0))/0.84,0.0,1.0)*(1.0-0.50*jawOpen)"
        s_expr = "clamp(0.85*jawOpen,0.0,1.0)"
        inputs = ["mouthPressLeft", "mouthPressRight", "mouthShrugLower", "mouthClose", "mouthFrownLeft", "mouthFrownRight", "jawOpen"]
    else:
        raise KeyError(f"Unknown region_id: {rid}")

    return {
        "activation_expr": a_expr,
        "stretch_expr": s_expr,
        "arkit_inputs": inputs,
    }


def build_driver_definitions(
    calibration: dict[str, dict[str, float]] | None = None,
    disp_scales: dict[str, float] | None = None,
) -> dict:
    """Build complete Stage-1 Simple-Expression and Stage-2 temporal driver JSON dict."""
    channels_out: dict[str, dict] = {}
    for ch in WRINKLE_CHANNELS:
        spec = REGION_BY_CHANNEL[ch]
        cal = (calibration or {}).get(ch, {})
        c_start = float(cal.get("c_start", spec.default_c_start))
        c_full = float(cal.get("c_full", spec.default_c_full))
        c_ref = float(cal.get("c_ref", max(c_full / 0.90, 1e-4)))
        disp_amp_m = float((disp_scales or {}).get(ch, spec.disp_amp_m))

        formulas = _channel_driver_formulas(ch)
        comp_driver_expr = f"smoothstep({c_start:.6f},{c_full:.6f},{c_ref:.6f}*A)*A"

        for expr_key in ("activation_expr", "stretch_expr"):
            expr_str = str(formulas[expr_key])
            if "^" in expr_str:
                raise ValueError(f"Disallowed '^' operator in {ch}.{expr_key}: {expr_str}")
            if len(expr_str) >= 255:
                raise ValueError(f"Driver expression too long ({len(expr_str)} >= 255) for {ch}.{expr_key}")

        side = "L" if ch.endswith("_L") else ("R" if ch.endswith("_R") else "mid")
        channels_out[ch] = {
            "channel": ch,
            "region_id": spec.region_id,
            "side": side,
            "activation_prop": f"A_{ch}",
            "raw_comp_prop": f"raw_w_{ch}",
            "raw_stretch_prop": f"raw_s_{ch}",
            "comp_prop": f"w_{ch}",
            "stretch_prop": f"s_{ch}",
            "low_freq_shape_key": f"WrinkleLow_{ch}",
            "displace_modifier": f"WrinkleDisp_{ch}",
            "mask_file": f"masks/mask_{ch}.png",
            "disp_file": f"textures/disp_{ch}.png",
            "disp_amp_m": round(disp_amp_m, 6),
            "low_freq_amp_m": round(spec.low_freq_amp_m, 6),
            "roughness_base": spec.roughness_base,
            "roughness_comp_delta": spec.roughness_comp_delta,
            "cavity_strength": spec.cavity_strength,
            "c_start": round(c_start, 6),
            "c_full": round(c_full, 6),
            "c_ref": round(c_ref, 6),
            "c_p20": float(cal.get("c_p20", 0.0)),
            "c_p90": float(cal.get("c_p90", c_ref)),
            "activation_expr": formulas["activation_expr"],
            "comp_vars": ["A"],
            "comp_driver_expr": comp_driver_expr,
            "stretch_expr": formulas["stretch_expr"],
            "proxy_comp_expr": "raw_w",
            "proxy_stretch_expr": "raw_s",
            "arkit_inputs": formulas["arkit_inputs"],
        }

    if __package__:
        from . import facial_anatomy
    else:
        import facial_anatomy

    return {
        "version": 2,
        "temporal": {
            "tau_attack": TAU_ATTACK_DEFAULT,
            "tau_release": TAU_RELEASE_DEFAULT,
            "default_temporal_enabled": 0,
            "proxy_flag": "temporal_enabled",
        },
        "blender_simple_expression_rules": {
            "no_caret_operator": True,
            "max_length": 254,
            "allowed_functions": ["smoothstep", "clamp", "pow", "min", "max", "sqrt"],
        },
        "mask_pack_layout": [list(row) for row in MASK_PACK_LAYOUT],
        "channels": channels_out,
        "pose_correctives": facial_anatomy.build_psd_driver_definitions(),
    }


def evaluate_driver_expressions(
    driver_defs: dict,
    arkit_values: dict[str, float],
) -> dict[str, dict[str, float]]:
    """Pure-Python evaluator matching Blender 4.3.2 Simple-Expression driver semantics."""
    ns_funcs = {
        "smoothstep": lambda e0, e1, x: float(_smoothstep(e0, e1, x)),
        "clamp": lambda x, lo=0.0, hi=1.0: float(np.clip(x, lo, hi)),
        "pow": lambda x, p: float(math.pow(max(0.0, float(x)), float(p))),
        "min": min,
        "max": max,
        "sqrt": lambda x: math.sqrt(max(0.0, float(x))),
    }
    out: dict[str, dict[str, float]] = {}
    for ch, cfg in driver_defs["channels"].items():
        env = {k: float(arkit_values.get(k, 0.0)) for k in cfg["arkit_inputs"]}
        a_val = float(eval(cfg["activation_expr"], {"__builtins__": {}}, {**ns_funcs, **env}))
        w_val = float(eval(cfg["comp_driver_expr"], {"__builtins__": {}}, {**ns_funcs, "A": a_val}))
        s_val = float(eval(cfg["stretch_expr"], {"__builtins__": {}}, {**ns_funcs, **env}))
        out[ch] = {"A": a_val, "raw_w": w_val, "raw_s": s_val}
    return out


# ---------------------------------------------------------------------------
# 10. GLB Reader & Full Bundle Entrypoint
# ---------------------------------------------------------------------------

def _read_glb(glb_path: Path) -> tuple[dict, bytes]:
    raw = glb_path.read_bytes()
    magic, version, length, size, kind = struct.unpack_from("<4sIII4s", raw)
    if magic != b"glTF" or version != 2 or length != len(raw) or kind != b"JSON":
        raise ValueError(f"Invalid GLB file: {glb_path}")
    doc = json.loads(raw[20:20 + size])
    data = raw[size + 28:]
    return doc, data


def _read_accessor(doc: dict, data: bytes, idx: int) -> np.ndarray:
    acc = doc["accessors"][idx]
    bv = doc["bufferViews"][acc["bufferView"]]
    off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[acc["type"]]
    dtype = {5126: "<f4", 5125: "<u4", 5123: "<u2", 5121: "u1"}[acc["componentType"]]
    arr = np.frombuffer(data, dtype=dtype, count=acc["count"] * ncomp, offset=off).copy()
    return arr.reshape(-1, ncomp) if ncomp > 1 else arr


def _infer_skin_remap(doc: dict, data: bytes, ref: np.lib.npyio.NpzFile) -> np.ndarray:
    """Recover prim[0] -> native vertex index mapping from extras.gnm or GNM skin tris."""
    p0 = doc["meshes"][0]["primitives"][0]
    pos_idx = p0["attributes"]["POSITION"]
    pos = _read_accessor(doc, data, pos_idx)
    tris = _read_accessor(doc, data, p0["indices"]).reshape(-1, 3)

    gnm_meta = doc.get("extras", {}).get("gnm")
    if gnm_meta and "maps" in gnm_meta:
        maps = gnm_meta["maps"]
        bv_idx = maps.get(str(pos_idx), maps.get(pos_idx))
        if bv_idx is not None:
            bv = doc["bufferViews"][bv_idx]
            off = bv.get("byteOffset", 0)
            remap = np.frombuffer(data, dtype="<u2", count=len(pos), offset=off).copy()
            return remap.astype(np.int64)

    g_names = ref["vertex_group_names"].tolist()
    g_skin = ref["vertex_groups"][g_names.index("skin")] > 0.5
    native_skin_tris = ref["triangles"][g_skin[ref["triangles"]].all(1)]
    if tris.shape != native_skin_tris.shape:
        raise ValueError(f"prim[0] triangle count {tris.shape} does not match GNM skin {native_skin_tris.shape}")
    remap = np.full(len(pos), -1, dtype=np.int64)
    remap[tris] = native_skin_tris
    if np.any(remap < 0):
        raise ValueError("Failed to recover complete prim[0] -> native GNM vertex mapping")
    return remap


def _infer_atlas_resolution(doc: dict, data: bytes) -> tuple[int, int]:
    images = doc.get("images", [])
    if not images:
        return (2048, 2048)
    bv = doc["bufferViews"][images[0]["bufferView"]]
    off = bv.get("byteOffset", 0)
    raw_img = data[off:off + bv["byteLength"]]
    with Image.open(io.BytesIO(raw_img)) as im:
        return int(im.width), int(im.height)


def generate_wrinkle_bundle(
    rig_glb: Path,
    out_dir: Path,
    arkit_deltas: dict[str, np.ndarray] | None = None,
    head_npz: Path = HEAD,
    psd_deltas: dict[str, np.ndarray] | None = None,
    nasolabial_trajectories: dict[str, object] | None = None,
) -> dict:
    """Generate the complete multi-resolution wrinkle rig asset bundle from a fitted GLB."""
    rig_glb = Path(rig_glb)
    out_dir = Path(out_dir)
    head_npz = Path(head_npz)
    out_dir.mkdir(parents=True, exist_ok=True)

    if __package__:
        from . import arkit_rig, facial_anatomy
    else:
        import arkit_rig, facial_anatomy

    if arkit_deltas is None or psd_deltas is None or nasolabial_trajectories is None:
        enh_arkit, solved_psd, anat_info = arkit_rig.solve_anatomical_arkit_and_psd(
            head_npz, rig_glb=rig_glb
        )
        if arkit_deltas is None:
            arkit_deltas = enh_arkit
        if psd_deltas is None:
            psd_deltas = solved_psd
        if nasolabial_trajectories is None:
            nasolabial_trajectories = anat_info["nasolabial"]

    doc, data = _read_glb(rig_glb)
    p0 = doc["meshes"][0]["primitives"][0]
    v_rest_prim = _read_accessor(doc, data, p0["attributes"]["POSITION"]).astype(np.float64)
    uv_prim = _read_accessor(doc, data, p0["attributes"]["TEXCOORD_0"]).astype(np.float64)
    tris_prim = _read_accessor(doc, data, p0["indices"]).reshape(-1, 3).astype(np.int64)
    tex_w, tex_h = _infer_atlas_resolution(doc, data)

    with np.load(head_npz, allow_pickle=False) as ref:
        remap_prim = _infer_skin_remap(doc, data, ref)
        n_native = len(ref["template_vertex_positions"])
        template_pos_native = ref["template_vertex_positions"].astype(np.float64)
        template_pos_prim = template_pos_native[remap_prim]
        group_names = ref["vertex_group_names"].tolist()
        groups_prim = {
            name: ref["vertex_groups"][i, remap_prim] > 0.5
            for i, name in enumerate(group_names)
        }

    arkit_deltas_prim = {
        k: np.asarray(v, dtype=np.float64)[remap_prim]
        for k, v in arkit_deltas.items()
    }

    vertex_masks = build_region_masks(
        template_pos_prim,
        groups_prim,
        nasolabial_trajectories=nasolabial_trajectories,
        remap_prim=remap_prim,
    )
    calibration = calibrate_compression_thresholds(
        v_rest_prim, arkit_deltas_prim, tris_prim, vertex_masks
    )
    uv_cache = build_uv_grid_cache(
        v_rest_prim, template_pos_prim, tris_prim, uv_prim, tex_w, tex_h
    )
    island_mask = uv_cache["island_mask"]
    dil_cache = uv_cache["dilation_cache"]

    channel_bakes: dict[str, RegionBakeResult] = {}
    for idx, ch in enumerate(WRINKLE_CHANNELS):
        spec = REGION_BY_CHANNEL[ch]
        channel_bakes[ch] = synthesize_region_fields(
            channel=ch,
            spec=spec,
            v_rest=v_rest_prim,
            template_pos=template_pos_prim,
            tris=tris_prim,
            uv_grid_cache=uv_cache,
            arkit_deltas_prim=arkit_deltas_prim,
            vertex_mask=vertex_masks[ch],
            calibration_entry=calibration[ch],
            remap_prim=remap_prim,
            n_native=n_native,
            seed=1009 + idx * 197,
        )

    # Dilate masks and enforce strict sum_r M_r <= 1.0 even after uint16 rounding
    for ch in WRINKLE_CHANNELS:
        bake = channel_bakes[ch]
        bake.mask_uv = np.clip(
            dilate_uv_islands(bake.mask_uv, island_mask, 24, 0.0, dilation_cache=dil_cache),
            0.0, 1.0,
        )

    mask_sum = np.zeros((tex_h, tex_w), dtype=np.float64)
    for ch in WRINKLE_CHANNELS:
        mask_sum += channel_bakes[ch].mask_uv
    over = mask_sum > 0.9999
    if np.any(over):
        inv_sum = np.where(over, 0.9999 / np.maximum(mask_sum, 1e-12), 1.0)
        for ch in WRINKLE_CHANNELS:
            channel_bakes[ch].mask_uv = (channel_bakes[ch].mask_uv * inv_sum).astype(np.float32)

    sheen_uv = dilate_uv_islands(
        _rasterize_vertex_scalar(uv_cache, vertex_masks["sheen_mask"]),
        island_mask, 24, 0.0, dilation_cache=dil_cache,
    )
    sss_thin_uv = dilate_uv_islands(
        _rasterize_vertex_scalar(uv_cache, vertex_masks["sss_thin_mask"]),
        island_mask, 24, 0.72, dilation_cache=dil_cache,
    )

    masks_dir = out_dir / "masks"
    tex_dir = out_dir / "textures"
    keys_dir = out_dir / "shape_keys"
    drivers_dir = out_dir / "drivers"

    mask_files: dict[str, str] = {}
    disp_files: dict[str, str] = {}
    hf_comp_total = np.zeros((tex_h, tex_w), dtype=np.float32)
    hf_stretch_total = np.zeros((tex_h, tex_w), dtype=np.float32)
    cavity_total = np.zeros((tex_h, tex_w), dtype=np.float32)
    rough_total = np.zeros((tex_h, tex_w), dtype=np.float32)

    for ch in WRINKLE_CHANNELS:
        bake = channel_bakes[ch]
        d_dil = dilate_uv_islands(bake.disp_uv, island_mask, 24, 0.5, dilation_cache=dil_cache)

        m_rel = f"masks/mask_{ch}.png"
        d_rel = f"textures/disp_{ch}.png"
        _write_png16_gray(out_dir / m_rel, bake.mask_uv)
        _write_png16_gray(out_dir / d_rel, d_dil)
        mask_files[ch] = m_rel
        disp_files[ch] = d_rel

        hf_comp_total += bake.hf_comp_height_uv
        hf_stretch_total += bake.hf_stretch_height_uv
        cavity_total = np.maximum(cavity_total, bake.cavity_uv)
        rough_total = np.maximum(rough_total, bake.roughness_delta_uv)

    packed_files: list[str] = []
    mask_lookup = {ch: channel_bakes[ch].mask_uv for ch in WRINKLE_CHANNELS}
    mask_lookup["sheen_mask"] = sheen_uv
    mask_lookup["sss_thin_mask"] = sss_thin_uv
    for pack_idx, ch_names in enumerate(MASK_PACK_LAYOUT):
        rgba = np.stack([mask_lookup[name] for name in ch_names], axis=-1)
        p_rel = f"masks/masks_packed_{pack_idx}.png"
        _write_png16_rgba(out_dir / p_rel, rgba)
        packed_files.append(p_rel)

    active_any_mask = np.zeros((tex_h, tex_w), dtype=bool)
    for ch in WRINKLE_CHANNELS:
        active_any_mask |= channel_bakes[ch].mask_uv > 1e-3

    m_u = uv_cache["m_px_u_uv"]
    m_v = uv_cache["m_px_v_uv"]
    h_neutral = _synthesize_neutral_pores(uv_cache)

    n_neutral = dilate_uv_islands(
        _height_to_tangent_normal(h_neutral, m_u, m_v),
        island_mask, 24, (0.5, 0.5, 1.0), dilation_cache=dil_cache,
    )

    n_comp_raw = _height_to_tangent_normal(hf_comp_total, m_u, m_v)
    n_comp = np.where(active_any_mask[:, :, None], n_comp_raw, np.array([0.5, 0.5, 1.0], dtype=np.float32))

    n_stretch_raw = _height_to_tangent_normal(hf_stretch_total, m_u, m_v)
    n_stretch = np.where(active_any_mask[:, :, None], n_stretch_raw, np.array([0.5, 0.5, 1.0], dtype=np.float32))

    cav_dil = dilate_uv_islands(cavity_total, island_mask, 24, 0.0, dilation_cache=dil_cache)
    rough_dil = dilate_uv_islands(rough_total, island_mask, 24, 0.0, dilation_cache=dil_cache)

    _write_png16_rgb(tex_dir / "normal_neutral.png", n_neutral)
    _write_png16_rgb(tex_dir / "normal_compression.png", n_comp)
    _write_png16_rgb(tex_dir / "normal_stretch.png", n_stretch)
    _write_png16_gray(tex_dir / "cavity.png", cav_dil)
    _write_png16_gray(tex_dir / "roughness_delta.png", rough_dil)

    keys_dir.mkdir(parents=True, exist_ok=True)
    low_key_npz = keys_dir / "wrinkle_low_keys.npz"
    np.savez_compressed(
        low_key_npz,
        channels=np.asarray(WRINKLE_CHANNELS),
        remap_prim=remap_prim.astype(np.int32),
        prim_deltas=np.stack([channel_bakes[ch].low_freq_delta_prim for ch in WRINKLE_CHANNELS], axis=0),
        native_deltas=np.stack([channel_bakes[ch].low_freq_delta_native for ch in WRINKLE_CHANNELS], axis=0),
    )

    psd_key_npz = keys_dir / "pose_correctives.npz"
    psd_names = [spec.name for spec in facial_anatomy.POSE_CORRECTIVE_SPECS if spec.name in psd_deltas]
    psd_native_stack = np.stack(
        [np.asarray(psd_deltas[k], dtype=np.float32) for k in psd_names], axis=0
    )
    psd_prim_stack = psd_native_stack[:, remap_prim, :]
    np.savez_compressed(
        psd_key_npz,
        names=np.asarray(psd_names),
        remap_prim=remap_prim.astype(np.int32),
        prim_deltas=psd_prim_stack.astype(np.float32),
        native_deltas=psd_native_stack.astype(np.float32),
    )

    driver_defs = build_driver_definitions(calibration=calibration)
    drivers_dir.mkdir(parents=True, exist_ok=True)
    drivers_json = drivers_dir / "wrinkle_drivers.json"
    drivers_json.write_text(json.dumps(driver_defs, indent=2), encoding="utf-8")

    manifest = {
        "version": 2,
        "rig_glb": str(rig_glb),
        "head_npz": str(head_npz),
        "atlas_resolution": [tex_w, tex_h],
        "channels": list(WRINKLE_CHANNELS),
        "pose_correctives_list": psd_names,
        "masks": mask_files,
        "masks_packed": packed_files,
        "textures": {
            "displacement": disp_files,
            "normal_neutral": "textures/normal_neutral.png",
            "normal_compression": "textures/normal_compression.png",
            "normal_stretch": "textures/normal_stretch.png",
            "cavity": "textures/cavity.png",
            "roughness_delta": "textures/roughness_delta.png",
        },
        "shape_keys": "shape_keys/wrinkle_low_keys.npz",
        "pose_correctives": "shape_keys/pose_correctives.npz",
        "drivers": "drivers/wrinkle_drivers.json",
        "calibration": calibration,
        "crease_counts": {ch: channel_bakes[ch].crease_count for ch in WRINKLE_CHANNELS},
        "nasolabial_curvature_mm": {
            s: round(float(nasolabial_trajectories[s].curvature_offset_m * 1000.0), 3)
            for s in ("L", "R")
            if nasolabial_trajectories and s in nasolabial_trajectories
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
