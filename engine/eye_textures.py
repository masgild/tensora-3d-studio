"""Photorealistic ocular texture synthesis & eye-region skin artifact cleanup.

Generates:
1. Dedicated dual-eye 2048x1024 polar atlas (`left_eye` on left half u in [0, 0.5],
   `right_eye` on right half u in [0.5, 1.0]) built directly from native GNM
   `eye_interiors` polar UVs — completely decoupling eyeballs from frontal photo
   projection so rotating eyes never reveal duplicated irises or skin remnants.
2. High-resolution character-matched iris textures (radial stromal fibers, crypts,
   irregular collarette, pupillary ruff, soft organic limbal ring, peripheral
   contraction furrows, natural L/R asymmetry) + matching tangent-space normal map.
3. Realistic warm-ivory sclera with fine branching episcleral blood vessels,
   subtle medial/lateral conjunctival redness, and gentle peripheral transitions.
4. Non-destructive eye-region skin texture cleanup on the `GNM Head` atlas to
   remove projected eyelashes, dark rim halos, and eye-socket bleed.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from .eye_reconstruction import EyeAppearanceSample, OcularTopology, SingleEyeFit, load_ocular_topology


# Native GNM polar UV radii on eye_interiors (centered at (0.5, 0.5) in single-eye UV):
#   pupils  : [0.0000, 0.0499]
#   irises  : [0.0000, 0.1849]
#   scleras : [0.1912, 0.4608]
UV_PUPIL_R = 0.0505
UV_IRIS_R = 0.1855
UV_SCLERA_MAX_R = 0.4650


def dual_eye_uvs(topo: OcularTopology, eye_face_mask: np.ndarray) -> np.ndarray:
    """Build dual-eye atlas UVs for `eye_interiors` triangles from native GNM polar UVs.

    Left eye maps into [0.0, 0.5] x [0, 1]; right eye maps into [0.5, 1.0] x [0, 1].
    Each eye stays centered at (0.25, 0.5) or (0.75, 0.5) with radius scale 0.5 in U.
    """
    faces = topo.triangles[eye_face_mask]
    uv = topo.triangle_uvs[eye_face_mask].copy()  # (F, 3, 2)
    is_right = topo.groups["right_eye"][faces].all(1)
    # Scale u by 0.5 and offset right eye to [0.5, 1.0]
    uv[:, :, 0] = uv[:, :, 0] * 0.5 + np.where(is_right[:, None], 0.5, 0.0)
    return uv.astype(np.float32)


def _fbm_2d(h: int, w: int, rng: np.random.Generator, octaves: tuple[tuple[int, float], ...]) -> np.ndarray:
    """Fast multi-octave smooth value noise in [0, 1]."""
    acc = np.zeros((h, w), dtype=np.float32)
    wsum = 0.0
    for grid, amp in octaves:
        small = rng.random((grid, grid), dtype=np.float32)
        up = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        acc += up * amp
        wsum += amp
    acc /= max(wsum, 1e-6)
    return np.clip(acc, 0.0, 1.0)


def _angular_noise(theta: np.ndarray, freqs: list[tuple[int, float, float]]) -> np.ndarray:
    """Periodic 1D smooth angular signal over theta in [-pi, pi]."""
    out = np.zeros_like(theta, dtype=np.float32)
    for k, amp, phase in freqs:
        out += amp * np.sin(k * theta + phase)
    return out


def _draw_branching_vessels(
    size: int,
    rng: np.random.Generator,
    vascular_strength: float,
    sclera_base_r_px: float,
    iris_r_px: float,
    is_left: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate fine branching tortuous episcleral vessels (density map & normal height)."""
    vessel = np.zeros((size, size), dtype=np.float32)
    if vascular_strength <= 0.01:
        return vessel, vessel

    cx = cy = size * 0.5
    # Generate fine branching episcleral vessels visible inside the exposed medial & lateral scleral triangles
    # (in GNM polar UVs, visible medial/lateral sclera sits at r_uv ~ 0.195 .. 0.36!)
    n_trunks = int(round(24 + 18 * vascular_strength))
    for i in range(n_trunks):
        medial_side = (i % 3 != 0)
        # Concentrate vessels along the horizontal visible palpebral axis (0 & pi +/- 0.48 rad)
        base_angle = (math.pi if (is_left == medial_side) else 0.0) + rng.normal(0.0, 0.38)
        r_start = size * rng.uniform(0.32, 0.42)
        r_end = iris_r_px * rng.uniform(1.03, 1.24)
        steps = rng.integers(36, 62)
        thickness_root = rng.uniform(0.75, 1.55) * (size / 1024.0)
        intensity_root = rng.uniform(0.38, 0.82) * vascular_strength

        sx = cx + r_start * math.cos(base_angle)
        sy = cy + r_start * math.sin(base_angle)
        queue = [(sx, sy, base_angle + math.pi, (r_start - r_end) / steps, int(steps), thickness_root, intensity_root, 0)]

        while queue:
            px, py, heading, step_l, n_st, wid, inten, depth = queue.pop()
            pts = [(px, py)]
            cur_ang = heading
            for s in range(n_st):
                to_center = math.atan2(cy - py, cx - px)
                ang_diff = math.atan2(math.sin(to_center - cur_ang), math.cos(to_center - cur_ang))
                cur_ang += 0.10 * ang_diff + rng.normal(0.0, 0.24)
                px += math.cos(cur_ang) * step_l
                py += math.sin(cur_ang) * step_l
                dist = math.hypot(px - cx, py - cy)
                if dist < iris_r_px * 1.02 or dist > size * 0.47:
                    break
                pts.append((px, py))
                if depth < 2 and s > 4 and s < n_st - 4 and rng.random() < 0.11:
                    fork_sign = 1.0 if rng.random() < 0.5 else -1.0
                    fork_ang = cur_ang + fork_sign * rng.uniform(0.32, 0.78)
                    queue.append((
                        px, py, fork_ang, step_l * 0.82,
                        max(7, int((n_st - s) * rng.uniform(0.45, 0.82))),
                        max(0.42, wid * 0.60), inten * 0.70, depth + 1,
                    ))

            n_seg = len(pts) - 1
            for s in range(n_seg):
                frac = s / max(n_seg, 1)
                fade = ((1.0 - frac ** 1.35) * inten)
                w_px = max(1, int(round(wid * (1.0 - 0.62 * frac))))
                p0 = (int(round(pts[s][0])), int(round(pts[s][1])))
                p1 = (int(round(pts[s + 1][0])), int(round(pts[s + 1][1])))
                tmp = np.zeros_like(vessel)
                cv2.line(tmp, p0, p1, float(fade), thickness=w_px, lineType=cv2.LINE_AA)
                vessel = np.maximum(vessel, tmp)

    vessel_soft = cv2.GaussianBlur(vessel, (0, 0), sigmaX=1.05 * (size / 1024.0))
    vessel_sharp = cv2.GaussianBlur(vessel, (0, 0), sigmaX=0.40 * (size / 1024.0))
    vessel_final = np.clip(0.50 * vessel_sharp + 0.52 * vessel_soft, 0.0, 1.0)
    return vessel_final, vessel_soft


def _synthesize_single_eye_tile(
    size: int,
    appearance: EyeAppearanceSample,
    is_left: bool,
    seed: int,
    *,
    iris_detail: float = 1.0,
    iris_hue_shift: float = 0.0,
    iris_saturation: float = 1.0,
    sclera_vascular: float = 0.72,
    sclera_redness: float = 0.35,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize a high-resolution (size x size) single-eye RGB, normal, and height map.

    UV layout matches native GNM `eye_interiors` polar UVs centered at (0.5, 0.5):
      - r_uv <= 0.0505  : deep optical pupil aperture
      - r_uv <= 0.1855  : detailed photorealistic iris stroma + collarette + crypts + limbal ring
      - r_uv >  0.1855  : warm ivory sclera + episcleral blood vessels + conjunctival tint
    """
    rng = np.random.default_rng(seed)

    # Coordinate grids in UV space [0, 1] x [0, 1] (note: image row 0 is v=1 in glTF/OpenGL,
    # and our circle is symmetric about 0.5; keep +y = upward in eye space)
    u_lin = (np.arange(size, dtype=np.float32) + 0.5) / size
    v_lin = 1.0 - (np.arange(size, dtype=np.float32) + 0.5) / size
    uu, vv = np.meshgrid(u_lin, v_lin)
    dx = uu - 0.5
    dy = vv - 0.5
    r_uv = np.hypot(dx, dy)
    theta = np.arctan2(dy, dx)

    # Normalize iris radius: 0 at pupil boundary, 1 at outer limbus
    # Add subtle organic irregularity to pupil margin & collarette so never a sterile circle
    pupil_wobble = _angular_noise(
        theta,
        [(3, 0.012, rng.uniform(0, 6.28)), (5, 0.008, rng.uniform(0, 6.28)), (9, 0.005, rng.uniform(0, 6.28))],
    )
    r_pupil_edge = UV_PUPIL_R * (1.0 + pupil_wobble)
    r_iris_edge = UV_IRIS_R * (1.0 + 0.008 * _angular_noise(theta, [(2, 1.0, rng.uniform(0, 6.28)), (4, 0.5, rng.uniform(0, 6.28))]))

    u_iris = np.clip((r_uv - r_pupil_edge) / np.maximum(r_iris_edge - r_pupil_edge, 1e-5), 0.0, 1.25)

    # Collarette irregular zigzag ring around u ~ 0.30..0.38
    collarette_r = 0.33 + _angular_noise(
        theta,
        [
            (5, 0.032, rng.uniform(0, 6.28)),
            (8, 0.028, rng.uniform(0, 6.28)),
            (13, 0.022, rng.uniform(0, 6.28)),
            (21, 0.014, rng.uniform(0, 6.28)),
            (34, 0.008, rng.uniform(0, 6.28)),
        ],
    )

    # ---- Multi-scale organic meandering radial stromal fibers (NEVER a rigid starburst!) ----
    fbm_fine = _fbm_2d(size, size, rng, ((16, 0.45), (36, 0.35), (84, 0.20)))
    fbm_micro = _fbm_2d(size, size, rng, ((64, 0.50), (140, 0.35), (260, 0.15)))

    # Warp angle by spatial FBM so fibers meander and weave organically across each other
    warp1 = (fbm_fine - 0.5) * 0.22 * (0.35 + 0.65 * np.clip(u_iris, 0.0, 1.0))
    warp2 = (fbm_micro - 0.5) * 0.11
    th1 = theta + warp1
    th2 = theta - warp1 * 0.65 + warp2

    # Two overlapping stromal fiber layers (anterior & deeper trabecular fibers)
    def _fiber_layer(ang_field: np.ndarray, n_waves: int, base_seed: int) -> np.ndarray:
        frng = np.random.default_rng(base_seed)
        acc = np.zeros_like(ang_field, dtype=np.float32)
        for _ in range(n_waves):
            k = int(frng.integers(24, 145))
            ph = float(frng.uniform(0, 2.0 * math.pi))
            amp = float(frng.uniform(0.3, 1.0)) / (k ** 0.35)
            acc += amp * np.cos(k * ang_field + ph)
        acc = (acc - acc.mean()) / max(float(acc.std()), 1e-5)
        return np.clip(0.5 + 0.28 * acc, 0.0, 1.0)

    fibers_front = _fiber_layer(th1, 18, seed + 101)
    fibers_deep = _fiber_layer(th2, 16, seed + 202)
    # Sharpen ridges slightly for crisp collagen trabeculae
    fibers_front = np.power(np.clip(fibers_front, 0.0, 1.0), 0.85)
    stroma = 0.62 * fibers_front + 0.38 * fibers_deep

    # ---- Organic Iris Crypts (Fuchs' crypts — depressed openings in the anterior stroma) ----
    # Place 28..42 irregular diamond/teardrop crypts concentrated around & just outside collarette
    crypt_field = np.zeros((size, size), dtype=np.float32)
    n_crypts = int(rng.integers(28, 44))
    for _ in range(n_crypts):
        c_ang = rng.uniform(-math.pi, math.pi)
        c_u = rng.uniform(0.24, 0.78)
        c_r_len = rng.uniform(0.06, 0.16)
        c_a_wid = rng.uniform(0.045, 0.115)
        # Shortest angular distance
        da = np.arctan2(np.sin(th1 - c_ang), np.cos(th1 - c_ang))
        du = (u_iris - c_u) / c_r_len
        d_el = (du ** 2) + (da / c_a_wid) ** 2
        depth = float(rng.uniform(0.45, 0.95))
        crypt_field = np.maximum(crypt_field, depth * np.exp(-2.8 * d_el))
    # Modulate crypt edges by micro-noise so boundaries look fibrous
    crypt_field = np.clip(crypt_field * (0.65 + 0.70 * fbm_micro), 0.0, 1.0)

    # ---- Peripheral Contraction Furrows (subtle concentric dark arcs in outer ciliary zone) ----
    furrow_phase = 2.0 * math.pi * (u_iris * 5.2 + 0.18 * (fbm_fine - 0.5))
    furrow_wave = np.power(np.clip(0.5 - 0.5 * np.cos(furrow_phase), 0.0, 1.0), 4.0)
    furrow_env = np.clip((u_iris - 0.52) / 0.25, 0.0, 1.0) * np.clip((0.95 - u_iris) / 0.12, 0.0, 1.0)
    # Break furrows angularly so they form realistic partial arcs, not complete circles
    furrow_arc = np.clip(0.3 + 1.1 * (fbm_fine - 0.25), 0.0, 1.0)
    furrows = furrow_wave * furrow_env * furrow_arc

    # ---- Collarette Ridge & Pupillary Ruff ----
    collarette_dist = np.abs(u_iris - collarette_r)
    collarette_ridge = np.exp(-0.5 * (collarette_dist / 0.055) ** 2)
    pupillary_ruff = np.exp(-0.5 * (np.maximum(u_iris, 0.0) / 0.055) ** 2) * (0.65 + 0.35 * np.sin(38.0 * theta + 1.3 * fbm_micro))

    # ---- Pigment Spots / Iris Freckles (subtle natural asymmetry) ----
    freckle_field = np.zeros((size, size), dtype=np.float32)
    n_freckles = int(rng.integers(4, 11))
    for _ in range(n_freckles):
        f_ang = rng.uniform(-math.pi, math.pi)
        f_u = rng.uniform(0.32, 0.84)
        f_sz = rng.uniform(0.025, 0.06)
        da = np.arctan2(np.sin(theta - f_ang), np.cos(theta - f_ang))
        d2 = ((u_iris - f_u) / f_sz) ** 2 + (da / (f_sz * 1.4)) ** 2
        freckle_field = np.maximum(freckle_field, float(rng.uniform(0.25, 0.65)) * np.exp(-3.0 * d2))

    # ---- Apply optional hue shift & saturation modulation to reference character palette ----
    def _adjust_rgb(rgb: tuple[float, float, float]) -> np.ndarray:
        arr = np.array(rgb, dtype=np.float32)
        if abs(iris_hue_shift) > 1e-4 or abs(iris_saturation - 1.0) > 1e-4:
            px = np.clip(arr * 255.0, 0, 255).astype(np.uint8).reshape(1, 1, 3)
            hsv = cv2.cvtColor(px, cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[0, 0, 0] = (hsv[0, 0, 0] + iris_hue_shift * 0.5) % 180.0
            hsv[0, 0, 1] = np.clip(hsv[0, 0, 1] * iris_saturation, 0.0, 255.0)
            arr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).reshape(3).astype(np.float32) / 255.0
        return arr

    c_inner = _adjust_rgb(appearance.iris_inner_rgb)
    c_mid = _adjust_rgb(appearance.iris_mid_rgb)
    c_outer = _adjust_rgb(appearance.iris_outer_rgb)
    c_limbal = _adjust_rgb(appearance.iris_limbal_rgb)

    # Richer radial color architecture tailored to eye hue category (amber/hazel/blue/green/brown)
    if appearance.eye_hue_category in ("blue", "grey"):
        # Blue/grey eyes: rich living sapphire/steel-blue stroma, pale-gold collarette wisps & deep navy limbal ring
        c_mid = np.clip(c_mid * np.array([0.86, 0.95, 1.12], dtype=np.float32), 0.04, 0.92)
        c_outer = np.clip(c_outer * np.array([0.78, 0.88, 1.08], dtype=np.float32), 0.04, 0.88)
        c_limbal = np.clip(c_limbal * np.array([0.70, 0.82, 1.05], dtype=np.float32), 0.02, 0.55)
        c_collarette = np.clip(c_inner * np.array([1.14, 1.10, 0.94], dtype=np.float32), 0.0, 0.92)
        c_crypt = c_outer * np.array([0.42, 0.52, 0.68], dtype=np.float32)
        c_highlight = np.clip(c_mid * 1.32 + np.array([0.05, 0.08, 0.12], dtype=np.float32), 0.0, 0.94)
    elif appearance.eye_hue_category in ("green", "hazel"):
        c_collarette = np.clip(c_inner * np.array([1.22, 1.10, 0.80], dtype=np.float32), 0.0, 0.95)
        c_crypt = c_outer * np.array([0.52, 0.54, 0.45], dtype=np.float32)
        c_highlight = np.clip(c_mid * 1.35 + np.array([0.06, 0.08, 0.03], dtype=np.float32), 0.0, 0.95)
    else:
        # Brown / amber eyes: warm golden-ochre stromal ridges & deep espresso crypts
        c_collarette = np.clip(c_inner * np.array([1.24, 1.12, 0.92], dtype=np.float32), 0.0, 0.92)
        c_crypt = c_outer * np.array([0.46, 0.40, 0.36], dtype=np.float32)
        c_highlight = np.clip(c_mid * 1.34 + np.array([0.07, 0.045, 0.02], dtype=np.float32), 0.0, 0.92)

    # Smooth radial base interpolation: inner -> mid -> outer
    w_mid = np.clip((u_iris - 0.18) / 0.38, 0.0, 1.0)
    w_outer = np.clip((u_iris - 0.56) / 0.34, 0.0, 1.0)
    iris_col = (1.0 - w_mid)[:, :, None] * c_inner + w_mid[:, :, None] * c_mid
    iris_col = (1.0 - w_outer)[:, :, None] * iris_col + w_outer[:, :, None] * c_outer

    # Layer radial stromal fibers (organic translucent depth, avoiding harsh high-contrast etching)
    detail = float(np.clip(iris_detail * (0.68 + 0.44 * appearance.iris_contrast), 0.25, 1.35))
    fiber_hi = np.clip((stroma - 0.46) * 1.25 * detail, -0.36, 0.52)
    iris_col = iris_col * (1.0 + 0.44 * fiber_hi[:, :, None]) + np.maximum(fiber_hi, 0.0)[:, :, None] * 0.20 * (c_highlight - iris_col)
    iris_col = iris_col * (1.0 - 0.30 * collarette_ridge[:, :, None]) + collarette_ridge[:, :, None] * 0.36 * c_collarette
    # Deepen crypts
    iris_col = iris_col * (1.0 - 0.64 * detail * crypt_field[:, :, None]) + (0.64 * detail * crypt_field[:, :, None]) * c_crypt
    # Contraction furrows & pigment freckles
    iris_col *= (1.0 - 0.28 * detail * furrows[:, :, None])
    freckle_col = np.array([0.11, 0.06, 0.03], dtype=np.float32)
    iris_col = iris_col * (1.0 - 0.40 * freckle_field[:, :, None]) + (0.40 * freckle_field[:, :, None]) * freckle_col
    # Pupillary ruff (dark pigmented rim right around the pupil edge)
    ruff_col = np.array([0.015, 0.010, 0.008], dtype=np.float32)
    iris_col = iris_col * (1.0 - 0.72 * pupillary_ruff[:, :, None]) + (0.72 * pupillary_ruff[:, :, None]) * ruff_col

    # Soft organic limbal ring (feathered dark transition between u=0.76..1.03)
    limbal_env = np.clip((u_iris - 0.74) / 0.22, 0.0, 1.0) * (0.80 + 0.28 * fbm_fine)
    limbal_env = np.clip(limbal_env, 0.0, 0.94)
    iris_col = iris_col * (1.0 - limbal_env[:, :, None]) + limbal_env[:, :, None] * c_limbal

    # ---- Photorealistic Sclera (warm ivory + conjunctival blush + branching vessels) ----
    sclera_base = np.array(appearance.sclera_rgb, dtype=np.float32)
    sclera_var = (fbm_fine - 0.5) * 0.055 + (fbm_micro - 0.5) * 0.025
    sclera_col = np.broadcast_to(sclera_base, (size, size, 3)).copy()
    sclera_col *= (1.0 + sclera_var[:, :, None])

    # Soft peripheral conjunctival warmth / redness visible inside medial & lateral corners (r=0.20..0.34)
    r_sclera_norm = np.clip((r_uv - UV_IRIS_R * 1.02) / (0.33 - UV_IRIS_R), 0.0, 1.0)
    horiz_bias = np.power(np.abs(np.cos(theta)), 1.35)
    blush_strength = float(np.clip(sclera_redness, 0.0, 1.0)) * (0.08 + 0.52 * (r_sclera_norm ** 1.15) * (0.45 + 0.80 * horiz_bias))
    blush_col = np.array([0.84, 0.62, 0.60], dtype=np.float32)
    sclera_col = sclera_col * (1.0 - blush_strength[:, :, None]) + blush_strength[:, :, None] * blush_col

    # Translucent bluish-grey pericorneal limbal bevel right outside the iris
    limbus_halo = np.exp(-0.5 * ((r_uv - UV_IRIS_R * 1.05) / 0.022) ** 2)
    halo_tint = np.array([0.66, 0.71, 0.77], dtype=np.float32)
    sclera_col = sclera_col * (1.0 - 0.34 * limbus_halo[:, :, None]) + (0.34 * limbus_halo[:, :, None]) * halo_tint

    # Branching episcleral vessels (fine crimson capillaries visibly reaching into visible medial/lateral triangles!)
    vessels, vessels_soft = _draw_branching_vessels(
        size, rng, float(np.clip(sclera_vascular, 0.0, 1.0)), UV_SCLERA_MAX_R * size * 0.86, UV_IRIS_R * size * 1.04, is_left
    )
    vessel_rgb = np.array([0.68, 0.16, 0.16], dtype=np.float32)
    v_alpha = np.clip((vessels * 1.35 + vessels_soft * 0.45) * (0.58 + 0.38 * float(np.clip(sclera_redness, 0.0, 1.0))), 0.0, 0.82)
    sclera_col = sclera_col * (1.0 - v_alpha[:, :, None]) + v_alpha[:, :, None] * vessel_rgb

    # Subtle orbital-depth peripheral darkening far back on globe
    back_ao = np.clip((r_uv - 0.28) / 0.17, 0.0, 1.0)
    sclera_col *= (1.0 - 0.26 * back_ao[:, :, None])

    # ---- Composite Pupil -> Iris -> Sclera with feathered organic boundaries ----
    # Abyssal pure-black optical pupil aperture (posterior chamber absorbs ~99.9% of incident light)
    pupil_col = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    pupil_edge_w = np.clip((r_uv - (r_pupil_edge - 0.0022)) / 0.0052, 0.0, 1.0)
    pupil_edge_w = pupil_edge_w * pupil_edge_w * (3.0 - 2.0 * pupil_edge_w)

    # Wide organic feathered limbus transition (no painted-on hard circle edge!)
    limbus_t = np.clip((r_uv - (r_iris_edge - 0.011 + 0.004 * (fbm_fine - 0.5))) / 0.022, 0.0, 1.0)
    limbus_t = limbus_t * limbus_t * (3.0 - 2.0 * limbus_t)

    rgb = (1.0 - pupil_edge_w)[:, :, None] * pupil_col + pupil_edge_w[:, :, None] * iris_col
    rgb = (1.0 - limbus_t)[:, :, None] * rgb + limbus_t[:, :, None] * sclera_col
    rgb = np.clip(rgb, 0.0, 1.0)

    # ---- Construct Iris + Sclera Height & Tangent-Space Normal Map ----
    # Iris stromal height: fibers elevated, crypts & furrows recessed, collarette raised
    iris_height = (
        0.48 * stroma
        + 0.22 * collarette_ridge
        - 0.55 * crypt_field
        - 0.22 * furrows
        + 0.10 * pupillary_ruff
    ) * detail
    sclera_height = 0.08 * vessels_soft + 0.03 * (fbm_fine - 0.5)
    height = (1.0 - limbus_t) * pupil_edge_w * iris_height + limbus_t * sclera_height
    height = cv2.GaussianBlur(height.astype(np.float32), (0, 0), sigmaX=0.65 * (size / 1024.0))

    gx = cv2.Sobel(height, cv2.CV_32F, 1, 0, ksize=3) * 1.65
    gy = cv2.Sobel(height, cv2.CV_32F, 0, 1, ksize=3) * 1.65
    nz = np.ones_like(gx)
    inv_len = 1.0 / np.sqrt(gx * gx + gy * gy + nz * nz)
    normal_rgb = np.stack([
        (-gx * inv_len) * 0.5 + 0.5,
        (gy * inv_len) * 0.5 + 0.5,
        (nz * inv_len) * 0.5 + 0.5,
    ], axis=2)
    normal_rgb = np.clip(normal_rgb, 0.0, 1.0)

    return rgb, normal_rgb, height


def synthesize_eye_atlas(
    fits: dict[str, SingleEyeFit],
    tile_size: int = 1024,
    *,
    seed: int = 42,
    iris_detail: float = 1.0,
    iris_hue_shift: float = 0.0,
    iris_saturation: float = 1.0,
    sclera_vascular: float = 0.72,
    sclera_redness: float = 0.35,
) -> tuple[Image.Image, Image.Image]:
    """Synthesize dual-eye (2*tile_size x tile_size) RGB albedo and tangent normal atlases."""
    left_rgb, left_nrm, _ = _synthesize_single_eye_tile(
        tile_size,
        fits["left"].appearance,
        is_left=True,
        seed=seed + 11,
        iris_detail=iris_detail,
        iris_hue_shift=iris_hue_shift,
        iris_saturation=iris_saturation,
        sclera_vascular=sclera_vascular,
        sclera_redness=sclera_redness,
    )
    right_rgb, right_nrm, _ = _synthesize_single_eye_tile(
        tile_size,
        fits["right"].appearance,
        is_left=False,
        seed=seed + 97,
        iris_detail=iris_detail,
        iris_hue_shift=iris_hue_shift,
        iris_saturation=iris_saturation,
        sclera_vascular=sclera_vascular,
        sclera_redness=sclera_redness,
    )
    atlas_rgb = np.concatenate([left_rgb, right_rgb], axis=1)
    atlas_nrm = np.concatenate([left_nrm, right_nrm], axis=1)
    albedo_img = Image.fromarray(np.clip(atlas_rgb * 255.0, 0, 255).astype(np.uint8), mode="RGB")
    normal_img = Image.fromarray(np.clip(atlas_nrm * 255.0, 0, 255).astype(np.uint8), mode="RGB")
    return albedo_img, normal_img


def clean_eye_region_skin_texture(
    skin_image: Image.Image,
    topo: OcularTopology,
    *,
    strength: float = 0.85,
    skin_tri_uvs_gltf: np.ndarray | None = None,
    preserve_eyeliner: float = 0.0,
) -> tuple[Image.Image, dict[str, Any]]:
    """Clean photographic texture artifacts around the eye sockets & eyelid lashlines.

    Removes:
    - Duplicated projected eyelashes baked onto the upper/lower lid skin
    - Projected iris/catchlight/sclera bleed inside `eye_sockets`
    - Dark lash-band projection seams right along the lid margin
    Preserves the character's exact skin tone, eyelid crease shading, eyebrows, and identity.
    """
    if strength <= 0.01:
        return skin_image.copy(), {"cleaned_pixels": 0, "strength": 0.0}

    s = float(np.clip(strength, 0.0, 1.0))
    rgb = np.asarray(skin_image.convert("RGB"), dtype=np.uint8)
    h, w = rgb.shape[:2]

    g = topo.groups
    tris = topo.triangles
    skin_all_mask = g["skin"][tris].all(1)
    skin_tris = tris[skin_all_mask]
    # Use the actual GLB's glTF UVs (supports both 2048x2048 face.py and 2048x3072 portrait.py atlases!)
    if skin_tri_uvs_gltf is not None and len(skin_tri_uvs_gltf) == len(skin_tris):
        uv_skin = skin_tri_uvs_gltf
        is_gltf_v = True
    else:
        uv_skin = topo.triangle_uvs[skin_all_mask]
        is_gltf_v = False

    sock_local = g["eye_sockets"][skin_tris].any(1)
    rim_v = np.zeros(len(topo.template_mm), dtype=bool)
    for side in ("left", "right"):
        rim_v[topo.eyelid_rim_ordered[side]] = True
    rim_local = rim_v[skin_tris].any(1) & ~g["eye_sockets"][skin_tris].all(1)
    # Full pretarsal upper & lower eyelid projection zone where drawn photographic lashes bake!
    orb_local = (g["left_orbital_region"][skin_tris].any(1) | g["right_orbital_region"][skin_tris].any(1)) & ~sock_local

    sock_mask = np.zeros((h, w), dtype=np.uint8)
    rim_mask = np.zeros((h, w), dtype=np.uint8)
    orb_mask = np.zeros((h, w), dtype=np.uint8)

    def _fill_uv_tris(mask_img: np.ndarray, tri_sel: np.ndarray) -> None:
        tri_uvs = uv_skin[tri_sel]
        for tuv in tri_uvs:
            vy = tuv[:, 1] * h if is_gltf_v else (1.0 - tuv[:, 1]) * h
            pts = np.stack([tuv[:, 0] * w, vy], axis=1)
            cv2.fillConvexPoly(mask_img, np.round(pts).astype(np.int32), 255)

    _fill_uv_tris(sock_mask, sock_local)
    _fill_uv_tris(rim_mask, rim_local)
    _fill_uv_tris(orb_mask, orb_local)

    # Wide lash-projection search band covering both upper pretarsal lash streaks (~45-62px at 2048)
    # and lower projected lash hairs (~25-35px at 2048), strictly clipped inside orbital skin (never brows!)
    k_lash = max(13, int(round(w * 0.030)) | 1)
    k_ctx = max(21, int(round(w * 0.042)) | 1)
    rim_band = cv2.dilate(rim_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_lash, k_lash))) & orb_mask
    # Immediate tight lashline band (10px) where dense photographic lashes coalesce into dark blurred smears
    k_tight = max(5, int(round(w * 0.0085)) | 1)
    tight_band = cv2.dilate(rim_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_tight, k_tight))) & orb_mask
    # Outer clean periocular skin reference ring (outside socket & outside lash band)
    outer_ring = cv2.dilate(rim_band | sock_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_ctx, k_ctx)))
    ref_skin_mask = (outer_ring > 0) & (sock_mask == 0) & (rim_band == 0)

    out = rgb.astype(np.float32)

    # ---- Step A: Clean `eye_sockets` completely of projected iris/catchlight remnants ----
    if ref_skin_mask.sum() >= 30 and sock_mask.any():
        ref_px = out[ref_skin_mask]
        ref_med = np.median(ref_px, axis=0)
        waterline_col = np.array([
            min(245.0, ref_med[0] * 0.90 + 18.0),
            max(30.0, ref_med[1] * 0.78 + 4.0),
            max(28.0, ref_med[2] * 0.76 + 4.0),
        ], dtype=np.float32)
        inpaint_sock = cv2.inpaint(rgb, sock_mask, max(5, k_tight), cv2.INPAINT_TELEA).astype(np.float32)
        target_sock = 0.55 * inpaint_sock + 0.45 * waterline_col[None, None, :]
        sock_alpha = cv2.GaussianBlur((sock_mask > 0).astype(np.float32), (0, 0), sigmaX=1.6) * s
        out = out * (1.0 - sock_alpha[:, :, None]) + target_sock * sock_alpha[:, :, None]

    # ---- Step B: Clean drawn/projected photographic eyelashes across upper pretarsal & lower lid ----
    # Uses morphological Black-Hat filtering to isolate linear dark lash hairs & lash smears while
    # preserving smooth eyelid skin tone, eyeshadow gradients, and intentional cosmetic eyeliner!
    cleaned_px = int((sock_mask > 0).sum())
    if rim_band.any():
        out_u8 = np.clip(out, 0, 255).astype(np.uint8)
        luma = (0.299 * out[:, :, 0] + 0.587 * out[:, :, 1] + 0.114 * out[:, :, 2]).astype(np.float32)
        luma_u8 = np.clip(luma, 0, 255).astype(np.uint8)

        # Black-hat isolates thin dark hair strokes (projected upper/lower lashes) without touching smooth eyeshadow!
        bh_k = max(9, int(round(w * 0.011)) | 1)
        blackhat = cv2.morphologyEx(
            luma_u8,
            cv2.MORPH_BLACKHAT,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bh_k, bh_k)),
        ).astype(np.float32)

        # Broad local skin luminance estimate (large sigma ignores thin lash streaks)
        local_skin = cv2.GaussianBlur(out, (0, 0), sigmaX=max(11.0, w * 0.016))
        local_luma = 0.299 * local_skin[:, :, 0] + 0.587 * local_skin[:, :, 1] + 0.114 * local_skin[:, :, 2]

        liner_guard = float(np.clip(preserve_eyeliner, 0.0, 1.0))
        # Detect: (1) individual projected lash hairs via black-hat anywhere in rim_band,
        #         (2) coalesced dark lash smears inside tight_band,
        #         (3) bright sclera/catchlight bleed along the lid margin
        is_lash_hair = (rim_band > 0) & ((blackhat > 9.5) | (luma < local_luma - 13.0))
        is_tight_smear = (tight_band > 0) & (luma < local_luma - (9.0 + 8.0 * liner_guard))
        is_glint_bleed = (rim_band > 0) & (luma > local_luma + 24.0)

        artifact_bool = is_lash_hair | is_tight_smear | is_glint_bleed
        if liner_guard > 0.35:
            # Preserve ONLY the crisp narrow 3px cosmetic eyeliner core right at the rim edge;
            # still completely erase all upward-projected photographic lash hairs & lower lashes!
            core_liner = cv2.dilate(rim_mask, np.ones((3, 3), np.uint8), iterations=1) > 0
            artifact_bool = artifact_bool & ~(core_liner & (luma < 42.0))

        artifact_mask = (artifact_bool.astype(np.uint8)) * 255
        if artifact_mask.any():
            artifact_mask = cv2.dilate(artifact_mask, np.ones((3, 3), np.uint8), iterations=1)
            repaired = cv2.inpaint(out_u8, artifact_mask, max(6, k_tight), cv2.INPAINT_TELEA).astype(np.float32)
            # Synthesize subtle skin-pore micro-grain matching neighboring orbital skin so cleaned lids never look waxy!
            pore_ref = out - cv2.GaussianBlur(out, (0, 0), sigmaX=2.2)
            pore_std = float(np.std(pore_ref[ref_skin_mask])) if ref_skin_mask.sum() >= 30 else 2.2
            rng_p = np.random.default_rng(1337)
            grain = cv2.GaussianBlur(rng_p.normal(0.0, min(pore_std * 0.75, 3.2), (h, w)).astype(np.float32), (0, 0), sigmaX=0.9)
            repaired = np.clip(repaired + grain[:, :, None], 0.0, 255.0)
            keep_orig = 0.06 + 0.08 * liner_guard
            repaired_soft = (1.0 - keep_orig) * repaired + keep_orig * out
            art_alpha = cv2.GaussianBlur((artifact_mask > 0).astype(np.float32), (0, 0), sigmaX=1.6) * (0.96 * s)
            out = out * (1.0 - art_alpha[:, :, None]) + repaired_soft * art_alpha[:, :, None]
            cleaned_px += int((artifact_mask > 0).sum())

        # Second gentle pass on residual faint dark lash ghosts directly on the upper pretarsal lid
        out_u8_2 = np.clip(out, 0, 255).astype(np.uint8)
        luma2 = (0.299 * out[:, :, 0] + 0.587 * out[:, :, 1] + 0.114 * out[:, :, 2]).astype(np.float32)
        bh2 = cv2.morphologyEx(
            np.clip(luma2, 0, 255).astype(np.uint8),
            cv2.MORPH_BLACKHAT,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(7, bh_k - 2), max(7, bh_k - 2))),
        ).astype(np.float32)
        resid_mask = (((rim_band > 0) & (bh2 > 7.5)).astype(np.uint8)) * 255
        if resid_mask.any():
            resid_mask = cv2.dilate(resid_mask, np.ones((3, 3), np.uint8), iterations=1)
            rep2 = cv2.inpaint(out_u8_2, resid_mask, 5, cv2.INPAINT_TELEA).astype(np.float32)
            a2 = cv2.GaussianBlur((resid_mask > 0).astype(np.float32), (0, 0), sigmaX=1.2) * (0.88 * s)
            out = out * (1.0 - a2[:, :, None]) + rep2 * a2[:, :, None]
            cleaned_px += int((resid_mask > 0).sum())

    cleaned_img = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
    return cleaned_img, {"cleaned_pixels": cleaned_px, "strength": round(s, 3), "eyeliner_preserved": round(float(preserve_eyeliner), 3)}


def _adjust_atlas_iris_hsv(rgb_f: np.ndarray, hue_shift_deg: float, saturation: float) -> np.ndarray:
    """Apply optional hue/saturation adjustment strictly inside the iris annulus of a dual-eye atlas."""
    if abs(hue_shift_deg) < 0.5 and abs(saturation - 1.0) < 0.01:
        return rgb_f
    h, w = rgb_f.shape[:2]
    tile = h
    yy, xx = np.mgrid[0:tile, 0:tile].astype(np.float32)
    r = np.hypot((xx + 0.5) / tile - 0.5, (yy + 0.5) / tile - 0.5)
    # Smooth mask covering iris annulus [pupil .. limbus] without tinting sclera
    m_in = np.clip((r - (UV_PUPIL_R * 0.92)) / 0.012, 0.0, 1.0)
    m_out = 1.0 - np.clip((r - (UV_IRIS_R * 1.02)) / 0.018, 0.0, 1.0)
    iris_m = (m_in * m_out).astype(np.float32)
    out = rgb_f.copy()
    for half in range(2):
        x0 = half * tile
        patch = out[:, x0 : x0 + tile, :]
        hsv = cv2.cvtColor(np.clip(patch * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 0] = (hsv[:, :, 0] + hue_shift_deg * 0.5) % 180.0
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * saturation, 0.0, 255.0)
        adj = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32) / 255.0
        out[:, x0 : x0 + tile, :] = patch * (1.0 - iris_m[:, :, None]) + adj * iris_m[:, :, None]
    return out


def load_custom_eye_atlas(
    img_path: Path | str,
    *,
    tile_size: int = 1024,
    iris_hue_shift: float = 0.0,
    iris_saturation: float = 1.0,
) -> tuple[Image.Image, Image.Image, dict[str, Any]]:
    """Load a user-uploaded eye texture (2:1 dual-eye atlas OR 1:1 single-eye polar texture)
    and synthesize a matching tangent-space iris stromal normal map.

    Supported layouts:
    - 2:1 dual-eye polar atlas (e.g. 2048x1024): left half = left eye, right half = right eye.
    - 1:1 single-eye polar texture (e.g. 1024x1024): applied to left eye and mirrored horizontally for right eye.
    """
    src = Image.open(img_path).convert("RGB")
    sw, sh = src.size
    aspect = sw / max(sh, 1)
    tile = int(tile_size)

    if aspect >= 1.45:
        layout = "dual_eye"
        atlas_img = src.resize((tile * 2, tile), Image.LANCZOS)
    else:
        layout = "single_eye"
        left_tile = src.resize((tile, tile), Image.LANCZOS)
        right_tile = left_tile.transpose(Image.FLIP_LEFT_RIGHT)
        atlas_img = Image.new("RGB", (tile * 2, tile))
        atlas_img.paste(left_tile, (0, 0))
        atlas_img.paste(right_tile, (tile, 0))

    rgb_f = np.asarray(atlas_img, dtype=np.float32) / 255.0
    rgb_f = _adjust_atlas_iris_hsv(rgb_f, iris_hue_shift, iris_saturation)
    albedo_out = Image.fromarray(np.clip(rgb_f * 255.0, 0, 255).astype(np.uint8), mode="RGB")

    # Derive a crisp tangent-space normal map from high-frequency iris luminance relief
    yy, xx = np.mgrid[0:tile, 0:tile].astype(np.float32)
    r = np.hypot((xx + 0.5) / tile - 0.5, (yy + 0.5) / tile - 0.5)
    m_in = np.clip((r - (UV_PUPIL_R * 0.98)) / 0.014, 0.0, 1.0)
    m_out = 1.0 - np.clip((r - (UV_IRIS_R * 0.98)) / 0.016, 0.0, 1.0)
    iris_mask = m_in * m_out

    nrm_atlas = np.zeros((tile, tile * 2, 3), dtype=np.uint8)
    nrm_atlas[:, :, 0] = 128
    nrm_atlas[:, :, 1] = 128
    nrm_atlas[:, :, 2] = 255
    for half in range(2):
        x0 = half * tile
        patch = rgb_f[:, x0 : x0 + tile, :]
        luma = 0.299 * patch[:, :, 0] + 0.587 * patch[:, :, 1] + 0.114 * patch[:, :, 2]
        smooth = cv2.GaussianBlur(luma, (0, 0), sigmaX=max(1.2, tile / 320.0))
        gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3) * 2.2 * iris_mask
        gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3) * 2.2 * iris_mask
        nz = np.ones_like(gx, dtype=np.float32)
        inv_l = 1.0 / np.sqrt(gx * gx + gy * gy + nz * nz)
        nx, ny, nz = -gx * inv_l, -gy * inv_l, nz * inv_l
        nrm_atlas[:, x0 : x0 + tile, 0] = np.clip((nx * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
        nrm_atlas[:, x0 : x0 + tile, 1] = np.clip((ny * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
        nrm_atlas[:, x0 : x0 + tile, 2] = np.clip((nz * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)

    normal_out = Image.fromarray(nrm_atlas, mode="RGB")
    return albedo_out, normal_out, {"source_size": [sw, sh], "layout": layout, "atlas_size": [tile * 2, tile]}


def generate_sample_eye_assets(out_dir: Path | str, tile_size: int = 1024) -> tuple[Path, Path]:
    """Generate downloadable sample dual-eye polar texture PNG and annotated UV layout guide PNG."""
    from PIL import ImageDraw
    from .eye_reconstruction import EyeAppearanceSample, SingleEyeFit

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    app = EyeAppearanceSample(
        iris_inner_rgb=(0.44, 0.31, 0.16),
        iris_mid_rgb=(0.24, 0.34, 0.25),
        iris_outer_rgb=(0.15, 0.23, 0.19),
        iris_limbal_rgb=(0.06, 0.08, 0.08),
        sclera_rgb=(0.895, 0.878, 0.852),
        iris_contrast=0.68,
        eye_hue_category="hazel",
    )
    dummy = SingleEyeFit(
        side="left",
        rotation_center_mm=np.zeros(3),
        eyeball_radius_mm=12.0,
        cornea_radius_mm=7.8,
        cornea_apex_offset_mm=13.5,
        iris_radius_mm=5.85,
        neutral_pupil_radius_mm=1.8,
        optical_axis=np.array([0.0, 0.0, 1.0]),
        medial_canthus_mm=np.zeros(3),
        lateral_canthus_mm=np.zeros(3),
        palpebral_width_mm=30.0,
        palpebral_height_mm=10.5,
        canthal_tilt_deg=4.0,
        upper_iris_coverage=0.18,
        lower_iris_coverage=0.05,
        eyeball_projection_mm=9.0,
        upper_crease_height_mm=3.5,
        landmark_fit_error_px=0.0,
        iris_center_2d=(0.0, 0.0),
        iris_radius_px=0.0,
        pupil_center_2d=(0.0, 0.0),
        pupil_radius_px=0.0,
        appearance=app,
    )
    dummy_r = SingleEyeFit(**{**dummy.__dict__, "side": "right"})
    sample_img, _ = synthesize_eye_atlas({"left": dummy, "right": dummy_r}, tile_size=tile_size, seed=42)
    sample_p = out_path / "sample-eye-texture.png"
    sample_img.save(sample_p, format="PNG")

    # Build crisp annotated UV layout guide showing exact polar ring positions
    guide = sample_img.copy()
    draw = ImageDraw.Draw(guide)
    w, h = guide.size
    t = h
    # Vertical divider between Left Eye and Right Eye tiles
    draw.line([(t, 0), (t, h)], fill=(45, 190, 255), width=4)
    for half, title in ((0, "LEFT EYE (1024x1024)"), (1, "RIGHT EYE (1024x1024)")):
        cx, cy = half * t + t // 2, t // 2
        for rad_frac, col, lbl in (
            (UV_PUPIL_R, (255, 80, 80), "Pupil (r=5.0%)"),
            (UV_IRIS_R, (50, 235, 150), "Iris + Limbus (r=18.5%)"),
            (0.46, (60, 175, 255), "Visible Sclera (r=19%-46%)"),
        ):
            rr = int(round(rad_frac * t))
            draw.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), outline=col, width=3)
        draw.line([(cx - 14, cy), (cx + 14, cy)], fill=(255, 230, 80), width=2)
        draw.line([(cx, cy - 14), (cx, cy + 14)], fill=(255, 230, 80), width=2)
        # Clean header banner inside each tile
        draw.rectangle((half * t + 24, 24, half * t + 430, 134), fill=(18, 22, 28))
        draw.text((half * t + 38, 36), title, fill=(245, 248, 255))
        draw.text((half * t + 38, 60), "Red ring: Pupil (r = 5.0% / 51 px)", fill=(255, 115, 115))
        draw.text((half * t + 38, 82), "Green ring: Iris & Limbus (r = 18.5% / 189 px)", fill=(95, 245, 175))
        draw.text((half * t + 38, 104), "Blue ring: Sclera (r = 19% - 46%)", fill=(115, 200, 255))
    draw.rectangle((24, h - 68, w - 24, h - 22), fill=(18, 22, 28))
    draw.text(
        (40, h - 54),
        "TENSORA 3D EYE TEXTURE FORMAT: Upload 2:1 Dual-Eye Polar Atlas (2048x1024, L/R) OR 1:1 Single-Eye Polar PNG/JPG (1024x1024, auto-mirrored).",
        fill=(240, 244, 248),
    )
    guide_p = out_path / "sample-eye-uv-guide.png"
    guide.save(guide_p, format="PNG")
    return sample_p, guide_p
