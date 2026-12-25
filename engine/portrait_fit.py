"""High-likeness standalone GNM Head fitting: parametric identity + multi-view silhouette refinement.

Solves directly in GNM Head's native 253-component statistical identity space
using orthographic/weak-perspective multi-view cameras (eliminating close-up
pinhole perspective bloat), then applies a smooth biharmonic surface refinement
anchored to both 729 dense landmarks and measured frontal/lateral silhouettes
(including the jawline, submental curve, and neck).
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

if __package__:
    from .runtime import HEAD
else:
    from runtime import HEAD


def _ramp(x, a, b):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _fit_rigid_2d(src, dst, weights=None):
    """Weighted uniform-scale 2D similarity minimizing sum w * ||s * src @ R + t - dst||^2."""
    if weights is None:
        w = np.ones(len(src), dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
    w_sum = max(float(w.sum()), 1e-12)
    wn = w / w_sum
    ms = wn @ src
    md = wn @ dst
    a = src - ms
    b = dst - md
    u, s, vt = np.linalg.svd((a * wn[:, None]).T @ b)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1.0
        s[-1] *= -1.0
        r = u @ vt
    scale = float(s.sum() / max(float((wn[:, None] * (a ** 2)).sum()), 1e-12))
    trans = md - scale * (ms @ r)
    return scale, r, trans


def _fit_rigid_3d(src, dst, mask):
    """Uniform-scale 3D similarity aligning src[mask] -> dst[mask]."""
    a0, b0 = src[mask], dst[mask]
    ma, mb = a0.mean(0), b0.mean(0)
    a, b = a0 - ma, b0 - mb
    u, s, vt = np.linalg.svd(a.T @ b)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1.0
        s[-1] *= -1.0
        r = u @ vt
    sc = float(s.sum() / max(float((a ** 2).sum()), 1e-12))
    return (src - ma) @ r * sc + mb


def _extract_front_mask(bgr):
    """Extract clean foreground mask and smoothed left/right row bounds from a uniform-bg portrait."""
    h, w = bgr.shape[:2]
    b = max(2, min(h, w) // 100)
    border = np.vstack([
        bgr[:b].reshape(-1, 3),
        bgr[: int(0.68 * h), :b].reshape(-1, 3),
        bgr[: int(0.68 * h), -b:].reshape(-1, 3),
    ])
    bg = np.median(border, axis=0)
    spread = float(np.percentile(np.abs(border.astype(float) - bg).max(1), 85))
    if spread > 45.0:
        return None
    blur = cv2.GaussianBlur(bgr, (3, 3), 0)
    diff = np.abs(blur.astype(float) - bg).max(2)
    mask = (diff > max(10.0, spread * 1.45 + 4.0)).astype(np.uint8)
    k = max(3, round(h / 270) | 1)
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    )
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    contour = max(cnts, key=cv2.contourArea)
    _, top, _, height = cv2.boundingRect(contour)
    if height < max(110, h * 0.35) or top < 1 or cv2.contourArea(contour) < 0.08 * h * w:
        return None
    clean = np.zeros_like(mask)
    cv2.drawContours(clean, [contour], -1, 1, cv2.FILLED)
    valid_rows = clean.any(1)
    rows = np.column_stack((clean.argmax(1), w - 1 - clean[:, ::-1].argmax(1))).astype(np.float64)
    rows[~valid_rows] = np.nan
    v_idx = np.flatnonzero(valid_rows)
    rows[: v_idx[0]] = rows[v_idx[0]]
    rows[v_idx[-1] + 1 :] = rows[v_idx[-1]]
    rows = gaussian_filter1d(rows, max(0.8, h / 650.0), axis=0)
    return clean, rows, int(v_idx[0]), int(v_idx[-1])


def _silhouette_extrema(edges, pts2d, levels):
    """Exact horizontal scanline intersections (min & max X) with mesh edges in 2D image coords."""
    a, b = edges.T
    ya, yb = pts2d[a, 1], pts2d[b, 1]
    lo = np.searchsorted(levels, np.minimum(ya, yb))
    counts = np.searchsorted(levels, np.maximum(ya, yb)) - lo
    total = int(counts.sum())
    if total == 0:
        empty_f = np.empty(0, dtype=np.float64)
        empty_i = np.empty(0, dtype=np.int64)
        return empty_f, empty_i, empty_i, empty_i, empty_f
    hit = np.repeat(np.arange(len(edges)), counts)
    row = np.arange(total) - np.repeat(counts.cumsum() - counts - lo, counts)
    ai, bi = a[hit], b[hit]
    dy = pts2d[bi, 1] - pts2d[ai, 1]
    good = np.abs(dy) > 1e-8
    ai, bi, row, dy = ai[good], bi[good], row[good], dy[good]
    if len(row) == 0:
        empty_f = np.empty(0, dtype=np.float64)
        empty_i = np.empty(0, dtype=np.int64)
        return empty_f, empty_i, empty_i, empty_i, empty_f
    alpha = (levels[row] - pts2d[ai, 1]) / dy
    val = pts2d[ai, 0] + alpha * (pts2d[bi, 0] - pts2d[ai, 0])
    order = np.lexsort((val, row))
    cuts = np.flatnonzero(np.diff(row[order])) + 1
    first = order[np.r_[0, cuts]]
    last = order[np.r_[cuts - 1, len(order) - 1]]
    keep = np.column_stack((first, last)).ravel()
    return val[keep], row[keep], ai[keep], bi[keep], alpha[keep]


def _vertical_min_extrema(edges, pts2d, x_levels):
    """Exact vertical scanline lowest-Y (max image Y) intersections for submental under-chin contour."""
    a, b = edges.T
    xa, xb = pts2d[a, 0], pts2d[b, 0]
    lo = np.searchsorted(x_levels, np.minimum(xa, xb))
    counts = np.searchsorted(x_levels, np.maximum(xa, xb)) - lo
    total = int(counts.sum())
    if total == 0:
        empty_f = np.empty(0, dtype=np.float64)
        empty_i = np.empty(0, dtype=np.int64)
        return empty_f, empty_i, empty_i, empty_i, empty_f
    hit = np.repeat(np.arange(len(edges)), counts)
    col = np.arange(total) - np.repeat(counts.cumsum() - counts - lo, counts)
    ai, bi = a[hit], b[hit]
    dx = pts2d[bi, 0] - pts2d[ai, 0]
    good = np.abs(dx) > 1e-8
    ai, bi, col, dx = ai[good], bi[good], col[good], dx[good]
    if len(col) == 0:
        empty_f = np.empty(0, dtype=np.float64)
        empty_i = np.empty(0, dtype=np.int64)
        return empty_f, empty_i, empty_i, empty_i, empty_f
    alpha = (x_levels[col] - pts2d[ai, 0]) / dx
    val = pts2d[ai, 1] + alpha * (pts2d[bi, 1] - pts2d[ai, 1])
    order = np.lexsort((val, col))
    cuts = np.flatnonzero(np.diff(col[order])) + 1
    last = order[np.r_[cuts - 1, len(order) - 1]]
    return val[last], col[last], ai[last], bi[last], alpha[last]


def _side_cam_matrix(params, sign, base_scale):
    az, pitch, roll, ratio = params[:4]
    u = np.array([np.sin(az), 0.0, -sign * np.cos(az)], dtype=np.float64)
    rem = np.array([sign * np.cos(az), 0.0, np.sin(az)], dtype=np.float64)
    down = rem * np.sin(pitch) + np.array([0.0, -np.cos(pitch), 0.0], dtype=np.float64)
    ca, sa = np.cos(roll), np.sin(roll)
    return np.column_stack([u, down]) @ np.array([[ca, sa], [-sa, ca]]) * (ratio * base_scale)


def _fit_side_camera(verts, template, groups, ids, side_pts, side_sigma, slot, photo):
    """Fit a weak-perspective camera (3x2 matrix + 2D offset) aligning verts to side profile."""
    sign = 1.0 if slot == 2 else -1.0
    mask_img = photo[1]
    h, w = mask_img.shape
    near = template[ids, 0] * sign >= -5.0
    skin_eye = (groups["skin_exterior"] | groups["eyes"])[ids]
    inside = (side_pts >= 2.0).all(1) & (side_pts < [w - 2.0, h - 2.0]).all(1)
    use = near & skin_eye & inside
    if use.sum() < 40:
        return None
    eye_key = "left_eye" if slot == 2 else "right_eye"
    eye = groups[eye_key][ids]
    center = side_pts[eye].mean(0)
    anchor = verts[ids[eye]].mean(0)
    first_y = int(np.flatnonzero(mask_img.any(1))[0])
    base_scale = (center[1] - first_y) / max(float(verts[groups["skin_exterior"], 1].max() - anchor[1]), 20.0)
    if not (0.2 < base_scale < 50.0) or not np.isfinite(base_scale):
        return None
    p = verts[ids[use]] - anchor
    measured = side_pts[use] - center
    sig = side_sigma[use] if side_sigma is not None else np.full(use.sum(), 5.0)
    w_lm = 1.0 / np.sqrt(1.0 + (sig / (3.0 * base_scale)) ** 2)

    rows = np.column_stack((mask_img.argmax(1), w - 1 - mask_img[:, ::-1].argmax(1))).astype(np.float64)
    skin_no_ear = groups["skin_exterior"] & ~groups["ears"]
    local = verts[skin_no_ear] - anchor
    heights = verts[skin_no_ear, 1].max() - verts[skin_no_ear, 1]
    rear_idx = np.array([
        np.argmin(np.where(np.abs(heights - hh) < 3.0, local[:, 2], np.inf))
        for hh in np.arange(15.0, 145.0, 5.0)
    ])
    rear = local[rear_idx]
    rear_col = 1 if sign > 0 else 0

    def loss(v):
        mat = _side_cam_matrix(v, sign, base_scale)
        e = ((p @ mat - measured) / base_scale + v[4:]) * w_lm[:, None]
        q = rear @ mat + center + v[4:] * base_scale
        q_y = np.clip(q[:, 1], first_y, h - 1)
        side_err = (q[:, 0] - np.interp(q_y, np.arange(h), rows[:, rear_col])) / base_scale
        top_proj = (verts[skin_no_ear, 1].max() - anchor[1]) * mat[1, 1] + center[1] + v[5] * base_scale
        top_err = (top_proj - first_y) / base_scale
        return np.r_[
            e.ravel(),
            side_err * 0.60,
            top_err * 1.4,
            v[:3] * [30.0, 50.0, 40.0],
            (v[3] - 1.0) * 65.0,
            v[4:] * 1.5,
        ]

    res = least_squares(
        loss,
        [0.02, 0.0, 0.0, 1.0, 0.0, 0.0],
        loss="soft_l1",
        f_scale=2.5,
        bounds=([-0.22, -0.20, -0.20, 0.82, -10.0, -10.0], [0.30, 0.20, 0.20, 1.18, 10.0, 10.0]),
        max_nfev=40,
    )
    mat = _side_cam_matrix(res.x, sign, base_scale)
    offset = center + res.x[4:] * base_scale - anchor @ mat
    scale = float(np.linalg.norm(mat[:, 0]))
    return mat, offset, scale


def _project_front(verts, scale, rot, trans):
    xy = np.column_stack((verts[:, 0], -verts[:, 1]))
    return scale * (xy @ rot) + trans


def _build_skin_edges(tri, mask):
    faces = tri[mask[tri].all(1)]
    edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    return np.unique(edges, axis=0)


def _symmetric_delta(delta, mirror, skin_mask):
    out = delta.copy()
    m = mirror[skin_mask]
    d_a = delta[skin_mask]
    d_b = delta[m]
    out[skin_mask] = np.column_stack((
        0.5 * (d_a[:, 0] - d_b[:, 0]),
        0.5 * (d_a[:, 1] + d_b[:, 1]),
        0.5 * (d_a[:, 2] + d_b[:, 2]),
    ))
    return out


def _symmetrize_vertices(v, mirror, skin_mask):
    out = v.copy()
    m = mirror[skin_mask]
    a, b = v[skin_mask], v[m]
    out[skin_mask] = np.column_stack((
        0.5 * (a[:, 0] - b[:, 0]),
        0.5 * (a[:, 1] + b[:, 1]),
        0.5 * (a[:, 2] + b[:, 2]),
    ))
    return out


def _huber_weights(residuals, delta):
    a = np.abs(residuals)
    return np.where(a <= delta, 1.0, delta / np.maximum(a, 1e-12))


def _eyelash_mask(levels_s, proj_s, groups, scale_s):
    """Return weight in [0, 1] that zeroes out ONLY the protruding eyelash band on anterior profile."""
    sock_y = proj_s[groups["eye_sockets"], 1]
    lash_lo = float(sock_y.min()) - 1.6 * scale_s  # preserves concave nasion/radix right above lashes
    lash_hi = float(sock_y.max()) + 0.4 * scale_s  # preserves upper nasal bridge right below lashes
    above = _ramp(levels_s, lash_lo, lash_lo - 1.5 * scale_s)
    below = _ramp(levels_s, lash_hi, lash_hi + 1.5 * scale_s)
    return np.maximum(above, below)


def solve_standalone_head(head):
    """Fit native GNM Head vertices to front + optional side/back photos.

    Returns (vertices_metres, report_dict, front_cam_tuple) where
    front_cam_tuple = (scale, rot, trans) projects orthographic (x, -y) mm -> source.png px.
    """
    from t_face import indices, region_sets
    from profile_symmetry import select_side
    from identity import _protect

    with np.load(HEAD, allow_pickle=False) as ref:
        template_mm = ref["template_vertex_positions"].astype(np.float64) * 1000.0
        basis_mm = ref["vertex_identity_basis"].astype(np.float64) * 1000.0  # (253, N, 3)
        tri = ref["triangles"].astype(np.int32)
        mirror = ref["mirror_indices"].astype(np.int32)
        groups = dict(zip(ref["vertex_group_names"], ref["vertex_groups"] > 0.5))

    n_verts = len(template_mm)
    n_basis = len(basis_mm)
    ids = indices()
    regions = region_sets(groups)

    skin = groups["skin_exterior"]
    skin_no_ear = skin & ~groups["ears"]
    edges_skin = _build_skin_edges(tri, skin)
    edges_no_ear = _build_skin_edges(tri, skin_no_ear)
    obs_front = head.observed.astype(np.float64)

    front_sil = _extract_front_mask(head.front)

    side, profile_meta = select_side(head, template_mm)
    report = dict(
        method="gnm-parametric-silhouette",
        percent=int(head.percent),
        earDetail=bool(head.detail),
        profile=profile_meta,
    )

    if not (head.percent or head.detail):
        return (template_mm * 0.001).astype(np.float32), report, None
    if not head.percent:
        return (template_mm * 0.001).astype(np.float32), report, None

    # Identify exterior landmarks and regional weights for front
    skin_lm = skin[ids]
    face_core = (
        regions["orbital"] | regions["brow"] | regions["nose"] | regions["lips"] | regions["chin"]
    )[ids] & skin_lm
    face_contour = (
        regions["cheek"] | regions["zygomatic"] | regions["parotid"] | regions["temple"] | regions["forehead"]
    )[ids] & skin_lm
    ear_lm = groups["ears"][ids] & skin_lm
    other_skin_lm = skin_lm & ~(face_core | face_contour | ear_lm)

    h_f, w_f = head.front.shape[:2]
    in_front = (obs_front >= 2.0).all(1) & (obs_front < [w_f - 2.0, h_f - 2.0]).all(1)
    lm_w_front = np.zeros(len(ids), dtype=np.float64)
    lm_w_front[face_core & in_front] = 2.0
    lm_w_front[face_contour & in_front] = 1.7
    lm_w_front[ear_lm & in_front] = 2.0
    lm_w_front[other_skin_lm & in_front] = 0.65
    lm_w_front[regions["chin"][ids] & in_front] = 2.4
    lm_w_front[regions["parotid"][ids] & in_front] = 2.1
    lm_w_front[regions["lips"][ids] & in_front] = 3.8
    lm_w_front[regions["nose"][ids] & in_front] = 3.8

    # Prepare side silhouette data if side profile is selected
    side_photo = head.profiles.get(side) if side is not None else None
    side_pts = head.side_points.get(side) if side is not None else None
    side_sig = head.side_sigma.get(side) if side is not None else None
    side_rows = None
    if side_photo is not None:
        smask = side_photo[1]
        sh, sw = smask.shape
        s_idx = np.flatnonzero(smask.any(1))
        s_rows = np.column_stack((smask.argmax(1), sw - 1 - smask[:, ::-1].argmax(1))).astype(np.float64)
        s_rows[: s_idx[0]] = s_rows[s_idx[0]]
        s_rows[s_idx[-1] + 1 :] = s_rows[s_idx[-1]]
        s_rows = gaussian_filter1d(s_rows, max(0.8, sh / 650.0), axis=0)
        side_rows = (smask, s_rows, int(s_idx[0]), int(s_idx[-1]))

    # For 1-view (front-only) mode, build a realistic anatomical Z-depth anchor from
    # template + rigidly-aligned GNM monocular fit_one prediction so unobserved Z never drifts!
    z_anchor_idx = None
    z_anchor_target = None
    z_anchor_weights = None
    if side_photo is None:
        fit_v_mm = head.vertices.astype(np.float64) * 1000.0
        fit_aligned = _fit_rigid_3d(fit_v_mm, template_mm, skin_no_ear)
        # Keep natural orthognathic facial convexity AND full occipital depth behind the ears!
        z_blend = 0.72 * template_mm[:, 2] + 0.28 * fit_aligned[:, 2]
        # On posterior cranium & upper parietal vault, anchor strongly to full spherical occipital depth
        occ_m = _ramp(template_mm[:, 2], 20.0, -25.0) * _ramp(template_mm[:, 1], 195.0, 255.0)
        parietal_m = _ramp(template_mm[:, 1], 285.0, 340.0) * _ramp(template_mm[:, 2], 25.0, -30.0)
        z_blend = (1.0 - occ_m) * z_blend + occ_m * (template_mm[:, 2] - 4.0) - 3.0 * parietal_m
        eye_m = groups["eyes"]
        z_blend += float(template_mm[eye_m, 2].mean() - z_blend[eye_m].mean())
        cand_z = np.flatnonzero(skin_no_ear)
        step_z = max(1, len(cand_z) // 550)
        z_anchor_idx = cand_z[::step_z]
        z_anchor_target = z_blend[z_anchor_idx]
        z_anchor_weights = np.where(template_mm[z_anchor_idx, 2] < 10.0, 2.2, 1.4)

    # ------------------------------------------------------------------
    # STAGE 1: Parametric GNM Identity Fit (beta in R^253)
    # ------------------------------------------------------------------
    beta = np.zeros(n_basis, dtype=np.float64)
    B_flat = basis_mm.reshape(n_basis, -1)
    B_lm = basis_mm[:, ids, :]

    skin_idx = np.flatnonzero(skin & (template_mm[:, 0] > 3.0))
    step_sym = max(1, len(skin_idx) // 180)
    sym_a = skin_idx[::step_sym]
    sym_b = mirror[sym_a]
    B_sym_x = basis_mm[:, sym_a, 0] + basis_mm[:, sym_b, 0]
    B_sym_y = basis_mm[:, sym_a, 1] - basis_mm[:, sym_b, 1]
    B_sym_z = basis_mm[:, sym_a, 2] - basis_mm[:, sym_b, 2]
    G_sym = (B_sym_x @ B_sym_x.T + B_sym_y @ B_sym_y.T + B_sym_z @ B_sym_z.T) / max(len(sym_a), 1)

    front_cam = None
    side_cam = None
    valid_f = lm_w_front > 0

    for _ in range(10):
        verts = template_mm + (beta @ B_flat).reshape(n_verts, 3)

        v_xy = np.column_stack((verts[:, 0], -verts[:, 1]))
        scale_f, rot_f, trans_f = _fit_rigid_2d(v_xy[ids[valid_f]], obs_front[valid_f], lm_w_front[valid_f])
        front_cam = (scale_f, rot_f, trans_f)
        proj_f = _project_front(verts, scale_f, rot_f, trans_f)

        if side_pts is not None and side_photo is not None:
            sc = _fit_side_camera(verts, template_mm, groups, ids, side_pts, side_sig, side, side_photo)
            if sc is not None:
                side_cam = sc

        J_list, r_list, w_list = [], [], []

        # --- Term 1: Frontal 729 Landmarks ---
        res_f = (proj_f[ids[valid_f]] - obs_front[valid_f]) / scale_f
        hub_f = _huber_weights(np.linalg.norm(res_f, axis=1), 5.5)
        wf = lm_w_front[valid_f] * hub_f
        B_f_xy = np.stack((B_lm[:, valid_f, 0], -B_lm[:, valid_f, 1]), axis=-1)
        J_f = np.einsum("kmi,ij->mkj", B_f_xy, rot_f).transpose(0, 2, 1)
        J_list.append(J_f.reshape(-1, n_basis))
        r_list.append(res_f.ravel())
        w_list.append(np.repeat(wf, 2))

        # --- Term 2: Frontal Outer Silhouette ---
        if front_sil is not None:
            fg_f, rows_f, top_f, bot_f = front_sil
            chin_y_f = float(obs_front[groups["chin_region"][ids], 1].max())
            head_h_f = max(chin_y_f - top_f, 80.0)
            y_end_f = min(bot_f - 4, int(round(chin_y_f + 0.24 * head_h_f)))
            if (ear_lm & in_front).any():
                ear_y_lo = min(float(obs_front[ear_lm & in_front, 1].min()), float(proj_f[groups["ears"], 1].min())) - 3.0 * scale_f
                ear_y_hi = max(float(obs_front[ear_lm & in_front, 1].max()), float(proj_f[groups["ears"], 1].max())) + 3.0 * scale_f
            else:
                ear_y_lo = float(proj_f[groups["ears"], 1].min()) - 2.0 * scale_f
                ear_y_hi = float(proj_f[groups["ears"], 1].max()) + 2.0 * scale_f

            step_px = max(2.0, 2.2 * scale_f)
            levels_all = np.arange(top_f + 0.03 * head_h_f, y_end_f, step_px)
            outside_ear = (levels_all < ear_y_lo) | (levels_all > ear_y_hi)
            for lvl_sub, e_set, wt_base in (
                (levels_all[outside_ear], edges_no_ear, 2.4),
                (levels_all[~outside_ear], edges_skin, 1.3),
            ):
                if len(lvl_sub) < 4:
                    continue
                vals, rows_hit, ai, bi, alpha = _silhouette_extrema(e_set, proj_f, lvl_sub)
                if len(vals) == 0:
                    continue
                target_x = rows_f[np.rint(lvl_sub[rows_hit]).astype(int), np.arange(len(vals)) % 2]
                err_mm = (vals - target_x) / scale_f
                gate = _ramp(np.abs(err_mm), 32.0, 14.0)
                hub = _huber_weights(err_mm, 5.0)
                y_frac = (lvl_sub[rows_hit] - top_f) / head_h_f
                jaw_boost = np.where((y_frac >= 0.66) & (y_frac <= 1.15), 1.45, 1.0)
                w_sil = wt_base * jaw_boost * hub * (0.15 + 0.85 * gate)
                Ba_u = basis_mm[:, ai, 0] * rot_f[0, 0] - basis_mm[:, ai, 1] * rot_f[1, 0]
                Bb_u = basis_mm[:, bi, 0] * rot_f[0, 0] - basis_mm[:, bi, 1] * rot_f[1, 0]
                J_sil = ((1.0 - alpha)[None, :] * Ba_u + alpha[None, :] * Bb_u).T
                J_list.append(J_sil)
                r_list.append(err_mm)
                w_list.append(w_sil)

            top_v_idx = int(np.flatnonzero(skin_no_ear)[np.argmin(proj_f[skin_no_ear, 1])])
            top_err_mm = (proj_f[top_v_idx, 1] - top_f) / scale_f
            if abs(top_err_mm) < 25.0:
                J_top = (basis_mm[:, top_v_idx, 0] * rot_f[0, 1] - basis_mm[:, top_v_idx, 1] * rot_f[1, 1])[None, :]
                J_list.append(J_top)
                r_list.append(np.array([top_err_mm]))
                w_list.append(np.array([6.0]))

        # --- Term 3: Side Profile Landmarks + Side Silhouette (with eyelash masking!) ---
        if side_cam is not None and side_pts is not None and side_rows is not None:
            mat_s, off_s, scale_s = side_cam
            sign_s = 1.0 if side == 2 else -1.0
            proj_s = verts @ mat_s + off_s
            smask, s_rows, s_top, s_bot = side_rows
            sh, sw = smask.shape
            near_s = template_mm[ids, 0] * sign_s >= -6.0
            in_s = (side_pts >= 2.0).all(1) & (side_pts < [sw - 2.0, sh - 2.0]).all(1)
            use_s = near_s & skin_lm & in_s
            if use_s.any():
                res_s = (proj_s[ids[use_s]] - side_pts[use_s]) / scale_s
                sig_s = side_sig[use_s] if side_sig is not None else np.full(use_s.sum(), 5.0)
                ws = (1.3 / (1.0 + (sig_s / (3.0 * scale_s)) ** 2)) * _huber_weights(np.linalg.norm(res_s, axis=1), 5.0)
                mat_unit = mat_s / scale_s
                J_s = np.einsum("kmi,ij->mkj", B_lm[:, use_s, :], mat_unit).transpose(0, 2, 1)
                J_list.append(J_s.reshape(-1, n_basis))
                r_list.append(res_s.ravel())
                w_list.append(np.repeat(ws, 2))

            chin_y_s = float(proj_s[groups["chin_region"], 1].max())
            head_h_s = max(chin_y_s - s_top, 80.0)
            y_end_s = min(s_bot - 4, int(round(chin_y_s + 0.20 * head_h_s)))
            levels_s = np.arange(s_top + 0.03 * head_h_s, y_end_s, max(2.0, 2.2 * scale_s))
            vals_s, rows_s, ai_s, bi_s, alpha_s = _silhouette_extrema(edges_no_ear, proj_s, levels_s)
            if len(vals_s) > 0:
                target_sx = s_rows[np.rint(levels_s[rows_s]).astype(int), np.arange(len(vals_s)) % 2]
                err_smm = (vals_s - target_sx) / scale_s
                gate_s = _ramp(np.abs(err_smm), 30.0, 12.0)
                hub_s = _huber_weights(err_smm, 4.5)
                is_ant = (np.arange(len(vals_s)) % 2 == 0) if sign_s > 0 else (np.arange(len(vals_s)) % 2 == 1)
                lash_w = _eyelash_mask(levels_s[rows_s], proj_s, groups, scale_s)
                wt_s = np.where(is_ant, 2.6 * lash_w, 1.8) * hub_s * (0.15 + 0.85 * gate_s)
                u_axis = mat_s[:, 0] / scale_s
                Ba_su = np.einsum("kni,i->kn", basis_mm[:, ai_s, :], u_axis)
                Bb_su = np.einsum("kni,i->kn", basis_mm[:, bi_s, :], u_axis)
                J_ss = ((1.0 - alpha_s)[None, :] * Ba_su + alpha_s[None, :] * Bb_su).T
                J_list.append(J_ss)
                r_list.append(err_smm)
                w_list.append(wt_s)

            # Side crown apex anchor (prevents superior crown bulge!)
            top_sv = int(np.flatnonzero(skin_no_ear)[np.argmin(proj_s[skin_no_ear, 1])])
            top_serr = (proj_s[top_sv, 1] - s_top) / scale_s
            if abs(top_serr) < 25.0:
                v_axis = mat_s[:, 1] / scale_s
                J_stop = np.einsum("ki,i->k", basis_mm[:, top_sv, :], v_axis)[None, :]
                J_list.append(J_stop)
                r_list.append(np.array([top_serr]))
                w_list.append(np.array([5.5]))

            # Submental (under-chin) vertical scanline constraint
            chin_x_s = float(proj_s[groups["chin_region"], 0].min() if sign_s > 0 else proj_s[groups["chin_region"], 0].max())
            neck_y_idx = min(sh - 1, int(round(chin_y_s + 0.12 * head_h_s)))
            ant_col = 0 if sign_s > 0 else 1
            neck_x_s = float(s_rows[neck_y_idx, ant_col])
            x_lo_sub = min(chin_x_s, neck_x_s) + 3.0 * scale_s
            x_hi_sub = max(chin_x_s, neck_x_s) - 3.0 * scale_s
            if x_hi_sub > x_lo_sub + 6.0 * scale_s:
                x_lvls = np.arange(x_lo_sub, x_hi_sub, max(2.0, 2.5 * scale_s))
                sub_mask = skin_no_ear & (template_mm[:, 1] > 115.0) & (template_mm[:, 1] < 215.0) & (template_mm[:, 2] > 15.0)
                sub_edges = _build_skin_edges(tri, sub_mask)
                if len(sub_edges) > 0:
                    ys_sub, cols_s, ai_u, bi_u, alpha_u = _vertical_min_extrema(sub_edges, proj_s, x_lvls)
                    if len(ys_sub) > 0:
                        y_search_lo = max(0, int(round(chin_y_s - 0.12 * head_h_s)))
                        y_search_hi = min(sh - 1, int(round(chin_y_s + 0.18 * head_h_s)))
                        target_y_sub = np.full(len(ys_sub), np.nan)
                        for k_i, col_i in enumerate(cols_s):
                            xi = int(np.clip(round(x_lvls[col_i]), 0, sw - 1))
                            col_strip = smask[y_search_lo:y_search_hi, xi]
                            fg_ys = np.flatnonzero(col_strip > 0)
                            if len(fg_ys) > 0 and fg_ys[-1] < len(col_strip) - 2:
                                target_y_sub[k_i] = float(y_search_lo + fg_ys[-1])
                        ok_u = np.isfinite(target_y_sub)
                        if ok_u.any():
                            err_umm = (ys_sub[ok_u] - target_y_sub[ok_u]) / scale_s
                            hub_u = _huber_weights(err_umm, 4.0)
                            v_axis = mat_s[:, 1] / scale_s
                            Ba_v = np.einsum("kni,i->kn", basis_mm[:, ai_u[ok_u], :], v_axis)
                            Bb_v = np.einsum("kni,i->kn", basis_mm[:, bi_u[ok_u], :], v_axis)
                            J_sub = ((1.0 - alpha_u[ok_u])[None, :] * Ba_v + alpha_u[ok_u][None, :] * Bb_v).T
                            J_list.append(J_sub)
                            r_list.append(err_umm)
                            w_list.append(3.2 * hub_u)

        # --- Term 4: 1-View Anatomical Z-Depth Anchor (prevents prognathic witch-chin & midface collapse!) ---
        if side_cam is None and z_anchor_idx is not None:
            z_cur = verts[z_anchor_idx, 2]
            z_shift = float(np.mean(z_cur - z_anchor_target))
            err_z = (z_cur - z_shift) - z_anchor_target
            J_z = basis_mm[:, z_anchor_idx, 2].T
            J_z = J_z - J_z.mean(axis=0, keepdims=True)
            J_list.append(J_z)
            r_list.append(err_z)
            w_list.append(z_anchor_weights)

        J_all = np.vstack(J_list)
        r_all = np.concatenate(r_list)
        w_all = np.concatenate(w_list)

        if side_cam is not None:
            prior_diag = np.linspace(5.5, 22.0, n_basis)
            beta_cap = 4.5
        else:
            prior_diag = np.linspace(12.0, 42.0, n_basis)
            beta_cap = 3.8

        H_mat = (J_all.T * w_all) @ J_all + np.diag(prior_diag) + 4.0 * G_sym
        g_vec = (J_all.T * w_all) @ r_all + prior_diag * beta + 4.0 * (G_sym @ beta)
        step = -np.linalg.solve(H_mat + np.diag(0.025 * np.maximum(np.diag(H_mat), 1.0)), g_vec)
        beta = np.clip(beta + 0.85 * step, -beta_cap, beta_cap)

    v_id = template_mm + (beta @ B_flat).reshape(n_verts, 3)
    v_id_sym = _symmetrize_vertices(v_id, mirror, groups["skin"])
    ga, gb = groups["left_eye"], groups["right_eye"]
    ca, cb = v_id[ga].mean(0), v_id[gb].mean(0)
    cx, cy, cz = 0.5 * (ca[0] - cb[0]), 0.5 * (ca[1] + cb[1]), 0.5 * (ca[2] + cb[2])
    v_id_sym[ga] = v_id[ga] - ca + np.array([cx, cy, cz])
    v_id_sym[gb] = v_id[gb] - cb + np.array([-cx, cy, cz])
    v_id = v_id_sym

    # ------------------------------------------------------------------
    # STAGE 2: Smooth Biharmonic Non-Rigid Surface Refinement on v_id
    # ------------------------------------------------------------------
    tx, ty, tz = template_mm.T
    nasal_wall = groups["skin"] & (np.abs(tx) < 25.0) & (ty > 246.0) & (ty < 302.0) & (tz > 100.0)
    surface = skin | nasal_wall
    surf_tris = tri[surface[tri].all(1)]
    surf_edges = np.unique(np.sort(surf_tris[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
    ea, eb = surf_edges.T
    elen = np.linalg.norm(v_id[ea] - v_id[eb], axis=1)
    ew = 1.0 / np.clip(elen, 0.8, 7.0)
    adj = coo_matrix((ew, (ea, eb)), shape=(n_verts, n_verts)).tocsr()
    adj = adj + adj.T
    deg = np.maximum(adj.sum(1).A1, 1e-4)
    L = diags(deg) - adj
    L_norm = diags(1.0 / deg) @ L
    # Spatially adaptive thin-plate stiffness (smoothly ramped to avoid any glabella crease!):
    # - Stiffer on bald cranial dome (marble-smooth sphere, zero sagittal waviness)
    # - Crisper on midline nose tip/bridge/chin (captures concave bridge & upturned tip)
    # - Balanced on lips/glabella (prevents lip-seam micro-pinches and glabella ridge)
    # - Relaxed on lower neck flare (eliminates 1.12 trapezius excess)
    stiff = np.full(n_verts, 4.6, dtype=np.float64)
    cranial_w = _ramp(ty, 322.0, 358.0) * skin_no_ear
    stiff = stiff * (1.0 - cranial_w) + 7.6 * cranial_w
    nose_tip_w = (
        _ramp(np.abs(tx), 26.0, 12.0)
        * _ramp(ty, 245.0, 260.0) * (1.0 - _ramp(ty, 294.0, 310.0))
        * _ramp(tz, 102.0, 122.0)
    )
    stiff = stiff * (1.0 - nose_tip_w) + 1.35 * nose_tip_w
    lip_chin_w = (
        _ramp(np.abs(tx), 28.0, 14.0)
        * _ramp(ty, 180.0, 198.0) * (1.0 - _ramp(ty, 242.0, 254.0))
        * _ramp(tz, 95.0, 118.0)
    )
    stiff = stiff * (1.0 - lip_chin_w) + 2.35 * lip_chin_w
    low_neck_w = _ramp(ty, 162.0, 120.0) * skin_no_ear
    stiff = stiff * (1.0 - low_neck_w) + 1.45 * low_neck_w
    reg_full = (L_norm.T @ diags(stiff) @ L_norm + 0.10 * L).tocsr()
    live = np.flatnonzero(surface)
    reg_live = reg_full[live][:, live]

    # Pre-extract side outer contour for exact 2D (Y, Z) anterior midline & crown dome matching
    side_contour_pts = None
    if side_rows is not None:
        scnts, _ = cv2.findContours(side_rows[0], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if scnts:
            side_contour_pts = max(scnts, key=cv2.contourArea)[:, 0, :].astype(np.float64)

    v_cur = v_id.copy()
    for _ in range(8):
        v_xy = np.column_stack((v_cur[:, 0], -v_cur[:, 1]))
        scale_f, rot_f, trans_f = _fit_rigid_2d(v_xy[ids[valid_f]], obs_front[valid_f], lm_w_front[valid_f])
        front_cam = (scale_f, rot_f, trans_f)
        proj_f = _project_front(v_cur, scale_f, rot_f, trans_f)
        if side_pts is not None and side_photo is not None:
            sc = _fit_side_camera(v_cur, template_mm, groups, ids, side_pts, side_sig, side, side_photo)
            if sc is not None:
                side_cam = sc

        pin = np.zeros((3, n_verts), dtype=np.float64)
        rhs = np.zeros((3, n_verts), dtype=np.float64)

        # 2a. Frontal landmark constraints (X, Y)
        err_f_2d = (obs_front[valid_f] - proj_f[ids[valid_f]]) / scale_f
        delta_xy = err_f_2d @ rot_f.T
        delta_x = delta_xy[:, 0]
        delta_y = -delta_xy[:, 1]
        mag_f = np.hypot(delta_x, delta_y)
        hub_f = _huber_weights(mag_f, 4.0)
        cap_f = np.minimum(1.0, 6.0 / np.maximum(mag_f, 1e-8))
        feat_boost = np.where((regions["nose"] | regions["lips"])[ids[valid_f]], 1.45, 1.0)
        w_f = 0.76 * lm_w_front[valid_f] * feat_boost * hub_f
        vids = ids[valid_f]
        ok_s = surface[vids]
        np.add.at(pin[0], vids[ok_s], w_f[ok_s])
        np.add.at(rhs[0], vids[ok_s], w_f[ok_s] * delta_x[ok_s] * cap_f[ok_s])
        np.add.at(pin[1], vids[ok_s], w_f[ok_s])
        np.add.at(rhs[1], vids[ok_s], w_f[ok_s] * delta_y[ok_s] * cap_f[ok_s])

        # 2b. Frontal silhouette constraints (X + crown Y + 2D ear contour X&Y)
        if front_sil is not None:
            fg_f, rows_f, top_f, bot_f = front_sil
            chin_y_f = float(obs_front[groups["chin_region"][ids], 1].max())
            head_h_f = max(chin_y_f - top_f, 80.0)
            y_end_f = min(bot_f - 4, int(round(chin_y_f + 0.27 * head_h_f)))
            if (ear_lm & in_front).any():
                ear_y_lo = min(float(obs_front[ear_lm & in_front, 1].min()), float(proj_f[groups["ears"], 1].min())) - 3.5 * scale_f
                ear_y_hi = max(float(obs_front[ear_lm & in_front, 1].max()), float(proj_f[groups["ears"], 1].max())) + 3.5 * scale_f
            else:
                ear_y_lo = float(proj_f[groups["ears"], 1].min()) - 2.0 * scale_f
                ear_y_hi = float(proj_f[groups["ears"], 1].max()) + 2.0 * scale_f
            levels_all = np.arange(top_f + 0.025 * head_h_f, y_end_f, max(1.5, 1.6 * scale_f))
            outside_ear = (levels_all < ear_y_lo) | (levels_all > ear_y_hi)
            for lvl_sub, e_set, wt_base in (
                (levels_all[outside_ear], edges_no_ear, 2.3),
                (levels_all[~outside_ear], edges_skin, 1.85),
            ):
                if len(lvl_sub) < 4:
                    continue
                vals, rows_hit, ai, bi, alpha = _silhouette_extrema(e_set, proj_f, lvl_sub)
                if len(vals) == 0:
                    continue
                target_x = rows_f[np.rint(lvl_sub[rows_hit]).astype(int), np.arange(len(vals)) % 2]
                dx_mm = (target_x - vals) / scale_f
                if len(dx_mm) >= 6:
                    dx_mm = dx_mm.copy()
                    dx_mm[0::2] = gaussian_filter1d(dx_mm[0::2], 0.85, mode="nearest")
                    dx_mm[1::2] = gaussian_filter1d(dx_mm[1::2], 0.85, mode="nearest")
                gate = _ramp(np.abs(dx_mm), 26.0, 10.0)
                hub = _huber_weights(dx_mm, 4.0)
                dx_clamped = np.clip(dx_mm, -6.0, 6.0)
                y_frac_2 = (lvl_sub[rows_hit] - top_f) / head_h_f
                # Fade horizontal X pulls softly near the flat top of the skull dome (avoids faceted apex!)
                dome_fade = _ramp(y_frac_2, 0.02, 0.085)
                neck_boost = np.where(y_frac_2 >= 1.00, 4.8, 1.0)
                w_e = wt_base * dome_fade * neck_boost * hub * gate
                wa, wb = w_e * (1.0 - alpha), w_e * alpha
                np.add.at(pin[0], ai, wa)
                np.add.at(rhs[0], ai, wa * dx_clamped)
                np.add.at(pin[0], bi, wb)
                np.add.at(rhs[0], bi, wb * dx_clamped)

            # Explicit 2D ear rim contour matching (pulls superior helix & lobule in BOTH X and Y!)
            cnts_f, _ = cv2.findContours(fg_f, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if cnts_f:
                c_pts = max(cnts_f, key=cv2.contourArea)[:, 0, :].astype(np.float64)
                in_ear_band = (c_pts[:, 1] >= ear_y_lo - 6.0 * scale_f) & (c_pts[:, 1] <= ear_y_hi + 6.0 * scale_f)
                c_ear = c_pts[in_ear_band]
                if len(c_ear) >= 20:
                    ear_tree = cKDTree(c_ear)
                    ear_verts_all = np.flatnonzero(groups["ears"])
                    # Select outer-rim ear vertices (outermost 35% in |x| plus top/bottom helix/lobule)
                    for sign_lr in (-1.0, 1.0):
                        side_e = ear_verts_all[template_mm[ear_verts_all, 0] * sign_lr > 0.0]
                        if len(side_e) < 12:
                            continue
                        pe = proj_f[side_e]
                        # Bin along Y into 16 strips and pick the outermost vertex per strip
                        y_bins = np.linspace(pe[:, 1].min(), pe[:, 1].max(), 17)
                        rim_ids = []
                        for k_b in range(16):
                            in_b = (pe[:, 1] >= y_bins[k_b]) & (pe[:, 1] <= y_bins[k_b + 1] + 1e-4)
                            if not in_b.any():
                                continue
                            idx_b = np.flatnonzero(in_b)
                            # Left side in image has smaller X (sign_lr = -1 -> min X; sign_lr = +1 -> max X)
                            pick = idx_b[np.argmin(pe[idx_b, 0]) if sign_lr < 0 else np.argmax(pe[idx_b, 0])]
                            rim_ids.append(side_e[pick])
                        # Also include top-most and bottom-most ear vertices!
                        rim_ids.append(side_e[np.argmin(pe[:, 1])])
                        rim_ids.append(side_e[np.argmax(pe[:, 1])])
                        rim_ids = np.unique(rim_ids)
                        dists_e, near_e = ear_tree.query(proj_f[rim_ids])
                        d_mm = (c_ear[near_e] - proj_f[rim_ids]) / scale_f
                        d_3d = d_mm @ rot_f.T
                        dx_e = np.clip(d_3d[:, 0], -5.5, 5.5)
                        dy_e = np.clip(-d_3d[:, 1], -5.5, 5.5)
                        ok_e = (dists_e / scale_f) < 16.0
                        if ok_e.any():
                            we_r = 2.4 * _huber_weights(dists_e[ok_e] / scale_f, 4.0)
                            r_ok = rim_ids[ok_e]
                            np.add.at(pin[0], r_ok, we_r)
                            np.add.at(rhs[0], r_ok, we_r * dx_e[ok_e])
                            np.add.at(pin[1], r_ok, we_r)
                            np.add.at(rhs[1], r_ok, we_r * dy_e[ok_e])

            # Smooth crown apex Y alignment (no hard ring cutoff — keeps skull dome perfectly spherical!)
            top_v_y = float(v_cur[skin_no_ear, 1].max())
            crown_w = _ramp(v_cur[:, 1], top_v_y - 36.0, top_v_y) * skin_no_ear
            crown_ids = np.flatnonzero(crown_w > 0.02)
            if len(crown_ids):
                top_dy = float((proj_f[skin_no_ear, 1].min() - top_f) / scale_f)
                if abs(top_dy) < 20.0:
                    dy_c = np.clip(top_dy, -5.0, 5.0)
                    cw = 0.85 * crown_w[crown_ids]
                    np.add.at(pin[1], crown_ids, cw)
                    np.add.at(rhs[1], crown_ids, cw * dy_c)

        # 2c. Side profile landmarks + anterior/posterior/submental silhouettes (Y, Z)
        if side_cam is not None and side_pts is not None and side_rows is not None:
            mat_s, off_s, scale_s = side_cam
            sign_s = 1.0 if side == 2 else -1.0
            proj_s = v_cur @ mat_s + off_s
            smask, s_rows, s_top, s_bot = side_rows
            sh, sw = smask.shape
            near_s = template_mm[ids, 0] * sign_s >= -6.0
            in_s = (side_pts >= 2.0).all(1) & (side_pts < [sw - 2.0, sh - 2.0]).all(1)
            use_s = near_s & skin_lm & in_s
            if use_s.any():
                pinv_yz = np.linalg.pinv(mat_s[1:])
                err_s2 = side_pts[use_s] - proj_s[ids[use_s]]
                dyz = err_s2 @ pinv_yz
                sig_s = side_sig[use_s] if side_sig is not None else np.full(use_s.sum(), 5.0)
                w_s = 0.50 / (1.0 + (sig_s / (3.0 * scale_s)) ** 2)
                w_s *= _huber_weights(np.linalg.norm(dyz, axis=1), 4.0)
                dyz_c = np.clip(dyz, -5.0, 5.0)
                svids = ids[use_s]
                ok_sv = surface[svids]
                # On the midline anterior profile (|x| < 18mm), let the exact photographed side
                # silhouette govern Z instead of noisy edge_xxs landmarks!
                # Keep side ear landmarks light so ear_detail.refine handles exact ear geometry!
                mid_fade = _ramp(np.abs(template_mm[svids[ok_sv], 0]), 10.0, 24.0)
                is_ear_s = groups["ears"][svids[ok_sv]]
                ear_scale_s = np.where(is_ear_s, 0.45, 1.0)
                w_sz = w_s[ok_sv] * mid_fade * ear_scale_s
                w_sy = w_s[ok_sv] * np.where(is_ear_s, 0.45, 0.25)
                np.add.at(pin[2], svids[ok_sv], w_sz)
                np.add.at(rhs[2], svids[ok_sv], w_sz * dyz_c[ok_sv, 1])
                np.add.at(pin[1], svids[ok_sv], w_sy)
                np.add.at(rhs[1], svids[ok_sv], w_sy * dyz_c[ok_sv, 0])

            chin_y_s = float(proj_s[groups["chin_region"], 1].max())
            head_h_s = max(chin_y_s - s_top, 80.0)
            y_end_s = min(s_bot - 4, int(round(chin_y_s + 0.20 * head_h_s)))
            levels_s = np.arange(s_top + 0.025 * head_h_s, y_end_s, max(1.5, 1.6 * scale_s))
            vals_s, rows_s, ai_s, bi_s, alpha_s = _silhouette_extrema(edges_no_ear, proj_s, levels_s)
            if len(vals_s) > 0:
                target_sx = s_rows[np.rint(levels_s[rows_s]).astype(int), np.arange(len(vals_s)) % 2]
                du_mm = (target_sx - vals_s) / scale_s
                dz_mm = -sign_s * du_mm
                # Preserve sharp concave nasion, nasal tip & mentolabial details (sigma=0.6 on anterior)
                if len(dz_mm) >= 6:
                    dz_mm = dz_mm.copy()
                    ant_sl = slice(0, None, 2) if sign_s > 0 else slice(1, None, 2)
                    post_sl = slice(1, None, 2) if sign_s > 0 else slice(0, None, 2)
                    dz_mm[ant_sl] = gaussian_filter1d(dz_mm[ant_sl], 0.60, mode="nearest")
                    dz_mm[post_sl] = gaussian_filter1d(dz_mm[post_sl], 1.1, mode="nearest")
                gate_s = _ramp(np.abs(dz_mm), 26.0, 10.0)
                hub_s = _huber_weights(dz_mm, 4.0)
                dz_c = np.clip(dz_mm, -5.5, 5.5)
                is_ant = (np.arange(len(vals_s)) % 2 == 0) if sign_s > 0 else (np.arange(len(vals_s)) % 2 == 1)
                lash_w = _eyelash_mask(levels_s[rows_s], proj_s, groups, scale_s)
                # Smooth one-sided eyelash gate (no hard step!): inward radix pulls pass smoothly
                eff_lash = np.maximum(lash_w, _ramp(dz_mm, 0.2, -1.6))
                # Fade horizontal Z pulls near the very top of the skull dome (eliminates 11:30 faceted bump!)
                y_frac_s = (levels_s[rows_s] - s_top) / head_h_s
                dome_fade_s = _ramp(y_frac_s, 0.025, 0.095)
                lip_chin_lo = float(proj_s[groups["middle_brow_region"], 1].min()) - 4.0 * scale_s
                lip_chin_hi = chin_y_s + 4.0 * scale_s
                in_feature = (levels_s[rows_s] >= lip_chin_lo) & (levels_s[rows_s] <= lip_chin_hi)
                ant_wt = np.where(in_feature, 9.2, 2.8) * eff_lash * dome_fade_s
                nape_y_lo = float(proj_s[groups["ears"], 1].mean())
                in_nape = levels_s[rows_s] >= nape_y_lo
                post_wt = np.where(in_nape, 3.4, 2.2) * dome_fade_s
                w_se = np.where(is_ant, ant_wt, post_wt) * hub_s * gate_s
                wa, wb = w_se * (1.0 - alpha_s), w_se * alpha_s
                np.add.at(pin[2], ai_s, wa)
                np.add.at(rhs[2], ai_s, wa * dz_c)
                np.add.at(pin[2], bi_s, wb)
                np.add.at(rhs[2], bi_s, wb * dz_c)

            # Exact 2D (Y, Z) closest-point contour matching for:
            # 1) Anterior midline nose bridge/radix, upturned tip, columella, philtrum, lips & chin
            if side_contour_pts is not None:
                pinv_yz_c = np.linalg.pinv(mat_s[1:])
                mid_ant_m = (
                    skin_no_ear & (np.abs(tx) < 6.5) & (tz > 80.0)
                    & (ty > 180.0) & (ty < 316.0)
                )
                mid_ant_ids = np.flatnonzero(mid_ant_m)
                if len(mid_ant_ids) >= 8:
                    p_mid = proj_s[mid_ant_ids]
                    lash_mid = _eyelash_mask(p_mid[:, 1], proj_s, groups, scale_s)
                    # Keep only anterior side of photo contour in facial Y band
                    cx_ref = float(np.median(proj_s[groups["ears"], 0]))
                    ant_c_mask = (
                        (side_contour_pts[:, 1] >= p_mid[:, 1].min() - 10.0 * scale_s)
                        & (side_contour_pts[:, 1] <= p_mid[:, 1].max() + 10.0 * scale_s)
                        & ((side_contour_pts[:, 0] < cx_ref) if sign_s > 0 else (side_contour_pts[:, 0] > cx_ref))
                    )
                    c_ant = side_contour_pts[ant_c_mask]
                    if len(c_ant) >= 20:
                        d_ant, near_ant = cKDTree(c_ant).query(p_mid)
                        d_ant_mm = d_ant / scale_s
                        err_a2_all = c_ant[near_ant] - p_mid
                        dyz_all = err_a2_all @ pinv_yz_c
                        # Smooth one-sided eyelash gate: inward radix pulls pass smoothly without a crease!
                        eff_lash_m = np.maximum(lash_mid, _ramp(dyz_all[:, 1], 0.2, -1.6))
                        ok_a = (d_ant_mm < 10.0) & (eff_lash_m > 0.25)
                        if ok_a.any():
                            dyz_a = np.clip(dyz_all[ok_a], -5.2, 5.2)
                            w_a = 5.4 * eff_lash_m[ok_a] * _huber_weights(d_ant_mm[ok_a], 3.0)
                            a_ids = mid_ant_ids[ok_a]
                            np.add.at(pin[2], a_ids, w_a)
                            np.add.at(rhs[2], a_ids, w_a * dyz_a[:, 1])
                            # Apply Y correction strongly on nasal tip / columella / lips (captures upturned nose!)
                            is_nose_lip = (groups["nose_region"] | groups["upper_lip"] | groups["lower_lip"])[a_ids]
                            w_ay = w_a * np.where(is_nose_lip, 0.78, 0.25)
                            np.add.at(pin[1], a_ids, w_ay)
                            np.add.at(rhs[1], a_ids, w_ay * dyz_a[:, 0])

            # Smooth side crown apex Y alignment (spherical dome, zero flat ring)
            top_sv_y = float(v_cur[skin_no_ear, 1].max())
            crown_sw = _ramp(v_cur[:, 1], top_sv_y - 38.0, top_sv_y) * skin_no_ear
            crown_s_ids = np.flatnonzero(crown_sw > 0.02)
            if len(crown_s_ids):
                top_sdy = float((proj_s[skin_no_ear, 1].min() - s_top) / scale_s)
                if abs(top_sdy) < 20.0:
                    sdy_c = np.clip(top_sdy, -5.0, 5.0)
                    csw = 0.95 * crown_sw[crown_s_ids]
                    np.add.at(pin[1], crown_s_ids, csw)
                    np.add.at(rhs[1], crown_s_ids, csw * sdy_c)

            # Submental under-chin silhouette (Y)
            chin_x_s = float(proj_s[groups["chin_region"], 0].min() if sign_s > 0 else proj_s[groups["chin_region"], 0].max())
            neck_y_idx = min(sh - 1, int(round(chin_y_s + 0.12 * head_h_s)))
            ant_col = 0 if sign_s > 0 else 1
            neck_x_s = float(s_rows[neck_y_idx, ant_col])
            x_lo_sub = min(chin_x_s, neck_x_s) + 3.0 * scale_s
            x_hi_sub = max(chin_x_s, neck_x_s) - 3.0 * scale_s
            if x_hi_sub > x_lo_sub + 5.0 * scale_s:
                x_lvls = np.arange(x_lo_sub, x_hi_sub, max(1.5, 1.8 * scale_s))
                sub_mask = skin_no_ear & (template_mm[:, 1] > 115.0) & (template_mm[:, 1] < 215.0) & (template_mm[:, 2] > 15.0)
                sub_edges = _build_skin_edges(tri, sub_mask)
                if len(sub_edges) > 0:
                    ys_sub, cols_s, ai_u, bi_u, alpha_u = _vertical_min_extrema(sub_edges, proj_s, x_lvls)
                    if len(ys_sub) > 0:
                        y_search_lo = max(0, int(round(chin_y_s - 0.12 * head_h_s)))
                        y_search_hi = min(sh - 1, int(round(chin_y_s + 0.18 * head_h_s)))
                        target_y_sub = np.full(len(ys_sub), np.nan)
                        for k_i, col_i in enumerate(cols_s):
                            xi = int(np.clip(round(x_lvls[col_i]), 0, sw - 1))
                            col_strip = smask[y_search_lo:y_search_hi, xi]
                            fg_ys = np.flatnonzero(col_strip > 0)
                            if len(fg_ys) > 0 and fg_ys[-1] < len(col_strip) - 2:
                                target_y_sub[k_i] = float(y_search_lo + fg_ys[-1])
                        ok_u = np.isfinite(target_y_sub)
                        if ok_u.any():
                            dy_sub = -(target_y_sub[ok_u] - ys_sub[ok_u]) / scale_s
                            if len(dy_sub) >= 4:
                                dy_sub = gaussian_filter1d(dy_sub, 1.2, mode="nearest")
                            hub_u = _huber_weights(dy_sub, 4.0)
                            dy_c = np.clip(dy_sub, -5.5, 5.5)
                            w_ue = 2.4 * hub_u
                            wa, wb = w_ue * (1.0 - alpha_u[ok_u]), w_ue * alpha_u[ok_u]
                            np.add.at(pin[1], ai_u[ok_u], wa)
                            np.add.at(rhs[1], ai_u[ok_u], wa * dy_c)
                            np.add.at(pin[1], bi_u[ok_u], wb)
                            np.add.at(rhs[1], bi_u[ok_u], wb * dy_c)

        step_delta = np.zeros_like(v_cur)
        for k in range(3):
            if np.any(pin[k, live] > 0):
                A = reg_live + diags(0.004 + pin[k, live])
                step_delta[live, k] = spsolve(A, rhs[k, live])

        step_delta = _symmetric_delta(step_delta, mirror, surface)
        v_cur[live] += 0.72 * step_delta[live]

    # Smooth glabella, concave nasal radix & upper nasal-sidewall micro-polish
    # (gentle Laplacian on the delta v_cur - v_id removes any 1-ring step crease while preserving
    # the natural template nasal bridge curvature!)
    glab_pol = (
        _ramp(np.abs(tx), 22.0, 8.0)
        * _ramp(ty, 282.0, 290.0) * (1.0 - _ramp(ty, 329.0, 340.0))
        * _ramp(tz, 92.0, 112.0) * skin_no_ear
    )
    if np.any(glab_pol > 0.01):
        d_glab = v_cur - v_id
        for _ in range(5):
            avg_dg = (adj @ d_glab) / deg[:, None]
            d_glab += (0.45 * glab_pol)[:, None] * (avg_dg - d_glab)
        v_cur = v_id + d_glab

    # Gentle oral-fissure lip-seam micro-polish (eliminates any dark closed-lip micro-pinches in clay!)
    lip_pair = (groups["upper_lip"] | groups["lower_lip"]) & skin
    if lip_pair.any():
        # Identify vertices right along the closed oral parting (inner lip seam where upper & lower meet)
        u_l = groups["upper_lip"] & skin
        l_l = groups["lower_lip"] & skin
        seam_m = ((adj @ u_l.astype(float) > 0) & l_l) | ((adj @ l_l.astype(float) > 0) & u_l)
        seam_ring = ((adj @ seam_m.astype(float) > 0) | seam_m) & lip_pair
        if seam_ring.any():
            d_lip = v_cur - v_id
            w_lr = np.where(seam_m, 0.45, np.where(seam_ring, 0.22, 0.0))
            for _ in range(3):
                avg_l = (adj @ d_lip) / deg[:, None]
                d_lip += w_lr[:, None] * (avg_l - d_lip)
            v_cur = v_id + d_lip

    # Volume-preserving Taubin polish on bald cranial dome (eliminates any subtle sagittal faceting!)
    dome_pol = _ramp(ty, 325.0, 355.0) * skin_no_ear
    if np.any(dome_pol > 0.01):
        for _ in range(5):
            avg_d = (adj @ v_cur) / deg[:, None]
            v_cur += (0.42 * dome_pol)[:, None] * (avg_d - v_cur)
            avg_d = (adj @ v_cur) / deg[:, None]
            v_cur -= (0.44 * dome_pol)[:, None] * (avg_d - v_cur)
        # Re-anchor crown apex Y smoothly after Taubin (averaging front & side apex when both exist!)
        if front_sil is not None and front_cam is not None:
            proj_c = _project_front(v_cur, *front_cam)
            dy_apex = float((proj_c[skin_no_ear, 1].min() - front_sil[2]) / front_cam[0])
            if side_cam is not None and side_rows is not None:
                proj_sc = v_cur @ side_cam[0] + side_cam[1]
                dy_s = float((proj_sc[skin_no_ear, 1].min() - side_rows[2]) / side_cam[2])
                if abs(dy_s) < 8.0:
                    dy_apex = 0.65 * dy_apex + 0.35 * dy_s
            if abs(dy_apex) < 8.0:
                top_y_c = float(v_cur[skin_no_ear, 1].max())
                apex_w = _ramp(v_cur[:, 1], top_y_c - 42.0, top_y_c) * skin_no_ear
                v_cur[:, 1] += apex_w * dy_apex

    # Restore multi-scale crisp canonical ear cartilage relief (helix, antihelix, tragus, concha)
    # that thin-plate smoothing may have softened during macro ear-rim alignment!
    ear_m = groups["ears"] & skin
    if ear_m.any():
        t_sm = template_mm.copy()
        c_sm = v_cur.copy()
        for _ in range(10):
            t_sm[ear_m] = 0.45 * t_sm[ear_m] + 0.55 * ((adj @ t_sm)[ear_m] / deg[ear_m, None])
            c_sm[ear_m] = 0.45 * c_sm[ear_m] + 0.55 * ((adj @ c_sm)[ear_m] / deg[ear_m, None])
        ref_detail = template_mm[ear_m] - t_sm[ear_m]
        cur_detail = v_cur[ear_m] - c_sm[ear_m]
        # Fade relief restoration cleanly to 0 at the ear attachment boundary
        ear_interior = _ramp(np.abs(tx[ear_m]), 68.0, 76.0)
        v_cur[ear_m] += (1.28 * ear_interior)[:, None] * (ref_detail - cur_detail)

    # Gentle local Laplacian polish on interior lateral neck/upper SCM/submental skin (preserves X silhouette)
    lat_neck = skin_no_ear & (ty > 105.0) & (ty < 225.0) & (np.abs(tx) > 22.0) & (tz < 72.0)
    if lat_neck.any():
        ln_mask = (
            _ramp(ty, 105.0, 130.0) * _ramp(ty, 225.0, 195.0)
            * _ramp(np.abs(tx), 20.0, 36.0) * _ramp(tz, 74.0, 48.0) * skin_no_ear
        )
        d_neck = v_cur - v_id
        for _ in range(4):
            avg_d = (adj @ d_neck) / deg[:, None]
            d_neck[:, 1:] += (0.40 * ln_mask)[:, None] * (avg_d[:, 1:] - d_neck[:, 1:])
        v_cur = v_id + d_neck

    # When no side profile was given, keep the neck cylindrical by transferring
    # fractional X-narrowing of the neck mildly into Z around the neck centerline
    if side_cam is None:
        neck_m = skin & (ty < 175.0) & (ty > 85.0)
        if neck_m.any():
            rx_id = np.abs(v_id[neck_m, 0]).mean()
            rx_cur = np.abs(v_cur[neck_m, 0]).mean()
            if rx_id > 10.0 and rx_cur < rx_id:
                ratio_z = np.clip(rx_cur / rx_id, 0.82, 1.0)
                neck_fade = _ramp(ty, 185.0, 155.0) * _ramp(ty, 75.0, 110.0) * skin
                z_axis = float(np.median(v_cur[neck_m, 2]))
                v_cur[:, 2] += neck_fade * (ratio_z - 1.0) * (v_cur[:, 2] - z_axis) * 0.60

    # ------------------------------------------------------------------
    # STAGE 3: Rigid Internal Anatomy + Surface Guard + Blending
    # ------------------------------------------------------------------
    total_skin_delta = v_cur - v_id

    for prefix in ("left", "right"):
        eye = groups[prefix + "_eye"]
        orbit = groups[prefix + "_orbital_region"] & skin
        shift_orb = np.median(total_skin_delta[orbit], axis=0)
        eye_lm = eye[ids] & in_front
        if eye_lm.any():
            proj_e = _project_front(v_id, *front_cam)[ids[eye_lm]]
            d2 = (obs_front[eye_lm] - proj_e) / front_cam[0]
            dxy = d2 @ front_cam[1].T
            shift_eye = np.array([float(np.median(dxy[:, 0])), float(-np.median(dxy[:, 1])), float(shift_orb[2])])
            shift_eye[:2] = shift_orb[:2] + np.clip(shift_eye[:2] - shift_orb[:2], -2.5, 2.5)
        else:
            shift_eye = shift_orb
        v_cur[eye] = v_id[eye] + shift_eye
        # Ensure natural anterior corneal dome projection (~2.4 mm ahead of eye socket rim in profile)
        sock_side = groups["eye_sockets"] & groups[prefix]
        cornea_side = eye & groups["eye_exteriors"]
        if sock_side.any() and cornea_side.any():
            sock_z = float((v_id[sock_side, 2] + shift_orb[2]).max())
            corn_z = float(v_cur[cornea_side, 2].max())
            if corn_z - sock_z < 2.5:
                v_cur[eye, 2] += min(1.3, 2.5 - (corn_z - sock_z))

    ga, gb = groups["left_eye"], groups["right_eye"]
    ca, cb = v_cur[ga].mean(0), v_cur[gb].mean(0)
    cx, cy, cz = 0.5 * (ca[0] - cb[0]), 0.5 * (ca[1] + cb[1]), 0.5 * (ca[2] + cb[2])
    v_cur[ga] = v_cur[ga] - ca + np.array([cx, cy, cz])
    v_cur[gb] = v_cur[gb] - cb + np.array([-cx, cy, cz])

    sock = groups["eye_sockets"] & ~skin
    if sock.any():
        rim_e = (groups["left_orbital_region"] | groups["right_orbital_region"]) & skin
        dist_e, ind_e = cKDTree(v_id[rim_e]).query(v_id[sock], k=6)
        v_cur[sock] = v_id[sock] + total_skin_delta[rim_e][ind_e].mean(1)

    lip_delta = 0.5 * (
        np.median(total_skin_delta[groups["upper_lip"]], axis=0)
        + np.median(total_skin_delta[groups["lower_lip"]], axis=0)
    )
    for gname in ("upper_teeth_and_gums", "lower_teeth_and_gums", "tongue"):
        gm = groups[gname]
        v_cur[gm] = v_id[gm] + lip_delta
    wall = groups["mouth_sock"] & ~skin
    rim_m = skin & (groups["upper_lip"] | groups["lower_lip"])
    if wall.any():
        dist_m, ind_m = cKDTree(v_id[rim_m]).query(v_id[wall], k=8)
        v_cur[wall] = v_id[wall] + total_skin_delta[rim_m][ind_m].mean(1) * _ramp(dist_m[:, 0], 26.0, 0.0)[:, None]

    v_cur = _symmetrize_vertices(v_cur, mirror, groups["skin"])
    paired = np.flatnonzero(groups["skin"])
    opposite = mirror[paired]

    def enforce_sym(pts):
        a, b = pts[paired], pts[opposite]
        pts[paired] = np.column_stack((
            0.5 * (a[:, 0] - b[:, 0]),
            0.5 * (a[:, 1] + b[:, 1]),
            0.5 * (a[:, 2] + b[:, 2]),
        ))

    fixed, minimum = _protect(template_mm.copy(), v_cur, tri, enforce=enforce_sym)

    frac = float(head.percent) / 100.0
    final_mm = template_mm + frac * (v_cur - template_mm)

    v_xy_fin = np.column_stack((final_mm[:, 0], -final_mm[:, 1]))
    front_cam = _fit_rigid_2d(v_xy_fin[ids[valid_f]], obs_front[valid_f], lm_w_front[valid_f])

    if head.detail and side is not None and str(side) in head.ear_reports:
        report["ears"] = {
            str(s): {
                **head.ear_reports[str(side)],
                "shapeSource": side,
                "mirrored": s != side,
                "textureSource": s,
                "scaleApplied": 1.0,
            }
            for s in (side, 8 - side)
        }

    proj_fin = _project_front(final_mm, *front_cam)
    lm_err_mm = np.linalg.norm(proj_fin[ids[valid_f]] - obs_front[valid_f], axis=1) / front_cam[0]
    report["face"] = dict(
        method="gnm-parametric-silhouette",
        percent=int(head.percent),
        frontCount=int(valid_f.sum()),
        frontScale=float(front_cam[0]),
        frontMedianErrMm=round(float(np.median(lm_err_mm)), 3),
        betaNorm=round(float(np.linalg.norm(beta)), 3),
        protectedTriangles=int(fixed),
        minProjectedAreaRatio=round(float(minimum), 4),
        maxMm=round(float(np.linalg.norm(final_mm - template_mm, axis=1).max()), 3),
        detection=head.detections,
    )
    if side_cam is not None:
        report["face"]["views"] = {str(side): dict(scale=float(side_cam[2]))}

    return (final_mm * 0.001).astype(np.float32), report, front_cam
