"""Portrait Studio: solve on the neutral T head, export native GNM Head topology."""
from pathlib import Path
import json
import sys

import cv2
import numpy as np
from PIL import Image

import body
import body_views
import face
from combined import portrait, progress
from face_texture import HEAD, packed_glb
from portrait_surface import bake_ears


def _recalibrate_cameras(head, folder, vertices, front_cam):
    """Project front and auxiliary cameras using the solved 3D head mesh."""
    import face_views
    from combined import restrict_ear
    from portrait_fit import _project_front

    template, groups, tri, _ = head.surface
    verts_mm = vertices.astype(float) * 1000.0
    skin = groups['skin']
    skin_ext = groups['skin_exterior']
    normals = body.normals(vertices, tri)

    has_sides = (2 in head.slots) or (6 in head.slots)
    if front_cam is not None:
        pt = _project_front(verts_mm, *front_cam)
        h, w = head.front.shape[:2]
        pt = np.clip(pt, [0.0, 0.0], [w - 1.0, h - 1.0]).astype(np.float32)
        head.pt = pt
        x, y, z = template.T
        border = np.median(np.vstack([head.front[0], head.front[:h // 2, 0], head.front[:h // 2, -1]]), axis=0)
        fg = (np.max(abs(head.front.astype('f') - border), axis=2) > 18).astype('uint8')
        d = cv2.distanceTransform(fg, cv2.DIST_L2, 5)
        margin = cv2.remap(d, pt[:, None], None, cv2.INTER_LINEAR).ravel()
        margin_norm = margin * 627 / h
        in_frame = ((pt[:, 0] > 3) & (pt[:, 0] < w - 4) & (pt[:, 1] > 3) & (pt[:, 1] < h - 4)).astype(float)
        front_tex = body_views.pad_colors(head.front, cv2.erode(fg, np.ones((3, 3), 'uint8')))

        # Sample frontal colours to detect white-faded vignette on lower chest/shoulders
        px_front = cv2.remap(front_tex, pt[:, None, :], None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0].astype(float)
        cheek_m = (groups['left_zygomatic_region'] | groups['right_zygomatic_region']) & skin_ext
        tone_bgr = np.median(px_front[cheek_m], axis=0)
        tone_lum = float(tone_bgr @ np.array([0.114, 0.587, 0.299]))
        px_lum = px_front @ np.array([0.114, 0.587, 0.299])
        bg_dist = np.max(np.abs(px_front - border), axis=1)
        # Reject chalky white bottom vignette fade on shoulders/lower neck (y < 0.165)
        vig_zone = 1.0 - body_views.ramp(y, .140, .178)
        not_vignette = 1.0 - vig_zone * np.maximum(
            body_views.ramp(px_lum, tone_lum + 14.0, tone_lum + 32.0),
            1.0 - body_views.ramp(bg_dist, 32.0, 62.0),
        )

        if has_sides:
            # Multi-view: broad smooth angular overlap for seamless 360 front-to-side blending
            face_alpha = (body_views.ramp(z, .035, .105) * body_views.ramp(y, .18, .211)
                          * (1 - body_views.ramp(y, .348, .400)) * (1 - body_views.ramp(abs(x), .038, .078))
                          * body_views.ramp(normals[:, 2], .18, .62))
            face_alpha[groups['hockey_mask'] & (abs(x) < .050) & (y > .202) & (y < .333)] = 1.0
            neck_alpha = ((1 - body_views.ramp(y, .165, .205)) * body_views.ramp(y, .065, .090)
                          * body_views.ramp(normals[:, 2], .10, .48)
                          * body_views.ramp(normals[:, 1], -.50, -.08))
            alpha = np.maximum(face_alpha, neck_alpha)
            alpha[groups['ears']] = 0.0
            alpha *= body_views.ramp(margin_norm, 2.5, 13.0) * in_frame * not_vignette
        else:
            # 1-view: stop cleanly BEFORE grazing cheek/jaw/forehead angles, attenuate
            # baked lateral zygoma/clavicle specular hotspots, and keep ears smear-free!
            spec_zone = np.maximum(
                body_views.ramp(abs(x), .030, .052) * body_views.ramp(y, .210, .250) * (1 - body_views.ramp(y, .345, .385)),
                (1 - body_views.ramp(y, .135, .175)) * body_views.ramp(y, .065, .095),
            )
            # Softly compress excessive studio specular glare on lateral zygoma & clavicles in front_tex
            if np.any(spec_zone > 0.05):
                ft = front_tex.astype(float)
                flum = ft @ np.array([0.114, 0.587, 0.299])
                # Build image-space mask of lateral zygoma/clavicle pixels via projected vertices
                hot = body_views.ramp(flum, tone_lum * 1.04, tone_lum * 1.18)
                # Protect eyes, lips, brows, and central nose/forehead using vertex bounding box
                cx_f = float(np.median(pt[groups['nose_region'], 0]))
                eye_w = float(np.ptp(pt[groups['eyes'], 0]))
                yy_g, xx_g = np.mgrid[0:h, 0:w]
                lat_img = body_views.ramp(np.abs(xx_g - cx_f), eye_w * 0.42, eye_w * 0.65)
                low_img = body_views.ramp(yy_g, float(pt[groups['chin_region'], 1].max()) + 12.0, float(pt[groups['chin_region'], 1].max()) + 55.0)
                delight_w = np.maximum(lat_img, low_img) * hot * 0.68
                ft = ft * (1.0 - delight_w[:, :, None]) + (tone_bgr * 1.02)[None, None, :] * delight_w[:, :, None]
                front_tex = np.clip(ft, 0, 255).astype(np.uint8)

            face_alpha = (body_views.ramp(z, .042, .098) * body_views.ramp(y, .182, .215)
                          * (1 - body_views.ramp(y, .345, .395)) * (1 - body_views.ramp(abs(x), .044, .078))
                          * body_views.ramp(normals[:, 2], .26, .76))
            core_1v = (groups['nose_region'] | groups['upper_lip'] | groups['lower_lip']
                       | groups['left_orbital_region'] | groups['right_orbital_region']
                       | groups['left_brow_region'] | groups['right_brow_region'] | groups['middle_brow_region'])
            face_alpha[core_1v] = np.maximum(face_alpha[core_1v], body_views.ramp(normals[core_1v, 2], .14, .46))
            neck_alpha = ((1 - body_views.ramp(y, .168, .202)) * body_views.ramp(y, .068, .095)
                          * body_views.ramp(normals[:, 2], .34, .76)
                          * body_views.ramp(normals[:, 1], -.42, -.05))
            alpha = np.maximum(face_alpha, neck_alpha)
            # In 1-view mode, lightly project ONLY the front-facing outer ear helix/lobule
            # (keeps frontal ear crisp while preventing any grazing orange concha smudge in 3/4!)
            ear_m1 = groups['ears']
            alpha[ear_m1] = 0.40 * body_views.ramp(normals[ear_m1, 2], .60, .88) * body_views.ramp(margin_norm[ear_m1], 7.0, 20.0)
            alpha *= body_views.ramp(margin_norm, 5.5, 19.0) * in_frame * not_vignette

        head.cameras[0] = (front_tex, pt, alpha)
        head.surface = (template, groups, tri, margin_norm)

    head.vertices = vertices.astype(np.float32)
    shell = face_views.Silhouette(verts_mm, tri[skin[tri].all(1)], skin_ext)
    front_tex0, front_pt0, front_w0 = head.cameras[0]
    front_px0 = cv2.remap(front_tex0, front_pt0[:, None, :], None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0].astype(float)

    # Calibrate side views first (2, 6), then back view (4) matched to BOTH calibrated side views!
    order_slots = [s for s in (2, 6, 4) if s in head.slots]
    side_calibrated = {}
    ear_deltas = {}
    for slot in order_slots:
        idx = slot // 2
        try:
            fit2, photo = face_views.capture(folder, slot, shell)
        except ValueError:
            continue
        _, weight = face_views.tint(photo, fit2, shell, normals, template, skin_ext)
        lift = shell.top - shell.xyz[:, 1]
        u = fit2['centre'] + fit2['scale'] * (shell.xyz @ fit2['axis'] + fit2['tilt'] * (lift - 105.))
        v = fit2['y'][0] + fit2['scale'] * (lift - shell.depth[0])
        points = np.column_stack((u, v))
        depth_s = cv2.remap(
            cv2.distanceTransform(photo[1], cv2.DIST_L2, 3),
            points.astype('f')[:, None, :], None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
        ).ravel() / fit2['scale']
        facing_s = normals @ fit2['camera']
        tx, ty, tz = template.T
        # Keep side-view neck strictly away from anterior throat edge (prevents grazing-edge smudge on front SCM!)
        neck_w = (body_views.ramp(facing_s, .30, .82) * body_views.ramp(depth_s, 7.0, 18.0)
                  * body_views.ramp(ty, .072, .115) * (1 - body_views.ramp(ty, .195, .240))
                  * (1 - body_views.ramp(tz, .012, .052)) * skin_ext)
        weight = np.maximum(weight, neck_w)
        # Keep side views off the outer eye corner / brow tail so frontal eyeliner stays razor-sharp
        eye_guard = (body_views.ramp(ty, .270, .295) * (1 - body_views.ramp(ty, .322, .345))
                     * body_views.ramp(tz, .054, .096) * (1 - body_views.ramp(abs(tx), .052, .074)))
        weight *= 1.0 - eye_guard
        restrict_ear(slot, photo, points, weight, template, groups['ears'])
        if head.detail and slot in (2, 6):
            from ear_detail import refine
            pts_ear, delta_e, ear_rep = refine(slot, photo, points, template, groups, tri, fit2['scale'])
            if ear_rep.get('applied') and np.isfinite(pts_ear).all() and np.isfinite(delta_e).all():
                # Use the exact full structure-tensor ear registration (sub-mm alignment of all helix
                # and antihelix/concha folds!) and store the safe 3D ear delta for shape refinement.
                points = pts_ear
                ear_deltas[slot] = delta_e
                head.ear_reports[str(slot)] = ear_rep
        margin = cv2.remap(cv2.distanceTransform(photo[1], cv2.DIST_L2, 5),
                           points.astype('f')[:, None, :], None, cv2.INTER_LINEAR).ravel()
        head.ear_valid[idx - 1] = body_views.ramp(margin / fit2['scale'], .7, 4.)

        # Seamless 360° color/exposure equalization + normalized-convolution scalp/neck illumination equalization!
        padded = head.cameras[idx][0].copy()
        fh_m = groups['forehead_region'] & skin_ext & (front_w0 > 0.4)
        cheek_ref_m = (groups['left_zygomatic_region'] | groups['right_zygomatic_region']) & skin_ext & (front_w0 > 0.4)
        neck_ref_m = skin_ext & (ty > 0.105) & (ty < 0.175) & (front_w0 > 0.4)
        ref_skin = np.median(front_px0[fh_m if fh_m.sum() >= 20 else cheek_ref_m], axis=0)
        ref_neck = np.median(front_px0[neck_ref_m], axis=0) if neck_ref_m.sum() >= 20 else ref_skin
        # Unified natural scalp target shared by BOTH side views (2, 6) AND back view (4) -> zero occipital seam!
        target_scalp = ref_skin * 0.95
        if slot in (2, 6):
            side_px = cv2.remap(padded, points.astype('f')[:, None, :], None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0].astype(float)
            overlap = skin_ext & ~groups['ears'] & (front_w0 > 0.04) & (weight > 0.04) & (ty > 0.19) & (ty < 0.39)
            if overlap.sum() >= 15:
                med_f = np.median(front_px0[overlap], axis=0)
                med_s = np.maximum(np.median(side_px[overlap], axis=0), 10.0)
                gain = np.clip(med_f / med_s, 0.85, 1.24)
                padded = np.clip(padded.astype(float) * gain[None, None, :], 0, 255).astype(np.uint8)
            # Normalized-convolution low-frequency illumination equalization:
            # - Tight sigma (0.022*H) on bald scalp & right behind ear hull -> eliminates retroauricular dark mottling!
            # - Broad sigma (0.058*H) on lateral neck matched to warm front neck tone -> zero vertical SCM streaks!
            pad_f = padded.astype(float)
            fg_s = (photo[1] > 0).astype(float)
            sig_lf = max(9.0, padded.shape[0] * 0.022)
            low_freq = cv2.GaussianBlur(pad_f * fg_s[:, :, None], (0, 0), sig_lf) / np.maximum(cv2.GaussianBlur(fg_s, (0, 0), sig_lf), 1e-3)[:, :, None]
            sig_nk = max(20.0, padded.shape[0] * 0.058)
            low_nk = cv2.GaussianBlur(pad_f * fg_s[:, :, None], (0, 0), sig_nk) / np.maximum(cv2.GaussianBlur(fg_s, (0, 0), sig_nk), 1e-3)[:, :, None]
            ear_x = float(np.median(points[groups['ears'] & ((template[:, 0] > 0) == (slot == 2)), 0]))
            brow_y_s = float(points[groups['forehead_region'], 1].max())
            chin_y_s = float(points[groups['chin_region'], 1].max())
            yy_s, xx_s = np.mgrid[0:padded.shape[0], 0:padded.shape[1]]
            behind_face = body_views.ramp(xx_s, ear_x - 35.0, ear_x + 15.0) if slot == 2 else body_views.ramp(xx_s, ear_x + 35.0, ear_x - 15.0)
            above_brow = body_views.ramp(yy_s, brow_y_s + 10.0, brow_y_s - 45.0)
            below_jaw = body_views.ramp(yy_s, chin_y_s - 4.0, chin_y_s + 42.0)
            # Exclude ONLY the eroded ear convex hull so skin directly behind the ear helix & mastoid
            # gets 100% equalized -> zero retroauricular mottling!
            exy0 = points[groups['ears'] & ((template[:, 0] > 0) == (slot == 2))]
            in_ear_mask = np.zeros(padded.shape[:2], dtype=np.uint8)
            if len(exy0) >= 6:
                hull_e = cv2.convexHull(np.rint(exy0).astype(np.int32))
                cv2.fillConvexPoly(in_ear_mask, hull_e, 255)
                in_ear_mask = cv2.erode(in_ear_mask, np.ones((7, 7), np.uint8))
            in_ear_f = cv2.GaussianBlur(in_ear_mask.astype(float) / 255.0, (0, 0), 3.0)
            scalp_zone = np.maximum(behind_face, above_brow) * (1.0 - below_jaw) * fg_s * (1.0 - in_ear_f)
            neck_zone = below_jaw * fg_s * (1.0 - in_ear_f)
            eq_scalp = np.clip(target_scalp[None, None, :] / np.maximum(low_freq, 25.0), 0.84, 1.80)
            eq_neck = np.clip(ref_neck[None, None, :] / np.maximum(low_nk, 25.0), 0.88, 1.38)
            b_sc = 0.95 * scalp_zone[:, :, None]
            b_nk = 0.78 * neck_zone[:, :, None]
            # Combine scalp and neck illumination gains smoothly
            pad_eq = pad_f * (1.0 - b_sc - b_nk + b_sc * eq_scalp + b_nk * eq_neck)
            padded = np.clip(pad_eq, 0, 255).astype(np.uint8)
            # Strictly monotonic soft shadow-toe lift on extreme ear-canal darkness (zero contrast inversion!)
            ear_side = groups['ears'] & ((template[:, 0] > 0) == (slot == 2))
            if ear_side.any():
                exy = points[ear_side]
                x0 = max(0, int(np.floor(exy[:, 0].min())) - 6)
                x1 = min(padded.shape[1], int(np.ceil(exy[:, 0].max())) + 6)
                y0 = max(0, int(np.floor(exy[:, 1].min())) - 6)
                y1 = min(padded.shape[0], int(np.ceil(exy[:, 1].max())) + 6)
                if x1 > x0 + 8 and y1 > y0 + 8:
                    epatch = padded[y0:y1, x0:x1].astype(float) / 255.0
                    elum = epatch @ np.array([0.114, 0.587, 0.299])
                    p78_elum = float(np.percentile(elum, 78))
                    dark = body_views.ramp(elum, p78_elum * 0.70, p78_elum * 0.28)
                    lifted = np.power(np.clip(epatch, 1e-4, 1.0), 0.85)
                    epatch = epatch * (1.0 - 0.45 * dark[:, :, None]) + lifted * (0.45 * dark[:, :, None])
                    padded[y0:y1, x0:x1] = np.clip(epatch * 255.0, 0, 255).astype(np.uint8)
            side_calibrated[slot] = (padded, points, weight)
        elif slot == 4 and side_calibrated:
            back_px = cv2.remap(padded, points.astype('f')[:, None, :], None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0].astype(float)
            ref_list, cur_list = [], []
            for s_pad, s_pts, s_w in side_calibrated.values():
                s_px = cv2.remap(s_pad, s_pts.astype('f')[:, None, :], None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0].astype(float)
                ov = skin_ext & ~groups['ears'] & (s_w > 0.18) & (weight > 0.18) & (ty > 0.16)
                if ov.sum() >= 30:
                    ref_list.append(s_px[ov])
                    cur_list.append(back_px[ov])
            if ref_list:
                med_ref = np.median(np.vstack(ref_list), axis=0)
                med_cur = np.maximum(np.median(np.vstack(cur_list), axis=0), 10.0)
                gain_b = np.clip(med_ref / med_cur, 0.85, 1.35)
                padded = np.clip(padded.astype(float) * gain_b[None, None, :], 0, 255).astype(np.uint8)
                # Normalized-convolution illumination equalization to the EXACT SAME target_scalp as sides!
                pad_bf = padded.astype(float)
                fg_b = (photo[1] > 0).astype(float)
                sig_b = max(12.0, padded.shape[0] * 0.036)
                lf_b = cv2.GaussianBlur(pad_bf * fg_b[:, :, None], (0, 0), sig_b) / np.maximum(cv2.GaussianBlur(fg_b, (0, 0), sig_b), 1e-3)[:, :, None]
                eq_b = np.clip(target_scalp[None, None, :] / np.maximum(lf_b, 25.0), 0.84, 1.55)
                blend_b = 0.90 * fg_b
                padded = np.clip(pad_bf * (1.0 - blend_b[:, :, None] + blend_b[:, :, None] * eq_b), 0, 255).astype(np.uint8)
        head.cameras[idx] = (padded, points, weight)
        head.scores[str(slot)] = round(float(fit2['score']), 3)
    if head.detail:
        from portrait_surface import profile_border
        head.ear_border = profile_border(head)
    # Apply symmetric surface-guarded 3D ear delta from structure-tensor ear registration (if any)
    if ear_deltas:
        sel = next((s for s in (2, 6) if s in ear_deltas), None)
        if sel is not None:
            d_sel = ear_deltas[sel]
            ear_src = groups['ears'] & ((template[:, 0] > 0) == (sel == 2))
            d_sym = np.zeros_like(d_sel)
            d_sym[ear_src] = d_sel[ear_src]
            opp = head.mirror[ear_src]
            d_sym[opp] = np.column_stack((-d_sel[ear_src, 0], d_sel[ear_src, 1], d_sel[ear_src, 2]))
            updated_v = vertices.astype(float) + d_sym
            from identity import _protect
            _protect(vertices.astype(float), updated_v, tri)
            head.vertices = updated_v.astype(np.float32)
            return updated_v.astype(np.float32)
    return vertices.astype(np.float32)


def fit_shape(head, folder=None):
    if head.percent:
        from portrait_fit import solve_standalone_head
        result, report, front_cam = solve_standalone_head(head)
        if not np.isfinite(result).all():
            raise face.InputError('얼굴 정점 위치를 확인할 수 없습니다.')
        if folder is not None:
            result = _recalibrate_cameras(head, folder, result, front_cam)
        return result.astype('f'), report
    # Identity 0% (optional ear detail only): keep legacy neutral path.
    neutral = body.Body()
    t_pose = neutral.vertices(np.zeros_like(neutral.prior))
    solved, report = head.shape(neutral, t_pose)
    template, groups, tri, _ = head.surface
    base = template.astype(float)
    result = base + (solved[head.mapping] - t_pose[head.mapping]).astype(float)
    if head.percent or head.detail:
        from identity import _protect
        fixed, minimum = _protect(base, result, tri)
        report['nativeGuard'] = dict(protectedTriangles=fixed, minProjectedAreaRatio=minimum)
    if not np.isfinite(result).all():
        raise face.InputError('얼굴 정점 위치를 확인할 수 없습니다.')
    return result.astype('f'), report


def texture(head, uv, skin):
    template, groups, faces, _ = head.surface
    surface = faces[skin]
    coords = uv[skin].copy()
    coords[:, :, 1] = 1 - coords[:, :, 1]
    native = np.arange(len(template))
    weights, _, fill = head.head_sources(native, groups['skin'])
    attrs, images = [], []
    for slot in head.slots:
        index = slot // 2
        image, points, _ = head.cameras[index]
        attrs.append(np.column_stack((points, weights[:, index])).astype('f'))
        images.append(image)
    atlas = body_views.bake(coords * body_views.SIZE - .5, surface, attrs, images, fill.astype('f'))

    # In 1-view mode, synthesize realistic skin micro-texture (copied from the subject's own
    # cheek/forehead pores) + subtle ear cavity depth across harmonically filled regions so
    # lateral scalp, neck, and ears blend seamlessly instead of looking airbrushed/plastic!
    if len(head.slots) == 1:
        S = body_views.SIZE
        uv_px = (coords * S - .5).astype(np.float32)
        fill_v = np.clip(1.0 - weights.sum(1), 0.0, 1.0)
        # Rasterize per-vertex fill weight & ear concavity into UV space
        ear_cavity = np.zeros(len(template), dtype=np.float32)
        ear_m = groups['ears'] & groups['skin_exterior']
        if ear_m.any():
            from scipy.sparse import coo_matrix
            a_e, b_e = surface.ravel(), surface[:, [1, 2, 0]].ravel()
            g_e = coo_matrix((np.ones(len(a_e), dtype=np.float32), (a_e, b_e)), shape=(len(template), len(template))).tocsr()
            g_e = g_e + g_e.T
            deg_e = np.maximum(np.asarray(g_e.sum(1)).ravel(), 1.0)
            v_sm = head.vertices.astype(np.float32).copy()
            for _ in range(8):
                v_sm[ear_m] = 0.45 * v_sm[ear_m] + 0.55 * ((g_e @ v_sm)[ear_m] / deg_e[ear_m, None])
            vn_e = body.normals(head.vertices.astype(float), faces).astype(np.float32)
            # Negative dot product = concave bowl (concha / triangular fossa / scapha)
            conc = np.sum((v_sm[ear_m] - head.vertices[ear_m]) * vn_e[ear_m], axis=1)
            ear_cavity[ear_m] = np.clip(conc * 260.0, 0.0, 1.0)
        # Fast triangle rasterization of fill_v and ear_cavity using OpenCV
        fill_map = np.zeros((S, S), dtype=np.float32)
        cav_map = np.zeros((S, S), dtype=np.float32)
        f_tri_w = fill_v[surface].mean(1)
        c_tri_w = ear_cavity[surface].mean(1)
        pts_int = np.rint(uv_px).astype(np.int32)
        for ti in np.flatnonzero(f_tri_w > 0.02):
            cv2.fillConvexPoly(fill_map, pts_int[ti], float(f_tri_w[ti]))
        for ti in np.flatnonzero(c_tri_w > 0.02):
            cv2.fillConvexPoly(cav_map, pts_int[ti], float(c_tri_w[ti]))
        fill_map = cv2.GaussianBlur(fill_map, (0, 0), 10.0)
        cav_map = cv2.GaussianBlur(cav_map, (0, 0), 4.0)

        # Sample a clean pore-rich forehead/cheek exemplar patch from this subject's own UV atlas!
        fh_m = (groups['forehead_region'] | groups['left_cheek_region'] | groups['right_cheek_region']) & (weights[:, 0] > 0.90)
        fh_tri = fh_m[surface].all(1)
        if fh_tri.any():
            fh_uvs = uv_px[fh_tri].reshape(-1, 2)
            # Pick a 128x128 exemplar patch around the median forehead/cheek UV
            cx_u = int(np.clip(np.median(fh_uvs[:, 0]), 80, S - 80))
            cy_u = int(np.clip(np.median(fh_uvs[:, 1]), 80, S - 80))
            # Prefer a 128x128 square whose pixels all have fill_map < 0.05
            best_patch = None
            for oy in (0, -40, 40, -80, 80):
                for ox in (0, -40, 40, -80, 80):
                    x0, y0 = cx_u + ox - 64, cy_u + oy - 64
                    if x0 < 16 or y0 < 16 or x0 + 128 > S - 16 or y0 + 128 > S - 16:
                        continue
                    if fill_map[y0:y0 + 128, x0:x0 + 128].max() < 0.05:
                        best_patch = atlas[y0:y0 + 128, x0:x0 + 128].astype(np.float32)
                        break
                if best_patch is not None:
                    break
            if best_patch is not None:
                # Measure subject's true pore & micro-skin amplitude, then synthesize aperiodic
                # multi-scale isotropic skin micro-grain across the full atlas (zero tiling artifacts!)
                hf_fine = best_patch - cv2.GaussianBlur(best_patch, (0, 0), 2.0)
                hf_mid = cv2.GaussianBlur(best_patch, (0, 0), 2.0) - cv2.GaussianBlur(best_patch, (0, 0), 7.0)
                std_fine = np.clip(np.std(hf_fine, axis=(0, 1)), 0.8, 3.2)
                std_mid = np.clip(np.std(hf_mid, axis=(0, 1)), 0.6, 2.4)
                rng = np.random.default_rng(42)
                # Correlated luminance + subtle warm/cool chromatic pore grain
                n_lum = rng.standard_normal((S, S)).astype(np.float32)
                n_fine = n_lum - cv2.GaussianBlur(n_lum, (0, 0), 2.2)
                n_fine /= max(float(np.std(n_fine)), 1e-4)
                n_mid_raw = rng.standard_normal((S // 4, S // 4)).astype(np.float32)
                n_mid = cv2.resize(cv2.GaussianBlur(n_mid_raw, (0, 0), 1.4), (S, S), interpolation=cv2.INTER_LINEAR)
                n_mid /= max(float(np.std(n_mid)), 1e-4)
                n_low_raw = rng.standard_normal((S // 16, S // 16)).astype(np.float32)
                n_low = cv2.resize(cv2.GaussianBlur(n_low_raw, (0, 0), 1.6), (S, S), interpolation=cv2.INTER_LINEAR)
                n_low /= max(float(np.std(n_low)), 1e-4)
                grain = (
                    n_fine[:, :, None] * (std_fine * 0.85)[None, None, :]
                    + n_mid[:, :, None] * (std_mid * 0.70)[None, None, :]
                    + n_low[:, :, None] * np.array([1.1, 1.3, 1.5], dtype=np.float32)[None, None, :]
                )
                atlas_f = atlas.astype(np.float32)
                # Add natural subject-matched aperiodic skin grain across all harmonically filled skin
                atlas_f += grain * fill_map[:, :, None]
                # Add delicate neutral anatomical cavity shading inside occluded 1-view ear folds (zero orange shift!)
                ear_shade = cav_map * np.clip(fill_map * 1.35, 0.0, 1.0)
                tint = np.array([0.89, 0.90, 0.92], dtype=np.float32)
                atlas_f = atlas_f * (1.0 - 0.42 * ear_shade[:, :, None]) + (atlas_f * tint[None, None, :]) * (0.42 * ear_shade[:, :, None])
                atlas = np.clip(atlas_f, 0.0, 255.0).astype(np.uint8)

    tiles = []
    if head.detail:
        # Keep distinct UVs at the seam. There is one photographic source per
        # ear even when a single profile determines both ears' geometry.
        pairs, inv = np.unique(np.column_stack((surface.ravel(), coords.reshape(-1, 2))),
                               axis=0, return_inverse=True)
        src, packed, remap, atlas, tiles = bake_ears(
            head, pairs[:, 0].astype(int), pairs[:, 1:], inv.reshape(surface.shape),
            atlas, native_head=True)
        if not np.array_equal(src[remap], surface):
            raise ValueError('귀 텍스처 정점 대응을 확인해 주세요.')
        uv[skin] = packed[remap]
        uv[skin, :, 1] = 1 - uv[skin, :, 1]
    info = dict(slots=head.slots, scores=head.scores, coverage=head.coverage,
                weightSum=weights.sum(0).round(2).tolist(), earTiles=tiles,
                headSize=body_views.SIZE, atlas=list(atlas.shape[1::-1]))
    return Image.fromarray(cv2.cvtColor(atlas, cv2.COLOR_BGR2RGB)), info


def inner_projection(head, internal):
    # Eyes retain photo detail. Hidden oral surfaces use the same calibrated
    # palette as the full-body export, away from the lips in the source.
    pts = head.pt[internal]
    lo = np.maximum(np.floor(pts.min(0)).astype(int) - 10, 0)
    hi = np.minimum(np.ceil(pts.max(0)).astype(int) + 11, head.front.shape[1::-1])
    if (hi <= lo).any() or (pts < lo).any() or (pts >= hi).any():
        raise face.InputError('정면에서 눈과 입이 모두 보이도록 촬영해 주세요.')
    patch = head.front[lo[1]:hi[1], lo[0]:hi[0]].copy()
    template, groups, _, _ = head.surface
    # Preserve deep natural iris/pupil richness when re-lit in 3D (keeps bright catchlights & sclera intact)
    iris_m = (groups['irises'] | groups['pupils']) & groups['eye_interiors']
    if iris_m.any():
        ip = head.pt[iris_m] - lo
        ph, pw = patch.shape[:2]
        mask_i = np.zeros((ph, pw), dtype=np.uint8)
        for sign_e in (-1.0, 1.0):
            side_i = iris_m & (template[:, 0] * sign_e > 0)
            if side_i.sum() >= 6:
                hull = cv2.convexHull(np.rint(head.pt[side_i] - lo).astype(np.int32))
                cv2.fillConvexPoly(mask_i, hull, 255)
        mask_f = cv2.GaussianBlur(mask_i.astype(np.float32) / 255.0, (0, 0), 2.5)
        pf = patch.astype(np.float32) / 255.0
        plum = pf @ np.array([0.114, 0.587, 0.299], dtype=np.float32)
        # Only deepen dark iris/pupil pixels (< 0.42), preserving crisp white corneal catchlights!
        dark_i = body_views.ramp(plum, 0.42, 0.14) * mask_f
        pf_deep = np.power(np.clip(pf, 1e-4, 1.0), 1.12)
        pf = pf * (1.0 - dark_i[:, :, None]) + pf_deep * dark_i[:, :, None]
        patch = np.clip(pf * 255.0, 0.0, 255.0).astype(np.uint8)
    h, w = patch.shape[:2]
    atlas = cv2.copyMakeBorder(patch, 0, 224, 0, max(0, 512-w), cv2.BORDER_REPLICATE)
    origin = np.array([0, h + 32])
    coords = head.pt - lo + .5 - origin
    body_views.oral_strip(template, groups, np.arange(len(template)), coords,
                          atlas[h+32:h+224, :512])
    coords = (coords + origin) / atlas.shape[1::-1]
    coords[:, 1] = 1 - coords[:, 1]
    return Image.fromarray(cv2.cvtColor(atlas, cv2.COLOR_BGR2RGB)), coords


def write_info(job, name, data):
    (job / name).write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding='utf8')


def run(job):
    if job.parent != face.ROOT / 'jobs' or not job.is_dir():
        raise face.InputError('작업 경로를 확인해 주세요.')
    for name in ('front.png', 'view2.png', 'view4.png', 'view6.png', 'portrait.json', 'fit'):
        p = job / name
        if p.is_symlink() or p.resolve().parent != job:
            raise face.InputError('입력 사진 경로를 확인해 주세요.')
    head = portrait(job, standalone=True)
    template, groups, faces, _ = head.surface
    progress(52, '정면·측면 형상과 윤곽 맞추기')
    vertices, shape = fit_shape(head, folder=job)
    with np.load(HEAD, allow_pickle=False) as ref:
        uv, quads = ref['triangle_uvs'].copy(), ref['quads']
    skin, eyes, cornea = [groups[k][faces].all(1) for k in ('skin', 'eye_interiors', 'eye_exteriors')]
    progress(73, '얼굴과 목의 텍스처 합성')
    image, info = texture(head, uv, skin)
    projection = inner_projection(head, np.unique(faces[~skin]))
    write_info(job, 'portrait-report.json', dict(portraitShape=shape, head=info))

    def pack(v):
        return packed_glb(v, faces, uv, groups, body.normals(v, faces), skin, eyes, cornea,
                          image, projection=projection)

    automatic = (job / 'auto.json').is_file()
    if automatic:
        from face_auto import correct, unchanged
        progress(89, '목과 턱, 귀의 접힘 검사')
        (job / 'base.glb').write_bytes(pack(vertices))
        try:
            # No legacy settings.json. Only geometry repair may run after the
            # one-profile solve. Never re-fit against two competing side views.
            updated, report = correct(job, vertices, faces, quads, groups, template)
            if report['applied']:
                vertices = updated
        except (ValueError, ArithmeticError, IndexError, np.linalg.LinAlgError) as exc:
            print('접힘 검사 보류', type(exc).__name__, file=sys.stderr)
            report = unchanged('안전 검사를 통과하지 못해 기존 형상을 유지했습니다.')
        write_info(job, 'auto-report.json', report)
    elif head.percent or head.detail:
        (job / 'base.glb').write_bytes(pack(template))

    progress(96, '얼굴 전용 GLB와 OBJ 저장')
    (job / 'model.glb').write_bytes(pack(vertices))
    with (job / 'model.obj').open('w', encoding='ascii', newline='\n') as stream:
        stream.write('# TENSORA 3D Studio by CHIEFLEE - head, Y up, metres\n')
        np.savetxt(stream, vertices, fmt='v %.8f %.8f %.8f')
        np.savetxt(stream, faces + 1, fmt='f %d %d %d')
    selected = shape.get('profile', {}).get('selected')
    note = f'얼굴 {len(head.slots)}방향 · 형상 {head.percent}%. '
    if head.percent or head.detail:
        note += f'{selected:02}번 측면을 기준으로 좌우를 맞췄습니다. ' if selected else '측면 형상은 추정값입니다. '
    if len(head.slots) < 4:
        note += '보이지 않는 부분은 주변 피부색으로 채웠습니다. '
    if head.detail:
        note += '귀는 양쪽 측면 사진으로 각각 채웠습니다.'
    write_info(job, 'stats.json', dict(vertices=len(vertices), triangles=len(faces), textured=True, note=note.strip()))
    progress(99, '얼굴 메시 생성 완료')


if __name__ == '__main__':
    sys.addaudithook(face.offline)
    try:
        run(Path(sys.argv[1]).resolve(strict=True))
    except (face.InputError, ValueError) as exc:
        msg = str(exc)
        print('ERROR', msg if any('가' <= c <= '힣' for c in msg) else '사진의 방향과 구도를 확인해 주세요.', flush=True)
        print(type(exc).__name__, file=sys.stderr)
        sys.exit(2)
