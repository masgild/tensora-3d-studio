"""Bake a portrait into GNM v4 native skin UVs. Preserve its original OBJ topology."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import trimesh
from trimesh.visual.material import PBRMaterial
from trimesh.visual.texture import TextureVisuals

if __package__:
    from .runtime import HEAD
else:
    from runtime import HEAD



def ramp(x, lo, hi):
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def bake(photo, points, normals, faces, uv, group, template, extra=None):
    """Interpolate camera pixels on skin triangles. Fade away from visible skin."""
    size = 2048
    h, w = photo.shape[:2]
    cheek = group["left_infraorbital_region"] | group["right_infraorbital_region"]
    xy = np.rint(points[cheek]).astype(int)
    x, y = xy[:, 0].clip(0, w - 1), xy[:, 1].clip(0, h - 1)
    tone = np.median(photo[y, x], axis=0).astype(np.float32)
    # Template-space weights stay stable across identities and expressions.
    tx, ty, tz = template.T
    alpha = ramp(tz, .025, .096) * ramp(ty, .18, .205) * ramp(.41 - ty, .018, .060)
    alpha *= ramp(normals[:, 2], -.08, .52)
    # Retain nostril, eyelid, and lip detail even at steep angles.
    central = ramp(.068 - np.abs(tx), 0., .015) * ramp(tz, .078, .100)
    central *= ramp(ty, .19, .21) * ramp(.393 - ty, 0., .048)
    alpha = np.maximum(alpha, central)
    cavity = (~group["skin_exterior"]) & (ty > .251) & (tz > .106)
    alpha[~group["skin_exterior"] & ~cavity] = 0.
    alpha[group["ears"]] = .30 * ramp(normals[group["ears"], 2], 0., .75)
    alpha *= ramp(np.minimum.reduce([points[:, 0], points[:, 1],
                                     w - 1 - points[:, 0], h - 1 - points[:, 1]]),
                  0, .032 * h)
    # Rasterize triangle IDs in UV space, then barycentrically sample in strips.
    coords = (uv * [size, -size] + [-.5, size - .5]).astype(np.float32)
    ids = np.full((size, size), -1, np.int32)
    for i, tri in enumerate(np.rint(coords * 16).astype(np.int32)):
        cv2.fillConvexPoly(ids, tri, i, shift=4)
    p0, p1, p2 = coords.transpose(1, 0, 2)
    a, b = p1 - p0, p2 - p0
    det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    det[np.abs(det) < 1e-7] = 1.
    attrs = np.column_stack((points, alpha)).astype(np.float32)
    if extra is not None:
        rgb, opacity = extra
        attrs = np.column_stack((attrs, rgb * opacity[:, None], opacity)).astype(np.float32)
    attrs = attrs[faces]
    dest = np.empty((size, size, 3), np.uint8)
    dest[:] = tone
    for row in range(0, size, 128):
        tile = ids[row:row + 128]
        mask = tile >= 0
        iy, ix = np.where(mask)
        iy += row
        idx = tile[mask]
        d = np.column_stack((ix, iy)).astype(np.float32) - p0[idx]
        u = (d[:, 0] * b[idx, 1] - d[:, 1] * b[idx, 0]) / det[idx]
        v = (d[:, 1] * a[idx, 0] - d[:, 0] * a[idx, 1]) / det[idx]
        weights = np.column_stack((1 - u - v, u, v)).clip(0., 1.)
        weights /= weights.sum(1, keepdims=True)
        values = np.einsum("ij,ijk->ik", weights, attrs[idx])
        grid = np.zeros((*tile.shape, 2), np.float32)
        grid[mask] = values[:, :2]
        mapped = cv2.remap(photo, grid, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        color = mapped[mask].astype(np.float32)
        blend = values[:, 2:3]
        # Avoid picking up the studio background or dark clothing at the silhouette.
        outside = 1 - ramp(blend[:, 0], .40, .96)
        blend[:, 0] *= 1 - outside * ramp(np.linalg.norm(color - tone, axis=1), 38, 96)
        result = tone + blend * (color - tone)
        if extra is not None:
            result = result * (1 - values[:, 6:7]) + values[:, 3:6]
        dest[iy, ix] = np.clip(result, 0., 255.).astype(np.uint8)
    return Image.fromarray(dest)


def export(job: Path, fit: Path):
    with np.load(fit / "geometry.npz", allow_pickle=False) as data, np.load(HEAD, allow_pickle=False) as src:
        vertices, faces, projected = data["vertices"], data["faces"], data["vertices2d"]
        if not (np.isfinite(vertices).all() and np.isfinite(projected).all()
                and np.array_equal(faces, src["triangles"])):
            raise ValueError("GNM geometry invalid")
        groups = {str(k): values > .5 for k, values in zip(src["vertex_group_names"], src["vertex_groups"])}
        template, uv = src["template_vertex_positions"], src["triangle_uvs"]
        auto = job / "auto.json"
        enabled = auto.is_file() and json.loads(auto.read_text("utf-8")).get("enabled") is True
        if enabled:
            quads = src["quads"]
    original = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    normals = original.vertex_normals
    skin, eyes, cornea = [groups[k][faces].all(1) for k in ("skin", "eye_interiors", "eye_exteriors")]
    with Image.open(fit / "source.png") as image:
        photo = np.asarray(image.convert("RGB"))
    texture = bake(photo, projected, normals, faces[skin], uv[skin], groups, template)
    baseline = packed_glb(vertices, faces, uv, groups, normals, skin, eyes, cornea, texture)
    result = baseline
    note = "정면 사진의 색을 입혔습니다. 옆·뒷면과 눈동자 색은 추정했으며 머리카락은 생성하지 않습니다."
    available = [i for i in range(1, 8) if (job / f"view{i}.png").is_file()]
    if available:
        settings = json.loads((job / "settings.json").read_text("utf-8"))
        weights = settings["views"]
        if any(weights[i] > 0 for i in available):
            from face_views import refine
            corrected, rgb, opacity, note = refine(job, vertices.copy(), normals.copy(), faces[skin], groups, template)
            if (corrected.shape != vertices.shape or rgb.shape != vertices.shape
                    or opacity.shape != (len(vertices),) or not np.isfinite(corrected).all()
                    or not np.isfinite(rgb).all() or not np.isfinite(opacity).all()):
                raise ValueError("추가 사진의 형태와 색상을 확인해 주세요.")
            if np.any(opacity > 0):
                texture = bake(photo, projected, normals, faces[skin], uv[skin], groups, template,
                               (np.clip(rgb, 0., 255.), np.clip(opacity, 0., 1.)))
            vertices = corrected
            normals = trimesh.Trimesh(vertices=vertices, faces=faces, process=False).vertex_normals
            result = packed_glb(vertices, faces, uv, groups, normals, skin, eyes, cornea, texture)
        if not enabled:
            (job / "base.glb").write_bytes(baseline)
    if enabled:
        from face_auto import correct, unchanged
        print("PROGRESS 93 턱·목과 귀의 접힘, 측면 윤곽 검사 중", flush=True)
        (job / "base.glb").write_bytes(result)
        try:
            adjusted, report = correct(job, vertices, faces, quads, groups, template)
            if report["applied"]:
                updated = trimesh.Trimesh(vertices=adjusted, faces=faces, process=False).vertex_normals
                result = packed_glb(adjusted, faces, uv, groups, updated, skin, eyes, cornea, texture)
                vertices = adjusted
        except (ValueError, ArithmeticError, IndexError, np.linalg.LinAlgError) as exc:
            import sys
            print("Face correction rejected:", type(exc).__name__, file=sys.stderr)
            report = unchanged("자동 보정 검사를 통과하지 못해 기존 형태를 유지했습니다.")
        (job / "auto-report.json").write_text(
            json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    (job / "model.glb").write_bytes(result)
    obj = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    obj.export(str(job / "model.obj"), include_normals=True, include_color=False)
    stats = dict(vertices=len(vertices), triangles=len(faces), textured=True, note=note)
    (job / "stats.json").write_text(json.dumps(stats, ensure_ascii=False), encoding="utf-8")


def packed_glb(vertices, faces, uv, groups, normals, skin, eyes, cornea, texture, *, projection=None):
    scene = trimesh.Scene()
    # glTF has one index stream. Split UV seams only, retaining shared normals.
    packed = np.column_stack((faces[skin].reshape(-1), uv[skin].reshape(-1, 2)))
    surf, inv = np.unique(packed, axis=0, return_inverse=True)
    idx = surf[:, 0].astype(np.int32)
    geo = trimesh.Trimesh(vertices=vertices[idx], faces=inv.reshape(-1, 3),
                          vertex_normals=normals[idx], process=False)
    mat = PBRMaterial(name="Portrait", baseColorTexture=texture, metallicFactor=0., roughnessFactor=.76)
    geo.visual = TextureVisuals(uv=surf[:, 1:], material=mat)
    scene.add_geometry(geo, geom_name="GNM Head", node_name="GNM Head")
    colors = np.full((len(vertices), 4), [159, 84, 75, 255], np.uint8)
    for key, rgb in (("scleras", (231, 226, 214)), ("irises", (95, 76, 58)),
                     ("pupils", (27, 23, 21)), ("tongue", (162, 94, 89)), ("teeth", (241, 232, 207))):
        colors[groups[key], :3] = rgb
    for keep, name in [(eyes, "Eyes"), (cornea, "Corneal surface"), (~(eyes | cornea | skin), "Mouth")]:
        idx, inv = np.unique(faces[keep].reshape(-1), return_inverse=True)
        mesh = trimesh.Trimesh(vertices=vertices[idx], faces=inv.reshape(-1, 3),
                               vertex_normals=normals[idx], process=False)
        if name == "Corneal surface":
            coat = PBRMaterial(name="Clear cornea", baseColorFactor=[255, 255, 255, 3],
                               metallicFactor=0., roughnessFactor=.015, alphaMode="BLEND", doubleSided=False)
            mesh.visual = TextureVisuals(material=coat)
        elif projection is not None:
            patch, coords = projection
            rough = .95 if name == "Eyes" else .78
            inner = PBRMaterial(name=name, baseColorTexture=patch, metallicFactor=0., roughnessFactor=rough)
            mesh.visual = TextureVisuals(uv=coords[idx], material=inner)
        else:
            mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, vertex_colors=colors[idx])
        scene.add_geometry(mesh, geom_name=name, node_name=name)
    if sum(len(mesh.faces) for mesh in scene.geometry.values()) != len(faces):
        raise ValueError("GNM triangle count mismatch")
    glb = scene.export(file_type="glb", include_normals=True)
    return _apply_eye_specular(glb)


def _apply_eye_specular(glb: bytes) -> bytes:
    """Attach KHR_materials_specular so matte iris stroma has zero milky Fresnel haze."""
    import struct
    jlen = struct.unpack_from("<I", glb, 12)[0]
    meta = json.loads(glb[20:20 + jlen])
    bin_chunk = glb[20 + jlen:]
    changed = False
    for mat in meta.get("materials", ()):
        if mat.get("name") == "Eyes":
            mat.setdefault("extensions", {})["KHR_materials_specular"] = {"specularFactor": 0.0}
            changed = True
        elif mat.get("name") == "Clear cornea":
            mat.setdefault("extensions", {})["KHR_materials_specular"] = {"specularFactor": 0.35}
            changed = True
    if not changed:
        return glb
    used = meta.setdefault("extensionsUsed", [])
    if "KHR_materials_specular" not in used:
        used.append("KHR_materials_specular")
    jbytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    pad = (-len(jbytes)) % 4
    if pad:
        jbytes += b" " * pad
    total = 12 + 8 + len(jbytes) + len(bin_chunk)
    return struct.pack("<III", 0x46546C67, 2, total) + struct.pack("<II", len(jbytes), 0x4E4F534A) + jbytes + bin_chunk
