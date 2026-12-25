"""End-to-end reusable Eye Refinement stage for Tensora 3D Studio (pure Python, no Blender required).

Integrates:
- Multi-view character-specific eye landmark & appearance fitting (`eye_reconstruction.py`)
- Spherical eyeball, recessed iris/pupil, corneal dome, and neutral eyelid contact refinement
- Dedicated 2048x1024 dual-eye photorealistic iris + vascular sclera albedo & normal atlases (`eye_textures.py`)
- Eye-region skin texture artifact cleanup (removes projected lashes & socket bleed)
- Independent L/R nonlinear radial pupil morph targets (`eye_details.py`)
- Barycentrically attached 3D tapered eyelashes & lacrimal caruncle / tear meniscus geometry
- Non-destructive persistence (`eye-before.glb`, `eye-config.json`, `eye-report.json`, `eye-refinement.npz`)
  and export-ready glTF 2.0 packing with physical corneal fallback materials & runtime shader metadata.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import io
import json
from pathlib import Path
import struct
import time
from typing import Any

import numpy as np
from PIL import Image

from .eye_details import (
    BarycentricMesh,
    PUPIL_TARGET_NAMES,
    build_pupil_morph_targets,
    build_tear_meniscus_and_caruncle,
)
from .eyelash_system import (
    EyelashRigData,
    build_anatomical_eyelash_rig,
    evaluate_lashes_on_deformed_head,
)
from .eye_reconstruction import (
    DEFAULT_CORNEA_IOR,
    SingleEyeFit,
    fit_character_eyes,
    load_ocular_topology,
    refine_eyeball_and_cornea_geometry,
)
from .eye_textures import (
    clean_eye_region_skin_texture,
    dual_eye_uvs,
    load_custom_eye_atlas,
    synthesize_eye_atlas,
)
from .eyelid_anatomy import (
    COMBINATION_CORRECTIVE_NAMES,
    EYELID_MORPH_NAMES,
    build_eyelid_deformation_system,
)
from .rig import Pack, correspondence
from .runtime import HEAD


@dataclass
class EyeRefinementConfig:
    """User-configurable ocular refinement parameters stored per job/revision."""
    enabled: bool = True
    pupil_left_mm: float | None = None        # None -> use character's fitted neutral pupil diameter
    pupil_right_mm: float | None = None
    auto_pupil: bool = True
    scene_illumination: float = 0.50          # normalized 0 (dark) .. 1 (bright)
    iris_detail: float = 1.0                  # 0.25 .. 1.60
    iris_hue_shift: float = 0.0               # -180 .. +180 degrees
    iris_saturation: float = 1.0              # 0.2 .. 1.8
    cornea_reflection: float = 1.0            # 0.0 .. 1.6
    cornea_refraction: float = 1.0            # 0.0 .. 1.5 (scales optical IOR 1.376 parallax)
    cornea_ior: float = DEFAULT_CORNEA_IOR    # 1.376 physical cornea refractive index
    cornea_bulge: float = 1.0                 # 0.7 .. 1.3
    sclera_vascular: float = 0.72             # 0.0 .. 1.0
    sclera_redness: float = 0.35              # 0.0 .. 1.0
    eyelid_contact: float = 0.85              # 0.0 .. 1.0
    upper_blink_ratio: float = 0.82           # 0.75 .. 0.90 upper lid closure share
    gaze_eyelid_follow: bool = True
    gaze_follow_strength: float = 1.0         # 0.0 .. 1.4
    texture_cleanup: float = 0.85             # 0.0 .. 1.0
    include_eyelashes: bool = True
    lash_density: float = 1.0                 # 0.5 .. 1.4
    lash_length: float = 1.0                  # 0.6 .. 1.3
    include_tear_meniscus: bool = True
    atlas_tile_size: int = 1024               # 512 or 1024 (dual atlas = 2*tile x tile)
    use_custom_texture: bool = True           # use jobs/<id>/custom-eye-texture.png when uploaded

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "EyeRefinementConfig":
        if not isinstance(data, dict):
            return cls()
        defaults = cls()
        kwargs: dict[str, Any] = {}
        for k, v in asdict(defaults).items():
            if k not in data or data[k] is None:
                kwargs[k] = v
                continue
            raw = data[k]
            if isinstance(v, bool):
                kwargs[k] = bool(raw)
            elif isinstance(v, int):
                kwargs[k] = int(raw)
            elif isinstance(v, float) or v is None:
                val = float(raw)
                if not np.isfinite(val):
                    val = v
                kwargs[k] = val
        # Physiological safety clamps
        kwargs["scene_illumination"] = float(np.clip(kwargs["scene_illumination"], 0.0, 1.0))
        kwargs["iris_detail"] = float(np.clip(kwargs["iris_detail"], 0.25, 1.6))
        kwargs["iris_hue_shift"] = float(np.clip(kwargs["iris_hue_shift"], -180.0, 180.0))
        kwargs["iris_saturation"] = float(np.clip(kwargs["iris_saturation"], 0.2, 1.8))
        kwargs["cornea_reflection"] = float(np.clip(kwargs["cornea_reflection"], 0.0, 1.6))
        kwargs["cornea_refraction"] = float(np.clip(kwargs["cornea_refraction"], 0.0, 1.5))
        kwargs["cornea_ior"] = float(np.clip(kwargs["cornea_ior"], 1.30, 1.45))
        kwargs["cornea_bulge"] = float(np.clip(kwargs["cornea_bulge"], 0.7, 1.3))
        kwargs["sclera_vascular"] = float(np.clip(kwargs["sclera_vascular"], 0.0, 1.0))
        kwargs["sclera_redness"] = float(np.clip(kwargs["sclera_redness"], 0.0, 1.0))
        kwargs["eyelid_contact"] = float(np.clip(kwargs["eyelid_contact"], 0.0, 1.0))
        kwargs["upper_blink_ratio"] = float(np.clip(kwargs["upper_blink_ratio"], 0.75, 0.90))
        kwargs["gaze_follow_strength"] = float(np.clip(kwargs["gaze_follow_strength"], 0.0, 1.4))
        kwargs["texture_cleanup"] = float(np.clip(kwargs["texture_cleanup"], 0.0, 1.0))
        kwargs["lash_density"] = float(np.clip(kwargs["lash_density"], 0.5, 1.4))
        kwargs["lash_length"] = float(np.clip(kwargs["lash_length"], 0.6, 1.3))
        kwargs["atlas_tile_size"] = 512 if int(kwargs["atlas_tile_size"]) <= 512 else 1024
        if kwargs["pupil_left_mm"] is not None:
            kwargs["pupil_left_mm"] = float(np.clip(kwargs["pupil_left_mm"], 2.0, 8.0))
        if kwargs["pupil_right_mm"] is not None:
            kwargs["pupil_right_mm"] = float(np.clip(kwargs["pupil_right_mm"], 2.0, 8.0))
        return cls(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_glb_image(pack: Pack, image_index: int) -> Image.Image:
    im_desc = pack.doc["images"][image_index]
    bv = pack.doc["bufferViews"][im_desc["bufferView"]]
    off = bv.get("byteOffset", 0)
    raw = bytes(pack.data[off : off + bv["byteLength"]])
    return Image.open(io.BytesIO(raw)).convert("RGB")


def _encode_png(image: Image.Image, compress_level: int = 3) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG", compress_level=compress_level)
    return buf.getvalue()


def _mesh_normals(v: np.ndarray, faces: np.ndarray) -> np.ndarray:
    a, b, c = v[faces].transpose(1, 0, 2)
    fn = np.cross(b - a, c - a)
    vn = np.zeros_like(v, dtype=np.float64)
    for i in range(3):
        np.add.at(vn, faces[:, i], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-10)
    return vn.astype(np.float32)


def _split_uv_section(
    v: np.ndarray,
    normals: np.ndarray,
    faces: np.ndarray,
    tri_uvs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deduplicate (vertex_id, uv) pairs for a section, preserving exact triangle order."""
    flat_v = faces.reshape(-1)
    flat_uv = tri_uvs.reshape(-1, 2)
    # Round UVs to 1e-5 for exact deduplication without collapsing distinct seams
    keys = np.column_stack([
        flat_v.astype(np.int64),
        np.round(flat_uv[:, 0] * 100000.0).astype(np.int64),
        np.round(flat_uv[:, 1] * 100000.0).astype(np.int64),
    ])
    _, first_idx, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first_idx)
    remap_inv = np.empty_like(order)
    remap_inv[order] = np.arange(len(order))
    first_sorted = first_idx[order]
    new_faces = remap_inv[inv].reshape(-1, 3).astype(np.uint32)
    orig_vids = flat_v[first_sorted].astype(np.int32)
    pos = v[orig_vids].astype(np.float32)
    nrm = normals[orig_vids].astype(np.float32)
    uv = flat_uv[first_sorted].astype(np.float32)
    # glTF UV origin is top-left (V = 1 - V_obj)
    uv[:, 1] = 1.0 - uv[:, 1]
    return pos, nrm, uv, new_faces, orig_vids


def _pack_refined_face_glb(
    vertices_m: np.ndarray,
    skin_img: Image.Image,
    eye_albedo_img: Image.Image,
    eye_normal_img: Image.Image,
    mouth_img: Image.Image | None,
    mouth_uv_src: tuple[np.ndarray | None, np.ndarray | None],
    aux_meshes: list[BarycentricMesh],
    fits: dict[str, SingleEyeFit],
    config: EyeRefinementConfig,
    pupil_meta: dict[str, Any],
    eyelid_diag: dict[str, Any] | None = None,
    skin_geom_orig: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    head_npz: Path | None = None,
) -> bytes:
    """Pack a clean, self-contained glTF 2.0 GLB preserving exact GNM correspondence + ocular assets."""
    topo = load_ocular_topology(head_npz)
    g = topo.groups
    faces = topo.triangles
    v = vertices_m.astype(np.float64)
    nrm_all = _mesh_normals(v, faces)

    skin_f = g["skin"][faces].all(1)
    eye_f = g["eye_interiors"][faces].all(1)
    cornea_f = g["eye_exteriors"][faces].all(1)
    mouth_f = ~(skin_f | eye_f | cornea_f)

    bin_buf = bytearray()
    buffer_views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []
    images: list[dict[str, Any]] = []
    textures: list[dict[str, Any]] = []

    def add_view(raw: bytes, target: int | None = None) -> int:
        pad = (-len(bin_buf)) % 4
        if pad:
            bin_buf.extend(b"\x00" * pad)
        off = len(bin_buf)
        bin_buf.extend(raw)
        bv: dict[str, Any] = {"buffer": 0, "byteOffset": off, "byteLength": len(raw)}
        if target is not None:
            bv["target"] = target
        idx = len(buffer_views)
        buffer_views.append(bv)
        return idx

    def add_accessor(arr: np.ndarray, acc_type: str, comp_type: int, target: int | None = None, minmax: bool = False) -> int:
        bv_idx = add_view(np.ascontiguousarray(arr).tobytes(), target=target)
        acc: dict[str, Any] = {
            "bufferView": bv_idx,
            "componentType": comp_type,
            "count": int(len(arr)),
            "type": acc_type,
        }
        if minmax:
            acc["min"] = np.asarray(arr).min(axis=0).astype(float).tolist()
            acc["max"] = np.asarray(arr).max(axis=0).astype(float).tolist()
        idx = len(accessors)
        accessors.append(acc)
        return idx

    def add_image(img: Image.Image) -> int:
        png = _encode_png(img, compress_level=3)
        bv_idx = add_view(png)
        im_idx = len(images)
        images.append({"bufferView": bv_idx, "mimeType": "image/png"})
        tex_idx = len(textures)
        textures.append({"source": im_idx, "sampler": 0})
        return tex_idx

    tex_skin = add_image(skin_img)
    tex_eye_albedo = add_image(eye_albedo_img)
    tex_eye_normal = add_image(eye_normal_img)
    tex_mouth = add_image(mouth_img) if mouth_img is not None else None

    # Materials: standard glTF 2.0 + KHR_materials_specular/ior/transmission fallbacks
    # so the character renders cleanly in Blender, Three.js, glTF-Viewer, and Tensora Studio!
    materials: list[dict[str, Any]] = [
        {
            "name": "Portrait",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": tex_skin},
                "roughnessFactor": 0.74,
                "metallicFactor": 0.0,
            },
            "doubleSided": False,
        },
        {
            "name": "Eyes",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": tex_eye_albedo},
                "roughnessFactor": 0.78,
                "metallicFactor": 0.0,
            },
            "normalTexture": {"index": tex_eye_normal, "scale": 0.65},
            "doubleSided": False,
            "extensions": {
                "KHR_materials_specular": {"specularFactor": 0.04},
            },
            "extras": {
                "ocularAtlas": "dual_polar_v1",
                "pupilMeta": pupil_meta,
            },
        },
        {
            "name": "Clear cornea",
            "pbrMetallicRoughness": {
                "baseColorFactor": [1.0, 1.0, 1.0, 0.025],
                "roughnessFactor": 0.012,
                "metallicFactor": 0.0,
            },
            "alphaMode": "BLEND",
            "doubleSided": False,
            "extensions": {
                "KHR_materials_ior": {"ior": round(float(config.cornea_ior), 4)},
                "KHR_materials_specular": {"specularFactor": 1.0},
                "KHR_materials_transmission": {"transmissionFactor": 0.96},
            },
            "extras": {
                "eyeShader": {
                    "ior": round(float(config.cornea_ior), 4),
                    "reflectionStrength": round(float(config.cornea_reflection), 3),
                    "refractionStrength": round(float(config.cornea_refraction), 3),
                    "fallbackNote": (
                        "Standard glTF viewers use KHR_materials_transmission + KHR_materials_ior (1.376) "
                        "or alphaMode BLEND specular fallback. Tensora Studio WebGL adds real-time Snell "
                        "parallax iris refraction and dynamic catchlights."
                    ),
                }
            },
        },
        {
            "name": "Mouth",
            "pbrMetallicRoughness": (
                {
                    "baseColorTexture": {"index": tex_mouth},
                    "roughnessFactor": 0.42,
                    "metallicFactor": 0.0,
                }
                if tex_mouth is not None
                else {
                    "baseColorFactor": [1.0, 1.0, 1.0, 1.0] if mouth_uv_src[0] is not None else [0.86, 0.82, 0.78, 1.0],
                    "roughnessFactor": 0.42,
                    "metallicFactor": 0.0,
                }
            ),
            "doubleSided": False,
        },
    ]

    meshes: list[dict[str, Any]] = []
    nodes: list[dict[str, Any]] = []

    def add_mesh_node(
        name: str,
        pos: np.ndarray,
        nrm: np.ndarray,
        uv: np.ndarray | None,
        idx_arr: np.ndarray,
        mat_idx: int,
        extras: dict[str, Any] | None = None,
    ) -> None:
        attrs: dict[str, int] = {
            "POSITION": add_accessor(pos.astype("<f4"), "VEC3", 5126, target=34962, minmax=True),
        }
        if uv is not None:
            attrs["TEXCOORD_0"] = add_accessor(uv.astype("<f4"), "VEC2", 5126, target=34962)
        attrs["NORMAL"] = add_accessor(nrm.astype("<f4"), "VEC3", 5126, target=34962)

        flat_i = idx_arr.reshape(-1)
        if len(pos) < 65536:
            idx_acc = add_accessor(flat_i.astype("<u2"), "SCALAR", 5123, target=34963)
        else:
            idx_acc = add_accessor(flat_i.astype("<u4"), "SCALAR", 5125, target=34963)

        m_entry: dict[str, Any] = {
            "name": name,
            "primitives": [{"attributes": attrs, "indices": idx_acc, "material": mat_idx, "mode": 4}],
        }
        if extras:
            m_entry["extras"] = extras
        m_idx = len(meshes)
        meshes.append(m_entry)
        nodes.append({"name": name, "mesh": m_idx})

    # 1. GNM Head (skin) — preserve EXACT original TEXCOORD_0 & index layout (handles both 2048x2048 & 2048x3072 atlases!)
    if skin_geom_orig is not None:
        skin_remap, skin_uv_gltf, skin_idx_orig = skin_geom_orig
        p_s = v[skin_remap].astype(np.float32)
        n_s = nrm_all[skin_remap].astype(np.float32)
        add_mesh_node("GNM Head", p_s, n_s, skin_uv_gltf.astype(np.float32), skin_idx_orig.astype(np.uint32), 0)
    else:
        p_s, n_s, uv_s, f_s, _ = _split_uv_section(v, nrm_all, faces[skin_f], topo.triangle_uvs[skin_f])
        add_mesh_node("GNM Head", p_s, n_s, uv_s, f_s, 0)

    # 2. Eyes (dedicated dual-eye polar UV atlas!)
    eye_uv = dual_eye_uvs(topo, eye_f)
    p_e, n_e, uv_e, f_e, _ = _split_uv_section(v, nrm_all, faces[eye_f], eye_uv)
    add_mesh_node("Eyes", p_e, n_e, uv_e, f_e, 1)

    # 3. Corneal surface (no UV required; pure optical shell matching GNM topology)
    cornea_faces_raw = faces[cornea_f]
    c_unique, c_inv = np.unique(cornea_faces_raw.reshape(-1), return_inverse=True)
    p_c = v[c_unique].astype(np.float32)
    n_c = nrm_all[c_unique].astype(np.float32)
    f_c = c_inv.reshape(-1, 3).astype(np.uint32)
    add_mesh_node("Corneal surface", p_c, n_c, None, f_c, 2)

    # 4. Mouth (preserve original mouth UVs/texture or vertex colors untouched!)
    mouth_col_orig, mouth_uv_orig = mouth_uv_src
    mouth_faces_raw = faces[mouth_f]
    m_unique, m_inv = np.unique(mouth_faces_raw.reshape(-1), return_inverse=True)
    p_m = v[m_unique].astype(np.float32)
    n_m = nrm_all[m_unique].astype(np.float32)
    f_m = m_inv.reshape(-1, 3).astype(np.uint32)
    if tex_mouth is not None:
        if mouth_uv_orig is not None and len(mouth_uv_orig) == len(m_unique):
            uv_m = mouth_uv_orig.astype(np.float32)
        else:
            p_m, n_m, uv_m, f_m, _ = _split_uv_section(v, nrm_all, mouth_faces_raw, topo.triangle_uvs[mouth_f])
        add_mesh_node("Mouth", p_m, n_m, uv_m, f_m, 3)
    else:
        add_mesh_node("Mouth", p_m, n_m, None, f_m, 3)
        if mouth_col_orig is not None and len(mouth_col_orig) == len(p_m):
            col_acc = add_accessor(mouth_col_orig.astype("<f4"), "VEC4" if mouth_col_orig.shape[1] == 4 else "VEC3", 5126, target=34962)
            meshes[-1]["primitives"][0]["attributes"]["COLOR_0"] = col_acc

    # 5+. Compatible Supplementary Ocular Meshes (Eyelashes, TearMeniscus)
    for aux in aux_meshes:
        mp = aux.material_params
        mat_idx = len(materials)
        mat: dict[str, Any] = {
            "name": aux.name,
            "pbrMetallicRoughness": {
                "baseColorFactor": mp.get("baseColorFactor", [0.06, 0.05, 0.045, 1.0]),
                "roughnessFactor": float(mp.get("roughnessFactor", 0.4)),
                "metallicFactor": float(mp.get("metallicFactor", 0.0)),
            },
            "doubleSided": bool(mp.get("doubleSided", True)),
        }
        if mp.get("alphaMode"):
            mat["alphaMode"] = mp["alphaMode"]
        ext: dict[str, Any] = {}
        if "specularFactor" in mp:
            ext["KHR_materials_specular"] = {"specularFactor": float(mp["specularFactor"])}
        if "ior" in mp:
            ext["KHR_materials_ior"] = {"ior": float(mp["ior"])}
        if ext:
            mat["extensions"] = ext
        materials.append(mat)
        # Flip V to glTF top-left UV origin so UV.y matches identically in Blender & Three.js!
        aux_uv = aux.uvs.copy()
        aux_uv[:, 1] = 1.0 - aux_uv[:, 1]
        add_mesh_node(
            aux.name,
            aux.vertices_m,
            aux.normals,
            aux_uv,
            aux.triangles,
            mat_idx,
            extras={"ocularAuxiliary": aux.name},
        )

    pad = (-len(bin_buf)) % 4
    if pad:
        bin_buf.extend(b"\x00" * pad)

    doc: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "TENSORA 3D Studio · Ocular Refinement"},
        "extensionsUsed": ["KHR_materials_specular", "KHR_materials_ior", "KHR_materials_transmission"],
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "textures": textures,
        "images": images,
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_buf)}],
        "extras": {
            "eyeRefinement": {
                "version": 1,
                "config": config.to_dict(),
                "left": fits["left"].to_dict(),
                "right": fits["right"].to_dict(),
                "pupilMeta": pupil_meta,
                "eyelidDiagnostics": eyelid_diag or {},
            }
        },
    }

    jbytes = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode("utf-8")
    jbytes += b" " * (-len(jbytes) % 4)
    total = 12 + 8 + len(jbytes) + 8 + len(bin_buf)
    header = struct.pack("<4sIII4s", b"glTF", 2, total, len(jbytes), b"JSON")
    bin_hdr = struct.pack("<I4s", len(bin_buf), b"BIN\0")
    return header + jbytes + bin_hdr + bytes(bin_buf)


def refine_job_eyes(
    job_dir: Path | str,
    config: EyeRefinementConfig | dict[str, Any] | None = None,
    *,
    head_npz: Path | None = None,
) -> dict[str, Any]:
    """Run the non-destructive Eye Refinement stage on a completed face job directory.

    - Preserves original unrefined `model.glb` as `eye-before.glb` on first run so users
      can compare Before/After or re-refine non-destructively from the original mesh!
    - Always runs cleanly on pure Python/NumPy/OpenCV/PIL without requiring Blender.
    - Persists `eye-config.json`, `eye-report.json`, and `eye-refinement.npz` (containing
      pupil morph targets & auxiliary lash/meniscus barycentric bindings for `engine/rig.py`).
    """
    t0 = time.perf_counter()
    job = Path(job_dir).resolve()
    cfg = config if isinstance(config, EyeRefinementConfig) else EyeRefinementConfig.from_dict(config)

    model_path = job / "model.glb"
    before_path = job / "eye-before.glb"
    if not model_path.is_file():
        raise FileNotFoundError(f"Missing model.glb in {job}")

    # Preserve pristine pre-eye-refinement GLB for non-destructive re-runs & A/B compare
    if not before_path.is_file():
        before_path.write_bytes(model_path.read_bytes())

    source_glb = before_path
    pack = Pack(source_glb)
    topo = load_ocular_topology(head_npz)
    with np.load(Path(head_npz or HEAD), allow_pickle=False) as ref:
        orig_vertices_m, orig_maps = correspondence(pack, "face", ref, topo.groups)

    # Extract original GNM Head skin image, exact UV buffer, indices, and remap so both
    # 2048x2048 (face.py) and 2048x3072 (portrait.py with ear tiles) atlases stay 100% exact!
    skin_prim = pack.doc["meshes"][0]["primitives"][0]
    skin_mat = pack.doc["materials"][skin_prim["material"]]
    skin_tex_idx = skin_mat["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    skin_img_orig = _extract_glb_image(pack, pack.doc["textures"][skin_tex_idx]["source"])
    skin_pos_key = skin_prim["attributes"]["POSITION"]
    skin_remap = orig_maps[skin_pos_key].astype(np.int32)
    skin_uv_acc = pack.doc["accessors"][skin_prim["attributes"]["TEXCOORD_0"]]
    skin_uv_bv = pack.doc["bufferViews"][skin_uv_acc["bufferView"]]
    skin_uv_off = skin_uv_bv.get("byteOffset", 0) + skin_uv_acc.get("byteOffset", 0)
    skin_uv_orig = np.frombuffer(
        pack.data, dtype="<f4", count=skin_uv_acc["count"] * 2, offset=skin_uv_off
    ).reshape(-1, 2).copy()
    skin_idx_orig = pack.read(skin_prim["indices"]).reshape(-1, 3).astype(np.uint32).copy()
    skin_tri_uvs_gltf = skin_uv_orig[skin_idx_orig]  # (F_skin, 3, 2) in glTF UV coords!

    mouth_prim = pack.doc["meshes"][3]["primitives"][0]
    mouth_img_orig: Image.Image | None = None
    mouth_uv_orig: np.ndarray | None = None
    mouth_col_orig: np.ndarray | None = None
    if "material" in mouth_prim:
        mouth_mat = pack.doc["materials"][mouth_prim["material"]]
        m_tex_ref = mouth_mat.get("pbrMetallicRoughness", {}).get("baseColorTexture")
        if m_tex_ref is not None:
            mouth_img_orig = _extract_glb_image(pack, pack.doc["textures"][m_tex_ref["index"]]["source"])
    if "TEXCOORD_0" in mouth_prim["attributes"]:
        mouth_uv_acc = pack.doc["accessors"][mouth_prim["attributes"]["TEXCOORD_0"]]
        mouth_uv_bv = pack.doc["bufferViews"][mouth_uv_acc["bufferView"]]
        mouth_uv_off = mouth_uv_bv.get("byteOffset", 0) + mouth_uv_acc.get("byteOffset", 0)
        mouth_uv_orig = np.frombuffer(
            pack.data, dtype="<f4", count=mouth_uv_acc["count"] * 2, offset=mouth_uv_off
        ).reshape(-1, 2).copy()
    if "COLOR_0" in mouth_prim["attributes"]:
        col_acc = pack.doc["accessors"][mouth_prim["attributes"]["COLOR_0"]]
        col_bv = pack.doc["bufferViews"][col_acc["bufferView"]]
        col_off = col_bv.get("byteOffset", 0) + col_acc.get("byteOffset", 0)
        n_comp = 4 if col_acc["type"] == "VEC4" else 3
        if col_acc["componentType"] == 5126:
            mouth_col_orig = np.frombuffer(pack.data, dtype="<f4", count=col_acc["count"] * n_comp, offset=col_off).reshape(-1, n_comp).copy()
        elif col_acc["componentType"] == 5121:
            mouth_col_orig = (np.frombuffer(pack.data, dtype="u1", count=col_acc["count"] * n_comp, offset=col_off).reshape(-1, n_comp).astype(np.float32) / 255.0)

    # 1. Character-specific multi-view eye landmark & appearance fitting (Section 2)
    fits = fit_character_eyes(orig_vertices_m, job_dir=job, head_npz=head_npz)

    # 2. Optical eyeball, cornea, concave iris/pupil, and neutral eyelid contact refinement (Sections 3 & 10)
    refined_m, geom_metrics = refine_eyeball_and_cornea_geometry(
        orig_vertices_m,
        fits,
        head_npz=head_npz,
        cornea_bulge_scale=cfg.cornea_bulge,
        eyelid_contact_strength=cfg.eyelid_contact,
    )

    # 3. Synthesize dual-eye photorealistic iris + vascular sclera albedo & normal maps,
    #    OR load user-uploaded custom eye texture when present!
    custom_tex_path = job / "custom-eye-texture.png"
    custom_tex_info: dict[str, Any] | None = None
    if cfg.use_custom_texture and custom_tex_path.is_file():
        eye_albedo_img, eye_normal_img, custom_tex_info = load_custom_eye_atlas(
            custom_tex_path,
            tile_size=cfg.atlas_tile_size,
            iris_hue_shift=cfg.iris_hue_shift,
            iris_saturation=cfg.iris_saturation,
        )
    else:
        seed_int = int(hashlib.sha256(job.name.encode("utf-8")).hexdigest()[:8], 16) % 100000
        eye_albedo_img, eye_normal_img = synthesize_eye_atlas(
            fits,
            tile_size=cfg.atlas_tile_size,
            seed=seed_int,
            iris_detail=cfg.iris_detail,
            iris_hue_shift=cfg.iris_hue_shift,
            iris_saturation=cfg.iris_saturation,
            sclera_vascular=cfg.sclera_vascular,
            sclera_redness=cfg.sclera_redness,
        )

    # 4. Clean photographic texture artifacts around eye sockets & lashlines on `GNM Head` (Section 4)
    skin_clean_img, clean_metrics = clean_eye_region_skin_texture(
        skin_img_orig,
        topo,
        strength=cfg.texture_cleanup,
        skin_tri_uvs_gltf=skin_tri_uvs_gltf,
    )

    # 5. Build 4 independent nonlinear radial pupil dilation/constriction morph targets (Section 6)
    pupil_deltas, pupil_meta = build_pupil_morph_targets(refined_m, fits, head_npz=head_npz)

    # 5b. Build anatomical curved eyelid blink, gaze-follow, squint, collision proxy & 9 combination correctives!
    eyelid_sys = build_eyelid_deformation_system(
        refined_m,
        fits,
        head_npz=head_npz,
        upper_blink_ratio=cfg.upper_blink_ratio,
    )
    eyelid_deltas = eyelid_sys["eyelid_deltas_m"]
    combo_correctives = eyelid_sys["combination_correctives_m"]
    eyelid_diag = eyelid_sys["diagnostics"]
    proxies = eyelid_sys["proxies"]

    # 6. Build character-fitted anatomical 3D eyelashes (barycentric roots + tangent-frame transport + collision!)
    aux_meshes: list[BarycentricMesh] = []
    lash_rig: EyelashRigData | None = None
    lash_morph_deltas: dict[str, np.ndarray] = {}
    lash_pose_metrics: dict[str, Any] = {}
    if cfg.include_eyelashes:
        lash_rig = build_anatomical_eyelash_rig(
            refined_m,
            fits,
            proxies,
            job_dir=job,
            head_npz=head_npz,
            density_scale=cfg.lash_density,
            length_scale=cfg.lash_length,
            seed=seed_int + 7,
        )
        aux_meshes.append(lash_rig.neutral_mesh)
        # Precompute rotation-transported, length-preserving, collision-solved lash morph deltas
        # for EVERY eyelid morph target and combination corrective!
        base_lash_v = lash_rig.neutral_mesh.vertices_m.astype(np.float64)
        for ename, edelta in eyelid_deltas.items():
            # Apply rotating gaze axis for gaze-follow targets
            g_axes = None
            if "GazeUp" in ename:
                g_axes = {s: proxies[s].rotated_axis(-20.0, 0.0) for s in ("left", "right")}
            elif "GazeDown" in ename:
                g_axes = {s: proxies[s].rotated_axis(22.0, 0.0) for s in ("left", "right")}
            lv, _, lmet = evaluate_lashes_on_deformed_head(
                lash_rig, refined_m, refined_m + edelta, proxies, head_npz=head_npz, gaze_axes=g_axes
            )
            lash_morph_deltas[ename] = (lv.astype(np.float64) - base_lash_v).astype(np.float32)
            lash_pose_metrics[ename] = lmet
        for cname, cdelta in combo_correctives.items():
            lv, _, lmet = evaluate_lashes_on_deformed_head(
                lash_rig, refined_m, refined_m + cdelta, proxies, head_npz=head_npz
            )
            lash_morph_deltas[cname] = (lv.astype(np.float64) - base_lash_v).astype(np.float32)
            lash_pose_metrics[cname] = lmet

        # Re-run skin cleanup with detected eyeliner preservation so dramatic eyeliner stays crisp!
        skin_clean_img, clean_metrics = clean_eye_region_skin_texture(
            skin_img_orig,
            topo,
            strength=cfg.texture_cleanup,
            skin_tri_uvs_gltf=skin_tri_uvs_gltf,
            preserve_eyeliner=lash_rig.profile.eyeliner_detected,
        )

    if cfg.include_tear_meniscus:
        meniscus = build_tear_meniscus_and_caruncle(refined_m, fits, head_npz=head_npz)
        aux_meshes.append(meniscus)

    if cfg.pupil_left_mm is None:
        cfg.pupil_left_mm = pupil_meta["left"]["neutral_pupil_diameter_mm"]
    if cfg.pupil_right_mm is None:
        cfg.pupil_right_mm = pupil_meta["right"]["neutral_pupil_diameter_mm"]

    # 7. Pack refined export-ready GLB
    glb_bytes = _pack_refined_face_glb(
        refined_m,
        skin_clean_img,
        eye_albedo_img,
        eye_normal_img,
        mouth_img_orig,
        (mouth_col_orig, mouth_uv_orig),
        aux_meshes,
        fits,
        cfg,
        pupil_meta,
        eyelid_diag=eyelid_diag,
        skin_geom_orig=(skin_remap, skin_uv_orig, skin_idx_orig),
        head_npz=head_npz,
    )
    tmp_glb = job / ".model-eye.glb.tmp"
    tmp_glb.write_bytes(glb_bytes)
    tmp_glb.replace(model_path)

    # Update model.obj geometry as well for consistency
    obj_path = job / "model.obj"
    if obj_path.is_file():
        with obj_path.open("w", encoding="ascii", newline="\n") as stream:
            stream.write("# TENSORA 3D Studio - head with ocular refinement, Y up, metres\n")
            np.savetxt(stream, refined_m, fmt="v %.8f %.8f %.8f")
            np.savetxt(stream, topo.triangles + 1, fmt="f %d %d %d")

    # Save binary refinement payload for engine/rig.py (pupil targets + barycentric aux bindings + eye centers)
    npz_payload: dict[str, Any] = {
        "refined_vertices_m": refined_m.astype(np.float32),
        "left_eye_center_m": (fits["left"].rotation_center_mm / 1000.0).astype(np.float32),
        "right_eye_center_m": (fits["right"].rotation_center_mm / 1000.0).astype(np.float32),
        "left_eye_radius_m": np.array([fits["left"].eyeball_radius_mm / 1000.0], dtype=np.float32),
        "right_eye_radius_m": np.array([fits["right"].eyeball_radius_mm / 1000.0], dtype=np.float32),
    }
    for pname in PUPIL_TARGET_NAMES:
        npz_payload[f"pupil_{pname}"] = pupil_deltas[pname]
    eyelid_all_names = list(EYELID_MORPH_NAMES) + list(COMBINATION_CORRECTIVE_NAMES)
    npz_payload["eyelid_target_names"] = np.asarray(eyelid_all_names, dtype="<U48")
    for ename in EYELID_MORPH_NAMES:
        npz_payload[f"eyelid_{ename}"] = eyelid_deltas[ename]
    for cname in COMBINATION_CORRECTIVE_NAMES:
        npz_payload[f"eyelid_{cname}"] = combo_correctives[cname]
    # Store stable anatomical region masks for reuse
    for side in ("left", "right"):
        reg = eyelid_sys["regions"][side]
        npz_payload[f"eyelid_{side}_upper_influence"] = reg.upper_influence.astype(np.float32)
        npz_payload[f"eyelid_{side}_lower_influence"] = reg.lower_influence.astype(np.float32)
        npz_payload[f"eyelid_{side}_upper_margin"] = reg.upper_margin.astype(np.int32)
        npz_payload[f"eyelid_{side}_lower_margin"] = reg.lower_margin.astype(np.int32)
    aux_names = []
    for aux in aux_meshes:
        aux_names.append(aux.name)
        npz_payload[f"aux_{aux.name}_parent_tris"] = aux.parent_tris
        npz_payload[f"aux_{aux.name}_bary_coords"] = aux.bary_coords
        npz_payload[f"aux_{aux.name}_local_offsets_m"] = aux.local_offsets_m
    if lash_rig is not None:
        # Store complete per-strand anatomical lash attachment + LOD + collision-solved morph deltas
        npz_payload["lash_strand_tri_idx"] = lash_rig.strand_tri_idx
        npz_payload["lash_strand_bary"] = lash_rig.strand_bary.astype(np.float32)
        npz_payload["lash_strand_neutral_frame"] = lash_rig.strand_neutral_frame.astype(np.float32)
        npz_payload["lash_strand_local_curve_m"] = lash_rig.strand_local_curve_m.astype(np.float32)
        npz_payload["lash_strand_curvature"] = lash_rig.strand_curvature
        npz_payload["lash_strand_length_mm"] = lash_rig.strand_length_mm
        npz_payload["lash_strand_lod_keep"] = lash_rig.strand_lod_keep
        for mname, ldelta in lash_morph_deltas.items():
            npz_payload[f"aux_Eyelashes_eyelid_{mname}"] = ldelta
    npz_payload["aux_names"] = np.asarray(aux_names, dtype="<U32")
    np.savez_compressed(job / "eye-refinement.npz", **npz_payload)

    elapsed_s = round(time.perf_counter() - t0, 3)
    report: dict[str, Any] = {
        "version": 1,
        "applied": True,
        "elapsed_s": elapsed_s,
        "config": cfg.to_dict(),
        "left": fits["left"].to_dict(),
        "right": fits["right"].to_dict(),
        "geometry_metrics": geom_metrics,
        "texture_cleanup": clean_metrics,
        "custom_eye_texture": custom_tex_info,
        "pupil_targets": pupil_meta,
        "eyelid_diagnostics": eyelid_diag,
        "eyelid_targets": eyelid_all_names,
        "eyelash_audit": lash_rig.audit if lash_rig is not None else None,
        "eyelash_metrics": lash_pose_metrics,
        "auxiliary_meshes": {
            aux.name: {"vertices": int(len(aux.vertices_m)), "triangles": int(len(aux.triangles))}
            for aux in aux_meshes
        },
        "has_before_backup": before_path.is_file(),
    }
    (job / "eye-config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
    (job / "eye-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def revert_job_eyes(job_dir: Path | str) -> dict[str, Any]:
    """Restore pre-eye-refinement `model.glb` cleanly (non-destructive undo)."""
    job = Path(job_dir).resolve()
    before_path = job / "eye-before.glb"
    model_path = job / "model.glb"
    if not before_path.is_file():
        return {"reverted": False, "reason": "No pre-refinement backup found."}
    model_path.write_bytes(before_path.read_bytes())
    for extra in ("eye-refinement.npz", "eye-report.json"):
        p = job / extra
        if p.is_file():
            p.unlink()
    cfg_path = job / "eye-config.json"
    if cfg_path.is_file():
        try:
            cfg = json.loads(cfg_path.read_text("utf-8"))
            cfg["enabled"] = False
            cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        except Exception:
            pass
    return {"reverted": True}

