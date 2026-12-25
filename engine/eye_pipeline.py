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
    build_barycentric_eyelashes,
    build_pupil_morph_targets,
    build_tear_meniscus_and_caruncle,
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
    synthesize_eye_atlas,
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
    texture_cleanup: float = 0.85             # 0.0 .. 1.0
    include_eyelashes: bool = True
    lash_density: float = 1.0                 # 0.5 .. 1.4
    lash_length: float = 1.0                  # 0.6 .. 1.3
    include_tear_meniscus: bool = True
    atlas_tile_size: int = 1024               # 512 or 1024 (dual atlas = 2*tile x tile)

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
    mouth_img: Image.Image,
    mouth_uv_src: tuple[np.ndarray, np.ndarray],
    aux_meshes: list[BarycentricMesh],
    fits: dict[str, SingleEyeFit],
    config: EyeRefinementConfig,
    pupil_meta: dict[str, Any],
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
    tex_mouth = add_image(mouth_img)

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
                "roughnessFactor": 0.16,
                "metallicFactor": 0.0,
            },
            "normalTexture": {"index": tex_eye_normal, "scale": 0.85},
            "doubleSided": False,
            "extensions": {
                "KHR_materials_specular": {"specularFactor": 0.55},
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
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": tex_mouth},
                "roughnessFactor": 0.72,
                "metallicFactor": 0.0,
            },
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

    # 1. GNM Head (skin)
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

    # 4. Mouth (preserve original mouth UVs & texture untouched!)
    mouth_v_orig, mouth_uv_orig = mouth_uv_src
    # Map mouth triangles to original mouth UV buffer via nearest vertex id matching
    mouth_faces_raw = faces[mouth_f]
    m_unique, m_inv = np.unique(mouth_faces_raw.reshape(-1), return_inverse=True)
    p_m = v[m_unique].astype(np.float32)
    n_m = nrm_all[m_unique].astype(np.float32)
    f_m = m_inv.reshape(-1, 3).astype(np.uint32)
    if mouth_uv_orig is not None and len(mouth_uv_orig) == len(m_unique):
        uv_m = mouth_uv_orig.astype(np.float32)
    else:
        # Fallback: compute mouth UVs from template triangle_uvs
        _, _, uv_m_alt, f_m_alt, _ = _split_uv_section(v, nrm_all, mouth_faces_raw, topo.triangle_uvs[mouth_f])
        p_m, n_m, uv_m, f_m, _ = _split_uv_section(v, nrm_all, mouth_faces_raw, topo.triangle_uvs[mouth_f])
    add_mesh_node("Mouth", p_m, n_m, uv_m, f_m, 3)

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
        add_mesh_node(
            aux.name,
            aux.vertices_m,
            aux.normals,
            aux.uvs,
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
        orig_vertices_m, _ = correspondence(pack, "face", ref, topo.groups)

    # Extract original skin & mouth images and mouth UVs
    skin_mat = pack.doc["materials"][pack.doc["meshes"][0]["primitives"][0]["material"]]
    skin_tex_idx = skin_mat["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    skin_img_orig = _extract_glb_image(pack, pack.doc["textures"][skin_tex_idx]["source"])

    mouth_prim = pack.doc["meshes"][3]["primitives"][0]
    mouth_mat = pack.doc["materials"][mouth_prim["material"]]
    mouth_tex_idx = mouth_mat["pbrMetallicRoughness"]["baseColorTexture"]["index"]
    mouth_img_orig = _extract_glb_image(pack, pack.doc["textures"][mouth_tex_idx]["source"])
    mouth_uv_acc = pack.doc["accessors"][mouth_prim["attributes"]["TEXCOORD_0"]]
    mouth_uv_bv = pack.doc["bufferViews"][mouth_uv_acc["bufferView"]]
    mouth_uv_off = mouth_uv_bv.get("byteOffset", 0) + mouth_uv_acc.get("byteOffset", 0)
    mouth_uv_orig = np.frombuffer(
        pack.data, dtype="<f4", count=mouth_uv_acc["count"] * 2, offset=mouth_uv_off
    ).reshape(-1, 2).copy()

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

    # 3. Synthesize dual-eye photorealistic iris + vascular sclera albedo & normal maps (Sections 5 & 9)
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
    )

    # 5. Build 4 independent nonlinear radial pupil dilation/constriction morph targets (Section 6)
    pupil_deltas, pupil_meta = build_pupil_morph_targets(refined_m, fits, head_npz=head_npz)

    # Apply initial manual pupil diameters to neutral mesh if explicitly requested?
    # Keep neutral mesh at fitted neutral pupil diameter so morph targets stay strictly symmetric & clean;
    # Studio UI / rig applies manual pupil diameters live via the morph weights!
    if cfg.pupil_left_mm is None:
        cfg.pupil_left_mm = pupil_meta["left"]["neutral_pupil_diameter_mm"]
    if cfg.pupil_right_mm is None:
        cfg.pupil_right_mm = pupil_meta["right"]["neutral_pupil_diameter_mm"]

    # 6. Construct barycentrically attached 3D eyelashes & tear meniscus/caruncle (Sections 11 & 12)
    aux_meshes: list[BarycentricMesh] = []
    if cfg.include_eyelashes:
        lashes = build_barycentric_eyelashes(
            refined_m,
            fits,
            head_npz=head_npz,
            density_scale=cfg.lash_density,
            length_scale=cfg.lash_length,
            seed=seed_int + 7,
        )
        aux_meshes.append(lashes)
    if cfg.include_tear_meniscus:
        meniscus = build_tear_meniscus_and_caruncle(refined_m, fits, head_npz=head_npz)
        aux_meshes.append(meniscus)

    # 7. Pack refined export-ready GLB
    glb_bytes = _pack_refined_face_glb(
        refined_m,
        skin_clean_img,
        eye_albedo_img,
        eye_normal_img,
        mouth_img_orig,
        (None, mouth_uv_orig),
        aux_meshes,
        fits,
        cfg,
        pupil_meta,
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
    aux_names = []
    for aux in aux_meshes:
        aux_names.append(aux.name)
        npz_payload[f"aux_{aux.name}_parent_tris"] = aux.parent_tris
        npz_payload[f"aux_{aux.name}_bary_coords"] = aux.bary_coords
        npz_payload[f"aux_{aux.name}_local_offsets_m"] = aux.local_offsets_m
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
        "pupil_targets": pupil_meta,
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

