"""Headless Blender 4.3.2 assembly for the multi-resolution facial wrinkle rig.

Imports a rigged Studio face GLB, restores watertight pure-quad topology on
``GNM Head`` (dissolving quad diagonals and welding UV-seam duplicate vertices
while preserving per-loop UVs, vertex groups, and all shape keys), installs
synchronized ARKit controls across ``GNM Head``, ``Mouth``, ``Eyes``, and
``Corneal surface``, builds the Subdivision + 14x Displace stack, wires the
Whiteout tangent-space dynamic SSS skin shader (with all wrinkle/mask/normal/
roughness/cavity images strictly ``Non-Color``), configures 2-stage Simple-
Expression drivers + ``WrinkleTemporalFilter`` proxy, and adds studio/grazing
lighting and multi-angle cameras.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


def _import_host_modules():
    if __package__:
        from . import arkit_rig, rig
        from .runtime import HEAD
        return arkit_rig, rig, HEAD
    engine_dir = Path(__file__).resolve().parent
    if str(engine_dir) not in sys.path:
        sys.path.insert(0, str(engine_dir))
    import arkit_rig
    import rig
    from runtime import HEAD
    return arkit_rig, rig, HEAD


def find_blender_binary(blender_bin: Path | str | None = None) -> Path:
    """Locate a Blender >= 4.3.0 executable."""
    _, rig, _ = _import_host_modules()
    return rig.find_blender_bin(blender_bin)


def _prepare_worker_payload(
    rig_glb: Path,
    bundle_dir: Path,
    payload_npz: Path,
    head_npz: Path | None = None,
) -> None:
    """Extract GLB remaps, quad edges, hockey_mask, and ARKit deltas for Blender."""
    arkit_rig, _, default_head = _import_host_modules()
    head_path = default_head if head_npz is None else Path(head_npz)
    remaps = arkit_rig.extract_glb_remaps(rig_glb)
    remap0 = np.asarray(remaps["GNM Head"], dtype=np.int64)
    _, first_idx = np.unique(remap0, return_index=True)
    first_idx = np.sort(first_idx)
    welded_remap = remap0[first_idx]

    arkit_bundle_path = bundle_dir / "arkit_bundle.npz"
    if arkit_bundle_path.is_file():
        arkit_deltas, _ = arkit_rig.load_arkit_bundle(arkit_bundle_path)
    else:
        arkit_deltas, _, _ = arkit_rig.solve_anatomical_arkit_and_psd(
            head_path, rig_glb=rig_glb, cache_path=bundle_dir / "arkit_pca_weights.npz"
        )

    with np.load(head_path, allow_pickle=False) as ref:
        quads = ref["quads"]
        tris = ref["triangles"]
        g_names = ref["vertex_group_names"].tolist()
        groups = ref["vertex_groups"]
        skin = groups[g_names.index("skin")] > 0.5
        hockey_mask = (groups[g_names.index("hockey_mask")] > 0.5).astype(np.float32)

    skin_quads = quads[skin[quads].all(1)]
    quad_edges = np.unique(
        np.sort(
            np.vstack([
                skin_quads[:, [0, 1]],
                skin_quads[:, [1, 2]],
                skin_quads[:, [2, 3]],
                skin_quads[:, [3, 0]],
            ]),
            axis=1,
        ),
        axis=0,
    ).astype(np.int32)

    controls = list(arkit_rig.ARKIT_CONTROLS)
    arkit_stacked = np.stack(
        [np.asarray(arkit_deltas[c], dtype=np.float32) for c in controls], axis=0
    )

    payload: dict[str, np.ndarray] = {
        "controls": np.asarray(controls),
        "arkit_native": arkit_stacked,
        "quad_edges": quad_edges,
        "skin_quad_count": np.asarray([len(skin_quads)], dtype=np.int32),
        "hockey_mask_native": hockey_mask,
        "remap_head_pre": remap0.astype(np.int32),
        "remap_head_welded": welded_remap.astype(np.int32),
        "head_first_idx": first_idx.astype(np.int32),
    }
    for key in ("Mouth", "Eyes", "Corneal surface"):
        if key in remaps:
            safe = key.replace(" ", "_")
            payload[f"remap_{safe}"] = np.asarray(remaps[key], dtype=np.int32)

    np.savez_compressed(payload_npz, **payload)


def build_blend_asset(
    rig_glb: Path | str,
    wrinkle_bundle_dir: Path | str,
    out_blend: Path | str,
    *,
    blender_bin: Path | str | None = None,
    head_npz: Path | str | None = None,
) -> Path:
    """Assemble and save the production Blender 4.3.2 ``head_wrinkle_rig.blend`` asset."""
    rig_path = Path(rig_glb).resolve()
    bundle_path = Path(wrinkle_bundle_dir).resolve()
    blend_path = Path(out_blend).resolve()
    blend_path.parent.mkdir(parents=True, exist_ok=True)
    blender = find_blender_binary(blender_bin)

    with tempfile.TemporaryDirectory() as tmpdir:
        payload_npz = Path(tmpdir) / "worker_payload.npz"
        _prepare_worker_payload(
            rig_path,
            bundle_path,
            payload_npz,
            head_npz=Path(head_npz) if head_npz is not None else None,
        )

        cmd = [
            str(blender),
            "-b",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(Path(__file__).resolve()),
            "--",
            "build",
            "--rig-glb",
            str(rig_path),
            "--bundle-dir",
            str(bundle_path),
            "--payload-npz",
            str(payload_npz),
            "--out-blend",
            str(blend_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Blender wrinkle rig build failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
    if not blend_path.is_file():
        raise FileNotFoundError(f"Expected .blend output not created: {blend_path}")
    blend1_path = Path(str(blend_path) + "1")
    if blend1_path.exists():
        blend1_path.unlink()
    return blend_path


def render_validation_suite(
    blend_path: Path | str,
    out_dir: Path | str,
    *,
    blender_bin: Path | str | None = None,
    samples: int = 48,
    resolution: tuple[int, int] = (1024, 1024),
) -> dict:
    """Run Cycles OPTIX validation smoke renders from a built ``.blend`` asset."""
    blend = Path(blend_path).resolve()
    out = Path(out_dir).resolve()
    renders_dir = out / "renders" / "smoke"
    renders_dir.mkdir(parents=True, exist_ok=True)
    blender = find_blender_binary(blender_bin)
    report_json = renders_dir / "smoke_report.json"

    cmd = [
        str(blender),
        "-b",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(Path(__file__).resolve()),
        "--",
        "render-smoke",
        "--blend",
        str(blend),
        "--out-dir",
        str(renders_dir),
        "--report-json",
        str(report_json),
        "--samples",
        str(int(samples)),
        "--width",
        str(int(resolution[0])),
        "--height",
        str(int(resolution[1])),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"Blender validation smoke render failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return json.loads(report_json.read_text(encoding="utf-8"))


# ===========================================================================
# Embedded Temporal Filter Text Block (saved inside .blend)
# ===========================================================================

TEMPORAL_HANDLER_CODE = '''"""Persistent causal temporal filter for GNM wrinkle rig (WrinkleTemporalFilter)."""
import math
import bpy
from bpy.app.handlers import persistent

TAU_ATTACK = 0.045
TAU_RELEASE = 0.085
_STATE = {}


def reset_wrinkle_temporal_state():
    _STATE.clear()


@persistent
def wrinkle_temporal_pre_tag(scene, depsgraph=None):
    arm = bpy.data.objects.get("GNM v4")
    if arm is not None and arm.get("temporal_enabled", 0):
        arm.update_tag()


@persistent
def wrinkle_temporal_frame_handler(scene, depsgraph=None):
    arm = bpy.data.objects.get("GNM v4")
    if arm is None:
        return
    if not arm.get("temporal_enabled", 0):
        _STATE.clear()
        return

    # Skip live override if filt_w_* already has a baked F-curve action on this frame.
    ad = arm.animation_data
    if ad and ad.action:
        for fc in ad.action.fcurves:
            if fc.data_path.startswith('["filt_w_'):
                return

    fps = float(scene.render.fps) / max(float(scene.render.fps_base), 1e-6)
    dt = 1.0 / max(fps, 1.0)
    frame = int(scene.frame_current)
    prev_frame = _STATE.get("_prev_frame")
    snap = (prev_frame is None) or (frame != prev_frame + 1)

    for key in list(arm.keys()):
        if key.startswith("raw_w_"):
            ch = key[len("raw_w_"):]
            x = float(arm[key])
            fkey = f"filt_w_{ch}"
            if snap or fkey not in _STATE:
                y = x
            else:
                y_prev = float(_STATE[fkey])
                tau = TAU_ATTACK if x >= y_prev else TAU_RELEASE
                alpha = 1.0 - math.exp(-dt / tau)
                y = y_prev + alpha * (x - y_prev)
            _STATE[fkey] = y
            arm[fkey] = y
        elif key.startswith("raw_s_"):
            ch = key[len("raw_s_"):]
            x = float(arm[key])
            fkey = f"filt_s_{ch}"
            if snap or fkey not in _STATE:
                y = x
            else:
                y_prev = float(_STATE[fkey])
                tau = TAU_ATTACK if x >= y_prev else TAU_RELEASE
                alpha = 1.0 - math.exp(-dt / tau)
                y = y_prev + alpha * (x - y_prev)
            _STATE[fkey] = y
            arm[fkey] = y

    _STATE["_prev_frame"] = frame
    arm.update_tag()


def register():
    pre_handlers = bpy.app.handlers.frame_change_pre
    for h in list(pre_handlers):
        if getattr(h, "__name__", "") in ("wrinkle_temporal_frame_handler", "wrinkle_temporal_pre_tag"):
            pre_handlers.remove(h)
    pre_handlers.append(wrinkle_temporal_pre_tag)

    post_handlers = bpy.app.handlers.frame_change_post
    for h in list(post_handlers):
        if getattr(h, "__name__", "") == "wrinkle_temporal_frame_handler":
            post_handlers.remove(h)
    post_handlers.append(wrinkle_temporal_frame_handler)


if __name__ == "__main__":
    register()
'''


# ===========================================================================
# Blender-side Worker Logic (executed only inside Blender 4.3.2)
# ===========================================================================

def _gltf_to_blender_deltas(deltas_gltf: np.ndarray) -> np.ndarray:
    """Convert glTF Y-up (+Z forward) deltas to Blender Z-up (-Y forward)."""
    d = np.asarray(deltas_gltf, dtype=np.float32)
    out = np.empty_like(d)
    out[..., 0] = d[..., 0]
    out[..., 1] = -d[..., 2]
    out[..., 2] = d[..., 1]
    return out


def _set_prop_ui(obj, prop_name: str, default_val, *, min_val: float = 0.0, max_val: float = 1.0) -> None:
    obj[prop_name] = default_val
    ui = obj.id_properties_ui(prop_name)
    ui.update(min=min_val, max=max_val, soft_min=min_val, soft_max=max_val, default=default_val)
    try:
        obj.property_overridable_library_set(f'["{prop_name}"]', True)
    except Exception:
        pass


def _add_simple_driver(
    target_id,
    data_path: str,
    expression: str,
    variables: list[tuple[str, object, str]],
):
    fc = target_id.driver_add(data_path)
    drv = fc.driver
    drv.type = "SCRIPTED"
    for v_name, v_obj, v_path in variables:
        var = drv.variables.new()
        var.name = v_name
        var.type = "SINGLE_PROP"
        tgt = var.targets[0]
        tgt.id = v_obj
        tgt.data_path = v_path
    drv.expression = expression
    if not drv.is_simple_expression:
        raise RuntimeError(
            f"Driver on {data_path} is not a Blender Simple Expression: {expression}"
        )
    if not drv.is_valid:
        raise RuntimeError(
            f"Driver on {data_path} is invalid: {expression}"
        )
    return fc


def _configure_cycles_device(scene) -> str:
    import bpy

    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    chosen_backend = "CPU"
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            gpu_found = False
            for dev in prefs.devices:
                if dev.type == backend:
                    dev.use = True
                    gpu_found = True
                else:
                    dev.use = False
            if gpu_found:
                chosen_backend = backend
                break
        except Exception:
            continue
    scene.cycles.device = "GPU" if chosen_backend in ("OPTIX", "CUDA") else "CPU"
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    scene.cycles.sample_clamp_direct = 12.0
    scene.cycles.sample_clamp_indirect = 8.0
    return chosen_backend


def _restore_quads_and_weld_head(
    head,
    remap_pre: np.ndarray,
    quad_edges: np.ndarray,
    expected_quads: int,
    welded_remap: np.ndarray,
    hockey_mask_native: np.ndarray,
) -> None:
    import bmesh

    q_edge_set = {tuple(sorted((int(a), int(b)))) for a, b in quad_edges.tolist()}

    bm = bmesh.new()
    bm.from_mesh(head.data)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    diag_edges = [
        e
        for e in bm.edges
        if tuple(sorted((int(remap_pre[e.verts[0].index]), int(remap_pre[e.verts[1].index]))))
        not in q_edge_set
    ]
    if len(diag_edges) != expected_quads:
        bm.free()
        raise RuntimeError(
            f"Expected {expected_quads} quad diagonal edges, found {len(diag_edges)}"
        )

    bmesh.ops.dissolve_edges(bm, edges=diag_edges, use_verts=False, use_face_split=False)
    bm.verts.ensure_lookup_table()

    first_for_native: dict[int, object] = {}
    targetmap: dict[object, object] = {}
    for v in bm.verts:
        nat = int(remap_pre[v.index])
        if nat not in first_for_native:
            first_for_native[nat] = v
        else:
            targetmap[v] = first_for_native[nat]

    bmesh.ops.weld_verts(bm, targetmap=targetmap)
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    face_sizes = {len(f.verts) for f in bm.faces}
    if face_sizes != {4}:
        bm.free()
        raise RuntimeError(f"Expected pure-quad mesh {{4}}, got face sizes {face_sizes}")
    if len(bm.verts) != len(welded_remap):
        bm.free()
        raise RuntimeError(
            f"Expected {len(welded_remap)} welded vertices, got {len(bm.verts)}"
        )
    if len(bm.faces) != expected_quads:
        bm.free()
        raise RuntimeError(
            f"Expected {expected_quads} quads, got {len(bm.faces)}"
        )

    # Check watertightness on hockey_mask interior
    hockey_verts = {
        i for i, nat in enumerate(welded_remap.tolist()) if hockey_mask_native[nat] > 0.5
    }
    bad_boundary = sum(
        1 for e in bm.edges if e.is_boundary and any(v.index in hockey_verts for v in e.verts)
    )
    if bad_boundary != 0:
        bm.free()
        raise RuntimeError(f"Welded GNM Head still has {bad_boundary} hockey_mask boundary edges")

    bm.to_mesh(head.data)
    bm.free()
    head.data.update()

    # Add hockey_mask vertex group for downstream inspection (Armature uses bone names only)
    vg = head.vertex_groups.get("hockey_mask") or head.vertex_groups.new(name="hockey_mask")
    hockey_indices = [
        i for i, nat in enumerate(welded_remap.tolist()) if hockey_mask_native[nat] > 0.5
    ]
    if hockey_indices:
        vg.add(hockey_indices, 1.0, "REPLACE")


def _add_shape_key_array(obj, name: str, delta_blender: np.ndarray) -> object:
    if obj.data.shape_keys is None:
        obj.shape_key_add(name="Basis", from_mix=False)
    sk_blocks = obj.data.shape_keys.key_blocks
    basis = sk_blocks["Basis"]
    n_verts = len(obj.data.vertices)
    if delta_blender.shape != (n_verts, 3):
        raise ValueError(
            f"Shape key {name} on {obj.name} expected {(n_verts, 3)}, got {delta_blender.shape}"
        )
    basis_co = np.empty(n_verts * 3, dtype=np.float32)
    basis.data.foreach_get("co", basis_co)
    sk = sk_blocks.get(name) or obj.shape_key_add(name=name, from_mix=False)
    sk.slider_min = 0.0
    sk.slider_max = 1.0
    sk.value = 0.0
    sk.data.foreach_set("co", (basis_co + delta_blender.reshape(-1)).astype(np.float32))
    return sk


def _load_image_non_color(path: Path, *, alpha_straight: bool = False):
    import bpy

    img = bpy.data.images.load(str(path), check_existing=True)
    img.colorspace_settings.name = "Non-Color"
    if alpha_straight:
        img.alpha_mode = "STRAIGHT"
    img.pack()
    return img


def _math_node(nt, op: str, a=None, b=None, *, clamp: bool = False, loc=(0, 0), label: str = ""):
    node = nt.nodes.new("ShaderNodeMath")
    node.operation = op
    node.use_clamp = clamp
    node.location = loc
    if label:
        node.label = label
    if a is not None:
        if isinstance(a, (int, float)):
            node.inputs[0].default_value = float(a)
        else:
            nt.links.new(a, node.inputs[0])
    if b is not None:
        if isinstance(b, (int, float)):
            node.inputs[1].default_value = float(b)
        else:
            nt.links.new(b, node.inputs[1])
    return node


def _vec_math_node(nt, op: str, a=None, b=None, scale: float | None = None, *, loc=(0, 0)):
    node = nt.nodes.new("ShaderNodeVectorMath")
    node.operation = op
    node.location = loc
    if a is not None:
        if isinstance(a, tuple):
            node.inputs[0].default_value = a
        else:
            nt.links.new(a, node.inputs[0])
    if b is not None:
        if isinstance(b, tuple):
            node.inputs[1].default_value = b
        else:
            nt.links.new(b, node.inputs[1])
    if scale is not None:
        node.inputs[3].default_value = float(scale)
    return node


def _whiteout_normal_blend(nt, vec0_out, vecd_out, weight_out, *, x0: int, y0: int):
    """Exact Whiteout tangent-space normal blend without RGB Mix nodes:
    nd_z_eff = 1.0 + W * (nd.z - 1.0)
    out = normalize(vec3(n0.xy * nd_z_eff + nd.xy * (W * n0.z), n0.z * nd_z_eff))
    """
    sep0 = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep0.location = (x0, y0)
    nt.links.new(vec0_out, sep0.inputs["Vector"])

    sepd = nt.nodes.new("ShaderNodeSeparateXYZ")
    sepd.location = (x0, y0 - 140)
    nt.links.new(vecd_out, sepd.inputs["Vector"])

    # nd_z_eff = 1.0 + W * (nd.z - 1.0)
    dz_sub = _math_node(nt, "SUBTRACT", sepd.outputs["Z"], 1.0, loc=(x0 + 180, y0 - 140))
    dz_mul = _math_node(nt, "MULTIPLY", dz_sub.outputs["Value"], weight_out, loc=(x0 + 340, y0 - 140))
    nd_z_eff = _math_node(nt, "ADD", dz_mul.outputs["Value"], 1.0, loc=(x0 + 500, y0 - 140))

    # w_n0z = W * n0.z
    w_n0z = _math_node(nt, "MULTIPLY", weight_out, sep0.outputs["Z"], loc=(x0 + 340, y0 - 280))

    # out_x = n0.x * nd_z_eff + nd.x * w_n0z
    nx_a = _math_node(nt, "MULTIPLY", sep0.outputs["X"], nd_z_eff.outputs["Value"], loc=(x0 + 660, y0 + 80))
    nx_b = _math_node(nt, "MULTIPLY", sepd.outputs["X"], w_n0z.outputs["Value"], loc=(x0 + 660, y0 - 40))
    out_x = _math_node(nt, "ADD", nx_a.outputs["Value"], nx_b.outputs["Value"], loc=(x0 + 820, y0 + 20))

    # out_y = n0.y * nd_z_eff + nd.y * w_n0z
    ny_a = _math_node(nt, "MULTIPLY", sep0.outputs["Y"], nd_z_eff.outputs["Value"], loc=(x0 + 660, y0 - 180))
    ny_b = _math_node(nt, "MULTIPLY", sepd.outputs["Y"], w_n0z.outputs["Value"], loc=(x0 + 660, y0 - 300))
    out_y = _math_node(nt, "ADD", ny_a.outputs["Value"], ny_b.outputs["Value"], loc=(x0 + 820, y0 - 240))

    # out_z = n0.z * nd_z_eff
    out_z = _math_node(nt, "MULTIPLY", sep0.outputs["Z"], nd_z_eff.outputs["Value"], loc=(x0 + 820, y0 - 380))

    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    comb.location = (x0 + 980, y0 - 160)
    nt.links.new(out_x.outputs["Value"], comb.inputs["X"])
    nt.links.new(out_y.outputs["Value"], comb.inputs["Y"])
    nt.links.new(out_z.outputs["Value"], comb.inputs["Z"])

    norm = _vec_math_node(nt, "NORMALIZE", comb.outputs["Vector"], loc=(x0 + 1140, y0 - 160))
    return norm.outputs["Vector"]


def _build_portrait_shader(
    head,
    arm,
    bundle_dir: Path,
    manifest: dict,
    driver_defs: dict,
) -> None:
    import bpy

    mat = head.data.materials[0]
    mat.use_nodes = True
    nt = mat.node_tree

    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.location = (1800, 0)
    out_node = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    out_node.location = (2150, 0)

    # Preserve existing Base Color image (Image_0, sRGB) directly connected to BSDF Base Color
    base_tex = None
    if bsdf.inputs["Base Color"].links:
        from_n = bsdf.inputs["Base Color"].links[0].from_node
        if from_n.type == "TEX_IMAGE":
            base_tex = from_n
    if base_tex is None:
        base_tex = next(n for n in nt.nodes if n.type == "TEX_IMAGE")
        nt.links.new(base_tex.outputs["Color"], bsdf.inputs["Base Color"])
    base_tex.location = (1200, 420)
    if base_tex.image is not None:
        base_tex.image.colorspace_settings.name = "sRGB"
        if base_tex.image.packed_file is None:
            base_tex.image.pack()

    uv_node = nt.nodes.new("ShaderNodeUVMap")
    uv_node.uv_map = "UVMap"
    uv_node.location = (-1600, 0)
    nt.links.new(uv_node.outputs["UV"], base_tex.inputs["Vector"])

    # Load packed masks (4 RGBA 16-bit Non-Color PNGs)
    pack_nodes = []
    mask_outputs: dict[str, object] = {}
    pack_layout = driver_defs["mask_pack_layout"]
    for idx, rel in enumerate(manifest["masks_packed"]):
        img = _load_image_non_color(bundle_dir / rel, alpha_straight=True)
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.name = f"WrinkleMasksPacked_{idx}"
        tex.label = f"Masks Packed {idx}"
        tex.image = img
        tex.extension = "EXTEND"
        tex.location = (-1300, 600 - idx * 320)
        nt.links.new(uv_node.outputs["UV"], tex.inputs["Vector"])

        sep = nt.nodes.new("ShaderNodeSeparateColor")
        sep.location = (-980, 600 - idx * 320)
        nt.links.new(tex.outputs["Color"], sep.inputs["Color"])

        names = pack_layout[idx]
        mask_outputs[names[0]] = sep.outputs["Red"]
        mask_outputs[names[1]] = sep.outputs["Green"]
        mask_outputs[names[2]] = sep.outputs["Blue"]
        mask_outputs[names[3]] = tex.outputs["Alpha"]
        pack_nodes.append(tex)

    # Create driven Value nodes for w_<ch> and s_<ch>
    channels = list(manifest["channels"])
    w_val_nodes: dict[str, object] = {}
    s_val_nodes: dict[str, object] = {}
    for i, ch in enumerate(channels):
        vw = nt.nodes.new("ShaderNodeValue")
        vw.name = f"Val_w_{ch}"
        vw.label = f"w_{ch}"
        vw.location = (-980, -760 - i * 85)
        vw.outputs[0].default_value = 0.0
        _add_simple_driver(
            vw.outputs[0],
            "default_value",
            "w",
            [("w", arm, f'["w_{ch}"]')],
        )
        w_val_nodes[ch] = vw.outputs[0]

        vs = nt.nodes.new("ShaderNodeValue")
        vs.name = f"Val_s_{ch}"
        vs.label = f"s_{ch}"
        vs.location = (-780, -760 - i * 85)
        vs.outputs[0].default_value = 0.0
        _add_simple_driver(
            vs.outputs[0],
            "default_value",
            "s",
            [("s", arm, f'["s_{ch}"]')],
        )
        s_val_nodes[ch] = vs.outputs[0]

    # Shader enable scalar (1.0 default; muted/0 for geometry-only ablation)
    mat_enable = nt.nodes.new("ShaderNodeValue")
    mat_enable.name = "WrinkleMaterialEnable"
    mat_enable.label = "Wrinkle Material Enable"
    mat_enable.outputs[0].default_value = 1.0
    mat_enable.location = (-560, -680)

    # Compute W_comp = clamp(sum_ch M_ch * w_ch, 0, 1) * mat_enable and W_stretch similarly
    w_acc = None
    s_acc = None
    r_base_acc = None
    for i, ch in enumerate(channels):
        m_out = mask_outputs[ch]
        mw = _math_node(nt, "MULTIPLY", m_out, w_val_nodes[ch], loc=(-520, 560 - i * 70))
        ms = _math_node(nt, "MULTIPLY", m_out, s_val_nodes[ch], loc=(-520, -480 - i * 70))
        w_acc = mw.outputs["Value"] if w_acc is None else _math_node(
            nt, "ADD", w_acc, mw.outputs["Value"], loc=(-320, 560 - i * 70)
        ).outputs["Value"]
        s_acc = ms.outputs["Value"] if s_acc is None else _math_node(
            nt, "ADD", s_acc, ms.outputs["Value"], loc=(-320, -480 - i * 70)
        ).outputs["Value"]

        r_base_ch = float(driver_defs["channels"][ch]["roughness_base"])
        r_delta = r_base_ch - 0.48
        if abs(r_delta) > 1e-5:
            mr = _math_node(nt, "MULTIPLY", m_out, r_delta, loc=(-520, 900 + i * 50))
            r_base_acc = mr.outputs["Value"] if r_base_acc is None else _math_node(
                nt, "ADD", r_base_acc, mr.outputs["Value"], loc=(-320, 900 + i * 50)
            ).outputs["Value"]

    w_comp_clamped = _math_node(nt, "MULTIPLY", w_acc, mat_enable.outputs[0], clamp=True, loc=(-120, 420), label="W_comp")
    w_stretch_clamped = _math_node(nt, "MULTIPLY", s_acc, mat_enable.outputs[0], clamp=True, loc=(-120, -420), label="W_stretch")
    w_comp_out = w_comp_clamped.outputs["Value"]
    w_stretch_out = w_stretch_clamped.outputs["Value"]

    # Load neutral, compression, stretch tangent normal maps (all Non-Color)
    tex_paths = manifest["textures"]
    def _load_normal_vec(rel_path: str, name: str, y_pos: int):
        img = _load_image_non_color(bundle_dir / rel_path)
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.name = name
        tex.label = name
        tex.image = img
        tex.extension = "EXTEND"
        tex.location = (-400, y_pos)
        nt.links.new(uv_node.outputs["UV"], tex.inputs["Vector"])
        sc = _vec_math_node(nt, "SCALE", tex.outputs["Color"], scale=2.0, loc=(-120, y_pos))
        ad = _vec_math_node(nt, "ADD", sc.outputs["Vector"], (-1.0, -1.0, -1.0), loc=(60, y_pos))
        nrm = _vec_math_node(nt, "NORMALIZE", ad.outputs["Vector"], loc=(240, y_pos))
        return nrm.outputs["Vector"]

    n0_vec = _load_normal_vec(tex_paths["normal_neutral"], "NormalNeutral", 200)
    nc_vec = _load_normal_vec(tex_paths["normal_compression"], "NormalCompression", -60)
    ns_vec = _load_normal_vec(tex_paths["normal_stretch"], "NormalStretch", -320)

    # Sequential Whiteout tangent-space normal blending
    n_0c = _whiteout_normal_blend(nt, n0_vec, nc_vec, w_comp_out, x0=440, y0=120)
    n_0cs = _whiteout_normal_blend(nt, n_0c, ns_vec, w_stretch_out, x0=440, y0=-380)

    # Re-encode [-1, 1] -> [0, 1] and feed ShaderNodeNormalMap(TANGENT, UVMap)
    enc_sc = _vec_math_node(nt, "SCALE", n_0cs, scale=0.5, loc=(1720, -260))
    enc_ad = _vec_math_node(nt, "ADD", enc_sc.outputs["Vector"], (0.5, 0.5, 0.5), loc=(1900, -260))
    normal_map = nt.nodes.new("ShaderNodeNormalMap")
    normal_map.name = "WrinkleNormalMap"
    normal_map.space = "TANGENT"
    normal_map.uv_map = "UVMap"
    normal_map.inputs["Strength"].default_value = 1.0
    normal_map.location = (2080, -260)
    nt.links.new(enc_ad.outputs["Vector"], normal_map.inputs["Color"])
    nt.links.new(normal_map.outputs["Normal"], bsdf.inputs["Normal"])

    # Cavity & Roughness Delta (Non-Color)
    cav_tex = nt.nodes.new("ShaderNodeTexImage")
    cav_tex.name = "WrinkleCavity"
    cav_tex.image = _load_image_non_color(bundle_dir / tex_paths["cavity"])
    cav_tex.extension = "EXTEND"
    cav_tex.location = (440, 620)
    nt.links.new(uv_node.outputs["UV"], cav_tex.inputs["Vector"])

    rdelta_tex = nt.nodes.new("ShaderNodeTexImage")
    rdelta_tex.name = "WrinkleRoughnessDelta"
    rdelta_tex.image = _load_image_non_color(bundle_dir / tex_paths["roughness_delta"])
    rdelta_tex.extension = "EXTEND"
    rdelta_tex.location = (440, 920)
    nt.links.new(uv_node.outputs["UV"], rdelta_tex.inputs["Vector"])

    # Regional Roughness: R_base + 0.08 * W_comp * roughness_delta - 0.06 * W_stretch
    r_base_val = _math_node(nt, "ADD", 0.48, r_base_acc if r_base_acc is not None else 0.0, loc=(780, 920))
    r_comp_mul = _math_node(nt, "MULTIPLY", rdelta_tex.outputs["Color"], w_comp_out, loc=(780, 780))
    r_comp_scaled = _math_node(nt, "MULTIPLY", r_comp_mul.outputs["Value"], 0.08, loc=(960, 780))
    r_str_scaled = _math_node(nt, "MULTIPLY", w_stretch_out, 0.06, loc=(960, 640))
    r_plus = _math_node(nt, "ADD", r_base_val.outputs["Value"], r_comp_scaled.outputs["Value"], loc=(1140, 840))
    r_final = _math_node(nt, "SUBTRACT", r_plus.outputs["Value"], r_str_scaled.outputs["Value"], clamp=False, loc=(1320, 780))
    r_min = _math_node(nt, "MAXIMUM", r_final.outputs["Value"], 0.18, loc=(1480, 780))
    r_clamped = _math_node(nt, "MINIMUM", r_min.outputs["Value"], 0.90, loc=(1640, 780))
    nt.links.new(r_clamped.outputs["Value"], bsdf.inputs["Roughness"])

    # Specular IOR Level: 0.50 * (1 - 0.35 * cavity * W_comp)
    cav_eff = _math_node(nt, "MULTIPLY", cav_tex.outputs["Color"], w_comp_out, loc=(780, 520))
    cav_35 = _math_node(nt, "MULTIPLY", cav_eff.outputs["Value"], 0.35, loc=(960, 520))
    cav_inv = _math_node(nt, "SUBTRACT", 1.0, cav_35.outputs["Value"], loc=(1140, 520))
    spec_lvl = _math_node(nt, "MULTIPLY", cav_inv.outputs["Value"], 0.50, clamp=True, loc=(1320, 520))
    nt.links.new(spec_lvl.outputs["Value"], bsdf.inputs["Specular IOR Level"])

    # Subsurface Scattering (Blender 4.3.2 Principled BSDF)
    sss_weight = _math_node(nt, "MULTIPLY", mask_outputs["sss_thin_mask"], 0.18, clamp=True, loc=(1320, 260))
    nt.links.new(sss_weight.outputs["Value"], bsdf.inputs["Subsurface Weight"])
    bsdf.inputs["Subsurface Scale"].default_value = 0.008
    bsdf.inputs["Subsurface Radius"].default_value = (1.0, 0.25, 0.14)
    bsdf.inputs["Subsurface Anisotropy"].default_value = 0.25
    bsdf.inputs["IOR"].default_value = 1.40

    # Vellus Peach Fuzz Sheen
    sheen_weight = _math_node(nt, "MULTIPLY", mask_outputs["sheen_mask"], 0.22, clamp=True, loc=(1320, 120))
    nt.links.new(sheen_weight.outputs["Value"], bsdf.inputs["Sheen Weight"])
    bsdf.inputs["Sheen Roughness"].default_value = 0.48
    bsdf.inputs["Sheen Tint"].default_value = (1.0, 0.94, 0.88, 1.0)


def _setup_eye_and_cornea_materials(eyes, cornea, mouth=None) -> None:
    """Configure physically accurate Cycles/EEVEE shading for Eyes, Cornea, and Mouth enamel.

    Subdivides `Corneal surface` into an optical-smooth dome and restricts glossy reflection
    strictly to front-facing camera rays (backfacing & indirect/shadow rays = pure Transparent)
    so there is ZERO total-internal-reflection stippling, ZERO faceted catchlights, and ZERO
    stochastic Cycles branch noise!
    """
    import bpy

    if eyes is not None:
        if "Subdivision" not in eyes.modifiers:
            e_sub = eyes.modifiers.new(name="Subdivision", type="SUBSURF")
            e_sub.levels = 1
            e_sub.render_levels = 2

    if cornea is not None:
        if "Subdivision" not in cornea.modifiers:
            c_sub = cornea.modifiers.new(name="Subdivision", type="SUBSURF")
            c_sub.levels = 1
            c_sub.render_levels = 2
        if "CorneaClearance" not in cornea.modifiers:
            # Maintain strict +0.32 mm clearance outside subdivided Eyes dome (zero Z-fighting!)
            c_disp = cornea.modifiers.new(name="CorneaClearance", type="DISPLACE")
            c_disp.direction = "NORMAL"
            c_disp.mid_level = 0.0
            c_disp.strength = 0.00032
        if cornea.data.materials:
            mat = cornea.data.materials[0]
        else:
            mat = bpy.data.materials.new(name="Clear cornea")
            cornea.data.materials.append(mat)
        mat.use_nodes = True
        if hasattr(mat, "blend_method"):
            mat.blend_method = "BLEND"

        nt = mat.node_tree
        nt.nodes.clear()

        out_node = nt.nodes.new("ShaderNodeOutputMaterial")
        out_node.location = (960, 0)

        fresnel = nt.nodes.new("ShaderNodeFresnel")
        fresnel.location = (-360, 120)
        fresnel.inputs["IOR"].default_value = 1.376

        f_scale = _math_node(nt, "MULTIPLY", fresnel.outputs["Fac"], 0.54, clamp=True, loc=(-180, 40))
        f_inv = _math_node(nt, "SUBTRACT", 1.0, f_scale.outputs["Value"], clamp=True, loc=(-180, 220))

        comb_t = nt.nodes.new("ShaderNodeCombineColor")
        comb_t.location = (0, 220)
        nt.links.new(f_inv.outputs["Value"], comb_t.inputs["Red"])
        nt.links.new(f_inv.outputs["Value"], comb_t.inputs["Green"])
        nt.links.new(f_inv.outputs["Value"], comb_t.inputs["Blue"])

        comb_g = nt.nodes.new("ShaderNodeCombineColor")
        comb_g.location = (0, 40)
        nt.links.new(f_scale.outputs["Value"], comb_g.inputs["Red"])
        nt.links.new(f_scale.outputs["Value"], comb_g.inputs["Green"])
        nt.links.new(f_scale.outputs["Value"], comb_g.inputs["Blue"])

        transp = nt.nodes.new("ShaderNodeBsdfTransparent")
        transp.location = (180, 220)
        nt.links.new(comb_t.outputs["Color"], transp.inputs["Color"])

        glossy = nt.nodes.new("ShaderNodeBsdfGlossy")
        glossy.location = (180, 40)
        nt.links.new(comb_g.outputs["Color"], glossy.inputs["Color"])
        glossy.inputs["Roughness"].default_value = 0.022

        add_cornea = nt.nodes.new("ShaderNodeAddShader")
        add_cornea.location = (400, 120)
        nt.links.new(transp.outputs["BSDF"], add_cornea.inputs[0])
        nt.links.new(glossy.outputs["BSDF"], add_cornea.inputs[1])

        transp_clear = nt.nodes.new("ShaderNodeBsdfTransparent")
        transp_clear.location = (400, -100)
        transp_clear.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)

        light_path = nt.nodes.new("ShaderNodeLightPath")
        light_path.location = (180, 420)
        geom = nt.nodes.new("ShaderNodeNewGeometry")
        geom.location = (180, 560)

        # Frontfacing camera ray mask: (1 - Backfacing) * Is Camera Ray
        front_fac = _math_node(nt, "SUBTRACT", 1.0, geom.outputs["Backfacing"], clamp=True, loc=(400, 500))
        cam_front = _math_node(nt, "MULTIPLY", front_fac.outputs["Value"], light_path.outputs["Is Camera Ray"], clamp=True, loc=(580, 420))

        mix_final = nt.nodes.new("ShaderNodeMixShader")
        mix_final.location = (760, 40)
        nt.links.new(cam_front.outputs["Value"], mix_final.inputs["Fac"])
        nt.links.new(transp_clear.outputs["BSDF"], mix_final.inputs[1])
        nt.links.new(add_cornea.outputs["Shader"], mix_final.inputs[2])
        nt.links.new(mix_final.outputs["Shader"], out_node.inputs["Surface"])

    if eyes is not None and eyes.data.materials:
        for mat in eyes.data.materials:
            if mat is None:
                continue
            mat.use_nodes = True
            nt = mat.node_tree
            for node in nt.nodes:
                if node.type == "BSDF_PRINCIPLED":
                    node.inputs["Roughness"].default_value = 0.20
                    if "Specular IOR Level" in node.inputs:
                        node.inputs["Specular IOR Level"].default_value = 0.55

    if mouth is not None and mouth.data.materials:
        for mat in mouth.data.materials:
            if mat is None:
                continue
            mat.use_nodes = True
            nt = mat.node_tree
            bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
            tex = next((n for n in nt.nodes if n.type == "TEX_IMAGE"), None)
            if bsdf is None:
                continue
            if tex is not None:
                # Luminance-gated wet enamel: bright teeth get glossy wet enamel (R=0.16, Coat=0.40),
                # while dark inner gums/oral cavity stay soft matte (R=0.58, Coat=0.0, Spec=0.25)
                # eliminating grazing grey metallic glints in the far mouth corner!
                bw = nt.nodes.new("ShaderNodeRGBToBW")
                bw.location = (-200, -140)
                nt.links.new(tex.outputs["Color"], bw.inputs["Color"])

                mr_rough = nt.nodes.new("ShaderNodeMapRange")
                mr_rough.clamp = True
                mr_rough.inputs["From Min"].default_value = 0.50
                mr_rough.inputs["From Max"].default_value = 0.72
                mr_rough.inputs["To Min"].default_value = 0.88
                mr_rough.inputs["To Max"].default_value = 0.16
                mr_rough.location = (0, -80)
                nt.links.new(bw.outputs["Val"], mr_rough.inputs["Value"])
                nt.links.new(mr_rough.outputs["Result"], bsdf.inputs["Roughness"])

                if "Coat Weight" in bsdf.inputs:
                    mr_coat = nt.nodes.new("ShaderNodeMapRange")
                    mr_coat.clamp = True
                    mr_coat.inputs["From Min"].default_value = 0.52
                    mr_coat.inputs["From Max"].default_value = 0.74
                    mr_coat.inputs["To Min"].default_value = 0.0
                    mr_coat.inputs["To Max"].default_value = 0.42
                    mr_coat.location = (0, -280)
                    nt.links.new(bw.outputs["Val"], mr_coat.inputs["Value"])
                    nt.links.new(mr_coat.outputs["Result"], bsdf.inputs["Coat Weight"])
                    bsdf.inputs["Coat Roughness"].default_value = 0.06
                if "Specular IOR Level" in bsdf.inputs:
                    mr_spec = nt.nodes.new("ShaderNodeMapRange")
                    mr_spec.clamp = True
                    mr_spec.inputs["From Min"].default_value = 0.50
                    mr_spec.inputs["From Max"].default_value = 0.72
                    mr_spec.inputs["To Min"].default_value = 0.06
                    mr_spec.inputs["To Max"].default_value = 0.56
                    mr_spec.location = (0, -480)
                    nt.links.new(bw.outputs["Val"], mr_spec.inputs["Value"])
                    nt.links.new(mr_spec.outputs["Result"], bsdf.inputs["Specular IOR Level"])
            else:
                bsdf.inputs["Roughness"].default_value = 0.26
            if "Subsurface Weight" in bsdf.inputs:
                bsdf.inputs["Subsurface Weight"].default_value = 0.04
            if "Subsurface Scale" in bsdf.inputs:
                bsdf.inputs["Subsurface Scale"].default_value = 0.004


def _setup_lighting_and_cameras(scene, head) -> None:
    import bpy
    from mathutils import Vector

    # Remove default objects like Cube / Light / Camera if left over
    for name in ("Cube", "Light", "Camera"):
        obj = bpy.data.objects.get(name)
        if obj is not None:
            bpy.data.objects.remove(obj, do_unlink=True)

    # Target empty centered on the face (Blender coordinates: face looks toward -Y, up is +Z)
    coords = np.array([v.co[:] for v in head.data.vertices], dtype=np.float64)
    # Focus target slightly anterior around nose/cheeks/eyes
    center_x = 0.0
    center_y = float(np.percentile(coords[:, 1], 25))
    center_z = float(0.5 * (coords[:, 2].min() + coords[:, 2].max()) + 0.03)
    target = bpy.data.objects.new("FaceTarget", None)
    target.location = Vector((center_x, center_y, center_z))
    scene.collection.objects.link(target)

    def _get_or_make_collection(col_name: str):
        col = bpy.data.collections.get(col_name)
        if col is None:
            col = bpy.data.collections.new(col_name)
            scene.collection.children.link(col)
        return col

    def _point_at(obj, tgt_pos: Vector):
        direction = (tgt_pos - obj.location).normalized()
        obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    def _add_area_light(col, name: str, loc: tuple[float, float, float], energy: float, size: float, color=(1.0, 0.98, 0.96)):
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.energy = energy
        ldata.size = size
        ldata.color = color
        lobj = bpy.data.objects.new(name, ldata)
        lobj.location = Vector(loc)
        _point_at(lobj, target.location)
        col.objects.link(lobj)
        return lobj

    studio_col = _get_or_make_collection("StudioLight")
    _add_area_light(studio_col, "StudioLight_Key", (0.55, -0.75, 0.55), energy=22.0, size=0.65, color=(1.0, 0.98, 0.95))
    _add_area_light(studio_col, "StudioLight_Fill", (-0.65, -0.70, 0.32), energy=8.5, size=0.85, color=(0.94, 0.97, 1.0))
    _add_area_light(studio_col, "StudioLight_Rim", (-0.35, 0.55, 0.65), energy=16.0, size=0.55, color=(1.0, 0.99, 0.98))

    grazing_col = _get_or_make_collection("GrazingLight")
    _add_area_light(grazing_col, "GrazingLight_RakeLeft", (0.78, -0.10, 0.34), energy=42.0, size=0.18, color=(1.0, 0.97, 0.93))
    _add_area_light(grazing_col, "GrazingLight_RimFill", (-0.55, -0.45, 0.25), energy=2.5, size=0.90, color=(0.92, 0.96, 1.0))
    # Default to StudioLight active; GrazingLight hidden until toggled
    grazing_col.hide_viewport = True
    grazing_col.hide_render = True

    # World background: low neutral studio ambient
    if scene.world is None:
        scene.world = bpy.data.worlds.new("StudioWorld")
    scene.world.use_nodes = True
    bg = next((n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND"), None)
    if bg is not None:
        bg.inputs["Color"].default_value = (0.045, 0.045, 0.05, 1.0)
        bg.inputs["Strength"].default_value = 0.35

    cam_col = _get_or_make_collection("Cameras")

    def _add_cam(name: str, loc: tuple[float, float, float], tgt_offset=(0.0, 0.0, 0.0), lens: float = 85.0):
        cdata = bpy.data.cameras.new(name=name)
        cdata.lens = lens
        cdata.sensor_width = 36.0
        cdata.clip_start = 0.01
        cdata.clip_end = 20.0
        cobj = bpy.data.objects.new(name, cdata)
        cobj.location = Vector(loc)
        _point_at(cobj, target.location + Vector(tgt_offset))
        con = cobj.constraints.new(type="TRACK_TO")
        con.target = target
        con.track_axis = "TRACK_NEGATIVE_Z"
        con.up_axis = "UP_Y"
        cam_col.objects.link(cobj)
        return cobj

    cam_frontal = _add_cam("Cam_Frontal", (0.0, -0.82, 0.27), lens=85.0)
    _add_cam("Cam_Profile", (0.80, -0.05, 0.27), lens=85.0)
    _add_cam("Cam_ThreeQuarter", (0.48, -0.68, 0.30), lens=85.0)
    _add_cam("Cam_Macro", (0.04, -0.42, 0.295), lens=105.0)
    scene.camera = cam_frontal


def _worker_build(args: argparse.Namespace) -> None:
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(args.rig_glb))

    ico = bpy.data.objects.get("Icosphere")
    if ico is not None:
        ico_mesh = ico.data
        bpy.data.objects.remove(ico, do_unlink=True)
        if ico_mesh is not None and ico_mesh.users == 0:
            bpy.data.meshes.remove(ico_mesh)

    head = bpy.data.objects.get("GNM Head")
    mouth = bpy.data.objects.get("Mouth")
    eyes = bpy.data.objects.get("Eyes")
    cornea = bpy.data.objects.get("Corneal surface")
    arm = bpy.data.objects.get("GNM v4")
    for name, obj in (("GNM Head", head), ("Mouth", mouth), ("Eyes", eyes), ("Corneal surface", cornea), ("GNM v4", arm)):
        if obj is None:
            raise RuntimeError(f"Missing expected imported object '{name}' in {args.rig_glb}")

    bundle_dir = Path(args.bundle_dir)
    manifest = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    driver_defs = json.loads((bundle_dir / manifest["drivers"]).read_text(encoding="utf-8"))
    low_keys = np.load(bundle_dir / manifest["shape_keys"], allow_pickle=False)
    payload = np.load(args.payload_npz, allow_pickle=False)

    # 1. Restore pure quads & weld UV-seam duplicates on GNM Head
    remap_head_pre = payload["remap_head_pre"]
    remap_head_welded = payload["remap_head_welded"]
    quad_edges = payload["quad_edges"]
    expected_quads = int(payload["skin_quad_count"][0])
    hockey_mask_native = payload["hockey_mask_native"]
    _restore_quads_and_weld_head(
        head,
        remap_head_pre,
        quad_edges,
        expected_quads,
        remap_head_welded,
        hockey_mask_native,
    )

    for obj in (head, mouth, eyes, cornea):
        for poly in obj.data.polygons:
            poly.use_smooth = True

    # 2. Canonical ARKit properties on GNM v4 + 1:1 synchronized shape keys across all 4 meshes
    controls = payload["controls"].tolist()
    arkit_native = payload["arkit_native"]  # (32, 17821, 3)

    for ctrl in controls:
        _set_prop_ui(arm, f"arkit_{ctrl}", 0.0, min_val=0.0, max_val=1.0)

    mesh_remaps: list[tuple[object, np.ndarray]] = [(head, remap_head_welded)]
    for obj, key in ((mouth, "remap_Mouth"), (eyes, "remap_Eyes"), (cornea, "remap_Corneal_surface")):
        if key in payload:
            mesh_remaps.append((obj, payload[key]))

    for obj, remap in mesh_remaps:
        for idx, ctrl in enumerate(controls):
            delta_gltf = arkit_native[idx][remap]
            delta_bl = _gltf_to_blender_deltas(delta_gltf)
            sk = _add_shape_key_array(obj, f"arkit_{ctrl}", delta_bl)
            _add_simple_driver(
                sk,
                "value",
                "v",
                [("v", arm, f'["arkit_{ctrl}"]')],
            )

    # 3. 14 Low-Frequency WrinkleLow_<ch> shape keys on GNM Head
    low_channels = low_keys["channels"].tolist()
    low_native = low_keys["native_deltas"]  # (14, 17821, 3)

    # 4. Two-stage Simple-Expression drivers & temporal proxy on GNM v4
    _set_prop_ui(arm, "temporal_enabled", 0, min_val=0, max_val=1)
    for ch, ch_cfg in driver_defs["channels"].items():
        a_prop = ch_cfg.get("activation_prop", f"A_{ch}")
        rw_prop = ch_cfg.get("raw_comp_prop", f"raw_w_{ch}")
        rs_prop = ch_cfg.get("raw_stretch_prop", f"raw_s_{ch}")
        w_prop = ch_cfg.get("comp_prop", f"w_{ch}")
        s_prop = ch_cfg.get("stretch_prop", f"s_{ch}")
        fw_prop = f"filt_w_{ch}"
        fs_prop = f"filt_s_{ch}"

        for p in (a_prop, rw_prop, rs_prop, w_prop, s_prop, fw_prop, fs_prop):
            _set_prop_ui(arm, p, 0.0, min_val=0.0, max_val=1.0)

        arkit_inputs = list(ch_cfg["arkit_inputs"])
        arkit_vars = [(inp, arm, f'["arkit_{inp}"]') for inp in arkit_inputs]

        # Stage 1: A_<ch>
        act_expr = ch_cfg["activation_expr"]
        if "u_expr" in ch_cfg:
            # Backward-compatible support for bundles that split u_expr -> activation_expr
            u_prop = ch_cfg.get("u_prop", f"u_{ch}")
            _set_prop_ui(arm, u_prop, 0.0, min_val=0.0, max_val=2.0)
            u_vars = [(v, arm, f'["arkit_{v}"]') for v in ch_cfg["u_vars"]]
            _add_simple_driver(arm, f'["{u_prop}"]', ch_cfg["u_expr"], u_vars)
            a_vars = [(v, arm, f'["{u_prop}"]' if v == "u" else f'["arkit_{v}"]') for v in ch_cfg["a_vars"]]
            _add_simple_driver(arm, f'["{a_prop}"]', act_expr, a_vars)
        else:
            _add_simple_driver(arm, f'["{a_prop}"]', act_expr, arkit_vars)

        # Stage 1: raw_w_<ch> = smoothstep(c_start, c_full, c_ref * A) * A
        _add_simple_driver(
            arm,
            f'["{rw_prop}"]',
            ch_cfg["comp_driver_expr"],
            [("A", arm, f'["{a_prop}"]')],
        )

        # Stage 1: raw_s_<ch>
        stretch_expr = ch_cfg.get("stretch_expr") or ch_cfg.get("stretch_driver_expr")
        _add_simple_driver(arm, f'["{rs_prop}"]', stretch_expr, arkit_vars)

        # Stage 2 proxy: w_<ch> = clamp((1 - te) * raw_w + te * filt_w, 0, 1)
        _add_simple_driver(
            arm,
            f'["{w_prop}"]',
            "clamp((1.0-te)*raw_w+te*filt_w,0.0,1.0)",
            [
                ("te", arm, '["temporal_enabled"]'),
                ("raw_w", arm, f'["{rw_prop}"]'),
                ("filt_w", arm, f'["{fw_prop}"]'),
            ],
        )
        _add_simple_driver(
            arm,
            f'["{s_prop}"]',
            "clamp((1.0-te)*raw_s+te*filt_s,0.0,1.0)",
            [
                ("te", arm, '["temporal_enabled"]'),
                ("raw_s", arm, f'["{rs_prop}"]'),
                ("filt_s", arm, f'["{fs_prop}"]'),
            ],
        )

    # Wire WrinkleLow_<ch> shape keys to w_<ch>
    for idx, ch in enumerate(low_channels):
        delta_gltf = low_native[idx][remap_head_welded]
        delta_bl = _gltf_to_blender_deltas(delta_gltf)
        sk_name = driver_defs["channels"][ch]["low_freq_shape_key"]
        sk = _add_shape_key_array(head, sk_name, delta_bl)
        _add_simple_driver(
            sk,
            "value",
            "w",
            [("w", arm, f'["w_{ch}"]')],
        )

    # 4b. Pose-Space Corrective (PSD) residual shape keys & nonlinear Simple-Expression drivers
    psd_rel = manifest.get("pose_correctives")
    psd_defs = driver_defs.get("pose_correctives", {})
    if psd_rel and (bundle_dir / psd_rel).is_file() and psd_defs:
        with np.load(bundle_dir / psd_rel, allow_pickle=False) as psd_npz:
            psd_names = psd_npz["names"].tolist()
            psd_native = psd_npz["native_deltas"]
        for idx, pname in enumerate(psd_names):
            pcfg = psd_defs.get(pname)
            if not pcfg:
                continue
            prop_name = str(pcfg.get("prop_name", f"psd_{pname}"))
            _set_prop_ui(arm, prop_name, 0.0, min_val=0.0, max_val=1.0)
            p_vars = [(inp, arm, f'["arkit_{inp}"]') for inp in pcfg["arkit_inputs"]]
            _add_simple_driver(arm, f'["{prop_name}"]', str(pcfg["driver_expr"]), p_vars)

            delta_gltf = psd_native[idx][remap_head_welded]
            delta_bl = _gltf_to_blender_deltas(delta_gltf)
            sk = _add_shape_key_array(head, str(pcfg.get("shape_key", pname)), delta_bl)
            _add_simple_driver(
                sk,
                "value",
                "w",
                [("w", arm, f'["{prop_name}"]')],
            )

    # 5. Subdivision (2/3) + 14x Displace modifier stack on GNM Head
    subsurf = head.modifiers.new(name="Subdivision", type="SUBSURF")
    subsurf.levels = 2
    subsurf.render_levels = 3
    subsurf.uv_smooth = "PRESERVE_BOUNDARIES"

    disp_map_files = manifest["textures"]["displacement"]
    for ch in manifest["channels"]:
        ch_cfg = driver_defs["channels"][ch]
        img = _load_image_non_color(bundle_dir / disp_map_files[ch])
        tex = bpy.data.textures.new(name=f"WrinkleDispTex_{ch}", type="IMAGE")
        tex.image = img
        tex.extension = "EXTEND"
        tex.use_color_ramp = False

        dm = head.modifiers.new(name=ch_cfg["displace_modifier"], type="DISPLACE")
        dm.texture = tex
        dm.texture_coords = "UV"
        dm.uv_layer = "UVMap"
        dm.direction = "NORMAL"
        dm.mid_level = 0.5
        dm.strength = 0.0

        disp_amp_m = float(ch_cfg["disp_amp_m"])
        _add_simple_driver(
            dm,
            "strength",
            f"{2.0 * disp_amp_m:.8f}*w",
            [("w", arm, f'["w_{ch}"]')],
        )

    # 6. Dynamic Blender 4.3.2 Tangent-Space SSS Skin Shader + Eye/Cornea/Mouth Shading
    _build_portrait_shader(head, arm, bundle_dir, manifest, driver_defs)
    _setup_eye_and_cornea_materials(eyes, cornea, mouth)

    # 7. Embed persistent temporal filter script in bpy.data.texts
    txt = bpy.data.texts.get("wrinkle_temporal_filter.py") or bpy.data.texts.new("wrinkle_temporal_filter.py")
    txt.from_string(TEMPORAL_HANDLER_CODE)
    txt.use_module = True
    # Register immediately for the session
    ns: dict = {}
    exec(compile(TEMPORAL_HANDLER_CODE, "wrinkle_temporal_filter.py", "exec"), ns)
    ns["register"]()

    # 8. Lighting, cameras, render config, pack & save
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = 120
    scene.render.fps = 24
    scene.frame_set(1)
    _setup_lighting_and_cameras(scene, head)
    _configure_cycles_device(scene)
    scene.render.resolution_x = 1024
    scene.render.resolution_y = 1024
    scene.render.resolution_percentage = 100
    scene.cycles.samples = 64

    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(args.out_blend), compress=True)
    blend1_path = Path(str(args.out_blend) + "1")
    if blend1_path.exists():
        blend1_path.unlink()


def _worker_render_smoke(args: argparse.Namespace) -> None:
    import bpy

    bpy.ops.wm.open_mainfile(filepath=str(args.blend))
    scene = bpy.context.scene
    arm = bpy.data.objects["GNM v4"]
    backend = _configure_cycles_device(scene)
    scene.cycles.samples = int(args.samples)
    scene.render.resolution_x = int(args.width)
    scene.render.resolution_y = int(args.height)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"

    arm["temporal_enabled"] = 0
    for k in list(arm.keys()):
        if k.startswith("arkit_"):
            arm[k] = 0.0

    # Render 0% rest & 100% expressive composite under Cam_Frontal
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cam = bpy.data.objects.get("Cam_Frontal")
    if cam is not None:
        scene.camera = cam

    rest_png = out_dir / "smoke_rest.png"
    scene.render.filepath = str(rest_png)
    arm.update_tag()
    bpy.context.evaluated_depsgraph_get().update()
    bpy.ops.render.render(write_still=True)

    arm["arkit_browDownLeft"] = 1.0
    arm["arkit_browDownRight"] = 1.0
    arm["arkit_eyeSquintLeft"] = 1.0
    arm["arkit_eyeSquintRight"] = 1.0
    arm["arkit_noseSneerLeft"] = 0.8
    arm["arkit_noseSneerRight"] = 0.8
    arm["arkit_mouthSmileLeft"] = 0.9
    arm["arkit_mouthSmileRight"] = 0.9
    arm["arkit_jawOpen"] = 0.35
    arm.update_tag()
    bpy.context.evaluated_depsgraph_get().update()

    expr_png = out_dir / "smoke_expr.png"
    scene.render.filepath = str(expr_png)
    bpy.ops.render.render(write_still=True)

    report = {
        "backend": backend,
        "rest_png": str(rest_png),
        "expr_png": str(expr_png),
        "w_02_glabella": float(arm["w_02_glabella"]),
        "w_04_crows_feet_L": float(arm["w_04_crows_feet_L"]),
        "w_07_nasolabial_L": float(arm["w_07_nasolabial_L"]),
    }
    Path(args.report_json).write_text(json.dumps(report, indent=2), encoding="utf-8")


def _blender_main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description="Blender 4.3.2 wrinkle rig worker")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build")
    p_build.add_argument("--rig-glb", required=True)
    p_build.add_argument("--bundle-dir", required=True)
    p_build.add_argument("--payload-npz", required=True)
    p_build.add_argument("--out-blend", required=True)

    p_smoke = sub.add_parser("render-smoke")
    p_smoke.add_argument("--blend", required=True)
    p_smoke.add_argument("--out-dir", required=True)
    p_smoke.add_argument("--report-json", required=True)
    p_smoke.add_argument("--samples", type=int, default=48)
    p_smoke.add_argument("--width", type=int, default=1024)
    p_smoke.add_argument("--height", type=int, default=1024)

    args = parser.parse_args(argv)
    if args.cmd == "build":
        _worker_build(args)
    elif args.cmd == "render-smoke":
        _worker_render_smoke(args)


if __name__ == "__main__":
    if "--" in sys.argv:
        _blender_main(sys.argv[sys.argv.index("--") + 1:])
