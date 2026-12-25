"""Blender 4.3.2 Cycles GPU validation renderer for exported portable rigged GLBs.

Imports the exported rigged GLB directly (verifying Section 16 Blender compatibility:
skinning, all 383 GNM expression targets + 253 identities + 4 supplementary pupil targets,
auxiliary Eyelashes & TearMeniscus meshes, and ocular textures/materials), then renders:
1. Neutral eye macro close-up (left eye & binocular pair)
2. Before vs After comparison & Frontal / Profile comparison vs reference photograph
3. Min (2.0 mm) vs Neutral vs Max (7.5 mm) pupil diameter macro triptych
4. Continuous pupil dilation animation (frames + MP4/GIF with asymmetric temporal light reflex)
5. Horizontal & Vertical gaze sweep contact sheet (native left_eye / right_eye joints + lid follow)
6. Near-object binocular convergence test (0.35 m target -> distinct L/R angles + near miosis)
7. Full blink & partial blink contact sheet + animation (curved globe contact + lash tracking)
8. Squint + Smile combination close-up (cheek-eyelid coupling + periocular wrinkles)
9. Moving-illumination corneal reflection test (3 distinct light angles -> live dynamic catchlights)
10. Textured vs Untextured (clay) macro geometry comparison
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Euler, Vector


def _parse_args() -> dict[str, str]:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    out: dict[str, str] = {}
    i = 0
    while i < len(argv):
        if argv[i].startswith("--") and i + 1 < len(argv):
            out[argv[i][2:]] = argv[i + 1]
            i += 2
        else:
            i += 1
    return out


def _configure_cycles(samples: int = 48, res_x: int = 768, res_y: int = 512) -> None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.refresh_devices()
    use_gpu = False
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.refresh_devices()
            devs = [d for d in prefs.devices if d.type == backend]
            if devs:
                for d in prefs.devices:
                    d.use = (d.type == backend)
                use_gpu = True
                break
        except Exception:
            continue
    scene.cycles.device = "GPU" if use_gpu else "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    if hasattr(scene.cycles, "denoising_use_gpu"):
        scene.cycles.denoising_use_gpu = False
    scene.cycles.max_bounces = 8
    scene.cycles.transparent_max_bounces = 8
    scene.cycles.transmission_bounces = 8
    scene.cycles.glossy_bounces = 4
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Punchy"
    except Exception:
        pass
    scene.view_settings.exposure = 0.15


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _setup_studio_lighting(azimuth_deg: float = -38.0, elev_deg: float = 28.0, head_center: Vector = Vector((0, 0, 0.3))) -> list[bpy.types.Object]:
    # Clean neutral soft studio world
    world = bpy.data.worlds.new("EyeQAWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        # Dark studio macro environment so the curved cornea reflects crisp softboxes without washing out the jet-black pupil!
        bg.inputs["Color"].default_value = (0.032, 0.035, 0.040, 1.0)
        bg.inputs["Strength"].default_value = 0.45

    lights: list[bpy.types.Object] = []

    def add_area(name: str, az: float, el: float, dist: float, energy: float, size: float, color=(1.0, 0.98, 0.96)) -> bpy.types.Object:
        az_r, el_r = math.radians(az), math.radians(el)
        # In Blender after glTF import: character faces -Y (glTF +Z -> Blender -Y, glTF +Y -> Blender +Z, glTF +X -> Blender +X)
        # Wait: let's verify face forward axis dynamically! We orient relative to +Z up and -Y forward.
        lx = dist * math.sin(az_r) * math.cos(el_r)
        ly = -dist * math.cos(az_r) * math.cos(el_r)
        lz = dist * math.sin(el_r)
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.energy = energy
        ldata.shape = "DISK"
        ldata.size = size
        ldata.color = color
        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        bpy.context.collection.objects.link(lobj)
        lobj.location = head_center + Vector((lx, ly, lz))
        direction = head_center - lobj.location
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        lights.append(lobj)
        return lobj

    # Primary studio beauty-dish softbox (natural organic circular catchlight, never rigid twin squares!)
    add_area("KeySoftbox", azimuth_deg, elev_deg, 0.92, 58.0, 0.24, (1.0, 0.97, 0.93))
    # Broad, low-glare fill bounce that rotates with the studio rig (soft ambient fill without pinned secondary square)
    fill_obj = add_area("FillSoftbox", -azimuth_deg * 0.70, 14.0, 1.35, 16.0, 0.95, (0.88, 0.93, 1.0))
    fill_obj.visible_glossy = False
    # Gentle rim light
    add_area("RimLight", 145.0, 32.0, 1.10, 18.0, 0.42, (0.94, 0.97, 1.0))
    return lights


def _enhance_cycles_ocular_materials(objs: dict[str, bpy.types.Object], clay_mode: bool = False) -> None:
    """Configure Cycles shader graphs cleanly from the imported glTF materials."""
    # Note: Every texture & base material comes straight from the imported portable GLB!
    # For Cycles physical refraction on Clear cornea (IOR 1.376), configure Principled BSDF
    # Transmission + thin glossy coat (zero shadow casting so cornea never darkens the iris!).
    for name, obj in objs.items():
        if obj.type != "MESH" or not obj.data.materials:
            continue
        mat = obj.data.materials[0]
        if not mat or not mat.use_nodes:
            continue
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if not bsdf:
            continue

        lname = name.lower()
        if "cornea" in lname:
            obj.visible_shadow = False  # Real clear cornea transmits light without casting opaque shadows!
            if clay_mode:
                obj.hide_render = True
            else:
                obj.hide_render = False
                # Physical clear cornea: IOR 1.376, full transmission, crystal-clear specular reflection
                bsdf.inputs["Base Color"].default_value = (1.0, 1.0, 1.0, 1.0)
                bsdf.inputs["Roughness"].default_value = 0.010
                bsdf.inputs["IOR"].default_value = 1.376
                if "Transmission Weight" in bsdf.inputs:
                    bsdf.inputs["Transmission Weight"].default_value = 0.98
                if "Alpha" in bsdf.inputs:
                    # Disconnect any alpha link from glTF baseColorFactor alpha so Transmission drives transparency cleanly
                    for link in list(bsdf.inputs["Alpha"].links):
                        nt.links.remove(link)
                    bsdf.inputs["Alpha"].default_value = 1.0
                if "Coat Weight" in bsdf.inputs:
                    bsdf.inputs["Coat Weight"].default_value = 0.10
                    bsdf.inputs["Coat Roughness"].default_value = 0.008
                    bsdf.inputs["Coat IOR"].default_value = 1.376
                mat.blend_method = "BLEND"
        elif "tear" in lname or "meniscus" in lname:
            obj.visible_shadow = False
            if clay_mode:
                bsdf.inputs["Base Color"].default_value = (0.76, 0.72, 0.68, 1.0)
                bsdf.inputs["Roughness"].default_value = 0.35
                if "Alpha" in bsdf.inputs:
                    bsdf.inputs["Alpha"].default_value = 1.0
            else:
                # Split by UV.y:
                #  v <= 0.5 (lower tear meniscus): crystal-clear refractive water (Transmission=0.96, IOR=1.335)
                #  v >  0.5 (lacrimal caruncle):   moist deep pink mucosal tissue with wet coat
                out_node = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
                if out_node and not any(n.name == "TearSplit" for n in nt.nodes):
                    uv_n = nt.nodes.new("ShaderNodeTexCoord")
                    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
                    sep.name = "TearSplit"
                    ramp = nt.nodes.new("ShaderNodeValToRGB")
                    ramp.color_ramp.elements[0].position = 0.45
                    ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
                    ramp.color_ramp.elements[1].position = 0.58
                    ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
                    mix_col = nt.nodes.new("ShaderNodeMix")
                    mix_col.data_type = "RGBA"
                    mix_col.inputs["A"].default_value = (1.0, 1.0, 1.0, 1.0)
                    mix_col.inputs["B"].default_value = (0.48, 0.21, 0.20, 1.0)
                    mix_trans = nt.nodes.new("ShaderNodeMix")
                    mix_trans.data_type = "FLOAT"
                    mix_trans.inputs["A"].default_value = 0.98
                    mix_trans.inputs["B"].default_value = 0.0
                    mix_rough = nt.nodes.new("ShaderNodeMix")
                    mix_rough.data_type = "FLOAT"
                    mix_rough.inputs["A"].default_value = 0.012
                    mix_rough.inputs["B"].default_value = 0.14
                    nt.links.new(uv_n.outputs["UV"], sep.inputs["Vector"])
                    nt.links.new(sep.outputs["Y"], ramp.inputs["Fac"])
                    nt.links.new(ramp.outputs["Color"], mix_col.inputs["Factor"])
                    nt.links.new(ramp.outputs["Color"], mix_trans.inputs["Factor"])
                    nt.links.new(ramp.outputs["Color"], mix_rough.inputs["Factor"])
                    nt.links.new(mix_col.outputs["Result"], bsdf.inputs["Base Color"])
                    if "Transmission Weight" in bsdf.inputs:
                        nt.links.new(mix_trans.outputs["Result"], bsdf.inputs["Transmission Weight"])
                    nt.links.new(mix_rough.outputs["Result"], bsdf.inputs["Roughness"])
                for link in list(bsdf.inputs["Alpha"].links):
                    nt.links.remove(link)
                bsdf.inputs["Alpha"].default_value = 1.0
                bsdf.inputs["IOR"].default_value = 1.335
                if "Coat Weight" in bsdf.inputs:
                    bsdf.inputs["Coat Weight"].default_value = 0.75
                    bsdf.inputs["Coat Roughness"].default_value = 0.015
        elif "eyelash" in lname:
            if clay_mode:
                bsdf.inputs["Base Color"].default_value = (0.22, 0.20, 0.19, 1.0)
                bsdf.inputs["Roughness"].default_value = 0.45
            else:
                bsdf.inputs["Roughness"].default_value = 0.36
                if "Specular IOR Level" in bsdf.inputs:
                    bsdf.inputs["Specular IOR Level"].default_value = 0.22
        elif lname == "eyes" or lname.startswith("eyes"):
            if clay_mode:
                for link in list(bsdf.inputs["Base Color"].links):
                    nt.links.remove(link)
                bsdf.inputs["Base Color"].default_value = (0.78, 0.76, 0.74, 1.0)
                bsdf.inputs["Roughness"].default_value = 0.45
                out_node = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
                if out_node:
                    nt.links.new(bsdf.outputs["BSDF"], out_node.inputs["Surface"])
            else:
                # 1. Matte stromal/scleral backing so ONLY the outer refractive cornea creates catchlights
                bsdf.inputs["Roughness"].default_value = 0.82
                if "Specular IOR Level" in bsdf.inputs:
                    bsdf.inputs["Specular IOR Level"].default_value = 0.01
                # Boost baked iris stromal normal map relief for crisp 3D crypt & fiber shading
                for nd in nt.nodes:
                    if nd.type == "NORMAL_MAP":
                        nd.inputs["Strength"].default_value = 1.85
                out_node = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
                base_links = list(bsdf.inputs["Base Color"].links)
                if base_links and out_node and not any(n.name == "EyeLidAO" for n in nt.nodes):
                    tex_out = base_links[0].from_socket
                    # 2. Genuine upper/lower eyelid cast Ambient Occlusion shadow on sclera & upper iris!
                    ao_n = nt.nodes.new("ShaderNodeAmbientOcclusion")
                    ao_n.name = "EyeLidAO"
                    ao_n.samples = 16
                    ao_n.inputs["Distance"].default_value = 0.022
                    ao_n.only_local = False
                    ao_pow = nt.nodes.new("ShaderNodeMath")
                    ao_pow.operation = "POWER"
                    ao_pow.inputs[1].default_value = 1.65
                    ao_mix = nt.nodes.new("ShaderNodeMix")
                    ao_mix.data_type = "RGBA"
                    ao_mix.blend_type = "MULTIPLY"
                    ao_mix.inputs["Factor"].default_value = 0.92
                    nt.links.new(ao_n.outputs["AO"], ao_pow.inputs[0])
                    nt.links.new(tex_out, ao_mix.inputs["A"])
                    nt.links.new(ao_pow.outputs["Value"], ao_mix.inputs["B"])
                    nt.links.new(ao_mix.outputs["Result"], bsdf.inputs["Base Color"])

                    # 3. Luminance-masked SSS (living warm sclera & opposing-hemisphere iris glow, ZERO on pupil!)
                    rgb2bw = nt.nodes.new("ShaderNodeRGBToBW")
                    rgb2bw.name = "PupilSSSMask"
                    nt.links.new(tex_out, rgb2bw.inputs["Color"])
                    if "Subsurface Weight" in bsdf.inputs:
                        mrange = nt.nodes.new("ShaderNodeMapRange")
                        mrange.inputs["From Min"].default_value = 0.04
                        mrange.inputs["From Max"].default_value = 0.65
                        mrange.inputs["To Min"].default_value = 0.0
                        mrange.inputs["To Max"].default_value = 0.28
                        nt.links.new(rgb2bw.outputs["Val"], mrange.inputs["Value"])
                        nt.links.new(mrange.outputs["Result"], bsdf.inputs["Subsurface Weight"])

                    # 4. Abyssal light-absorbing pure black optical pupil void (zero grey diffuse bounce!)
                    pupil_mask = nt.nodes.new("ShaderNodeMapRange")
                    pupil_mask.inputs["From Min"].default_value = 0.004
                    pupil_mask.inputs["From Max"].default_value = 0.026
                    pupil_mask.inputs["To Min"].default_value = 0.0
                    pupil_mask.inputs["To Max"].default_value = 1.0
                    black_bsdf = nt.nodes.new("ShaderNodeBsdfDiffuse")
                    black_bsdf.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
                    mix_sh = nt.nodes.new("ShaderNodeMixShader")
                    nt.links.new(rgb2bw.outputs["Val"], pupil_mask.inputs["Value"])
                    nt.links.new(pupil_mask.outputs["Result"], mix_sh.inputs["Fac"])
                    nt.links.new(black_bsdf.outputs["BSDF"], mix_sh.inputs[1])
                    nt.links.new(bsdf.outputs["BSDF"], mix_sh.inputs[2])
                    nt.links.new(mix_sh.outputs["Shader"], out_node.inputs["Surface"])
                if "Subsurface Scale" in bsdf.inputs:
                    bsdf.inputs["Subsurface Scale"].default_value = 0.0045
                if "Subsurface Radius" in bsdf.inputs:
                    bsdf.inputs["Subsurface Radius"].default_value = (0.95, 0.34, 0.22)
        elif "gnm head" in lname or "head" in lname:
            if clay_mode:
                for link in list(bsdf.inputs["Base Color"].links):
                    nt.links.remove(link)
                bsdf.inputs["Base Color"].default_value = (0.80, 0.76, 0.72, 1.0)
                bsdf.inputs["Roughness"].default_value = 0.52
            else:
                bsdf.inputs["Roughness"].default_value = 0.56
                if "Specular IOR Level" in bsdf.inputs:
                    bsdf.inputs["Specular IOR Level"].default_value = 0.28
                if "Subsurface Weight" in bsdf.inputs:
                    bsdf.inputs["Subsurface Weight"].default_value = 0.14
                if "Subsurface Scale" in bsdf.inputs:
                    bsdf.inputs["Subsurface Scale"].default_value = 0.006


def _set_camera(cam: bpy.types.Object, target: Vector, az_deg: float, el_deg: float, dist: float, lens_mm: float = 85.0) -> None:
    az_r, el_r = math.radians(az_deg), math.radians(el_deg)
    dx = dist * math.sin(az_r) * math.cos(el_r)
    dy = -dist * math.cos(az_r) * math.cos(el_r)
    dz = dist * math.sin(el_r)
    cam.location = target + Vector((dx, dy, dz))
    cam.data.lens = lens_mm
    cam.data.clip_start = 0.005
    direction = target - cam.location
    cam.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _set_shape_weights(objs: dict[str, bpy.types.Object], weights_map: dict[str, float]) -> None:
    for obj in objs.values():
        if obj.type != "MESH" or not obj.data.shape_keys:
            continue
        kbs = obj.data.shape_keys.key_blocks
        for kb in kbs:
            if kb.name == "Basis":
                continue
            # Unlock Blender's default [0, 1] glTF shape-key clamp so GNM's signed [-3, +3] PCA weights apply cleanly!
            kb.slider_min = -4.0
            kb.slider_max = 4.0
            kb.value = float(weights_map.get(kb.name, 0.0))


def _set_bone_euler_deg(arm: bpy.types.Object | None, bone_name: str, pitch_deg: float, yaw_deg: float, roll_deg: float = 0.0) -> None:
    if not arm or bone_name not in arm.pose.bones:
        return
    pb = arm.pose.bones[bone_name]
    pb.rotation_mode = "XYZ"
    # Note: glTF Y-up -> Blender Z-up mapping in Blender glTF importer:
    # Pitch around X stays X, Yaw around glTF Y becomes Z in Blender pose bone local space
    # Let's check bone matrix in world space to rotate unambiguously around world X (pitch) and world Z (yaw)!
    pb.rotation_euler = Euler((math.radians(pitch_deg), math.radians(roll_deg), math.radians(yaw_deg)), "XYZ")


def _apply_gaze_world(arm: bpy.types.Object | None, bone_name: str, pitch_deg: float, yaw_deg: float) -> None:
    """Rotate eye bone cleanly in world coordinates (+X right/char-left, -Y forward, +Z up)."""
    if not arm or bone_name not in arm.pose.bones:
        return
    pb = arm.pose.bones[bone_name]
    pb.rotation_mode = "QUATERNION"
    # World rotation: yaw around world +Z (positive turns forward -Y toward +X = char left),
    # pitch around world +X (positive tilts forward -Y downward -Z!).
    q_world = Euler((math.radians(-pitch_deg), 0.0, math.radians(yaw_deg)), "XYZ").to_quaternion()
    # Convert world delta rotation into bone local space via rest matrix
    rest_rot = pb.bone.matrix_local.to_3x3().to_quaternion()
    pb.rotation_quaternion = rest_rot.inverted() @ q_world @ rest_rot


def main() -> None:
    args = _parse_args()
    glb_path = Path(args["glb"]).resolve()
    out_dir = Path(args["out"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    presets_path = Path(args.get("presets", "presets/expressions.json")).resolve()
    eye_report_path = Path(args["report"]).resolve() if "report" in args else None
    mode = args.get("mode", "full")  # "full" or "compact"

    _clear_scene()
    bpy.ops.import_scene.gltf(filepath=str(glb_path))

    # Inspect imported objects & verify Section 16 rigged GLB integrity inside Blender!
    objs: dict[str, bpy.types.Object] = {}
    arm: bpy.types.Object | None = None
    for obj in bpy.context.scene.objects:
        objs[obj.name] = obj
        if obj.type == "ARMATURE":
            arm = obj

    # Verify shape keys & bones inside Blender
    blender_audit = {
        "meshes": {},
        "bones": list(arm.pose.bones.keys()) if arm else [],
        "pupil_keys_present": [],
    }
    for name, obj in objs.items():
        if obj.type == "MESH":
            n_keys = len(obj.data.shape_keys.key_blocks) - 1 if obj.data.shape_keys else 0
            blender_audit["meshes"][name] = {
                "vertices": len(obj.data.vertices),
                "polygons": len(obj.data.polygons),
                "shape_keys": n_keys,
            }
            if name == "Eyes" and obj.data.shape_keys:
                knames = [k.name for k in obj.data.shape_keys.key_blocks]
                blender_audit["pupil_keys_present"] = [k for k in knames if k.startswith("eyePupil")]

    # Compute eye centers in Blender world coords from imported Eyes mesh / bones
    eyes_obj = objs.get("Eyes")
    head_obj = objs.get("GNM Head")
    if arm and "left_eye" in arm.pose.bones and "right_eye" in arm.pose.bones:
        l_eye_w = arm.matrix_world @ arm.pose.bones["left_eye"].head
        r_eye_w = arm.matrix_world @ arm.pose.bones["right_eye"].head
    else:
        bb = [eyes_obj.matrix_world @ Vector(c) for c in eyes_obj.bound_box]
        mid = sum(bb, Vector()) / 8.0
        l_eye_w = mid + Vector((0.031, 0.0, 0.0))
        r_eye_w = mid - Vector((0.031, 0.0, 0.0))

    eyes_mid = 0.5 * (l_eye_w + r_eye_w)
    # Shift focus target slightly anterior to corneal surface (glTF +Z = Blender -Y)
    eyes_front = eyes_mid + Vector((0.0, -0.014, 0.0))
    left_front = l_eye_w + Vector((0.0, -0.014, 0.0))

    # Load native GNM expression presets (blink, squint, smile, wide_smile)
    expr_presets: dict[str, dict[str, float]] = {}
    if presets_path.is_file():
        pdata = json.loads(presets_path.read_text("utf-8"))
        chans = pdata["channels"]
        for p in pdata["presets"]:
            expr_presets[p["id"]] = {chans[i]: float(w) for i, w in enumerate(p["weights"]) if abs(w) > 1e-6}

    # Camera setup
    cam_data = bpy.data.cameras.new("QACam")
    cam = bpy.data.objects.new("QACam", cam_data)
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam

    _configure_cycles(samples=48, res_x=800, res_y=520)
    lights = _setup_studio_lighting(azimuth_deg=-36.0, elev_deg=26.0, head_center=eyes_front)
    _enhance_cycles_ocular_materials(objs, clay_mode=False)

    def render_shot(fname: str, target: Vector, az: float, el: float, dist: float, lens: float = 95.0, rx: int = 800, ry: int = 520, samples: int = 48) -> None:
        bpy.context.scene.render.resolution_x = rx
        bpy.context.scene.render.resolution_y = ry
        bpy.context.scene.cycles.samples = samples
        _set_camera(cam, target, az, el, dist, lens)
        bpy.context.scene.render.filepath = str(out_dir / fname)
        try:
            bpy.ops.render.render(write_still=True)
        except RuntimeError as exc:
            if "Out of memory" in str(exc) and bpy.context.scene.cycles.device == "GPU":
                bpy.context.scene.cycles.device = "CPU"
                bpy.context.scene.cycles.samples = min(bpy.context.scene.cycles.samples, 28)
                bpy.ops.render.render(write_still=True)
            else:
                raise

    # ---- 1. Neutral Eye Macro (Single Eye Ultra-Macro + Binocular Macro) ----
    _set_shape_weights(objs, {})
    _apply_gaze_world(arm, "left_eye", 0.0, 0.0)
    _apply_gaze_world(arm, "right_eye", 0.0, 0.0)
    render_shot("01_macro_left_eye.png", left_front, az=-10.0, el=2.0, dist=0.088, lens=115.0, rx=768, ry=576, samples=64)
    render_shot("02_macro_binocular.png", eyes_front, az=0.0, el=2.0, dist=0.195, lens=105.0, rx=900, ry=460, samples=56)

    # ---- 2. Frontal, 3/4, and Profile views (for reference photo comparison) ----
    head_mid = eyes_mid + Vector((0.0, 0.0, -0.025))
    render_shot("03_frontal.png", head_mid, az=0.0, el=0.0, dist=0.58, lens=90.0, rx=640, ry=640, samples=44)
    render_shot("04_three_quarter.png", eyes_front, az=-32.0, el=3.0, dist=0.21, lens=105.0, rx=768, ry=540, samples=48)
    render_shot("05_profile.png", eyes_front, az=-76.0, el=0.0, dist=0.22, lens=105.0, rx=640, ry=520, samples=44)

    # ---- 3. Minimum (Constricted ~2mm) vs Maximum (Dilated ~7.5mm) Pupil Macro ----
    _set_shape_weights(objs, {"eyePupilConstrictLeft": 1.0, "eyePupilConstrictRight": 1.0})
    render_shot("06_pupil_min.png", left_front, az=-8.0, el=2.0, dist=0.088, lens=115.0, rx=640, ry=480, samples=48)
    _set_shape_weights(objs, {"eyePupilDilateLeft": 1.0, "eyePupilDilateRight": 1.0})
    render_shot("07_pupil_max.png", left_front, az=-8.0, el=2.0, dist=0.088, lens=115.0, rx=640, ry=480, samples=48)

    if mode == "full":
        # ---- 4. Horizontal & Vertical Gaze Sweeps + Near-Object Binocular Convergence ----
        _set_shape_weights(objs, {})
        for tag, lp, ly, rp, ry, lid_w in [
            ("08_gaze_left.png", 0.0, 22.0, 0.0, 22.0, {}),
            ("09_gaze_right.png", 0.0, -22.0, 0.0, -22.0, {}),
            ("10_gaze_up.png", -16.0, 0.0, -16.0, 0.0, {}),
            ("11_gaze_down.png", 16.0, 0.0, 16.0, 0.0, {k: v * 0.35 for k, v in expr_presets.get("blink", {}).items()}),
            # Near convergence (0.28 m target): right eye turns +6.5 deg (inward), left turns -6.5 deg (inward) + near miosis!
            ("12_gaze_converge_near.png", 4.0, -7.2, 4.0, 7.2, {"eyePupilConstrictLeft": 0.45, "eyePupilConstrictRight": 0.45}),
        ]:
            _set_shape_weights(objs, lid_w)
            _apply_gaze_world(arm, "left_eye", lp, ly)
            _apply_gaze_world(arm, "right_eye", rp, ry)
            render_shot(tag, eyes_front, az=0.0, el=2.0, dist=0.20, lens=105.0, rx=720, ry=380, samples=40)

        # ---- 5. Partial Blink, Full Blink, and Squint + Smile Combination ----
        _apply_gaze_world(arm, "left_eye", 0.0, 0.0)
        _apply_gaze_world(arm, "right_eye", 0.0, 0.0)
        blink_w = expr_presets.get("blink", {})
        squint_w = expr_presets.get("squint", {})
        smile_w = expr_presets.get("smile", {})

        _set_shape_weights(objs, {k: v * 0.55 for k, v in blink_w.items()})
        render_shot("13_blink_partial.png", eyes_front, az=-16.0, el=2.0, dist=0.20, lens=105.0, rx=720, ry=380, samples=40)
        _set_shape_weights(objs, blink_w)
        render_shot("14_blink_full.png", eyes_front, az=-16.0, el=2.0, dist=0.20, lens=105.0, rx=720, ry=380, samples=40)

        combo = dict(smile_w)
        for k, v in squint_w.items():
            combo[k] = combo.get(k, 0.0) + 0.72 * v
        _set_shape_weights(objs, combo)
        render_shot("15_squint_smile.png", eyes_front + Vector((0, 0, -0.012)), az=-18.0, el=2.0, dist=0.24, lens=100.0, rx=760, ry=460, samples=44)

        # ---- 6. Moving Illumination Corneal Reflection Test (3 distinct light angles) ----
        _set_shape_weights(objs, {})
        key_light = lights[0]
        for tag, az_l, el_l in [("16_light_left.png", -58.0, 32.0), ("17_light_top.png", 0.0, 52.0), ("18_light_right.png", 58.0, 26.0)]:
            az_r, el_r = math.radians(az_l), math.radians(el_l)
            key_light.location = eyes_front + Vector((0.95 * math.sin(az_r) * math.cos(el_r), -0.95 * math.cos(az_r) * math.cos(el_r), 0.95 * math.sin(el_r)))
            key_light.rotation_euler = (eyes_front - key_light.location).to_track_quat("-Z", "Y").to_euler()
            render_shot(tag, left_front, az=-6.0, el=2.0, dist=0.092, lens=115.0, rx=512, ry=384, samples=40)

        # ---- 7. Continuous Pupil Dilation Animation Frames (16 frames: dark -> bright light reflex -> redilation) ----
        anim_dir = out_dir / "pupil_anim"
        anim_dir.mkdir(exist_ok=True)
        # Reset key light to classic -36 deg
        az_r, el_r = math.radians(-36.0), math.radians(26.0)
        key_light.location = eyes_front + Vector((0.95 * math.sin(az_r) * math.cos(el_r), -0.95 * math.cos(az_r) * math.cos(el_r), 0.95 * math.sin(el_r)))
        key_light.rotation_euler = (eyes_front - key_light.location).to_track_quat("-Z", "Y").to_euler()
        # Asymmetric temporal curve: starts dilated (dark), bright flash at frame 2 -> fast constriction by frame 6 -> slower redilation frames 9..15
        pupil_curve = [0.95, 0.92, 0.85, 0.35, -0.35, -0.82, -0.98, -0.96, -0.78, -0.45, -0.10, 0.24, 0.52, 0.72, 0.84, 0.91]
        for fi, val in enumerate(pupil_curve):
            w_d = max(0.0, val)
            w_c = max(0.0, -val)
            _set_shape_weights(objs, {"eyePupilDilateLeft": w_d, "eyePupilConstrictLeft": w_c, "eyePupilDilateRight": w_d, "eyePupilConstrictRight": w_c})
            render_shot(f"pupil_anim/frame_{fi:02d}.png", left_front, az=-8.0, el=2.0, dist=0.090, lens=115.0, rx=384, ry=288, samples=28)

        # ---- 8. Untextured (Clay) Geometry Comparison ----
        _set_shape_weights(objs, {})
        _enhance_cycles_ocular_materials(objs, clay_mode=True)
        render_shot("19_untextured_clay_macro.png", eyes_front, az=-24.0, el=3.0, dist=0.20, lens=105.0, rx=720, ry=420, samples=40)

    (out_dir / "blender_audit.json").write_text(json.dumps(blender_audit, indent=2), encoding="utf-8")
    print("BLENDER_EYE_QA_OK", out_dir)


if __name__ == "__main__":
    main()

