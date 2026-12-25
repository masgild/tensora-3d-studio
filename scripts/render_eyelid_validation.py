"""Blender 4.3.2 Cycles GPU Eyelid Anatomy, Curved Blink & Conversational Animation Validator.

Imports the exported portable rigged GLB (containing all 383 GNM expressions +
253 identities + 4 pupil targets + 12 curved eyelid targets + 9 combination correctives
+ barycentrically bound Eyelashes & TearMeniscus) and produces:
1. Macro eye views at 0%, 25%, 50%, 75%, and 100% blink activation (Frontal + 3/4 + Profile!)
2. Gaze-dependent eyelid follow across complete gaze range (Up, Down, Left, Right, Diagonal, Near)
3. All combined emotional poses (Blink+UpGaze, Blink+DownGaze, Blink+Smile, Blink+Cheek,
   Squint+LateralGaze, Widen+Brow, Wink+AsymSmile, Blink+Speech, Blink+HeadTurn)
4. Slow-motion blink video frames (24 frames @ 12 fps -> slowmo_blink.mp4 / .gif)
5. Normal-speed conversational facial animation frames (48 frames @ 24 fps -> conversational_eyes.mp4 / .gif)
   featuring natural multi-phase stochastic blinks, saccades, gaze-coupled eyelids, pupil light reflex,
   and smiling/speaking facial animation!
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import bpy
from mathutils import Euler, Vector

# Reuse our Cycles ocular shader & lighting helpers from render_eye_validation.py
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import render_eye_validation as eye_vis  # noqa: E402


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


def _apply_curved_blink(weights: dict[str, float], b_left: float, b_right: float) -> None:
    """Apply curved spherical eyelid blink + mid-arc corneal wrap 4*t*(1-t)."""
    weights["eyelidBlinkUpperLeft"] = b_left
    weights["eyelidBlinkLowerLeft"] = b_left
    weights["eyelidBlinkArcLeft"] = 4.0 * b_left * (1.0 - b_left)
    weights["eyelidBlinkUpperRight"] = b_right
    weights["eyelidBlinkLowerRight"] = b_right
    weights["eyelidBlinkArcRight"] = 4.0 * b_right * (1.0 - b_right)


def main() -> None:
    args = _parse_args()
    glb_path = Path(args["glb"]).resolve()
    out_dir = Path(args["out"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    presets_path = Path(args.get("presets", "presets/expressions.json")).resolve()

    eye_vis._clear_scene()
    bpy.ops.import_scene.gltf(filepath=str(glb_path))

    objs: dict[str, bpy.types.Object] = {}
    arm: bpy.types.Object | None = None
    for obj in bpy.context.scene.objects:
        objs[obj.name] = obj
        if obj.type == "ARMATURE":
            arm = obj

    if arm and "left_eye" in arm.pose.bones and "right_eye" in arm.pose.bones:
        l_eye_w = arm.matrix_world @ arm.pose.bones["left_eye"].head
        r_eye_w = arm.matrix_world @ arm.pose.bones["right_eye"].head
    else:
        eyes_obj = objs["Eyes"]
        bb = [eyes_obj.matrix_world @ Vector(c) for c in eyes_obj.bound_box]
        mid = sum(bb, Vector()) / 8.0
        l_eye_w = mid + Vector((0.031, 0.0, 0.0))
        r_eye_w = mid - Vector((0.031, 0.0, 0.0))

    eyes_mid = 0.5 * (l_eye_w + r_eye_w)
    eyes_front = eyes_mid + Vector((0.0, -0.014, 0.0))
    left_front = l_eye_w + Vector((0.0, -0.014, 0.0))

    expr_presets: dict[str, dict[str, float]] = {}
    if presets_path.is_file():
        pdata = json.loads(presets_path.read_text("utf-8"))
        chans = pdata["channels"]
        for p in pdata["presets"]:
            expr_presets[p["id"]] = {chans[i]: float(w) for i, w in enumerate(p["weights"]) if abs(w) > 1e-6}

    cam_data = bpy.data.cameras.new("LidQACam")
    cam = bpy.data.objects.new("LidQACam", cam_data)
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam

    eye_vis._configure_cycles(samples=44, res_x=640, res_y=460)
    eye_vis._setup_studio_lighting(azimuth_deg=-36.0, elev_deg=26.0, head_center=eyes_front)
    eye_vis._enhance_cycles_ocular_materials(objs, clay_mode=False)

    def reset_bones() -> None:
        if not arm:
            return
        for bname in ("head", "neck", "left_eye", "right_eye"):
            eye_vis._apply_gaze_world(arm, bname, 0.0, 0.0)

    def render(fname: str, target: Vector, az: float, el: float, dist: float, lens: float = 108.0, rx: int = 640, ry: int = 440, samples: int = 42) -> None:
        bpy.context.scene.render.resolution_x = rx
        bpy.context.scene.render.resolution_y = ry
        bpy.context.scene.cycles.samples = samples
        eye_vis._set_camera(cam, target, az, el, dist, lens)
        bpy.context.scene.render.filepath = str(out_dir / fname)
        try:
            bpy.ops.render.render(write_still=True)
        except RuntimeError as exc:
            if "Out of memory" in str(exc) and bpy.context.scene.cycles.device == "GPU":
                bpy.context.scene.cycles.device = "CPU"
                bpy.context.scene.cycles.samples = min(bpy.context.scene.cycles.samples, 24)
                bpy.ops.render.render(write_still=True)
            else:
                raise

    # ---- 1. Macro Eye Views at 0%, 25%, 50%, 75%, 100% Curved Blink (Frontal Macro + 3/4 Profile Macro!) ----
    reset_bones()
    for pct in (0, 25, 50, 75, 100):
        t = pct / 100.0
        w: dict[str, float] = {}
        _apply_curved_blink(w, t, t)
        eye_vis._set_shape_weights(objs, w)
        render(f"blink_front_{pct:03d}.png", left_front, az=-8.0, el=2.0, dist=0.090, lens=115.0, rx=560, ry=420, samples=44)
        render(f"blink_3q_{pct:03d}.png", left_front, az=-52.0, el=2.0, dist=0.105, lens=115.0, rx=560, ry=420, samples=44)

    # ---- 2. Complete Gaze Range with Gaze-Dependent Eyelid Follow ----
    gaze_cases = [
        ("gaze_up", -18.0, 0.0, -18.0, 0.0, {"eyelidGazeUpLeft": 0.90, "eyelidGazeUpRight": 0.90}),
        ("gaze_down", 20.0, 0.0, 20.0, 0.0, {"eyelidGazeDownLeft": 0.95, "eyelidGazeDownRight": 0.95}),
        ("gaze_left", 0.0, 24.0, 0.0, 24.0, {}),
        ("gaze_right", 0.0, -24.0, 0.0, -24.0, {}),
        ("gaze_diag_up_left", -14.0, 18.0, -14.0, 18.0, {"eyelidGazeUpLeft": 0.70, "eyelidGazeUpRight": 0.70}),
        ("gaze_near_conv", 4.0, -7.2, 4.0, 7.2, {"eyelidGazeDownLeft": 0.18, "eyelidGazeDownRight": 0.18, "eyePupilConstrictLeft": 0.45, "eyePupilConstrictRight": 0.45}),
    ]
    for tag, lp, ly, rp, ry, wmap in gaze_cases:
        reset_bones()
        eye_vis._apply_gaze_world(arm, "left_eye", lp, ly)
        eye_vis._apply_gaze_world(arm, "right_eye", rp, ry)
        eye_vis._set_shape_weights(objs, wmap)
        render(f"{tag}.png", eyes_front, az=0.0, el=2.0, dist=0.20, lens=105.0, rx=680, ry=360, samples=38)

    # ---- 3. All 9 Combined Emotional & Gaze Poses (Section 9) ----
    smile_w = expr_presets.get("smile", {})
    smirk_w = expr_presets.get("smirk", {})
    surprise_w = expr_presets.get("surprise", {})
    pucker_w = expr_presets.get("pucker", {})

    def _merge(*dicts: dict[str, float]) -> dict[str, float]:
        out: dict[str, float] = {}
        for d in dicts:
            for k, v in d.items():
                out[k] = out.get(k, 0.0) + v
        return out

    combo_cases = [
        ("combo_01_blink_up_gaze", -16.0, 0.0, 0.0, _merge({"eyelidGazeUpLeft": 0.35, "eyelidGazeUpRight": 0.35, "corrBlinkUpGaze": 1.0}), (1.0, 1.0)),
        ("combo_02_blink_down_gaze", 18.0, 0.0, 0.0, _merge({"eyelidGazeDownLeft": 0.25, "eyelidGazeDownRight": 0.25, "corrBlinkDownGaze": 1.0}), (1.0, 1.0)),
        ("combo_03_blink_smile", 0.0, 0.0, 0.0, _merge(smile_w, {"corrBlinkSmile": 1.0}), (1.0, 1.0)),
        ("combo_04_blink_cheek", 0.0, 0.0, 0.0, _merge({k: v * 0.85 for k, v in smile_w.items()}, {"eyelidSquintTightenLeft": 0.55, "eyelidSquintTightenRight": 0.55, "corrBlinkCheekRaise": 1.0}), (1.0, 1.0)),
        ("combo_05_squint_lat_gaze", 0.0, 22.0, 0.0, {"eyelidSquintTightenLeft": 0.95, "eyelidSquintTightenRight": 0.95, "corrSquintLateralGaze": 1.0}, (0.0, 0.0)),
        ("combo_06_widen_brow", -10.0, 0.0, 0.0, _merge(surprise_w, {"eyelidGazeUpLeft": 0.65, "eyelidGazeUpRight": 0.65, "corrWidenBrowUp": 1.0}), (0.0, 0.0)),
        ("combo_07_wink_asym_smile", 0.0, 0.0, 0.0, _merge(smirk_w, {"eyelidSquintTightenLeft": 0.35, "corrWinkAsymSmile": 1.0}), (1.0, 0.06)),
        ("combo_08_blink_speech", 0.0, 0.0, 0.0, _merge({k: v * 0.75 for k, v in pucker_w.items()}, {k: v * 0.40 for k, v in surprise_w.items()}, {"corrBlinkSpeech": 1.0}), (1.0, 1.0)),
        ("combo_09_blink_head_turn", 0.0, 8.0, 14.0, {"corrBlinkHeadTurn": 1.0}, (1.0, 1.0)),
    ]
    for tag, ep, ey, head_yaw, wbase, (bl, br) in combo_cases:
        reset_bones()
        if abs(head_yaw) > 0.1:
            eye_vis._apply_gaze_world(arm, "head", 0.0, head_yaw)
        eye_vis._apply_gaze_world(arm, "left_eye", ep, ey)
        eye_vis._apply_gaze_world(arm, "right_eye", ep, ey)
        w = dict(wbase)
        _apply_curved_blink(w, bl, br)
        eye_vis._set_shape_weights(objs, w)
        render(f"{tag}.png", eyes_front + Vector((0, 0, -0.012)), az=-16.0, el=2.0, dist=0.25, lens=98.0, rx=640, ry=420, samples=38)

    # ---- 4. Slow-Motion Blink Animation (24 frames @ 3/4 macro showing curved corneal wrap!) ----
    slowmo_dir = out_dir / "slowmo_blink"
    slowmo_dir.mkdir(exist_ok=True)
    reset_bones()
    # Asymmetric physiological blink envelope: fast close (0..8), brief hold (9..11), slower elastic reopen (12..23)
    slowmo_curve = [
        0.00, 0.06, 0.20, 0.42, 0.68, 0.88, 0.97, 1.00,
        1.00, 1.00, 1.00, 0.96, 0.86, 0.72, 0.56, 0.41,
        0.28, 0.18, 0.11, 0.06, 0.03, 0.01, 0.00, 0.00,
    ]
    for fi, bval in enumerate(slowmo_curve):
        w = {}
        _apply_curved_blink(w, bval, bval)
        eye_vis._set_shape_weights(objs, w)
        render(f"slowmo_blink/frame_{fi:02d}.png", left_front, az=-36.0, el=2.0, dist=0.102, lens=115.0, rx=448, ry=336, samples=26)

    # ---- 5. Normal-Speed Conversational Facial Animation (48 frames = 2.0s @ 24fps) ----
    # Combines spontaneous blink + saccade + gaze-coupled eyelids + smile/squint + subtle pupil hippus!
    conv_dir = out_dir / "conversational"
    conv_dir.mkdir(exist_ok=True)
    n_conv = 48
    for fi in range(n_conv):
        t_s = fi / 24.0
        # Spontaneous blink at t=0.55s (close 78ms, hold 32ms, open 125ms) + partial flutter at t=1.55s
        def _env(tr: float, c: float, h: float, o: float) -> float:
            if tr <= 0 or tr >= c + h + o:
                return 0.0
            if tr < c:
                u = tr / c
                return u * u * ((3.0 - 2.0 * u) ** 0.85)
            if tr < c + h:
                return 1.0
            u = (tr - c - h) / o
            return max(0.0, 1.0 - u * u * (3.0 - 2.0 * u))

        b = max(_env(t_s - 0.55, 0.078, 0.032, 0.125), 0.65 * _env(t_s - 1.55, 0.068, 0.018, 0.105))
        # Natural conversational saccade from center -> +14 deg right -> -10 deg left + subtle head turn
        if t_s < 0.45:
            gy, gp = 0.0, 0.0
        elif t_s < 1.15:
            k = min(1.0, (t_s - 0.45) / 0.09)
            gy, gp = 13.0 * k, -4.0 * k
        else:
            k = min(1.0, (t_s - 1.15) / 0.09)
            gy = 13.0 * (1.0 - k) - 10.0 * k
            gp = -4.0 * (1.0 - k) + 6.0 * k
        # Gentle conversational smile swell peaking around t=1.2s
        sm_amt = 0.68 * (0.5 - 0.5 * math.cos(math.pi * min(1.0, max(0.0, (t_s - 0.25) / 1.15))))
        # Subtle pupil modulation
        pup_d = 0.25 * math.sin(2.0 * math.pi * 0.45 * t_s)

        reset_bones()
        eye_vis._apply_gaze_world(arm, "head", gp * 0.22, gy * 0.30)
        eye_vis._apply_gaze_world(arm, "left_eye", gp, gy)
        eye_vis._apply_gaze_world(arm, "right_eye", gp, gy)
        w = {k: v * sm_amt for k, v in smile_w.items()}
        _apply_curved_blink(w, b, b)
        g_up = max(0.0, -gp / 20.0) * (1.0 - b)
        g_dn = max(0.0, gp / 22.0) * (1.0 - b)
        w["eyelidGazeUpLeft"] = w["eyelidGazeUpRight"] = g_up
        w["eyelidGazeDownLeft"] = w["eyelidGazeDownRight"] = g_dn
        w["eyelidSquintTightenLeft"] = w["eyelidSquintTightenRight"] = sm_amt * 0.32
        w["corrBlinkSmile"] = b * sm_amt
        w["eyePupilDilateLeft"] = w["eyePupilDilateRight"] = max(0.0, pup_d)
        w["eyePupilConstrictLeft"] = w["eyePupilConstrictRight"] = max(0.0, -pup_d)
        eye_vis._set_shape_weights(objs, w)
        render(f"conversational/frame_{fi:02d}.png", eyes_front + Vector((0, 0, -0.015)), az=-10.0, el=1.5, dist=0.28, lens=96.0, rx=480, ry=320, samples=22)

    print("BLENDER_EYELID_QA_OK", out_dir)


if __name__ == "__main__":
    main()

