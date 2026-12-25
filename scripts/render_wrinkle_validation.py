"""Headless Blender 4.3.2 Cycles OPTIX comparison matrix & animated expression validation.

Generates:
  1. Comparison Render Matrix (temporal_enabled=0, 1024x1024 default, denoised Cycles OPTIX):
     - Intensity sweep (0%, 25%, 50%, 75%, 100%) across 4 views (frontal, profile,
       three_quarter, macro) x 2 lightings (studio, grazing) for 3 complementary hero
       expressions covering all 10 anatomical wrinkle regions (14 L/R channels):
         * upper_frown_squint  (02_glabella, 03_nasal_bridge, 04_crows_feet, 05_lower_eyelid,
                                06_bunny_lines, 07_nasolabial; macro=Cam_Macro)
         * brow_surprise       (01_forehead + lower-face stretch; macro=Cam_Macro_Upper)
         * lower_pucker_chin   (08_perioral, 09_chin_dimpling, 10_labiomental; macro=Cam_Macro_Lower)
     - Mode ablations at 100% (geom_only, mat_only, combined) across
       [frontal, three_quarter, macro] x [studio, grazing] on all 3 hero expressions.
  2. Animated Expression Demonstration (temporal_enabled=1, 240 frames @ 24 fps):
     - Continuous sequence covering neutral rest -> blink -> speech (with synchronized Mouth)
       -> laughter & Duchenne smile -> rapid emotional transitions (surprise -> frown ->
       asymmetrical smirk/wink -> pucker/chin) -> smooth relaxation back to 0% rest.
     - Computes raw_w_*/raw_s_* across frames 1..240, filters via
       engine.face_wrinkles.WrinkleTemporalFilter(0.045, 0.085), bakes F-curves onto
       filt_w_*/filt_s_* and arkit_* controls, renders PNG frames, encodes
       animation/expression_demo.mp4 via Blender VSE (MPEG4/H264), and writes
       animation/temporal_telemetry.json.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_BLEND = Path("assets/wrinkle_rig/head_wrinkle_rig.blend")
DEFAULT_OUT_DIR = Path("assets/wrinkle_rig")

SWEEP_INTENSITIES: tuple[int, ...] = (0, 25, 50, 75, 100)
SWEEP_VIEWS: tuple[str, ...] = ("frontal", "profile", "three_quarter", "macro")
ABLATION_VIEWS: tuple[str, ...] = ("frontal", "three_quarter", "macro")
ABLATION_MODES: tuple[str, ...] = ("geom_only", "mat_only", "combined")
LIGHTINGS: tuple[str, ...] = ("studio", "grazing")

HERO_EXPRESSIONS: dict[str, dict[str, object]] = {
    "upper_frown_squint": {
        "controls": {
            "browDownLeft": 1.0,
            "browDownRight": 1.0,
            "eyeSquintLeft": 1.0,
            "eyeSquintRight": 1.0,
            "cheekSquintLeft": 0.8,
            "cheekSquintRight": 0.8,
            "noseSneerLeft": 0.9,
            "noseSneerRight": 0.9,
        },
        "macro_camera": "Cam_Macro",
        "regions": [
            "02_glabella",
            "03_nasal_bridge",
            "04_crows_feet",
            "05_lower_eyelid",
            "06_bunny_lines",
            "07_nasolabial",
        ],
    },
    "brow_surprise": {
        "controls": {
            "browInnerUp": 1.0,
            "browOuterUpLeft": 1.0,
            "browOuterUpRight": 1.0,
            "jawOpen": 0.35,
        },
        "macro_camera": "Cam_Macro_Upper",
        "regions": ["01_forehead"],
    },
    "lower_pucker_chin": {
        "controls": {
            "mouthPucker": 1.0,
            "mouthFunnel": 0.35,
            "mouthShrugLower": 1.0,
            "mouthPressLeft": 0.85,
            "mouthPressRight": 0.85,
            "mouthClose": 0.5,
        },
        "macro_camera": "Cam_Macro_Lower",
        "regions": ["08_perioral", "09_chin_dimpling", "10_labiomental"],
    },
}

CORE_VALIDATION_EXPRESSIONS: tuple[str, ...] = (
    "neutral",
    "subtle_smile",
    "genuine_smile",
    "broad_smile",
    "laughter",
    "sneer",
    "asymmetric_smirk",
)

EXPRESSION_GALLERY: dict[str, dict[str, object]] = {
    "neutral": {
        "label": "Neutral",
        "core": True,
        "controls": {},
    },
    "subtle_smile": {
        "label": "Subtle Smile",
        "core": True,
        "controls": {
            "mouthSmileLeft": 0.44,
            "mouthSmileRight": 0.44,
            "cheekSquintLeft": 0.26,
            "cheekSquintRight": 0.26,
            "eyeSquintLeft": 0.18,
            "eyeSquintRight": 0.18,
            "mouthDimpleLeft": 0.16,
            "mouthDimpleRight": 0.16,
            "mouthClose": 0.18,
        },
    },
    "genuine_smile": {
        "label": "Genuine Smile (Duchenne)",
        "core": True,
        "controls": {
            "mouthSmileLeft": 0.92,
            "mouthSmileRight": 0.92,
            "cheekSquintLeft": 0.80,
            "cheekSquintRight": 0.80,
            "eyeSquintLeft": 0.72,
            "eyeSquintRight": 0.72,
            "mouthDimpleLeft": 0.30,
            "mouthDimpleRight": 0.30,
            "mouthClose": 0.56,
            "mouthPressLeft": 0.24,
            "mouthPressRight": 0.24,
        },
    },
    "broad_smile": {
        "label": "Broad Smile",
        "core": True,
        "controls": {
            "mouthSmileLeft": 1.0,
            "mouthSmileRight": 1.0,
            "cheekSquintLeft": 0.90,
            "cheekSquintRight": 0.90,
            "eyeSquintLeft": 0.86,
            "eyeSquintRight": 0.86,
            "jawOpen": 0.28,
            "mouthUpperUpLeft": 0.24,
            "mouthUpperUpRight": 0.24,
            "mouthLowerDownLeft": 0.26,
            "mouthLowerDownRight": 0.26,
            "mouthDimpleLeft": 0.26,
            "mouthDimpleRight": 0.26,
            "noseSneerLeft": 0.10,
            "noseSneerRight": 0.10,
        },
    },
    "laughter": {
        "label": "Laughter",
        "core": True,
        "controls": {
            "mouthSmileLeft": 1.0,
            "mouthSmileRight": 1.0,
            "cheekSquintLeft": 0.96,
            "cheekSquintRight": 0.96,
            "eyeSquintLeft": 0.98,
            "eyeSquintRight": 0.98,
            "jawOpen": 0.54,
            "mouthUpperUpLeft": 0.26,
            "mouthUpperUpRight": 0.26,
            "mouthLowerDownLeft": 0.36,
            "mouthLowerDownRight": 0.36,
            "noseSneerLeft": 0.24,
            "noseSneerRight": 0.24,
            "mouthDimpleLeft": 0.28,
            "mouthDimpleRight": 0.28,
        },
    },
    "sneer": {
        "label": "Sneer",
        "core": True,
        "controls": {
            "noseSneerLeft": 1.0,
            "noseSneerRight": 1.0,
            "mouthUpperUpLeft": 1.0,
            "mouthUpperUpRight": 1.0,
            "cheekSquintLeft": 0.52,
            "cheekSquintRight": 0.52,
            "eyeSquintLeft": 0.56,
            "eyeSquintRight": 0.56,
            "browDownLeft": 0.94,
            "browDownRight": 0.94,
            "jawOpen": 0.05,
            "mouthFrownLeft": 0.30,
            "mouthFrownRight": 0.30,
            "mouthLowerDownLeft": 0.03,
            "mouthLowerDownRight": 0.03,
        },
    },
    "asymmetric_smirk": {
        "label": "Asymmetric Smirk",
        "core": True,
        "controls": {
            "mouthSmileLeft": 0.74,
            "cheekSquintLeft": 0.72,
            "eyeSquintLeft": 0.68,
            "mouthDimpleLeft": 0.38,
            "browOuterUpLeft": 0.36,
            "mouthClose": 0.58,
            "mouthPressLeft": 0.30,
            "mouthPressRight": 0.24,
            "mouthSmileRight": 0.04,
            "cheekSquintRight": 0.04,
            "eyeSquintRight": 0.06,
            "browDownRight": 0.16,
        },
    },
    "asymmetric_snarl": {
        "label": "Asymmetric Snarl",
        "core": False,
        "controls": {
            "noseSneerLeft": 1.0,
            "mouthUpperUpLeft": 1.0,
            "cheekSquintLeft": 0.58,
            "eyeSquintLeft": 0.56,
            "browDownLeft": 0.94,
            "browDownRight": 0.32,
            "jawOpen": 0.07,
            "mouthFrownLeft": 0.32,
            "mouthFrownRight": 0.10,
        },
    },
    "frown_chin": {
        "label": "Frown & Chin Compression",
        "core": False,
        "controls": {
            "mouthFrownLeft": 0.98,
            "mouthFrownRight": 0.98,
            "mouthShrugLower": 0.96,
            "mouthPressLeft": 0.20,
            "mouthPressRight": 0.20,
            "browInnerUp": 0.94,
            "browDownLeft": 0.40,
            "browDownRight": 0.40,
        },
    },
    "delighted_surprise": {
        "label": "Delighted Surprise",
        "core": False,
        "controls": {
            "browInnerUp": 0.94,
            "browOuterUpLeft": 0.94,
            "browOuterUpRight": 0.94,
            "jawOpen": 0.36,
            "mouthSmileLeft": 0.78,
            "mouthSmileRight": 0.78,
            "cheekSquintLeft": 0.50,
            "cheekSquintRight": 0.50,
            "mouthDimpleLeft": 0.22,
            "mouthDimpleRight": 0.22,
            "mouthUpperUpLeft": 0.22,
            "mouthUpperUpRight": 0.22,
        },
    },
}

EXPRESSION_VIEWS: tuple[str, ...] = ("frontal", "three_quarter", "profile")


# ---------------------------------------------------------------------------
# Host-side Animation Trajectory & Temporal Filter Computation
# ---------------------------------------------------------------------------

def _ease_in_out(t: float) -> float:
    t_c = max(0.0, min(1.0, float(t)))
    return 0.5 - 0.5 * math.cos(math.pi * t_c)


def _bell_pulse(frame: int, f_start: int, f_peak: int, f_end: int) -> float:
    if frame <= f_start or frame >= f_end:
        return 0.0
    if frame <= f_peak:
        return _ease_in_out((frame - f_start) / max(1, f_peak - f_start))
    return _ease_in_out((f_end - frame) / max(1, f_end - f_peak))


def _plateau_pulse(frame: int, f_in_start: int, f_in_end: int, f_out_start: int, f_out_end: int) -> float:
    if frame <= f_in_start or frame >= f_out_end:
        return 0.0
    if frame < f_in_end:
        return _ease_in_out((frame - f_in_start) / max(1, f_in_end - f_in_start))
    if frame <= f_out_start:
        return 1.0
    return _ease_in_out((f_out_end - frame) / max(1, f_out_end - f_out_start))


def build_expression_demo_timeline(
    arkit_controls: tuple[str, ...],
    num_frames: int = 240,
) -> dict[str, list[float]]:
    """Build a 240-frame (24 fps, 10 s) continuous ARKit expression timeline.

    Segments:
      1 (f   1.. 24): Neutral rest -> blink + gentle smile onset
      2 (f  25.. 72): Natural speech (jawOpen, funnel, pucker, press, lip shapes) + blink
      3 (f  73..120): Laughter & Duchenne smile (smile, cheekSquint, eyeSquint, jawOpen, sneer)
      4 (f 121..180): Rapid emotional transitions (surprise -> angry frown -> smirk/wink -> pucker/chin)
      5 (f 181..240): Smooth relaxation back to 0% neutral rest (held clean at end)
    """
    tracks: dict[str, list[float]] = {c: [] for c in arkit_controls}

    for f in range(1, num_frames + 1):
        vals = {c: 0.0 for c in arkit_controls}

        # Segment 1 (f 1..24): rest (1..6), blink (7..13), gentle smile onset (11..24)
        blink_1 = _bell_pulse(f, 7, 10, 14)
        vals["eyeBlinkLeft"] += blink_1
        vals["eyeBlinkRight"] += blink_1

        if 10 <= f <= 28:
            t_on = _ease_in_out((f - 10) / 14.0) if f < 24 else _ease_in_out((28 - f) / 4.0)
            vals["mouthSmileLeft"] += 0.45 * t_on
            vals["mouthSmileRight"] += 0.45 * t_on
            vals["cheekSquintLeft"] += 0.28 * t_on
            vals["cheekSquintRight"] += 0.28 * t_on
            vals["eyeSquintLeft"] += 0.25 * t_on
            vals["eyeSquintRight"] += 0.25 * t_on

        # Segment 2 (f 25..72): Natural speech syllables + mid-speech blink
        if 24 <= f <= 74:
            env = _plateau_pulse(f, 24, 30, 68, 74)
            u = (f - 25) / 24.0  # seconds in speech segment
            jaw = max(0.0, 0.34 + 0.24 * math.sin(2.0 * math.pi * 2.1 * u) + 0.12 * math.sin(2.0 * math.pi * 3.7 * u + 0.6))
            puck = max(0.0, 0.55 * math.sin(2.0 * math.pi * 1.45 * u - 0.8))
            funn = max(0.0, 0.48 * math.sin(2.0 * math.pi * 1.85 * u + 1.1))
            press = max(0.0, 0.65 * math.sin(2.0 * math.pi * 2.35 * u + 2.4))
            up_lip = max(0.0, 0.38 * math.sin(2.0 * math.pi * 1.6 * u + 0.2))
            low_dn = max(0.0, 0.36 * math.sin(2.0 * math.pi * 2.0 * u - 0.4))
            sm = max(0.0, 0.28 * math.sin(2.0 * math.pi * 1.1 * u + 0.3))

            vals["jawOpen"] += env * min(0.70, jaw)
            vals["mouthPucker"] += env * puck
            vals["mouthFunnel"] += env * funn
            vals["mouthPressLeft"] += env * press
            vals["mouthPressRight"] += env * press
            vals["mouthUpperUpLeft"] += env * up_lip
            vals["mouthUpperUpRight"] += env * up_lip
            vals["mouthLowerDownLeft"] += env * low_dn
            vals["mouthLowerDownRight"] += env * low_dn
            vals["mouthSmileLeft"] += env * sm
            vals["mouthSmileRight"] += env * sm
            vals["mouthShrugLower"] += env * 0.35 * press

        blink_2 = _bell_pulse(f, 45, 48, 52)
        vals["eyeBlinkLeft"] += blink_2
        vals["eyeBlinkRight"] += blink_2

        # Segment 3 (f 73..120): Laughter & big Duchenne smile
        if 72 <= f <= 122:
            env = _plateau_pulse(f, 72, 80, 114, 122)
            u = (f - 73) / 24.0
            laugh_pulse = 0.5 + 0.5 * math.sin(2.0 * math.pi * 3.1 * u)
            vals["mouthSmileLeft"] += env * (0.78 + 0.20 * laugh_pulse)
            vals["mouthSmileRight"] += env * (0.75 + 0.20 * laugh_pulse)
            vals["cheekSquintLeft"] += env * (0.68 + 0.22 * laugh_pulse)
            vals["cheekSquintRight"] += env * (0.66 + 0.22 * laugh_pulse)
            vals["eyeSquintLeft"] += env * (0.78 + 0.18 * laugh_pulse)
            vals["eyeSquintRight"] += env * (0.76 + 0.18 * laugh_pulse)
            vals["jawOpen"] += env * (0.22 + 0.38 * laugh_pulse)
            vals["mouthUpperUpLeft"] += env * 0.25 * laugh_pulse
            vals["mouthUpperUpRight"] += env * 0.25 * laugh_pulse
            vals["noseSneerLeft"] += env * (0.25 + 0.25 * laugh_pulse)
            vals["noseSneerRight"] += env * (0.25 + 0.25 * laugh_pulse)
            vals["mouthDimpleLeft"] += env * 0.35
            vals["mouthDimpleRight"] += env * 0.35

        # Segment 4 (f 121..180): Rapid emotional transitions
        # 4a: Surprise (f 121..137)
        surp = _plateau_pulse(f, 120, 125, 133, 138)
        if surp > 0.0:
            vals["browInnerUp"] += 1.0 * surp
            vals["browOuterUpLeft"] += 0.95 * surp
            vals["browOuterUpRight"] += 0.95 * surp
            vals["jawOpen"] += 0.42 * surp
            vals["mouthFunnel"] += 0.25 * surp

        # 4b: Sharp angry frown (f 136..153)
        frown = _plateau_pulse(f, 135, 140, 148, 154)
        if frown > 0.0:
            vals["browDownLeft"] += 1.0 * frown
            vals["browDownRight"] += 1.0 * frown
            vals["noseSneerLeft"] += 0.90 * frown
            vals["noseSneerRight"] += 0.90 * frown
            vals["eyeSquintLeft"] += 0.85 * frown
            vals["eyeSquintRight"] += 0.85 * frown
            vals["cheekSquintLeft"] += 0.65 * frown
            vals["cheekSquintRight"] += 0.65 * frown
            vals["mouthFrownLeft"] += 0.70 * frown
            vals["mouthFrownRight"] += 0.70 * frown

        # 4c: Asymmetrical smirk & wink (f 152..166)
        smirk = _plateau_pulse(f, 151, 156, 162, 167)
        if smirk > 0.0:
            vals["mouthSmileLeft"] += 0.92 * smirk
            vals["cheekSquintLeft"] += 0.72 * smirk
            vals["mouthDimpleLeft"] += 0.60 * smirk
            vals["browOuterUpLeft"] += 0.55 * smirk
            vals["eyeBlinkRight"] += 0.92 * smirk
            vals["eyeSquintRight"] += 0.75 * smirk
            vals["cheekSquintRight"] += 0.35 * smirk

        # 4d: Pucker + chin dimpling (f 165..184)
        puck_chin = _plateau_pulse(f, 164, 169, 178, 186)
        if puck_chin > 0.0:
            vals["mouthPucker"] += 1.0 * puck_chin
            vals["mouthFunnel"] += 0.35 * puck_chin
            vals["mouthShrugLower"] += 1.0 * puck_chin
            vals["mouthPressLeft"] += 0.85 * puck_chin
            vals["mouthPressRight"] += 0.85 * puck_chin
            vals["mouthClose"] += 0.50 * puck_chin

        # Segment 5 (f 181..240): Smooth relaxation + final gentle blink then strict 0% rest
        blink_3 = _bell_pulse(f, 198, 202, 206)
        vals["eyeBlinkLeft"] += blink_3
        vals["eyeBlinkRight"] += blink_3

        # Guarantee clean 0.0 at frame 1 and frames 220..240
        if f == 1 or f >= 220:
            for c in arkit_controls:
                vals[c] = 0.0

        for c in arkit_controls:
            tracks[c].append(float(max(0.0, min(1.0, vals[c]))))

    return tracks


def prepare_animation_payload(
    out_dir: Path,
    fps: float = 24.0,
    num_frames: int = 240,
) -> dict:
    """Evaluate raw_w/raw_s and filter via WrinkleTemporalFilter(0.045, 0.085)."""
    from engine.arkit_rig import ARKIT_CONTROLS
    from engine.face_wrinkles import (
        TAU_ATTACK_DEFAULT,
        TAU_RELEASE_DEFAULT,
        WRINKLE_CHANNELS,
        WrinkleTemporalFilter,
        build_driver_definitions,
        evaluate_driver_expressions,
    )

    drivers_json = out_dir / "drivers" / "wrinkle_drivers.json"
    if drivers_json.is_file():
        driver_defs = json.loads(drivers_json.read_text(encoding="utf-8"))
    else:
        driver_defs = build_driver_definitions()

    arkit_tracks = build_expression_demo_timeline(ARKIT_CONTROLS, num_frames=num_frames)

    raw_w_tracks: dict[str, np.ndarray] = {ch: np.zeros(num_frames, dtype=np.float64) for ch in WRINKLE_CHANNELS}
    raw_s_tracks: dict[str, np.ndarray] = {ch: np.zeros(num_frames, dtype=np.float64) for ch in WRINKLE_CHANNELS}

    for f_idx in range(num_frames):
        frame_arkit = {c: arkit_tracks[c][f_idx] for c in ARKIT_CONTROLS}
        eval_res = evaluate_driver_expressions(driver_defs, frame_arkit)
        for ch in WRINKLE_CHANNELS:
            raw_w_tracks[ch][f_idx] = eval_res[ch]["raw_w"]
            raw_s_tracks[ch][f_idx] = eval_res[ch]["raw_s"]

    tfilter = WrinkleTemporalFilter(TAU_ATTACK_DEFAULT, TAU_RELEASE_DEFAULT)
    filt_w_tracks = tfilter.bake_filtered_tracks(raw_w_tracks, fps=fps)
    filt_s_tracks = tfilter.bake_filtered_tracks(raw_s_tracks, fps=fps)

    return {
        "fps": float(fps),
        "num_frames": int(num_frames),
        "tau_attack": float(TAU_ATTACK_DEFAULT),
        "tau_release": float(TAU_RELEASE_DEFAULT),
        "arkit_tracks": arkit_tracks,
        "raw_w": {ch: raw_w_tracks[ch].tolist() for ch in WRINKLE_CHANNELS},
        "filt_w": {ch: filt_w_tracks[ch].tolist() for ch in WRINKLE_CHANNELS},
        "raw_s": {ch: raw_s_tracks[ch].tolist() for ch in WRINKLE_CHANNELS},
        "filt_s": {ch: filt_s_tracks[ch].tolist() for ch in WRINKLE_CHANNELS},
    }


# ---------------------------------------------------------------------------
# Blender Worker Helpers (executed inside Blender 4.3.2)
# ---------------------------------------------------------------------------

def _configure_cycles_optix(scene) -> str:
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


def _ensure_macro_cameras(scene) -> dict[str, object]:
    """Ensure Cam_Macro, Cam_Macro_Upper (forehead), and Cam_Macro_Lower (lips/chin) exist."""
    import bpy
    from mathutils import Vector

    cam_col = bpy.data.collections.get("Cameras") or scene.collection
    base_target = bpy.data.objects.get("FaceTarget")
    tgt_y = float(base_target.location.y) if base_target is not None else -0.07

    def _make_target_and_cam(cam_name: str, tgt_name: str, cam_loc: tuple[float, float, float], tgt_loc: tuple[float, float, float], lens: float = 105.0):
        existing = bpy.data.objects.get(cam_name)
        if existing is not None:
            return existing
        tgt = bpy.data.objects.get(tgt_name)
        if tgt is None:
            tgt = bpy.data.objects.new(tgt_name, None)
            tgt.location = Vector(tgt_loc)
            scene.collection.objects.link(tgt)
        cdata = bpy.data.cameras.new(name=cam_name)
        cdata.lens = lens
        cdata.sensor_width = 36.0
        cdata.clip_start = 0.01
        cdata.clip_end = 20.0
        cobj = bpy.data.objects.new(cam_name, cdata)
        cobj.location = Vector(cam_loc)
        direction = (tgt.location - cobj.location).normalized()
        cobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        con = cobj.constraints.new(type="TRACK_TO")
        con.target = tgt
        con.track_axis = "TRACK_NEGATIVE_Z"
        con.up_axis = "UP_Y"
        cam_col.objects.link(cobj)
        return cobj

    _make_target_and_cam(
        "Cam_Macro_Upper",
        "FaceTarget_Upper",
        cam_loc=(0.0, -0.42, 0.33),
        tgt_loc=(0.0, tgt_y, 0.33),
        lens=105.0,
    )
    _make_target_and_cam(
        "Cam_Macro_Lower",
        "FaceTarget_Lower",
        cam_loc=(0.0, -0.40, 0.21),
        tgt_loc=(0.0, tgt_y, 0.21),
        lens=105.0,
    )

    return {
        "frontal": bpy.data.objects["Cam_Frontal"],
        "profile": bpy.data.objects["Cam_Profile"],
        "three_quarter": bpy.data.objects["Cam_ThreeQuarter"],
        "macro": bpy.data.objects["Cam_Macro"],
        "macro_upper": bpy.data.objects["Cam_Macro_Upper"],
        "macro_lower": bpy.data.objects["Cam_Macro_Lower"],
    }


def _set_lighting_mode(lighting: str) -> None:
    import bpy

    studio_col = bpy.data.collections.get("StudioLight")
    grazing_col = bpy.data.collections.get("GrazingLight")
    if studio_col is None or grazing_col is None:
        raise RuntimeError("Expected StudioLight and GrazingLight collections in .blend")

    is_studio = lighting == "studio"
    studio_col.hide_viewport = not is_studio
    studio_col.hide_render = not is_studio
    grazing_col.hide_viewport = is_studio
    grazing_col.hide_render = is_studio


def _set_wrinkle_ablation_mode(head, mode: str) -> None:
    mat = head.data.materials[0]
    nt = mat.node_tree
    mat_enable = nt.nodes.get("WrinkleMaterialEnable")
    if mat_enable is None:
        raise RuntimeError("Missing WrinkleMaterialEnable node on portrait material")

    use_mat = 1.0 if mode in ("mat_only", "combined") else 0.0
    use_geom = mode in ("geom_only", "combined")

    mat_enable.outputs[0].default_value = use_mat

    if head.data.shape_keys is not None:
        for sk in head.data.shape_keys.key_blocks:
            if sk.name.startswith("WrinkleLow_"):
                sk.mute = not use_geom

    for mod in head.modifiers:
        if mod.type == "DISPLACE" and mod.name.startswith("WrinkleDisp_"):
            mod.show_render = use_geom
            mod.show_viewport = use_geom


def _set_arkit_pose(arm, controls_dict: dict[str, float], scale: float = 1.0) -> None:
    import bpy

    for key in list(arm.keys()):
        if key.startswith("arkit_"):
            arm[key] = 0.0
    for ctrl, weight in controls_dict.items():
        prop = f"arkit_{ctrl}"
        if prop not in arm:
            raise KeyError(f"Missing ARKit property {prop} on GNM v4")
        arm[prop] = float(max(0.0, min(1.0, float(weight) * float(scale))))
    arm.update_tag()
    bpy.context.evaluated_depsgraph_get().update()


def _render_matrix_worker(
    blend_path: Path,
    out_dir: Path,
    samples: int,
    res: int,
    do_sweep: bool,
    do_ablations: bool,
) -> dict:
    import bpy

    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    scene = bpy.context.scene
    head = bpy.data.objects["GNM Head"]
    arm = bpy.data.objects["GNM v4"]

    backend = _configure_cycles_optix(scene)
    cams = _ensure_macro_cameras(scene)
    scene.cycles.samples = int(samples)
    scene.render.resolution_x = int(res)
    scene.render.resolution_y = int(res)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.use_file_extension = True

    arm["temporal_enabled"] = 0
    _set_wrinkle_ablation_mode(head, "combined")
    _set_arkit_pose(arm, {}, 0.0)

    renders_root = out_dir / "renders"
    sweep_root = renders_root / "sweep"
    ablation_root = renders_root / "ablations"

    manifest: dict[str, object] = {
        "blend": str(blend_path),
        "backend": backend,
        "resolution": [int(res), int(res)],
        "samples": int(samples),
        "temporal_enabled": 0,
        "sweep": {},
        "ablations": {},
    }

    if do_sweep:
        rest_dir = sweep_root / "00_rest"
        rest_dir.mkdir(parents=True, exist_ok=True)
        rest_paths: dict[tuple[str, str], str] = {}

        # Render 0% rest once per camera+lighting (covers frontal, profile, three_quarter,
        # macro, macro_upper, macro_lower cleanly without redundant re-renders).
        rest_cam_keys = ("frontal", "profile", "three_quarter", "macro", "macro_upper", "macro_lower")
        _set_arkit_pose(arm, {}, 0.0)
        for light in LIGHTINGS:
            _set_lighting_mode(light)
            for ckey in rest_cam_keys:
                scene.camera = cams[ckey]
                out_png = rest_dir / f"{ckey}_{light}.png"
                scene.render.filepath = str(out_png)
                bpy.ops.render.render(write_still=True)
                rest_paths[(ckey, light)] = out_png.relative_to(out_dir).as_posix()

        sweep_manifest: dict[str, object] = {
            "rest_dir": "renders/sweep/00_rest",
            "rest_images": {f"{ck}_{lt}": p for (ck, lt), p in rest_paths.items()},
            "expressions": {},
        }

        for expr_name, expr_cfg in HERO_EXPRESSIONS.items():
            expr_dir = sweep_root / expr_name
            expr_dir.mkdir(parents=True, exist_ok=True)
            macro_cam_name = str(expr_cfg["macro_camera"])
            macro_ckey = {
                "Cam_Macro": "macro",
                "Cam_Macro_Upper": "macro_upper",
                "Cam_Macro_Lower": "macro_lower",
            }[macro_cam_name]

            expr_entries = []
            for pct in SWEEP_INTENSITIES:
                if pct == 0:
                    for view in SWEEP_VIEWS:
                        ckey = macro_ckey if view == "macro" else view
                        for light in LIGHTINGS:
                            expr_entries.append({
                                "intensity_pct": 0,
                                "view": view,
                                "camera": cams[ckey].name,
                                "lighting": light,
                                "path": rest_paths[(ckey, light)],
                                "shared_rest": True,
                            })
                    continue

                scale = pct / 100.0
                _set_arkit_pose(arm, expr_cfg["controls"], scale)
                for light in LIGHTINGS:
                    _set_lighting_mode(light)
                    for view in SWEEP_VIEWS:
                        ckey = macro_ckey if view == "macro" else view
                        scene.camera = cams[ckey]
                        out_png = expr_dir / f"{pct:03d}_{view}_{light}.png"
                        scene.render.filepath = str(out_png)
                        bpy.ops.render.render(write_still=True)
                        expr_entries.append({
                            "intensity_pct": int(pct),
                            "view": view,
                            "camera": cams[ckey].name,
                            "lighting": light,
                            "path": out_png.relative_to(out_dir).as_posix(),
                            "shared_rest": False,
                        })

            sweep_manifest["expressions"][expr_name] = {
                "regions": expr_cfg["regions"],
                "macro_camera": macro_cam_name,
                "renders": expr_entries,
            }

        manifest["sweep"] = sweep_manifest

    if do_ablations:
        ablation_manifest: dict[str, object] = {}
        for expr_name, expr_cfg in HERO_EXPRESSIONS.items():
            expr_dir = ablation_root / expr_name
            expr_dir.mkdir(parents=True, exist_ok=True)
            macro_cam_name = str(expr_cfg["macro_camera"])
            macro_ckey = {
                "Cam_Macro": "macro",
                "Cam_Macro_Upper": "macro_upper",
                "Cam_Macro_Lower": "macro_lower",
            }[macro_cam_name]

            _set_arkit_pose(arm, expr_cfg["controls"], 1.0)
            entries = []
            for mode in ABLATION_MODES:
                _set_wrinkle_ablation_mode(head, mode)
                bpy.context.evaluated_depsgraph_get().update()
                for light in LIGHTINGS:
                    _set_lighting_mode(light)
                    for view in ABLATION_VIEWS:
                        ckey = macro_ckey if view == "macro" else view
                        scene.camera = cams[ckey]
                        out_png = expr_dir / f"{mode}_{view}_{light}.png"
                        scene.render.filepath = str(out_png)
                        bpy.ops.render.render(write_still=True)
                        entries.append({
                            "mode": mode,
                            "view": view,
                            "camera": cams[ckey].name,
                            "lighting": light,
                            "path": out_png.relative_to(out_dir).as_posix(),
                        })

            ablation_manifest[expr_name] = entries

        _set_wrinkle_ablation_mode(head, "combined")
        manifest["ablations"] = ablation_manifest

    renders_root.mkdir(parents=True, exist_ok=True)
    manifest_path = renders_root / "validation_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def _render_animation_worker(
    blend_path: Path,
    out_dir: Path,
    anim_payload: dict,
    samples: int,
    res: int,
) -> dict:
    import bpy

    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    scene = bpy.context.scene
    head = bpy.data.objects["GNM Head"]
    arm = bpy.data.objects["GNM v4"]

    backend = _configure_cycles_optix(scene)
    cams = _ensure_macro_cameras(scene)
    _set_lighting_mode("studio")
    _set_wrinkle_ablation_mode(head, "combined")
    scene.camera = cams["three_quarter"]

    num_frames = int(anim_payload["num_frames"])
    fps = int(round(float(anim_payload["fps"])))
    scene.frame_start = 1
    scene.frame_end = num_frames
    scene.render.fps = fps
    scene.render.fps_base = 1.0

    # Configure temporal_enabled = 1 and bake ARKit + filt_w/filt_s F-curves
    arm["temporal_enabled"] = 1
    arm.keyframe_insert(data_path='["temporal_enabled"]', frame=1)

    arkit_tracks: dict[str, list[float]] = anim_payload["arkit_tracks"]
    filt_w_tracks: dict[str, list[float]] = anim_payload["filt_w"]
    filt_s_tracks: dict[str, list[float]] = anim_payload["filt_s"]

    for f in range(1, num_frames + 1):
        idx = f - 1
        for ctrl, series in arkit_tracks.items():
            prop = f"arkit_{ctrl}"
            arm[prop] = float(series[idx])
            arm.keyframe_insert(data_path=f'["{prop}"]', frame=f)

        for ch, series in filt_w_tracks.items():
            prop = f"filt_w_{ch}"
            arm[prop] = float(series[idx])
            arm.keyframe_insert(data_path=f'["{prop}"]', frame=f)

        for ch, series in filt_s_tracks.items():
            prop = f"filt_s_{ch}"
            arm[prop] = float(series[idx])
            arm.keyframe_insert(data_path=f'["{prop}"]', frame=f)

    # Use LINEAR keyframe interpolation on pre-filtered tracks to avoid cubic overshoot
    if arm.animation_data and arm.animation_data.action:
        for fc in arm.animation_data.action.fcurves:
            if fc.data_path.startswith('["filt_'):
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"

    # Evaluate Blender's live depsgraph per frame to record true evaluated telemetry
    channels = sorted(filt_w_tracks.keys())
    bl_raw_w: dict[str, list[float]] = {ch: [] for ch in channels}
    bl_filt_w: dict[str, list[float]] = {ch: [] for ch in channels}
    bl_w: dict[str, list[float]] = {ch: [] for ch in channels}
    bl_raw_s: dict[str, list[float]] = {ch: [] for ch in channels}
    bl_filt_s: dict[str, list[float]] = {ch: [] for ch in channels}

    anim_dir = out_dir / "animation"
    frames_dir = anim_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    scene.cycles.samples = int(samples)
    scene.render.resolution_x = int(res)
    scene.render.resolution_y = int(res)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.use_file_extension = True

    frame_files: list[Path] = []
    for f in range(1, num_frames + 1):
        scene.frame_set(f)
        bpy.context.evaluated_depsgraph_get().update()
        for ch in channels:
            bl_raw_w[ch].append(float(arm[f"raw_w_{ch}"]))
            bl_filt_w[ch].append(float(arm[f"filt_w_{ch}"]))
            bl_w[ch].append(float(arm[f"w_{ch}"]))
            bl_raw_s[ch].append(float(arm[f"raw_s_{ch}"]))
            bl_filt_s[ch].append(float(arm[f"filt_s_{ch}"]))

        out_png = frames_dir / f"frame_{f:04d}.png"
        scene.render.filepath = str(out_png)
        bpy.ops.render.render(write_still=True)
        frame_files.append(out_png)

    # Encode MP4 via Blender VSE (MPEG4 / H264)
    mp4_path = anim_dir / "expression_demo.mp4"
    vse_scene = bpy.data.scenes.new("WrinkleVSEEncode")
    bpy.context.window.scene = vse_scene
    vse_scene.frame_start = 1
    vse_scene.frame_end = len(frame_files)
    vse_scene.render.fps = fps
    vse_scene.render.fps_base = 1.0
    vse_scene.render.resolution_x = int(res)
    vse_scene.render.resolution_y = int(res)
    vse_scene.render.resolution_percentage = 100
    vse_scene.render.image_settings.file_format = "FFMPEG"
    vse_scene.render.ffmpeg.format = "MPEG4"
    vse_scene.render.ffmpeg.codec = "H264"
    vse_scene.render.ffmpeg.constant_rate_factor = "HIGH"
    vse_scene.render.ffmpeg.ffmpeg_preset = "GOOD"
    vse_scene.render.use_file_extension = False
    vse_scene.render.filepath = str(mp4_path)

    se = vse_scene.sequence_editor_create()
    seq = se.sequences.new_image(
        name="ExpressionDemoFrames",
        filepath=str(frame_files[0]),
        channel=1,
        frame_start=1,
    )
    for fp in frame_files[1:]:
        seq.elements.append(fp.name)

    bpy.ops.render.render(animation=True)
    if not mp4_path.is_file():
        raise RuntimeError(f"Expected MP4 not generated at {mp4_path}")

    telemetry = {
        "fps": fps,
        "num_frames": num_frames,
        "resolution": [int(res), int(res)],
        "samples": int(samples),
        "backend": backend,
        "tau_attack": float(anim_payload["tau_attack"]),
        "tau_release": float(anim_payload["tau_release"]),
        "mp4_path": mp4_path.relative_to(out_dir).as_posix(),
        "frames_dir": frames_dir.relative_to(out_dir).as_posix(),
        "arkit_controls": arkit_tracks,
        "channels": {
            ch: {
                "raw_w": bl_raw_w[ch],
                "filt_w": bl_filt_w[ch],
                "w": bl_w[ch],
                "raw_s": bl_raw_s[ch],
                "filt_s": bl_filt_s[ch],
                "max_raw_w": max(bl_raw_w[ch]),
                "max_filt_w": max(bl_filt_w[ch]),
                "start_w": bl_w[ch][0],
                "end_w": bl_w[ch][-1],
            }
            for ch in channels
        },
    }
    telemetry_path = anim_dir / "temporal_telemetry.json"
    telemetry_path.write_text(json.dumps(telemetry, indent=2), encoding="utf-8")
    return {
        "mp4_path": str(mp4_path),
        "telemetry_path": str(telemetry_path),
        "frame_count": len(frame_files),
        "backend": backend,
    }


def _render_expressions_worker(
    blend_path: Path,
    out_dir: Path,
    samples: int,
    res: int,
    include_grazing: bool = False,
) -> dict:
    """Render all anatomical validation expressions across frontal, three-quarter, and profile views."""
    import bpy

    bpy.ops.wm.open_mainfile(filepath=str(blend_path))
    scene = bpy.context.scene
    head = bpy.data.objects["GNM Head"]
    arm = bpy.data.objects["GNM v4"]

    backend = _configure_cycles_optix(scene)
    cams = _ensure_macro_cameras(scene)
    scene.cycles.samples = int(samples)
    scene.render.resolution_x = int(res)
    scene.render.resolution_y = int(res)
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.use_file_extension = True

    arm["temporal_enabled"] = 0
    _set_wrinkle_ablation_mode(head, "combined")

    expr_root = out_dir / "renders" / "expressions"
    expr_root.mkdir(parents=True, exist_ok=True)
    lights = ("studio", "grazing") if include_grazing else ("studio",)

    manifest: dict[str, object] = {
        "blend": str(blend_path),
        "backend": backend,
        "resolution": [int(res), int(res)],
        "samples": int(samples),
        "views": list(EXPRESSION_VIEWS),
        "lightings": list(lights),
        "core_expressions": list(CORE_VALIDATION_EXPRESSIONS),
        "expressions": {},
    }

    for expr_name, cfg in EXPRESSION_GALLERY.items():
        controls = dict(cfg["controls"])
        _set_arkit_pose(arm, controls, 1.0)
        expr_dir = expr_root / expr_name
        expr_dir.mkdir(parents=True, exist_ok=True)

        psd_eval = {
            k: round(float(arm[k]), 5)
            for k in sorted(arm.keys())
            if k.startswith("psd_")
        }
        wrinkle_eval = {
            k: round(float(arm[k]), 5)
            for k in sorted(arm.keys())
            if k.startswith("w_")
        }

        renders: dict[str, str] = {}
        for light in lights:
            _set_lighting_mode(light)
            for view in EXPRESSION_VIEWS:
                scene.camera = cams[view]
                suffix = f"{view}.png" if light == "studio" else f"{view}_{light}.png"
                out_png = expr_dir / suffix
                scene.render.filepath = str(out_png)
                bpy.ops.render.render(write_still=True)
                key = view if light == "studio" else f"{view}_{light}"
                renders[key] = out_png.relative_to(out_dir).as_posix()

        manifest["expressions"][expr_name] = {
            "label": str(cfg["label"]),
            "core": bool(cfg["core"]),
            "controls": controls,
            "psd_weights": psd_eval,
            "wrinkle_weights": wrinkle_eval,
            "renders": renders,
        }

    manifest_path = expr_root / "expressions_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def build_expression_contact_sheets(out_dir: Path, expr_manifest: dict) -> list[str]:
    """Assemble labeled multi-view contact sheets (Frontal | Three-Quarter | Profile)."""
    from PIL import Image, ImageDraw

    expr_root = out_dir / "renders" / "expressions"
    sheets_written: list[str] = []

    def _make_sheet(expr_names: list[str], filename: str, tile_sz: int = 512) -> None:
        if not expr_names:
            return
        header_h = 44
        label_w = 240
        cols = len(EXPRESSION_VIEWS)
        rows = len(expr_names)
        canvas = Image.new("RGB", (label_w + cols * tile_sz, header_h + rows * tile_sz), (24, 24, 28))
        draw = ImageDraw.Draw(canvas)

        for ci, vname in enumerate(EXPRESSION_VIEWS):
            draw.text((label_w + ci * tile_sz + 16, 12), vname.replace("_", " ").upper(), fill=(235, 235, 240))

        for ri, ename in enumerate(expr_names):
            entry = expr_manifest["expressions"][ename]
            y0 = header_h + ri * tile_sz
            draw.text((16, y0 + 20), entry["label"], fill=(240, 240, 245))
            # Show top active PSD weights underneath label for immediate mechanical inspection
            top_psds = sorted(
                ((k.replace("psd_PSD_", ""), v) for k, v in entry.get("psd_weights", {}).items() if v > 0.05),
                key=lambda kv: -kv[1],
            )[:4]
            for pi, (pname, pval) in enumerate(top_psds):
                draw.text((16, y0 + 48 + pi * 18), f"{pname}: {pval:.2f}", fill=(175, 210, 245))
            for ci, vname in enumerate(EXPRESSION_VIEWS):
                img_path = out_dir / entry["renders"][vname]
                if img_path.is_file():
                    with Image.open(img_path) as im:
                        tile = im.convert("RGB").resize((tile_sz, tile_sz), Image.Resampling.LANCZOS)
                        canvas.paste(tile, (label_w + ci * tile_sz, y0))

        sheet_path = expr_root / filename
        canvas.save(sheet_path)
        sheets_written.append(sheet_path.relative_to(out_dir).as_posix())

    core_names = [n for n in CORE_VALIDATION_EXPRESSIONS if n in expr_manifest["expressions"]]
    ext_names = [n for n in expr_manifest["expressions"] if n not in core_names]
    _make_sheet(core_names, "contact_sheet_core_3views.png", tile_sz=512)
    _make_sheet(ext_names, "contact_sheet_extended_3views.png", tile_sz=512)
    return sheets_written


def _blender_worker_main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description="Blender worker for wrinkle validation renders.")
    parser.add_argument("--blend", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--res", type=int, default=1024)
    parser.add_argument("--anim-samples", type=int, default=32)
    parser.add_argument("--anim-res", type=int, default=768)
    parser.add_argument(
        "--mode",
        choices=("all", "matrix", "sweep", "ablations", "expressions", "animation"),
        default="all",
    )
    parser.add_argument("--include-grazing", action="store_true")
    parser.add_argument("--anim-payload", type=Path, default=None)
    parser.add_argument("--report-json", type=Path, default=None)
    args = parser.parse_args(argv)

    blend_path = args.blend.resolve()
    out_dir = args.out_dir.resolve()

    summary: dict[str, object] = {"blend": str(blend_path), "out_dir": str(out_dir), "mode": args.mode}
    do_sweep = args.mode in ("all", "matrix", "sweep")
    do_ablations = args.mode in ("all", "matrix", "ablations")
    do_expressions = args.mode in ("all", "expressions")
    do_anim = args.mode in ("all", "animation")

    if do_sweep or do_ablations:
        summary["matrix"] = _render_matrix_worker(
            blend_path=blend_path,
            out_dir=out_dir,
            samples=args.samples,
            res=args.res,
            do_sweep=do_sweep,
            do_ablations=do_ablations,
        )

    if do_expressions:
        summary["expressions"] = _render_expressions_worker(
            blend_path=blend_path,
            out_dir=out_dir,
            samples=args.samples,
            res=args.res,
            include_grazing=bool(args.include_grazing),
        )

    if do_anim:
        if args.anim_payload is None or not args.anim_payload.is_file():
            raise RuntimeError("Missing --anim-payload JSON for animation mode")
        anim_payload = json.loads(args.anim_payload.read_text(encoding="utf-8"))
        summary["animation"] = _render_animation_worker(
            blend_path=blend_path,
            out_dir=out_dir,
            anim_payload=anim_payload,
            samples=args.anim_samples,
            res=args.anim_res,
        )

    if args.report_json is not None:
        args.report_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")


# ---------------------------------------------------------------------------
# Host CLI Entrypoint
# ---------------------------------------------------------------------------

def run_validation(
    blend: Path | str = DEFAULT_BLEND,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    *,
    samples: int = 48,
    res: int = 1024,
    anim_samples: int = 32,
    anim_res: int = 768,
    mode: str = "all",
    include_grazing: bool = False,
    blender_bin: Path | str | None = None,
) -> dict:
    """Invoke headless Blender >= 4.3.2 to render the comparison matrix, expressions, and/or animation."""
    from engine.rig import find_blender_bin

    blend_path = Path(blend)
    if not blend_path.is_absolute():
        blend_path = (ROOT / blend_path).resolve()
    if not blend_path.is_file():
        raise FileNotFoundError(f"Blend file not found: {blend_path}")

    out_path = Path(out_dir)
    if not out_path.is_absolute():
        out_path = (ROOT / out_path).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    blender = find_blender_bin(blender_bin)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        report_json = tmp / "validation_report.json"
        cmd = [
            str(blender),
            "-b",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(Path(__file__).resolve()),
            "--",
            "--blend",
            str(blend_path),
            "--out-dir",
            str(out_path),
            "--samples",
            str(int(samples)),
            "--res",
            str(int(res)),
            "--anim-samples",
            str(int(anim_samples)),
            "--anim-res",
            str(int(anim_res)),
            "--mode",
            str(mode),
            "--report-json",
            str(report_json),
        ]
        if include_grazing:
            cmd.append("--include-grazing")
        if mode in ("all", "animation"):
            anim_payload = prepare_animation_payload(out_path, fps=24.0, num_frames=240)
            payload_json = tmp / "anim_payload.json"
            payload_json.write_text(json.dumps(anim_payload), encoding="utf-8")
            cmd.extend(["--anim-payload", str(payload_json)])

        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Validation rendering failed (rc={proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        report = json.loads(report_json.read_text(encoding="utf-8"))
        if "expressions" in report:
            report["contact_sheets"] = build_expression_contact_sheets(out_path, report["expressions"])
        return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render wrinkle comparison matrix, expression gallery, and animated demo in Blender 4.3.2."
    )
    parser.add_argument("--blend", type=Path, default=DEFAULT_BLEND)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--samples", type=int, default=48)
    parser.add_argument("--res", type=int, default=1024)
    parser.add_argument("--anim-samples", type=int, default=32)
    parser.add_argument("--anim-res", type=int, default=768)
    parser.add_argument(
        "--mode",
        choices=("all", "matrix", "sweep", "ablations", "expressions", "animation"),
        default="all",
    )
    parser.add_argument("--include-grazing", action="store_true")
    parser.add_argument("--blender-bin", type=Path, default=None)
    args = parser.parse_args(argv)

    report = run_validation(
        blend=args.blend,
        out_dir=args.out_dir,
        samples=args.samples,
        res=args.res,
        anim_samples=args.anim_samples,
        anim_res=args.anim_res,
        mode=args.mode,
        include_grazing=args.include_grazing,
        blender_bin=args.blender_bin,
    )
    print(json.dumps({
        "blend": report["blend"],
        "out_dir": report["out_dir"],
        "mode": report["mode"],
        "has_matrix": "matrix" in report,
        "has_expressions": "expressions" in report,
        "contact_sheets": report.get("contact_sheets", []),
        "has_animation": "animation" in report,
    }, indent=2))
    return 0


if __name__ == "__main__":
    if "bpy" in sys.modules and "--" in sys.argv:
        _blender_worker_main(sys.argv[sys.argv.index("--") + 1:])
    else:
        raise SystemExit(main())
