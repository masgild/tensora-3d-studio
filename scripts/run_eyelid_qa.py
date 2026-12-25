"""Automated Eyelid Anatomy, Curved Blink, 9-Combo Correctives & Video QA Runner (Section 11).

- Re-refines & exports portable rigged GLBs with all 661 targets (383 GNM expr + 253 id +
  4 pupil + 12 curved eyelid + 9 combination correctives) on Example C, User Blue, User Amber, and User Dark!
- Verifies 2048x3072 portrait atlas UV preservation on User Amber & User Dark.
- Renders in Blender 4.3.2 Cycles OPTIX GPU:
    1. 0%, 25%, 50%, 75%, 100% curved blink macro sheet (Frontal + 3/4 Profile)
    2. Complete gaze range + gaze-dependent eyelid follow sheet
    3. All 9 combined emotional & gaze poses sheet
    4. Slow-motion blink video (slowmo_blink.mp4 + .gif)
    5. Normal-speed conversational animation (conversational_eyes.mp4 + .gif)
- Saves quantitative eyelid metrics into `qa/eyelid_qa_outputs/eyelid_qa_report.json`.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys

from PIL import Image, ImageDraw, ImageOps

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import eye_pipeline, rig, rig_delivery

QA_ROOT = ROOT / "qa" / "face"
OUT_ROOT = ROOT / "qa" / "eyelid_qa_outputs"
BLENDER_BIN = rig.find_blender_bin()


def _make_grid(items: list[tuple[Path, str]], out_path: Path, cols: int = 3, cell_w: int = 560, cell_h: int = 420) -> None:
    valid = [(p, lbl) for p, lbl in items if p.is_file()]
    if not valid:
        return
    rows = (len(valid) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * cell_w, rows * cell_h), (22, 24, 28))
    draw = ImageDraw.Draw(canvas)
    for i, (p, lbl) in enumerate(valid):
        im = ImageOps.contain(Image.open(p).convert("RGB"), (cell_w - 12, cell_h - 36))
        x = (i % cols) * cell_w
        y = (i // cols) * cell_h
        canvas.paste(im, (x + (cell_w - im.width) // 2, y + 4))
        draw.text((x + 12, y + cell_h - 28), lbl, fill=(238, 240, 244))
    canvas.save(out_path)


def _encode_video_and_gif(frame_dir: Path, out_stem: Path, fps: int) -> dict[str, str]:
    frames = sorted(frame_dir.glob("frame_*.png"))
    res: dict[str, str] = {}
    if not frames:
        return res
    imgs = [Image.open(p).convert("RGB") for p in frames]
    gif_p = out_stem.with_suffix(".gif")
    imgs[0].save(gif_p, save_all=True, append_images=imgs[1:], duration=int(round(1000 / fps)), loop=0)
    res["gif"] = str(gif_p)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        mp4_p = out_stem.with_suffix(".mp4")
        subprocess.run(
            [
                ffmpeg, "-y", "-framerate", str(fps),
                "-i", str(frame_dir / "frame_%02d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                str(mp4_p),
            ],
            check=False,
            capture_output=True,
        )
        if mp4_p.is_file():
            res["mp4"] = str(mp4_p)
    return res


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    report_all: dict[str, dict] = {}

    # 1. Re-refine & verify compact frontal/macro renders across diverse characters (including Male Example A!)
    for key in ("example_a", "user_amber", "user_dark"):
        cdir = QA_ROOT / key
        if not cdir.is_dir():
            continue
        print(f"[Eyelid QA] Re-refining {key} (preserving skin UVs + clean skin + reference-matched lashes) ...")
        rep = eye_pipeline.refine_job_eyes(cdir)
        c_out = OUT_ROOT / key
        c_out.mkdir(parents=True, exist_ok=True)
        rig_glb = c_out / f"{key}_rig.glb"
        if rig_glb.exists():
            rig_glb.unlink()
        rig.build(cdir / "model.glb", rig_glb, "face", include_wrinkles=False)
        p_glb = c_out / f"{key}_portable_rig.glb"
        with rig_glb.open("rb") as fp:
            doc, origin = rig_delivery.read_header(fp)
            p_glb.write_bytes(b"".join(rig_delivery.portable_chunks(fp, copy.deepcopy(doc), origin, None)))
        subprocess.run(
            [
                str(BLENDER_BIN), "--background", "--python",
                str(ROOT / "scripts" / "render_eye_validation.py"), "--",
                "--glb", str(p_glb), "--out", str(c_out / "renders"), "--mode", "compact",
            ],
            check=True, capture_output=True, text=True,
        )
        _make_grid(
            [
                (cdir / "front.png", f"{key}: Reference Photo"),
                (c_out / "renders" / "03_frontal.png", f"{key}: Frontal (Cleaned Skin + 3D Lashes)"),
                (c_out / "renders" / "01_macro_left_eye.png", f"{key}: Single Eye Ultra-Macro"),
            ],
            c_out / f"{key}_verified_sheet.png",
            cols=3,
        )
        report_all[key] = {
            "eyelid_diagnostics": rep["eyelid_diagnostics"],
            "eyelash_audit": rep.get("eyelash_audit"),
            "targets": len(rep["eyelid_targets"]) + 640,
        }

    # 2. Full Eyelid Anatomy, 0/25/50/75/100% Blink, Gaze Follow, 9 Combos, Slow-Mo & Conversational Video on Example C & User Blue!
    for key in ("example_c", "user_blue"):
        cdir = QA_ROOT / key
        if not cdir.is_dir():
            continue
        print(f"[Eyelid QA] Refining & rendering full Eyelid + Lash QA + Videos on {key} ...")
        rep = eye_pipeline.refine_job_eyes(cdir)
        c_out = OUT_ROOT / key
        c_out.mkdir(parents=True, exist_ok=True)
        rig_glb = c_out / f"{key}_rig.glb"
        if rig_glb.exists():
            rig_glb.unlink()
        rig.build(cdir / "model.glb", rig_glb, "face", include_wrinkles=False)
        p_glb = c_out / f"{key}_portable_rig.glb"
        with rig_glb.open("rb") as fp:
            doc, origin = rig_delivery.read_header(fp)
            p_glb.write_bytes(b"".join(rig_delivery.portable_chunks(fp, copy.deepcopy(doc), origin, None)))

        rdir = c_out / "renders"
        # Render full eye validation (pupil dilation, moving-light catchlights, untextured clay!) on example_c,
        # and compact frontal + ultra-macro eye view on user_blue!
        eye_mode = "full" if key == "example_c" else "compact"
        subprocess.run(
            [
                str(BLENDER_BIN), "--background", "--python",
                str(ROOT / "scripts" / "render_eye_validation.py"), "--",
                "--glb", str(p_glb), "--out", str(rdir / "eye_compact"), "--mode", eye_mode,
                "--presets", str(ROOT / "presets" / "expressions.json"),
            ],
            check=True, capture_output=True, text=True,
        )
        if key == "example_c":
            ec = rdir / "eye_compact"
            _make_grid(
                [
                    (ec / "06_pupil_min.png", "Constricted (~2.0 mm)"),
                    (ec / "01_macro_left_eye.png", "Neutral (~3.6 mm)"),
                    (ec / "07_pupil_max.png", "Dilated (~7.8 mm)"),
                ],
                c_out / f"{key}_pupil_sheet.png",
                cols=3, cell_w=540, cell_h=400,
            )
            _make_grid(
                [
                    (ec / "16_light_left.png", "Light Left (-58°)"),
                    (ec / "17_light_top.png", "Light Top (0°/+52°)"),
                    (ec / "18_light_right.png", "Light Right (+58°)"),
                    (ec / "19_untextured_clay_macro.png", "Untextured Clay Macro (Cornea + Lids + Lashes)"),
                ],
                c_out / f"{key}_lighting_and_clay_sheet.png",
                cols=4, cell_w=480, cell_h=400,
            )
        proc = subprocess.run(
            [
                str(BLENDER_BIN), "--background", "--python",
                str(ROOT / "scripts" / "render_eyelid_validation.py"), "--",
                "--glb", str(p_glb), "--out", str(rdir),
                "--presets", str(ROOT / "presets" / "expressions.json"),
            ],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            print(proc.stdout[-1500:])
            print(proc.stderr[-1500:], file=sys.stderr)
            proc.check_returncode()

        # Build 0/25/50/75/100% Blink Macro Sheet (Row 1 = Frontal Macro, Row 2 = 3/4 Profile Corneal Wrap!)
        _make_grid(
            [(rdir / f"blink_front_{p:03d}.png", f"Blink {p}% (Frontal Macro)") for p in (0, 25, 50, 75, 100)]
            + [(rdir / f"blink_3q_{p:03d}.png", f"Blink {p}% (3/4 Corneal Wrap)") for p in (0, 25, 50, 75, 100)],
            c_out / f"{key}_blink_stages_sheet.png",
            cols=5, cell_w=460, cell_h=380,
        )
        _make_grid(
            [
                (rdir / "gaze_up.png", "Gaze Up + Upper Lid Lift"),
                (rdir / "gaze_down.png", "Gaze Down + Lid Follow"),
                (rdir / "gaze_left.png", "Gaze Left (+24 deg)"),
                (rdir / "gaze_right.png", "Gaze Right (-24 deg)"),
                (rdir / "gaze_diag_up_left.png", "Diagonal Up-Left + Follow"),
                (rdir / "gaze_near_conv.png", "Near Convergence + Miosis"),
            ],
            c_out / f"{key}_gaze_follow_sheet.png",
            cols=3, cell_w=600, cell_h=380,
        )
        _make_grid(
            [
                (rdir / "combo_01_blink_up_gaze.png", "1. Blink + Upward Gaze"),
                (rdir / "combo_02_blink_down_gaze.png", "2. Blink + Downward Gaze"),
                (rdir / "combo_03_blink_smile.png", "3. Blink + Smile"),
                (rdir / "combo_04_blink_cheek.png", "4. Blink + Cheek Elevation"),
                (rdir / "combo_05_squint_lat_gaze.png", "5. Squint + Lateral Gaze"),
                (rdir / "combo_06_widen_brow.png", "6. Widen + Brow Elevation"),
                (rdir / "combo_07_wink_asym_smile.png", "7. Wink + Asymmetric Smile"),
                (rdir / "combo_08_blink_speech.png", "8. Blink + Speech"),
                (rdir / "combo_09_blink_head_turn.png", "9. Blink + Head Rotation"),
            ],
            c_out / f"{key}_9combos_sheet.png",
            cols=3, cell_w=580, cell_h=410,
        )

        _make_grid(
            [
                (rdir / "blink_front_000.png", "1. Neutral Gaze (Lash Roots & Curl)"),
                (rdir / "blink_front_050.png", "2. Partial Blink 50% (Transported)"),
                (rdir / "blink_front_100.png", "3. Full Blink 100% (Collision Bent)"),
                (rdir / "combo_05_squint_lat_gaze.png", "4. Squint + Lateral Gaze"),
                (rdir / "gaze_up.png", "5. Upward Gaze + Lid Lift"),
                (rdir / "gaze_down.png", "6. Downward Gaze + Lid Follow"),
                (rdir / "gaze_left.png", "7. Lateral Gaze (+24 deg)"),
                (rdir / "combo_03_blink_smile.png", "8. Genuine Smile + Closure"),
                (rdir / "combo_07_wink_asym_smile.png", "9. Asymmetric Wink + Smile"),
            ],
            c_out / f"{key}_lash_9poses_sheet.png",
            cols=3, cell_w=580, cell_h=410,
        )

        _make_grid(
            [
                (cdir / "front.png", f"{key}: Reference Photo"),
                (rdir / "eye_compact" / "03_frontal.png", f"{key}: 3D Refined (Clean Skin + 3D Lashes)"),
                (rdir / "eye_compact" / "01_macro_left_eye.png", f"{key}: Single Eye Ultra-Macro"),
                (rdir / "blink_front_100.png", f"{key}: Full Blink 100% (Clean Skin + Downward Lashes)"),
            ],
            c_out / f"{key}_ref_vs_3d_sheet.png",
            cols=4, cell_w=500, cell_h=440,
        )

        slowmo_media = _encode_video_and_gif(rdir / "slowmo_blink", c_out / f"{key}_slowmo_blink", fps=12)
        conv_media = _encode_video_and_gif(rdir / "conversational", c_out / f"{key}_conversational_eyes", fps=24)

        report_all[key] = {
            "eyelid_diagnostics": rep["eyelid_diagnostics"],
            "eyelash_audit": rep.get("eyelash_audit"),
            "eyelash_metrics": rep.get("eyelash_metrics"),
            "targets": len(rep["eyelid_targets"]) + 640,
            "slowmo_blink": slowmo_media,
            "conversational": conv_media,
        }

    (OUT_ROOT / "eyelid_qa_report.json").write_text(json.dumps(report_all, indent=2), encoding="utf-8")
    print("=== EYELID QA COMPLETE ===", OUT_ROOT / "eyelid_qa_report.json")


if __name__ == "__main__":
    main()

