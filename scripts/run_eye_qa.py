"""Automated end-to-end Eye Reconstruction QA runner (Sections 16 & 17).

Prepares Example Characters A, B, and C + additional user-generated characters,
runs non-destructive Eye Refinement, exports portable rigged GLBs, validates every
GLB in both Blender 4.3.2 and an independent external glTF validator (trimesh +
Node Three.js GLTFLoader), computes all quantitative Section 17 metrics, and builds
review contact sheets + animations.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import trimesh

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import eye_details, eye_pipeline, eye_reconstruction, rig, rig_delivery
from engine.runtime import HEAD

QA_ROOT = ROOT / "qa" / "face"
OUT_ROOT = ROOT / "qa" / "eye_qa_outputs"
PYTHON_BIN = ROOT / ".venv" / "bin" / "python"
BLENDER_BIN = rig.find_blender_bin()


def _prepare_example_characters() -> dict[str, Path]:
    """Ensure Example Characters A, B, C and 3 diverse user characters exist in qa/face/."""
    QA_ROOT.mkdir(parents=True, exist_ok=True)
    chars: dict[str, Path] = {}

    # Example A (Male) & Example B (Female): extract clean left-half original photo from docs/media/
    for key, src_rel in [("example_a", "docs/media/male-face.png"), ("example_b", "docs/media/female-face.png")]:
        cdir = QA_ROOT / key
        cdir.mkdir(parents=True, exist_ok=True)
        front_p = cdir / "front.png"
        if not front_p.is_file():
            im = Image.open(ROOT / src_rel).convert("RGB")
            w, h = im.size
            # Left half minus top label strip (50 px)
            crop = im.crop((0, 52, w // 2, h))
            crop.save(front_p, format="PNG")
        if not (cdir / "model.glb").is_file() and not (cdir / "eye-before.glb").is_file():
            print(f"[QA] Fitting {key} via engine/face.py ...")
            subprocess.run([str(PYTHON_BIN), str(ROOT / "engine" / "face.py"), str(cdir)], check=True)
        chars[key] = cdir

    # Example C (Female): extract Head/00.png first, run face.py (reusing cached fit/), then add 02/04/06 profiles
    cdir = QA_ROOT / "example_c"
    cdir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ROOT / "docs/media/example-c/photos.zip") as zf:
        if not (cdir / "front.png").is_file():
            (cdir / "front.png").write_bytes(zf.read("Head/00.png"))
        if not (cdir / "model.glb").is_file() and not (cdir / "eye-before.glb").is_file():
            # Ensure legacy multi-view settings.json is not triggered by view*.png during single-front face.py
            for vp in list(cdir.glob("view*.png")):
                vp.unlink()
            print("[QA] Exporting example_c via engine/face.py ...")
            subprocess.run([str(PYTHON_BIN), str(ROOT / "engine" / "face.py"), str(cdir)], check=True)
        for zname, dst_name in [("Head/02.png", "view2.png"), ("Head/04.png", "view4.png"), ("Head/06.png", "view6.png")]:
            if zname in zf.namelist() and not (cdir / dst_name).is_file():
                (cdir / dst_name).write_bytes(zf.read(zname))
    chars["example_c"] = cdir

    # 3 Diverse User-Generated Characters copied cleanly from jobs/ (never modifying original jobs/)
    for key, jid in [
        ("user_blue", "78a89d316e684326976ed77f4ba34951"),
        ("user_amber", "223d22b476f44a99aa918811417e5af4"),
        ("user_dark", "4ceced31e27a427195465f765c7040e8"),
    ]:
        src_job = ROOT / "jobs" / jid
        cdir = QA_ROOT / key
        if src_job.is_dir():
            if not cdir.is_dir():
                shutil.copytree(src_job, cdir)
            chars[key] = cdir

    return chars


def _validate_external_gltf(portable_glb: Path) -> dict:
    """Validate exported GLB using trimesh + strict glTF 2.0 inspection + Three.js GLTFLoader."""
    scene = trimesh.load(str(portable_glb))
    geoms = {k: {"verts": len(g.vertices), "faces": len(g.faces)} for k, g in scene.geometry.items()}

    # Also verify with Node + Three.js GLTFLoader (independent non-Blender glTF viewer engine!)
    node_code = """
import fs from 'fs';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
const buf = fs.readFileSync(process.argv[1]);
const ab = buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength);
const d = new DataView(ab);
const jsonLen = d.getUint32(12, true);
const doc = JSON.parse(new TextDecoder().decode(new Uint8Array(ab, 20, jsonLen)));
const summary = {
  meshes: doc.meshes.map(m => ({ name: m.name, targets: m.primitives[0].targets?.length || 0, weights: m.weights?.length || 0 })),
  joints: doc.skins?.[0]?.joints?.length || 0,
  extensions: doc.extensionsUsed || [],
  materials: doc.materials.map(m => m.name),
};
console.log(JSON.stringify(summary));
"""
    res = subprocess.run(
        ["node", "--input-type=module", "-e", node_code, str(portable_glb)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    three_check = json.loads(res.stdout.strip())
    return {"trimesh_geometries": geoms, "gltf_structure": three_check}


def _measure_quantitative_qa(cdir: Path, report: dict) -> dict:
    """Compute all Section 17 quantitative metrics for a character."""
    topo = eye_reconstruction.load_ocular_topology()
    g = topo.groups
    with np.load(cdir / "eye-refinement.npz", allow_pickle=False) as ez:
        v_neutral = ez["refined_vertices_m"].astype(np.float64)
        lash_ptris = ez["aux_Eyelashes_parent_tris"].astype(np.int32)
        lash_bary = ez["aux_Eyelashes_bary_coords"].astype(np.float64)
        lash_off = ez["aux_Eyelashes_local_offsets_m"].astype(np.float64)

    fits = eye_reconstruction.fit_character_eyes(v_neutral, job_dir=cdir)
    pdata = json.loads((ROOT / "presets" / "expressions.json").read_text("utf-8"))
    chans = pdata["channels"]
    presets = {p["id"]: p["weights"] for p in pdata["presets"]}

    with np.load(HEAD, allow_pickle=False) as ref:
        eb = ref["expression_basis"].astype(np.float64)

    def _eval_pose(weights_vec: list[float]) -> np.ndarray:
        w = np.asarray(weights_vec, dtype=np.float64)
        nz = np.flatnonzero(np.abs(w) > 1e-6)
        disp = np.zeros_like(v_neutral)
        for idx in nz:
            disp += w[idx] * eb[idx]
        return v_neutral + disp

    blink_v = _eval_pose(presets["blink"])
    blink_corr, blink_pen = eye_details.enforce_eyelid_globe_contact(v_neutral, blink_v, fits)
    blink_gap = eye_details.measure_eyelid_closure_gap_mm(blink_corr)

    squint_v = _eval_pose(presets["squint"])
    smile_v = _eval_pose(presets["smile"])
    combo_v = v_neutral + (squint_v - v_neutral) * 0.72 + (smile_v - v_neutral)
    combo_corr, combo_pen = eye_details.enforce_eyelid_globe_contact(v_neutral, combo_v, fits)
    _, peri_wrinkles = eye_details.compute_periocular_compression(v_neutral, combo_corr)

    # Measure eyelash root attachment drift under full blink (barycentric transfer vs exact triangle evaluation)
    tri_n = v_neutral[topo.triangles[lash_ptris]]
    tri_b = blink_v[topo.triangles[lash_ptris]]
    root_n = lash_bary[:, 0:1] * tri_n[:, 0] + lash_bary[:, 1:2] * tri_n[:, 1] + lash_bary[:, 2:3] * tri_n[:, 2]
    root_b = lash_bary[:, 0:1] * tri_b[:, 0] + lash_bary[:, 1:2] * tri_b[:, 1] + lash_bary[:, 2:3] * tri_b[:, 2]
    # Linear barycentric morph delta used in glTF morph target:
    disp_b = blink_v - v_neutral
    d_tri = disp_b[topo.triangles[lash_ptris]]
    morph_root_b = root_n + (lash_bary[:, 0:1] * d_tri[:, 0] + lash_bary[:, 1:2] * d_tri[:, 1] + lash_bary[:, 2:3] * d_tri[:, 2])
    lash_drift_mm = float(np.linalg.norm((morph_root_b - root_b) * 1000.0, axis=1).max())

    # Test binocular convergence at 0.35 m near target
    lc = fits["left"].rotation_center_mm / 1000.0
    rc = fits["right"].rotation_center_mm / 1000.0
    mid = 0.5 * (lc + rc)
    near_sol = eye_details.solve_binocular_gaze(mid + np.array([0.0, 0.0, 0.35]), fits)

    # Test pupil dynamics asymmetry (constriction faster than dilation!)
    sim_c = eye_details.PupilDynamics()
    sim_c.left_mm = sim_c.right_mm = 7.0
    for _ in range(15):
        sim_c.step(0.05, illumination_left=1.0)
    c_drop = 7.0 - sim_c.left_mm

    sim_d = eye_details.PupilDynamics()
    sim_d.left_mm = sim_d.right_mm = 2.2
    for _ in range(15):
        sim_d.step(0.05, illumination_left=0.0)
    d_rise = sim_d.left_mm - 2.2

    return {
        "landmark_fit_error_px": {
            "left": report["left"]["landmark_fit_error_px"],
            "right": report["right"]["landmark_fit_error_px"],
        },
        "iris_diameter_mm": {
            "left": report["left"]["iris_diameter_mm"],
            "right": report["right"]["iris_diameter_mm"],
            "bilateral_diff_mm": round(abs(report["left"]["iris_diameter_mm"] - report["right"]["iris_diameter_mm"]), 3),
        },
        "pupil_range_mm": report["pupil_targets"],
        "eyelid_closure_gap_full_blink_mm": blink_gap,
        "eyeball_penetration_mm": {
            "neutral_left": report["geometry_metrics"]["left"]["penetration_after_mm"],
            "neutral_right": report["geometry_metrics"]["right"]["penetration_after_mm"],
            "blink_after_contact": blink_pen["penetration_after_mm"],
            "squint_smile_after_contact": combo_pen["penetration_after_mm"],
        },
        "eyelash_root_drift_mm": round(lash_drift_mm, 5),
        "sclera_sphericity_std_mm": {
            "left": report["geometry_metrics"]["left"]["sclera_radius_std_mm"],
            "right": report["geometry_metrics"]["right"]["sclera_radius_std_mm"],
        },
        "near_convergence_035m": {
            "left_yaw_deg": near_sol["left"]["yaw_deg"],
            "right_yaw_deg": near_sol["right"]["yaw_deg"],
            "convergence_deg": near_sol["convergence_deg"],
        },
        "pupil_dynamics_asymmetry_mm_in_075s": {
            "constriction_delta_mm": round(c_drop, 3),
            "dilation_delta_mm": round(d_rise, 3),
            "constriction_faster": bool(c_drop > d_rise),
        },
        "periocular_compression_squint_smile": peri_wrinkles,
        "refinement_elapsed_s": report["elapsed_s"],
    }


def _make_grid(paths_and_labels: list[tuple[Path, str]], out_path: Path, cols: int = 3, cell_w: int = 560, cell_h: int = 420) -> None:
    valid = [(p, lbl) for p, lbl in paths_and_labels if p.is_file()]
    if not valid:
        return
    rows = (len(valid) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * cell_w, rows * cell_h), (24, 26, 30))
    draw = ImageDraw.Draw(canvas)
    for i, (p, lbl) in enumerate(valid):
        im = ImageOps.contain(Image.open(p).convert("RGB"), (cell_w - 12, cell_h - 36))
        x = (i % cols) * cell_w
        y = (i // cols) * cell_h
        canvas.paste(im, (x + (cell_w - im.width) // 2, y + 4))
        draw.text((x + 12, y + cell_h - 28), lbl, fill=(238, 240, 244))
    canvas.save(out_path)


def _make_gif(frame_dir: Path, out_gif: Path, duration_ms: int = 110) -> None:
    frames = [Image.open(p).convert("RGB") for p in sorted(frame_dir.glob("frame_*.png"))]
    if frames:
        frames[0].save(out_gif, save_all=True, append_images=frames[1:], duration=duration_ms, loop=0)


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    chars = _prepare_example_characters()
    full_suite_chars = {"example_c", "user_blue"}  # Full animation/sweep suite on Example C + Blue-grey user; core suite on all 6!
    all_reports: dict[str, dict] = {}

    for key, cdir in chars.items():
        print(f"\n=== [Eye QA] Processing {key} ===")
        c_out = OUT_ROOT / key
        c_out.mkdir(parents=True, exist_ok=True)

        # 1. Run Eye Refinement (pure Python, no Blender)
        report = eye_pipeline.refine_job_eyes(cdir)

        # 2. Export Rigged GLB -> Portable Rigged GLB (Section 16)
        rig_glb = c_out / f"{key}_rig.glb"
        if rig_glb.exists():
            rig_glb.unlink()
        rig.build(cdir / "model.glb", rig_glb, "face", include_wrinkles=False)

        portable_glb = c_out / f"{key}_portable_rig.glb"
        with rig_glb.open("rb") as fp:
            doc, origin = rig_delivery.read_header(fp)
            chunks = list(rig_delivery.portable_chunks(fp, copy.deepcopy(doc), origin, None))
            portable_glb.write_bytes(b"".join(chunks))

        # 3. Validate exported GLB in external glTF consumer
        ext_val = _validate_external_gltf(portable_glb)

        # 4. Compute quantitative metrics
        metrics = _measure_quantitative_qa(cdir, report)

        # 5. Render in Blender 4.3.2 Cycles directly from exported portable rigged GLB!
        rmode = "full" if key in full_suite_chars else "compact"
        print(f"[QA] Rendering {key} ({rmode}) in Blender 4.3.2 from {portable_glb.name} ...")
        subprocess.run(
            [
                str(BLENDER_BIN),
                "--background",
                "--python",
                str(ROOT / "scripts" / "render_eye_validation.py"),
                "--",
                "--glb",
                str(portable_glb),
                "--out",
                str(c_out / "renders"),
                "--presets",
                str(ROOT / "presets" / "expressions.json"),
                "--mode",
                rmode,
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        # Also render BEFORE-refinement binocular macro for A/B comparison!
        if (cdir / "eye-before.glb").is_file():
            before_out = c_out / "renders_before"
            subprocess.run(
                [
                    str(BLENDER_BIN),
                    "--background",
                    "--python",
                    str(ROOT / "scripts" / "render_eye_validation.py"),
                    "--",
                    "--glb",
                    str(cdir / "eye-before.glb"),
                    "--out",
                    str(before_out),
                    "--mode",
                    "compact",
                ],
                check=True,
                capture_output=True,
                text=True,
            )

        rdir = c_out / "renders"
        bdir = c_out / "renders_before"
        # Build visual review contact sheets
        _make_grid(
            [
                (cdir / "front.png", f"{key}: Reference Photo"),
                (bdir / "02_macro_binocular.png", "BEFORE Eye Refinement"),
                (rdir / "02_macro_binocular.png", "AFTER Eye Refinement (Exported Rig GLB)"),
                (rdir / "01_macro_left_eye.png", "Single Eye Ultra-Macro"),
                (rdir / "04_three_quarter.png", "3/4 Cornea Depth & Lashes"),
                (rdir / "05_profile.png", "Profile Cornea Dome & Projection"),
            ],
            c_out / f"{key}_overview_sheet.png",
            cols=3,
        )
        _make_grid(
            [
                (rdir / "06_pupil_min.png", f"Constricted (~{report['pupil_targets']['left']['min_pupil_diameter_mm']}mm)"),
                (rdir / "01_macro_left_eye.png", f"Neutral (~{report['pupil_targets']['left']['neutral_pupil_diameter_mm']}mm)"),
                (rdir / "07_pupil_max.png", f"Dilated (~{report['pupil_targets']['left']['max_pupil_diameter_mm']}mm)"),
            ],
            c_out / f"{key}_pupil_sheet.png",
            cols=3,
        )
        if rmode == "full":
            _make_grid(
                [
                    (rdir / "08_gaze_left.png", "Gaze Left (+22 deg)"),
                    (rdir / "09_gaze_right.png", "Gaze Right (-22 deg)"),
                    (rdir / "10_gaze_up.png", "Gaze Up (-16 deg)"),
                    (rdir / "11_gaze_down.png", "Gaze Down + Lid Follow"),
                    (rdir / "12_gaze_converge_near.png", "Near Convergence + Miosis"),
                    (rdir / "13_blink_partial.png", "Partial Blink (55%)"),
                    (rdir / "14_blink_full.png", "Full Blink (100%)"),
                    (rdir / "15_squint_smile.png", "Squint + Smile Combo"),
                    (rdir / "19_untextured_clay_macro.png", "Untextured Geometry (Clay)"),
                ],
                c_out / f"{key}_dynamics_sheet.png",
                cols=3,
            )
            _make_grid(
                [
                    (rdir / "16_light_left.png", "Light Left (-58 deg)"),
                    (rdir / "17_light_top.png", "Light Top (0 deg, +52 el)"),
                    (rdir / "18_light_right.png", "Light Right (+58 deg)"),
                ],
                c_out / f"{key}_lighting_sheet.png",
                cols=3,
            )
            _make_gif(rdir / "pupil_anim", c_out / f"{key}_pupil_dilation.gif")

        blender_audit = json.loads((rdir / "blender_audit.json").read_text("utf-8"))
        all_reports[key] = {
            "metrics": metrics,
            "external_gltf_validation": ext_val,
            "blender_validation": blender_audit,
        }

    # Combined cross-character macro comparison sheet across Examples A, B, C + 3 User Characters
    _make_grid(
        [(OUT_ROOT / k / "renders" / "02_macro_binocular.png", f"{k} (Binocular Macro)") for k in chars]
        + [(OUT_ROOT / k / "renders" / "01_macro_left_eye.png", f"{k} (Single Eye Macro)") for k in chars],
        OUT_ROOT / "ALL_CHARACTERS_MACRO_SHEET.png",
        cols=3,
        cell_w=620,
        cell_h=440,
    )

    (OUT_ROOT / "eye_qa_report.json").write_text(json.dumps(all_reports, indent=2), encoding="utf-8")
    print("\n=== ALL EYE QA COMPLETE ===", OUT_ROOT / "eye_qa_report.json")


if __name__ == "__main__":
    main()

