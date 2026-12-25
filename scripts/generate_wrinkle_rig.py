"""Reproducible CLI generator for the Blender 4.3.2 facial wrinkle rig asset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import rig  # noqa: E402


DEFAULT_JOB_GLB = Path("jobs/ce65837548b14182898c65143c742e58/model.glb")
DEFAULT_OUT_DIR = Path("assets/wrinkle_rig")


def generate_wrinkle_rig(
    job_glb: Path | str = DEFAULT_JOB_GLB,
    out_dir: Path | str = DEFAULT_OUT_DIR,
    *,
    rig_glb: Path | str | None = None,
    blender_bin: Path | str | None = None,
    render_validation: bool = False,
) -> dict:
    """Run Studio GNM face rigging + ARKit + multi-res wrinkle rig + Blender 4.3.2 assembly."""
    src_path = Path(job_glb)
    if not src_path.is_absolute():
        src_path = (ROOT / src_path).resolve()
    if not src_path.is_file():
        raise FileNotFoundError(f"Source face GLB not found: {src_path}")

    out_path = Path(out_dir)
    if not out_path.is_absolute():
        out_path = (ROOT / out_path).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    if rig_glb is not None:
        dst_path = Path(rig_glb)
        if not dst_path.is_absolute():
            dst_path = (ROOT / dst_path).resolve()
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        if dst_path.exists():
            dst_path.unlink()
        return rig.build(
            src_path,
            dst_path,
            "face",
            wrinkle_out=out_path,
            render_validation=render_validation,
            blender_bin=blender_bin,
        )

    with tempfile.TemporaryDirectory() as tmpdir:
        dst_path = Path(tmpdir) / "face_rig.glb"
        return rig.build(
            src_path,
            dst_path,
            "face",
            wrinkle_out=out_path,
            render_validation=render_validation,
            blender_bin=blender_bin,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate the Blender 4.3.2 facial wrinkle rig bundle from a Studio face GLB."
    )
    parser.add_argument(
        "--job",
        type=Path,
        default=DEFAULT_JOB_GLB,
        help="Input fitted Studio face GLB (default: jobs/ce65837548b14182898c65143c742e58/model.glb).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output wrinkle rig directory (default: assets/wrinkle_rig).",
    )
    parser.add_argument(
        "--rig-glb",
        type=Path,
        default=None,
        help="Optional output path to persist the intermediate rigged Studio GLB.",
    )
    parser.add_argument(
        "--blender-bin",
        type=Path,
        default=None,
        help="Optional explicit Blender >= 4.3.0 binary path.",
    )
    parser.add_argument(
        "--render-validation",
        action="store_true",
        help="Also render Cycles validation images after building head_wrinkle_rig.blend.",
    )
    args = parser.parse_args(argv)

    result = generate_wrinkle_rig(
        args.job,
        args.out,
        rig_glb=args.rig_glb,
        blender_bin=args.blender_bin,
        render_validation=args.render_validation,
    )
    print(json.dumps({"blend_path": result["blend_path"], "out_dir": result["out_dir"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
