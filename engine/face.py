"""Single-job, offline GNM Head worker."""
from __future__ import annotations

import contextlib
import io
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageStat, UnidentifiedImageError

from runtime import ROOT, GLR
NO_FACE = "얼굴을 찾지 못했습니다. 눈과 턱이 선명하게 보이는 한 사람의 정면 사진을 올려 주세요."


class InputError(Exception):
    """The supplied file cannot be fitted reliably."""


def progress(percent, label):
    print(f"PROGRESS {percent} {label}", file=sys.__stdout__, flush=True)


def offline(event, args):
    if event == "socket.connect" and isinstance(args[1], tuple) and args[1][0] not in ("127.0.0.1", "::1"):
        raise PermissionError("Local inference only")


def normalize(image, gnm):
    """Choose a square view from a detected head, leaving a centered portrait intact."""
    model = gnm.landmarks.LandmarkModel.from_custom_dir(str(GLR / "edge_xxs"), accelerator="cpu")
    detector = gnm.iterative_detector.IterativeDetector(model=model)
    preview = image.copy()
    preview.thumbnail((1400, 1400), Image.Resampling.LANCZOS)
    boxes = detector.predict_from_image(np.asarray(preview))
    if not boxes or boxes[0].confidence < .955:
        raise InputError(NO_FACE)
    box = boxes[0]
    ratio = image.width / preview.width
    bx, by, ex, ey = np.asarray(box.xyxy) * ratio
    bw, bh = ex - bx, ey - by
    if bw < 64 or bh < 80 or not (.28 < bw / bh < 1.45):
        raise InputError(NO_FACE)
    cx, cy = (bx + ex) * .5, by + .44 * bh
    w, h = image.size
    if (w == h and .33 <= bw / w <= .90 and abs(cx - w * .5) < .16 * w
            and abs(cy - h * .5) < .18 * h):
        out = image
    else:
        side = round(min(max(1.78 * bw, 1.03 * bh), 1.4 * max(w, h)))
        left, top = round(cx - side * .5), round(cy - side * .5)
        out = Image.new("RGB", (side, side), "white")
        out.paste(image, (-left, -top))
    out.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
    return out


def digest(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


CACHE_FILES = ("source.png", "geometry.npz", "fit.json")
CACHE_VERSION = "GNM-Head-v4-portrait-2"


def cache_valid(job, fit):
    try:
        if fit.resolve().parent != job or not fit.is_dir():
            return False
        manifest = json.loads((fit / "manifest.json").read_text("utf-8"))
        if manifest["version"] != CACHE_VERSION or manifest["front"] != digest(job / "front.png"):
            return False
        return all((fit / name).resolve().parent == fit and
                   manifest["artifacts"][name] == digest(fit / name) for name in CACHE_FILES)
    except (OSError, KeyError, ValueError, TypeError):
        return False


def save_fit(job, scratch, fit):
    if fit.resolve().parent != job or fit.is_symlink():
        raise InputError("기준 얼굴의 저장 경로가 올바르지 않습니다.")
    fit.mkdir(exist_ok=True)
    # Use atomic replacement, never modify the contents of linked cache files.
    metadata = {"version": CACHE_VERSION, "front": digest(job / "front.png"),
                "artifacts": {name: digest(scratch / name) for name in CACHE_FILES}}
    (scratch / "manifest.json").write_text(json.dumps(metadata), encoding="utf-8")
    for name in (*CACHE_FILES, "manifest.json"):
        os.replace(scratch / name, fit / name)


def fit_portrait(job, image, fit):
    progress(10, "얼굴 위치와 구도 확인 중")
    import fit_one as gnm

    with TemporaryDirectory(prefix="head-", dir=job) as work:
        scratch = Path(work)
        with contextlib.redirect_stdout(io.StringIO()):
            crop = normalize(image, gnm)
            crop.save(scratch / "source.png")
            del image, crop
            progress(19, "GNM 얼굴 모델 준비 중")

            def stage(*parts):
                if parts[0] == "Running":
                    notice = {
                        "IndependentImageBoxProcessor": (24, "얼굴 윤곽 찾는 중"),
                        "DenseLandmarksProcessor": (36, "얼굴 기준점 729개 분석 중"),
                        "GMRProcessor": (46, "눈과 입의 형태 추정 중"),
                        "FirstOrderFitter": (55, "얼굴과 표정의 입체 형태 조정 중"),
                    }.get(parts[1])
                    if notice:
                        progress(*notice)
                elif parts[0] == "Solved":
                    progress(86, "얼굴 메시 구성 중")

            gnm.fit(scratch / "source.png", scratch, stage)
            save_fit(job, scratch, fit)


def run(job):
    if (job.parent not in (ROOT / "jobs", ROOT / "qa/jobs", ROOT / "qa/face")
            or not job.is_dir() or (job / "front.png").resolve().parent != job):
        raise InputError("입력 경로를 확인해 주세요.")
    progress(5, "사진 확인 중")
    try:
        with Image.open(job / "front.png") as photo:
            if photo.format != "PNG" or max(photo.size) > 4096 or min(photo.size) < 80:
                raise InputError("가로와 세로가 80~4096픽셀인 사진을 사용해 주세요.")
            image = photo.convert("RGB")
    except (OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise InputError("사진 파일을 읽을 수 없습니다.") from exc
    if ImageStat.Stat(image.convert("L")).stddev[0] < 4:
        raise InputError(NO_FACE)
    fit = job / "fit"
    if cache_valid(job, fit):
        progress(68, "같은 정면 사진의 기준 메시 불러오는 중")
    else:
        fit_portrait(job, image, fit)
    del image
    from face_texture import export
    progress(88, "피부 색상과 눈 재질 적용 중")
    try:
        export(job, fit)
    except ValueError as exc:
        if any("가" <= ch <= "힣" for ch in str(exc)):
            raise InputError(str(exc)) from exc
        raise
    progress(99, "3D 파일 준비 완료")


if __name__ == "__main__":
    sys.addaudithook(offline)
    try:
        run(Path(sys.argv[1]).resolve(strict=True))
    except InputError as exc:
        print("ERROR", exc, flush=True)
        sys.exit(2)
    except Exception as exc:
        print("ERROR 얼굴 모델을 만들지 못했습니다. 다른 정면 사진으로 다시 시도해 주세요.", flush=True)
        print(type(exc).__name__, file=sys.stderr)
        sys.exit(1)
