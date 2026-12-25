"""Write the portable subset of an internal Studio rig and its redistribution notices."""
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import tempfile
import zipfile

import pipeline as pipe


GENERATOR = "TENSORA 3D Studio by CHIEFLEE 1.0"
SOURCE = "https://huggingface.co/google/gnm-v4/tree/8d61589a34a9d2edbaf29a36bf280421f3aab632"
UPSTREAM = "https://github.com/google/GNM/blob/69a73d4e70c0daacdb2af9e71cc8e52260868781/LICENSE"
CHANGES = ("Fitted geometry and textures, transferred skinning and morph targets, "
           "saved the selected pose and shape, and removed Studio's editing buffers.")
APACHE = "LICENSES/Apache-2.0.txt"
MIT = "LICENSES/MIT-Salvador-Medina.txt"


def require(valid):
    if not valid:
        raise pipe.InputError("리깅 파일 또는 배포 고지를 확인해 주세요.")


def read_header(fp):
    magic, version, total, size, kind = struct.unpack("<4sIII4s", fp.read(20))
    require((magic, version, kind) == (b"glTF", 2, b"JSON") and 0 < size <= 8 * 1024**2)
    require(total == os.fstat(fp.fileno()).st_size and size % 4 == 0)
    doc = json.loads(fp.read(size))
    length, kind = struct.unpack("<I4s", fp.read(8))
    require(kind == b"BIN\0" and total == 28 + size + length and length % 4 == 0)
    require(len(doc["buffers"]) == 1 and doc["buffers"][0]["byteLength"] == length)
    require(not any("uri" in item for k in ("buffers", "images") for item in doc.get(k, [])))
    require(doc["extras"]["gnm"]["mode"] in ("face", "body"))
    return doc, fp.tell()


def compact_views(doc, metadata):
    """Remap every standard reference, including sparse morph data and embedded images."""
    refs = list(doc.get("images", []))
    for accessor in doc["accessors"]:
        if "bufferView" in accessor:
            refs.append(accessor)
        if "sparse" in accessor:
            refs.extend(accessor["sparse"][key] for key in ("indices", "values"))
    old = doc["bufferViews"]
    needed = {ref["bufferView"] for ref in refs}
    require(all(type(i) is int and 0 <= i < len(old) for i in needed))
    private = set(metadata["maps"].values())
    for key in ("controlWeights", "jointIdentity", "groups", "skeletalPcaMapping",
                "fittedJointIdentity", "poseCorrectives"):
        if key in metadata:
            private.add(metadata[key])
    require(needed.isdisjoint(private))

    ranges, views, indices = [], [], {}
    cursor = previous_end = 0
    limit = doc["buffers"][0]["byteLength"]
    for index, view in enumerate(old):
        start, length = view.get("byteOffset", 0), view["byteLength"]
        # Studio writes disjoint views in file order. Reject aliases into removed data.
        require(view["buffer"] == 0 and previous_end <= start and 0 < length <= limit - start)
        previous_end = start + length
        if index in needed:
            indices[index] = len(views)
            views.append({**view, "byteOffset": cursor})
            ranges.append((index, start, length))
            cursor += length + (-length % 4)
    for ref in refs:
        ref["bufferView"] = indices[ref["bufferView"]]
    doc["bufferViews"] = views
    doc["buffers"] = [{"byteLength": cursor}]
    return ranges


def portable_chunks(fp, doc, origin, inverse_binds):
    """Regenerate a GLB from the referenced ranges, never copying gaps or old padding."""
    metadata = doc.pop("extras")["gnm"]
    accessor = doc["accessors"][doc["skins"][0]["inverseBindMatrices"]]
    bind_view = accessor["bufferView"]
    if inverse_binds is not None:
        require(not accessor.get("byteOffset") and len(inverse_binds) == doc["bufferViews"][bind_view]["byteLength"])
    ranges = compact_views(doc, metadata)
    doc["asset"].update(generator=GENERATOR, extras={
        "source": "Google GNM v4.0 " + metadata["mode"], "sourceURL": SOURCE,
        "changes": CHANGES, "notices": ["NOTICE.txt", APACHE, MIT],
    })
    header = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
    header += b" " * (-len(header) % 4)
    length = doc["buffers"][0]["byteLength"]
    yield struct.pack("<4sIII4s", b"glTF", 2, 28 + len(header) + length, len(header), b"JSON")
    yield header
    yield struct.pack("<I4s", length, b"BIN\0")
    for index, offset, size in ranges:
        if inverse_binds is not None and index == bind_view:
            yield inverse_binds
        else:
            fp.seek(origin + offset)
            remaining = size
            while remaining:
                block = fp.read(min(1024**2, remaining))
                require(block)
                remaining -= len(block)
                yield block
        yield bytes(-size % 4)


def notices(mode):
    def text(name):
        path = pipe.ROOT / name
        require(pipe.plain_local(path) and path.stat().st_size <= 1024**2)
        return path.read_text(encoding="utf-8")

    apache = text(APACHE).encode()
    original = text("docs/dependencies-notices.txt")
    marker = "A portion of this repository, specifically the tongue animation meshes"
    _, found, tail = original.partition(marker)
    mit = ((found + tail).strip() + "\n").encode()
    require(hashlib.sha256(apache).hexdigest() == "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30")
    require(hashlib.sha256(mit).hexdigest() == "5c6feb419e58c201bda10c2e678ab05bb263b99b54f94469da9249d9d0295120")
    note = f"""{GENERATOR} | Rigged GLB
Google GNM v4.0 ({mode}), Copyright 2026 Google LLC.
The Google GNM components are licensed under Apache License 2.0. See {APACHE}.
Model reference: {SOURCE}
Upstream notices: {UPSTREAM}
Tongue animation meshes: Copyright (c) 2022 Salvador Medina. See {MIT}.

Changes made by Studio: {CHANGES}
The Studio editor is not included. Google does not sponsor or endorse this export.
Textures may contain identifiable images. Check permissions and textures before sharing.
The component notices do not grant rights to the input photos or a person's likeness.
"""
    return {"NOTICE.txt": note.encode(), APACHE: apache, MIT: mit}


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


def verify_bundle(path, name, size, digest, texts):
    try:
        with zipfile.ZipFile(path) as archive:
            require(sorted(archive.namelist()) == sorted([name, *texts]))
            for key, data in texts.items():
                require(archive.getinfo(key).file_size == len(data) and archive.read(key) == data)
            require(archive.getinfo(name).file_size == size)
            with archive.open(name) as model:
                require(hashlib.file_digest(model, "sha256").digest() == digest)
    except (zipfile.BadZipFile, RuntimeError, EOFError) as exc:
        raise pipe.InputError("기존 전달용 ZIP을 확인해 주세요.") from exc


def publish(src, dest):
    # Both paths use the export filesystem. Windows rename and POSIX link fail on collision.
    if os.name == "nt":
        os.rename(src, dest)
    else:
        os.link(src, dest)
        src.unlink()


def deliver(key, variant, action, mode, chunks):
    out = pipe.ROOT / "exports"
    if action == "export":
        out.mkdir(exist_ok=True)
    require(pipe.plain_local(out, directory=True))
    texts = notices(mode)
    digest = hashlib.sha256()
    size = 0
    staging = tempfile.TemporaryDirectory(prefix=".rig-", dir=out) if action == "export" else nullcontext()
    with staging as folder:
        staged = Path(folder) / "model.glb" if folder else None
        with (staged.open("xb") if staged else nullcontext()) as stream:
            for block in chunks:
                digest.update(block)
                size += len(block)
                if stream:
                    stream.write(block)
        if staged:
            require(staged.stat().st_size == size and file_digest(staged) == digest.digest())
        name = f"GNM-{mode.title()}-Rig-{key[:8]}-{variant}-{digest.hexdigest()[:12]}.glb"
        glb = out / name
        bundle = glb.with_suffix(".zip")
        for dest in (glb, bundle):
            require(dest.parent == out and (not os.path.lexists(dest) or pipe.plain_local(dest)))
        if action == "reveal" and not (glb.exists() and bundle.exists()):
            return None
        if glb.exists():
            require(file_digest(glb) == digest.digest())
        archive = bundle if not staged or bundle.exists() else Path(folder) / "delivery.zip"
        if archive != bundle:
            with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
                with staged.open("rb") as source, z.open(name, "w") as entry:
                    shutil.copyfileobj(source, entry, 1024**2)
                for key_name, data in texts.items():
                    z.writestr(key_name, data)
        verify_bundle(archive, name, size, digest.digest(), texts)
        # A crash between renames leaves a complete, reusable bundle with its notices.
        if archive != bundle:
            publish(archive, bundle)
        if staged and not glb.exists():
            publish(staged, glb)
        require(pipe.plain_local(glb) and pipe.plain_local(bundle) and file_digest(glb) == digest.digest())
        return dict(file=name, path="exports/" + name, bytes=size,
                    bundle=dict(file=bundle.name, path="exports/" + bundle.name, bytes=bundle.stat().st_size))


def _wrinkle_entries(wrinkle_dir: Path) -> list[tuple[str, Path]]:
    """Collect the reproducible Blender wrinkle rig files to bundle."""
    entries: list[tuple[str, Path]] = []
    for rel in (
        "head_wrinkle_rig.blend",
        "manifest.json",
        "drivers/wrinkle_drivers.json",
        "shape_keys/wrinkle_low_keys.npz",
    ):
        path = wrinkle_dir / rel
        require(path.is_file())
        entries.append((rel, path))
    psd_path = wrinkle_dir / "shape_keys/pose_correctives.npz"
    if psd_path.is_file():
        entries.append(("shape_keys/pose_correctives.npz", psd_path))
    for folder in ("masks", "textures"):
        sub = wrinkle_dir / folder
        require(sub.is_dir())
        for path in sorted(sub.glob("*.png")):
            require(path.is_file())
            entries.append((f"{folder}/{path.name}", path))
    return entries


def wrinkle_targets(result: dict) -> tuple[Path, Path]:
    """Return the expected export paths for a face rig's Blender wrinkle assets."""
    out = pipe.ROOT / "exports"
    stem = Path(result["file"]).stem
    return out / f"{stem}-WrinkleRig.blend", out / f"{stem}-WrinkleRig.zip"


def deliver_wrinkle_rig(result: dict, wrinkle_dir: Path | None, action: str) -> dict | None:
    """Publish or verify the Blender 4.3.2 facial wrinkle rig alongside a face rig export."""
    out = pipe.ROOT / "exports"
    if action == "export":
        out.mkdir(exist_ok=True)
    require(pipe.plain_local(out, directory=True))
    blend_dest, wrinkle_zip = wrinkle_targets(result)
    for dest in (blend_dest, wrinkle_zip):
        require(dest.parent == out and (not os.path.lexists(dest) or pipe.plain_local(dest)))

    if action == "reveal":
        if not (blend_dest.exists() and wrinkle_zip.exists()):
            return None
        return dict(
            file=blend_dest.name,
            path="exports/" + blend_dest.name,
            bytes=blend_dest.stat().st_size,
            bundle=dict(
                file=wrinkle_zip.name,
                path="exports/" + wrinkle_zip.name,
                bytes=wrinkle_zip.stat().st_size,
            ),
        )

    if blend_dest.exists() and wrinkle_zip.exists():
        return dict(
            file=blend_dest.name,
            path="exports/" + blend_dest.name,
            bytes=blend_dest.stat().st_size,
            bundle=dict(
                file=wrinkle_zip.name,
                path="exports/" + wrinkle_zip.name,
                bytes=wrinkle_zip.stat().st_size,
            ),
        )

    require(wrinkle_dir is not None)
    entries = _wrinkle_entries(Path(wrinkle_dir))
    blend_src = Path(wrinkle_dir) / "head_wrinkle_rig.blend"
    blend_digest = file_digest(blend_src)
    blend_size = blend_src.stat().st_size
    texts = notices("face")

    with tempfile.TemporaryDirectory(prefix=".wrinkle-", dir=out) as folder:
        tmp_dir = Path(folder)
        if not blend_dest.exists():
            staged_blend = tmp_dir / "head_wrinkle_rig.blend"
            with blend_src.open("rb") as reader, staged_blend.open("xb") as writer:
                shutil.copyfileobj(reader, writer, 1024**2)
            require(staged_blend.stat().st_size == blend_size and file_digest(staged_blend) == blend_digest)
            publish(staged_blend, blend_dest)
        if not wrinkle_zip.exists():
            staged_zip = tmp_dir / "wrinkle_rig.zip"
            with zipfile.ZipFile(staged_zip, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
                for rel, src_file in entries:
                    with src_file.open("rb") as source, z.open(rel, "w") as entry:
                        shutil.copyfileobj(source, entry, 1024**2)
                for key_name, data in texts.items():
                    z.writestr(key_name, data)
            try:
                with zipfile.ZipFile(staged_zip) as archive:
                    expected = sorted([rel for rel, _ in entries] + list(texts))
                    require(sorted(archive.namelist()) == expected)
            except (zipfile.BadZipFile, RuntimeError, EOFError) as exc:
                raise pipe.InputError("주름 리깅 ZIP 검증에 실패했습니다.") from exc
            publish(staged_zip, wrinkle_zip)

    require(pipe.plain_local(blend_dest) and pipe.plain_local(wrinkle_zip))
    return dict(
        file=blend_dest.name,
        path="exports/" + blend_dest.name,
        bytes=blend_dest.stat().st_size,
        bundle=dict(
            file=wrinkle_zip.name,
            path="exports/" + wrinkle_zip.name,
            bytes=wrinkle_zip.stat().st_size,
        ),
    )
