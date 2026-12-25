"""Read-only preflight for the TENSORA 3D Studio 1.0 source distribution."""
import argparse
from hashlib import sha256
from pathlib import Path
import re
import sys

# Pins use LF endings so Windows checkouts preserve the same review boundary.
PINNED = {
    "presets/expressions.json": "59cc0bcec3acb5ad4046e5eabb591a4a7c46730f30c618bb872144122512753f",
    "engine/fit_one.py": "224eee76f380280241c8fe3c80b7cbd142c957e0d77b05a3c5c8628db9fc625d",
    "mcp/server.mjs": "f4a5a6905adc8c4394197361af8102840a146c7b027e11492fadaebb71c867fc",
    "mcp/NOTICES.txt": "015fc785485b7055d41fa4d923b84715e9a99e6cff40b81364e8fce0a06a2841",
    "static/viewport/index.js": "63b27fea5d4942103c62afd9b7d3053bacb2b9427f73c677b4c49ffc27f9ac67",
    "static/Lucide-LICENSE": "b495047bd93a9b06913511076f504daba17d5bbeb3e0650f3bb53a4220329c57",
    "static/files/Noto-LICENSE": "18aabf190848725e2576eefb5c29ba06aac1029d02132252a7f312eac2e50cf3",
    "static/files/Manrope-LICENSE": "638bcd49dc65d44e9b7c427147ace7929dce7f1b51ea36c841c00c1fd500df21",
    "LICENSES/Apache-2.0.txt": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
}
# SHA-256 over sorted "<file sha256>  <relative POSIX path>\n" lines.
ASSETS = {
    "docs/media/example-c": "4446836b1fccfced223859c370f79781a90d905c7624016bc2ebbb314280fe43",
    "static/files": "ec159e3eecb7edaf6315aa0ba174deae9eb9e1abd1b6efa8f3b08b6c7aea97f1",
    "docs/media": "2d2561bcee5610f5ec92f9043e8d8ebfb1770b53b2575358fb08aa66e2f9853e",
}
REQUIRED = set("""
    .github/cla.mjs .github/cla.test.mjs .github/pull_request_template.md .github/workflows/cla.yml
    LICENSE NOTICE THIRD-PARTY-NOTICES.md COMMERCIAL.md CLA.md OUTPUT-LICENSE.md
    index.html docs/landing.css docs/landing.js docs/media/example-c/photos.zip
    README.md README.ko.md CONTRIBUTING.md requirements.txt package.json build.mjs
    studio.py pipeline.py review.py rig_service.py setup_models.py Start-TENSORA-3D-Studio.cmd Start-GNM-Studio.cmd
    docs/dependencies.md docs/dependencies-node.md docs/dependencies-python.md
    docs/dependencies-notices.txt docs/distribution.md
    mcp/bridge.mjs mcp/review.mjs tools/check-distribution.py tools/install-packages.py
""".split()).union(PINNED)
for folder, names in {
    "docs": "mesh-editing.md photo-guide.ko.md photo-guide.md requirements.ko.md requirements.md",
    "engine": """arkit_rig.py blender_wrinkle_rig.py body.py body_auto.py body_silhouettes.py body_views.py chest.py combined.py
        ear_detail.py face.py face_auto.py face_outline.py face_texture.py face_views.py
        face_wrinkles.py identity.py mesh_edit.py portrait.py portrait_surface.py profile_lips.py
        profile_symmetry.py rig.py rig_delivery.py runtime.py side_tracks.py t_face.py""",
    "scripts": "generate_wrinkle_rig.py render_wrinkle_validation.py",
    "src/viewport": "ambient.js finish.js model.js rig.js viewer.js",
    "static": """app.js combined.js fonts.css i18n.js icons.js index.html inspector.js mark.svg
        photo-guide.css photo-guide.js photo-zip.js review-text.js review.css rig-ui.js style.css theme.js""",
    "tests": "__init__.py test_arkit_rig.py test_blender_wrinkle_rig.py test_face_wrinkles.py",
}.items():
    REQUIRED.update(f"{folder}/{name}" for name in names.split())
ALLOWED = re.compile(
    r"\.gitignore|\.github/FUNDING\.yml"
    r"|(?:LICENSES|mcp)/[A-Za-z0-9_-][\w.-]*\.(?:md|txt)"
    r"|static/files/[\w-]+\.woff2|docs/media/[\w-]+\.(?:gif|png|mp4)"
)
SECRET = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|(?:gh[pousr]_|github_pat_|hf_)[A-Za-z0-9_]{20,}"
    r"|AKIA[A-Z0-9]{16}|https?://[^/\s:@]+:[^/\s@]+@"
    r"""|(?i:\b(?:api[_-]?key|password|access[_-]?token|client[_-]?secret)['"]?\s*[:=]\s*['"][^'"\r\n]{8,}['"])"""
)


def check(root):
    errors, seen = [], set()
    assets = {folder: [] for folder in ASSETS}
    pending = [root]
    while pending:
        for path in pending.pop().iterdir():
            name = path.relative_to(root).as_posix()
            if name == ".git" and root == Path(__file__).resolve().parents[1]:
                continue
            if path.is_symlink() or path.is_junction():
                errors.append(f"link or junction: {name}")
                continue
            if path.is_dir():
                pending.append(path)
                continue
            if not path.is_file() or not (name in REQUIRED or ALLOWED.fullmatch(name)):
                errors.append(f"unexpected file: {name}")
                continue
            seen.add(name)
            folder = path.parent.relative_to(root).as_posix()
            data = path.read_bytes()
            if folder in ASSETS and name not in PINNED:
                assets[folder].append((name, sha256(data).hexdigest()))
                continue
            data = data.replace(b"\r\n", b"\n")
            if name in PINNED and sha256(data).hexdigest() != PINNED[name]:
                errors.append(f"review changed bundle or notice: {name}")
            if name == "docs/dependencies-notices.txt":
                # The first line is the Studio product title.
                body = data.partition(b"\n")[2]
                if sha256(body).hexdigest() != "28a0aa591ea951d134a6f243d6ad01399997229de4ad1abbdc212a544b6f65e8":
                    errors.append(f"review changed supplemental credits: {name}")
            try:
                source = data.decode("utf-8")
            except UnicodeDecodeError:
                errors.append(f"unexpected binary: {name}")
                continue
            if not source.strip() or "\0" in source or source.startswith("version https://git-lfs.github.com/"):
                errors.append(f"empty, binary or unresolved file: {name}")
            if SECRET.search(source):
                errors.append(f"possible credential: {name}")
    for folder, entries in assets.items():
        manifest = "".join(f"{digest}  {name}\n" for name, digest in sorted(entries))
        if sha256(manifest.encode()).hexdigest() != ASSETS[folder]:
            errors.append(f"review changed or missing assets: {folder}")
    errors.extend(f"missing: {path}" for path in sorted(REQUIRED - seen))
    return errors, len(seen)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="unpacked candidate directory")
    args = parser.parse_args()
    try:
        errors, count = check(args.root.resolve(strict=True))
    except OSError as exc:
        parser.error(str(exc))
    if errors:
        print("\n".join(sorted(errors)), file=sys.stderr)
        sys.exit(1)
    print(f"Source preflight passed for {count} files. Review rights and contents separately.")
