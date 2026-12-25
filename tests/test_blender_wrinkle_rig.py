"""Acceptance and regression tests for Blender 4.3.2 wrinkle rig assembly (M3)."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine import rig  # noqa: E402

MODEL_GLB = ROOT / "jobs" / "ce65837548b14182898c65143c742e58" / "model.glb"
RIG_GLB = ROOT / "tmp" / "rig-z3vhx4lf" / "rig.glb"
LOCAL_BLENDER_432 = Path(
    "/home/acoin/Desktop/project/fdwh-2/firstdatewithher/godot-mercer/.bin/blender-4.3.2-linux-x64/blender"
)

BLENDER_INSPECT_SCRIPT = r"""
import json
import sys
import bmesh
import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
blend_path, out_verts_npz, out_json_path = argv

bpy.ops.wm.open_mainfile(filepath=blend_path)
scene = bpy.context.scene
depsgraph = bpy.context.evaluated_depsgraph_get()

head = bpy.data.objects.get("GNM Head")
mouth = bpy.data.objects.get("Mouth")
eyes = bpy.data.objects.get("Eyes")
cornea = bpy.data.objects.get("Corneal surface")
arm = bpy.data.objects.get("GNM v4")
icosphere = bpy.data.objects.get("Icosphere")

assert head is not None, "Missing GNM Head"
assert mouth is not None, "Missing Mouth"
assert eyes is not None, "Missing Eyes"
assert cornea is not None, "Missing Corneal surface"
assert arm is not None, "Missing GNM v4 armature"
assert icosphere is None or (icosphere.hide_render and icosphere.hide_viewport), "Icosphere helper must be removed or hidden"

# 1. Pure-quad & UV-seam welded topology check on base GNM Head mesh
bm = bmesh.new()
bm.from_mesh(head.data)
bm.verts.ensure_lookup_table()
bm.edges.ensure_lookup_table()
bm.faces.ensure_lookup_table()

face_sizes = sorted({len(f.verts) for f in bm.faces})
n_verts = len(bm.verts)
n_faces = len(bm.faces)

vg_hockey = head.vertex_groups.get("hockey_mask")
hockey_verts = set()
if vg_hockey is not None:
    idx = vg_hockey.index
    for v in head.data.vertices:
        for g in v.groups:
            if g.group == idx and g.weight > 0.5:
                hockey_verts.add(v.index)

hockey_boundary_edges = sum(
    1 for e in bm.edges
    if e.is_boundary and any(v.index in hockey_verts for v in e.verts)
)
bm.free()

# 2. Modifier stack check: Subdiv (levels=2, render_levels=3) followed by Displace
subdiv_mods = [m for m in head.modifiers if m.type == "SUBSURF"]
disp_mods = [m for m in head.modifiers if m.type == "DISPLACE"]
mod_types = [m.type for m in head.modifiers]
assert len(subdiv_mods) >= 1, "Missing Subdivision modifier"
assert subdiv_mods[0].levels == 2 and subdiv_mods[0].render_levels == 3, "Subdivision levels must be 2/3"
assert len(disp_mods) >= 10, f"Expected >= 10 Displace modifiers, got {len(disp_mods)}"
assert mod_types.index("SUBSURF") < mod_types.index("DISPLACE"), "Displace must follow Subdivision"
for dm in disp_mods:
    assert dm.texture_coords == "UV", f"Displace {dm.name} must use UV coords"
    assert dm.direction == "NORMAL", f"Displace {dm.name} must use NORMAL direction"
    assert abs(dm.mid_level - 0.5) < 1e-4, f"Displace {dm.name} mid_level must be 0.5"
    if dm.texture and getattr(dm.texture, "image", None):
        assert dm.texture.image.colorspace_settings.name == "Non-Color", (
            f"Displace image {dm.texture.image.name} must be Non-Color"
        )

# 3. Shader & colorspace invariants
mat = head.data.materials[0]
assert mat and mat.use_nodes
nt = mat.node_tree
bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
img_nodes = [n for n in nt.nodes if n.type == "TEX_IMAGE" and n.image is not None]
non_srgb_ok = True
bad_colorspaces = []
for n in img_nodes:
    fname = n.image.name.lower()
    cs = n.image.colorspace_settings.name
    if any(k in fname for k in ("mask", "disp", "normal", "roughness", "cavity")):
        if cs != "Non-Color":
            non_srgb_ok = False
            bad_colorspaces.append((n.image.name, cs))

base_link = bsdf.inputs["Base Color"].links[0]
assert base_link.from_node.type == "TEX_IMAGE", f"Base Color must link directly from skin atlas, got {base_link.from_node.type}"

normal_links = bsdf.inputs["Normal"].links
assert len(normal_links) == 1 and normal_links[0].from_node.type == "NORMAL_MAP", "Principled BSDF Normal must come from ShaderNodeNormalMap"
assert normal_links[0].from_node.space == "TANGENT"
visited = set()
stack = [normal_links[0].from_node]
raw_rgb_mix_in_normal = False
while stack:
    cur = stack.pop()
    if cur in visited:
        continue
    visited.add(cur)
    if cur.type == "MIX" and getattr(cur, "data_type", "") == "RGBA":
        raw_rgb_mix_in_normal = True
    elif cur.type == "MIX_RGB":
        raw_rgb_mix_in_normal = True
    for inp in cur.inputs:
        for lk in inp.links:
            stack.append(lk.from_node)

# 4. 0% rest geometry evaluation (both un-subdivided base vs GLB and subdivided 0% vs pure subsurf)
arm["temporal_enabled"] = 0
for k in list(arm.keys()):
    if k.startswith("arkit_"):
        arm[k] = 0.0
arm.update_tag()
scene.frame_set(1)
depsgraph.update()

# Subdivided at 0% ARKit
sub_eval_obj = head.evaluated_get(depsgraph)
sub_eval_mesh = sub_eval_obj.to_mesh()
sub_coords_0 = np.array([v.co[:] for v in sub_eval_mesh.vertices], dtype=np.float64)
sub_eval_obj.to_mesh_clear()

# Subdivided with all Displace modifiers disabled (pure rest subsurf)
for dm in disp_mods:
    dm.show_viewport = False
head.update_tag()
depsgraph.update()
sub_pure_obj = head.evaluated_get(depsgraph)
sub_pure_mesh = sub_pure_obj.to_mesh()
sub_coords_pure = np.array([v.co[:] for v in sub_pure_mesh.vertices], dtype=np.float64)
sub_pure_obj.to_mesh_clear()
subdiv_zero_delta = float(np.linalg.norm(sub_coords_0 - sub_coords_pure, axis=1).max())

# Un-subdivided base rest geometry (for comparison against rest GLB)
subdiv_mods[0].show_viewport = False
head.update_tag()
depsgraph.update()
base_eval_obj = head.evaluated_get(depsgraph)
base_eval_mesh = base_eval_obj.to_mesh()
base_coords_0 = np.array([v.co[:] for v in base_eval_mesh.vertices], dtype=np.float64)
base_eval_obj.to_mesh_clear()

# Re-enable modifiers
subdiv_mods[0].show_viewport = True
for dm in disp_mods:
    dm.show_viewport = True
head.update_tag()
depsgraph.update()

# 5. Mouth synchronization under jawOpen = 1.0
mouth_eval_0 = mouth.evaluated_get(depsgraph).to_mesh()
mouth_0 = np.array([v.co[:] for v in mouth_eval_0.vertices], dtype=np.float64)
mouth.evaluated_get(depsgraph).to_mesh_clear()

arm["arkit_jawOpen"] = 1.0
arm.update_tag()
depsgraph.update()
mouth_eval_1 = mouth.evaluated_get(depsgraph).to_mesh()
mouth_1 = np.array([v.co[:] for v in mouth_eval_1.vertices], dtype=np.float64)
mouth.evaluated_get(depsgraph).to_mesh_clear()
mouth_jaw_disp = float(np.linalg.norm(mouth_1 - mouth_0, axis=1).max())

# 6. Static vs temporal evaluation
arm["arkit_jawOpen"] = 0.0
arm["arkit_browDownLeft"] = 1.0
arm["arkit_browDownRight"] = 1.0
arm["temporal_enabled"] = 0
arm.update_tag()
depsgraph.update()
w_static = float(arm.get("w_02_glabella", arm.get("raw_w_02_glabella", 0.0)))

# Sequential temporal_enabled=1 test: load & register embedded text block in-session
txt = bpy.data.texts.get("wrinkle_temporal_filter.py")
assert txt is not None, "Missing wrinkle_temporal_filter.py in bpy.data.texts"
ns = {}
exec(compile(txt.as_string(), "wrinkle_temporal_filter.py", "exec"), ns)
ns["register"]()

w_temp_vals = []
arm["arkit_browDownLeft"] = 0.0
arm["arkit_browDownRight"] = 0.0
arm["temporal_enabled"] = 1
arm.update_tag()
scene.frame_set(1)
depsgraph.update()
w_temp_vals.append(float(arm.get("w_02_glabella", 0.0)))

arm["arkit_browDownLeft"] = 1.0
arm["arkit_browDownRight"] = 1.0
arm.update_tag()
scene.frame_set(2)
depsgraph.update()
w_temp_vals.append(float(arm.get("w_02_glabella", 0.0)))

scene.frame_set(3)
depsgraph.update()
w_temp_vals.append(float(arm.get("w_02_glabella", 0.0)))

has_temporal_text = True

np.savez(out_verts_npz, base_coords_0=base_coords_0)
report = {
    "face_sizes": face_sizes,
    "n_verts": n_verts,
    "n_faces": n_faces,
    "hockey_boundary_edges": hockey_boundary_edges,
    "non_srgb_ok": non_srgb_ok,
    "bad_colorspaces": bad_colorspaces,
    "raw_rgb_mix_in_normal": raw_rgb_mix_in_normal,
    "subdiv_zero_delta": subdiv_zero_delta,
    "mouth_jaw_disp": mouth_jaw_disp,
    "w_static_frown": w_static,
    "w_temp_vals": w_temp_vals,
    "has_temporal_text": has_temporal_text,
}
with open(out_json_path, "w", encoding="utf-8") as fp:
    json.dump(report, fp)
"""


def _discover_blender(mod) -> Path:
    for fn_name in ("find_blender_binary", "resolve_blender_bin", "discover_blender", "find_blender"):
        fn = getattr(mod, fn_name, None)
        if callable(fn):
            return Path(fn())
    env_bin = os.environ.get("BLENDER_BIN")
    if env_bin and Path(env_bin).is_file():
        return Path(env_bin)
    which_bin = shutil.which("blender")
    if which_bin:
        proc = subprocess.run([which_bin, "--version"], capture_output=True, text=True, check=False)
        if proc.returncode == 0:
            parts = proc.stdout.splitlines()[0].split()
            if len(parts) >= 2:
                ver = tuple(int(p) for p in parts[1].split(".")[:2])
                if ver >= (4, 3):
                    return Path(which_bin)
    if LOCAL_BLENDER_432.is_file():
        return LOCAL_BLENDER_432
    raise AssertionError("No Blender >= 4.3.0 binary found")


class TestBlenderWrinkleRig(unittest.TestCase):
    """Verify Blender 4.3.2 rig assembly, topology welding, shader invariants, and drivers."""

    def test_build_blend_asset_and_inspect_in_blender(self):
        from engine import blender_wrinkle_rig, face_wrinkles  # noqa: E402

        blender_bin = _discover_blender(blender_wrinkle_rig)
        ver_proc = subprocess.run([str(blender_bin), "--version"], capture_output=True, text=True, check=True)
        ver_line = ver_proc.stdout.splitlines()[0]
        ver_nums = tuple(int(p) for p in ver_line.split()[1].split(".")[:2])
        self.assertGreaterEqual(ver_nums, (4, 3), f"Blender >= 4.3 required, got {ver_line}")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            if RIG_GLB.is_file():
                rig_glb = RIG_GLB
            else:
                rig_glb = tmp / "rig.glb"
                rig.build(MODEL_GLB, rig_glb, "face", include_wrinkles=False)

            bundle_dir = tmp / "bundle"
            face_wrinkles.generate_wrinkle_bundle(rig_glb, bundle_dir)

            out_blend = tmp / "head_wrinkle_rig.blend"
            built_blend = blender_wrinkle_rig.build_blend_asset(rig_glb, bundle_dir, out_blend, blender_bin=blender_bin)
            self.assertTrue(Path(built_blend).is_file())

            # Welded rest skin vertices in Blender (X, -Z, Y) frame
            pack = rig.Pack(rig_glb)
            gnm = pack.doc["extras"]["gnm"]
            prim0 = pack.doc["meshes"][0]["primitives"][0]
            pos0 = pack.read(prim0["attributes"]["POSITION"])
            pos_key = prim0["attributes"]["POSITION"]
            bv_idx = gnm["maps"].get(str(pos_key), gnm["maps"].get(pos_key))
            bv = pack.doc["bufferViews"][bv_idx]
            remap0 = np.frombuffer(pack.data, dtype="<u2", count=bv["byteLength"] // 2, offset=bv.get("byteOffset", 0)).copy()
            _, first_idx = np.unique(remap0, return_index=True)
            welded_gltf = pos0[np.sort(first_idx)]
            welded_blender = np.column_stack([welded_gltf[:, 0], -welded_gltf[:, 2], welded_gltf[:, 1]])

            inspect_py = tmp / "inspect_blend.py"
            inspect_py.write_text(BLENDER_INSPECT_SCRIPT, encoding="utf-8")
            out_verts_npz = tmp / "eval_verts.npz"
            out_json = tmp / "report.json"

            proc = subprocess.run(
                [
                    str(blender_bin),
                    "-b",
                    "--factory-startup",
                    "--python-exit-code",
                    "1",
                    "--python",
                    str(inspect_py),
                    "--",
                    str(built_blend),
                    str(out_verts_npz),
                    str(out_json),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"Blender inspection failed:\n{proc.stdout}\n{proc.stderr}")
            report = json.loads(out_json.read_text(encoding="utf-8"))

            with np.load(out_verts_npz) as ev:
                base_coords_0 = ev["base_coords_0"]

            self.assertEqual(report["face_sizes"], [4], "GNM Head must be pure-quad mesh")
            self.assertEqual(report["n_verts"], 12466, "GNM Head must weld 12,692 -> 12,466 vertices")
            self.assertEqual(report["n_faces"], 12410, "GNM Head must restore 12,410 quads")
            self.assertEqual(report["hockey_boundary_edges"], 0, "Unintended boundary seams found inside face/hockey_mask")
            self.assertEqual(base_coords_0.shape, welded_blender.shape)

            # Bidirectional vertex correspondence <= 1e-6 m
            d_fwd, _ = cKDTree(welded_blender).query(base_coords_0)
            d_rev, _ = cKDTree(base_coords_0).query(welded_blender)
            rest_max_err = max(float(d_fwd.max()), float(d_rev.max()))
            self.assertLessEqual(rest_max_err, 1e-6, f"0% base rest geometry mismatch: {rest_max_err}")
            self.assertLessEqual(report["subdiv_zero_delta"], 1e-6, f"0% subdiv Displace delta non-zero: {report['subdiv_zero_delta']}")

            self.assertTrue(report["non_srgb_ok"], f"Non-Color violated: {report['bad_colorspaces']}")
            self.assertFalse(report["raw_rgb_mix_in_normal"], "Raw RGB Mix node found in normal blending")
            self.assertGreater(report["mouth_jaw_disp"], 0.005, "Mouth did not move with jawOpen")
            self.assertGreater(report["w_static_frown"], 0.5, "Static driver failed to activate glabella on frown")
            self.assertTrue(report["has_temporal_text"], "Missing persistent temporal filter script in bpy.data.texts")
            w_temp_vals = report["w_temp_vals"]
            self.assertEqual(len(w_temp_vals), 3, f"Expected 3 sequential temporal samples, got {w_temp_vals}")
            self.assertEqual(w_temp_vals[0], 0.0, f"Temporal frame 1 at rest must be 0.0, got {w_temp_vals[0]}")
            self.assertTrue(
                0.05 < w_temp_vals[1] < w_temp_vals[2] < 1.0,
                f"Expected smooth temporal attack 0.05 < f2 < f3 < 1.0, got {w_temp_vals}",
            )


if __name__ == "__main__":
    unittest.main()
