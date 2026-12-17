# SPDX-License-Identifier: GPL-3.0-or-later
"""Builds demo/nedo_demo.blend: a procedural dress form that sways and spins, wearing a skirt.

Everything is generated here, so the file contains no third-party assets.

Usage on Linux (Blender 5.2 / 5.3):
    blender -b --factory-startup --python demo/make_demo.py            # rebuild demo/nedo_demo.blend
    blender -b --factory-startup --python demo/make_demo.py -- test    # rebuild, simulate with NeDO, and render frames
"""

import json
import math
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import nedo_cloth_bridge as nb  # noqa: E402

TEST = "test" in sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else False
FRAMES, FPS = 150, 30

nb.register()
bpy.ops.wm.read_factory_settings(use_empty=True)

scene = bpy.context.scene
scene.render.fps = FPS
scene.frame_start, scene.frame_end = 1, FRAMES


def material(name, color, roughness):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    mat.diffuse_color = (*color, 1.0)
    return mat


def collection(name):
    coll = bpy.data.collections.new(name)
    scene.collection.children.link(coll)
    return coll


def add_mesh(name, verts, faces, coll, mat):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    if len(me.polygons) > 0:
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), dtype=bool))
    me.update()
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    return ob


# ---- body: a closed dress form (height in metres, half width, half depth)
profile = np.array([
    (0.40, 0.120, 0.105), (0.60, 0.145, 0.120), (0.80, 0.168, 0.132), (0.90, 0.172, 0.135),
    (1.00, 0.152, 0.118), (1.08, 0.125, 0.098), (1.16, 0.130, 0.100), (1.28, 0.158, 0.118),
    (1.38, 0.165, 0.108), (1.46, 0.105, 0.080), (1.52, 0.055, 0.055), (1.62, 0.050, 0.050),
])
SEG, ROWS = 64, 60
zs = np.linspace(profile[0, 0], profile[-1, 0], ROWS)
rx = np.interp(zs, profile[:, 0], profile[:, 1])
ry = np.interp(zs, profile[:, 0], profile[:, 2])
for _ in range(3):
    rx[1:-1] = (rx[:-2] + 2 * rx[1:-1] + rx[2:]) / 4
    ry[1:-1] = (ry[:-2] + 2 * ry[1:-1] + ry[2:]) / 4
ang = 2 * np.pi * np.arange(SEG) / SEG
verts = [(rx[r] * math.cos(a), ry[r] * math.sin(a), zs[r]) for r in range(ROWS) for a in ang]
faces = [
    (r * SEG + i, r * SEG + (i + 1) % SEG, (r + 1) * SEG + (i + 1) % SEG, (r + 1) * SEG + i)
    for r in range(ROWS - 1)
    for i in range(SEG)
]
bottom, top = len(verts), len(verts) + 1
verts += [(0, 0, zs[0]), (0, 0, zs[-1])]
last = (ROWS - 1) * SEG
for i in range(SEG):
    j = (i + 1) % SEG
    faces += [(bottom, j, i), (top, last + i, last + j)]
body = add_mesh("Body", verts, faces, collection("Character"), material("Form", (0.06, 0.065, 0.08), 0.45))

# ---- motion: rest first, then sway and spin, then stop
body.rotation_mode = "XYZ"
for frame, x, turn, tilt in (
    (1, 0, 0, 0),
    (15, 0, 0, 0),
    (30, 0.12, 25, 5),
    (48, -0.12, -35, -5),
    (66, 0.10, 40, 5),
    (110, 0, 400, 0),
    (FRAMES, 0, 400, 0),
):
    body.location = (x, 0, 0)
    body.rotation_euler = (0, math.radians(tilt), math.radians(turn))
    body.keyframe_insert("location", frame=frame)
    body.keyframe_insert("rotation_euler", frame=frame)

# ---- skirt: single-layer grid, about 1 cm outside the form, pinned at the waist
RING, DOWN = 160, 48
garments = collection("Garments")
verts = []
for r in range(DOWN + 1):
    t = r / DOWN
    z = 1.08 - 0.56 * t
    bx, by = np.interp(z, zs, rx) + 0.010, np.interp(z, zs, ry) + 0.010
    for i in range(RING):
        a = 2 * math.pi * i / RING
        wave = 1 + 0.05 * t * math.cos(10 * a)
        verts.append((
            max(bx, (0.135 + 0.19 * t) * wave) * math.cos(a),
            max(by, (0.108 + 0.20 * t) * wave) * math.sin(a),
            z,
        ))
faces = [
    (r * RING + i, (r + 1) * RING + i, (r + 1) * RING + (i + 1) % RING, r * RING + (i + 1) % RING)
    for r in range(DOWN)
    for i in range(RING)
]
skirt = add_mesh("Skirt", verts, faces, garments, material("Fabric", (0.70, 0.19, 0.05), 0.85))
skirt.vertex_groups.new(name="nedo_pin").add(list(range(RING)), 1.0, "REPLACE")

# ---- camera, light, panel settings
cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
scene.collection.objects.link(cam)
cam.location = (1.6, -3.4, 1.5)
cam.rotation_euler = (Vector((0, 0, 0.98)) - cam.location).to_track_quat("-Z", "Y").to_euler()
cam.data.lens = 60
scene.camera = cam

sun = bpy.data.objects.new("Sun", bpy.data.lights.new("Sun", "SUN"))
scene.collection.objects.link(sun)
sun.data.energy = 3
sun.rotation_euler = (math.radians(50), 0, math.radians(35))

s = scene.nedo
s.body, s.garment_collection = body, garments
s.preset, s.iterations, s.settle_seconds = "COTTON", 10, 1.0
scene.frame_set(1)

out = ROOT / "demo" / "nedo_demo.blend"
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=str(out), compress=True)
print("SAVED", out.name)

if TEST:
    run_dir, meta, result, created = nb.simulate_blocking(bpy.context, s)
    rows = [json.loads(line) for line in (run_dir / "output" / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    print("META", json.dumps(meta))
    print("RESULT", json.dumps({k: result[k] for k in ("status", "steps", "seconds")}))
    print(
        "METRICS max depth mm %.2f, max bad edges %.5f, max edge_p99 %.3f"
        % tuple(max(r[k] for r in rows) for k in ("body_max_depth_mm", "bad_edge_fraction", "edge_p99"))
    )
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "MATERIAL"
    scene.display.shading.show_cavity = True
    scene.render.resolution_x, scene.render.resolution_y = 480, 600
    for f in (1, 48, 80, 100, FRAMES):
        scene.frame_set(f)
        scene.render.filepath = str(ROOT / "demo" / f"test_{f:03d}.png")
        bpy.ops.render.render(write_still=True)
    print("TEST DONE")
