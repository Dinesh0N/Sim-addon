# SPDX-License-Identifier: GPL-3.0-or-later
"""Headless Blender 5.2 / 5.3 integration test for NeDO Cloth Bridge (Linux).

Run on a Linux machine with Blender 5.2 or 5.3 installed:
    blender -b --factory-startup --python-exit-code 1 -P tests/verify_blender_headless.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import nedo_cloth_bridge as ext  # noqa: E402


def _make_mesh(name: str, verts, faces, coll):
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    return ob


def main() -> None:
    ver = bpy.app.version
    print(f"Testing NeDO Cloth Bridge on Blender {ver[0]}.{ver[1]}.{ver[2]} ({sys.platform})")
    assert ver >= (5, 2, 0), f"Expected Blender >= 5.2.0, got {ver}"

    # 1. Double register/unregister symmetry
    ext.register()
    assert hasattr(bpy.types.Scene, "nedo")
    ext.unregister()
    assert not hasattr(bpy.types.Scene, "nedo")
    ext.register()

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = 30
    scene.frame_start = 1
    scene.frame_end = 5

    body_coll = bpy.data.collections.new("Character")
    garment_coll = bpy.data.collections.new("Garments")
    scene.collection.children.link(body_coll)
    scene.collection.children.link(garment_coll)

    # Simple animated cube collider + pinned cloth plane
    body_verts = [
        (-0.2, -0.2, 0.0), (0.2, -0.2, 0.0), (0.2, 0.2, 0.0), (-0.2, 0.2, 0.0),
        (-0.2, -0.2, 0.4), (0.2, -0.2, 0.4), (0.2, 0.2, 0.4), (-0.2, 0.2, 0.4),
    ]
    body_faces = [
        (0, 1, 2, 3), (4, 5, 6, 7),
        (0, 1, 5, 4), (2, 3, 7, 6),
        (1, 2, 6, 5), (0, 3, 7, 4),
    ]
    body = _make_mesh("Body", body_verts, body_faces, body_coll)
    body.location = (0.0, 0.0, 0.0)
    body.keyframe_insert("location", frame=1)
    body.location = (0.1, 0.0, 0.0)
    body.keyframe_insert("location", frame=5)

    cloth_verts = [
        (-0.25, -0.25, 0.42), (0.25, -0.25, 0.42),
        (0.25, 0.25, 0.42), (-0.25, 0.25, 0.42),
    ]
    cloth_faces = [(0, 1, 2, 3)]
    garment = _make_mesh("Cloth", cloth_verts, cloth_faces, garment_coll)
    garment.vertex_groups.new(name="nedo_pin").add([0, 1], 1.0, "REPLACE")

    s = scene.nedo
    s.body = body
    s.garment_collection = garment_coll
    s.settle_seconds = 0.2
    s.iterations = 5

    with tempfile.TemporaryDirectory() as tmp:
        run_dir = Path(tmp) / "run_test"
        meta = ext.export_scene(bpy.context, s, run_dir / "scene")
        assert meta["pins"] == 2, f"Expected 2 pins, got {meta['pins']}"
        assert (run_dir / "scene" / "body.npz").is_file()
        assert (run_dir / "scene" / "garment.npz").is_file()

        plan_path = ext.write_plan(s, run_dir, meta)
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
        assert plan["solver"]["iterations"] == 5

        # Synthesize a dummy rollout.npz to verify full import -> PC2 -> modifiers pipeline
        total_frames = meta["settle_frames"] + (scene.frame_end - scene.frame_start + 1)
        garment_npz = np.load(run_dir / "scene" / "garment.npz")
        base_pos = garment_npz["cloth_positions"]
        rollout_pos = np.stack([base_pos + np.array([0.0, -0.01 * i, 0.0], dtype=np.float32) for i in range(total_frames)])
        (run_dir / "output").mkdir(parents=True, exist_ok=True)
        np.savez(run_dir / "output" / "rollout.npz", positions=rollout_pos)

        created = ext.import_result(bpy.context, s, run_dir, meta)
        assert len(created) == 1
        res_ob = created[0]
        assert res_ob.name == "Cloth_NeDO"
        mod_types = [m.type for m in res_ob.modifiers]
        assert mod_types == ["MESH_CACHE", "SOLIDIFY", "SUBSURF"], f"Unexpected modifiers: {mod_types}"
        assert garment.hide_get() is True

        # Verify restore operator
        bpy.ops.nedo.restore_sources()
        assert garment.hide_get() is False

    ext.unregister()
    print("ALL BLENDER 5.2/5.3 HEADLESS CHECKS PASSED")


if __name__ == "__main__":
    main()
