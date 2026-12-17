# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender 5.2–5.3 export, Linux subprocess orchestration, and PC2 import pipeline."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

from . import core


def _world_coords(mesh: bpy.types.Mesh, matrix_world: Any) -> np.ndarray:
    num_verts = len(mesh.vertices)
    if num_verts == 0:
        return np.empty((0, 3), dtype=np.float64)
    co = np.empty(num_verts * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    m = np.array(matrix_world, dtype=np.float64)
    return co @ m[:3, :3].T + m[:3, 3]


def _triangles(mesh: bpy.types.Mesh) -> np.ndarray:
    mesh.calc_loop_triangles()
    num_tris = len(mesh.loop_triangles)
    if num_tris == 0:
        return np.empty((0, 3), dtype=np.int64)
    tri = np.empty(num_tris * 3, dtype=np.int64)
    mesh.loop_triangles.foreach_get("vertices", tri)
    return tri.reshape(-1, 3)


def scene_fps(scene: bpy.types.Scene) -> float:
    return float(scene.render.fps) / float(scene.render.fps_base)


def garment_objects(context: bpy.types.Context, settings: Any) -> list[bpy.types.Object]:
    if settings.garment_collection is not None:
        obs = [o for o in settings.garment_collection.all_objects if o.type == "MESH"]
    else:
        obs = [o for o in context.selected_objects if o.type == "MESH"]
    body = settings.body
    return [o for o in obs if o is not body and not o.name.endswith(core.RESULT_SUFFIX)]


def resolve_setting_path(raw_path: str, fallback_subdir: str = "nedo_cache") -> Path:
    return core.resolve_user_path(
        raw_path,
        blend_filepath=bpy.data.filepath,
        tempdir=getattr(bpy.app, "tempdir", ""),
        fallback_subdir=fallback_subdir,
    )


def cache_root(settings: Any) -> Path:
    return resolve_setting_path(settings.cache_dir or "//nedo_cache", fallback_subdir="nedo_cache")


def _blender_install_root() -> Path | None:
    binary = getattr(bpy.app, "binary_path", "")
    if not binary:
        return None
    try:
        return Path(binary).resolve().parent
    except OSError:
        return None


def export_scene(context: bpy.types.Context, settings: Any, scene_dir: Path) -> dict[str, Any]:
    """Write ``body.npz`` and ``garment.npz`` for NeDO and return scene metadata."""
    scene = context.scene
    body = settings.body
    if body is None or body.type != "MESH":
        raise RuntimeError("Pick a body mesh (the animated collider).")
    garments = garment_objects(context, settings)
    if not garments:
        raise RuntimeError("No garments: set a garment collection or select garment meshes.")

    fps = scene_fps(scene)
    f0, f1 = int(scene.frame_start), int(scene.frame_end)
    if f1 < f0:
        raise RuntimeError(f"Invalid frame range: start ({f0}) is after end ({f1}).")
    original_frame = int(scene.frame_current)

    frames: list[np.ndarray] = []
    body_tris: np.ndarray | None = None
    positions: list[np.ndarray] = []
    triangles: list[np.ndarray] = []
    components: list[np.ndarray] = []
    pins: list[np.ndarray] = []
    parts: list[dict[str, Any]] = []

    try:
        # ---- body: sampled every frame in world space
        for frame in range(f0, f1 + 1):
            scene.frame_set(frame)
            depsgraph = context.evaluated_depsgraph_get()
            ob_eval = body.evaluated_get(depsgraph)
            mesh = ob_eval.to_mesh()
            try:
                if body_tris is None:
                    body_tris = _triangles(mesh)
                    if len(body_tris) == 0:
                        raise RuntimeError(f"Body mesh '{body.name}' has no triangles.")
                coords = _world_coords(mesh, ob_eval.matrix_world)
            finally:
                ob_eval.to_mesh_clear()
            if frames and len(coords) != len(frames[0]):
                raise RuntimeError("The body's vertex count changes over time; it must stay constant.")
            frames.append(coords)

        body_world = np.stack(frames)  # (F, V, 3) in Blender world coordinates

        # ---- garments: evaluated pose at the start frame
        scene.frame_set(f0)
        depsgraph = context.evaluated_depsgraph_get()
        offset = 0
        for index, ob in enumerate(garments):
            ob_eval = ob.evaluated_get(depsgraph)
            mesh = bpy.data.meshes.new_from_object(
                ob_eval, preserve_all_data_layers=True, depsgraph=depsgraph
            )
            mesh.name = ob.name + core.RESULT_SUFFIX
            coords = _world_coords(mesh, ob_eval.matrix_world)
            tris = _triangles(mesh)
            if len(coords) == 0 or len(tris) == 0:
                bpy.data.meshes.remove(mesh)
                raise RuntimeError(f"Garment mesh '{ob.name}' has no vertices or triangles.")

            pin_mask = np.zeros(len(coords), dtype=bool)
            group = ob.vertex_groups.get(settings.pin_group) if settings.pin_group else None
            if group is not None:
                g_index = group.index
                for v in mesh.vertices:
                    for g in v.groups:
                        if g.group == g_index and g.weight >= 0.5:
                            pin_mask[v.index] = True
                            break

            positions.append(coords)
            triangles.append(tris + offset)
            components.append(np.full(len(coords), index, dtype=np.int32))
            pins.append(np.flatnonzero(pin_mask) + offset)
            parts.append({
                "object": ob.name,
                "mesh": mesh.name,
                "start": offset,
                "count": len(coords),
            })
            offset += len(coords)
    finally:
        scene.frame_set(original_frame)

    assert body_tris is not None
    cloth_world = np.concatenate(positions)
    cloth = core.b2n(cloth_world).astype(np.float32)
    garment: dict[str, Any] = {
        "cloth_positions": cloth,
        "cloth_velocities": np.zeros_like(cloth),
        "rest": cloth.copy(),  # Garments are modelled in place; their start shape is the rest shape.
        "triangles": np.concatenate(triangles).astype(np.int32),
        "component_id": np.concatenate(components),
    }

    # ---- pins: attach pinned garment vertices to the nearest body triangle at frame_start
    pin_ids = np.concatenate(pins).astype(np.int64) if pins else np.empty(0, dtype=np.int64)
    if len(pin_ids):
        verts0 = [tuple(v) for v in body_world[0]]
        bvh = BVHTree.FromPolygons(verts0, [tuple(t) for t in body_tris.tolist()], all_triangles=True)
        body0 = core.b2n(body_world[0])
        matched_ids: list[int] = []
        tri_ids: list[np.ndarray] = []
        bary: list[tuple[float, float, float]] = []
        local: list[tuple[float, float, float]] = []
        for vid in pin_ids:
            hit = bvh.find_nearest(tuple(cloth_world[vid]))
            if hit is None or hit[2] is None:
                continue
            tri = body_tris[hit[2]]
            closest = core.b2n(np.array(hit[0], dtype=np.float64))
            att = core.compute_pin_attachment(
                cloth[vid].tolist(),
                closest.tolist(),
                (body0[tri[0]].tolist(), body0[tri[1]].tolist(), body0[tri[2]].tolist()),
            )
            if att is None:
                continue
            w, local_off = att
            matched_ids.append(int(vid))
            tri_ids.append(tri)
            bary.append(w)
            local.append(local_off)

        if matched_ids:
            garment.update({
                "cloth_vertex_ids": np.array(matched_ids, dtype=np.int32),
                "body_vertex_ids": np.array(tri_ids, dtype=np.int32),
                "barycentric": np.array(bary, dtype=np.float32),
                "local_offset": np.array(local, dtype=np.float32),
            })

    # ---- optional settle: hold the first pose so cloth can drape before motion begins
    settle_frames = max(0, round(float(settings.settle_seconds) * fps))
    anim_times = np.arange(len(body_world), dtype=np.float64) / fps
    body_nedo = core.b2n(body_world).astype(np.float32)
    if settle_frames:
        settle = settle_frames / fps
        body_nedo = np.concatenate((body_nedo[:1], body_nedo))
        times = np.concatenate(([0.0], anim_times + settle))
    else:
        times = anim_times

    scene_dir = Path(scene_dir)
    scene_dir.mkdir(parents=True, exist_ok=True)
    np.savez(scene_dir / "garment.npz", **garment)
    np.savez(
        scene_dir / "body.npz",
        vertices=body_nedo,
        timestamps=times.astype(np.float64),
        body_triangles=body_tris.astype(np.int32),
    )

    return {
        "parts": parts,
        "fps": fps,
        "frame_start": f0,
        "frame_end": f1,
        "settle_frames": settle_frames,
        "duration": float(times[-1]),
        "pins": int(len(garment.get("cloth_vertex_ids", []))),
        "body_vertices": int(body_world.shape[1]),
        "body_triangles": int(len(body_tris)),
        "cloth_vertices": int(len(cloth)),
        "cloth_triangles": int(len(garment["triangles"])),
    }


def write_plan(settings: Any, run_dir: Path, meta: dict[str, Any]) -> Path:
    nedo_dir = resolve_setting_path(settings.nedo_dir, fallback_subdir="nedo")
    plan = core.build_nedo_plan(
        nedo_dir=nedo_dir,
        run_dir=run_dir,
        meta=meta,
        preset_key=settings.preset,
        iterations=int(settings.iterations),
        pin_stiffness=float(settings.pin_stiffness),
    )
    path = Path(run_dir) / "plan.yaml"  # Valid JSON is also valid YAML 1.2.
    path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    return path


def validate_nedo_paths(settings: Any) -> tuple[Path, Path, Path]:
    """Validate configured NeDO paths and give Linux-specific guidance if broken."""
    if os.name != "nt" and any(
        core.is_windows_path(p) for p in (settings.python_exe, settings.nedo_dir, settings.weights)
    ):
        raise RuntimeError(
            "Windows paths detected in Setup. Click 'Auto-Detect Linux Paths' under Setup."
        )
    nedo_dir = resolve_setting_path(settings.nedo_dir, fallback_subdir="nedo")
    python_exe = resolve_setting_path(settings.python_exe, fallback_subdir="nedo/.venv/bin/python")
    weights = resolve_setting_path(settings.weights, fallback_subdir=f"nedo/{core.DEFAULT_CHECKPOINT}")
    for label, target in (
        ("NeDO folder", nedo_dir / "infer.py"),
        ("NeDO Python", python_exe),
        ("Weights", weights),
    ):
        if not target.exists():
            raise RuntimeError(f"{label} not found: {target}")
    if os.name != "nt" and not os.access(python_exe, os.X_OK):
        raise RuntimeError(f"NeDO Python is not executable: {python_exe}")
    if not core.venv_has_required_packages(python_exe):
        raise RuntimeError(
            "NeDO Python packages (torch/numpy) are not installed yet. Click 'One-Click Full Setup' to finish installing."
        )
    return nedo_dir, python_exe, weights


def start_nedo(settings: Any, plan_path: Path, run_dir: Path) -> tuple[subprocess.Popen[Any], Any]:
    nedo_dir, python_exe, weights = validate_nedo_paths(settings)
    env = core.build_subprocess_env(
        os.environ,
        python_exe=python_exe,
        blender_root=_blender_install_root(),
    )
    log_path = Path(run_dir) / "nedo.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = open(log_path, "w", encoding="utf-8")

    kwargs: dict[str, Any] = {
        "cwd": str(nedo_dir),
        "stdout": log,
        "stderr": subprocess.STDOUT,
        "env": env,
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    else:
        kwargs["start_new_session"] = True

    try:
        proc = subprocess.Popen(
            [
                str(python_exe),
                "infer.py",
                "--config",
                str(plan_path),
                "--weights",
                str(weights),
                "--output",
                str(Path(run_dir) / "output"),
            ],
            **kwargs,
        )
    except Exception:
        log.close()
        raise
    return proc, log


def terminate_process(proc: subprocess.Popen[Any] | None) -> None:
    """Terminate NeDO and any child GPU/compiler processes cleanly on Linux."""
    if proc is None or proc.poll() is not None:
        return
    if os.name != "nt":
        try:
            pgid = os.getpgid(proc.pid)
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            return
        except OSError:
            proc.terminate()
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except OSError:
                proc.kill()
            proc.wait(timeout=2.0)
    else:
        proc.terminate()
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.kill()


def _pc2_modifier_filepath(pc2_path: Path) -> str:
    if bpy.data.filepath:
        try:
            blend_dir = Path(bpy.data.filepath).resolve().parent
            pc2_resolved = pc2_path.resolve()
            if pc2_resolved.is_relative_to(blend_dir):
                return bpy.path.relpath(str(pc2_resolved))
        except (OSError, ValueError):
            pass
    return str(pc2_path)


def import_result(
    context: bpy.types.Context,
    settings: Any,
    run_dir: Path,
    meta: dict[str, Any],
) -> list[bpy.types.Object]:
    rollout_path = Path(run_dir) / "output" / "rollout.npz"
    if not rollout_path.exists():
        raise RuntimeError(f"Simulation output missing: {rollout_path}")
    with np.load(rollout_path) as rollout:
        raw_positions = rollout["positions"]
        settle_frames = int(meta["settle_frames"])
        if len(raw_positions) <= settle_frames:
            raise RuntimeError(
                f"Rollout has {len(raw_positions)} frames, fewer than settle_frames ({settle_frames})."
            )
        positions = np.array(raw_positions[settle_frames:], copy=True)

    world = core.n2b(positions)
    scene = context.scene
    created: list[bpy.types.Object] = []

    for part in meta["parts"]:
        source = bpy.data.objects.get(part["object"])
        mesh = bpy.data.meshes.get(part["mesh"])
        if mesh is None:
            raise RuntimeError(f"Exported mesh '{part['mesh']}' is missing; run the simulation again.")

        name = part["object"] + core.RESULT_SUFFIX
        old = bpy.data.objects.get(name)
        if old is not None:
            bpy.data.objects.remove(old, do_unlink=True)

        frames = world[:, part["start"] : part["start"] + part["count"]]
        mesh.vertices.foreach_set("co", frames[0].astype(np.float32, copy=False).ravel())
        if len(mesh.polygons) > 0:
            mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), dtype=bool))
        mesh.update()

        ob = bpy.data.objects.new(name, mesh)
        collections = list(source.users_collection) if source is not None and source.users_collection else [scene.collection]
        for coll in collections:
            coll.objects.link(ob)

        pc2 = Path(run_dir) / f"{part['object']}.pc2"
        core.write_pc2(pc2, frames)

        mod = ob.modifiers.new("NeDO Cache", "MESH_CACHE")
        mod.cache_format = "PC2"
        mod.filepath = _pc2_modifier_filepath(pc2)
        mod.frame_start = int(meta["frame_start"])
        mod.forward_axis = "POS_Y"
        mod.up_axis = "POS_Z"

        # Thickness before Smooth: Subdivision stays last for Blender's GPU subdivision.
        if settings.thickness > 0:
            solid = ob.modifiers.new("Thickness", "SOLIDIFY")
            solid.thickness = float(settings.thickness)
            solid.offset = 0.0
        if settings.subdivide:
            sub = ob.modifiers.new("Smooth", "SUBSURF")
            sub.levels = 0
            sub.render_levels = int(settings.subdivide)

        if source is not None and settings.hide_source:
            source.hide_set(True)
            source.hide_render = True
        created.append(ob)

    return created


def check_environment(settings: Any, timeout: float = 30.0) -> tuple[bool, str]:
    """Verify the Linux NeDO Python environment, dependencies, weights, and CUDA GPU."""
    try:
        nedo_dir, python_exe, weights = validate_nedo_paths(settings)
    except RuntimeError as error:
        return False, str(error)

    probe = (
        "import json, sys, torch, triton, warp, scipy, yaml, trimesh, nedo.solver.graph; "
        "ok = bool(torch.cuda.is_available()); "
        "info = {"
        "'ok': ok, "
        "'python': sys.version.split()[0], "
        "'torch': torch.__version__, "
        "'cuda': torch.version.cuda, "
        "'gpu': torch.cuda.get_device_name(0) if ok else None, "
        "'vram_gb': round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1) if ok else 0.0"
        "}; "
        "print(json.dumps(info)); "
        "sys.exit(0 if ok else 2)"
    )
    env = core.build_subprocess_env(
        os.environ,
        python_exe=python_exe,
        blender_root=_blender_install_root(),
    )
    try:
        completed = subprocess.run(
            [str(python_exe), "-c", probe],
            cwd=str(nedo_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, "Environment check timed out after 30s."
    except OSError as error:
        return False, f"Failed to run NeDO Python: {error}"

    stdout_lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    if completed.returncode == 0 and stdout_lines:
        try:
            data = json.loads(stdout_lines[-1])
            return True, (
                f"OK: {data['gpu']} ({data['vram_gb']} GB) | "
                f"Py {data['python']} | Torch {data['torch']} | {weights.name}"
            )
        except (ValueError, KeyError):
            return True, f"OK: NeDO environment ready ({weights.name})"

    if completed.returncode == 2:
        return False, "CUDA GPU not detected by PyTorch. Check your NVIDIA Linux driver."

    detail = (completed.stderr or completed.stdout or "").strip().splitlines()
    summary = detail[-1] if detail else f"exit code {completed.returncode}"
    return False, f"Environment check failed: {summary}"


def simulate_blocking(context: bpy.types.Context, settings: Any):
    """Run the full export -> NeDO -> import pipeline synchronously (for CLI/scripts)."""
    run_dir = cache_root(settings) / time.strftime("run_%Y%m%d_%H%M%S")
    meta = export_scene(context, settings, run_dir / "scene")
    plan = write_plan(settings, run_dir, meta)
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    proc, log = start_nedo(settings, plan, run_dir)
    try:
        code = proc.wait()
    finally:
        log.close()

    result_path = run_dir / "output" / "result.json"
    result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else None
    if code != 0 or result is None or result.get("status") != "complete":
        tail = core.tail_log(run_dir / "nedo.log", max_lines=6)
        hint = f"\n{tail}" if tail else ""
        raise RuntimeError(f"NeDO failed (exit {code}); see {run_dir / 'nedo.log'}{hint}")
    created = import_result(context, settings, run_dir, meta)
    return run_dir, meta, result, created


def start_one_click_setup(settings: Any) -> tuple[subprocess.Popen[Any], Any, Path, Path]:
    """Launch ``setup_worker.py`` in the background to install NeDO automatically on Linux."""
    raw_dir = (getattr(settings, "nedo_dir", "") or "").strip()
    if not raw_dir or (os.name != "nt" and core.is_windows_path(raw_dir)):
        target_dir = Path.home() / "nedo"
    else:
        target_dir = resolve_setting_path(raw_dir, fallback_subdir="nedo")

    cuda_map = {"AUTO": "auto", "CU130": "cu130", "CU126": "cu126"}
    cuda_arg = cuda_map.get(getattr(settings, "cuda_track", "AUTO"), "auto")

    worker_script = Path(__file__).resolve().parent / "setup_worker.py"
    if not worker_script.is_file():
        raise RuntimeError(f"One-Click Setup worker script missing: {worker_script}")

    work_dir = Path(tempfile.gettempdir()) / "nedo_cloth_bridge_setup"
    work_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    log_path = work_dir / f"setup_{stamp}.log"
    status_path = work_dir / f"status_{stamp}.json"

    env = core.build_linux_setup_env(
        os.environ,
        blender_root=_blender_install_root(),
    )
    log = open(log_path, "w", encoding="utf-8")

    kwargs: dict[str, Any] = {
        "stdout": log,
        "stderr": subprocess.STDOUT,
        "env": env,
    }
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    else:
        kwargs["start_new_session"] = True

    try:
        proc = subprocess.Popen(
            [
                sys.executable,
                str(worker_script),
                "--target",
                str(target_dir),
                "--cuda",
                cuda_arg,
                "--status-file",
                str(status_path),
            ],
            **kwargs,
        )
    except Exception:
        log.close()
        raise
    return proc, log, log_path, status_path
