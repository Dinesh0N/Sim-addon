# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender 5.2–5.3 operators for NeDO Cloth Bridge (Linux)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import bpy

from . import core, pipeline


class NEDO_OT_simulate(bpy.types.Operator):
    bl_idname = "nedo.simulate"
    bl_label = "Simulate with NeDO"
    bl_description = "Export body and garments, run NeDO on Linux GPU, and import PC2 mesh caches"

    _timer: Any = None
    _proc: Any = None
    _log: Any = None
    _finished: bool = False

    def execute(self, context: bpy.types.Context):
        settings = context.scene.nedo
        self._finished = False
        self.run_dir = pipeline.cache_root(settings) / time.strftime("run_%Y%m%d_%H%M%S")
        try:
            self.meta = pipeline.export_scene(context, settings, self.run_dir / "scene")
            plan = pipeline.write_plan(settings, self.run_dir, self.meta)
            (self.run_dir / "meta.json").write_text(json.dumps(self.meta, indent=2), encoding="utf-8")
            self._proc, self._log = pipeline.start_nedo(settings, plan, self.run_dir)
        except Exception as error:  # noqa: BLE001 - shown to user in Blender UI
            settings.status = f"Error: {error}"
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}

        settings.last_log_path = str(self.run_dir / "nedo.log")
        m = self.meta
        settings.status = "Starting NeDO..."
        self.report(
            {"INFO"},
            f"NeDO started: {m['cloth_triangles']} cloth tris, {m['body_triangles']} body tris",
        )
        self.started = time.monotonic()
        wm = context.window_manager
        self._timer = wm.event_timer_add(0.5, window=context.window)
        wm.modal_handler_add(self)
        wm.progress_begin(0, 100)
        return {"RUNNING_MODAL"}

    def modal(self, context: bpy.types.Context, event: bpy.types.Event):
        settings = context.scene.nedo
        if event.type == "ESC":
            pipeline.terminate_process(self._proc)
            self._finish(context)
            settings.status = "Cancelled"
            self.report({"INFO"}, "NeDO simulation cancelled")
            return {"CANCELLED"}
        if event.type != "TIMER":
            return {"PASS_THROUGH"}

        progress, _row = core.read_progress(self.run_dir, self.meta["duration"])
        context.window_manager.progress_update(int(progress * 100))
        elapsed = time.monotonic() - self.started
        settings.status = f"Simulating {progress * 100:.0f}% ({elapsed:.0f}s, Esc cancels)"
        if context.screen is not None:
            for area in context.screen.areas:
                area.tag_redraw()

        if self._proc.poll() is None:
            return {"PASS_THROUGH"}

        self._finish(context)
        result_path = self.run_dir / "output" / "result.json"
        result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else None
        if self._proc.returncode != 0 or result is None or result.get("status") != "complete":
            tail = core.tail_log(self.run_dir / "nedo.log", max_lines=3)
            settings.status = "Failed — open nedo.log for details"
            msg = f"NeDO failed; log: {self.run_dir / 'nedo.log'}"
            if tail:
                msg += f" | {tail.splitlines()[-1]}"
            self.report({"ERROR"}, msg)
            return {"CANCELLED"}

        try:
            created = pipeline.import_result(context, settings, self.run_dir, self.meta)
        except Exception as error:  # noqa: BLE001
            settings.status = f"Import failed: {error}"
            self.report({"ERROR"}, str(error))
            return {"CANCELLED"}

        settings.status = f"Done in {result['seconds']:.1f}s: " + ", ".join(o.name for o in created)
        self.report({"INFO"}, settings.status)
        return {"FINISHED"}

    def cancel(self, context: bpy.types.Context) -> None:
        pipeline.terminate_process(self._proc)
        self._finish(context)

    def _finish(self, context: bpy.types.Context) -> None:
        if self._finished:
            return
        self._finished = True
        wm = context.window_manager
        if self._timer is not None:
            wm.event_timer_remove(self._timer)
            self._timer = None
        wm.progress_end()
        if self._log is not None:
            try:
                self._log.close()
            finally:
                self._log = None


class NEDO_OT_add_pin_group(bpy.types.Operator):
    bl_idname = "nedo.add_pin_group"
    bl_label = "Pin Selected Vertices"
    bl_description = "In Edit Mode: add selected garment vertices to the NeDO pin vertex group"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        ob = context.active_object or context.object
        return ob is not None and ob.type == "MESH" and context.mode == "EDIT_MESH"

    def execute(self, context: bpy.types.Context):
        ob = context.active_object or context.object
        name = context.scene.nedo.pin_group or "nedo_pin"
        group = ob.vertex_groups.get(name) or ob.vertex_groups.new(name=name)
        ob.vertex_groups.active_index = group.index
        bpy.ops.object.vertex_group_assign()
        self.report({"INFO"}, f"Pinned selected vertices to '{name}'")
        return {"FINISHED"}


class NEDO_OT_remove_pin_group(bpy.types.Operator):
    bl_idname = "nedo.remove_pin_group"
    bl_label = "Unpin Selected Vertices"
    bl_description = "In Edit Mode: remove selected garment vertices from the NeDO pin vertex group"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        ob = context.active_object or context.object
        return ob is not None and ob.type == "MESH" and context.mode == "EDIT_MESH"

    def execute(self, context: bpy.types.Context):
        ob = context.active_object or context.object
        name = context.scene.nedo.pin_group or "nedo_pin"
        group = ob.vertex_groups.get(name)
        if group is None:
            self.report({"WARNING"}, f"Vertex group '{name}' not found on '{ob.name}'")
            return {"CANCELLED"}
        ob.vertex_groups.active_index = group.index
        bpy.ops.object.vertex_group_remove_from()
        self.report({"INFO"}, f"Unpinned selected vertices from '{name}'")
        return {"FINISHED"}


class NEDO_OT_detect_paths(bpy.types.Operator):
    bl_idname = "nedo.detect_paths"
    bl_label = "Auto-Detect Linux Paths"
    bl_description = "Scan $NEDO_HOME, ~/nedo, ~/.local/share/nedo, and /opt/nedo for NeDO"

    def execute(self, context: bpy.types.Context):
        settings = context.scene.nedo
        detected = core.discover_nedo_installation()
        settings.nedo_dir = detected["nedo_dir"]
        settings.python_exe = detected["python_exe"]
        settings.weights = detected["weights"]
        found = Path(detected["nedo_dir"]).joinpath("infer.py").exists()
        if found:
            settings.env_status = f"Detected NeDO at {detected['nedo_dir']}"
            self.report({"INFO"}, settings.env_status)
        else:
            settings.env_status = f"Set default Linux paths ({detected['nedo_dir']}); run install_nedo.sh"
            self.report({"WARNING"}, settings.env_status)
        return {"FINISHED"}


class NEDO_OT_check_environment(bpy.types.Operator):
    bl_idname = "nedo.check_environment"
    bl_label = "Check Setup & GPU"
    bl_description = "Verify Linux NeDO Python environment, weights, and NVIDIA CUDA GPU availability"

    def execute(self, context: bpy.types.Context):
        settings = context.scene.nedo
        ok, message = pipeline.check_environment(settings)
        settings.env_status = message
        self.report({"INFO" if ok else "ERROR"}, message)
        return {"FINISHED" if ok else "CANCELLED"}


class NEDO_OT_open_log(bpy.types.Operator):
    bl_idname = "nedo.open_log"
    bl_label = "Load Last Log"
    bl_description = "Load the latest nedo.log into Blender's Text Editor"

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        path = context.scene.nedo.last_log_path
        return bool(path) and Path(path).exists()

    def execute(self, context: bpy.types.Context):
        log_path = Path(context.scene.nedo.last_log_path)
        text_name = "nedo.log"
        text = bpy.data.texts.get(text_name) or bpy.data.texts.new(text_name)
        text.clear()
        text.write(log_path.read_text(encoding="utf-8", errors="replace"))
        self.report({"INFO"}, f"Loaded {log_path} into Text Editor ('{text_name}')")
        return {"FINISHED"}


class NEDO_OT_restore_sources(bpy.types.Operator):
    bl_idname = "nedo.restore_sources"
    bl_label = "Show Source Garments"
    bl_description = "Unhide original garment meshes hidden by the last NeDO simulation"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context: bpy.types.Context):
        settings = context.scene.nedo
        garments = pipeline.garment_objects(context, settings)
        restored = 0
        for ob in garments:
            if ob.hide_get() or ob.hide_render:
                ob.hide_set(False)
                ob.hide_render = False
                restored += 1
        self.report({"INFO"}, f"Restored {restored} source garment(s)")
        return {"FINISHED"}


CLASSES = (
    NEDO_OT_simulate,
    NEDO_OT_add_pin_group,
    NEDO_OT_remove_pin_group,
    NEDO_OT_detect_paths,
    NEDO_OT_check_environment,
    NEDO_OT_open_log,
    NEDO_OT_restore_sources,
)
