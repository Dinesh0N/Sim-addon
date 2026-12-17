# SPDX-License-Identifier: GPL-3.0-or-later
"""3D Viewport sidebar UI panels for NeDO Cloth Bridge (Blender 5.2–5.3, Linux)."""

from __future__ import annotations

import os
from pathlib import Path

import bpy

from . import core, pipeline


class NEDO_PT_panel(bpy.types.Panel):
    bl_label = "NeDO Cloth"
    bl_idname = "NEDO_PT_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "NeDO"

    def draw(self, context: bpy.types.Context) -> None:
        s = context.scene.nedo
        layout = self.layout

        ready = core.is_nedo_ready(
            s.nedo_dir,
            s.python_exe,
            s.weights,
            blend_filepath=bpy.data.filepath,
        )

        # Prominent first-run One-Click Full Setup banner when NeDO is not ready yet
        if not ready or s.setup_running:
            setup_box = layout.box()
            if s.setup_running:
                setup_box.label(text="Installing NeDO (Linux)...", icon="SORTTIME")
            else:
                setup_box.label(text="NeDO Setup Required", icon="INFO")
                setup_box.label(text="Installs NeDO, weights, Python 3.13 & CUDA")
            setup_box.prop(s, "cuda_track")
            btn_col = setup_box.column(align=True)
            btn_col.scale_y = 1.4
            btn_col.operator(
                "nedo.one_click_setup",
                text="Installing... (Esc cancels)" if s.setup_running else "One-Click Full Setup",
                icon="IMPORT",
            )
            if s.env_status:
                setup_box.label(text=s.env_status)
            if s.last_setup_log_path and Path(s.last_setup_log_path).exists():
                setup_box.operator("nedo.open_setup_log", icon="TEXT")
            layout.separator()

        col = layout.column()
        col.prop(s, "body")
        col.prop(s, "garment_collection")
        col.separator()

        col.prop(s, "preset")
        col.prop(s, "iterations")
        col.prop(s, "settle_seconds")
        col.prop(s, "pin_group")
        col.prop(s, "pin_stiffness")

        pin_row = col.row(align=True)
        pin_row.operator("nedo.add_pin_group", text="Pin Selected", icon="PINNED")
        pin_row.operator("nedo.remove_pin_group", text="Unpin", icon="UNPINNED")

        col.separator()
        col.prop(s, "subdivide")
        col.prop(s, "thickness")
        col.prop(s, "hide_source")
        col.separator()

        scene = context.scene
        fps = pipeline.scene_fps(scene)
        col.label(text=f"Frames {scene.frame_start}–{scene.frame_end} @ {fps:g} fps")

        action_col = col.column(align=True)
        action_col.scale_y = 1.25
        action_col.enabled = not s.setup_running
        action_col.operator("nedo.simulate", icon="MOD_CLOTH")

        util_row = col.row(align=True)
        util_row.operator("nedo.restore_sources", icon="HIDE_OFF")
        if s.last_log_path and Path(s.last_log_path).exists():
            util_row.operator("nedo.open_log", icon="TEXT")

        if s.status:
            box = layout.box()
            box.label(text=s.status)


class NEDO_PT_setup_panel(bpy.types.Panel):
    bl_label = "Setup (Linux)"
    bl_idname = "NEDO_PT_setup_panel"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "NeDO"
    bl_parent_id = "NEDO_PT_panel"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context: bpy.types.Context) -> None:
        s = context.scene.nedo
        layout = self.layout

        if os.name != "nt" and any(
            core.is_windows_path(p) for p in (s.python_exe, s.nedo_dir, s.weights)
        ):
            warn = layout.box()
            warn.label(text="Windows paths detected from .blend", icon="ERROR")
            warn.operator("nedo.detect_paths", icon="FILE_REFRESH")

        one_click = layout.column(align=True)
        one_click.prop(s, "cuda_track")
        one_click_btn = one_click.column(align=True)
        one_click_btn.scale_y = 1.3
        one_click_btn.operator(
            "nedo.one_click_setup",
            text="Installing... (Esc cancels)" if s.setup_running else "One-Click Full Setup",
            icon="IMPORT",
        )

        row = layout.row(align=True)
        row.operator("nedo.detect_paths", text="Auto-Detect", icon="FILE_REFRESH")
        row.operator("nedo.check_environment", text="Check GPU", icon="CHECKMARK")
        if s.last_setup_log_path and Path(s.last_setup_log_path).exists():
            row.operator("nedo.open_setup_log", text="Setup Log", icon="TEXT")

        col = layout.column()
        col.prop(s, "python_exe")
        col.prop(s, "nedo_dir")
        col.prop(s, "weights")
        col.prop(s, "cache_dir")

        if s.env_status:
            status_box = layout.box()
            status_box.label(text=s.env_status)


CLASSES = (
    NEDO_PT_panel,
    NEDO_PT_setup_panel,
)
