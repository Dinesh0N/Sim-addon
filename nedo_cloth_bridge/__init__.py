# SPDX-License-Identifier: GPL-3.0-or-later
"""NeDO Cloth Bridge — Blender 5.2–5.3 Extension for Linux."""

from __future__ import annotations

from . import core
from .core import PRESETS, RESULT_SUFFIX, b2n, n2b, read_progress, steps_per_frame, write_pc2

try:
    import bpy
except ImportError:  # pragma: no cover - outside Blender runtime
    bpy = None  # type: ignore[assignment]

if bpy is not None:
    from . import operators, pipeline, properties, ui
    from .pipeline import (
        export_scene,
        import_result,
        scene_fps,
        simulate_blocking,
        start_nedo,
        write_plan,
    )

    CLASSES = (
        *properties.CLASSES,
        *operators.CLASSES,
        *ui.CLASSES,
    )

    _register_classes, _unregister_classes = bpy.utils.register_classes_factory(CLASSES)

    def register() -> None:
        _register_classes()
        bpy.types.Scene.nedo = bpy.props.PointerProperty(type=properties.NeDOSettings)

    def unregister() -> None:
        if hasattr(bpy.types.Scene, "nedo"):
            del bpy.types.Scene.nedo
        _unregister_classes()

__all__ = (
    "PRESETS",
    "RESULT_SUFFIX",
    "b2n",
    "n2b",
    "read_progress",
    "steps_per_frame",
    "write_pc2",
    "export_scene",
    "import_result",
    "scene_fps",
    "simulate_blocking",
    "start_nedo",
    "write_plan",
    "register",
    "unregister",
)

if __name__ == "__main__" and bpy is not None:
    register()
