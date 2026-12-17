# SPDX-License-Identifier: GPL-3.0-or-later
"""Scene properties for NeDO Cloth Bridge (Blender 5.2–5.3, Linux)."""

from __future__ import annotations

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from . import core

_DEFAULTS = core.discover_nedo_installation()


def _poll_mesh_object(_self: NeDOSettings, obj: bpy.types.Object) -> bool:
    return obj is not None and obj.type == "MESH"


class NeDOSettings(bpy.types.PropertyGroup):
    body: PointerProperty(
        name="Body",
        type=bpy.types.Object,
        description="Animated body mesh used as the collider (keep it under ~30K triangles)",
        poll=_poll_mesh_object,
    )
    garment_collection: PointerProperty(
        name="Garments",
        type=bpy.types.Collection,
        description="Collection with garment meshes. Leave empty to use selected mesh objects",
    )
    preset: EnumProperty(
        name="Fabric",
        items=[
            ("COTTON", "Cotton", "Medium cloth (NeDO two-layers example)"),
            ("LIGHT", "Light", "Light, low-friction cloth (NeDO jump example)"),
            ("SILK", "Silk", "Very soft, low bending (NeDO rumba example)"),
            ("STIFF", "Stiff", "Heavier, stiffer fabric"),
        ],
        default="COTTON",
    )
    iterations: IntProperty(
        name="Iterations",
        default=10,
        min=1,
        max=60,
        description="Solver iterations per step: 5 is fastest, 15–20 is more robust for fast motion",
    )
    settle_seconds: FloatProperty(
        name="Settle",
        default=1.0,
        min=0.0,
        max=10.0,
        unit="TIME_ABSOLUTE",
        description="Hold the first pose this long before motion so cloth can drape (not imported)",
    )
    pin_group: StringProperty(
        name="Pin Group",
        default="nedo_pin",
        description="Garment vertex group whose vertices stick to the body (waistbands, straps)",
    )
    pin_stiffness: FloatProperty(
        name="Pin Stiffness",
        default=1000.0,
        min=0.0,
        description="Stiffness of pinned vertex attachments to the nearest body triangle",
    )
    subdivide: IntProperty(
        name="Subdivide Result",
        default=1,
        min=0,
        max=3,
        description="Subdivision level for renders (viewport stays at 0 for fluid playback)",
    )
    thickness: FloatProperty(
        name="Thickness",
        default=0.002,
        min=0.0,
        max=0.05,
        unit="LENGTH",
        description="Solidify modifier thickness added to simulated garments",
    )
    hide_source: BoolProperty(
        name="Hide Source Garments",
        default=True,
        description="Hide the original garment meshes after importing the simulated result",
    )
    python_exe: StringProperty(
        name="NeDO Python",
        subtype="FILE_PATH",
        default=_DEFAULTS["python_exe"],
        description="Path to the Python executable inside NeDO's Linux virtual environment",
    )
    nedo_dir: StringProperty(
        name="NeDO Folder",
        subtype="DIR_PATH",
        default=_DEFAULTS["nedo_dir"],
        description="Folder containing NeDO's infer.py and config.yaml (default: ~/nedo)",
    )
    weights: StringProperty(
        name="Weights",
        subtype="FILE_PATH",
        default=_DEFAULTS["weights"],
        description="Path to a NeDO .pt checkpoint file",
    )
    cache_dir: StringProperty(
        name="Cache",
        subtype="DIR_PATH",
        default="//nedo_cache",
        description="Folder where scene exports, logs, and PC2 point caches are stored",
    )
    cuda_track: EnumProperty(
        name="CUDA Track",
        items=[
            ("AUTO", "Auto (nvidia-smi)", "Detect driver CUDA version automatically via nvidia-smi"),
            ("CU130", "CUDA 13.0+ (cu130)", "Install PyTorch 2.14.1 from the cu130 wheel index"),
            ("CU126", "CUDA 12.6–12.9 (cu126)", "Install PyTorch 2.14.1 from the cu126 wheel index"),
        ],
        default="AUTO",
        description="PyTorch CUDA wheel index used by One-Click Automatic Setup on Linux",
    )
    status: StringProperty(name="Status", default="")
    env_status: StringProperty(name="Environment Status", default="")
    last_log_path: StringProperty(name="Last Log", default="")
    last_setup_log_path: StringProperty(name="Last Setup Log", default="")
    setup_running: BoolProperty(name="Setup Running", default=False, options={"SKIP_SAVE"})


CLASSES = (NeDOSettings,)
