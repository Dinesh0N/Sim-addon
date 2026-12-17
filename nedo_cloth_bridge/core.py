# SPDX-License-Identifier: GPL-3.0-or-later
"""Pure, Blender-independent core utilities for NeDO Cloth Bridge (Linux)."""

from __future__ import annotations

import json
import math
import os
import re
import struct
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    import numpy as _np
except ImportError:  # pragma: no cover - Blender always ships NumPy
    _np = None

RESULT_SUFFIX = "_NeDO"
NEDO_DT = 1.0 / 300.0  # Time step the released checkpoint was trained with.
DEFAULT_CHECKPOINT = "checkpoints/2026-12-05.pt"
NEDO_PINNED_COMMIT = "50b39c715a5ccbe2599a58eaea6a425e58de780c"

# Fabric presets taken from the example configs shipped with NeDO.
PRESETS: dict[str, dict[str, dict[str, Any]]] = {
    "COTTON": {  # two-layers.yaml
        "material": {
            "density": 0.25,
            "tri_ke": 15.0,
            "tri_ka": 25.0,
            "edge_ke": 0.0005,
            "friction": 0.7,
            "cloth_friction": 0.8,
        },
        "physics": {
            "body_contact_radius": 0.005,
            "body_contact_stiffness": 2000.0,
        },
        "solver": {
            "query_radius": 0.008,
            "filter_rings": 1,
        },
    },
    "LIGHT": {  # jump.yaml
        "material": {
            "density": 0.2,
            "tri_ke": 12.0,
            "tri_ka": 20.0,
            "edge_ke": 0.0003,
            "friction": 0.3,
            "cloth_friction": 0.5,
        },
        "physics": {
            "body_contact_radius": 0.008,
            "body_contact_stiffness": 2000.0,
        },
        "solver": {
            "query_radius": 0.01,
            "filter_rings": 1,
        },
    },
    "SILK": {  # rumba.yaml
        "material": {
            "density": 0.15,
            "tri_ke": 12.0,
            "tri_ka": 25.0,
            "edge_ke": 0.000004,
            "friction": 0.5,
            "cloth_friction": 0.6,
        },
        "physics": {
            "body_contact_radius": 0.005,
            "body_contact_stiffness": 2000.0,
            "cloth_contact_radius": 0.001,
        },
        "solver": {
            "query_radius": 0.006,
            "filter_rings": 1,
        },
    },
    "STIFF": {  # kick.yaml stretch values, ballet.yaml bending
        "material": {
            "density": 0.25,
            "tri_ke": 22.0,
            "tri_ka": 41.0,
            "edge_ke": 0.0015,
            "friction": 0.8,
            "cloth_friction": 0.8,
        },
        "physics": {
            "body_contact_radius": 0.005,
            "body_contact_stiffness": 2000.0,
        },
        "solver": {
            "query_radius": 0.01,
            "filter_rings": 1,
        },
    },
}

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")
_CUDA_VERSION_RE = re.compile(r"(\d+)\.(\d+)")

# Environment variables that Blender or another active venv may inject and that
# commonly break external PyTorch / CUDA / Triton / Warp subprocesses on Linux.
_STRIP_ENV_KEYS = (
    "PYTHONHOME",
    "PYTHONPATH",
    "PYTHONNOUSERSITE",
    "PYTHONSTARTUP",
    "PYTHONEXECUTABLE",
    "VIRTUAL_ENV",
    "CONDA_PREFIX",
    "CONDA_DEFAULT_ENV",
)


def b2n(p: Any) -> Any:
    """Convert Blender world coordinates (Z-up) to NeDO coordinates (Y-up)."""
    if _np is not None:
        arr = _np.asarray(p)
        return _np.stack((arr[..., 0], arr[..., 2], -arr[..., 1]), axis=-1)
    if isinstance(p, (list, tuple)) and p and isinstance(p[0], (list, tuple)):
        return [b2n(row) for row in p]
    x, y, z = p
    return (float(x), float(z), -float(y))


def n2b(p: Any) -> Any:
    """Convert NeDO coordinates (Y-up) back to Blender world coordinates (Z-up)."""
    if _np is not None:
        arr = _np.asarray(p)
        return _np.stack((arr[..., 0], -arr[..., 2], arr[..., 1]), axis=-1)
    if isinstance(p, (list, tuple)) and p and isinstance(p[0], (list, tuple)):
        return [n2b(row) for row in p]
    x, y, z = p
    return (float(x), -float(z), float(y))


def steps_per_frame(fps: float) -> int:
    """Compute NeDO solver substeps per Blender frame."""
    if fps <= 0:
        raise ValueError(f"FPS must be positive, got {fps}")
    return max(1, round(1.0 / (NEDO_DT * fps)))


def is_windows_path(path_str: str) -> bool:
    """Return True if a stored path looks like a Windows-only filesystem path."""
    s = (path_str or "").strip()
    if not s:
        return False
    if _WINDOWS_DRIVE_RE.match(s):
        return True
    lower = s.lower()
    return "scripts\\python.exe" in lower or "scripts/python.exe" in lower


def _vec_sub(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vec_dot(a: Sequence[float], b: Sequence[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _vec_cross(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _vec_norm(a: Sequence[float]) -> float:
    return math.sqrt(_vec_dot(a, a))


def compute_pin_attachment(
    cloth_point_nedo: Sequence[float],
    closest_point_nedo: Sequence[float],
    tri_verts_nedo: Sequence[Sequence[float]],
    eps: float = 1e-12,
) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    """Compute barycentric weights and triangle-local offset for a pinned vertex.

    Matches the local tangent frame expected by ``nedo.scene.attachment_targets``.
    Returns ``None`` if the target body triangle is degenerate (zero area / zero edge).
    """
    a, b, c = tri_verts_nedo
    v0 = _vec_sub(b, a)
    v1 = _vec_sub(c, a)
    v2 = _vec_sub(closest_point_nedo, a)

    d00 = _vec_dot(v0, v0)
    d01 = _vec_dot(v0, v1)
    d11 = _vec_dot(v1, v1)
    den = d00 * d11 - d01 * d01
    if abs(den) < eps:
        return None

    d20 = _vec_dot(v2, v0)
    d21 = _vec_dot(v2, v1)
    w1 = (d11 * d20 - d01 * d21) / den
    w2 = (d00 * d21 - d01 * d20) / den
    w0 = 1.0 - w1 - w2

    v0_len = math.sqrt(d00)
    if v0_len < eps:
        return None
    first = (v0[0] / v0_len, v0[1] / v0_len, v0[2] / v0_len)

    raw_normal = _vec_cross(v0, v1)
    n_len = _vec_norm(raw_normal)
    if n_len < eps:
        return None
    normal = (raw_normal[0] / n_len, raw_normal[1] / n_len, raw_normal[2] / n_len)
    second = _vec_cross(normal, first)

    point = (
        a[0] * w0 + b[0] * w1 + c[0] * w2,
        a[1] * w0 + b[1] * w1 + c[1] * w2,
        a[2] * w0 + b[2] * w1 + c[2] * w2,
    )
    delta = _vec_sub(cloth_point_nedo, point)
    local_offset = (
        _vec_dot(first, delta),
        _vec_dot(second, delta),
        _vec_dot(normal, delta),
    )
    return (w0, w1, w2), local_offset


def write_pc2(path: Path, frames: Any) -> None:
    """Write a Blender-compatible PointCache2 (.pc2) file.

    ``frames`` must have shape ``(num_frames, num_vertices, 3)``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if _np is not None:
        arr = _np.ascontiguousarray(frames, dtype="<f4")
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise ValueError(f"Expected (F, V, 3) array for PC2, got shape {arr.shape}")
        num_frames, num_verts = int(arr.shape[0]), int(arr.shape[1])
        payload = arr.tobytes()
    else:
        num_frames = len(frames)
        if num_frames == 0:
            raise ValueError("Cannot write an empty PC2 cache (0 frames).")
        num_verts = len(frames[0])
        buf = bytearray()
        pack3 = struct.Struct("<3f").pack
        for frame in frames:
            if len(frame) != num_verts:
                raise ValueError("Inconsistent vertex counts across PC2 frames.")
            for vx, vy, vz in frame:
                buf.extend(pack3(float(vx), float(vy), float(vz)))
        payload = bytes(buf)

    header = struct.pack("<12siiffi", b"POINTCACHE2\0", 1, num_verts, 0.0, 1.0, num_frames)
    with open(path, "wb") as fh:
        fh.write(header)
        fh.write(payload)


def read_pc2_header(path: Path) -> dict[str, Any]:
    """Read and validate the 32-byte header of a PointCache2 (.pc2) file."""
    with open(path, "rb") as fh:
        raw = fh.read(32)
    if len(raw) < 32:
        raise ValueError(f"PC2 file truncated: {path}")
    magic, version, num_verts, start_frame, sample_rate, num_frames = struct.unpack("<12siiffi", raw)
    return {
        "magic": magic,
        "version": version,
        "num_verts": num_verts,
        "start_frame": start_frame,
        "sample_rate": sample_rate,
        "num_frames": num_frames,
    }


def candidate_nedo_dirs(
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
) -> list[Path]:
    """Return prioritized Linux candidate directories for a NeDO checkout."""
    env_map = os.environ if env is None else env
    home_dir = Path.home() if home is None else Path(home)
    xdg_data = Path(os.path.expanduser(env_map.get("XDG_DATA_HOME", str(home_dir / ".local" / "share"))))

    raw_candidates: list[Path] = []
    if env_map.get("NEDO_HOME"):
        raw_candidates.append(Path(os.path.expanduser(env_map["NEDO_HOME"])))
    raw_candidates.extend([
        home_dir / "nedo",
        xdg_data / "nedo",
        home_dir / "nedo-test" / "nedo",
        Path("/opt/nedo"),
    ])

    seen: set[Path] = set()
    ordered: list[Path] = []
    for cand in raw_candidates:
        if cand not in seen:
            seen.add(cand)
            ordered.append(cand)
    return ordered


def _find_venv_python(base: Path, platform_name: str | None = None) -> Path:
    plat = os.name if platform_name is None else platform_name
    if plat == "nt":
        rel_candidates = (".venv/Scripts/python.exe", "venv/Scripts/python.exe")
    else:
        rel_candidates = (".venv/bin/python", ".venv/bin/python3", "venv/bin/python", "venv/bin/python3")
    for rel in rel_candidates:
        cand = base / rel
        if cand.exists():
            return cand
    return base / rel_candidates[0]


def _find_checkpoint(base: Path) -> Path:
    default_pt = base / DEFAULT_CHECKPOINT
    if default_pt.exists():
        return default_pt
    ckpt_dir = base / "checkpoints"
    if ckpt_dir.is_dir():
        pts = sorted(ckpt_dir.glob("*.pt"))
        if pts:
            return pts[0]
    return default_pt


def discover_nedo_installation(
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
    platform_name: str | None = None,
) -> dict[str, str]:
    """Locate NeDO folder, virtual environment Python, and weights on Linux."""
    candidates = candidate_nedo_dirs(env=env, home=home)
    base = next((c for c in candidates if (c / "infer.py").exists()), candidates[0])
    return {
        "nedo_dir": str(base),
        "python_exe": str(_find_venv_python(base, platform_name=platform_name)),
        "weights": str(_find_checkpoint(base)),
    }


def resolve_user_path(
    raw_path: str,
    blend_filepath: str = "",
    tempdir: str = "",
    fallback_subdir: str = "nedo_cache",
) -> Path:
    """Resolve Blender-style ``//`` paths, ``~`` home prefixes, and env vars on Linux."""
    text = (raw_path or "").strip()
    if not text:
        text = f"//{fallback_subdir}"
    if text.startswith("//"):
        rel = text[2:]
        if blend_filepath:
            base = Path(blend_filepath).resolve().parent
            return (base / rel).resolve() if rel else base
        tmp_base = Path(tempdir) if tempdir else Path(tempfile.gettempdir())
        return tmp_base / (rel or fallback_subdir)
    expanded = os.path.expandvars(os.path.expanduser(text))
    return Path(expanded)


def build_nedo_plan(
    nedo_dir: Path,
    run_dir: Path,
    meta: Mapping[str, Any],
    preset_key: str,
    iterations: int,
    pin_stiffness: float,
) -> dict[str, Any]:
    """Build the plan configuration dictionary consumed by NeDO's ``infer.py``."""
    if preset_key not in PRESETS:
        raise ValueError(f"Unknown fabric preset: {preset_key!r}")
    fps = float(meta["fps"])
    n = steps_per_frame(fps)
    preset = PRESETS[preset_key]
    physics = dict(preset["physics"], dt=1.0 / (fps * n))
    solver = dict(preset["solver"], iterations=int(iterations))
    plan: dict[str, Any] = {
        "base_config": (Path(nedo_dir) / "config.yaml").as_posix(),
        "sequence": (Path(run_dir) / "scene").as_posix(),
        "material": dict(preset["material"]),
        "physics": physics,
        "solver": solver,
        "save_stride": n,
        "check_stride": n * max(1, round(fps / 4)),
    }
    if meta.get("pins"):
        plan["attachment_stiffness"] = float(pin_stiffness)
    return plan


def build_subprocess_env(
    base_env: Mapping[str, str],
    python_exe: Path,
    blender_root: Path | None = None,
    platform_name: str | None = None,
) -> dict[str, str]:
    """Create a sanitized Linux environment for running NeDO's Python subprocess.

    Removes Blender-injected Python variables and filters Blender's bundled shared
    library directory out of ``LD_LIBRARY_PATH`` so PyTorch, Triton, Warp, and CUDA
    do not collide with Blender's internal runtime libraries.
    """
    plat = os.name if platform_name is None else platform_name
    env = dict(base_env)
    for key in _STRIP_ENV_KEYS:
        env.pop(key, None)

    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"

    venv_bin = str(Path(python_exe).parent)
    existing_path = env.get("PATH", "")
    path_sep = ";" if plat == "nt" else ":"
    path_parts = [p for p in existing_path.split(path_sep) if p] if existing_path else []
    if venv_bin not in path_parts:
        env["PATH"] = path_sep.join([venv_bin, *path_parts])

    if plat != "nt" and blender_root is not None and env.get("LD_LIBRARY_PATH"):
        root_str = str(Path(blender_root).resolve())
        kept = []
        for entry in env["LD_LIBRARY_PATH"].split(":"):
            if not entry:
                continue
            try:
                resolved = str(Path(entry).resolve())
            except OSError:
                resolved = entry
            if resolved == root_str or resolved.startswith(root_str + os.sep):
                continue
            kept.append(entry)
        if kept:
            env["LD_LIBRARY_PATH"] = ":".join(kept)
        else:
            env.pop("LD_LIBRARY_PATH", None)

    return env


def read_progress(run_dir: Path, duration: float) -> tuple[float, dict[str, Any] | None]:
    """Read normalized simulation progress ``[0.0, 1.0]`` from ``output/metrics.jsonl``."""
    metrics = Path(run_dir) / "output" / "metrics.jsonl"
    if not metrics.exists():
        return 0.0, None
    try:
        lines = [line.strip() for line in metrics.read_text(encoding="utf-8").splitlines() if line.strip()]
        row = json.loads(lines[-1]) if lines else None
    except (OSError, ValueError):
        return 0.0, None
    if not isinstance(row, dict) or "time" not in row:
        return 0.0, None
    return min(1.0, max(0.0, float(row["time"]) / max(float(duration), 1e-6))), row


def tail_log(log_path: Path, max_lines: int = 12) -> str:
    """Return the last non-empty lines from ``nedo.log`` for quick error reporting."""
    path = Path(log_path)
    if not path.exists():
        return ""
    try:
        lines = [line.rstrip() for line in path.read_text(encoding="utf-8", errors="replace").splitlines()]
    except OSError:
        return ""
    non_empty = [line for line in lines if line.strip()]
    return "\n".join(non_empty[-max_lines:])


def select_cuda_wheel_index(driver_cuda_version: str | None) -> str:
    """Select the compatible PyTorch CUDA wheel tag (``cu130`` or ``cu126``) for Linux."""
    if not driver_cuda_version:
        return "cu126"
    match = _CUDA_VERSION_RE.search(driver_cuda_version)
    if not match:
        return "cu126"
    major, minor = int(match.group(1)), int(match.group(2))
    if major > 13 or (major == 13 and minor >= 0):
        return "cu130"
    if major == 12 and minor >= 6:
        return "cu126"
    return "cu126"


_NVIDIA_SMI_CUDA_RE = re.compile(r"CUDA Version:\s*(\d+\.\d+)")


def parse_cuda_from_nvidia_smi(output: str) -> str | None:
    """Extract the driver-supported CUDA version from ``nvidia-smi`` output."""
    match = _NVIDIA_SMI_CUDA_RE.search(output or "")
    return match.group(1) if match else None


def venv_has_required_packages(
    python_exe: Path,
    required: Sequence[str] = ("torch", "numpy"),
) -> bool:
    """Fast filesystem check that core NeDO packages exist in the venv's site-packages.

    Avoids spawning a subprocess inside Blender's UI ``draw()`` loop while still
    catching partial or interrupted installs where ``.venv/bin/python`` exists
    without ``torch`` / ``numpy``.
    """
    py_path = Path(python_exe)
    venv_root = py_path.parent.parent
    site_dirs: list[Path] = []
    for lib_name in ("lib", "lib64"):
        lib_dir = venv_root / lib_name
        if lib_dir.is_dir():
            for py_dir in sorted(lib_dir.glob("python*")):
                sp = py_dir / "site-packages"
                if sp.is_dir():
                    site_dirs.append(sp)
    win_sp = venv_root / "Lib" / "site-packages"
    if win_sp.is_dir():
        site_dirs.append(win_sp)

    if not site_dirs:
        return False
    for pkg in required:
        found = any((sp / pkg).is_dir() or (sp / f"{pkg}.py").is_file() for sp in site_dirs)
        if not found:
            return False
    return True


def is_nedo_ready(
    nedo_dir: str,
    python_exe: str,
    weights: str,
    blend_filepath: str = "",
    platform_name: str | None = None,
) -> bool:
    """Return True when configured Linux NeDO paths exist, are executable, and have core packages."""
    plat = os.name if platform_name is None else platform_name
    if plat != "nt" and any(is_windows_path(p) for p in (nedo_dir, python_exe, weights)):
        return False
    if not (nedo_dir and python_exe and weights):
        return False
    nd = resolve_user_path(nedo_dir, blend_filepath=blend_filepath, fallback_subdir="nedo")
    py = resolve_user_path(python_exe, blend_filepath=blend_filepath, fallback_subdir="nedo/.venv/bin/python")
    wt = resolve_user_path(weights, blend_filepath=blend_filepath, fallback_subdir=f"nedo/{DEFAULT_CHECKPOINT}")
    if not ((nd / "infer.py").is_file() and py.is_file() and wt.is_file()):
        return False
    if plat != "nt" and not os.access(py, os.X_OK):
        return False
    return venv_has_required_packages(py)


_TLS_ENV_KEYS = (
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
)


def _is_inside_root(candidate: str, root_str: str) -> bool:
    try:
        resolved = str(Path(candidate).resolve())
    except OSError:
        resolved = candidate
    return resolved == root_str or resolved.startswith(root_str + os.sep)


def build_linux_setup_env(
    base_env: Mapping[str, str],
    home: Path | None = None,
    blender_root: Path | None = None,
    platform_name: str | None = None,
) -> dict[str, str]:
    """Build a clean Linux environment for One-Click Setup with ~/.local/bin on PATH."""
    plat = os.name if platform_name is None else platform_name
    home_dir = Path.home() if home is None else Path(home)
    env = dict(base_env)
    for key in _STRIP_ENV_KEYS:
        env.pop(key, None)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"

    # Resilient defaults for large (~3.5 GB) PyTorch CUDA wheels on Linux
    env.setdefault("UV_HTTP_TIMEOUT", "600")
    env.setdefault("UV_CONCURRENT_DOWNLOADS", "2")
    env.setdefault("UV_LINK_MODE", "copy")
    env.setdefault("PIP_DEFAULT_TIMEOUT", "300")
    env.setdefault("PIP_RETRIES", "5")
    env.setdefault("PIP_DISABLE_PIP_VERSION_CHECK", "1")

    root_str = str(Path(blender_root).resolve()) if blender_root is not None else None

    if plat != "nt":
        # Remove broken or Blender-internal CA overrides that make uv/pip fail TLS with exit code 2
        for tls_key in _TLS_ENV_KEYS:
            val = env.get(tls_key)
            if not val:
                continue
            if not os.path.exists(val) or (root_str is not None and _is_inside_root(val, root_str)):
                env.pop(tls_key, None)

        extra_bins = [
            str(home_dir / ".local" / "bin"),
            str(home_dir / ".cargo" / "bin"),
            "/usr/local/bin",
            "/usr/bin",
            "/bin",
        ]
        existing = [p for p in env.get("PATH", "").split(":") if p]
        merged: list[str] = []
        for entry in (*extra_bins, *existing):
            if entry and entry not in merged:
                merged.append(entry)
        env["PATH"] = ":".join(merged)

        if root_str is not None and env.get("LD_LIBRARY_PATH"):
            kept = [
                entry
                for entry in env["LD_LIBRARY_PATH"].split(":")
                if entry and not _is_inside_root(entry, root_str)
            ]
            if kept:
                env["LD_LIBRARY_PATH"] = ":".join(kept)
            else:
                env.pop("LD_LIBRARY_PATH", None)
    return env


def read_setup_status(status_path: Path) -> dict[str, Any] | None:
    """Read live JSON progress written by ``setup_worker.py``."""
    path = Path(status_path)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None
