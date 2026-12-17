#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Validate and package the NeDO Cloth Bridge Blender 5.2–5.3 Extension (.zip)."""

from __future__ import annotations

import ast
import fnmatch
import shutil
import sys
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = ROOT / "nedo_cloth_bridge"
DIST_DIR = ROOT / "dist"


def validate_manifest(manifest_path: Path) -> dict:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    data = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    required = (
        "schema_version",
        "id",
        "version",
        "name",
        "tagline",
        "maintainer",
        "type",
        "blender_version_min",
        "license",
    )
    missing = [k for k in required if not data.get(k)]
    if missing:
        raise ValueError(f"blender_manifest.toml missing required keys: {', '.join(missing)}")
    if data["type"] != "add-on":
        raise ValueError(f"Expected extension type 'add-on', got {data['type']!r}")
    perms = data.get("permissions", {})
    if "files" not in perms:
        raise ValueError("blender_manifest.toml must declare [permissions].files")
    if "network" not in perms:
        raise ValueError("blender_manifest.toml must declare [permissions].network for One-Click Setup")
    return data


def _is_excluded(rel_posix: str, patterns: list[str]) -> bool:
    parts = rel_posix.split("/")
    for pat in patterns:
        clean = pat.lstrip("/")
        if clean.endswith("/"):
            dir_name = clean.rstrip("/")
            if dir_name in parts[:-1] or rel_posix.startswith(clean):
                return True
        elif fnmatch.fnmatch(rel_posix, clean) or fnmatch.fnmatch(parts[-1], clean):
            return True
    return False


def build_zip(
    pkg_dir: Path = PKG_DIR,
    out_root: Path = ROOT,
    dist_dir: Path = DIST_DIR,
    public_dir: Path | None = None,
) -> Path:
    manifest = validate_manifest(pkg_dir / "blender_manifest.toml")
    exclude_patterns = list(manifest.get("build", {}).get("paths_exclude_pattern", []))

    files_to_pack: list[tuple[Path, str]] = []
    for path in sorted(pkg_dir.rglob("*")):
        if path.is_dir():
            continue
        rel = path.relative_to(pkg_dir).as_posix()
        if "__pycache__" in path.parts or _is_excluded(rel, exclude_patterns):
            continue
        if path.suffix == ".py":
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        files_to_pack.append((path, rel))

    if not any(rel == "__init__.py" for _, rel in files_to_pack):
        raise RuntimeError("Extension package is missing __init__.py")

    zip_name = f"{manifest['id']}-{manifest['version']}.zip"
    for stale in out_root.glob(f"{manifest['id']}-*.zip"):
        if stale.name != zip_name:
            stale.unlink()

    zip_path = out_root / zip_name
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for src, arcname in files_to_pack:
            info = zipfile.ZipInfo(arcname, date_time=(2026, 12, 16, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, src.read_bytes())

    dist_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(zip_path, dist_dir / zip_name)

    target_public = (out_root / "public") if public_dir is None else public_dir
    if target_public.is_dir():
        for stale in target_public.glob(f"{manifest['id']}-*.zip"):
            if stale.name != zip_name:
                stale.unlink()
        shutil.copy2(zip_path, target_public / zip_name)

    print(f"Built {zip_path.name} ({len(files_to_pack)} files, {zip_path.stat().st_size} bytes)")
    return zip_path


if __name__ == "__main__":
    try:
        build_zip()
    except Exception as exc:
        print(f"Build failed: {exc}", file=sys.stderr)
        sys.exit(1)
