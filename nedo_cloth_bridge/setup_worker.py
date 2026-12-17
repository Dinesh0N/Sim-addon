#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Self-contained Linux One-Click Full Setup worker for NeDO Cloth Bridge.

Executed in the background by Blender's ``nedo.one_click_setup`` modal operator
(or directly from the command line) so Linux users can install NeDO, pretrained
weights, uv/Python 3.13 venv, PyTorch CUDA (with bundled Linux Triton), Warp,
and verify their NVIDIA GPU in a single click.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import ssl
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

# Support running both as a standalone script (inside Blender extension folder)
# and as a package module (nedo_cloth_bridge.setup_worker).
try:
    from . import core
except ImportError:  # pragma: no cover - invoked as standalone script
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import core  # type: ignore[no-redef]

NEDO_REPO = "https://github.com/zhojyu/nedo.git"
NEDO_ARCHIVE_TMPL = "https://github.com/zhojyu/nedo/archive/{commit}.tar.gz"
NEDO_RAW_WEIGHTS_TMPL = "https://raw.githubusercontent.com/zhojyu/nedo/{commit}/{rel}"
UV_INSTALL_URL = "https://astral.sh/uv/install.sh"
TORCH_VERSION = "2.14.1"
MIN_WEIGHTS_BYTES = 100_000
NEDO_DEPS = (
    "numpy==2.5.5",
    "scipy==1.18.1",
    "PyYAML==6.0.4",
    "warp-lang==1.20.0",
    "trimesh==5.2.4",
)
_LINUX_CA_BUNDLES = (
    "/etc/ssl/certs/ca-certificates.crt",
    "/etc/pki/tls/certs/ca-bundle.crt",
    "/etc/ssl/ca-bundle.pem",
)


def _ssl_context() -> ssl.SSLContext:
    """Create an SSL context that works reliably inside Blender's bundled Linux Python."""
    try:
        import certifi  # type: ignore[import-not-found]

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:  # noqa: BLE001
        pass
    for cafile in _LINUX_CA_BUNDLES:
        if os.path.isfile(cafile):
            return ssl.create_default_context(cafile=cafile)
    return ssl.create_default_context()


def _download_file(url: str, dest: Path) -> None:
    """Download a file via HTTPS using urllib (with Linux CA bundle) or curl fallback."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "nedo-cloth-bridge/0.4.0"})
    try:
        with urllib.request.urlopen(req, context=_ssl_context(), timeout=120) as resp:
            with open(dest, "wb") as out:
                shutil.copyfileobj(resp, out)
        return
    except Exception as first_err:  # noqa: BLE001
        curl = shutil.which("curl")
        if curl:
            res = subprocess.run(
                [curl, "-fsSL", "-o", str(dest), url],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode == 0 and dest.is_file():
                return
        raise RuntimeError(f"Failed to download {url}: {first_err}") from first_err


def _write_status(
    status_file: Path | None,
    *,
    progress: float,
    step: str,
    state: str = "running",
    extra: dict[str, Any] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "state": state,
        "progress": max(0.0, min(1.0, float(progress))),
        "step": step,
    }
    if extra:
        payload.update(extra)
    print(f"[{int(payload['progress'] * 100):3d}%] {step}", flush=True)
    if status_file is None:
        return
    status_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = status_file.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(status_file)


def _detect_cuda_track(requested: str) -> tuple[str, str | None]:
    req = (requested or "auto").lower()
    if req in ("cu130", "cu126"):
        return req, None
    smi = shutil.which("nvidia-smi")
    if smi:
        res = subprocess.run([smi], capture_output=True, text=True, check=False)
        detected = core.parse_cuda_from_nvidia_smi(res.stdout)
        return core.select_cuda_wheel_index(detected), detected
    return "cu126", None


def _run(cmd: list[str], *, cwd: Path | None = None, dry_run: bool = False) -> None:
    print("$ " + " ".join(cmd), flush=True)
    if dry_run:
        return
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def _locate_uv() -> str | None:
    for cand in (
        shutil.which("uv"),
        str(Path.home() / ".local" / "bin" / "uv"),
        str(Path.home() / ".cargo" / "bin" / "uv"),
    ):
        if cand and Path(cand).is_file() and os.access(cand, os.X_OK):
            return cand
    return None


def _find_or_install_uv(dry_run: bool = False) -> str | None:
    existing = _locate_uv()
    if existing:
        return existing

    if dry_run:
        print(f"[dry-run] Would install uv from {UV_INSTALL_URL}", flush=True)
        return "uv"

    sh_bin = shutil.which("sh")
    if sh_bin:
        print(f"Installing uv from {UV_INSTALL_URL}...", flush=True)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                installer = Path(tmp) / "uv_install.sh"
                _download_file(UV_INSTALL_URL, installer)
                res = subprocess.run([sh_bin, str(installer)], check=False)
                if res.returncode == 0:
                    found = _locate_uv()
                    if found:
                        return found
        except Exception as err:  # noqa: BLE001
            print(f"uv install skipped ({err}); falling back to python3 venv + pip.", flush=True)
    return None


def _extract_github_archive(target: Path, commit: str, dry_run: bool = False) -> None:
    archive_url = NEDO_ARCHIVE_TMPL.format(commit=commit)
    print(f"Downloading NeDO archive {archive_url}", flush=True)
    if dry_run:
        return

    target.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tar_path = Path(tmp) / "nedo.tar.gz"
        _download_file(archive_url, tar_path)
        with tarfile.open(tar_path, "r:gz") as tf:
            members = tf.getmembers()
            top_prefix = members[0].name.split("/")[0] + "/" if members else ""
            target_resolved = target.resolve()
            for member in members:
                if not member.name.startswith(top_prefix):
                    continue
                rel = member.name[len(top_prefix) :]
                if not rel:
                    continue
                dest = (target / rel).resolve()
                if not dest.is_relative_to(target_resolved):
                    raise RuntimeError(f"Unsafe archive path rejected: {member.name}")
                if member.isdir():
                    dest.mkdir(parents=True, exist_ok=True)
                elif member.isfile():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    src = tf.extractfile(member)
                    if src is not None:
                        with src, open(dest, "wb") as out:
                            shutil.copyfileobj(src, out)


def _download_nedo_source(target: Path, commit: str, dry_run: bool = False) -> None:
    if (target / "infer.py").is_file():
        print(f"Existing NeDO checkout found at {target}; keeping it.", flush=True)
        return

    git = shutil.which("git")
    # Use git clone only when target does not exist or is an empty directory;
    # if a partial folder already exists (e.g. after an interrupted run), extract
    # cleanly from the exact GitHub commit archive so re-running never fails.
    target_is_nonempty = target.exists() and any(target.iterdir())
    if git and not target_is_nonempty:
        _run([git, "clone", NEDO_REPO, str(target)], dry_run=dry_run)
        _run(
            [git, "-C", str(target), "-c", "advice.detachedHead=false", "checkout", commit],
            dry_run=dry_run,
        )
        return

    _extract_github_archive(target, commit, dry_run=dry_run)


def _ensure_weights(target: Path, commit: str, dry_run: bool = False) -> Path:
    weights = target / core.DEFAULT_CHECKPOINT
    if weights.is_file() and weights.stat().st_size >= MIN_WEIGHTS_BYTES:
        return weights
    url = NEDO_RAW_WEIGHTS_TMPL.format(commit=commit, rel=core.DEFAULT_CHECKPOINT)
    print(f"Downloading checkpoint {url} -> {weights}", flush=True)
    if not dry_run:
        _download_file(url, weights)
    return weights


def _setup_venv_and_install(
    target: Path,
    cuda_track: str,
    uv_bin: str | None,
    dry_run: bool = False,
) -> Path:
    venv_dir = target / ".venv"
    py_exe = venv_dir / "bin" / "python"
    torch_index = f"https://download.pytorch.org/whl/{cuda_track}"

    if uv_bin:
        if not py_exe.is_file():
            _run([uv_bin, "venv", "--python", "3.13", str(venv_dir)], dry_run=dry_run)
        _run(
            [
                uv_bin,
                "pip",
                "install",
                "--python",
                str(py_exe),
                f"torch=={TORCH_VERSION}",
                "--index-url",
                torch_index,
            ],
            dry_run=dry_run,
        )
        _run([uv_bin, "pip", "install", "--python", str(py_exe), *NEDO_DEPS], dry_run=dry_run)
        return py_exe

    # Fallback when uv is unavailable: use system python3.13 / python3 -m venv + pip
    host_py = shutil.which("python3.13") or shutil.which("python3") or sys.executable
    if not py_exe.is_file():
        _run([host_py, "-m", "venv", str(venv_dir)], dry_run=dry_run)
    _run(
        [
            str(py_exe),
            "-m",
            "pip",
            "install",
            "--upgrade",
            f"torch=={TORCH_VERSION}",
            "--index-url",
            torch_index,
        ],
        dry_run=dry_run,
    )
    _run([str(py_exe), "-m", "pip", "install", *NEDO_DEPS], dry_run=dry_run)
    return py_exe


def _verify_gpu(target: Path, py_exe: Path, weights: Path, dry_run: bool = False) -> dict[str, Any]:
    if dry_run:
        return {
            "ok": True,
            "gpu": "Dry-Run NVIDIA GPU",
            "vram_gb": 0.0,
            "torch": TORCH_VERSION,
            "cuda": "dry-run",
            "python": "3.13",
        }
    if not weights.is_file():
        raise RuntimeError(f"Pretrained weights missing: {weights}")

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
    env = core.build_subprocess_env(os.environ, python_exe=py_exe)
    res = subprocess.run(
        [str(py_exe), "-c", probe],
        cwd=str(target),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.stdout:
        print(res.stdout.strip(), flush=True)
    if res.stderr:
        print(res.stderr.strip(), flush=True)
    if res.returncode == 2:
        raise RuntimeError(
            "PyTorch installed, but no CUDA GPU was detected. Update your NVIDIA Linux driver."
        )
    if res.returncode != 0:
        raise RuntimeError(f"Verification failed (exit {res.returncode}).")
    lines = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    return json.loads(lines[-1])


def run_setup(
    *,
    target_dir: Path,
    cuda_track: str = "auto",
    commit: str = core.NEDO_PINNED_COMMIT,
    status_file: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    target = Path(os.path.expandvars(os.path.expanduser(str(target_dir)))).resolve()
    try:
        _write_status(status_file, progress=0.05, step="Checking NVIDIA driver and Linux tools...")
        resolved_cuda, driver_cuda = _detect_cuda_track(cuda_track)
        uv_bin = _find_or_install_uv(dry_run=dry_run)
        installer_mode = "uv" if uv_bin else "python3 venv + pip"
        print(
            f"Target: {target} | CUDA track: {resolved_cuda} "
            f"(driver: {driver_cuda or 'unknown'}) | Installer: {installer_mode}",
            flush=True,
        )

        _write_status(
            status_file,
            progress=0.20,
            step=f"Downloading NeDO ({commit[:7]}) & weights...",
        )
        _download_nedo_source(target, commit, dry_run=dry_run)
        weights = _ensure_weights(target, commit, dry_run=dry_run)

        _write_status(
            status_file,
            progress=0.45,
            step=f"Installing Python 3.13 + PyTorch {TORCH_VERSION} ({resolved_cuda})...",
        )
        py_exe = _setup_venv_and_install(target, resolved_cuda, uv_bin, dry_run=dry_run)

        _write_status(
            status_file,
            progress=0.88,
            step="Verifying PyTorch CUDA, Triton, Warp, and NeDO...",
        )
        gpu_info = _verify_gpu(target, py_exe, weights, dry_run=dry_run)

        cache_dir = target / "cache"
        if not dry_run:
            cache_dir.mkdir(parents=True, exist_ok=True)

        result = {
            "nedo_dir": str(target),
            "python_exe": str(py_exe),
            "weights": str(weights),
            "cache_dir": str(cache_dir),
            "cuda_track": resolved_cuda,
            "gpu_info": gpu_info,
        }
        summary = (
            f"Ready: {gpu_info['gpu']} ({gpu_info['vram_gb']} GB) | "
            f"Torch {gpu_info['torch']} | {weights.name}"
        )
        _write_status(
            status_file,
            progress=1.0,
            step=summary,
            state="complete",
            extra=result,
        )
        return result
    except Exception as error:  # noqa: BLE001
        _write_status(
            status_file,
            progress=1.0,
            step=f"Setup failed: {error}",
            state="failed",
            extra={"error": str(error)},
        )
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="One-Click Full Linux Setup for NeDO Cloth Bridge")
    parser.add_argument(
        "--target", default=str(Path.home() / "nedo"), help="Install directory (default: ~/nedo)"
    )
    parser.add_argument(
        "--cuda",
        default="auto",
        choices=("auto", "cu130", "cu126"),
        help="PyTorch CUDA wheel track",
    )
    parser.add_argument("--commit", default=core.NEDO_PINNED_COMMIT, help="Pinned NeDO git commit")
    parser.add_argument("--status-file", type=Path, default=None, help="JSON progress file for Blender UI")
    parser.add_argument(
        "--dry-run", action="store_true", help="Print planned commands without modifying disk"
    )
    args = parser.parse_args(argv)
    try:
        run_setup(
            target_dir=Path(args.target),
            cuda_track=args.cuda,
            commit=args.commit,
            status_file=args.status_file,
            dry_run=args.dry_run,
        )
    except Exception as error:
        print(f"ERROR: {error}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
