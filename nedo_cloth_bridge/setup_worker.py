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
PYPI_SIMPLE_URL = "https://pypi.org/simple"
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
    req = urllib.request.Request(url, headers={"User-Agent": "nedo-cloth-bridge/0.4.1"})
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


def _extract_error_summary(lines: list[str], returncode: int) -> str:
    """Extract a concise, human-readable failure reason from command output lines."""
    cleaned = [line.strip() for line in lines if line and line.strip()]
    if not cleaned:
        return f"exit status {returncode}"

    priority = [
        line
        for line in cleaned
        if any(
            marker in line.lower()
            for marker in (
                "error:",
                "cause:",
                "caused by:",
                "no space left",
                "timed out",
                "timeout",
                "certificate",
                "permission denied",
                "could not find",
                "no solution found",
                "no virtual environment",
                "failed to fetch",
                "failed to download",
                "connection",
            )
        )
    ]
    chosen = priority[-2:] if priority else cleaned[-2:]
    summary = " | ".join(chosen)
    if len(summary) > 260:
        summary = summary[:257] + "..."
    return summary


def _run(
    cmd: list[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    dry_run: bool = False,
) -> None:
    print("$ " + " ".join(cmd), flush=True)
    if dry_run:
        return
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    tail: list[str] = []
    assert proc.stdout is not None
    for raw_line in proc.stdout:
        line = raw_line.rstrip("\r\n")
        print(line, flush=True)
        if line.strip():
            tail.append(line.strip())
            if len(tail) > 40:
                tail.pop(0)
    returncode = proc.wait()
    if returncode != 0:
        prog = Path(cmd[0]).name if cmd else "command"
        detail = _extract_error_summary(tail, returncode)
        raise RuntimeError(f"{prog} failed (exit {returncode}): {detail}")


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


def _is_valid_venv(venv_dir: Path, py_exe: Path) -> bool:
    """Return True only when the virtual environment exists and runs Python 3.10–3.14."""
    if not (py_exe.is_file() and os.access(py_exe, os.X_OK) and (venv_dir / "pyvenv.cfg").is_file()):
        return False
    try:
        res = subprocess.run(
            [str(py_exe), "-c", "import sys; print(f'{sys.version_info[0]}.{sys.version_info[1]}')"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    if res.returncode != 0:
        return False
    parts = res.stdout.strip().split(".")
    if len(parts) != 2:
        return False
    try:
        major, minor = int(parts[0]), int(parts[1])
    except ValueError:
        return False
    return major == 3 and 10 <= minor <= 14


def _ensure_pip(
    py_exe: Path,
    uv_bin: str | None,
    env: dict[str, str],
    dry_run: bool = False,
) -> None:
    if dry_run:
        return
    probe = subprocess.run(
        [str(py_exe), "-m", "pip", "--version"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if probe.returncode == 0:
        return
    print("Bootstrapping pip inside virtual environment...", flush=True)
    ens = subprocess.run(
        [str(py_exe), "-m", "ensurepip", "--upgrade"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if ens.returncode == 0:
        return
    if uv_bin:
        _run([uv_bin, "pip", "install", "--python", str(py_exe), "pip"], env=env, dry_run=dry_run)
        return
    raise RuntimeError(
        "pip is not available inside the virtual environment and ensurepip failed."
    )


def _install_packages(
    *,
    py_exe: Path,
    packages: tuple[str, ...] | list[str],
    uv_bin: str | None,
    env: dict[str, str],
    index_url: str | None = None,
    extra_index_url: str | None = None,
    status_file: Path | None = None,
    progress: float = 0.5,
    label: str = "packages",
    dry_run: bool = False,
) -> None:
    """Install packages via uv with automatic native-TLS/no-cache retry and pip fallback."""
    pkg_args = list(packages)
    if index_url:
        pkg_args.extend(["--index-url", index_url])
    if extra_index_url:
        pkg_args.extend(["--extra-index-url", extra_index_url])

    if uv_bin:
        try:
            _run([uv_bin, "pip", "install", "--python", str(py_exe), *pkg_args], env=env, dry_run=dry_run)
            return
        except RuntimeError as first_err:
            print(
                f"uv install failed for {label} ({first_err}); retrying with native TLS & fresh cache...",
                flush=True,
            )
            _write_status(
                status_file,
                progress=min(0.84, progress + 0.05),
                step=f"Retrying {label} (native TLS & clean cache)...",
            )
            retry_env = dict(env)
            retry_env["UV_NATIVE_TLS"] = "true"
            retry_env["UV_CONCURRENT_DOWNLOADS"] = "1"
            try:
                _run(
                    [uv_bin, "pip", "install", "--no-cache", "--python", str(py_exe), *pkg_args],
                    env=retry_env,
                    dry_run=dry_run,
                )
                return
            except RuntimeError as second_err:
                print(
                    f"uv retry failed for {label} ({second_err}); falling back to python -m pip...",
                    flush=True,
                )
                _write_status(
                    status_file,
                    progress=min(0.85, progress + 0.10),
                    step=f"Switching to pip fallback for {label}...",
                )
                _ensure_pip(py_exe, uv_bin, env, dry_run=dry_run)
                _run(
                    [
                        str(py_exe),
                        "-m",
                        "pip",
                        "install",
                        "--no-cache-dir",
                        "--retries",
                        "5",
                        "--timeout",
                        "300",
                        *pkg_args,
                    ],
                    env=env,
                    dry_run=dry_run,
                )
                return

    _ensure_pip(py_exe, None, env, dry_run=dry_run)
    _run(
        [
            str(py_exe),
            "-m",
            "pip",
            "install",
            "--no-cache-dir",
            "--retries",
            "5",
            "--timeout",
            "300",
            *pkg_args,
        ],
        env=env,
        dry_run=dry_run,
    )


def _setup_venv_and_install(
    target: Path,
    cuda_track: str,
    uv_bin: str | None,
    status_file: Path | None = None,
    dry_run: bool = False,
) -> Path:
    venv_dir = target / ".venv"
    py_exe = venv_dir / "bin" / "python"
    torch_index = f"https://download.pytorch.org/whl/{cuda_track}"
    torch_spec = f"torch=={TORCH_VERSION}+{cuda_track}"

    install_env = core.build_linux_setup_env(os.environ)
    tmp_dir = target / ".setup_tmp"
    if not dry_run:
        tmp_dir.mkdir(parents=True, exist_ok=True)
        install_env["TMPDIR"] = str(tmp_dir)

    try:
        venv_ok = False if dry_run else _is_valid_venv(venv_dir, py_exe)
        if not venv_ok:
            if uv_bin:
                venv_cmd = [uv_bin, "venv", "--python", "3.13", str(venv_dir)]
                if venv_dir.exists() and not dry_run:
                    venv_cmd.insert(2, "--clear")
                try:
                    _run(venv_cmd, env=install_env, dry_run=dry_run)
                except RuntimeError as venv_err:
                    print(
                        f"uv venv failed ({venv_err}); falling back to system python3 -m venv...",
                        flush=True,
                    )
                    host_py = shutil.which("python3.13") or shutil.which("python3") or sys.executable
                    _run([host_py, "-m", "venv", "--clear", str(venv_dir)], env=install_env, dry_run=dry_run)
            else:
                host_py = shutil.which("python3.13") or shutil.which("python3") or sys.executable
                _run([host_py, "-m", "venv", "--clear", str(venv_dir)], env=install_env, dry_run=dry_run)
        else:
            print(f"Reusing healthy virtual environment at {venv_dir}", flush=True)

        _write_status(
            status_file,
            progress=0.50,
            step=f"Installing PyTorch {TORCH_VERSION} ({cuda_track}, ~3.5 GB)...",
        )
        _install_packages(
            py_exe=py_exe,
            packages=(torch_spec,),
            uv_bin=uv_bin,
            env=install_env,
            index_url=torch_index,
            extra_index_url=PYPI_SIMPLE_URL,
            status_file=status_file,
            progress=0.50,
            label=f"PyTorch ({cuda_track})",
            dry_run=dry_run,
        )

        _write_status(
            status_file,
            progress=0.75,
            step="Installing Warp, NumPy, SciPy, PyYAML, and Trimesh...",
        )
        _install_packages(
            py_exe=py_exe,
            packages=NEDO_DEPS,
            uv_bin=uv_bin,
            env=install_env,
            status_file=status_file,
            progress=0.75,
            label="NeDO dependencies",
            dry_run=dry_run,
        )
        return py_exe
    finally:
        if not dry_run and tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)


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
            progress=0.40,
            step=f"Preparing Python 3.13 environment & PyTorch {TORCH_VERSION} ({resolved_cuda})...",
        )
        py_exe = _setup_venv_and_install(
            target,
            resolved_cuda,
            uv_bin,
            status_file=status_file,
            dry_run=dry_run,
        )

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
