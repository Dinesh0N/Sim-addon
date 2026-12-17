#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Self-contained Linux One-Click Full Setup worker for NeDO Cloth Bridge.

Executed in the background by Blender's ``nedo.one_click_setup`` modal operator
(or directly from the command line) so Linux users can install NeDO, pretrained
weights, uv/Python 3.13 venv, PyTorch CUDA (with bundled Linux Triton), Warp,
and verify their NVIDIA GPU in a single click.

Uses HTTP Range byte-resumable wheel downloads with SHA-256 verification into a
persistent ``.wheelhouse`` directory before installing 100% offline, so dropped
connections (``ConnectionResetError(104, 'Connection reset by peer')``) resume
from the exact byte instead of restarting or failing mid-download.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import re
import shutil
import ssl
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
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
USER_AGENT = "nedo-cloth-bridge/0.4.2"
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
_CONTENT_RANGE_RE = re.compile(r"bytes\s+(\d+)-(\d+)/(\d+|\*)")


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


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _verify_downloaded_file(path: Path, expected_sha256: str | None = None) -> bool:
    """Verify a downloaded file is non-empty, matches SHA-256 (if known), and is a valid zip for .whl."""
    if not path.is_file() or path.stat().st_size == 0:
        return False
    if expected_sha256:
        if _sha256_file(path).lower() != expected_sha256.lower():
            return False
    if path.suffix.lower() == ".whl":
        try:
            if not zipfile.is_zipfile(path):
                return False
        except OSError:
            return False
    return True


def _curl_resume(url: str, part: Path, *, timeout_sec: int = 30) -> bool:
    """Use Linux curl with HTTP/1.1 byte-resume (-C -) as a resilient native fallback."""
    curl = shutil.which("curl")
    if not curl:
        return False
    cmd = [
        curl,
        "-fSL",
        "--http1.1",
        "-C",
        "-",
        "--retry",
        "8",
        "--retry-delay",
        "2",
        "--connect-timeout",
        str(timeout_sec),
        "--speed-limit",
        "1024",
        "--speed-time",
        "30",
        "-A",
        USER_AGENT,
        "-o",
        str(part),
        url,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode == 0 and part.is_file() and part.stat().st_size > 0:
        return True
    # Older curl builds may lack --retry-all-errors; above flags work on all modern Linux distros.
    if res.stderr:
        print(f"curl resume note: {res.stderr.strip().splitlines()[-1]}", flush=True)
    return False


def _download_resumable(
    url: str,
    dest: Path,
    *,
    expected_sha256: str | None = None,
    label: str = "",
    status_file: Path | None = None,
    progress_range: tuple[float, float] = (0.45, 0.80),
    max_attempts: int = 24,
    chunk_size: int = 512 * 1024,
) -> Path:
    """Download a file with HTTP Range byte-resume, SHA-256 verification, and curl fallback.

    Designed to survive repeated ``ConnectionResetError(104, 'Connection reset by peer')``
    drops on multi-hundred-megabyte PyTorch / CUDA wheels without losing progress.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    if _verify_downloaded_file(dest, expected_sha256):
        return dest

    display = label or dest.name
    part = dest.with_name(dest.name + ".part")
    p_start, p_end = progress_range
    ctx = _ssl_context()
    last_err: Exception | None = None
    stalled = 0

    for attempt in range(1, max_attempts + 1):
        offset = part.stat().st_size if part.is_file() else 0
        if offset > 0 and expected_sha256 and _verify_downloaded_file(part, expected_sha256):
            part.replace(dest)
            return dest

        headers = {"User-Agent": USER_AGENT, "Connection": "close"}
        if offset > 0:
            headers["Range"] = f"bytes={offset}-"
        req = urllib.request.Request(url, headers=headers)
        before_bytes = offset

        try:
            with urllib.request.urlopen(req, context=ctx, timeout=60) as resp:
                status_code = getattr(resp, "status", 200)
                content_range = resp.headers.get("Content-Range", "")
                content_len = resp.headers.get("Content-Length")

                if status_code == 206 and offset > 0:
                    mode = "ab"
                    m = _CONTENT_RANGE_RE.search(content_range)
                    total_bytes = int(m.group(3)) if (m and m.group(3).isdigit()) else 0
                    written = offset
                else:
                    mode = "wb"
                    total_bytes = int(content_len) if (content_len and content_len.isdigit()) else 0
                    written = 0

                last_report = time.monotonic()
                with open(part, mode) as out:
                    while True:
                        chunk = resp.read(chunk_size)
                        if not chunk:
                            break
                        out.write(chunk)
                        written += len(chunk)
                        now = time.monotonic()
                        if status_file is not None and (now - last_report) >= 1.5:
                            last_report = now
                            if total_bytes > 0:
                                frac = min(1.0, written / total_bytes)
                                cur_prog = p_start + (p_end - p_start) * frac
                                _write_status(
                                    status_file,
                                    progress=cur_prog,
                                    step=f"Downloading {display} ({written / 1e6:.0f}/{total_bytes / 1e6:.0f} MB)...",
                                )
                            else:
                                _write_status(
                                    status_file,
                                    progress=p_start,
                                    step=f"Downloading {display} ({written / 1e6:.0f} MB)...",
                                )

            if total_bytes > 0 and written < total_bytes:
                raise http.client.IncompleteRead(b"", expected=total_bytes - written)

            if _verify_downloaded_file(part, expected_sha256):
                part.replace(dest)
                return dest

            # Hash or zip check failed: discard corrupted partial file and retry cleanly.
            print(f"Integrity check failed for {display}; restarting download cleanly...", flush=True)
            part.unlink(missing_ok=True)
            last_err = RuntimeError(f"Checksum/zip validation failed for {display}")
            stalled += 1
            time.sleep(min(6.0, 1.5 * stalled))
            continue

        except urllib.error.HTTPError as http_err:
            if http_err.code == 416 and part.is_file():
                if _verify_downloaded_file(part, expected_sha256):
                    part.replace(dest)
                    return dest
                part.unlink(missing_ok=True)
                continue
            last_err = http_err
            stalled += 1
        except (
            ConnectionResetError,
            http.client.IncompleteRead,
            http.client.HTTPException,
            urllib.error.URLError,
            TimeoutError,
            ssl.SSLError,
            OSError,
        ) as net_err:
            last_err = net_err
            after_bytes = part.stat().st_size if part.is_file() else 0
            if after_bytes > before_bytes:
                stalled = 0
                print(
                    f"Connection interrupted for {display} at {after_bytes / 1e6:.1f} MB "
                    f"({net_err}); resuming (attempt {attempt}/{max_attempts})...",
                    flush=True,
                )
                time.sleep(1.0)
                continue
            stalled += 1
            print(
                f"Download error for {display} ({net_err}); retry {attempt}/{max_attempts}...",
                flush=True,
            )

        # After 3 stalled attempts, try native curl HTTP/1.1 byte-resume on the same .part file.
        if stalled >= 3 and stalled % 3 == 0:
            print(f"Trying curl HTTP/1.1 byte-resume for {display}...", flush=True)
            if _curl_resume(url, part) and _verify_downloaded_file(part, expected_sha256):
                part.replace(dest)
                return dest
            if part.is_file() and expected_sha256 and not _verify_downloaded_file(part, expected_sha256):
                # Keep .part if it's still growing; only discard if it's clearly corrupt later.
                pass

        time.sleep(min(8.0, 1.5 * stalled))

    raise RuntimeError(f"Failed to download {display} after {max_attempts} resumable attempts: {last_err}")


def _download_file(url: str, dest: Path) -> None:
    """Download a small/medium file via HTTPS with automatic resume and curl fallback."""
    _download_resumable(url, dest, label=dest.name, max_attempts=8)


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


def _parse_pip_report(report_data: dict[str, Any]) -> list[dict[str, str | None]]:
    """Extract ordered wheel download entries (url, filename, sha256) from ``pip --report`` JSON."""
    entries: list[dict[str, str | None]] = []
    seen_urls: set[str] = set()
    for item in report_data.get("install", []):
        dl = item.get("download_info") or {}
        url = dl.get("url")
        if not url or not isinstance(url, str) or url in seen_urls:
            continue
        seen_urls.add(url)
        parsed = urllib.parse.urlparse(url)
        raw_name = Path(urllib.parse.unquote(parsed.path)).name
        if not raw_name:
            continue
        archive_info = dl.get("archive_info") or {}
        hashes = archive_info.get("hashes") or {}
        sha256 = hashes.get("sha256")
        if not sha256 and isinstance(archive_info.get("hash"), str):
            raw_hash = archive_info["hash"]
            if raw_hash.startswith("sha256="):
                sha256 = raw_hash.split("=", 1)[1]
        meta = item.get("metadata") or {}
        entries.append(
            {
                "name": str(meta.get("name") or raw_name),
                "version": str(meta.get("version") or ""),
                "url": url,
                "filename": raw_name,
                "sha256": str(sha256) if sha256 else None,
            }
        )
    return entries


def _resolve_wheel_manifest(
    *,
    py_exe: Path,
    specs: list[str],
    torch_index: str,
    wheelhouse_dir: Path,
    uv_bin: str | None,
    env: dict[str, str],
    dry_run: bool = False,
) -> list[dict[str, str | None]]:
    """Resolve exact Linux wheel URLs and SHA-256 hashes without downloading payloads yet."""
    report_path = wheelhouse_dir / "wheel_report.json"
    if dry_run:
        print(
            "$ "
            + " ".join(
                [
                    str(py_exe),
                    "-m",
                    "pip",
                    "install",
                    "--dry-run",
                    "--ignore-installed",
                    "--report",
                    str(report_path),
                    *specs,
                    "--index-url",
                    torch_index,
                    "--extra-index-url",
                    PYPI_SIMPLE_URL,
                ]
            ),
            flush=True,
        )
        return []

    _ensure_pip(py_exe, uv_bin, env, dry_run=False)
    wheelhouse_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(py_exe),
        "-m",
        "pip",
        "install",
        "--dry-run",
        "--ignore-installed",
        "--quiet",
        "--retries",
        "5",
        "--timeout",
        "120",
        "--report",
        str(report_path),
        *specs,
        "--index-url",
        torch_index,
        "--extra-index-url",
        PYPI_SIMPLE_URL,
    ]
    last_err: Exception | None = None
    for attempt in range(1, 5):
        try:
            _run(cmd, env=env, dry_run=False)
            data = json.loads(report_path.read_text(encoding="utf-8"))
            wheels = _parse_pip_report(data)
            if wheels:
                return wheels
            raise RuntimeError("pip dry-run report returned no wheels")
        except Exception as err:  # noqa: BLE001
            last_err = err
            print(
                f"Wheel resolution attempt {attempt}/4 failed ({err}); retrying...",
                flush=True,
            )
            time.sleep(2.0 * attempt)
    raise RuntimeError(f"Could not resolve Linux wheels: {last_err}")


def _install_from_wheelhouse(
    *,
    py_exe: Path,
    specs: list[str],
    wheelhouse_dir: Path,
    uv_bin: str | None,
    env: dict[str, str],
    dry_run: bool = False,
) -> None:
    """Install all pre-downloaded, SHA-256-verified wheels 100% offline from local disk."""
    offline_args = ["--no-index", "--find-links", str(wheelhouse_dir), *specs]
    if uv_bin:
        try:
            _run(
                [uv_bin, "pip", "install", "--python", str(py_exe), *offline_args],
                env=env,
                dry_run=dry_run,
            )
            return
        except RuntimeError as uv_err:
            print(f"Offline uv install failed ({uv_err}); installing locally with pip...", flush=True)
    _ensure_pip(py_exe, uv_bin, env, dry_run=dry_run)
    _run([str(py_exe), "-m", "pip", "install", *offline_args], env=env, dry_run=dry_run)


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
    """Fallback direct installer via uv with native-TLS retry and cached pip fallback."""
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
                f"uv install failed for {label} ({first_err}); retrying with native TLS...",
                flush=True,
            )
            _write_status(
                status_file,
                progress=min(0.84, progress + 0.05),
                step=f"Retrying {label} (native TLS)...",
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
) -> tuple[Path, Path]:
    venv_dir = target / ".venv"
    py_exe = venv_dir / "bin" / "python"
    torch_index = f"https://download.pytorch.org/whl/{cuda_track}"
    torch_spec = f"torch=={TORCH_VERSION}+{cuda_track}"
    all_specs = [torch_spec, *NEDO_DEPS]
    wheelhouse_dir = target / ".wheelhouse"

    install_env = core.build_linux_setup_env(os.environ)
    tmp_dir = target / ".setup_tmp"
    if not dry_run:
        tmp_dir.mkdir(parents=True, exist_ok=True)
        install_env["TMPDIR"] = str(tmp_dir)

    try:
        venv_ok = False if dry_run else _is_valid_venv(venv_dir, py_exe)
        if not venv_ok:
            if uv_bin:
                venv_cmd = [uv_bin, "venv", "--seed", "--python", "3.13", str(venv_dir)]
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
            progress=0.35,
            step=f"Resolving Linux wheels for PyTorch {TORCH_VERSION} ({cuda_track}) + NeDO...",
        )

        if dry_run:
            _resolve_wheel_manifest(
                py_exe=py_exe,
                specs=all_specs,
                torch_index=torch_index,
                wheelhouse_dir=wheelhouse_dir,
                uv_bin=uv_bin,
                env=install_env,
                dry_run=True,
            )
            _install_from_wheelhouse(
                py_exe=py_exe,
                specs=all_specs,
                wheelhouse_dir=wheelhouse_dir,
                uv_bin=uv_bin,
                env=install_env,
                dry_run=True,
            )
            return py_exe, wheelhouse_dir

        wheels: list[dict[str, str | None]] = []
        try:
            wheels = _resolve_wheel_manifest(
                py_exe=py_exe,
                specs=all_specs,
                torch_index=torch_index,
                wheelhouse_dir=wheelhouse_dir,
                uv_bin=uv_bin,
                env=install_env,
                dry_run=False,
            )
        except Exception as resolve_err:  # noqa: BLE001
            print(
                f"Resumable wheel manifest unavailable ({resolve_err}); using direct installer fallback...",
                flush=True,
            )

        if wheels:
            total = len(wheels)
            print(
                f"Downloading {total} Linux wheels into {wheelhouse_dir} (byte-resumable on connection reset)...",
                flush=True,
            )
            for idx, entry in enumerate(wheels, start=1):
                w_url = str(entry["url"])
                w_file = wheelhouse_dir / str(entry["filename"])
                w_sha = entry.get("sha256")
                w_name = str(entry.get("name") or w_file.name)
                p0 = 0.40 + 0.40 * ((idx - 1) / max(1, total))
                p1 = 0.40 + 0.40 * (idx / max(1, total))
                if _verify_downloaded_file(w_file, w_sha):
                    print(f"  [{idx}/{total}] Cached: {w_file.name}", flush=True)
                    _write_status(
                        status_file,
                        progress=p1,
                        step=f"Cached wheel {idx}/{total}: {w_name}",
                    )
                    continue
                _write_status(
                    status_file,
                    progress=p0,
                    step=f"Downloading wheel {idx}/{total}: {w_name}...",
                )
                _download_resumable(
                    w_url,
                    w_file,
                    expected_sha256=w_sha,
                    label=f"{idx}/{total} {w_name}",
                    status_file=status_file,
                    progress_range=(p0, p1),
                )

            _write_status(
                status_file,
                progress=0.82,
                step=f"Installing {total} verified wheels offline...",
            )
            _install_from_wheelhouse(
                py_exe=py_exe,
                specs=all_specs,
                wheelhouse_dir=wheelhouse_dir,
                uv_bin=uv_bin,
                env=install_env,
                dry_run=False,
            )
            return py_exe, wheelhouse_dir

        # Direct fallback only if pip --report wasn't supported
        _write_status(
            status_file,
            progress=0.50,
            step=f"Installing PyTorch {TORCH_VERSION} ({cuda_track})...",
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
            dry_run=False,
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
            dry_run=False,
        )
        return py_exe, wheelhouse_dir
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
            progress=0.18,
            step=f"Downloading NeDO ({commit[:7]}) & weights...",
        )
        _download_nedo_source(target, commit, dry_run=dry_run)
        weights = _ensure_weights(target, commit, dry_run=dry_run)

        _write_status(
            status_file,
            progress=0.30,
            step=f"Preparing Python 3.13 environment & resumable wheel downloads ({resolved_cuda})...",
        )
        py_exe, wheelhouse_dir = _setup_venv_and_install(
            target,
            resolved_cuda,
            uv_bin,
            status_file=status_file,
            dry_run=dry_run,
        )

        _write_status(
            status_file,
            progress=0.90,
            step="Verifying PyTorch CUDA, Triton, Warp, and NeDO...",
        )
        gpu_info = _verify_gpu(target, py_exe, weights, dry_run=dry_run)

        cache_dir = target / "cache"
        if not dry_run:
            cache_dir.mkdir(parents=True, exist_ok=True)
            # Clean up cached wheels ONLY after full GPU verification succeeds so
            # interrupted runs can resume instantly without re-downloading.
            if wheelhouse_dir.exists():
                shutil.rmtree(wheelhouse_dir, ignore_errors=True)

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
