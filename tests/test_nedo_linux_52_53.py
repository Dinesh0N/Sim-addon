# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit and packaging tests for NeDO Cloth Bridge (Linux, Blender 5.2–5.3).

Run with:
    python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import hashlib
import http.server
import json
import math
import os
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import tomllib
import types
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nedo_cloth_bridge import core, setup_worker  # noqa: E402
from scripts import build_extension  # noqa: E402


class TestCoreMathAndIO(unittest.TestCase):
    def test_coordinate_roundtrip_and_gravity_axis(self):
        pts = [(1.25, -2.5, 0.75), (0.0, 1.0, 0.0), (-0.5, 0.0, 3.0)]
        nedo = core.b2n(pts)
        # Blender +Z (up) must map to NeDO +Y (up); Blender +Y maps to NeDO -Z.
        self.assertEqual(nedo[1], (0.0, 0.0, -1.0))
        self.assertEqual(nedo[2], (-0.5, 3.0, 0.0))
        back = core.n2b(nedo)
        for orig, rec in zip(pts, back):
            for a, b in zip(orig, rec):
                self.assertAlmostEqual(a, b, places=6)

    def test_steps_per_frame(self):
        self.assertEqual(core.steps_per_frame(30.0), 10)
        self.assertEqual(core.steps_per_frame(24.0), 12)
        self.assertEqual(core.steps_per_frame(60.0), 5)
        self.assertEqual(core.steps_per_frame(600.0), 1)
        with self.assertRaises(ValueError):
            core.steps_per_frame(0.0)

    def test_pin_attachment_frame_and_degenerate_guard(self):
        tri = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))
        closest = (0.25, 0.5, 0.0)
        cloth = (0.25, 0.5, 0.02)
        res = core.compute_pin_attachment(cloth, closest, tri)
        self.assertIsNotNone(res)
        w, local = res
        self.assertAlmostEqual(sum(w), 1.0, places=6)
        self.assertAlmostEqual(w[0], 0.25, places=6)
        self.assertAlmostEqual(w[1], 0.25, places=6)
        self.assertAlmostEqual(w[2], 0.5, places=6)
        # Normal of triangle in XY plane is +Z, so +0.02 along Z sits on local[2].
        self.assertAlmostEqual(local[0], 0.0, places=6)
        self.assertAlmostEqual(local[1], 0.0, places=6)
        self.assertAlmostEqual(local[2], 0.02, places=6)

        # Degenerate zero-area triangle must return None instead of raising ZeroDivisionError/NaN.
        degen = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0))
        self.assertIsNone(core.compute_pin_attachment(cloth, closest, degen))

    def test_pc2_write_and_header_validation(self):
        frames = [
            [(0.0, 1.0, 2.0), (3.0, 4.0, 5.0)],
            [(0.5, 1.5, 2.5), (3.5, 4.5, 5.5)],
            [(1.0, 2.0, 3.0), (4.0, 5.0, 6.0)],
        ]
        with tempfile.TemporaryDirectory() as tmp:
            pc2_path = Path(tmp) / "skirt.pc2"
            core.write_pc2(pc2_path, frames)
            header = core.read_pc2_header(pc2_path)
            self.assertEqual(header["magic"], b"POINTCACHE2\0")
            self.assertEqual(header["version"], 1)
            self.assertEqual(header["num_verts"], 2)
            self.assertEqual(header["num_frames"], 3)
            self.assertEqual(pc2_path.stat().st_size, 32 + 3 * 2 * 3 * 4)
            raw = pc2_path.read_bytes()[32:]
            vals = struct.unpack("<18f", raw)
            self.assertTrue(all(math.isfinite(v) for v in vals))
            self.assertAlmostEqual(vals[0], 0.0, places=5)
            self.assertAlmostEqual(vals[-1], 6.0, places=5)


class TestLinuxPathsAndEnv(unittest.TestCase):
    def test_windows_path_detection(self):
        self.assertTrue(core.is_windows_path(r"C:\Users\alice\nedo\.venv\Scripts\python.exe"))
        self.assertTrue(core.is_windows_path("D:/AI/nedo/checkpoints/2026-12-05.pt"))
        self.assertTrue(core.is_windows_path(".venv/Scripts/python.exe"))
        self.assertFalse(core.is_windows_path("/home/alice/nedo/.venv/bin/python"))
        self.assertFalse(core.is_windows_path("~/nedo"))
        self.assertFalse(core.is_windows_path("//nedo_cache"))

    def test_discover_linux_installation_priority(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            custom = root / "custom_nedo"
            (custom / ".venv" / "bin").mkdir(parents=True)
            (custom / "checkpoints").mkdir(parents=True)
            (custom / "infer.py").write_text("# stub\n", encoding="utf-8")
            (custom / ".venv" / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")
            (custom / "checkpoints" / "2026-12-05.pt").write_bytes(b"weights")

            found = core.discover_nedo_installation(
                env={"NEDO_HOME": str(custom)},
                home=root / "home_empty",
                platform_name="posix",
            )
            self.assertEqual(found["nedo_dir"], str(custom))
            self.assertEqual(found["python_exe"], str(custom / ".venv" / "bin" / "python"))
            self.assertEqual(found["weights"], str(custom / "checkpoints" / "2026-12-05.pt"))

    def test_resolve_user_path_variants(self):
        with tempfile.TemporaryDirectory() as tmp:
            blend_file = str(Path(tmp) / "project" / "scene.blend")
            p_rel = core.resolve_user_path("//nedo_cache", blend_filepath=blend_file)
            self.assertEqual(p_rel, (Path(tmp) / "project" / "nedo_cache").resolve())

            p_unsaved = core.resolve_user_path("//nedo_cache", blend_filepath="", tempdir=tmp)
            self.assertEqual(p_unsaved, Path(tmp) / "nedo_cache")

            p_home = core.resolve_user_path("~/nedo")
            self.assertEqual(p_home, Path.home() / "nedo")

    def test_subprocess_env_sanitization_on_linux(self):
        with tempfile.TemporaryDirectory() as tmp:
            blender_root = Path(tmp) / "blender-5.3"
            blender_lib = blender_root / "lib"
            blender_lib.mkdir(parents=True)
            cuda_lib = Path(tmp) / "cuda" / "lib64"
            cuda_lib.mkdir(parents=True)
            py = Path(tmp) / "nedo" / ".venv" / "bin" / "python"

            base = {
                "PATH": "/usr/bin:/bin",
                "PYTHONHOME": "/opt/blender/5.3/python",
                "PYTHONPATH": "/opt/blender/5.3/scripts",
                "VIRTUAL_ENV": "/some/other/venv",
                "LD_LIBRARY_PATH": f"{blender_lib}:{cuda_lib}",
            }
            clean = core.build_subprocess_env(base, py, blender_root=blender_root, platform_name="posix")
            self.assertNotIn("PYTHONHOME", clean)
            self.assertNotIn("PYTHONPATH", clean)
            self.assertNotIn("VIRTUAL_ENV", clean)
            self.assertEqual(clean["PYTHONIOENCODING"], "utf-8")
            self.assertEqual(clean["PYTHONUNBUFFERED"], "1")
            self.assertTrue(clean["PATH"].startswith(str(py.parent) + ":"))
            self.assertEqual(clean["LD_LIBRARY_PATH"], str(cuda_lib))

    def test_build_plan_and_progress_and_tail_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run_1"
            (run_dir / "output").mkdir(parents=True)
            meta = {"fps": 30.0, "pins": 42}
            plan = core.build_nedo_plan(
                nedo_dir=Path("/home/user/nedo"),
                run_dir=run_dir,
                meta=meta,
                preset_key="SILK",
                iterations=15,
                pin_stiffness=1200.0,
            )
            self.assertEqual(plan["save_stride"], 10)
            self.assertEqual(plan["solver"]["iterations"], 15)
            self.assertEqual(plan["attachment_stiffness"], 1200.0)
            self.assertEqual(plan["base_config"], "/home/user/nedo/config.yaml")

            (run_dir / "output" / "metrics.jsonl").write_text(
                json.dumps({"time": 1.0}) + "\n" + json.dumps({"time": 2.5}) + "\n",
                encoding="utf-8",
            )
            prog, row = core.read_progress(run_dir, duration=5.0)
            self.assertAlmostEqual(prog, 0.5, places=6)
            self.assertEqual(row["time"], 2.5)

            log_path = run_dir / "nedo.log"
            log_path.write_text("line 1\n\nline 2\nRuntimeError: boom\n", encoding="utf-8")
            self.assertIn("RuntimeError: boom", core.tail_log(log_path, max_lines=2))

    def test_cuda_wheel_selector_and_nvidia_smi_parser(self):
        self.assertEqual(core.select_cuda_wheel_index("13.0"), "cu130")
        self.assertEqual(core.select_cuda_wheel_index("13.2"), "cu130")
        self.assertEqual(core.select_cuda_wheel_index("12.8"), "cu126")
        self.assertEqual(core.select_cuda_wheel_index("12.6"), "cu126")
        self.assertEqual(core.select_cuda_wheel_index(None), "cu126")
        smi = "| NVIDIA-SMI 580.65.06    Driver Version: 580.65.06    CUDA Version: 13.0     |"
        self.assertEqual(core.parse_cuda_from_nvidia_smi(smi), "13.0")
        self.assertIsNone(core.parse_cuda_from_nvidia_smi("no gpu output"))

    def test_is_nedo_ready_and_setup_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "nedo"
            py = base / ".venv" / "bin" / "python"
            wt = base / "checkpoints" / "2026-12-05.pt"
            py.parent.mkdir(parents=True)
            wt.parent.mkdir(parents=True)
            (base / "infer.py").write_text("# stub\n", encoding="utf-8")
            py.write_text("#!/bin/sh\n", encoding="utf-8")
            wt.write_bytes(b"pt")

            # Not executable yet on POSIX
            py.chmod(0o644)
            self.assertFalse(core.is_nedo_ready(str(base), str(py), str(wt), platform_name="posix"))
            py.chmod(0o755)
            # Executable python without torch/numpy installed must NOT report as ready
            self.assertFalse(core.is_nedo_ready(str(base), str(py), str(wt), platform_name="posix"))
            site_pkgs = base / ".venv" / "lib" / "python3.13" / "site-packages"
            (site_pkgs / "torch").mkdir(parents=True)
            self.assertFalse(core.is_nedo_ready(str(base), str(py), str(wt), platform_name="posix"))
            (site_pkgs / "numpy").mkdir(parents=True)
            self.assertTrue(core.is_nedo_ready(str(base), str(py), str(wt), platform_name="posix"))
            self.assertFalse(
                core.is_nedo_ready(r"C:\Users\a\nedo", r"C:\Users\a\nedo\.venv\Scripts\python.exe", str(wt), platform_name="posix")
            )

            setup_env = core.build_linux_setup_env(
                {
                    "PATH": "/usr/bin",
                    "PYTHONHOME": "/opt/blender/py",
                    "SSL_CERT_FILE": "/nonexistent/blender/cert.pem",
                    "LD_LIBRARY_PATH": f"{tmp}/blender/lib:/usr/local/cuda/lib64",
                },
                home=Path(tmp) / "home",
                blender_root=Path(tmp) / "blender",
                platform_name="posix",
            )
            self.assertNotIn("PYTHONHOME", setup_env)
            self.assertNotIn("SSL_CERT_FILE", setup_env)
            self.assertEqual(setup_env["UV_HTTP_TIMEOUT"], "600")
            self.assertEqual(setup_env["UV_LINK_MODE"], "copy")
            self.assertTrue(setup_env["PATH"].startswith(str(Path(tmp) / "home" / ".local" / "bin")))
            self.assertEqual(setup_env["LD_LIBRARY_PATH"], "/usr/local/cuda/lib64")


class TestExtensionPackagingAndInstaller(unittest.TestCase):
    def test_manifest_valid_for_blender_52_and_53(self):
        manifest_path = ROOT / "nedo_cloth_bridge" / "blender_manifest.toml"
        data = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(data["schema_version"], "1.0.0")
        self.assertEqual(data["id"], "nedo_cloth_bridge")
        self.assertEqual(data["version"], "0.4.2")
        self.assertEqual(data["type"], "add-on")
        self.assertEqual(data["blender_version_min"], "5.2.0")
        self.assertNotIn("blender_version_max", data)
        self.assertIn("SPDX:GPL-3.0-or-later", data["license"])
        self.assertIn("files", data["permissions"])
        self.assertIn("network", data["permissions"])

    def test_build_zip_structure_and_contents(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            zip_path = build_extension.build_zip(
                pkg_dir=ROOT / "nedo_cloth_bridge",
                out_root=out_dir,
                dist_dir=out_dir / "dist",
                public_dir=out_dir / "public",
            )
            self.assertTrue(zip_path.is_file())
            with zipfile.ZipFile(zip_path, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("blender_manifest.toml", names)
                self.assertIn("__init__.py", names)
                self.assertIn("core.py", names)
                self.assertIn("pipeline.py", names)
                self.assertIn("properties.py", names)
                self.assertIn("operators.py", names)
                self.assertIn("setup_worker.py", names)
                self.assertIn("ui.py", names)
                self.assertFalse(any("__pycache__" in n or n.endswith(".pyc") for n in names))

    def test_one_click_setup_worker_dry_run(self):
        worker = ROOT / "nedo_cloth_bridge" / "setup_worker.py"
        self.assertTrue(worker.is_file())
        with tempfile.TemporaryDirectory() as tmp:
            status_file = Path(tmp) / "status.json"
            target_dir = Path(tmp) / "nedo_target"
            res = subprocess.run(
                [
                    sys.executable,
                    str(worker),
                    "--target",
                    str(target_dir),
                    "--cuda",
                    "cu130",
                    "--status-file",
                    str(status_file),
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("https://download.pytorch.org/whl/cu130", res.stdout)
            self.assertIn("https://pypi.org/simple", res.stdout)
            self.assertIn("torch==2.14.1+cu130", res.stdout)
            self.assertNotIn("triton-windows", res.stdout)
            status = core.read_setup_status(status_file)
            self.assertIsNotNone(status)
            self.assertEqual(status["state"], "complete")
            self.assertEqual(status["progress"], 1.0)
            self.assertEqual(status["cuda_track"], "cu130")
            self.assertEqual(status["nedo_dir"], str(target_dir.resolve()))

    def test_setup_worker_error_summary_venv_validation_and_pip_fallback(self):
        summary = setup_worker._extract_error_summary(
            [
                "Using Python 3.13.18 environment at: /home/sap/nedo/.venv",
                "error: Request failed after 3 retries",
                "  cause: invalid peer certificate: UnknownIssuer",
            ],
            returncode=2,
        )
        self.assertIn("Request failed", summary)
        self.assertIn("UnknownIssuer", summary)

        with tempfile.TemporaryDirectory() as tmp:
            broken_venv = Path(tmp) / ".venv"
            broken_py = broken_venv / "bin" / "python"
            broken_py.parent.mkdir(parents=True)
            broken_py.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            broken_py.chmod(0o755)
            # Missing pyvenv.cfg must be treated as invalid so setup recreates it cleanly
            self.assertFalse(setup_worker._is_valid_venv(broken_venv, broken_py))

            # Verify automatic retry (UV_NATIVE_TLS + --no-cache) and fallback to python -m pip
            calls: list[tuple[list[str], dict[str, str] | None]] = []

            def fake_run(cmd, *, cwd=None, env=None, dry_run=False):
                calls.append((list(cmd), dict(env) if env else None))
                if cmd[0] == "/fake/uv":
                    raise RuntimeError("uv failed (exit 2): error: Request failed")

            orig_run = setup_worker._run
            orig_ensure_pip = setup_worker._ensure_pip
            try:
                setup_worker._run = fake_run  # type: ignore[assignment]
                setup_worker._ensure_pip = lambda *a, **kw: None  # type: ignore[assignment]
                setup_worker._install_packages(
                    py_exe=broken_py,
                    packages=("torch==2.14.1+cu130",),
                    uv_bin="/fake/uv",
                    env={"PATH": "/usr/bin"},
                    index_url="https://download.pytorch.org/whl/cu130",
                    extra_index_url="https://pypi.org/simple",
                    label="PyTorch (cu130)",
                )
            finally:
                setup_worker._run = orig_run  # type: ignore[assignment]
                setup_worker._ensure_pip = orig_ensure_pip  # type: ignore[assignment]

            self.assertEqual(len(calls), 3)
            self.assertEqual(calls[0][0][:3], ["/fake/uv", "pip", "install"])
            self.assertIn("--no-cache", calls[1][0])
            self.assertEqual((calls[1][1] or {}).get("UV_NATIVE_TLS"), "true")
            self.assertEqual(calls[2][0][:4], [str(broken_py), "-m", "pip", "install"])
            self.assertIn("--extra-index-url", calls[2][0])

    def test_resumable_wheel_download_recovers_from_midstream_drop(self):
        """Simulate a mid-stream TCP drop and verify HTTP 206 byte-resume + SHA-256 validation."""
        with tempfile.TemporaryDirectory() as tmp:
            src_whl = Path(tmp) / "source.whl"
            with zipfile.ZipFile(src_whl, "w") as zf:
                zf.writestr("demo/__init__.py", "VALUE = 42\n" * 4000)
            payload = src_whl.read_bytes()
            expected_sha = hashlib.sha256(payload).hexdigest()
            cut = len(payload) // 2
            state = {"requests": 0, "saw_range": False}

            class FlakyRangeHandler(http.server.BaseHTTPRequestHandler):
                def do_GET(self):
                    state["requests"] += 1
                    rng = self.headers.get("Range")
                    if rng and rng.startswith("bytes="):
                        state["saw_range"] = True
                        start = int(rng.split("=", 1)[1].split("-", 1)[0])
                        chunk = payload[start:]
                        self.send_response(206)
                        self.send_header("Content-Range", f"bytes {start}-{len(payload) - 1}/{len(payload)}")
                        self.send_header("Content-Length", str(len(chunk)))
                        self.end_headers()
                        self.wfile.write(chunk)
                        return

                    # First request: advertise full Content-Length, send only half, then abruptly drop.
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload[:cut])
                    self.wfile.flush()

                def log_message(self, _fmt, *_args):
                    return

            server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FlakyRangeHandler)
            port = server.server_address[1]
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                dest_whl = Path(tmp) / "wheelhouse" / "torch-2.14.1+cu130-cp313-linux.whl"
                out = setup_worker._download_resumable(
                    f"http://127.0.0.1:{port}/torch-2.14.1%2Bcu130-cp313-linux.whl",
                    dest_whl,
                    expected_sha256=expected_sha,
                    label="torch",
                    chunk_size=4096,
                )
                self.assertEqual(out, dest_whl)
                self.assertTrue(dest_whl.is_file())
                self.assertEqual(dest_whl.read_bytes(), payload)
                self.assertGreaterEqual(state["requests"], 2)
                self.assertTrue(state["saw_range"])
            finally:
                server.shutdown()
                server.server_close()

        parsed = setup_worker._parse_pip_report(
            {
                "install": [
                    {
                        "metadata": {"name": "torch", "version": "2.14.1+cu130"},
                        "download_info": {
                            "url": "https://download-r2.pytorch.org/whl/cu130/torch-2.14.1%2Bcu130-cp313-cp313-manylinux_2_28_x86_64.whl",
                            "archive_info": {"hashes": {"sha256": expected_sha}},
                        },
                    }
                ]
            }
        )
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["filename"], "torch-2.14.1+cu130-cp313-cp313-manylinux_2_28_x86_64.whl")
        self.assertEqual(parsed[0]["sha256"], expected_sha)

    def test_linux_installer_syntax_and_dry_run(self):
        installer = ROOT / "install_nedo.sh"
        self.assertTrue(installer.is_file())
        mode = installer.stat().st_mode
        self.assertTrue(bool(mode & stat.S_IXUSR), "install_nedo.sh should be executable")

        syntax = subprocess.run(["bash", "-n", str(installer)], capture_output=True, text=True, check=False)
        self.assertEqual(syntax.returncode, 0, syntax.stderr)

        dry = subprocess.run(
            ["bash", str(installer), "--dry-run", "--cuda", "cu130", "--target", "/tmp/nedo_dry_test"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(dry.returncode, 0, dry.stderr)
        self.assertIn("https://download.pytorch.org/whl/cu130", dry.stdout)
        self.assertIn("torch==2.14.1", dry.stdout)
        self.assertIn("warp-lang==1.20.0", dry.stdout)
        self.assertNotIn("triton-windows", dry.stdout)

    def test_mocked_bpy_registration_lifecycle(self):
        """Verify register()/unregister() symmetry without requiring Blender binary."""
        registered: list[type] = []

        class _DummyBase:
            pass

        class _DummyScene:
            pass

        bpy_mod = types.ModuleType("bpy")
        bpy_types = types.ModuleType("bpy.types")
        bpy_types.PropertyGroup = _DummyBase
        bpy_types.Operator = _DummyBase
        bpy_types.Panel = _DummyBase
        bpy_types.Object = _DummyBase
        bpy_types.Collection = _DummyBase
        bpy_types.Mesh = _DummyBase
        bpy_types.Scene = _DummyScene
        bpy_types.Context = _DummyBase
        bpy_types.Event = _DummyBase

        bpy_props = types.ModuleType("bpy.props")
        for prop_name in (
            "BoolProperty",
            "EnumProperty",
            "FloatProperty",
            "IntProperty",
            "PointerProperty",
            "StringProperty",
        ):
            setattr(bpy_props, prop_name, lambda **kw: ("PROP", kw))

        bpy_utils = types.ModuleType("bpy.utils")

        def _factory(classes):
            def _reg():
                registered.extend(classes)

            def _unreg():
                for c in reversed(classes):
                    registered.remove(c)

            return _reg, _unreg

        bpy_utils.register_classes_factory = _factory
        bpy_mod.types = bpy_types
        bpy_mod.props = bpy_props
        bpy_mod.utils = bpy_utils

        mathutils_mod = types.ModuleType("mathutils")
        bvhtree_mod = types.ModuleType("mathutils.bvhtree")
        bvhtree_mod.BVHTree = object
        mathutils_mod.bvhtree = bvhtree_mod

        fake_np = types.ModuleType("numpy")

        saved_modules = {}
        injected = {
            "bpy": bpy_mod,
            "bpy.types": bpy_types,
            "bpy.props": bpy_props,
            "bpy.utils": bpy_utils,
            "mathutils": mathutils_mod,
            "mathutils.bvhtree": bvhtree_mod,
        }
        if "numpy" not in sys.modules:
            injected["numpy"] = fake_np

        for key, mod in injected.items():
            saved_modules[key] = sys.modules.get(key)
            sys.modules[key] = mod

        for key in list(sys.modules):
            if key == "nedo_cloth_bridge" or key.startswith("nedo_cloth_bridge."):
                if key != "nedo_cloth_bridge.core":
                    sys.modules.pop(key, None)

        try:
            import nedo_cloth_bridge as ext

            ext.register()
            self.assertTrue(hasattr(bpy_types.Scene, "nedo"))
            self.assertEqual(len(registered), len(ext.CLASSES))
            ext.unregister()
            self.assertFalse(hasattr(bpy_types.Scene, "nedo"))
            self.assertEqual(len(registered), 0)
            # Double register/unregister cycle check
            ext.register()
            ext.unregister()
            self.assertEqual(len(registered), 0)
        finally:
            for key, prev in saved_modules.items():
                if prev is None:
                    sys.modules.pop(key, None)
                else:
                    sys.modules[key] = prev


if __name__ == "__main__":
    unittest.main()
