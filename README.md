# NeDO Cloth Bridge — Blender 5.2 & 5.3 Extension for Linux

A Linux-native **Blender 5.2 & 5.3 Extension** (`nedo_cloth_bridge`) adapted from [PixelArtistry/PixelArtistry-NeDO-Blender](https://github.com/pixelartistry/PixelArtistry-NeDO-Blender) for running the **NeDO (Neural Deformable Optimizer)** GPU cloth solver directly from Blender's 3D Viewport.

Pick an animated body mesh, pick your garment collection, click **Simulate with NeDO**, and the simulated garments come back into Blender as smooth, real-time PC2 mesh caches.

![Included demo scene: a skirt on a swaying, spinning dress form simulated with NeDO](images/demo.jpg)

NeDO is the work of Jingyu Zhou, Chenyang Zhou, Junjie Cao, Miles Macklin, and Anka He Chen ([project page](https://zhoujingyu.com/nedo/), [paper](https://zhoujingyu.com/nedo.pdf)). This repository contains the Linux Blender 5.2/5.3 extension, Linux CUDA installer, demo scene, and test suite.

> **Important License Notice (Pretrained Weights)**
> The pretrained NeDO weights (`checkpoints/2026-12-05.pt`) are for **non-commercial / research use only** (per the [NeDO author](https://github.com/zhojyu/nedo/issues/3)). The NeDO code itself is Apache 2.0, and the [training code](https://github.com/zhojyu/nedo#training) is available if you want to train your own weights on commercially licensed data.

## What Changed for Linux & Blender 5.2 / 5.3

- **One-Click Full Setup Inside Blender**: Install the extension zip and click **One-Click Full Setup** directly in `View3D → Sidebar (N) → NeDO` — no terminal required. Runs non-blocking in the background with live progress (`Esc` cancels cleanly), auto-detects NVIDIA CUDA (`cu130` vs `cu126`), installs `uv` (with automatic native-TLS/no-cache retry and `python -m pip` fallback), downloads NeDO + pretrained weights (`git` or direct GitHub archive fallback), installs Linux PyTorch 2.14.1 (bundled Linux Triton) + Warp + dependencies, verifies your GPU, and fills all Setup paths automatically.
- **Official Blender 5.2–5.3 Extension Format**: Packaged with `blender_manifest.toml` (`blender_version_min = "5.2.0"`, SPDX license, explicit `[permissions]` for `files` and `network`) and pre-built `nedo_cloth_bridge-0.4.1.zip`.
- **Optional CLI Linux Installer (`install_nedo.sh`)**: Replaces Windows `Install_NeDO.bat` and `triton-windows` for headless or scripted server setups.
- **Linux Subprocess Isolation & Process-Group Cleanup**: Sanitizes Blender-injected `PYTHONHOME`, `PYTHONPATH`, `VIRTUAL_ENV`, and Blender's bundled `LD_LIBRARY_PATH` entries so PyTorch/CUDA/Triton/Warp never conflict with Blender's libraries, and terminates the entire POSIX process group cleanly on `Esc` cancel (no orphan GPU workers holding VRAM).
- **Cross-Platform `.blend` Safety**: Detects Windows paths stored in `.blend` files (e.g. `C:\Users\...\Scripts\python.exe`) and offers one-click **Auto-Detect Linux Paths** (`$NEDO_HOME`, `~/nedo`, `~/.local/share/nedo`, `/opt/nedo`) plus an in-Blender **Check GPU** diagnostic and **Load Last Log / Setup Log** viewer.
- **Pin Attachment & Export Fixes**: Fixes pinned vertex ID misalignment when a vertex fails BVH lookup, guards against degenerate zero-area body triangles, restores timeline frames in `finally`, and uses fast Blender 5.x `foreach_set("use_smooth", ...)` shading.

## Requirements

- **Linux** (64-bit `x86_64` or `aarch64`, tested targets: Ubuntu, Debian, Fedora, Arch, Pop!_OS)
- **Blender 5.2 or 5.3**
- **NVIDIA GPU** with a current Linux driver supporting CUDA 12.6+ or CUDA 13.0+ (demo scene uses ~0.6 GB VRAM)
- **~4 GB** of free disk space

## Quick Install (One-Click Inside Blender)

### 1. Install the Extension in Blender 5.2 / 5.3

**Via Blender UI:**
1. Open **Blender 5.2** or **Blender 5.3**.
2. Go to **Edit → Preferences → Get Extensions**.
3. Click the top-right dropdown (`⌄`) → **Install from Disk...**.
4. Select `nedo_cloth_bridge-0.4.1.zip`.
5. Ensure **NeDO Cloth Bridge** is enabled.

**Via CLI:**
```bash
blender --command extension install-file -r user_default --enable nedo_cloth_bridge-0.4.1.zip
```

### 2. Click "One-Click Full Setup" in the 3D Viewport

1. Press **N** in the 3D Viewport and open the **NeDO** tab.
2. Click **One-Click Full Setup** (visible right at the top of the panel whenever NeDO isn't installed yet, and always available under **Setup (Linux)**).
3. Wait for live progress to reach 100% (`Esc` cancels cleanly). All Linux paths (`~/nedo`, `.venv/bin/python`, `checkpoints/2026-12-05.pt`) fill in automatically once GPU verification succeeds.

### 3. Try the Demo

1. Open `demo/nedo_demo.blend` in Blender 5.2 or 5.3.
2. Press **N → NeDO → Simulate with NeDO**.
3. Press **Space** to play the simulated skirt.

## Optional: Terminal / Headless Linux Installer

Prefer installing from a terminal or headless server? Run:

```bash
chmod +x install_nedo.sh
./install_nedo.sh
```

Optional flags:

```bash
# Install into a custom directory
./install_nedo.sh --target /data/nedo

# Force a specific PyTorch CUDA wheel track (cu126 or cu130)
./install_nedo.sh --cuda cu126

# Also install & enable the Blender 5.2/5.3 extension via Blender CLI
./install_nedo.sh --install-blender /path/to/blender
```

## Rebuilding the Extension Zip

After modifying files under `nedo_cloth_bridge/`:

```bash
python3 scripts/build_extension.py
```

This validates `blender_manifest.toml` and Python syntax, then outputs `nedo_cloth_bridge-0.4.1.zip` (and syncs `dist/` and `public/`).

## Running Tests

Pure-Python & mocked-Blender unit test suite (runs without Blender installed):

```bash
python3 -m unittest discover -s tests -v
```

Headless Blender 5.2 / 5.3 integration check (run on a Linux machine with Blender installed):

```bash
blender -b --factory-startup --python-exit-code 1 -P tests/verify_blender_headless.py
```

## Troubleshooting on Linux

- **Windows paths warning when opening an existing `.blend`**: Expand **Setup (Linux)** in the NeDO panel and click **Auto-Detect**.
- **`no CUDA GPU found`**: Verify `nvidia-smi` works in your terminal and ensure your driver matches the installed CUDA wheel track (`./install_nedo.sh --cuda cu126` for CUDA 12.x drivers, or `--cuda cu130` for CUDA 13.0+ drivers).
- **Flatpak / Snap Blender**: Sandboxed Blender builds may block executing `~/nedo/.venv/bin/python` outside the sandbox. Prefer the official Linux `.tar.xz` build from [blender.org](https://www.blender.org/download/) or grant host filesystem/sub-process permissions.
- **Degenerate faces (`rest triangles must have positive area`)**: In Edit Mode on your garment mesh, run **Mesh → Clean Up → Degenerate Dissolve**.

## License

- **This repository (extension, Linux installer, demo, tests)**: [GPL-3.0-or-later](LICENSE), adapted from [PixelArtistry/PixelArtistry-NeDO-Blender](https://github.com/pixelartistry/PixelArtistry-NeDO-Blender).
- **NeDO code**: Apache 2.0 ([zhojyu/nedo](https://github.com/zhojyu/nedo)).
- **NeDO pretrained weights**: Non-commercial / research use only ([zhojyu/nedo#3](https://github.com/zhojyu/nedo/issues/3)).
