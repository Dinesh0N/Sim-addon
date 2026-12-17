#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# Linux installer for NeDO (Neural Deformable Optimizer) + Blender 5.2/5.3 Extension.
#
# Usage:
#   ./install_nedo.sh [options] [target_dir]
#
# Options:
#   -t, --target DIR            Install NeDO into DIR (default: "$HOME/nedo")
#   -c, --cuda TAG              PyTorch CUDA wheel index: auto, cu130, cu126 (default: auto)
#       --commit SHA            NeDO git commit to checkout (default: 50b39c715a5ccbe2599a58eaea6a425e58de780c)
#       --install-blender [BIN] Also install the Blender 5.2/5.3 extension zip using BIN (default: blender)
#       --dry-run               Print planned commands without modifying disk
#   -h, --help                  Show this help message

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
NEDO_REPO="https://github.com/zhojyu/nedo.git"
NEDO_COMMIT="${NEDO_COMMIT:-50b39c715a5ccbe2599a58eaea6a425e58de780c}"
TARGET="${NEDO_HOME:-$HOME/nedo}"
CUDA_TAG="${NEDO_CUDA:-auto}"
INSTALL_BLENDER=""
DRY_RUN=0

usage() {
  cat <<EOF
NeDO Linux Installer for Blender 5.2 / 5.3 (NeDO Cloth Bridge)

Usage:
  ./install_nedo.sh [options] [target_dir]

Options:
  -t, --target DIR            Install NeDO into DIR (default: \$HOME/nedo)
  -c, --cuda TAG              PyTorch CUDA track: auto | cu130 | cu126 (default: auto)
      --commit SHA            Pinned NeDO commit (default: ${NEDO_COMMIT})
      --install-blender [BIN] Install the Blender extension zip via Blender CLI
      --dry-run               Print what would run without downloading or installing
  -h, --help                  Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -t|--target)
      [[ $# -ge 2 ]] || { echo "Error: --target requires a directory path." >&2; exit 2; }
      TARGET="$2"
      shift 2
      ;;
    -c|--cuda)
      [[ $# -ge 2 ]] || { echo "Error: --cuda requires auto, cu130, or cu126." >&2; exit 2; }
      CUDA_TAG="$2"
      shift 2
      ;;
    --commit)
      [[ $# -ge 2 ]] || { echo "Error: --commit requires a git SHA." >&2; exit 2; }
      NEDO_COMMIT="$2"
      shift 2
      ;;
    --install-blender)
      if [[ $# -ge 2 && "$2" != -* ]]; then
        INSTALL_BLENDER="$2"
        shift 2
      else
        INSTALL_BLENDER="blender"
        shift
      fi
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
    *)
      TARGET="$1"
      shift
      ;;
  esac
done

detect_cuda_tag() {
  if [[ "$CUDA_TAG" != "auto" ]]; then
    case "$CUDA_TAG" in
      cu130|cu126) echo "$CUDA_TAG"; return 0 ;;
      *) echo "Unsupported --cuda value '$CUDA_TAG'. Expected auto, cu130, or cu126." >&2; exit 2 ;;
    esac
  fi

  if command -v nvidia-smi >/dev/null 2>&1; then
    local smi_out cuda_ver major minor
    smi_out="$(nvidia-smi 2>/dev/null || true)"
    cuda_ver="$(printf '%s\n' "$smi_out" | sed -nE 's/.*CUDA Version:[[:space:]]*([0-9]+\.[0-9]+).*/\1/p' | head -n 1)"
    if [[ -n "$cuda_ver" ]]; then
      major="${cuda_ver%%.*}"
      minor="${cuda_ver#*.}"
      if (( major > 13 || (major == 13 && minor >= 0) )); then
        echo "cu130"
        return 0
      fi
      echo "cu126"
      return 0
    fi
  fi
  echo "cu126"
}

run_cmd() {
  if (( DRY_RUN )); then
    printf '[dry-run] %q' "$1"
    shift
    for arg in "$@"; do
      printf ' %q' "$arg"
    done
    printf '\n'
  else
    "$@"
  fi
}

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "Warning: This installer targets Linux (detected: $(uname -s))." >&2
fi

RESOLVED_CUDA="$(detect_cuda_tag)"
PY="$TARGET/.venv/bin/python"
WEIGHTS="$TARGET/checkpoints/2026-12-05.pt"
TORCH_INDEX="https://download.pytorch.org/whl/${RESOLVED_CUDA}"

echo
echo "NeDO Linux Installer (Blender 5.2 / 5.3)"
echo "  Target folder : $TARGET"
echo "  Pinned commit : $NEDO_COMMIT"
echo "  PyTorch CUDA  : $RESOLVED_CUDA ($TORCH_INDEX)"
echo

if (( ! DRY_RUN )); then
  if ! command -v git >/dev/null 2>&1; then
    echo "Error: git was not found. Install git via your Linux package manager (e.g. apt/dnf/pacman) and retry." >&2
    exit 1
  fi

  if ! command -v uv >/dev/null 2>&1; then
    echo "Error: uv was not found. Install it with:" >&2
    echo "  curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
    echo "Then open a new shell (or add \$HOME/.local/bin to PATH) and run ./install_nedo.sh again." >&2
    exit 1
  fi
fi

echo "[1/4] Downloading NeDO (code and pretrained weights)"
if [[ -f "$TARGET/infer.py" ]]; then
  echo "      Already present at $TARGET; keeping existing checkout."
else
  run_cmd git clone "$NEDO_REPO" "$TARGET"
  run_cmd git -C "$TARGET" -c advice.detachedHead=false checkout "$NEDO_COMMIT"
fi

echo "[2/4] Creating Python 3.13 virtual environment"
if [[ ! -x "$PY" ]]; then
  run_cmd uv venv --python 3.13 "$TARGET/.venv"
else
  echo "      Existing virtual environment found at $TARGET/.venv"
fi

echo "[3/4] Installing Linux PyTorch ($RESOLVED_CUDA, includes Triton) and NeDO dependencies"
export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-600}"
export UV_CONCURRENT_DOWNLOADS="${UV_CONCURRENT_DOWNLOADS:-2}"
export UV_LINK_MODE="${UV_LINK_MODE:-copy}"
TORCH_SPEC="torch==2.14.1+${RESOLVED_CUDA}"
PYPI_SIMPLE="https://pypi.org/simple"

install_with_fallback() {
  if (( DRY_RUN )); then
    run_cmd uv pip install --python "$PY" "$@"
    return 0
  fi
  if uv pip install --python "$PY" "$@"; then
    return 0
  fi
  echo "      uv failed; retrying with native TLS and clean cache..."
  if UV_NATIVE_TLS=true UV_CONCURRENT_DOWNLOADS=1 uv pip install --no-cache --python "$PY" "$@"; then
    return 0
  fi
  echo "      uv retry failed; falling back to python -m pip with persistent cache & retries..."
  "$PY" -m pip --version >/dev/null 2>&1 || "$PY" -m ensurepip --upgrade || uv pip install --python "$PY" pip
  local attempt
  for attempt in 1 2 3 4 5; do
    if "$PY" -m pip install --cache-dir "$TARGET/.pip_cache" --retries 10 --timeout 300 "$@"; then
      return 0
    fi
    echo "      pip attempt $attempt/5 interrupted; retrying in 3s..."
    sleep 3
  done
  return 1
}

install_with_fallback "$TORCH_SPEC" --index-url "$TORCH_INDEX" --extra-index-url "$PYPI_SIMPLE"
install_with_fallback \
  "numpy==2.5.5" \
  "scipy==1.18.1" \
  "PyYAML==6.0.4" \
  "warp-lang==1.20.0" \
  "trimesh==5.2.4"

echo "[4/4] Verifying NeDO installation and NVIDIA CUDA GPU"
if (( ! DRY_RUN )); then
  if [[ ! -f "$WEIGHTS" ]]; then
    echo "Error: Pretrained weights are missing: $WEIGHTS" >&2
    exit 1
  fi
  (
    cd "$TARGET"
    "$PY" -c "import sys, torch, triton, warp, scipy, yaml, trimesh, nedo.solver.graph; ok = torch.cuda.is_available(); print('GPU:', torch.cuda.get_device_name(0) if ok else 'no CUDA GPU found'); print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda); sys.exit(0 if ok else 1)"
  )
else
  echo "[dry-run] Verify weights at $WEIGHTS and run CUDA import check with $PY"
fi

if [[ -n "$INSTALL_BLENDER" ]]; then
  EXT_ZIP="$(find "$SCRIPT_DIR" -maxdepth 1 -name 'nedo_cloth_bridge-*.zip' | sort | tail -n 1 || true)"
  if [[ -z "$EXT_ZIP" && -f "$SCRIPT_DIR/scripts/build_extension.py" ]]; then
    echo "Building Blender extension zip..."
    run_cmd python3 "$SCRIPT_DIR/scripts/build_extension.py"
    EXT_ZIP="$(find "$SCRIPT_DIR" -maxdepth 1 -name 'nedo_cloth_bridge-*.zip' | sort | tail -n 1 || true)"
  fi
  if [[ -n "$EXT_ZIP" ]]; then
    echo "Installing Blender extension ($EXT_ZIP) using '$INSTALL_BLENDER'..."
    run_cmd "$INSTALL_BLENDER" --command extension install-file -r user_default --enable "$EXT_ZIP"
  else
    echo "Warning: Could not find nedo_cloth_bridge-*.zip to install into Blender." >&2
  fi
fi

echo
echo "Install finished."
echo
echo "In Blender 5.2 / 5.3, open Sidebar (N) -> NeDO -> Setup (Linux) and verify:"
echo "  NeDO Python : $PY"
echo "  NeDO Folder : $TARGET"
echo "  Weights     : $WEIGHTS"
if [[ "$TARGET" != "$HOME/nedo" ]]; then
  echo
  echo "Tip: Export NEDO_HOME=\"$TARGET\" in your shell profile so Blender auto-detects it."
fi
