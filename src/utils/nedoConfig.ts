export type FabricPresetKey = 'COTTON' | 'LIGHT' | 'SILK' | 'STIFF';
export type CudaTrack = 'auto' | 'cu130' | 'cu126';

export interface FabricPreset {
  key: FabricPresetKey;
  label: string;
  reference: string;
  description: string;
  material: {
    density: number;
    tri_ke: number;
    tri_ka: number;
    edge_ke: number;
    friction: number;
    cloth_friction: number;
  };
  physics: {
    body_contact_radius: number;
    body_contact_stiffness: number;
    cloth_contact_radius?: number;
  };
  solver: {
    query_radius: number;
    filter_rings: number;
  };
}

export const NEDO_DT = 1.0 / 300.0;
export const EXTENSION_VERSION = '0.4.1';
export const EXTENSION_ZIP_NAME = `nedo_cloth_bridge-${EXTENSION_VERSION}.zip`;
export const PINNED_COMMIT = '50b39c715a5ccbe2599a58eaea6a425e58de780c';

export const FABRIC_PRESETS: Record<FabricPresetKey, FabricPreset> = {
  COTTON: {
    key: 'COTTON',
    label: 'Cotton',
    reference: 'two-layers.yaml',
    description: 'Balanced medium-weight woven cloth for skirts, shirts, and everyday garments.',
    material: {
      density: 0.25,
      tri_ke: 15.0,
      tri_ka: 25.0,
      edge_ke: 0.0005,
      friction: 0.7,
      cloth_friction: 0.8,
    },
    physics: {
      body_contact_radius: 0.005,
      body_contact_stiffness: 2000.0,
    },
    solver: {
      query_radius: 0.008,
      filter_rings: 1,
    },
  },
  LIGHT: {
    key: 'LIGHT',
    label: 'Light',
    reference: 'jump.yaml',
    description: 'Airy, lower-friction fabric tuned for lively motion and athletic jumps.',
    material: {
      density: 0.2,
      tri_ke: 12.0,
      tri_ka: 20.0,
      edge_ke: 0.0003,
      friction: 0.3,
      cloth_friction: 0.5,
    },
    physics: {
      body_contact_radius: 0.008,
      body_contact_stiffness: 2000.0,
    },
    solver: {
      query_radius: 0.01,
      filter_rings: 1,
    },
  },
  SILK: {
    key: 'SILK',
    label: 'Silk',
    reference: 'rumba.yaml',
    description: 'Very soft drape with minimal bending stiffness and tight self-contact clearance.',
    material: {
      density: 0.15,
      tri_ke: 12.0,
      tri_ka: 25.0,
      edge_ke: 0.000004,
      friction: 0.5,
      cloth_friction: 0.6,
    },
    physics: {
      body_contact_radius: 0.005,
      body_contact_stiffness: 2000.0,
      cloth_contact_radius: 0.001,
    },
    solver: {
      query_radius: 0.006,
      filter_rings: 1,
    },
  },
  STIFF: {
    key: 'STIFF',
    label: 'Stiff',
    reference: 'kick.yaml / ballet.yaml',
    description: 'Heavier, structured fabric with high stretch resistance and strong bending stiffness.',
    material: {
      density: 0.25,
      tri_ke: 22.0,
      tri_ka: 41.0,
      edge_ke: 0.0015,
      friction: 0.8,
      cloth_friction: 0.8,
    },
    physics: {
      body_contact_radius: 0.005,
      body_contact_stiffness: 2000.0,
    },
    solver: {
      query_radius: 0.01,
      filter_rings: 1,
    },
  },
};

export interface InstallOptions {
  targetDir: string;
  cudaTrack: CudaTrack;
  installBlender: boolean;
  blenderBin: string;
}

export function shellQuote(value: string): string {
  if (/^[A-Za-z0-9_./~:@+-]+$/.test(value)) {
    return value;
  }
  return `'${value.replace(/'/g, `'\\''`)}'`;
}

export function buildInstallCommand(opts: InstallOptions): string {
  const parts = ['./install_nedo.sh'];
  const target = opts.targetDir.trim();
  if (target && target !== '$HOME/nedo' && target !== '~/nedo') {
    parts.push('--target', shellQuote(target));
  }
  if (opts.cudaTrack !== 'auto') {
    parts.push('--cuda', opts.cudaTrack);
  }
  if (opts.installBlender) {
    const bin = opts.blenderBin.trim();
    if (bin && bin !== 'blender') {
      parts.push('--install-blender', shellQuote(bin));
    } else {
      parts.push('--install-blender');
    }
  }
  return parts.join(' ');
}

export function buildBlenderCliCommand(blenderBin: string): string {
  const bin = blenderBin.trim() || 'blender';
  return `${shellQuote(bin)} --command extension install-file -r user_default --enable ${EXTENSION_ZIP_NAME}`;
}

function roundHalfToEven(value: number): number {
  const floor = Math.floor(value);
  const diff = value - floor;
  if (Math.abs(diff - 0.5) < 1e-12) {
    return floor % 2 === 0 ? floor : floor + 1;
  }
  return Math.round(value);
}

export function computeStepsPerFrame(fps: number): number {
  if (!Number.isFinite(fps) || fps <= 0) {
    throw new Error(`FPS must be positive, got ${fps}`);
  }
  return Math.max(1, roundHalfToEven(1.0 / (NEDO_DT * fps)));
}

export interface PlanInput {
  preset: FabricPresetKey;
  fps: number;
  frameCount: number;
  iterations: number;
  settleSeconds: number;
  usePins: boolean;
  pinStiffness: number;
  nedoDir: string;
}

export interface ComputedPlan {
  stepsPerFrame: number;
  dt: number;
  settleFrames: number;
  totalSteps: number;
  planObject: Record<string, unknown>;
}

export function buildSolverPlan(input: PlanInput): ComputedPlan {
  const preset = FABRIC_PRESETS[input.preset];
  const n = computeStepsPerFrame(input.fps);
  const dt = 1.0 / (input.fps * n);
  const settleFrames = Math.max(0, Math.round(input.settleSeconds * input.fps));
  const totalFrames = Math.max(1, Math.round(input.frameCount)) + settleFrames;
  const totalSteps = totalFrames * n;
  const cleanDir = (input.nedoDir.trim() || '~/nedo').replace(/\/+$/, '');

  const planObject: Record<string, unknown> = {
    base_config: `${cleanDir}/config.yaml`,
    sequence: './nedo_cache/run_preview/scene',
    material: { ...preset.material },
    physics: { ...preset.physics, dt: Number(dt.toFixed(6)) },
    solver: { ...preset.solver, iterations: input.iterations },
    save_stride: n,
    check_stride: n * Math.max(1, Math.round(input.fps / 4)),
  };

  if (input.usePins) {
    planObject.attachment_stiffness = input.pinStiffness;
  }

  return {
    stepsPerFrame: n,
    dt,
    settleFrames,
    totalSteps,
    planObject,
  };
}

export interface ExtensionFileEntry {
  id: string;
  path: string;
  role: string;
  summary: string;
  highlights: string[];
  snippet: string;
}

export const EXTENSION_FILES: ExtensionFileEntry[] = [
  {
    id: 'manifest',
    path: 'nedo_cloth_bridge/blender_manifest.toml',
    role: 'Blender 5.2–5.3 Extension Manifest',
    summary: 'Declares Blender 5.2.0+ compatibility, SPDX GPL-3.0-or-later license, and filesystem + network permissions for One-Click Setup.',
    highlights: [
      'schema_version = "1.0.0", version = "0.4.1", and type = "add-on"',
      'blender_version_min = "5.2.0" (supports 5.2, 5.3, and newer 5.x releases)',
      'Explicit [permissions].files and [permissions].network declarations for Blender 5.x',
    ],
    snippet: `schema_version = "1.0.0"

id = "nedo_cloth_bridge"
version = "0.4.1"
name = "NeDO Cloth Bridge"
tagline = "One-click Linux NeDO cloth simulation on animated bodies (Blender 5.2–5.3)"
maintainer = "PixelArtistry & Linux Port Contributors"
type = "add-on"

tags = ["Physics", "Animation"]
blender_version_min = "5.2.0"
license = ["SPDX:GPL-3.0-or-later"]

[permissions]
files = "Exports scene caches, reads/writes PC2 simulation caches, and manages the local NeDO environment"
network = "Downloads NeDO, pretrained weights, uv, and Linux PyTorch CUDA wheels during One-Click Setup"`,
  },
  {
    id: 'setup_worker',
    path: 'nedo_cloth_bridge/setup_worker.py',
    role: 'Bundled One-Click Setup Worker',
    summary: 'Self-contained stdlib Python installer launched in the background directly from Blender with live JSON progress and zero terminal steps.',
    highlights: [
      'Auto-detects NVIDIA CUDA driver via nvidia-smi (cu130 vs cu126) and validates or recreates broken .venv folders',
      'Retries uv with UV_NATIVE_TLS + --no-cache and falls back automatically to python -m pip on network/TLS failures',
      'Uses target-disk TMPDIR, 600s HTTP timeout, and streams real error details directly into Blender UI & setup logs',
    ],
    snippet: `def _install_packages(*, py_exe, packages, uv_bin, env, index_url=None, extra_index_url=None):
    # 1) uv pip install with UV_HTTP_TIMEOUT=600 & copy link mode
    # 2) Retry uv with UV_NATIVE_TLS=true, UV_CONCURRENT_DOWNLOADS=1, --no-cache
    # 3) Automatic fallback to python -m pip install --no-cache-dir --retries 5`,
  },
  {
    id: 'installer',
    path: 'install_nedo.sh',
    role: 'Optional Terminal Linux Installer',
    summary: 'Optional bash installer for headless servers or scripted setups, replacing Windows Install_NeDO.bat and triton-windows.',
    highlights: [
      'Auto-detects NVIDIA driver CUDA version via nvidia-smi (cu130 vs cu126)',
      'Installs PyTorch 2.14.1 (bundled Linux Triton) with automatic native-TLS retry and pip fallback',
      'Optional --install-blender flag installs and enables the extension via Blender CLI',
    ],
    snippet: `export UV_HTTP_TIMEOUT=600 UV_CONCURRENT_DOWNLOADS=2 UV_LINK_MODE=copy
install_with_fallback "torch==2.14.1+\${RESOLVED_CUDA}" \\
  --index-url "https://download.pytorch.org/whl/\${RESOLVED_CUDA}" \\
  --extra-index-url "https://pypi.org/simple"
install_with_fallback \\
  "numpy==2.5.5" "scipy==1.18.1" "PyYAML==6.0.4" \\
  "warp-lang==1.20.0" "trimesh==5.2.4"`,
  },
  {
    id: 'core',
    path: 'nedo_cloth_bridge/core.py',
    role: 'Pure Core & Linux Env Isolation',
    summary: 'Blender-independent math, PC2 point-cache writer, readiness checks, Linux path discovery, and LD_LIBRARY_PATH sanitization.',
    highlights: [
      'Strips Blender PYTHONHOME, PYTHONPATH, VIRTUAL_ENV, and bundled lib/ from LD_LIBRARY_PATH',
      'Prepends ~/.local/bin and ~/.cargo/bin to PATH for desktop-launched Blender sessions',
      'Fixes degenerate-triangle division-by-zero in pin barycentric frame calculation',
    ],
    snippet: `def build_linux_setup_env(base_env, home=None, blender_root=None):
    env = dict(base_env)
    for key in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV", "CONDA_PREFIX"):
        env.pop(key, None)
    # Prepend ~/.local/bin so desktop Blender finds uv and strip Blender's LD_LIBRARY_PATH`,
  },
  {
    id: 'pipeline',
    path: 'nedo_cloth_bridge/pipeline.py',
    role: 'Export, Subprocess & PC2 Import',
    summary: 'Samples evaluated meshes, launches NeDO or setup_worker in a POSIX process group, and imports results with GPU-friendly modifier order.',
    highlights: [
      'Uses start_new_session=True and os.killpg(SIGTERM/SIGKILL) so cancelling never leaves orphan GPU workers',
      'Restores scene.frame_set inside try/finally and fixes pin vertex ID alignment on skipped BVH hits',
      'Applies fast foreach_set("use_smooth", ...) shading and Solidify -> Subsurf modifier ordering',
    ],
    snippet: `def terminate_process(proc):
    if proc is None or proc.poll() is not None:
        return
    pgid = os.getpgid(proc.pid)
    os.killpg(pgid, signal.SIGTERM)
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)`,
  },
  {
    id: 'operators',
    path: 'nedo_cloth_bridge/operators.py',
    role: 'Blender 5.2–5.3 Operators',
    summary: 'Modal non-blocking One-Click Automatic Setup and simulation, vertex pinning/unpinning, path auto-detect, GPU check, and log loaders.',
    highlights: [
      'nedo.one_click_setup: live background install progress, Esc cancel, and automatic Setup path population',
      'nedo.simulate: progress bar, elapsed timer, Esc cancel, and automatic nedo.log error excerpt',
      'nedo.open_setup_log & nedo.open_log: load logs directly into Blender Text Editor (Wayland/X11 safe)',
    ],
    snippet: `CLASSES = (
    NEDO_OT_simulate,
    NEDO_OT_add_pin_group,
    NEDO_OT_remove_pin_group,
    NEDO_OT_one_click_setup,
    NEDO_OT_open_setup_log,
    NEDO_OT_detect_paths,
    NEDO_OT_check_environment,
    NEDO_OT_open_log,
    NEDO_OT_restore_sources,
)`,
  },
  {
    id: 'ui',
    path: 'nedo_cloth_bridge/ui.py',
    role: '3D Viewport N-Panel UI',
    summary: 'Sidebar panels under View3D > N > NeDO with a prominent first-run One-Click Automatic Setup button and collapsible Linux Setup.',
    highlights: [
      'Surfaces One-Click Automatic Setup at the top of the NeDO panel whenever the environment is not installed yet',
      'Warns immediately if a .blend saved on Windows contains C:\\ or Scripts\\python.exe paths',
      'Preserves upstream Scene.nedo property names so demo/nedo_demo.blend opens preconfigured',
    ],
    snippet: `if not ready or s.setup_running:
    setup_box = layout.box()
    setup_box.prop(s, "cuda_track")
    setup_box.operator("nedo.one_click_setup", icon="IMPORT")`,
  },
];
