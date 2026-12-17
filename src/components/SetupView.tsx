import { useState } from 'react';
import { Check, Copy, Download, Terminal } from 'lucide-react';
import {
  buildBlenderCliCommand,
  buildInstallCommand,
  CudaTrack,
  EXTENSION_VERSION,
  EXTENSION_ZIP_NAME,
  PINNED_COMMIT,
} from '../utils/nedoConfig';

const CUDA_OPTIONS: { value: CudaTrack; label: string; detail: string }[] = [
  { value: 'auto', label: 'Auto-detect', detail: 'Reads nvidia-smi' },
  { value: 'cu130', label: 'CUDA 13.0+', detail: 'PyTorch cu130' },
  { value: 'cu126', label: 'CUDA 12.6–12.9', detail: 'PyTorch cu126' },
];

export function SetupView() {
  const [targetDir, setTargetDir] = useState('~/nedo');
  const [cudaTrack, setCudaTrack] = useState<CudaTrack>('auto');
  const [installBlender, setInstallBlender] = useState(true);
  const [blenderBin, setBlenderBin] = useState('blender');
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [imgFailed, setImgFailed] = useState(false);

  const installCmd = buildInstallCommand({
    targetDir,
    cudaTrack,
    installBlender,
    blenderBin,
  });
  const cliCmd = buildBlenderCliCommand(blenderBin);

  const handleCopy = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
    } catch {
      // Fallback for restricted clipboard contexts
    }
    setCopiedId(id);
    window.setTimeout(() => setCopiedId((prev) => (prev === id ? null : prev)), 1800);
  };

  return (
    <div className="space-y-8">
      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-stretch">
        <div className="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-6 lg:p-8 flex flex-col justify-between gap-6">
          <div className="space-y-4">
            <p className="text-xs font-medium text-slate-500">
              Blender 5.2 &amp; 5.3 Extension · Linux x86_64 / ARM64 · Version {EXTENSION_VERSION}
            </p>
            <h1 className="text-3xl lg:text-4xl font-bold tracking-tight text-slate-900 [text-wrap:balance]">
              NeDO Cloth Bridge for Linux
            </h1>
            <p className="text-sm lg:text-base text-slate-600 leading-relaxed max-w-2xl">
              Linux port of PixelArtistry&apos;s Blender bridge for the Neural Deformable Optimizer
              (NeDO). Replaces the Windows installer and <code className="text-slate-800">triton-windows</code>{' '}
              with native Linux CUDA PyTorch, Blender 5.2+ extension packaging, sanitized subprocess
              execution, and clean POSIX process-group cancellation.
            </p>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 pt-4 border-t border-slate-100">
            <div>
              <div className="text-xs text-slate-500">Blender Target</div>
              <div className="text-sm font-semibold text-slate-900 font-mono tabular-nums mt-0.5">
                5.2 – 5.3+
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">Python Runtime</div>
              <div className="text-sm font-semibold text-slate-900 font-mono tabular-nums mt-0.5">
                3.13 (uv)
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">PyTorch Wheel</div>
              <div className="text-sm font-semibold text-slate-900 font-mono tabular-nums mt-0.5">
                2.14.1 CUDA
              </div>
            </div>
            <div>
              <div className="text-xs text-slate-500">NeDO Commit</div>
              <div className="text-sm font-semibold text-slate-900 font-mono tabular-nums mt-0.5">
                {PINNED_COMMIT.slice(0, 7)}
              </div>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <a
              href={`/${EXTENSION_ZIP_NAME}`}
              download={EXTENSION_ZIP_NAME}
              className="inline-flex items-center gap-2 px-4 py-2.5 text-sm font-semibold text-white bg-orange-700 hover:bg-orange-800 rounded-lg transition-colors whitespace-nowrap shrink-0"
            >
              <Download className="w-4 h-4" aria-hidden="true" />
              Download {EXTENSION_ZIP_NAME}
            </a>
            <a
              href="/install_nedo.sh"
              download="install_nedo.sh"
              className="inline-flex items-center gap-2 px-4 py-2.5 text-sm font-medium text-slate-700 bg-white border border-slate-300 hover:bg-slate-50 rounded-lg transition-colors whitespace-nowrap shrink-0"
            >
              <Terminal className="w-4 h-4" aria-hidden="true" />
              Download install_nedo.sh
            </a>
          </div>
        </div>

        <div className="lg:col-span-5 bg-white border border-slate-200 rounded-xl overflow-hidden flex flex-col">
          <div className="relative flex-1 min-h-[240px] bg-slate-900">
            {!imgFailed ? (
              <img
                src="/demo.jpg"
                alt="Included NeDO demo scene showing a cloth skirt simulated on a spinning dress form"
                referrerPolicy="no-referrer"
                onError={() => setImgFailed(true)}
                className="w-full h-full object-cover"
              />
            ) : (
              <div className="w-full h-full flex flex-col items-center justify-center p-6 text-center text-slate-300">
                <p className="text-sm font-medium">Included Demo Scene</p>
                <p className="text-xs text-slate-400 mt-1">demo/nedo_demo.blend</p>
              </div>
            )}
          </div>
          <div className="px-5 py-3.5 bg-white border-t border-slate-200 flex items-center justify-between gap-4">
            <span className="text-xs font-medium text-slate-700">
              Included demo: <code className="text-slate-900">demo/nedo_demo.blend</code>
            </span>
            <span className="text-xs text-slate-500 font-mono tabular-nums whitespace-nowrap shrink-0">
              150 frames · ~0.6 GB VRAM
            </span>
          </div>
        </div>
      </section>

      <section className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-6 space-y-5">
          <div>
            <h2 className="text-lg font-semibold text-slate-900">Linux Install Command Builder</h2>
            <p className="text-sm text-slate-600 mt-1">
              Configure your Linux directory, NVIDIA CUDA driver track, and optional Blender CLI
              installation.
            </p>
          </div>

          <div className="space-y-4">
            <div>
              <label htmlFor="target-dir" className="block text-xs font-medium text-slate-700 mb-1.5">
                NeDO Install Directory
              </label>
              <input
                id="target-dir"
                type="text"
                value={targetDir}
                onChange={(e) => setTargetDir(e.target.value)}
                placeholder="~/nedo"
                className="w-full px-3 py-2 text-sm font-mono text-slate-900 bg-white border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-orange-600 focus:border-orange-600"
              />
            </div>

            <div>
              <span className="block text-xs font-medium text-slate-700 mb-1.5">
                PyTorch CUDA Track (Linux x86_64 / ARM64)
              </span>
              <div
                role="group"
                aria-label="PyTorch CUDA Track"
                className="grid grid-cols-3 gap-2 p-1 bg-slate-100 rounded-lg"
              >
                {CUDA_OPTIONS.map((opt) => {
                  const active = cudaTrack === opt.value;
                  return (
                    <button
                      key={opt.value}
                      type="button"
                      onClick={() => setCudaTrack(opt.value)}
                      aria-pressed={active}
                      className={`px-3 py-2 rounded-md text-left transition-colors ${
                        active
                          ? 'bg-white text-slate-900 shadow-xs'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      <div className="text-xs font-semibold whitespace-nowrap truncate">
                        {opt.label}
                      </div>
                      <div className="text-[11px] text-slate-500 whitespace-nowrap truncate">
                        {opt.detail}
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="flex flex-col sm:flex-row sm:items-center gap-4 pt-1">
              <label className="inline-flex items-center gap-2.5 text-sm text-slate-700 cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={installBlender}
                  onChange={(e) => setInstallBlender(e.target.checked)}
                  className="w-4 h-4 accent-orange-700 rounded border-slate-300"
                />
                <span>Also install extension into Blender via CLI</span>
              </label>
              {installBlender && (
                <div className="flex-1 min-w-[180px]">
                  <label htmlFor="blender-bin" className="sr-only">
                    Blender executable path
                  </label>
                  <input
                    id="blender-bin"
                    type="text"
                    value={blenderBin}
                    onChange={(e) => setBlenderBin(e.target.value)}
                    placeholder="blender"
                    className="w-full px-3 py-1.5 text-xs font-mono text-slate-900 bg-white border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-orange-600"
                  />
                </div>
              )}
            </div>
          </div>

          <div className="space-y-3 pt-2">
            <div>
              <div className="flex items-center justify-between mb-1.5">
                <span className="text-xs font-medium text-slate-600">
                  1. Run Linux installer from repository root
                </span>
                <button
                  type="button"
                  onClick={() => handleCopy('install', `chmod +x install_nedo.sh && ${installCmd}`)}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium text-slate-700 hover:text-slate-900 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors whitespace-nowrap shrink-0"
                >
                  {copiedId === 'install' ? (
                    <>
                      <Check className="w-3.5 h-3.5 text-emerald-700" aria-hidden="true" />
                      Copied
                    </>
                  ) : (
                    <>
                      <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                      Copy command
                    </>
                  )}
                </button>
              </div>
              <pre
                data-testid="install-command-preview"
                className="p-3.5 text-xs font-mono text-slate-100 bg-slate-900 rounded-lg overflow-x-auto leading-relaxed"
              >
                <code>{`chmod +x install_nedo.sh && ${installCmd}`}</code>
              </pre>
            </div>

            <div>
              <div className="flex items-center justify-between mb-1.5">
                <span className="text-xs font-medium text-slate-600">
                  2. Standalone Blender 5.2 / 5.3 extension install command
                </span>
                <button
                  type="button"
                  onClick={() => handleCopy('cli', cliCmd)}
                  className="inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium text-slate-700 hover:text-slate-900 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors whitespace-nowrap shrink-0"
                >
                  {copiedId === 'cli' ? (
                    <>
                      <Check className="w-3.5 h-3.5 text-emerald-700" aria-hidden="true" />
                      Copied
                    </>
                  ) : (
                    <>
                      <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                      Copy CLI
                    </>
                  )}
                </button>
              </div>
              <pre className="p-3.5 text-xs font-mono text-slate-100 bg-slate-900 rounded-lg overflow-x-auto leading-relaxed">
                <code>{cliCmd}</code>
              </pre>
            </div>
          </div>
        </div>

        <div className="lg:col-span-5 bg-white border border-slate-200 rounded-xl p-6 flex flex-col justify-between gap-6">
          <div className="space-y-4">
            <h2 className="text-lg font-semibold text-slate-900">Linux &amp; Blender 5.2–5.3 Checklist</h2>
            <ol className="space-y-4 text-sm text-slate-600">
              <li className="pb-3.5 border-b border-slate-100">
                <div className="font-semibold text-slate-900">01. Prerequisites</div>
                <p className="mt-1 leading-relaxed">
                  Install <code className="text-slate-800">git</code> and{' '}
                  <code className="text-slate-800">uv</code> on Linux with a working NVIDIA driver (
                  <code className="text-slate-800">nvidia-smi</code>). Official Blender 5.2/5.3{' '}
                  <code className="text-slate-800">.tar.xz</code> builds are recommended over
                  sandboxed Flatpak/Snap packages.
                </p>
              </li>
              <li className="pb-3.5 border-b border-slate-100">
                <div className="font-semibold text-slate-900">02. Install Extension</div>
                <p className="mt-1 leading-relaxed">
                  Open <strong>Edit → Preferences → Get Extensions → Install from Disk…</strong> and
                  select <code className="text-slate-800">{EXTENSION_ZIP_NAME}</code>, or run the
                  Blender CLI command.
                </p>
              </li>
              <li>
                <div className="font-semibold text-slate-900">03. Verify Inside Viewport</div>
                <p className="mt-1 leading-relaxed">
                  Open <code className="text-slate-800">demo/nedo_demo.blend</code>, press{' '}
                  <strong>N → NeDO → Setup (Linux)</strong>, click <strong>Auto-Detect</strong> then{' '}
                  <strong>Check GPU</strong>, and press <strong>Simulate with NeDO</strong>.
                </p>
              </li>
            </ol>
          </div>

          <div className="pt-4 border-t border-slate-100 text-xs text-slate-500 leading-relaxed">
            <strong className="text-slate-700">Pretrained weights notice:</strong>{' '}
            <code className="text-slate-700">checkpoints/2026-12-05.pt</code> is non-commercial /
            research use only per the NeDO authors. Retrain on commercially licensed data for
            commercial production.
          </div>
        </div>
      </section>
    </div>
  );
}
