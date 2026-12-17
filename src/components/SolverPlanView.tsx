import { useMemo, useState } from 'react';
import { Check, Copy } from 'lucide-react';
import {
  buildSolverPlan,
  FABRIC_PRESETS,
  FabricPresetKey,
} from '../utils/nedoConfig';

const PRESET_ORDER: FabricPresetKey[] = ['COTTON', 'LIGHT', 'SILK', 'STIFF'];

export function SolverPlanView() {
  const [presetKey, setPresetKey] = useState<FabricPresetKey>('COTTON');
  const [fps, setFps] = useState(30);
  const [frameCount, setFrameCount] = useState(150);
  const [iterations, setIterations] = useState(10);
  const [settleSeconds, setSettleSeconds] = useState(1.0);
  const [usePins, setUsePins] = useState(true);
  const [pinStiffness, setPinStiffness] = useState(1000);
  const [copied, setCopied] = useState(false);

  const preset = FABRIC_PRESETS[presetKey];
  const computed = useMemo(
    () =>
      buildSolverPlan({
        preset: presetKey,
        fps,
        frameCount,
        iterations,
        settleSeconds,
        usePins,
        pinStiffness,
        nedoDir: '~/nedo',
      }),
    [presetKey, fps, frameCount, iterations, settleSeconds, usePins, pinStiffness]
  );

  const planJson = useMemo(() => JSON.stringify(computed.planObject, null, 2), [computed]);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(planJson);
    } catch {
      // Ignore clipboard errors in restricted environments
    }
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1800);
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
      <div className="lg:col-span-6 bg-white border border-slate-200 rounded-xl p-6 space-y-6">
        <div>
          <h2 className="text-lg font-semibold text-slate-900">Fabric Preset &amp; Solver Controls</h2>
          <p className="text-sm text-slate-600 mt-1">
            Mirrors the exact parameters written to <code className="text-slate-800">plan.yaml</code>{' '}
            by <code className="text-slate-800">nedo_cloth_bridge/core.py</code>.
          </p>
        </div>

        <div>
          <span className="block text-xs font-medium text-slate-700 mb-2">Fabric Preset</span>
          <div
            role="group"
            aria-label="Fabric Preset"
            className="grid grid-cols-4 gap-1 p-1 bg-slate-100 rounded-lg"
          >
            {PRESET_ORDER.map((key) => {
              const item = FABRIC_PRESETS[key];
              const active = key === presetKey;
              return (
                <button
                  key={key}
                  type="button"
                  onClick={() => setPresetKey(key)}
                  aria-pressed={active}
                  className={`px-3 py-2 text-xs font-semibold rounded-md transition-colors duration-75 whitespace-nowrap ${
                    active
                      ? 'bg-white text-slate-950 ring-1 ring-slate-200/90 shadow-xs'
                      : 'bg-transparent text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </div>
          <p className="text-xs text-slate-500 mt-2">
            {preset.description} Reference: <code className="text-slate-700">{preset.reference}</code>.
          </p>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <div>
            <label htmlFor="solver-iterations" className="flex justify-between text-xs font-medium text-slate-700 mb-1.5">
              <span>Solver Iterations</span>
              <span className="font-mono tabular-nums text-slate-900">{iterations}</span>
            </label>
            <input
              id="solver-iterations"
              type="range"
              min={1}
              max={60}
              step={1}
              value={iterations}
              onChange={(e) => setIterations(Number(e.target.value))}
              className="w-full accent-orange-700"
            />
          </div>

          <div>
            <label htmlFor="scene-fps" className="block text-xs font-medium text-slate-700 mb-1.5">
              Scene Frame Rate (FPS)
            </label>
            <select
              id="scene-fps"
              value={fps}
              onChange={(e) => setFps(Number(e.target.value))}
              className="w-full px-3 py-2 text-sm font-mono text-slate-900 bg-white border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-orange-600"
            >
              <option value={24}>24 fps</option>
              <option value={25}>25 fps</option>
              <option value={30}>30 fps</option>
              <option value={60}>60 fps</option>
            </select>
          </div>

          <div>
            <label htmlFor="frame-count" className="block text-xs font-medium text-slate-700 mb-1.5">
              Animation Frames
            </label>
            <input
              id="frame-count"
              type="number"
              min={1}
              max={5000}
              value={frameCount}
              onChange={(e) => setFrameCount(Math.max(1, Number(e.target.value) || 1))}
              className="w-full px-3 py-2 text-sm font-mono tabular-nums text-slate-900 bg-white border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-orange-600"
            />
          </div>

          <div>
            <label htmlFor="settle-seconds" className="flex justify-between text-xs font-medium text-slate-700 mb-1.5">
              <span>Settle Duration</span>
              <span className="font-mono tabular-nums text-slate-900">{settleSeconds.toFixed(1)} s</span>
            </label>
            <input
              id="settle-seconds"
              type="range"
              min={0}
              max={5}
              step={0.1}
              value={settleSeconds}
              onChange={(e) => setSettleSeconds(Number(e.target.value))}
              className="w-full accent-orange-700"
            />
          </div>
        </div>

        <div className="pt-4 border-t border-slate-100 flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <label className="inline-flex items-center gap-2.5 text-sm text-slate-700 cursor-pointer select-none">
            <input
              type="checkbox"
              checked={usePins}
              onChange={(e) => setUsePins(e.target.checked)}
              className="w-4 h-4 accent-orange-700 rounded border-slate-300"
            />
            <span>Pin group active (nedo_pin)</span>
          </label>
          {usePins && (
            <div className="flex items-center gap-2">
              <label htmlFor="pin-stiffness" className="text-xs text-slate-600 whitespace-nowrap">
                Pin Stiffness
              </label>
              <input
                id="pin-stiffness"
                type="number"
                min={0}
                step={100}
                value={pinStiffness}
                onChange={(e) => setPinStiffness(Math.max(0, Number(e.target.value) || 0))}
                className="w-28 px-2.5 py-1.5 text-xs font-mono tabular-nums text-slate-900 bg-white border border-slate-300 rounded-lg focus:outline-none focus:ring-2 focus:ring-orange-600"
              />
            </div>
          )}
        </div>
      </div>

      <div className="lg:col-span-6 bg-white border border-slate-200 rounded-xl p-6 space-y-5">
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 pb-5 border-b border-slate-100">
          <div>
            <div className="text-xs text-slate-500">Steps / Frame</div>
            <div
              data-testid="metric-steps-per-frame"
              className="text-lg font-semibold font-mono tabular-nums text-slate-900 mt-0.5"
            >
              {computed.stepsPerFrame}
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-500">Timestep (dt)</div>
            <div
              data-testid="metric-dt"
              className="text-lg font-semibold font-mono tabular-nums text-slate-900 mt-0.5"
            >
              {computed.dt.toFixed(6)}
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-500">Settle Frames</div>
            <div className="text-lg font-semibold font-mono tabular-nums text-slate-900 mt-0.5">
              {computed.settleFrames}
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-500">Total Substeps</div>
            <div className="text-lg font-semibold font-mono tabular-nums text-slate-900 mt-0.5">
              {computed.totalSteps.toLocaleString()}
            </div>
          </div>
        </div>

        <div>
          <div className="flex items-center justify-between mb-2">
            <span className="text-xs font-semibold text-slate-700 font-mono">plan.yaml</span>
            <button
              type="button"
              onClick={handleCopy}
              className="inline-flex items-center gap-1.5 px-2.5 py-1 text-xs font-medium text-slate-700 hover:text-slate-900 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors whitespace-nowrap shrink-0"
            >
              {copied ? (
                <>
                  <Check className="w-3.5 h-3.5 text-emerald-700" aria-hidden="true" />
                  Copied
                </>
              ) : (
                <>
                  <Copy className="w-3.5 h-3.5" aria-hidden="true" />
                  Copy plan.yaml
                </>
              )}
            </button>
          </div>
          <pre
            data-testid="plan-yaml-preview"
            className="p-4 text-xs font-mono text-slate-100 bg-slate-900 rounded-lg overflow-x-auto leading-relaxed"
          >
            <code>{planJson}</code>
          </pre>
        </div>
      </div>
    </div>
  );
}
