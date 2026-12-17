import { useState } from 'react';
import { Download } from 'lucide-react';
import { SetupView } from './components/SetupView';
import { SolverPlanView } from './components/SolverPlanView';
import { ExtensionFilesView } from './components/ExtensionFilesView';
import { EXTENSION_VERSION, EXTENSION_ZIP_NAME } from './utils/nedoConfig';

type ActiveTab = 'setup' | 'solver' | 'files';

const NAV_TABS: { id: ActiveTab; label: string }[] = [
  { id: 'setup', label: 'Linux Setup' },
  { id: 'solver', label: 'Solver Plan' },
  { id: 'files', label: 'Extension Files' },
];

export function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('setup');

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      <header className="sticky top-0 z-20 bg-white/95 backdrop-blur-xs border-b border-slate-200">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 h-14 sm:h-16 flex items-center justify-between gap-4 sm:gap-8">
          <a
            href="#top"
            onClick={(e) => {
              e.preventDefault();
              setActiveTab('setup');
            }}
            className="text-base font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            NeDO Cloth Bridge
          </a>

          <nav aria-label="Primary" className="hidden md:flex items-center gap-7">
            {NAV_TABS.map((tab) => {
              const active = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => setActiveTab(tab.id)}
                  aria-current={active ? 'page' : undefined}
                  className={`py-1 text-sm font-medium transition-colors border-b-2 whitespace-nowrap shrink-0 ${
                    active
                      ? 'text-slate-950 border-orange-700'
                      : 'text-slate-600 border-transparent hover:text-slate-900'
                  }`}
                >
                  {tab.label}
                </button>
              );
            })}
          </nav>

          <div className="shrink-0">
            <a
              href={`/${EXTENSION_ZIP_NAME}`}
              download={EXTENSION_ZIP_NAME}
              className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-semibold text-white bg-orange-700 hover:bg-orange-800 rounded-lg transition-colors whitespace-nowrap shrink-0"
            >
              <Download className="w-3.5 h-3.5" aria-hidden="true" />
              <span className="hidden sm:inline">Download Extension .zip</span>
              <span className="sm:hidden">Download .zip</span>
            </a>
          </div>
        </div>

        <nav
          aria-label="Primary mobile"
          className="md:hidden border-t border-slate-100 px-4 flex items-center justify-between gap-2"
        >
          {NAV_TABS.map((tab) => {
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id)}
                aria-current={active ? 'page' : undefined}
                className={`flex-1 py-2.5 text-xs font-semibold text-center border-b-2 transition-colors whitespace-nowrap ${
                  active
                    ? 'text-slate-950 border-orange-700'
                    : 'text-slate-600 border-transparent hover:text-slate-900'
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </nav>
      </header>

      <main className="flex-1 max-w-6xl w-full mx-auto px-4 sm:px-6 py-8">
        {activeTab === 'setup' && <SetupView />}
        {activeTab === 'solver' && <SolverPlanView />}
        {activeTab === 'files' && <ExtensionFilesView />}
      </main>

      <footer className="border-t border-slate-200 bg-white">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 py-4 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-2 text-xs text-slate-500">
          <span>
            GPL-3.0-or-later · Adapted for Linux &amp; Blender 5.2–5.3 from PixelArtistry-NeDO-Blender
          </span>
          <span className="font-mono">nedo_cloth_bridge · v{EXTENSION_VERSION}</span>
        </div>
      </footer>
    </div>
  );
}

export default App;
