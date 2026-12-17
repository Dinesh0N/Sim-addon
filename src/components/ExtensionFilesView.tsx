import { useState } from 'react';
import { EXTENSION_FILES, ExtensionFileEntry } from '../utils/nedoConfig';

export function ExtensionFilesView() {
  const [selectedId, setSelectedId] = useState<string>(EXTENSION_FILES[0].id);
  const selected: ExtensionFileEntry =
    EXTENSION_FILES.find((f) => f.id === selectedId) ?? EXTENSION_FILES[0];

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
      <nav
        aria-label="Extension source files"
        className="lg:col-span-4 bg-white border border-slate-200 rounded-xl divide-y divide-slate-100 overflow-hidden"
      >
        {EXTENSION_FILES.map((file) => {
          const active = file.id === selected.id;
          return (
            <button
              key={file.id}
              type="button"
              onClick={() => setSelectedId(file.id)}
              aria-current={active ? 'page' : undefined}
              className={`w-full text-left px-4 py-3.5 transition-colors ${
                active ? 'bg-orange-50/70 text-slate-950' : 'bg-white text-slate-700 hover:bg-slate-50'
              }`}
            >
              <div className="text-xs font-mono font-semibold truncate">{file.path}</div>
              <div className="text-xs text-slate-500 mt-0.5 truncate">{file.role}</div>
            </button>
          );
        })}
      </nav>

      <div className="lg:col-span-8 bg-white border border-slate-200 rounded-xl p-6 space-y-5">
        <div className="pb-4 border-b border-slate-100">
          <div className="text-xs text-slate-500">{selected.role}</div>
          <h2 className="text-lg font-semibold font-mono text-slate-900 mt-0.5">{selected.path}</h2>
          <p className="text-sm text-slate-600 mt-2 leading-relaxed">{selected.summary}</p>
        </div>

        <div>
          <h3 className="text-xs font-semibold text-slate-700 mb-2">Key Linux &amp; Blender 5.2–5.3 Details</h3>
          <ul className="space-y-1.5 text-sm text-slate-600 list-disc pl-5">
            {selected.highlights.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </div>

        <div>
          <h3 className="text-xs font-semibold text-slate-700 mb-2">Excerpt</h3>
          <pre className="p-4 text-xs font-mono text-slate-100 bg-slate-900 rounded-lg overflow-x-auto leading-relaxed">
            <code>{selected.snippet}</code>
          </pre>
        </div>
      </div>
    </div>
  );
}
