import React from 'react';
import { AlertTriangle, Database, Loader2, RefreshCw } from 'lucide-react';
import { useProjectData } from '../context/ProjectDataContext';
import type { ProjectDatasetBundle } from '../types/pipeline';

interface PipelineStateGuardProps {
  children: (bundle: ProjectDatasetBundle) => React.ReactNode;
}

export const PipelineStateGuard: React.FC<PipelineStateGuardProps> = ({ children }) => {
  const { data, loading, error, reload } = useProjectData();

  if (loading) {
    return (
      <div className="space-y-4">
        <div className="flex items-center gap-2.5 rounded-xl border border-slate-800 bg-[#151C2C] p-4 text-sm text-slate-300">
          <Loader2 className="h-4 w-4 animate-spin text-blue-400" />
          <span>Loading repository datasets, metrics_log.json, and RAG traces...</span>
        </div>
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {Array.from({ length: 6 }).map((_, idx) => (
            <div
              key={idx}
              className="h-28 animate-pulse rounded-xl border border-slate-800/70 bg-[#151C2C]/70"
            />
          ))}
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="rounded-xl border border-rose-500/40 bg-rose-950/20 p-6 text-slate-200">
        <div className="flex items-start gap-3">
          <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-rose-400" />
          <div>
            <h3 className="font-semibold text-rose-300">Failed to load repository data</h3>
            <p className="mt-1 text-sm text-slate-300">{error}</p>
            <p className="mt-2 font-mono text-xs text-slate-400">
              Tip: run `npm run sync-data` in `dashboard/` to copy `data/` and `outputs/`.
            </p>
            <button
              type="button"
              onClick={reload}
              className="mt-4 inline-flex items-center gap-2 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-1.5 text-xs font-medium text-rose-200 hover:bg-rose-500/20"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Retry Load
            </button>
          </div>
        </div>
      </div>
    );
  }

  if (!data || data.instances.images.length === 0) {
    return (
      <div className="rounded-xl border border-amber-500/40 bg-amber-950/20 p-6 text-slate-200">
        <div className="flex items-center gap-3">
          <Database className="h-5 w-5 text-amber-400" />
          <div>
            <h3 className="font-semibold text-amber-300">No dataset records found</h3>
            <p className="mt-1 text-sm text-slate-400">
              Run Phase 1 (`collect_and_annotate.py`) and sync artifacts to populate the dashboard.
            </p>
          </div>
        </div>
      </div>
    );
  }

  return <>{children(data)}</>;
};
