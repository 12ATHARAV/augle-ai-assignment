import React, { createContext, useContext, useEffect, useState } from 'react';
import { loadProjectBundle } from '../services/projectData';
import type { ProjectDatasetBundle } from '../types/pipeline';

interface ProjectDataState {
  data: ProjectDatasetBundle | null;
  loading: boolean;
  error: string | null;
  reload: () => void;
}

const ProjectDataContext = createContext<ProjectDataState>({
  data: null,
  loading: true,
  error: null,
  reload: () => undefined,
});

export function ProjectDataProvider({ children }: { children: React.ReactNode }) {
  const [data, setData] = useState<ProjectDatasetBundle | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [tick, setTick] = useState(0);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    loadProjectBundle()
      .then((bundle) => {
        if (!cancelled) {
          setData(bundle);
          setLoading(false);
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Failed to load project artifacts');
          setLoading(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [tick]);

  return (
    <ProjectDataContext.Provider
      value={{
        data,
        loading,
        error,
        reload: () => setTick((n) => n + 1),
      }}
    >
      {children}
    </ProjectDataContext.Provider>
  );
}

export function useProjectData(): ProjectDataState {
  return useContext(ProjectDataContext);
}
