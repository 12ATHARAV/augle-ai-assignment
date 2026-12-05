import React, { useState } from 'react';
import { NavLink, useLocation } from 'react-router-dom';
import {
  Activity,
  Bot,
  Box,
  Cpu,
  Database,
  ExternalLink,
  GitBranch,
  GraduationCap,
  LayoutDashboard,
  Menu,
  SlidersHorizontal,
  X,
} from 'lucide-react';

interface NavItem {
  path: string;
  label: string;
  shortTag: string;
  icon: React.ComponentType<{ className?: string }>;
}

export const NAV_ITEMS: NavItem[] = [
  { path: '/', label: 'Overview', shortTag: 'System', icon: LayoutDashboard },
  { path: '/dataset', label: 'Dataset Explorer', shortTag: 'COCO', icon: Database },
  { path: '/cv-pipeline', label: 'Computer Vision Pipeline', shortTag: 'Phase 1A', icon: GitBranch },
  {
    path: '/opencv-preprocessing',
    label: 'OpenCV Preprocessing',
    shortTag: 'Geometry',
    icon: SlidersHorizontal,
  },
  { path: '/model-architecture', label: 'Model Architecture', shortTag: 'CNN', icon: Cpu },
  {
    path: '/training-evaluation',
    label: 'Training & Evaluation',
    shortTag: 'Phase 2',
    icon: Activity,
  },
  { path: '/rag-auditor', label: 'Agentic RAG Auditor', shortTag: 'Phase 3', icon: Bot },
  { path: '/interview-mode', label: 'Interview Mode', shortTag: 'Defense', icon: GraduationCap },
];

export const Layout: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [mobileOpen, setMobileOpen] = useState(false);
  const location = useLocation();
  const currentItem = NAV_ITEMS.find((n) => n.path === location.pathname) ?? NAV_ITEMS[0];

  const SidebarContent = (
    <div className="flex h-full flex-col justify-between bg-[#0E1424] border-r border-slate-800/80">
      <div>
        <div className="flex items-center justify-between border-b border-slate-800/80 px-4 py-4">
          <div className="flex items-center gap-2.5">
            <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-blue-500/40 bg-blue-500/15 text-blue-400">
              <Box className="h-4 w-4" />
            </div>
            <div>
              <p className="text-sm font-semibold tracking-tight text-slate-100">Augle AI Lab</p>
              <p className="font-mono text-[11px] text-slate-400">Robotic Arms v1.0</p>
            </div>
          </div>
          <button
            type="button"
            onClick={() => setMobileOpen(false)}
            className="rounded-lg p-1 text-slate-400 hover:bg-slate-800 lg:hidden"
            aria-label="Close navigation"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <nav className="space-y-1 p-3">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.path}
                to={item.path}
                onClick={() => setMobileOpen(false)}
                className={({ isActive }) =>
                  `flex items-center justify-between rounded-lg px-3 py-2 text-xs font-medium transition-colors ${
                    isActive
                      ? 'border border-blue-500/35 bg-blue-500/15 text-blue-300'
                      : 'border border-transparent text-slate-400 hover:bg-slate-800/60 hover:text-slate-200'
                  }`
                }
              >
                <span className="flex items-center gap-2.5">
                  <Icon className="h-4 w-4 shrink-0" />
                  <span>{item.label}</span>
                </span>
                <span className="rounded bg-slate-800/90 px-1.5 py-0.5 font-mono text-[10px] text-slate-400">
                  {item.shortTag}
                </span>
              </NavLink>
            );
          })}
        </nav>
      </div>

      <div className="border-t border-slate-800/80 p-4">
        <div className="rounded-lg border border-slate-800 bg-[#151C2C] p-3">
          <div className="flex items-center gap-2">
            <span className="h-2 w-2 rounded-full bg-emerald-400" />
            <span className="text-xs font-medium text-slate-200">CPU Reproducible</span>
          </div>
          <p className="mt-1 font-mono text-[11px] text-slate-400">
            seed=42 · torch 2.8.0 · py 3.12.7
          </p>
        </div>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen bg-[#0B1020] text-slate-100 flex">
      {/* Desktop Sidebar */}
      <aside className="hidden w-64 shrink-0 lg:block sticky top-0 h-screen">
        {SidebarContent}
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 flex lg:hidden">
          <div
            className="fixed inset-0 bg-black/60 backdrop-blur-xs"
            onClick={() => setMobileOpen(false)}
          />
          <aside className="relative z-10 w-64 max-w-[80vw] h-full">{SidebarContent}</aside>
        </div>
      )}

      {/* Main Column */}
      <div className="flex min-w-0 flex-1 flex-col">
        {/* Top Bar */}
        <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-[#0B1020]/90 backdrop-blur-md">
          <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
            <div className="flex items-center gap-3">
              <button
                type="button"
                onClick={() => setMobileOpen(true)}
                className="rounded-lg border border-slate-800 bg-[#151C2C] p-1.5 text-slate-300 hover:bg-slate-800 lg:hidden"
                aria-label="Open navigation"
              >
                <Menu className="h-4 w-4" />
              </button>
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <span className="text-sm font-semibold text-slate-100">
                    Automated Vision &amp; Agentic RAG Pipeline
                  </span>
                  <span className="hidden text-slate-600 sm:inline">/</span>
                  <span className="rounded-md border border-violet-500/30 bg-violet-500/10 px-2 py-0.5 text-xs font-medium text-violet-300">
                    {currentItem.label}
                  </span>
                </div>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2 text-xs">
              <span className="inline-flex items-center gap-1.5 rounded-md border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1 font-medium text-emerald-300">
                <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
                Pipeline Verified
              </span>
              <span className="hidden rounded-md border border-slate-800 bg-[#151C2C] px-2.5 py-1 font-mono text-slate-300 md:inline-block">
                COCO v1.0 (160 imgs)
              </span>
              <a
                href="https://github.com/12ATHARAV/augle-ai-assignment"
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1.5 rounded-md border border-blue-500/35 bg-blue-500/10 px-2.5 py-1 font-medium text-blue-300 transition-colors hover:bg-blue-500/20"
              >
                <span>GitHub Repo</span>
                <ExternalLink className="h-3 w-3" />
              </a>
            </div>
          </div>
        </header>

        <main className="flex-1 px-4 py-6 sm:px-6 lg:px-8">
          <div className="mx-auto max-w-7xl">{children}</div>
        </main>
      </div>
    </div>
  );
};
