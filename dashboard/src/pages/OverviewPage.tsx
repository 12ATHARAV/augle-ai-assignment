import React, { useMemo, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  Background,
  Controls,
  MarkerType,
  ReactFlow,
  type Edge,
  type Node,
} from '@xyflow/react';
import {
  Activity,
  ArrowRight,
  Bot,
  Box,
  Cpu,
  Database,
  FileCheck2,
  FolderGit2,
  Image as ImageIcon,
  Layers,
  TrendingDown,
} from 'lucide-react';
import { FlowNodeCard } from '../components/FlowNodeCard';
import { KpiCard } from '../components/KpiCard';
import { PipelineStateGuard } from '../components/PipelineStateGuard';
import { SectionCard } from '../components/SectionCard';

const NODE_TYPES = { pipelineNode: FlowNodeCard };

const PHASE_DETAILS: Record<
  string,
  { title: string; route: string; summary: string; artifacts: string[] }
> = {
  phase1: {
    title: 'Phase 1: Automated Data Collection, Annotation & OpenCV Geometry',
    route: '/cv-pipeline',
    summary:
      'Playwright headless Chromium scrapes 160 high-res industrial robotic arm images (>=800px), Grounding DINO auto-labels 545 bounding boxes across 3 classes, validate_coco() checks schema & bounds, and dataset.py applies exact 4-corner affine transforms.',
    artifacts: [
      'collect_and_annotate.py',
      'dataset.py + tests/test_geometry.py',
      'data/annotations/{instances,train,val}.json',
      'data/raw/sources.csv',
    ],
  },
  phase2: {
    title: 'Phase 2: From-Scratch Custom CNN & Manual PyTorch Training',
    route: '/training-evaluation',
    summary:
      'RobotArmDetector (4,365,096 trainable params, zero pretrained weights) processes 320x320 tensors through 5 residual stages into a 10x10 YOLO grid head. Trained manually with custom BCE+GIoU+CE loss, AdamW, CosineAnnealingLR, EarlyStopping, and TensorBoard.',
    artifacts: [
      'train.py (RobotArmDetector + DetectionLoss)',
      'outputs/metrics_log.json (24 epochs + overfit check)',
      'outputs/checkpoints/{best,last}.pt',
      'outputs/tb_logs/ (TensorBoard)',
    ],
  },
  phase3: {
    title: 'Phase 3: Agentic RAG Data & Training Auditor',
    route: '/rag-auditor',
    summary:
      'Semantically chunks COCO JSON and training metrics into 189 records, embeds with all-MiniLM-L6-v2 into ChromaDB (./chroma_db), and equips Groq / Gemini LLMs with 4 exact Python tools for arithmetic-free dataset auditing.',
    artifacts: [
      'llm_auditor.py (AuditorVectorStore + DatasetAuditTools)',
      'chroma_db/ (189 cosine-indexed chunks)',
      'outputs/demo_run.md (4 recorded audit traces)',
    ],
  },
};

export const OverviewPage: React.FC = () => {
  const [selectedPhaseId, setSelectedPhaseId] = useState<string>('phase1');

  const flowNodes: Node[] = useMemo(
    () => [
      {
        id: 'phase1',
        type: 'pipelineNode',
        position: { x: 20, y: 60 },
        data: {
          label: 'Phase 1: Curation & Geometry',
          subtitle: 'Playwright (160 imgs) -> Grounding DINO (545 boxes) -> OpenCV 320x320',
          tag: 'Phase 1',
          accent: 'blue',
          selected: selectedPhaseId === 'phase1',
        },
      },
      {
        id: 'phase2',
        type: 'pipelineNode',
        position: { x: 390, y: 60 },
        data: {
          label: 'Phase 2: Custom CNN Training',
          subtitle: '5-stage ResNet (4.36M params) -> 10x10 Grid -> GIoU Loss & EarlyStop',
          tag: 'Phase 2',
          accent: 'violet',
          selected: selectedPhaseId === 'phase2',
        },
      },
      {
        id: 'phase3',
        type: 'pipelineNode',
        position: { x: 760, y: 60 },
        data: {
          label: 'Phase 3: Agentic RAG Auditor',
          subtitle: '189 Chunks -> all-MiniLM-L6-v2 -> ChromaDB -> 4 Python Tools',
          tag: 'Phase 3',
          accent: 'green',
          selected: selectedPhaseId === 'phase3',
        },
      },
    ],
    [selectedPhaseId],
  );

  const flowEdges: Edge[] = useMemo(
    () => [
      {
        id: 'e1-2',
        source: 'phase1',
        target: 'phase2',
        label: 'train.json / val.json',
        animated: true,
        style: { stroke: '#60A5FA', strokeWidth: 2 },
        labelStyle: { fill: '#94A3B8', fontSize: 11 },
        labelBgStyle: { fill: '#0B1020' },
        markerEnd: { type: MarkerType.ArrowClosed, color: '#60A5FA' },
      },
      {
        id: 'e2-3',
        source: 'phase2',
        target: 'phase3',
        label: 'metrics_log.json',
        animated: true,
        style: { stroke: '#A78BFA', strokeWidth: 2 },
        labelStyle: { fill: '#94A3B8', fontSize: 11 },
        labelBgStyle: { fill: '#0B1020' },
        markerEnd: { type: MarkerType.ArrowClosed, color: '#A78BFA' },
      },
    ],
    [],
  );

  const activePhase = PHASE_DETAILS[selectedPhaseId] ?? PHASE_DETAILS.phase1;

  return (
    <PipelineStateGuard>
      {(bundle) => (
        <div className="space-y-6">
          {/* Hero Summary Banner */}
          <div className="rounded-xl border border-slate-800/90 bg-gradient-to-r from-[#151C2C] via-[#172036] to-[#151C2C] p-5">
            <div className="flex flex-wrap items-start justify-between gap-4">
              <div>
                <span className="inline-flex items-center gap-1.5 rounded-full border border-blue-500/30 bg-blue-500/10 px-2.5 py-0.5 text-[11px] font-medium text-blue-300">
                  Augle AI Assignment · Industrial Robotic Arms
                </span>
                <h1 className="mt-2 text-xl font-bold tracking-tight text-slate-100 sm:text-2xl">
                  End-to-End Vision &amp; Agentic RAG Pipeline Telemetry
                </h1>
                <p className="mt-1 max-w-3xl text-sm text-slate-400">
                  Every KPI, annotation metric, training curve, and RAG audit trace below is loaded
                  directly from the repository&apos;s real COCO JSONs,{' '}
                  <code className="text-slate-300">metrics_log.json</code>, and{' '}
                  <code className="text-slate-300">demo_run.md</code>.
                </p>
              </div>
              <Link
                to="/interview-mode"
                className="inline-flex items-center gap-2 rounded-lg border border-violet-500/40 bg-violet-500/15 px-3.5 py-2 text-xs font-semibold text-violet-200 transition-colors hover:bg-violet-500/25"
              >
                <span>Open Interview Defense Mode</span>
                <ArrowRight className="h-3.5 w-3.5" />
              </Link>
            </div>
          </div>

          {/* 9 Required KPIs */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
            <KpiCard
              label="Total Images"
              value={bundle.instances.images.length}
              subtext="86 Wikimedia Commons + 74 Pexels (>=800px)"
              icon={ImageIcon}
              tone="blue"
            />
            <KpiCard
              label="Total Annotations"
              value={bundle.instances.annotations.length}
              subtext="Zero-shot Grounding DINO + per-class NMS"
              icon={Box}
              tone="violet"
            />
            <KpiCard
              label="Object Classes"
              value={bundle.instances.categories.length}
              subtext="robotic_arm, base_pedestal, gripper"
              icon={Layers}
              tone="blue"
            />
            <KpiCard
              label="Training Images"
              value={bundle.train.images.length}
              subtext={`${bundle.train.annotations.length} boxes (80% seeded split)`}
              icon={Database}
              tone="green"
            />
            <KpiCard
              label="Validation Images"
              value={bundle.val.images.length}
              subtext={`${bundle.val.annotations.length} boxes (20% seeded split)`}
              icon={FileCheck2}
              tone="green"
            />
            <KpiCard
              label="Model Parameters"
              value={bundle.metrics.trainable_params.toLocaleString()}
              subtext="Custom 5-stage ResNet + 10x10 Grid (no pretraining)"
              icon={Cpu}
              tone="violet"
            />
            <KpiCard
              label="Best Validation Loss"
              value={bundle.metrics.best_val_loss.toFixed(4)}
              subtext={`Achieved at Epoch ${bundle.metrics.best_val_loss_epoch} (EarlyStop ep ${bundle.metrics.epochs_completed})`}
              icon={TrendingDown}
              tone="amber"
            />
            <KpiCard
              label="Best mAP@0.5"
              value={bundle.metrics.best_val_map50.toFixed(4)}
              subtext={`Epoch ${bundle.metrics.best_val_map50_epoch} · Modest from-scratch CPU baseline`}
              icon={Activity}
              tone="amber"
            />
            <KpiCard
              label="Indexed RAG Chunks"
              value={1 + bundle.instances.categories.length + bundle.instances.images.length + 1 + bundle.metrics.history.length}
              subtext="ChromaDB (all-MiniLM-L6-v2, cosine top-k=6)"
              icon={Bot}
              tone="green"
            />
          </div>

          {/* Interactive 3-Phase Pipeline Flow */}
          <SectionCard
            title="Three-Phase System Architecture"
            subtitle="Click any phase node to inspect its artifacts, inputs, and role in the pipeline"
          >
            <div className="h-[260px] w-full rounded-lg border border-slate-800 bg-[#0B1020]">
              <ReactFlow
                nodes={flowNodes}
                edges={flowEdges}
                nodeTypes={NODE_TYPES}
                fitView
                onNodeClick={(_, node) => setSelectedPhaseId(node.id)}
                proOptions={{ hideAttribution: true }}
              >
                <Background color="#1E293B" gap={20} />
                <Controls />
              </ReactFlow>
            </div>

            <div className="mt-4 rounded-xl border border-slate-800 bg-[#0B1020]/80 p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-sm font-semibold text-blue-300">{activePhase.title}</h3>
                <Link
                  to={activePhase.route}
                  className="inline-flex items-center gap-1 text-xs font-medium text-violet-300 hover:text-violet-200"
                >
                  <span>Explore Phase Details</span>
                  <ArrowRight className="h-3.5 w-3.5" />
                </Link>
              </div>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-300">{activePhase.summary}</p>
              <div className="mt-3 flex flex-wrap gap-2">
                {activePhase.artifacts.map((art) => (
                  <span
                    key={art}
                    className="inline-flex items-center gap-1.5 rounded-md border border-slate-800 bg-[#151C2C] px-2.5 py-1 font-mono text-[11px] text-slate-300"
                  >
                    <FolderGit2 className="h-3 w-3 text-blue-400" />
                    {art}
                  </span>
                ))}
              </div>
            </div>
          </SectionCard>
        </div>
      )}
    </PipelineStateGuard>
  );
};
