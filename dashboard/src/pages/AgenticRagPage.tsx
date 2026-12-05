import React, { useMemo, useState } from 'react';
import {
  Background,
  Controls,
  MarkerType,
  ReactFlow,
  type Edge,
  type Node,
} from '@xyflow/react';
import {
  Bot,
  Database,
  FileSearch,
  Info,
  Play,
  Terminal,
  Wrench,
} from 'lucide-react';
import { FlowNodeCard } from '../components/FlowNodeCard';
import { PipelineStateGuard } from '../components/PipelineStateGuard';
import { SectionCard } from '../components/SectionCard';
import { PYTHON_TOOLS_META } from '../data/staticReference';
import type { ProjectDatasetBundle } from '../types/pipeline';

const NODE_TYPES = { pipelineNode: FlowNodeCard };

const RAG_FLOW_STEPS = [
  { id: 'sources', label: 'COCO JSON + Metrics', subtitle: 'instances.json & metrics_log.json', tag: 'Input', accent: 'blue' },
  { id: 'chunking', label: 'Semantic Chunking', subtitle: '189 domain-aware chunks', tag: 'Parser', accent: 'violet' },
  { id: 'embedder', label: 'all-MiniLM-L6-v2', subtitle: 'Local 384-D embeddings', tag: 'CPU', accent: 'blue' },
  { id: 'embgen', label: 'Embedding Generation', subtitle: 'Batch size 64 upsert', tag: 'Vectors', accent: 'blue' },
  { id: 'chroma', label: 'ChromaDB', subtitle: 'Persistent ./chroma_db', tag: 'Cosine', accent: 'green' },
  { id: 'sim', label: 'Similarity Search', subtitle: 'Top-k = 6 retrieval', tag: 'RAG', accent: 'green' },
  { id: 'llm', label: 'Groq / Gemini LLM', subtitle: 'gpt-oss-120b / gemini-2.5-flash', tag: 'Agent', accent: 'violet' },
  { id: 'tools', label: 'Python Tool Calling', subtitle: '4 exact JSON calculators', tag: 'Max 6 iter', accent: 'amber' },
  { id: 'final', label: 'Final Auditing Response', subtitle: 'Grounded + cited sources', tag: 'Output', accent: 'green' },
] as const;

const PREDEFINED_QUERY_BUTTONS = [
  { id: 1, prompt: 'Are there suspiciously small bounding boxes?', hint: 'Triggers find_small_boxes()' },
  { id: 2, prompt: 'Is my dataset class-imbalanced?', hint: 'Triggers class_distribution() + bbox_area_stats()' },
  { id: 3, prompt: 'Show me dataset image information.', hint: 'RAG-only retrieval (0 tools)' },
  { id: 4, prompt: 'How did my model perform?', hint: 'Triggers get_training_summary()' },
];

function executeLocalJsonTool(toolIndex: number, bundle: ProjectDatasetBundle): string {
  const imageById = new Map(bundle.instances.images.map((im) => [im.id, im]));
  const catById = new Map(bundle.instances.categories.map((c) => [c.id, c.name]));

  if (toolIndex === 0) {
    const matches = bundle.instances.annotations
      .map((ann) => {
        const im = imageById.get(ann.image_id);
        const ratio = im ? ann.area / (im.width * im.height) : 0;
        return {
          annotation_id: ann.id,
          file_name: im?.file_name ?? 'unknown',
          category: catById.get(ann.category_id) ?? 'unknown',
          area_px: ann.area,
          area_ratio: Number(ratio.toFixed(6)),
        };
      })
      .filter((m) => m.area_ratio <= 0.01)
      .sort((a, b) => a.area_ratio - b.area_ratio);
    return JSON.stringify(
      {
        max_area_ratio: 0.01,
        matching_small_boxes_count: matches.length,
        smallest_5_examples: matches.slice(0, 5),
      },
      null,
      2,
    );
  }

  if (toolIndex === 1) {
    return JSON.stringify(
      {
        total_images: bundle.instances.images.length,
        total_annotations: bundle.instances.annotations.length,
        imbalance_ratio_max_to_min: bundle.imbalanceRatio,
        counts: Object.fromEntries(bundle.classStats.map((c) => [c.name, c.count])),
        percentages: Object.fromEntries(bundle.classStats.map((c) => [c.name, c.percentage])),
      },
      null,
      2,
    );
  }

  if (toolIndex === 2) {
    return JSON.stringify(
      Object.fromEntries(
        bundle.classStats.map((c) => [
          c.name,
          {
            count: c.count,
            min_px: Number(c.minArea.toFixed(2)),
            median_px: Number(c.medianArea.toFixed(2)),
            mean_px: Number(c.meanArea.toFixed(2)),
            max_px: Number(c.maxArea.toFixed(2)),
          },
        ]),
      ),
      null,
      2,
    );
  }

  const m = bundle.metrics;
  const lastEp = m.history[m.history.length - 1];
  return JSON.stringify(
    {
      model: m.model,
      trainable_params: m.trainable_params,
      epochs_completed: m.epochs_completed,
      early_stopped: m.early_stopped,
      best_val_loss_epoch: m.best_val_loss_epoch,
      best_val_loss: m.best_val_loss,
      best_val_map50_epoch: m.best_val_map50_epoch,
      best_val_map50: m.best_val_map50,
      final_overfitting_gap: Number((lastEp.val_loss - lastEp.train_loss).toFixed(4)),
    },
    null,
    2,
  );
}

export const AgenticRagPage: React.FC = () => {
  const [selectedQueryId, setSelectedQueryId] = useState<number>(1);
  const [activeToolIdx, setActiveToolIdx] = useState<number>(0);

  const flowNodes: Node[] = useMemo(
    () =>
      RAG_FLOW_STEPS.map((st, idx) => ({
        id: st.id,
        type: 'pipelineNode',
        position: {
          x: (idx % 5) * 235 + 15,
          y: idx < 5 ? 30 : 180,
        },
        data: {
          label: st.label,
          subtitle: st.subtitle,
          tag: st.tag,
          accent: st.accent,
        },
      })),
    [],
  );

  const flowEdges: Edge[] = useMemo(() => {
    const edges: Edge[] = [];
    for (let i = 0; i < RAG_FLOW_STEPS.length - 1; i++) {
      edges.push({
        id: `rag-e-${i}`,
        source: RAG_FLOW_STEPS[i].id,
        target: RAG_FLOW_STEPS[i + 1].id,
        animated: true,
        style: { stroke: '#8B5CF6', strokeWidth: 2 },
        markerEnd: { type: MarkerType.ArrowClosed, color: '#8B5CF6' },
      });
    }
    return edges;
  }, []);

  return (
    <PipelineStateGuard>
      {(bundle) => {
        const activeTrace =
          bundle.demoTraces.find((t) => t.id === selectedQueryId) ?? bundle.demoTraces[0];
        const liveToolResult = executeLocalJsonTool(activeToolIdx, bundle);

        return (
          <div className="space-y-6">
            {/* Explicit Recorded Demo Disclosure */}
            <div className="rounded-xl border border-blue-500/35 bg-blue-950/25 p-4">
              <div className="flex items-start gap-3">
                <Info className="mt-0.5 h-5 w-5 shrink-0 text-blue-400" />
                <div className="text-xs leading-relaxed text-slate-200">
                  <p className="font-semibold text-blue-300">
                    Recorded Repository Demo Mode (No Live Browser LLM API Key Exposed)
                  </p>
                  <p className="mt-1 text-slate-300">
                    For security, no Groq or Gemini API credentials are bundled in this static web
                    frontend. The query traces below display the{' '}
                    <strong>exact recorded execution</strong> from{' '}
                    <code className="text-blue-200">outputs/demo_run.md</code> (run via{' '}
                    <code className="text-blue-200">python llm_auditor.py --demo</code>), while the
                    4 Python Tool Inspectors compute live statistics directly from{' '}
                    <code className="text-blue-200">instances.json</code> and{' '}
                    <code className="text-blue-200">metrics_log.json</code>.
                  </p>
                </div>
              </div>
            </div>

            {/* RAG Architecture Diagram + Config */}
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
              <SectionCard
                title="Agentic RAG Architecture (llm_auditor.py)"
                subtitle="Dense vector search combined with iterative Python tool calling"
                className="lg:col-span-8"
              >
                <div className="h-[320px] w-full rounded-lg border border-slate-800 bg-[#0B1020]">
                  <ReactFlow
                    nodes={flowNodes}
                    edges={flowEdges}
                    nodeTypes={NODE_TYPES}
                    fitView
                    proOptions={{ hideAttribution: true }}
                  >
                    <Background color="#1E293B" gap={20} />
                    <Controls />
                  </ReactFlow>
                </div>
              </SectionCard>

              <SectionCard
                title="Actual RAG Configuration"
                subtitle="Verified settings from config.py"
                className="lg:col-span-4"
              >
                <div className="space-y-2 font-mono text-xs">
                  <div className="flex justify-between rounded-lg border border-slate-800 bg-[#0B1020] px-3 py-2">
                    <span className="text-slate-400">Embedding Model</span>
                    <span className="text-blue-300">all-MiniLM-L6-v2</span>
                  </div>
                  <div className="flex justify-between rounded-lg border border-slate-800 bg-[#0B1020] px-3 py-2">
                    <span className="text-slate-400">Vector Database</span>
                    <span className="text-emerald-300">ChromaDB (./chroma_db)</span>
                  </div>
                  <div className="flex justify-between rounded-lg border border-slate-800 bg-[#0B1020] px-3 py-2">
                    <span className="text-slate-400">Indexed Chunks</span>
                    <span className="text-slate-100">189 (cosine)</span>
                  </div>
                  <div className="flex justify-between rounded-lg border border-slate-800 bg-[#0B1020] px-3 py-2">
                    <span className="text-slate-400">Retrieval Top-k</span>
                    <span className="text-slate-100">6</span>
                  </div>
                  <div className="flex justify-between rounded-lg border border-slate-800 bg-[#0B1020] px-3 py-2">
                    <span className="text-slate-400">Primary LLM (Groq)</span>
                    <span className="text-violet-300">openai/gpt-oss-120b</span>
                  </div>
                  <div className="flex justify-between rounded-lg border border-slate-800 bg-[#0B1020] px-3 py-2">
                    <span className="text-slate-400">Alternative LLM</span>
                    <span className="text-violet-300">gemini-2.5-flash</span>
                  </div>
                  <div className="flex justify-between rounded-lg border border-slate-800 bg-[#0B1020] px-3 py-2">
                    <span className="text-slate-400">Max Agent Iters</span>
                    <span className="text-amber-300">6</span>
                  </div>
                </div>
              </SectionCard>
            </div>

            {/* 4 Python Tools + Live JSON Execution */}
            <SectionCard
              title="Exact Python Auditing Tools (DatasetAuditTools)"
              subtitle="Click any tool to run its exact calculation on the loaded repository JSONs"
              badge={<Wrench className="h-4 w-4 text-amber-400" />}
            >
              <div className="grid grid-cols-1 gap-3 md:grid-cols-2 lg:grid-cols-4">
                {PYTHON_TOOLS_META.map((tool, idx) => (
                  <button
                    key={tool.name}
                    type="button"
                    onClick={() => setActiveToolIdx(idx)}
                    className={`rounded-xl border p-3.5 text-left transition-all ${
                      activeToolIdx === idx
                        ? 'border-amber-400/60 bg-amber-500/10 ring-1 ring-amber-400/30'
                        : 'border-slate-800 bg-[#0B1020] hover:border-slate-700'
                    }`}
                  >
                    <p className="break-all font-mono text-xs font-semibold text-amber-300">
                      {tool.name}
                    </p>
                    <p className="mt-1.5 text-xs leading-relaxed text-slate-300">{tool.purpose}</p>
                    <p className="mt-2 font-mono text-[11px] text-emerald-300">
                      {tool.sampleFinding}
                    </p>
                  </button>
                ))}
              </div>

              <div className="mt-4 rounded-xl border border-slate-800 bg-[#0B1020] p-4">
                <div className="mb-2 flex items-center justify-between">
                  <span className="inline-flex items-center gap-2 font-mono text-xs text-amber-300">
                    <Play className="h-3.5 w-3.5" />
                    Live Browser Execution: {PYTHON_TOOLS_META[activeToolIdx].name}
                  </span>
                  <span className="text-[11px] text-slate-400">
                    Computed from instances.json &amp; metrics_log.json
                  </span>
                </div>
                <pre className="max-h-56 overflow-auto font-mono text-[11px] text-emerald-300">
                  {liveToolResult}
                </pre>
              </div>
            </SectionCard>

            {/* Interactive Predefined Demo Console */}
            <SectionCard
              title="Interactive Audit Demo Console (Recorded outputs/demo_run.md)"
              subtitle="Select any of the 4 benchmark audit queries to inspect retrieved chunks, tool calls, and grounded LLM answers"
              badge={
                <span className="rounded border border-amber-500/35 bg-amber-500/10 px-2 py-0.5 font-mono text-[11px] text-amber-300">
                  Recorded Demo Trace
                </span>
              }
            >
              <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
                {PREDEFINED_QUERY_BUTTONS.map((btn) => (
                  <button
                    key={btn.id}
                    type="button"
                    onClick={() => setSelectedQueryId(btn.id)}
                    className={`rounded-xl border p-3 text-left transition-all ${
                      selectedQueryId === btn.id
                        ? 'border-violet-400 bg-violet-500/15 ring-1 ring-violet-400/40'
                        : 'border-slate-800 bg-[#0B1020] hover:border-slate-700'
                    }`}
                  >
                    <p className="text-xs font-semibold text-slate-100">
                      Query {btn.id}: &quot;{btn.prompt}&quot;
                    </p>
                    <p className="mt-1 font-mono text-[11px] text-violet-300">{btn.hint}</p>
                  </button>
                ))}
              </div>

              {activeTrace && (
                <div className="mt-5 space-y-4">
                  {/* Question & Provider */}
                  <div className="rounded-xl border border-slate-800 bg-[#0B1020] p-4">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="inline-flex items-center gap-2 text-xs font-semibold text-blue-300">
                        <Terminal className="h-4 w-4" />
                        Recorded User Query #{activeTrace.id}
                      </span>
                      <span className="rounded border border-slate-700 bg-slate-800/80 px-2 py-0.5 font-mono text-[11px] text-slate-300">
                        Provider: {activeTrace.provider}
                      </span>
                    </div>
                    <p className="mt-2 text-sm font-medium text-slate-100">{activeTrace.query}</p>
                  </div>

                  {/* Retrieved Chunks + Tool Trace */}
                  <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                    <div className="rounded-xl border border-slate-800 bg-[#0B1020] p-4">
                      <h3 className="flex items-center gap-2 text-xs font-semibold text-emerald-300 uppercase">
                        <Database className="h-3.5 w-3.5" />
                        Retrieved ChromaDB Chunks (top_k = {activeTrace.retrievedChunks.length})
                      </h3>
                      <div className="mt-3 max-h-80 space-y-2 overflow-auto pr-1">
                        {activeTrace.retrievedChunks.map((ch) => (
                          <div
                            key={ch.chunkId}
                            className="rounded-lg border border-slate-800/90 bg-[#151C2C] p-2.5 text-[11px]"
                          >
                            <div className="flex items-center justify-between font-mono">
                              <span className="text-blue-300">{ch.chunkId}</span>
                              <span className="text-slate-400">cosine dist: {ch.distance}</span>
                            </div>
                            <p className="mt-1 leading-relaxed text-slate-300">{ch.text}</p>
                          </div>
                        ))}
                      </div>
                    </div>

                    <div className="rounded-xl border border-slate-800 bg-[#0B1020] p-4">
                      <h3 className="flex items-center gap-2 text-xs font-semibold text-amber-300 uppercase">
                        <FileSearch className="h-3.5 w-3.5" />
                        Tool Calls &amp; Execution Results ({activeTrace.toolCalls.length})
                      </h3>
                      {activeTrace.toolCalls.length === 0 ? (
                        <div className="mt-3 rounded-lg border border-slate-800 bg-[#151C2C] p-4 text-xs text-slate-300">
                          <strong>No Python tools triggered.</strong> Answered directly from the
                          retrieved ChromaDB image-record chunks (RAG-only path).
                        </div>
                      ) : (
                        <div className="mt-3 max-h-80 space-y-3 overflow-auto pr-1">
                          {activeTrace.toolCalls.map((tc, i) => (
                            <div
                              key={`${tc.toolName}-${i}`}
                              className="rounded-lg border border-slate-800 bg-[#151C2C] p-2.5"
                            >
                              <p className="font-mono text-[11px] font-semibold text-amber-300">
                                Iter {tc.iteration} → {tc.toolName}({tc.argumentsJson})
                              </p>
                              <pre className="mt-2 max-h-44 overflow-auto rounded bg-[#0B1020] p-2 font-mono text-[10px] text-emerald-300">
                                {tc.resultJson}
                              </pre>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  </div>

                  {/* Final Response */}
                  <div className="rounded-xl border border-violet-500/35 bg-violet-950/15 p-4">
                    <h3 className="flex items-center gap-2 text-xs font-semibold text-violet-300 uppercase">
                      <Bot className="h-4 w-4" />
                      Recorded Grounded LLM Response
                    </h3>
                    <pre className="mt-2 whitespace-pre-wrap font-sans text-xs leading-relaxed text-slate-200">
                      {activeTrace.finalAnswer}
                    </pre>
                  </div>
                </div>
              )}
            </SectionCard>

            {/* Real CLI Screenshot */}
            <SectionCard
              title="Live Terminal Capture (Interactive Groq Session)"
              subtitle="Actual interactive run of `python llm_auditor.py --provider groq` using .env credentials"
            >
              <img
                src="/repo-data/images/screenshots/auditor_cli.jpg"
                alt="Interactive Agentic RAG CLI Screenshot"
                className="w-full max-w-3xl rounded-lg border border-slate-800"
              />
            </SectionCard>
          </div>
        );
      }}
    </PipelineStateGuard>
  );
};
