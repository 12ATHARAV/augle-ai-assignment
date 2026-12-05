import React, { useMemo, useState } from 'react';
import {
  Background,
  Controls,
  MarkerType,
  ReactFlow,
  type Edge,
  type Node,
} from '@xyflow/react';
import { ArrowRight, Code2, Cpu, Info, Sparkles } from 'lucide-react';
import { FlowNodeCard } from '../components/FlowNodeCard';
import { SectionCard } from '../components/SectionCard';
import { CV_PIPELINE_NODES } from '../data/staticReference';

const NODE_TYPES = { pipelineNode: FlowNodeCard };

export const CvPipelinePage: React.FC = () => {
  const [selectedId, setSelectedId] = useState<string>('gdino');

  const flowNodes: Node[] = useMemo(
    () =>
      CV_PIPELINE_NODES.map((spec, idx) => ({
        id: spec.id,
        type: 'pipelineNode',
        position: {
          x: (idx % 4) * 265 + 20,
          y: idx < 4 ? 35 : 185,
        },
        data: {
          label: spec.label,
          subtitle: spec.subtitle,
          tag: spec.tag,
          accent: spec.accent,
          selected: spec.id === selectedId,
        },
      })),
    [selectedId],
  );

  const flowEdges: Edge[] = useMemo(() => {
    const edges: Edge[] = [];
    for (let i = 0; i < CV_PIPELINE_NODES.length - 1; i++) {
      edges.push({
        id: `cv-edge-${i}`,
        source: CV_PIPELINE_NODES[i].id,
        target: CV_PIPELINE_NODES[i + 1].id,
        animated: true,
        style: { stroke: '#60A5FA', strokeWidth: 2 },
        markerEnd: { type: MarkerType.ArrowClosed, color: '#60A5FA' },
      });
    }
    return edges;
  }, []);

  const activeNode =
    CV_PIPELINE_NODES.find((n) => n.id === selectedId) ?? CV_PIPELINE_NODES[0];

  return (
    <div className="space-y-6">
      <SectionCard
        title="Computer Vision Data & Annotation Pipeline"
        subtitle="Click any stage node in the interactive React Flow graph to inspect its design, input, and output"
      >
        <div className="h-[340px] w-full rounded-lg border border-slate-800 bg-[#0B1020]">
          <ReactFlow
            nodes={flowNodes}
            edges={flowEdges}
            nodeTypes={NODE_TYPES}
            fitView
            onNodeClick={(_, node) => setSelectedId(node.id)}
            proOptions={{ hideAttribution: true }}
          >
            <Background color="#1E293B" gap={20} />
            <Controls />
          </ReactFlow>
        </div>
      </SectionCard>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Node Explanation Inspector */}
        <SectionCard
          title={`Stage Inspector: ${activeNode.label}`}
          subtitle="Click nodes above or select quick tabs below"
          badge={
            <span className="rounded border border-blue-500/30 bg-blue-500/10 px-2 py-0.5 font-mono text-[11px] text-blue-300">
              {activeNode.tag}
            </span>
          }
          className="lg:col-span-7"
        >
          <div className="mb-4 flex flex-wrap gap-1.5">
            {CV_PIPELINE_NODES.map((n) => (
              <button
                key={n.id}
                type="button"
                onClick={() => setSelectedId(n.id)}
                className={`rounded-md border px-2.5 py-1 text-xs font-medium transition-colors ${
                  n.id === selectedId
                    ? 'border-blue-500/50 bg-blue-500/20 text-blue-200'
                    : 'border-slate-800 bg-[#0B1020] text-slate-400 hover:text-slate-200'
                }`}
              >
                {n.label}
              </button>
            ))}
          </div>

          <div className="space-y-3 text-xs">
            <div className="rounded-lg border border-slate-800 bg-[#0B1020] p-3.5">
              <p className="font-semibold text-blue-300">What it does</p>
              <p className="mt-1 leading-relaxed text-slate-300">{activeNode.what}</p>
            </div>
            <div className="rounded-lg border border-slate-800 bg-[#0B1020] p-3.5">
              <p className="font-semibold text-violet-300">Why it was selected</p>
              <p className="mt-1 leading-relaxed text-slate-300">{activeNode.why}</p>
            </div>
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div className="rounded-lg border border-slate-800 bg-[#0B1020] p-3.5">
                <p className="flex items-center gap-1.5 font-semibold text-amber-300">
                  <ArrowRight className="h-3.5 w-3.5" />
                  Input Received
                </p>
                <p className="mt-1 font-mono text-[11px] leading-relaxed text-slate-300">
                  {activeNode.input}
                </p>
              </div>
              <div className="rounded-lg border border-slate-800 bg-[#0B1020] p-3.5">
                <p className="flex items-center gap-1.5 font-semibold text-emerald-300">
                  <Sparkles className="h-3.5 w-3.5" />
                  Output Generated
                </p>
                <p className="mt-1 font-mono text-[11px] leading-relaxed text-slate-300">
                  {activeNode.output}
                </p>
              </div>
            </div>
            <div className="flex items-center gap-2 font-mono text-[11px] text-slate-400">
              <Code2 className="h-3.5 w-3.5 text-slate-500" />
              <span>Implementation: {activeNode.codeFile}</span>
            </div>
          </div>
        </SectionCard>

        {/* Grounding DINO Details Card */}
        <SectionCard
          title="Zero-Shot Auto-Labeler Specification"
          subtitle="Open-vocabulary object detection via HuggingFace transformers"
          className="lg:col-span-5"
        >
          <div className="space-y-3 text-xs">
            <div className="rounded-lg border border-violet-500/30 bg-violet-500/10 p-3.5">
              <div className="flex items-center gap-2 text-violet-200 font-semibold">
                <Cpu className="h-4 w-4" />
                <span>Model ID</span>
              </div>
              <p className="mt-1 font-mono text-sm text-slate-100">
                IDEA-Research/grounding-dino-tiny
              </p>
              <p className="mt-1 text-[11px] text-slate-300">
                CPU inference size: <code className="text-violet-200">480×640</code> (~7.5s/image,
                ~3× faster than 800×1333)
              </p>
            </div>

            <div className="rounded-lg border border-slate-800 bg-[#0B1020] p-3.5">
              <p className="font-semibold text-slate-200">Detected Classes &amp; Text Prompts</p>
              <ul className="mt-2 space-y-2">
                <li className="flex items-center justify-between rounded border border-slate-800/80 px-2.5 py-1.5">
                  <code className="font-mono text-blue-300">1 · robotic_arm</code>
                  <span className="text-[11px] text-slate-400">&quot;industrial robotic arm&quot;</span>
                </li>
                <li className="flex items-center justify-between rounded border border-slate-800/80 px-2.5 py-1.5">
                  <code className="font-mono text-emerald-300">2 · gripper</code>
                  <span className="text-[11px] text-slate-400">&quot;robotic gripper&quot;</span>
                </li>
                <li className="flex items-center justify-between rounded border border-slate-800/80 px-2.5 py-1.5">
                  <code className="font-mono text-violet-300">3 · base_pedestal</code>
                  <span className="text-[11px] text-slate-400">&quot;robot base pedestal&quot;</span>
                </li>
              </ul>
            </div>

            <div className="rounded-lg border border-slate-800 bg-[#0B1020] p-3.5">
              <p className="flex items-center gap-1.5 font-semibold text-slate-200">
                <Info className="h-3.5 w-3.5 text-blue-400" />
                Post-Processing Thresholds
              </p>
              <div className="mt-2 grid grid-cols-2 gap-2 font-mono text-[11px] text-slate-300">
                <div>box_threshold: 0.25</div>
                <div>text_threshold: 0.22</div>
                <div>nms_iou: 0.50</div>
                <div>min_box_px: 16px</div>
                <div>min_area_ratio: 0.002</div>
                <div>max_area_ratio: 0.95</div>
              </div>
            </div>
          </div>
        </SectionCard>
      </div>
    </div>
  );
};
