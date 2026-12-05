import React, { useState } from 'react';
import { ArrowDown, Cpu, Layers } from 'lucide-react';
import { SectionCard } from '../components/SectionCard';
import { CNN_STAGES, DL_CONCEPTS } from '../data/staticReference';

export const ModelArchitecturePage: React.FC = () => {
  const [selectedStageId, setSelectedStageId] = useState('stage5');
  const activeStage = CNN_STAGES.find((s) => s.id === selectedStageId) ?? CNN_STAGES[0];

  return (
    <div className="space-y-6">
      {/* Architecture Header */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-800 bg-[#151C2C] p-4">
          <p className="text-xs text-slate-400 uppercase">Model Class</p>
          <p className="mt-1 font-mono text-lg font-semibold text-blue-300">RobotArmDetector</p>
          <p className="mt-1 text-xs text-slate-400">Custom ResNet + Single-Scale YOLO Head</p>
        </div>
        <div className="rounded-xl border border-slate-800 bg-[#151C2C] p-4">
          <p className="text-xs text-slate-400 uppercase">Trainable Parameters</p>
          <p className="mt-1 font-mono text-lg font-semibold text-violet-300">4,365,096</p>
          <p className="mt-1 text-xs text-slate-400">Zero pretrained / torchvision backbones</p>
        </div>
        <div className="rounded-xl border border-slate-800 bg-[#151C2C] p-4">
          <p className="text-xs text-slate-400 uppercase">Input -&gt; Output Tensor</p>
          <p className="mt-1 font-mono text-lg font-semibold text-slate-100">
            320×320×3 → 10×10×8
          </p>
          <p className="mt-1 text-xs text-slate-400">Total downsampling stride: 32 px/cell</p>
        </div>
        <div className="rounded-xl border border-slate-800 bg-[#151C2C] p-4">
          <p className="text-xs text-slate-400 uppercase">Channel Progression</p>
          <p className="mt-1 font-mono text-base font-semibold text-emerald-300">
            32 → 64 → 128 → 192 → 256
          </p>
          <p className="mt-1 text-xs text-slate-400">3×3 spatial + 1×1 projection shortcuts</p>
        </div>
      </div>

      {/* Interactive Stage-by-Stage Spatial Reduction */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <SectionCard
          title="Interactive Residual Backbone & Detection Head"
          subtitle="Click any stage to inspect spatial resolution, channel depth, and kernel operations"
          className="lg:col-span-7"
        >
          <div className="space-y-2">
            {CNN_STAGES.map((stage, idx) => {
              const barPct = Math.max(12, Math.round((stage.channelsOut / 256) * 100));
              const isSelected = stage.id === selectedStageId;
              return (
                <React.Fragment key={stage.id}>
                  <button
                    type="button"
                    onClick={() => setSelectedStageId(stage.id)}
                    className={`w-full rounded-xl border p-3 text-left transition-all ${
                      isSelected
                        ? 'border-blue-400 bg-blue-500/10 ring-1 ring-blue-500/40'
                        : 'border-slate-800 bg-[#0B1020] hover:border-slate-700'
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-xs font-semibold text-slate-100">{stage.name}</span>
                      <div className="flex items-center gap-2 font-mono text-[11px]">
                        <span className="rounded bg-slate-800 px-2 py-0.5 text-slate-300">
                          {stage.spatialOut}
                        </span>
                        <span className="rounded border border-violet-500/30 bg-violet-500/15 px-2 py-0.5 text-violet-300">
                          {stage.channelsOut} ch
                        </span>
                        <span className="text-slate-400">stride {stage.stride}</span>
                      </div>
                    </div>
                    <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                      <div
                        className="h-full rounded-full bg-gradient-to-r from-blue-500 to-violet-500"
                        style={{ width: `${barPct}%` }}
                      />
                    </div>
                  </button>
                  {idx < CNN_STAGES.length - 1 && (
                    <div className="flex justify-center py-0.5 text-slate-600">
                      <ArrowDown className="h-3.5 w-3.5" />
                    </div>
                  )}
                </React.Fragment>
              );
            })}
          </div>
        </SectionCard>

        {/* Stage Inspector + Head Decoding */}
        <div className="space-y-6 lg:col-span-5">
          <SectionCard
            title={`Selected Stage: ${activeStage.name}`}
            subtitle="Tensor transformation & layer mechanics"
          >
            <div className="space-y-3 text-xs">
              <div className="grid grid-cols-3 gap-2 font-mono text-center">
                <div className="rounded-lg border border-slate-800 bg-[#0B1020] p-2.5">
                  <span className="text-[10px] text-slate-400">IN CHANNELS</span>
                  <p className="mt-1 text-sm font-semibold text-slate-200">
                    {activeStage.channelsIn}
                  </p>
                </div>
                <div className="rounded-lg border border-slate-800 bg-[#0B1020] p-2.5">
                  <span className="text-[10px] text-slate-400">OUT CHANNELS</span>
                  <p className="mt-1 text-sm font-semibold text-violet-300">
                    {activeStage.channelsOut}
                  </p>
                </div>
                <div className="rounded-lg border border-slate-800 bg-[#0B1020] p-2.5">
                  <span className="text-[10px] text-slate-400">SPATIAL MAP</span>
                  <p className="mt-1 text-sm font-semibold text-blue-300">
                    {activeStage.spatialOut}
                  </p>
                </div>
              </div>

              <div className="rounded-lg border border-slate-800 bg-[#0B1020] p-3.5 leading-relaxed text-slate-300">
                {activeStage.details}
              </div>

              <div className="rounded-lg border border-slate-800 bg-[#0B1020] p-3.5">
                <p className="flex items-center gap-1.5 font-semibold text-slate-200">
                  <Layers className="h-3.5 w-3.5 text-blue-400" />
                  ResidualBlock Structure (train.py)
                </p>
                <pre className="mt-2 overflow-x-auto font-mono text-[10.5px] leading-relaxed text-slate-300">
{`x ──▶ Conv3x3(s) ─▶ BN ─▶ LReLU ─▶ Conv3x3 ─▶ BN ─┐
│                                                 (+) ─▶ LReLU
└──▶ Identity (or Conv1x1(s)+BN) ─────────────────┘`}
                </pre>
              </div>
            </div>
          </SectionCard>

          <SectionCard
            title="10×10 Detection Grid Head (8 Channels / Cell)"
            subtitle="Anchor-free single-scale prediction tensor (B, 8, 10, 10)"
          >
            <div className="grid grid-cols-2 gap-2 font-mono text-[11px]">
              <div className="rounded border border-blue-500/30 bg-blue-500/10 p-2.5">
                <span className="text-blue-300">[0] objectness</span>
                <p className="mt-0.5 text-slate-300">sigmoid(logit) ∈ (0,1)</p>
              </div>
              <div className="rounded border border-violet-500/30 bg-violet-500/10 p-2.5">
                <span className="text-violet-300">[1:3] center (tx, ty)</span>
                <p className="mt-0.5 text-slate-300">(grid + sigmoid(t)) / 10</p>
              </div>
              <div className="rounded border border-emerald-500/30 bg-emerald-500/10 p-2.5">
                <span className="text-emerald-300">[3:5] size (tw, th)</span>
                <p className="mt-0.5 text-slate-300">sigmoid(tw, th) ∈ (0,1]</p>
              </div>
              <div className="rounded border border-amber-500/30 bg-amber-500/10 p-2.5">
                <span className="text-amber-300">[5:8] class logits</span>
                <p className="mt-0.5 text-slate-300">3 classes via softmax</p>
              </div>
            </div>
          </SectionCard>
        </div>
      </div>

      {/* Core Deep Learning Concepts */}
      <SectionCard
        title="Deep Learning Building Blocks Explained"
        subtitle="Core architectural concepts implemented directly in train.py"
        badge={<Cpu className="h-4 w-4 text-violet-400" />}
      >
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
          {DL_CONCEPTS.map((c) => (
            <div key={c.term} className="rounded-lg border border-slate-800 bg-[#0B1020] p-3.5">
              <h3 className="text-xs font-semibold text-blue-300">{c.term}</h3>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-400">{c.desc}</p>
            </div>
          ))}
        </div>
      </SectionCard>
    </div>
  );
};
