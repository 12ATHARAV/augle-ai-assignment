import React from 'react';
import { Handle, Position, type NodeProps } from '@xyflow/react';

export interface PipelineFlowNodeData {
  label: string;
  subtitle: string;
  tag?: string;
  accent?: 'blue' | 'violet' | 'green' | 'amber';
  selected?: boolean;
  [key: string]: unknown;
}

const ACCENT_STYLES: Record<string, string> = {
  blue: 'border-blue-500/40 hover:border-blue-400',
  violet: 'border-violet-500/40 hover:border-violet-400',
  green: 'border-emerald-500/40 hover:border-emerald-400',
  amber: 'border-amber-500/40 hover:border-amber-400',
};

const TAG_STYLES: Record<string, string> = {
  blue: 'bg-blue-500/15 text-blue-300 border-blue-500/30',
  violet: 'bg-violet-500/15 text-violet-300 border-violet-500/30',
  green: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/30',
  amber: 'bg-amber-500/15 text-amber-300 border-amber-500/30',
};

export const FlowNodeCard: React.FC<NodeProps> = ({ data, selected }) => {
  const nodeData = data as PipelineFlowNodeData;
  const accent = nodeData.accent ?? 'blue';
  const isSelected = Boolean(selected || nodeData.selected);

  return (
    <div
      className={`min-w-[185px] max-w-[230px] rounded-xl border bg-[#151C2C] px-3.5 py-2.5 shadow-lg transition-all ${
        ACCENT_STYLES[accent]
      } ${isSelected ? 'ring-2 ring-blue-400/70 bg-[#1B2438]' : ''}`}
    >
      <Handle
        type="target"
        position={Position.Left}
        className="!h-2.5 !w-2.5 !border-slate-900 !bg-blue-400"
      />
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-semibold text-slate-100">{nodeData.label}</span>
        {nodeData.tag && (
          <span
            className={`rounded border px-1.5 py-0.5 font-mono text-[10px] ${TAG_STYLES[accent]}`}
          >
            {nodeData.tag}
          </span>
        )}
      </div>
      <p className="mt-1 text-[11px] leading-snug text-slate-400">{nodeData.subtitle}</p>
      <Handle
        type="source"
        position={Position.Right}
        className="!h-2.5 !w-2.5 !border-slate-900 !bg-violet-400"
      />
    </div>
  );
};
