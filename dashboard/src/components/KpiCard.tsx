import React from 'react';
import type { LucideIcon } from 'lucide-react';
import { motion } from 'framer-motion';

interface KpiCardProps {
  label: string;
  value: string | number;
  subtext?: string;
  icon: LucideIcon;
  tone?: 'blue' | 'violet' | 'green' | 'amber' | 'red';
}

const TONE_CLASSES: Record<NonNullable<KpiCardProps['tone']>, string> = {
  blue: 'bg-blue-500/10 text-blue-400 border-blue-500/25',
  violet: 'bg-violet-500/10 text-violet-400 border-violet-500/25',
  green: 'bg-emerald-500/10 text-emerald-400 border-emerald-500/25',
  amber: 'bg-amber-500/10 text-amber-400 border-amber-500/25',
  red: 'bg-rose-500/10 text-rose-400 border-rose-500/25',
};

export const KpiCard: React.FC<KpiCardProps> = ({
  label,
  value,
  subtext,
  icon: Icon,
  tone = 'blue',
}) => {
  return (
    <motion.div
      initial={{ opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25 }}
      className="group rounded-xl border border-slate-800/90 bg-[#151C2C] p-4 shadow-sm transition-colors hover:border-slate-700"
    >
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-xs font-medium tracking-wide text-slate-400 uppercase">{label}</p>
          <p className="mt-1.5 font-mono text-2xl font-semibold tracking-tight text-slate-100">
            {value}
          </p>
        </div>
        <div className={`rounded-lg border p-2 ${TONE_CLASSES[tone]}`}>
          <Icon className="h-4 w-4" />
        </div>
      </div>
      {subtext && <p className="mt-2 text-xs text-slate-400">{subtext}</p>}
    </motion.div>
  );
};
