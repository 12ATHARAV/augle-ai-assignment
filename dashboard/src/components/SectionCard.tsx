import React from 'react';

interface SectionCardProps {
  title: string;
  subtitle?: string;
  badge?: React.ReactNode;
  rightSlot?: React.ReactNode;
  children: React.ReactNode;
  className?: string;
}

export const SectionCard: React.FC<SectionCardProps> = ({
  title,
  subtitle,
  badge,
  rightSlot,
  children,
  className = '',
}) => {
  return (
    <section
      className={`rounded-xl border border-slate-800/90 bg-[#151C2C] p-5 shadow-sm ${className}`}
    >
      <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2.5">
            <h2 className="text-base font-semibold tracking-tight text-slate-100">{title}</h2>
            {badge}
          </div>
          {subtitle && <p className="mt-1 text-xs text-slate-400">{subtitle}</p>}
        </div>
        {rightSlot}
      </div>
      {children}
    </section>
  );
};
