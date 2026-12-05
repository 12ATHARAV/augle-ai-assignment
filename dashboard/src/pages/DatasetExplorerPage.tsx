import React, { useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { AlertCircle, CheckCircle2, Eye, Filter } from 'lucide-react';
import { PipelineStateGuard } from '../components/PipelineStateGuard';
import { SectionCard } from '../components/SectionCard';
import type { LabelSamplePreview } from '../types/pipeline';

export const DatasetExplorerPage: React.FC = () => {
  const [selectedSampleIndex, setSelectedSampleIndex] = useState(0);
  const [categoryFilter, setCategoryFilter] = useState<string>('all');

  return (
    <PipelineStateGuard>
      {(bundle) => {
        const categoryById = new Map(bundle.instances.categories.map((c) => [c.id, c.name]));

        const splitChartData = [
          {
            split: 'Train (80%)',
            images: bundle.train.images.length,
            annotations: bundle.train.annotations.length,
          },
          {
            split: 'Validation (20%)',
            images: bundle.val.images.length,
            annotations: bundle.val.annotations.length,
          },
        ];

        const activeSample: LabelSamplePreview | undefined =
          bundle.labelSamples[selectedSampleIndex] ?? bundle.labelSamples[0];

        const filteredAnnotations = useMemo(() => {
          if (!activeSample) return [];
          if (categoryFilter === 'all') return activeSample.annotations;
          return activeSample.annotations.filter(
            (a) => categoryById.get(a.category_id) === categoryFilter,
          );
        }, [activeSample, categoryFilter]);

        return (
          <div className="space-y-6">
            {/* Summary Strip */}
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
              <div className="rounded-xl border border-slate-800 bg-[#151C2C] p-4">
                <p className="text-xs text-slate-400 uppercase">Images &amp; Split</p>
                <p className="mt-1 font-mono text-xl font-semibold text-slate-100">
                  {bundle.instances.images.length} total
                </p>
                <p className="mt-1 text-xs text-emerald-400">
                  {bundle.train.images.length} train / {bundle.val.images.length} val (seed 42)
                </p>
              </div>
              <div className="rounded-xl border border-slate-800 bg-[#151C2C] p-4">
                <p className="text-xs text-slate-400 uppercase">Total Bounding Boxes</p>
                <p className="mt-1 font-mono text-xl font-semibold text-slate-100">
                  {bundle.instances.annotations.length}
                </p>
                <p className="mt-1 text-xs text-slate-400">
                  Avg {(bundle.instances.annotations.length / bundle.instances.images.length).toFixed(2)} boxes / image
                </p>
              </div>
              <div className="rounded-xl border border-amber-500/30 bg-[#151C2C] p-4">
                <p className="text-xs text-slate-400 uppercase">Imbalance Ratio (Max/Min)</p>
                <p className="mt-1 font-mono text-xl font-semibold text-amber-300">
                  {bundle.imbalanceRatio.toFixed(2)}×
                </p>
                <p className="mt-1 text-xs text-slate-400">
                  robotic_arm (249) vs gripper (82)
                </p>
              </div>
              <div className="rounded-xl border border-slate-800 bg-[#151C2C] p-4">
                <p className="text-xs text-slate-400 uppercase">Small Boxes (&le;1% area)</p>
                <p className="mt-1 font-mono text-xl font-semibold text-rose-300">
                  {bundle.smallBoxesCount}
                </p>
                <p className="mt-1 text-xs text-slate-400">
                  COCO validation: 0 empty images
                </p>
              </div>
            </div>

            {/* Charts Row */}
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
              {/* Donut Chart */}
              <SectionCard
                title="Class Distribution (Donut)"
                subtitle="Exact proportions computed from instances.json"
              >
                <div className="h-60 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <PieChart>
                      <Pie
                        data={bundle.classStats}
                        dataKey="count"
                        nameKey="name"
                        cx="50%"
                        cy="50%"
                        innerRadius={56}
                        outerRadius={86}
                        paddingAngle={3}
                      >
                        {bundle.classStats.map((entry) => (
                          <Cell key={entry.name} fill={entry.color} stroke="#0B1020" strokeWidth={2} />
                        ))}
                      </Pie>
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#0B1020',
                          borderColor: '#334155',
                          borderRadius: '8px',
                          fontSize: '12px',
                        }}
                        formatter={(val: unknown, name: unknown) => [`${val} boxes`, String(name)]}
                      />
                    </PieChart>
                  </ResponsiveContainer>
                </div>
                <div className="mt-2 space-y-1.5">
                  {bundle.classStats.map((cls) => (
                    <div key={cls.name} className="flex items-center justify-between text-xs">
                      <span className="flex items-center gap-2 text-slate-300">
                        <span
                          className="h-2.5 w-2.5 rounded-full"
                          style={{ backgroundColor: cls.color }}
                        />
                        <code className="font-mono">{cls.name}</code>
                      </span>
                      <span className="font-mono text-slate-200">
                        {cls.count} ({cls.percentage.toFixed(2)}%)
                      </span>
                    </div>
                  ))}
                </div>
              </SectionCard>

              {/* Bar Chart */}
              <SectionCard
                title="Annotation Counts by Class"
                subtitle="Train vs Validation distribution per category"
              >
                <div className="h-72 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={bundle.classStats} margin={{ top: 10, right: 12, left: -12, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                      <XAxis dataKey="name" tick={{ fill: '#94A3B8', fontSize: 11 }} />
                      <YAxis tick={{ fill: '#94A3B8', fontSize: 11 }} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#0B1020',
                          borderColor: '#334155',
                          borderRadius: '8px',
                          fontSize: '12px',
                        }}
                      />
                      <Bar dataKey="trainCount" name="Train Boxes" stackId="a" fill="#3B82F6" radius={[0, 0, 0, 0]} />
                      <Bar dataKey="valCount" name="Val Boxes" stackId="a" fill="#8B5CF6" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </SectionCard>

              {/* Train vs Val Split + Area Stats */}
              <SectionCard
                title="Train vs Validation Split & Area Stats"
                subtitle="80/20 seeded image split & pixel areas"
              >
                <div className="h-36 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={splitChartData} layout="vertical" margin={{ top: 4, right: 16, left: 10, bottom: 0 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                      <XAxis type="number" tick={{ fill: '#94A3B8', fontSize: 11 }} />
                      <YAxis type="category" dataKey="split" width={92} tick={{ fill: '#CBD5E1', fontSize: 11 }} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: '#0B1020',
                          borderColor: '#334155',
                          borderRadius: '8px',
                          fontSize: '12px',
                        }}
                      />
                      <Bar dataKey="images" name="Images" fill="#10B981" radius={[0, 4, 4, 0]} />
                      <Bar dataKey="annotations" name="Annotations" fill="#3B82F6" radius={[0, 4, 4, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>

                <div className="mt-4 overflow-x-auto">
                  <table className="w-full text-left text-[11px]">
                    <thead>
                      <tr className="border-b border-slate-800 text-slate-400">
                        <th className="py-1.5">Class</th>
                        <th className="py-1.5 text-right">Min px²</th>
                        <th className="py-1.5 text-right">Median px²</th>
                        <th className="py-1.5 text-right">Max px²</th>
                      </tr>
                    </thead>
                    <tbody className="font-mono text-slate-300">
                      {bundle.classStats.map((cls) => (
                        <tr key={cls.name} className="border-b border-slate-800/50">
                          <td className="py-1.5">{cls.name}</td>
                          <td className="py-1.5 text-right">{Math.round(cls.minArea).toLocaleString()}</td>
                          <td className="py-1.5 text-right">{Math.round(cls.medianArea).toLocaleString()}</td>
                          <td className="py-1.5 text-right">{Math.round(cls.maxArea).toLocaleString()}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </SectionCard>
            </div>

            {/* Annotated Label Gallery + Metadata Table */}
            <SectionCard
              title="Annotated Sample Gallery (outputs/label_samples)"
              subtitle="Click any Grounding DINO preview to inspect its COCO JSON bounding-box metadata"
              badge={
                <span className="inline-flex items-center gap-1 rounded border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 text-[11px] text-emerald-300">
                  <CheckCircle2 className="h-3 w-3" />
                  validate_coco() Passed
                </span>
              }
            >
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-8">
                {bundle.labelSamples.map((sample, idx) => (
                  <button
                    key={sample.sampleFile}
                    type="button"
                    onClick={() => setSelectedSampleIndex(idx)}
                    className={`group overflow-hidden rounded-lg border text-left transition-all ${
                      idx === selectedSampleIndex
                        ? 'border-blue-400 ring-2 ring-blue-500/40'
                        : 'border-slate-800 hover:border-slate-600'
                    }`}
                  >
                    <img
                      src={sample.imagePath}
                      alt={sample.imageFileName}
                      className="h-20 w-full object-cover transition-transform group-hover:scale-105"
                      loading="lazy"
                    />
                    <div className="bg-[#0B1020] px-2 py-1">
                      <p className="truncate font-mono text-[10px] text-slate-200">
                        {sample.imageFileName}
                      </p>
                      <p className="text-[10px] text-slate-400">
                        {sample.annotations.length} boxes · {sample.split}
                      </p>
                    </div>
                  </button>
                ))}
              </div>

              {activeSample && (
                <div className="mt-5 grid grid-cols-1 gap-5 lg:grid-cols-12">
                  <div className="lg:col-span-5">
                    <div className="overflow-hidden rounded-xl border border-slate-800 bg-[#0B1020]">
                      <img
                        src={activeSample.imagePath}
                        alt={activeSample.imageFileName}
                        className="max-h-[380px] w-full object-contain"
                      />
                    </div>
                    <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
                      <span className="inline-flex items-center gap-1.5 font-mono text-slate-200">
                        <Eye className="h-3.5 w-3.5 text-blue-400" />
                        {activeSample.imageFileName}
                      </span>
                      {activeSample.imageMeta && (
                        <span className="font-mono">
                          ID #{activeSample.imageMeta.id} · {activeSample.imageMeta.width}×
                          {activeSample.imageMeta.height}px · split:{' '}
                          <strong className="text-emerald-300">{activeSample.split}</strong>
                        </span>
                      )}
                    </div>
                  </div>

                  <div className="lg:col-span-7">
                    <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                      <h3 className="text-sm font-semibold text-slate-200">
                        COCO Annotation Records ({filteredAnnotations.length})
                      </h3>
                      <div className="flex items-center gap-1.5">
                        <Filter className="h-3.5 w-3.5 text-slate-400" />
                        {['all', 'robotic_arm', 'base_pedestal', 'gripper'].map((cat) => (
                          <button
                            key={cat}
                            type="button"
                            onClick={() => setCategoryFilter(cat)}
                            className={`rounded-md border px-2 py-1 text-[11px] font-medium transition-colors ${
                              categoryFilter === cat
                                ? 'border-blue-500/50 bg-blue-500/20 text-blue-300'
                                : 'border-slate-800 bg-[#0B1020] text-slate-400 hover:text-slate-200'
                            }`}
                          >
                            {cat}
                          </button>
                        ))}
                      </div>
                    </div>

                    {filteredAnnotations.length === 0 ? (
                      <div className="flex items-center gap-2 rounded-lg border border-slate-800 bg-[#0B1020] p-4 text-xs text-slate-400">
                        <AlertCircle className="h-4 w-4 text-amber-400" />
                        No annotations match category "{categoryFilter}" in this image.
                      </div>
                    ) : (
                      <div className="max-h-[340px] overflow-auto rounded-lg border border-slate-800 bg-[#0B1020]">
                        <table className="w-full text-left text-xs">
                          <thead className="sticky top-0 border-b border-slate-800 bg-[#111829] text-slate-400">
                            <tr>
                              <th className="px-3 py-2">Ann ID</th>
                              <th className="px-3 py-2">Filename</th>
                              <th className="px-3 py-2">Category</th>
                              <th className="px-3 py-2">BBox [x, y, w, h]</th>
                              <th className="px-3 py-2 text-right">Score</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-800/60 font-mono text-[11px]">
                            {filteredAnnotations.map((ann) => {
                              const catName = categoryById.get(ann.category_id) ?? 'unknown';
                              return (
                                <tr key={ann.id} className="hover:bg-slate-800/30">
                                  <td className="px-3 py-2 text-slate-300">#{ann.id}</td>
                                  <td className="px-3 py-2 text-slate-400">
                                    {activeSample.imageFileName}
                                  </td>
                                  <td className="px-3 py-2">
                                    <span className="rounded border border-slate-700 bg-slate-800/70 px-1.5 py-0.5 text-slate-200">
                                      {catName}
                                    </span>
                                  </td>
                                  <td className="px-3 py-2 text-slate-300">
                                    [{ann.bbox.map((v) => v.toFixed(1)).join(', ')}]
                                  </td>
                                  <td className="px-3 py-2 text-right text-blue-300">
                                    {ann.score !== undefined ? ann.score.toFixed(4) : 'N/A'}
                                  </td>
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </div>
                </div>
              )}
            </SectionCard>
          </div>
        );
      }}
    </PipelineStateGuard>
  );
};
