import React, { useMemo, useState } from 'react';
import { CheckCircle2, RotateCcw, ShieldCheck } from 'lucide-react';
import { SectionCard } from '../components/SectionCard';
import { GEOMETRY_TESTS } from '../data/staticReference';

const STEPS_8 = [
  { id: 1, name: '1. Original Image', desc: 'Read raw BGR JPEG with OpenCV (cv2.imread) and convert BGR -> RGB. Example: 1600×1200 px.' },
  { id: 2, name: '2. Letterbox Resizing', desc: 'Scale uniformly s = min(320/W, 320/H) and pad symmetrically with gray (114) to 320×320.' },
  { id: 3, name: '3. Horizontal Flip', desc: 'With p=0.50, apply x -> -x reflection around center (160, 160) inside matrix F.' },
  { id: 4, name: '4. Rotation', desc: 'Rotate pixels and box corners around center within ±15 degrees.' },
  { id: 5, name: '5. Scaling', desc: 'Zoom uniformly within [0.85, 1.15] around center.' },
  { id: 6, name: '6. Translation', desc: 'Shift horizontally & vertically within ±8% of 320px (±25.6 px).' },
  { id: 7, name: '7. Shearing', desc: 'Apply horizontal/vertical shear within ±6 degrees.' },
  { id: 8, name: '8. Final Boxes + Filter', desc: 'Take [min_x, min_y, max_x, max_y] over all 4 transformed corners, clip to [0,320], drop <25% visible or <4px.' },
];

interface DemoBox {
  id: string;
  label: string;
  color: string;
  coords: [number, number, number, number]; // x1, y1, x2, y2 in 320x320 space
}

const DEMO_BOXES: DemoBox[] = [
  { id: 'arm', label: 'robotic_arm', color: '#3B82F6', coords: [70, 55, 210, 245] },
  { id: 'grip', label: 'gripper', color: '#10B981', coords: [165, 50, 235, 110] },
  { id: 'edge', label: 'edge_pedestal', color: '#F59E0B', coords: [268, 225, 316, 295] },
];

function computeAffine2x3(
  size: number,
  angleDeg: number,
  scale: number,
  txPx: number,
  tyPx: number,
  shearDeg: number,
  hflip: boolean,
): number[][] {
  const cx = size / 2;
  const cy = size / 2;

  const rad = (angleDeg * Math.PI) / 180;
  const sh = Math.tan((shearDeg * Math.PI) / 180);
  const cosA = Math.cos(rad);
  const sinA = Math.sin(rad);

  const mul = (A: number[][], B: number[][]) =>
    A.map((row) =>
      B[0].map((_, j) => row.reduce((sum, val, k) => sum + val * B[k][j], 0)),
    );

  const tOrigin = [
    [1, 0, -cx],
    [0, 1, -cy],
    [0, 0, 1],
  ];
  const flipM = [
    [hflip ? -1 : 1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];
  const scaleM = [
    [scale, 0, 0],
    [0, scale, 0],
    [0, 0, 1],
  ];
  const shearM = [
    [1, sh, 0],
    [sh * 0.5, 1, 0],
    [0, 0, 1],
  ];
  const rotM = [
    [cosA, -sinA, 0],
    [sinA, cosA, 0],
    [0, 0, 1],
  ];
  const tBack = [
    [1, 0, cx + txPx],
    [0, 1, cy + tyPx],
    [0, 0, 1],
  ];

  const mFull = mul(tBack, mul(rotM, mul(shearM, mul(scaleM, mul(flipM, tOrigin)))));
  return [mFull[0], mFull[1]];
}

export const OpenCvPreprocessingPage: React.FC = () => {
  const [activeStep, setActiveStep] = useState(8);
  const [angleDeg, setAngleDeg] = useState(12);
  const [scale, setScale] = useState(0.95);
  const [txFrac, setTxFrac] = useState(0.05);
  const [tyFrac, setTyFrac] = useState(-0.04);
  const [shearDeg, setShearDeg] = useState(4);
  const [hflip, setHflip] = useState(false);

  const size = 320;
  const txPx = txFrac * size;
  const tyPx = tyFrac * size;

  const matrix2x3 = useMemo(
    () => computeAffine2x3(size, angleDeg, scale, txPx, tyPx, shearDeg, hflip),
    [angleDeg, scale, txPx, tyPx, shearDeg, hflip],
  );

  const transformedBoxes = useMemo(() => {
    const applyM = (x: number, y: number): [number, number] => [
      matrix2x3[0][0] * x + matrix2x3[0][1] * y + matrix2x3[0][2],
      matrix2x3[1][0] * x + matrix2x3[1][1] * y + matrix2x3[1][2],
    ];

    return DEMO_BOXES.map((box) => {
      const [x1, y1, x2, y2] = box.coords;
      const corners = [
        applyM(x1, y1),
        applyM(x2, y1),
        applyM(x2, y2),
        applyM(x1, y2),
      ];
      const xs = corners.map((c) => c[0]);
      const ys = corners.map((c) => c[1]);
      const minX = Math.min(...xs);
      const maxX = Math.max(...xs);
      const minY = Math.min(...ys);
      const maxY = Math.max(...ys);

      const unclippedArea = Math.max(0, maxX - minX) * Math.max(0, maxY - minY);
      const cx1 = Math.max(0, Math.min(size, minX));
      const cy1 = Math.max(0, Math.min(size, minY));
      const cx2 = Math.max(0, Math.min(size, maxX));
      const cy2 = Math.max(0, Math.min(size, maxY));

      const cw = Math.max(0, cx2 - cx1);
      const ch = Math.max(0, cy2 - cy1);
      const clippedArea = cw * ch;
      const visibility = unclippedArea > 1e-6 ? clippedArea / unclippedArea : 0;
      const kept = cw >= 4 && ch >= 4 && visibility >= 0.25;

      return {
        ...box,
        corners,
        clipped: [cx1, cy1, cx2, cy2] as [number, number, number, number],
        visibility,
        kept,
      };
    });
  }, [matrix2x3]);

  const resetDefaults = () => {
    setAngleDeg(0);
    setScale(1.0);
    setTxFrac(0);
    setTyFrac(0);
    setShearDeg(0);
    setHflip(false);
  };

  return (
    <div className="space-y-6">
      {/* 8-Step Pipeline */}
      <SectionCard
        title="Eight-Stage OpenCV Preprocessing Flow (dataset.py)"
        subtitle="Click any stage to trace how pixels and bounding boxes stay synchronized"
      >
        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4 lg:grid-cols-8">
          {STEPS_8.map((st) => (
            <button
              key={st.id}
              type="button"
              onClick={() => setActiveStep(st.id)}
              className={`rounded-lg border px-2.5 py-2 text-left text-[11px] transition-colors ${
                activeStep === st.id
                  ? 'border-blue-500/50 bg-blue-500/15 text-blue-200'
                  : 'border-slate-800 bg-[#0B1020] text-slate-400 hover:text-slate-200'
              }`}
            >
              <p className="font-semibold">{st.name}</p>
            </button>
          ))}
        </div>
        <div className="mt-3 rounded-lg border border-slate-800 bg-[#0B1020] p-3.5 text-xs text-slate-300">
          <span className="font-semibold text-blue-300">
            {STEPS_8[activeStep - 1].name}:{' '}
          </span>
          {STEPS_8[activeStep - 1].desc}
        </div>
      </SectionCard>

      {/* Live 2x3 Affine & 4-Corner Interactive Simulator */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <SectionCard
          title="Interactive 2×3 Affine & 4-Corner Bounding-Box Simulator"
          subtitle="Adjust sliders within exact config.py bounds to see why all 4 corners must be projected"
          rightSlot={
            <button
              type="button"
              onClick={resetDefaults}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-[#0B1020] px-2.5 py-1 text-xs text-slate-300 hover:bg-slate-800"
            >
              <RotateCcw className="h-3 w-3" />
              Identity
            </button>
          }
          className="lg:col-span-7"
        >
          <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
            {/* Live 320x320 SVG Canvas */}
            <div className="flex flex-col items-center">
              <svg
                viewBox="0 0 320 320"
                className="w-full max-w-[320px] rounded-xl border border-slate-700 bg-[#1B2233]"
              >
                {/* Letterbox pad bands */}
                <rect x={0} y={0} width={320} height={36} fill="#39404F" opacity={0.65} />
                <rect x={0} y={284} width={320} height={36} fill="#39404F" opacity={0.65} />
                {/* Grid lines */}
                <line x1={160} y1={0} x2={160} y2={320} stroke="#334155" strokeDasharray="4 4" />
                <line x1={0} y1={160} x2={320} y2={160} stroke="#334155" strokeDasharray="4 4" />

                {/* Transformed 4-corner polygon + Tight Clipped AABB */}
                {transformedBoxes.map((b) => {
                  const pts = b.corners.map((c) => `${c[0].toFixed(1)},${c[1].toFixed(1)}`).join(' ');
                  const [x1, y1, x2, y2] = b.clipped;
                  return (
                    <g key={b.id}>
                      <polygon
                        points={pts}
                        fill={b.color}
                        fillOpacity={0.14}
                        stroke={b.color}
                        strokeWidth={1.5}
                        strokeDasharray="4 3"
                      />
                      <rect
                        x={x1}
                        y={y1}
                        width={Math.max(0, x2 - x1)}
                        height={Math.max(0, y2 - y1)}
                        fill="none"
                        stroke={b.kept ? b.color : '#EF4444'}
                        strokeWidth={2.2}
                      />
                      <text
                        x={Math.min(190, Math.max(4, x1 + 4))}
                        y={Math.max(14, y1 + 13)}
                        fill={b.kept ? '#F8FAFC' : '#FCA5A5'}
                        fontSize="10"
                        fontFamily="JetBrains Mono, monospace"
                      >
                        {b.label} ({Math.round(b.visibility * 100)}%)
                      </text>
                    </g>
                  );
                })}
              </svg>
              <p className="mt-2 text-center text-[11px] text-slate-400">
                Dashed = exact 4-corner rotated/sheared polygon · Solid = clipped axis-aligned box
              </p>
            </div>

            {/* Sliders + Matrix */}
            <div className="space-y-3 text-xs">
              <div>
                <div className="flex justify-between">
                  <span className="text-slate-300">Rotation (±15°)</span>
                  <span className="font-mono text-blue-300">{angleDeg.toFixed(1)}°</span>
                </div>
                <input
                  type="range"
                  min={-15}
                  max={15}
                  step={0.5}
                  value={angleDeg}
                  onChange={(e) => setAngleDeg(Number(e.target.value))}
                  className="mt-1 w-full accent-blue-500"
                />
              </div>

              <div>
                <div className="flex justify-between">
                  <span className="text-slate-300">Scale (0.85–1.15)</span>
                  <span className="font-mono text-blue-300">{scale.toFixed(2)}×</span>
                </div>
                <input
                  type="range"
                  min={0.85}
                  max={1.15}
                  step={0.01}
                  value={scale}
                  onChange={(e) => setScale(Number(e.target.value))}
                  className="mt-1 w-full accent-blue-500"
                />
              </div>

              <div>
                <div className="flex justify-between">
                  <span className="text-slate-300">Translate X (±8%)</span>
                  <span className="font-mono text-blue-300">
                    {(txFrac * 100).toFixed(1)}% ({txPx.toFixed(1)}px)
                  </span>
                </div>
                <input
                  type="range"
                  min={-0.08}
                  max={0.08}
                  step={0.005}
                  value={txFrac}
                  onChange={(e) => setTxFrac(Number(e.target.value))}
                  className="mt-1 w-full accent-blue-500"
                />
              </div>

              <div>
                <div className="flex justify-between">
                  <span className="text-slate-300">Translate Y (±8%)</span>
                  <span className="font-mono text-blue-300">
                    {(tyFrac * 100).toFixed(1)}% ({tyPx.toFixed(1)}px)
                  </span>
                </div>
                <input
                  type="range"
                  min={-0.08}
                  max={0.08}
                  step={0.005}
                  value={tyFrac}
                  onChange={(e) => setTyFrac(Number(e.target.value))}
                  className="mt-1 w-full accent-blue-500"
                />
              </div>

              <div>
                <div className="flex justify-between">
                  <span className="text-slate-300">Shear (±6°)</span>
                  <span className="font-mono text-blue-300">{shearDeg.toFixed(1)}°</span>
                </div>
                <input
                  type="range"
                  min={-6}
                  max={6}
                  step={0.5}
                  value={shearDeg}
                  onChange={(e) => setShearDeg(Number(e.target.value))}
                  className="mt-1 w-full accent-blue-500"
                />
              </div>

              <label className="flex items-center justify-between rounded-lg border border-slate-800 bg-[#0B1020] px-3 py-2 cursor-pointer">
                <span className="text-slate-300">Horizontal Flip (p=0.50)</span>
                <input
                  type="checkbox"
                  checked={hflip}
                  onChange={(e) => setHflip(e.target.checked)}
                  className="h-4 w-4 accent-violet-500"
                />
              </label>

              {/* Live 2x3 Matrix Readout */}
              <div className="rounded-lg border border-slate-800 bg-[#0B1020] p-3">
                <p className="text-[11px] font-semibold text-violet-300">
                  Live 2×3 Affine Matrix M (used by cv2.warpAffine &amp; 4 corners)
                </p>
                <pre className="mt-1.5 font-mono text-[11px] text-slate-200">
                  {`[ ${matrix2x3[0].map((v) => v.toFixed(3).padStart(7, ' ')).join('  ')} ]\n[ ${matrix2x3[1]
                    .map((v) => v.toFixed(3).padStart(7, ' '))
                    .join('  ')} ]`}
                </pre>
              </div>
            </div>
          </div>
        </SectionCard>

        {/* Actual Config + Math + Real Augmented Grid */}
        <SectionCard
          title="Actual Configuration & 4-Corner Math"
          subtitle="Verified bounds from config.py & outputs/augmented_samples/augmented_grid.png"
          className="lg:col-span-5"
        >
          <div className="grid grid-cols-2 gap-2 font-mono text-[11px]">
            <div className="rounded border border-slate-800 bg-[#0B1020] p-2">
              <span className="text-slate-400">Target resolution</span>
              <p className="text-slate-100">320 × 320</p>
            </div>
            <div className="rounded border border-slate-800 bg-[#0B1020] p-2">
              <span className="text-slate-400">Max rotation</span>
              <p className="text-slate-100">±15 degrees</p>
            </div>
            <div className="rounded border border-slate-800 bg-[#0B1020] p-2">
              <span className="text-slate-400">Scale range</span>
              <p className="text-slate-100">0.85 – 1.15</p>
            </div>
            <div className="rounded border border-slate-800 bg-[#0B1020] p-2">
              <span className="text-slate-400">Translation</span>
              <p className="text-slate-100">±8% (±25.6 px)</p>
            </div>
            <div className="rounded border border-slate-800 bg-[#0B1020] p-2">
              <span className="text-slate-400">Max shear</span>
              <p className="text-slate-100">±6 degrees</p>
            </div>
            <div className="rounded border border-slate-800 bg-[#0B1020] p-2">
              <span className="text-slate-400">Horizontal flip prob</span>
              <p className="text-slate-100">50% (0.50)</p>
            </div>
            <div className="rounded border border-slate-800 bg-[#0B1020] p-2">
              <span className="text-slate-400">Min bbox visibility</span>
              <p className="text-emerald-300">25% (0.25)</p>
            </div>
            <div className="rounded border border-slate-800 bg-[#0B1020] p-2">
              <span className="text-slate-400">Min surviving size</span>
              <p className="text-emerald-300">4 pixels</p>
            </div>
          </div>

          <div className="mt-4 rounded-lg border border-slate-800 bg-[#0B1020] p-3 text-xs leading-relaxed text-slate-300">
            <strong className="text-blue-300">Why 4 corners?</strong> Projecting only 2 opposite
            diagonal corners fails under rotation/shear because the axis-aligned extremes move to the
            other two corners. Multiplying all 4 homogeneous corners{' '}
            <code className="text-slate-200">[x, y, 1]ᵀ</code> by <code className="text-slate-200">M₂ₓ₃</code>{' '}
            and taking <code className="text-slate-200">[min x&apos;, min y&apos;, max x&apos;, max y&apos;]</code>{' '}
            is always tight and exact.
          </div>

          <div className="mt-4">
            <p className="mb-2 text-xs font-semibold text-slate-200">
              Real Output: augmented_grid.png (from dataset.py)
            </p>
            <img
              src="/repo-data/images/augmented_samples/augmented_grid.png"
              alt="OpenCV Augmented Training Samples Grid"
              className="w-full rounded-lg border border-slate-800"
            />
          </div>
        </SectionCard>
      </div>

      {/* 6 Passing Pytest Geometry Tests */}
      <SectionCard
        title="Verified Geometry Unit Tests (tests/test_geometry.py)"
        subtitle="All 6 pytest invariants verified against build_affine_matrix, letterbox_image, and transform_bboxes_affine"
        badge={
          <span className="inline-flex items-center gap-1 rounded border border-emerald-500/35 bg-emerald-500/10 px-2 py-0.5 font-mono text-[11px] text-emerald-300">
            <ShieldCheck className="h-3.5 w-3.5" />6 / 6 PASSED
          </span>
        }
      >
        <div className="grid grid-cols-1 gap-3 md:grid-cols-2 lg:grid-cols-3">
          {GEOMETRY_TESTS.map((t) => (
            <div
              key={t.name}
              className="rounded-lg border border-slate-800 bg-[#0B1020] p-3.5"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-emerald-400">
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  {t.status}
                </span>
              </div>
              <p className="mt-1.5 break-all font-mono text-xs text-slate-200">{t.name}</p>
              <p className="mt-1 text-xs leading-relaxed text-slate-400">{t.verifies}</p>
            </div>
          ))}
        </div>
      </SectionCard>
    </div>
  );
};
