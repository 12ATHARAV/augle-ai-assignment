import React, { useState } from 'react';
import {
  AlertTriangle,
  Award,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  HelpCircle,
  Lightbulb,
  RotateCcw,
  XCircle,
} from 'lucide-react';
import { SectionCard } from '../components/SectionCard';
import {
  ACRONYMS_GLOSSARY,
  FUTURE_IMPROVEMENTS,
  INTERVIEW_QAS,
  LIMITATIONS_LIST,
  MOCK_QUIZ,
} from '../data/staticReference';

export const InterviewModePage: React.FC = () => {
  const [openQaIdx, setOpenQaIdx] = useState<number | null>(0);
  const [answers, setAnswers] = useState<Record<number, number>>({});

  const answeredCount = Object.keys(answers).length;
  const correctCount = MOCK_QUIZ.reduce(
    (acc, q) => (answers[q.id] === q.correctIndex ? acc + 1 : acc),
    0,
  );

  return (
    <div className="space-y-6">
      {/* Spoken Elevator Pitch & Architecture Summary */}
      <SectionCard
        title="2-Minute Spoken Project Introduction"
        subtitle="Concise, accurate narrative structured for the Augle AI interview defense"
      >
        <div className="rounded-xl border border-blue-500/30 bg-[#0B1020] p-4 text-xs leading-relaxed text-slate-300">
          &quot;I built an end-to-end, CPU-reproducible vision and agentic-RAG pipeline for
          detecting industrial robotic arms and their parts—<code>robotic_arm</code>,{' '}
          <code>gripper</code>, and <code>base_pedestal</code>. In <strong>Phase 1</strong>,
          Playwright headless Chromium scraped 160 high-resolution images (&ge;800px short side)
          from Wikimedia Commons and Pexels while respecting <code>robots.txt</code>, Grounding DINO
          Tiny generated 545 bounding boxes with per-class NMS, <code>validate_coco()</code>{' '}
          verified strict COCO schema and bounds, and a custom OpenCV dataset transformed all four
          bounding-box corners through a unified 2×3 affine matrix. In <strong>Phase 2</strong>, I
          built a 4.36M-parameter custom ResNet-style CNN and 10×10 grid head from scratch, verified
          gradients via an 8-image overfit check (loss 10.90 → 1.20), and trained with weighted BCE
          + GIoU + CrossEntropy loss, AdamW, cosine LR, and EarlyStopping. In{' '}
          <strong>Phase 3</strong>, I semantically chunked the COCO JSON and training logs into 189
          ChromaDB documents using <code>all-MiniLM-L6-v2</code> and equipped Groq/Gemini LLMs with
          4 exact Python tools to eliminate arithmetic hallucinations.&quot;
        </div>
      </SectionCard>

      {/* Deep-Dive Interview Q&As */}
      <SectionCard
        title="Core Technical Interview Q&A"
        subtitle="Click any topic to expand the crisp engineering defense"
        badge={<HelpCircle className="h-4 w-4 text-blue-400" />}
      >
        <div className="space-y-2">
          {INTERVIEW_QAS.map((item, idx) => {
            const isOpen = openQaIdx === idx;
            return (
              <div
                key={item.topic}
                className="overflow-hidden rounded-xl border border-slate-800 bg-[#0B1020]"
              >
                <button
                  type="button"
                  onClick={() => setOpenQaIdx(isOpen ? null : idx)}
                  className="flex w-full items-center justify-between gap-3 px-4 py-3 text-left transition-colors hover:bg-slate-800/40"
                >
                  <div className="flex flex-wrap items-center gap-2.5">
                    <span className="rounded border border-violet-500/30 bg-violet-500/15 px-2 py-0.5 font-mono text-[11px] text-violet-300">
                      {item.topic}
                    </span>
                    <span className="text-xs font-medium text-slate-100">{item.q}</span>
                  </div>
                  {isOpen ? (
                    <ChevronUp className="h-4 w-4 shrink-0 text-slate-400" />
                  ) : (
                    <ChevronDown className="h-4 w-4 shrink-0 text-slate-400" />
                  )}
                </button>
                {isOpen && (
                  <div className="border-t border-slate-800/80 px-4 py-3 text-xs leading-relaxed text-slate-300">
                    {item.a}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </SectionCard>

      {/* Interactive Mock Interview Quiz */}
      <SectionCard
        title="Interactive Mock Interview Mode"
        subtitle="Test your technical defense across geometry, GIoU loss, mAP@0.5, and Agentic RAG"
        badge={
          <span className="inline-flex items-center gap-1.5 rounded border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-0.5 font-mono text-xs text-emerald-300">
            <Award className="h-3.5 w-3.5" />
            Score: {correctCount} / {MOCK_QUIZ.length} ({answeredCount} answered)
          </span>
        }
        rightSlot={
          <button
            type="button"
            onClick={() => setAnswers({})}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-[#0B1020] px-2.5 py-1 text-xs text-slate-300 hover:bg-slate-800"
          >
            <RotateCcw className="h-3 w-3" />
            Reset Quiz
          </button>
        }
      >
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          {MOCK_QUIZ.map((q) => {
            const chosen = answers[q.id];
            const hasAnswered = chosen !== undefined;
            return (
              <div
                key={q.id}
                className="rounded-xl border border-slate-800 bg-[#0B1020] p-4 text-xs"
              >
                <p className="font-semibold text-slate-100">
                  Q{q.id}. {q.question}
                </p>
                <div className="mt-3 space-y-1.5">
                  {q.options.map((opt, idx) => {
                    const isPicked = chosen === idx;
                    const isRight = idx === q.correctIndex;
                    let cls = 'border-slate-800 bg-[#151C2C] text-slate-300 hover:border-slate-600';
                    if (hasAnswered) {
                      if (isRight) {
                        cls = 'border-emerald-500/60 bg-emerald-500/15 text-emerald-200';
                      } else if (isPicked) {
                        cls = 'border-rose-500/60 bg-rose-500/15 text-rose-200';
                      } else {
                        cls = 'border-slate-800/60 bg-[#151C2C]/60 text-slate-500';
                      }
                    }
                    return (
                      <button
                        key={idx}
                        type="button"
                        onClick={() => setAnswers((prev) => ({ ...prev, [q.id]: idx }))}
                        className={`flex w-full items-center justify-between gap-2 rounded-lg border px-3 py-2 text-left transition-colors ${cls}`}
                      >
                        <span>{opt}</span>
                        {hasAnswered && isRight && (
                          <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
                        )}
                        {hasAnswered && isPicked && !isRight && (
                          <XCircle className="h-3.5 w-3.5 shrink-0 text-rose-400" />
                        )}
                      </button>
                    );
                  })}
                </div>
                {hasAnswered && (
                  <p className="mt-3 rounded-lg border border-slate-800 bg-[#151C2C] p-2.5 leading-relaxed text-slate-300">
                    <strong className="text-blue-300">Explanation:</strong> {q.explanation}
                  </p>
                )}
              </div>
            );
          })}
        </div>
      </SectionCard>

      {/* Limitations & Future Improvements */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <SectionCard
          title="Honest Project Limitations"
          subtitle="Transparent engineering diagnosis of weak areas"
          badge={<AlertTriangle className="h-4 w-4 text-amber-400" />}
        >
          <div className="space-y-2.5">
            {LIMITATIONS_LIST.map((lim, i) => (
              <div key={lim.title} className="rounded-lg border border-slate-800 bg-[#0B1020] p-3 text-xs">
                <p className="font-semibold text-amber-300">
                  {i + 1}. {lim.title}
                </p>
                <p className="mt-1 leading-relaxed text-slate-400">{lim.detail}</p>
              </div>
            ))}
          </div>
        </SectionCard>

        <SectionCard
          title="Future Scope & Production Upgrades"
          subtitle="Clear next steps with more labeled data & GPU compute"
          badge={<Lightbulb className="h-4 w-4 text-emerald-400" />}
        >
          <ul className="space-y-2.5 text-xs">
            {FUTURE_IMPROVEMENTS.map((imp, idx) => (
              <li
                key={idx}
                className="flex items-start gap-2.5 rounded-lg border border-slate-800 bg-[#0B1020] p-3 text-slate-300"
              >
                <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full border border-emerald-500/40 bg-emerald-500/10 font-mono text-[10px] text-emerald-300">
                  {idx + 1}
                </span>
                <span className="leading-relaxed">{imp}</span>
              </li>
            ))}
          </ul>
        </SectionCard>
      </div>

      {/* Technical Glossary */}
      <SectionCard
        title="Technical Acronyms Glossary"
        subtitle="Full forms of vision, deep learning, and RAG acronyms used across the repo"
        badge={<BookOpen className="h-4 w-4 text-violet-400" />}
      >
        <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-4">
          {ACRONYMS_GLOSSARY.map((g) => (
            <div key={g.term} className="rounded-lg border border-slate-800 bg-[#0B1020] p-2.5 text-xs">
              <span className="font-mono font-semibold text-blue-300">{g.term}</span>
              <p className="mt-0.5 text-[11px] text-slate-400">{g.full}</p>
            </div>
          ))}
        </div>
      </SectionCard>
    </div>
  );
};
