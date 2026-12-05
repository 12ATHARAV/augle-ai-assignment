import type {
  ClassStat,
  CocoAnnotation,
  CocoDataset,
  DemoQueryTrace,
  LabelSamplePreview,
  MetricsLog,
  ProjectDatasetBundle,
  RecordedToolCall,
  RetrievedChunk,
  SourceRecord,
} from '../types/pipeline';

const LABEL_SAMPLE_FILES = [
  'sample_01_robot_0116.png',
  'sample_02_robot_0004.png',
  'sample_03_robot_0051.png',
  'sample_04_robot_0143.png',
  'sample_05_robot_0148.png',
  'sample_06_robot_0153.png',
  'sample_07_robot_0154.png',
  'sample_08_robot_0003.png',
];

const CATEGORY_COLORS: Record<string, string> = {
  robotic_arm: '#3B82F6',
  base_pedestal: '#8B5CF6',
  gripper: '#10B981',
};

const SHORT_QUERY_LABELS: Record<number, string> = {
  1: 'Small Boxes (<1% area)',
  2: 'Class Imbalance & Box Areas',
  3: 'RAG-Only Image Records',
  4: 'Training Performance & Stopping',
};

async function fetchJson<T>(url: string): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Failed to fetch ${url} (HTTP ${res.status})`);
  }
  return (await res.json()) as T;
}

async function fetchText(url: string): Promise<string> {
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Failed to fetch ${url} (HTTP ${res.status})`);
  }
  return await res.text();
}

function parseCsv(text: string): SourceRecord[] {
  const lines = text.trim().split(/\r?\n/);
  if (lines.length < 2) return [];
  const rows: SourceRecord[] = [];
  for (let i = 1; i < lines.length; i++) {
    const line = lines[i];
    const cols: string[] = [];
    let current = '';
    let inQuotes = false;
    for (let c = 0; c < line.length; c++) {
      const ch = line[c];
      if (ch === '"') {
        inQuotes = !inQuotes;
      } else if (ch === ',' && !inQuotes) {
        cols.push(current);
        current = '';
      } else {
        current += ch;
      }
    }
    cols.push(current);
    if (cols.length >= 8) {
      rows.push({
        filename: cols[0],
        image_url: cols[1],
        page_url: cols[2],
        source: cols[3],
        license: cols[4],
        attribution: cols[5],
        width: Number(cols[6]) || 0,
        height: Number(cols[7]) || 0,
      });
    }
  }
  return rows;
}

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 !== 0 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

export function parseDemoRunMarkdown(md: string): DemoQueryTrace[] {
  const sections = md.split(/^## Query (\d+): /m);
  const traces: DemoQueryTrace[] = [];

  for (let i = 1; i < sections.length; i += 2) {
    const id = Number(sections[i]);
    const body = sections[i + 1] ?? '';
    const firstNewline = body.indexOf('\n');
    const query = (firstNewline >= 0 ? body.slice(0, firstNewline) : body).trim();

    const providerMatch = body.match(/\*\*Provider:\*\*\s*`([^`]+)`/);
    const provider = providerMatch ? providerMatch[1] : 'groq';

    // Parse Retrieved Context Chunks
    const chunksSectionMatch = body.match(
      /### Retrieved Context Chunks\r?\n([\s\S]*?)\r?\n### Tool Calls/,
    );
    const retrievedChunks: RetrievedChunk[] = [];
    if (chunksSectionMatch) {
      const chunkLines = chunksSectionMatch[1].trim().split(/\r?\n/);
      for (const line of chunkLines) {
        const m = line.match(/^- \*\*`([^`]+)`\*\* \(dist=([0-9.]+)\):\s*(.+)$/);
        if (m) {
          retrievedChunks.push({
            chunkId: m[1],
            distance: Number(m[2]),
            text: m[3],
          });
        }
      }
    }

    // Parse Tool Calls
    const toolsSectionMatch = body.match(
      /### Tool Calls\r?\n([\s\S]*?)\r?\n### Final Answer/,
    );
    const toolCalls: RecordedToolCall[] = [];
    if (toolsSectionMatch) {
      const toolBlock = toolsSectionMatch[1];
      const toolRegex =
        /- \*\*Iter (\d+) -> `([a-zA-Z0-9_]+)\(([\s\S]*?)\)`\*\*\r?\n```json\r?\n([\s\S]*?)\r?\n```/g;
      let match: RegExpExecArray | null;
      while ((match = toolRegex.exec(toolBlock)) !== null) {
        toolCalls.push({
          iteration: Number(match[1]),
          toolName: match[2],
          argumentsJson: match[3],
          resultJson: match[4],
        });
      }
    }

    // Parse Final Answer
    const answerMatch = body.match(/### Final Answer\r?\n([\s\S]*)$/);
    const finalAnswer = answerMatch ? answerMatch[1].trim() : '';

    traces.push({
      id,
      shortLabel: SHORT_QUERY_LABELS[id] ?? `Query ${id}`,
      query,
      provider,
      retrievedChunks,
      toolCalls,
      finalAnswer,
    });
  }

  return traces;
}

export async function loadProjectBundle(): Promise<ProjectDatasetBundle> {
  const [instances, train, val, metrics, demoMd, sourcesCsv] = await Promise.all([
    fetchJson<CocoDataset>('/repo-data/instances.json'),
    fetchJson<CocoDataset>('/repo-data/train.json'),
    fetchJson<CocoDataset>('/repo-data/val.json'),
    fetchJson<MetricsLog>('/repo-data/metrics_log.json'),
    fetchText('/repo-data/demo_run.md'),
    fetchText('/repo-data/sources.csv'),
  ]);

  const demoTraces = parseDemoRunMarkdown(demoMd);
  const sources = parseCsv(sourcesCsv);

  const imageById = new Map(instances.images.map((im) => [im.id, im]));
  const imageByName = new Map(instances.images.map((im) => [im.file_name, im]));
  const trainIds = new Set(train.images.map((im) => im.id));
  const valIds = new Set(val.images.map((im) => im.id));

  const annsByImage = new Map<number, CocoAnnotation[]>();
  for (const ann of instances.annotations) {
    const arr = annsByImage.get(ann.image_id) ?? [];
    arr.push(ann);
    annsByImage.set(ann.image_id, arr);
  }

  const totalAnns = instances.annotations.length;
  const classStats: ClassStat[] = instances.categories.map((cat) => {
    const allCatAnns = instances.annotations.filter((a) => a.category_id === cat.id);
    const trainCatCount = train.annotations.filter((a) => a.category_id === cat.id).length;
    const valCatCount = val.annotations.filter((a) => a.category_id === cat.id).length;
    const areas = allCatAnns.map((a) => a.area);
    const sumArea = areas.reduce((s, v) => s + v, 0);

    return {
      categoryId: cat.id,
      name: cat.name,
      count: allCatAnns.length,
      percentage: totalAnns > 0 ? Number(((allCatAnns.length / totalAnns) * 100).toFixed(2)) : 0,
      trainCount: trainCatCount,
      valCount: valCatCount,
      minArea: areas.length ? Math.min(...areas) : 0,
      medianArea: median(areas),
      meanArea: areas.length ? sumArea / areas.length : 0,
      maxArea: areas.length ? Math.max(...areas) : 0,
      color: CATEGORY_COLORS[cat.name] ?? '#6366F1',
    };
  });

  const nonzeroCounts = classStats.map((c) => c.count).filter((c) => c > 0);
  const imbalanceRatio =
    nonzeroCounts.length >= 2
      ? Number((Math.max(...nonzeroCounts) / Math.min(...nonzeroCounts)).toFixed(2))
      : 1;

  let smallBoxesCount = 0;
  for (const ann of instances.annotations) {
    const im = imageById.get(ann.image_id);
    if (!im) continue;
    const ratio = ann.area / (im.width * im.height);
    if (ratio <= 0.01) smallBoxesCount += 1;
  }

  const labelSamples: LabelSamplePreview[] = LABEL_SAMPLE_FILES.map((sampleFile) => {
    // sample_01_robot_0116.png -> robot_0116.jpg
    const match = sampleFile.match(/^sample_\d+_(robot_\d+)\.png$/);
    const imageFileName = match ? `${match[1]}.jpg` : sampleFile;
    const meta = imageByName.get(imageFileName) ?? null;
    const annotations = meta ? (annsByImage.get(meta.id) ?? []) : [];
    const split = meta
      ? trainIds.has(meta.id)
        ? 'train'
        : valIds.has(meta.id)
          ? 'val'
          : 'unknown'
      : 'unknown';
    return {
      sampleFile,
      imageFileName,
      imagePath: `/repo-data/images/label_samples/${sampleFile}`,
      imageMeta: meta,
      annotations,
      split,
    };
  });

  return {
    instances,
    train,
    val,
    metrics,
    demoTraces,
    sources,
    classStats,
    imbalanceRatio,
    smallBoxesCount,
    labelSamples,
  };
}
