import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const dashboardDir = path.resolve(__dirname, '..');
const repoRoot = path.resolve(dashboardDir, '..');
const publicDataDir = path.join(dashboardDir, 'public', 'repo-data');
const publicImagesDir = path.join(publicDataDir, 'images');

function ensureDir(dir) {
  fs.mkdirSync(dir, { recursive: true });
}

function copyFileSafe(src, dest) {
  if (!fs.existsSync(src)) {
    console.warn(`[sync-data] Missing source file: ${src}`);
    return;
  }
  ensureDir(path.dirname(dest));
  fs.copyFileSync(src, dest);
}

function copyDirFiles(srcDir, destDir) {
  if (!fs.existsSync(srcDir)) {
    console.warn(`[sync-data] Missing source dir: ${srcDir}`);
    return;
  }
  ensureDir(destDir);
  for (const entry of fs.readdirSync(srcDir, { withFileTypes: true })) {
    if (entry.isFile()) {
      fs.copyFileSync(path.join(srcDir, entry.name), path.join(destDir, entry.name));
    }
  }
}

copyFileSafe(
  path.join(repoRoot, 'data', 'annotations', 'instances.json'),
  path.join(publicDataDir, 'instances.json'),
);
copyFileSafe(
  path.join(repoRoot, 'data', 'annotations', 'train.json'),
  path.join(publicDataDir, 'train.json'),
);
copyFileSafe(
  path.join(repoRoot, 'data', 'annotations', 'val.json'),
  path.join(publicDataDir, 'val.json'),
);
copyFileSafe(
  path.join(repoRoot, 'data', 'raw', 'sources.csv'),
  path.join(publicDataDir, 'sources.csv'),
);
copyFileSafe(
  path.join(repoRoot, 'outputs', 'metrics_log.json'),
  path.join(publicDataDir, 'metrics_log.json'),
);
copyFileSafe(
  path.join(repoRoot, 'outputs', 'demo_run.md'),
  path.join(publicDataDir, 'demo_run.md'),
);

copyDirFiles(
  path.join(repoRoot, 'outputs', 'label_samples'),
  path.join(publicImagesDir, 'label_samples'),
);
copyDirFiles(
  path.join(repoRoot, 'outputs', 'augmented_samples'),
  path.join(publicImagesDir, 'augmented_samples'),
);
copyDirFiles(
  path.join(repoRoot, 'outputs', 'screenshots'),
  path.join(publicImagesDir, 'screenshots'),
);

console.log('[sync-data] Synced real repo artifacts into dashboard/public/repo-data');
