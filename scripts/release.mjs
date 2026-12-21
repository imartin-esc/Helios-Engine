#!/usr/bin/env node
// Cut a release: bump the version everywhere and move the changelog's
// "Unreleased" notes under a new version heading.
//
// Usage:
//   node scripts/release.mjs <patch|minor|major|X.Y.Z> [--dry-run] [--commit]
//
//   --dry-run  print what would change, write nothing
//   --commit   also `git commit` the release and create an annotated tag vX.Y.Z
//              (never pushes; run `git push --follow-tags` yourself)
//
// Versioning follows SemVer. While the engine is 0.x, a MINOR bump may contain
// breaking API changes (call them out under "### Changed" / "BREAKING").

import { readFileSync, writeFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';

const root = fileURLToPath(new URL('..', import.meta.url));
const args = process.argv.slice(2);
const bump = args.find((a) => !a.startsWith('--'));
const dryRun = args.includes('--dry-run');
const commit = args.includes('--commit');

const FILES = {
  changelog: join(root, 'CHANGELOG.md'),
  rootPkg: join(root, 'package.json'),
  enginePkg: join(root, 'packages/helios/package.json'),
  versionTs: join(root, 'packages/helios/src/version.ts'),
};

function fail(msg) {
  console.error(`release: ${msg}`);
  process.exit(1);
}

if (!bump) fail('missing bump: patch | minor | major | X.Y.Z');

const enginePkg = JSON.parse(readFileSync(FILES.enginePkg, 'utf8'));
const current = enginePkg.version;
const m = /^(\d+)\.(\d+)\.(\d+)$/.exec(current);
if (!m) fail(`current version "${current}" is not X.Y.Z`);
let [major, minor, patch] = m.slice(1).map(Number);

let next;
if (bump === 'major') next = `${major + 1}.0.0`;
else if (bump === 'minor') next = `${major}.${minor + 1}.0`;
else if (bump === 'patch') next = `${major}.${minor}.${patch + 1}`;
else if (/^\d+\.\d+\.\d+$/.test(bump)) next = bump;
else fail(`unknown bump "${bump}"`);

const cmp = (a, b) => {
  const pa = a.split('.').map(Number), pb = b.split('.').map(Number);
  for (let i = 0; i < 3; i++) if (pa[i] !== pb[i]) return pa[i] - pb[i];
  return 0;
};
if (cmp(next, current) <= 0) fail(`new version ${next} must be greater than ${current}`);

// ---- changelog
const changelog = readFileSync(FILES.changelog, 'utf8');
const unreleasedRe = /## \[Unreleased\]\n([\s\S]*?)(?=\n## \[|\n\[Unreleased\]:|$)/;
const um = unreleasedRe.exec(changelog);
if (!um) fail('CHANGELOG.md has no "## [Unreleased]" section');
const notes = um[1].trim();
if (!notes) fail('the [Unreleased] section is empty: describe the changes before releasing');

const now = new Date();
const today = `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, '0')}-${String(now.getDate()).padStart(2, '0')}`;
let updated = changelog.replace(unreleasedRe, `## [Unreleased]\n\n## [${next}] - ${today}\n\n${notes}\n`);

// Compare links at the bottom (Keep a Changelog style).
const linkRe = /^\[Unreleased\]: (.+)\/compare\/v(.+)\.\.\.HEAD$/m;
const lm = linkRe.exec(updated);
if (lm) {
  const base = lm[1];
  updated = updated.replace(
    linkRe,
    `[Unreleased]: ${base}/compare/v${next}...HEAD\n[${next}]: ${base}/compare/v${lm[2]}...v${next}`,
  );
}

// ---- version files
const setPkgVersion = (file) => {
  const pkg = JSON.parse(readFileSync(file, 'utf8'));
  pkg.version = next;
  return JSON.stringify(pkg, null, 2) + '\n';
};
const versionTs = readFileSync(FILES.versionTs, 'utf8').replace(/VERSION = '[^']*'/, `VERSION = '${next}'`);

const writes = [
  [FILES.changelog, updated],
  [FILES.rootPkg, setPkgVersion(FILES.rootPkg)],
  [FILES.enginePkg, setPkgVersion(FILES.enginePkg)],
  [FILES.versionTs, versionTs],
];

console.log(`Helios ${current} -> ${next} (${today})\n`);
console.log(notes + '\n');
if (dryRun) {
  console.log('[dry run] would update:\n  ' + writes.map(([f]) => f.replace(root, '')).join('\n  '));
  process.exit(0);
}
for (const [file, content] of writes) writeFileSync(file, content);
console.log('Updated CHANGELOG.md, package.json files and version.ts.');

if (commit) {
  const git = (...a) => execFileSync('git', a, { cwd: root, stdio: 'inherit' });
  git('add', ...writes.map(([f]) => f));
  git('commit', '-m', `chore(release): v${next}`);
  git('tag', '-a', `v${next}`, '-m', `Helios v${next}\n\n${notes}`);
  console.log(`\nCommitted and tagged v${next}. Push with: git push --follow-tags`);
} else {
  console.log(`\nNext: review, then  git commit -am "chore(release): v${next}" && git tag -a v${next} -m "v${next}"`);
}
