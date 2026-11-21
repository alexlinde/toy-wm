// Write public/model/files.json: sha256 + byte size of every *.onnx under
// public/model, keyed by URL path. The browser cache (lib/modelCache.ts)
// keys stored models by these hashes. Runs via predev/prebuild/pretest.
import { createHash } from "node:crypto";
import { readdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const root = join(here, "..", "public", "model");

function walk(dir) {
  const out = [];
  for (const e of readdirSync(dir, { withFileTypes: true })) {
    const p = join(dir, e.name);
    if (e.isDirectory()) out.push(...walk(p));
    else if (e.isFile() && e.name.endsWith(".onnx")) out.push(p);
  }
  return out;
}

const found = walk(root);
if (found.length === 0) throw new Error(`no .onnx files found under ${root}`);
const entries = found.map((p) => {
  const buf = readFileSync(p);
  const rel = p.slice(root.length).split("\\").join("/");
  return [`/model${rel}`, {
    sha256: createHash("sha256").update(buf).digest("hex"),
    bytes: buf.length,
  }];
});
entries.sort((a, b) => (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));
writeFileSync(join(root, "files.json"),
  JSON.stringify({ format: 1, files: Object.fromEntries(entries) }, null, 2) + "\n");
console.log(`indexed ${entries.length} model files -> public/model/files.json`);
