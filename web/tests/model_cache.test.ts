import { createHash } from "node:crypto";
import { existsSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";
import { beforeEach, describe, expect, it } from "vitest";
import {
  MODEL_CACHE, MODEL_CACHE_PREFIX, MODEL_INDEX_URL, ModelStore,
} from "../lib/modelCache";

const sha = (b: Uint8Array) => createHash("sha256").update(b).digest("hex");
const digest = async (b: Uint8Array) => sha(b);
const key = (u: string) => { const x = new URL(u, "http://x"); return x.pathname + x.search; };

class FakeCache {
  m = new Map<string, Uint8Array>();
  putThrows = false;
  async match(k: string) {
    const v = this.m.get(key(k));
    return v ? new Response(v.slice()) : undefined;
  }
  async put(k: string, r: Response) {
    if (this.putThrows) throw new Error("quota");
    this.m.set(key(k), new Uint8Array(await r.arrayBuffer()));
  }
  async delete(k: string | Request) {
    return this.m.delete(key(typeof k === "string" ? k : k.url));
  }
  async keys() { return [...this.m.keys()].map((k) => new Request("http://x" + k)); }
}
class FakeStorage {
  c = new Map<string, FakeCache>();
  async open(n: string) {
    if (!this.c.has(n)) this.c.set(n, new FakeCache());
    return this.c.get(n)!;
  }
  async keys() { return [...this.c.keys()]; }
  async delete(n: string) { return this.c.delete(n); }
}

const A = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
const B = new Uint8Array([9, 9, 9]);
const PATH = "/model/a.onnx";

let files: Record<string, Uint8Array>;
let indexOverride: Record<string, { sha256: string; bytes: number }> | null;
let indexFails: boolean;
let calls: string[];
let storage: FakeStorage;
let sendLength: boolean;

const fakeFetch = (async (input: RequestInfo | URL) => {
  const u = String(input);
  calls.push(u);
  if (u === MODEL_INDEX_URL) {
    if (indexFails) throw new Error("offline");
    const idx = indexOverride ?? Object.fromEntries(Object.entries(files).map(
      ([p, b]) => [p, { sha256: sha(b), bytes: b.length }]));
    return new Response(JSON.stringify({ format: 1, files: idx }));
  }
  const b = files[new URL(u, "http://x").pathname];
  if (!b) return new Response("no", { status: 404 });
  // two chunks, to exercise streaming
  const h = Math.floor(b.length / 2);
  const body = new ReadableStream({ start(c) {
    c.enqueue(b.slice(0, h)); c.enqueue(b.slice(h)); c.close();
  } });
  return new Response(body, sendLength
    ? { headers: { "content-length": "1" } } : undefined);
}) as typeof fetch;

const store = (caches: FakeStorage | null = storage) =>
  new ModelStore({ caches: caches as unknown as CacheStorage | null,
                   fetch: fakeFetch, digest });
const fileCalls = () => calls.filter((c) => c !== MODEL_INDEX_URL);
const progress = () => {
  const log: [number, number][] = [];
  return { log, cb: (l: number, t: number) => { log.push([l, t]); } };
};

beforeEach(() => {
  files = { [PATH]: A };
  indexOverride = null; indexFails = false; calls = [];
  storage = new FakeStorage(); sendLength = false;
});

describe("ModelStore", () => {
  it("first load fetches and stores; second load is served from cache", async () => {
    const v = `${PATH}?v=${sha(A)}`;
    expect(await store().bytes(PATH, () => {})).toEqual(A);
    expect(fileCalls()).toEqual([v]);
    expect((await storage.open(MODEL_CACHE)).m.has(v)).toBe(true);
    calls = [];
    const p = progress();
    expect(await store().bytes(PATH, p.cb)).toEqual(A);
    expect(fileCalls()).toEqual([]);
    expect(p.log).toEqual([[8, 8]]);
  });

  it("open is idempotent", async () => {
    const s = store();
    await Promise.all([s.open(), s.open()]);
    await s.open();
    expect(calls.filter((c) => c === MODEL_INDEX_URL)).toHaveLength(1);
  });

  it("progress total is the index size even when Content-Length differs", async () => {
    sendLength = true;
    const p = progress();
    await store().bytes(PATH, p.cb);
    expect(p.log.every(([, t], i) => i === p.log.length - 1 || t === 8)).toBe(true);
    expect(p.log[0]).toEqual([0, 8]);
    expect(p.log[p.log.length - 1]).toEqual([8, 8]);
    // uncached too
    const q = progress();
    await store(null).bytes(PATH, q.cb);
    expect(q.log[0]).toEqual([0, 8]);
  });

  it("falls back to Content-Length for files not in the index", async () => {
    sendLength = true;
    files["/model/other.onnx"] = B;
    const s = store();
    await s.open();
    indexOverride = null;
    const p = progress();
    // not in index: build a store whose index lacks the file
    const idx = { [PATH]: { sha256: sha(A), bytes: 8 } };
    indexOverride = idx;
    const s2 = store(new FakeStorage());
    await s2.bytes("/model/other.onnx", p.cb);
    expect(p.log[0]).toEqual([0, 1]);
  });

  it("a changed sha refetches and the old entry is discarded on open", async () => {
    await store().bytes(PATH, () => {});
    const old = `${PATH}?v=${sha(A)}`;
    files[PATH] = B;
    calls = [];
    expect(await store().bytes(PATH, () => {})).toEqual(B);
    expect(fileCalls()).toEqual([`${PATH}?v=${sha(B)}`]);
    const c = await storage.open(MODEL_CACHE);
    expect(c.m.has(old)).toBe(false);
    expect(c.m.has(`${PATH}?v=${sha(B)}`)).toBe(true);
  });

  it("deletes entries not in the index and other prefixed caches", async () => {
    const c = await storage.open(MODEL_CACHE);
    c.m.set("/model/gone.onnx?v=abc", A);
    await storage.open(`${MODEL_CACHE_PREFIX}-v0`);
    await storage.open("unrelated");
    await store().open();
    expect([...c.m.keys()]).toEqual([]);
    expect(await storage.keys()).toEqual([MODEL_CACHE, "unrelated"]);
  });

  it("a corrupted cached body is deleted and refetched", async () => {
    await store().bytes(PATH, () => {});
    const k = `${PATH}?v=${sha(A)}`;
    const c = await storage.open(MODEL_CACHE);
    c.m.set(k, new Uint8Array([0, 0, 0]));
    calls = [];
    expect(await store().bytes(PATH, () => {})).toEqual(A);
    expect(fileCalls()).toEqual([k]);
    expect(c.m.get(k)).toEqual(A);
  });

  it("a network body that mismatches the index is returned, not stored", async () => {
    indexOverride = { [PATH]: { sha256: "0".repeat(64), bytes: 8 } };
    expect(await store().bytes(PATH, () => {})).toEqual(A);
    expect((await storage.open(MODEL_CACHE)).m.size).toBe(0);
  });

  it("works with caches null", async () => {
    expect(await store(null).bytes(PATH, () => {})).toEqual(A);
    expect(fileCalls()).toEqual([PATH]);
  });

  it("works when the index fetch fails", async () => {
    indexFails = true;
    const s = store();
    expect(await s.bytes(PATH, () => {})).toEqual(A);
    expect(fileCalls()).toEqual([PATH]);
    expect((await storage.keys())).toEqual([]);
  });

  it("a put that throws does not fail the load", async () => {
    (await storage.open(MODEL_CACHE)).putThrows = true;
    expect(await store().bytes(PATH, () => {})).toEqual(A);
  });

  it("errors on HTTP failure", async () => {
    await expect(store().bytes("/model/missing.onnx", () => {}))
      .rejects.toThrow("fetch missing.onnx: HTTP 404");
  });
});

describe("real public/model index", () => {
  const root = join(__dirname, "..", "public", "model");
  const rd = (p: string) => JSON.parse(readFileSync(join(root, p), "utf8"));
  it("lists every file the manifests name, with the right size", () => {
    const idx = rd("files.json");
    expect(idx.format).toBe(1);
    const m = rd("manifest.json"), l = rd("lang/manifest.json"),
      w = rd("wm/manifest.json");
    const named = [
      ["", m.cond_file], ["", m.eps_file],
      ["lang/", l.vision_file], ["lang/", l.decoder_file],
      ["wm/", w.encode_file], ["wm/", w.roll_file],
    ];
    for (const [dir, f] of named) {
      expect(existsSync(join(root, dir + f))).toBe(true);
      const e = idx.files[`/model/${dir}${f}`];
      expect(e, `${dir}${f}`).toBeDefined();
      expect(e.bytes).toBe(statSync(join(root, dir + f)).size);
    }
  });
});
