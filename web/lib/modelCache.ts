/**
 * Browser cache for the ONNX model files. public/model/files.json (written
 * by scripts/model-index.mjs) lists every model's sha256 and size. A file
 * is stored in the Cache API under "<path>?v=<sha256>", so a changed file
 * is a different key, and stale entries are deleted when the index is read.
 * Every body is verified against the index hash before it is trusted.
 * Browser dependencies are injected so this runs under node tests.
 */

export const MODEL_CACHE_PREFIX = "toy-wm-models";
export const MODEL_CACHE = "toy-wm-models-v1";
export const MODEL_INDEX_URL = "/model/files.json";

export interface ModelStoreDeps {
  caches: CacheStorage | null;
  fetch: typeof fetch;
  /** hex sha256 of the bytes */
  digest: (bytes: Uint8Array) => Promise<string>;
}

interface IndexEntry { sha256: string; bytes: number }
type Progress = (loaded: number, total: number) => void;

const pathOf = (url: string) => new URL(url, "http://x").pathname;
const keyOf = (url: string) => {
  const u = new URL(url, "http://x");
  return u.pathname + u.search;
};

export class ModelStore {
  private readonly d: ModelStoreDeps;
  private opening: Promise<void> | null = null;
  private index: Record<string, IndexEntry> | null = null;
  private cache: Cache | null = null;

  constructor(deps: ModelStoreDeps) { this.d = deps; }

  /** Read the index and tidy the cache. Idempotent; never throws. */
  open(): Promise<void> {
    if (!this.opening) this.opening = this.doOpen();
    return this.opening;
  }

  private async doOpen(): Promise<void> {
    let files: Record<string, IndexEntry>;
    try {
      const res = await this.d.fetch(MODEL_INDEX_URL, { cache: "no-cache" });
      if (!res.ok) return;
      const j = await res.json();
      if (j.format !== 1) return;
      files = j.files;
    } catch { return; }
    this.index = files;
    if (!this.d.caches) return;
    try {
      const keep = new Set(Object.entries(files).map(
        ([p, e]) => `${p}?v=${e.sha256}`));
      for (const name of await this.d.caches.keys()) {
        if (name.startsWith(MODEL_CACHE_PREFIX) && name !== MODEL_CACHE) {
          await this.d.caches.delete(name);
        }
      }
      const cache = await this.d.caches.open(MODEL_CACHE);
      for (const req of await cache.keys()) {
        if (!keep.has(keyOf(req.url))) await cache.delete(req);
      }
      this.cache = cache;
    } catch { this.cache = null; }
  }

  async bytes(url: string, onProgress: Progress): Promise<Uint8Array> {
    await this.open();
    const entry = this.index?.[pathOf(url)];
    if (!entry) return this.stream(url, 0, onProgress, url);
    const cache = this.cache;
    if (!cache) return this.stream(url, entry.bytes, onProgress, url);
    const key = `${pathOf(url)}?v=${entry.sha256}`;
    try {
      const hit = await cache.match(key);
      if (hit) {
        const b = new Uint8Array(await hit.arrayBuffer());
        if (await this.d.digest(b) === entry.sha256) {
          onProgress(b.length, b.length);
          return b;
        }
        await cache.delete(key);
      }
    } catch { /* fall through to the network */ }
    const b = await this.stream(key, entry.bytes, onProgress, url);
    if (await this.d.digest(b) === entry.sha256) {
      try {
        await cache.put(key, new Response(b as BodyInit, { headers: {
          "content-type": "application/octet-stream",
          "content-length": String(b.length) } }));
      } catch { /* quota: the load still succeeds */ }
    }
    return b;
  }

  /** Fetch with byte progress. `total` is the index's decompressed size
   * when known (Content-Length may be absent or the compressed size);
   * 0 means fall back to Content-Length. */
  private async stream(fetchUrl: string, total: number, onProgress: Progress,
      url: string): Promise<Uint8Array> {
    const file = url.slice(url.lastIndexOf("/") + 1);
    const init = fetchUrl === url ? undefined : { cache: "no-store" as const };
    const res = await this.d.fetch(fetchUrl, init);
    if (!res.ok) throw new Error(`fetch ${file}: HTTP ${res.status}`);
    if (total === 0) total = Number(res.headers.get("content-length") ?? 0);
    if (!res.body) {
      const b = new Uint8Array(await res.arrayBuffer());
      onProgress(b.length, b.length);
      return b;
    }
    const reader = res.body.getReader();
    const chunks: Uint8Array[] = [];
    let loaded = 0;
    onProgress(0, total);
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      loaded += value.length;
      onProgress(loaded, total);
    }
    const b = new Uint8Array(loaded);
    let off = 0;
    for (const c of chunks) { b.set(c, off); off += c.length; }
    onProgress(loaded, loaded);
    return b;
  }
}

/** A store on the browser globals; uncached when Cache API or
 * crypto.subtle is missing (e.g. an insecure context). */
export function browserModelStore(): ModelStore {
  const subtle = typeof crypto !== "undefined" ? crypto.subtle : undefined;
  const hex = async (b: Uint8Array) => {
    const h = new Uint8Array(await subtle!.digest("SHA-256", b as BufferSource));
    return Array.from(h, (x) => x.toString(16).padStart(2, "0")).join("");
  };
  return new ModelStore({
    caches: typeof caches !== "undefined" && subtle ? caches : null,
    fetch: (input, init) => fetch(input, init),
    digest: hex,
  });
}
