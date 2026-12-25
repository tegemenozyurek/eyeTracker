// Downloads what the detection needs and reports real progress. Nothing here talks to a server of ours: the libraries
// come from jsDelivr, the face model from Google, the eye model from this site.
//
// The big files are pinned versions, so they are kept in the browser's Cache Storage: the second visit skips the download.

const CACHE = "eyetracker-models-1";

async function read(url, { keep, onBytes, signal }) {
  const cache = keep && "caches" in globalThis ? await caches.open(CACHE).catch(() => null) : null;
  const hit = await cache?.match(url).catch(() => null);
  const response = hit ?? await fetch(url, { signal });
  if (!response.ok) throw new Error(`${response.status} for ${url}`);
  const parts = [];
  for (const reader = response.body.getReader(); ;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    onBytes(value.length);
  }
  const blob = new Blob(parts, { type: url.endsWith(".wasm") ? "application/wasm" : "application/octet-stream" });
  if (cache && !hit) await cache.put(url, new Response(blob)).catch(() => {});   // full disk or private mode: downloads again next time
  return blob;
}

// items: [{ key, url, bytes (unpacked size), keep }]. Calls onProgress(share 0-1). Returns { key: Blob }.
export async function download(items, onProgress) {
  const stop = new AbortController();       // one file failed: the others must not go on reporting progress
  const total = items.reduce((a, i) => a + i.bytes, 0), seen = items.map(() => 0);
  const blobs = await Promise.all(items.map((item, k) => read(item.url, { keep: item.keep, signal: stop.signal, onBytes(n) {
    if (stop.signal.aborted) return;
    seen[k] = Math.min(item.bytes, seen[k] + n);
    onProgress(seen.reduce((a, b) => a + b, 0) / total);
  } }))).catch((err) => { stop.abort(); throw err; });
  return Object.fromEntries(items.map((item, k) => [item.key, blobs[k]]));
}
