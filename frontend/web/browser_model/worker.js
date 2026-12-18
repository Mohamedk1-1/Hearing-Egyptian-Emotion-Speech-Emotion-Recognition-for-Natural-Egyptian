// Runs the emotion model inside the visitor's browser, off the page's main thread.
// Mirrors backend/inference.py: the same windows, normalisation, five-class rule and merging.
import * as ort from './ort/ort.wasm.min.mjs';

const MODEL = new URL('../model/', import.meta.url);
const ORT = new URL('./ort/', import.meta.url);
let session, loading;

const manifest = fetch(new URL('manifest.json', MODEL), { cache: 'no-cache' }).then((r) => {
  if (!r.ok) throw new Error('The model files are missing.');
  return r.json();
});
manifest.catch(() => {}); // reported by whichever call awaits it

async function download(m, report) {
  // Parts are named after the model's hash, so a cached part never goes stale.
  const cache = await caches.open('emotion-model').catch(() => null);
  if (cache) {
    for (const req of await cache.keys()) if (!m.parts.some((p) => req.url.endsWith('/' + p))) await cache.delete(req);
  }
  const data = new Uint8Array(m.bytes);
  let at = 0;
  for (const part of m.parts) {
    const url = new URL(part, MODEL).href;
    let r = cache && (await cache.match(url));
    const cached = !!r;
    if (!r) r = await fetch(url);
    if (!r.ok) throw new Error('The model could not be downloaded.');
    const start = at;
    const reader = r.body.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      data.set(value, at);
      at += value.length;
      report('download', at / m.bytes);
    }
    // Not being able to cache (private window, full disk) only means downloading again next time.
    if (cache && !cached) await cache.put(url, new Response(data.slice(start, at))).catch(() => {});
  }
  if (at !== m.bytes) throw new Error('The model download was incomplete.');
  return data;
}

async function load(report) {
  const m = await manifest;
  const data = await download(m, report);
  report('start', 0);
  ort.env.wasm.wasmPaths = ORT.href;
  // Threads need cross-origin isolation, which coi.js sets up; without it one thread is used.
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(8, Math.max(1, Math.ceil((navigator.hardwareConcurrency || 2) / 2))) : 1;
  session = await ort.InferenceSession.create(data, { executionProviders: ['wasm'] });
}

/** Arousal and category probabilities for one window of samples. */
async function score(wave) {
  const x = new Float32Array(Math.max(wave.length, 1600));
  x.set(wave);
  let mean = 0;
  for (const v of x) mean += v;
  mean /= x.length;
  let variance = 0;
  for (const v of x) variance += (v - mean) ** 2;
  const std = Math.sqrt(variance / x.length) + 1e-7;
  for (let i = 0; i < x.length; i++) x[i] = (x[i] - mean) / std;
  const out = await session.run({ x: new ort.Tensor('float32', x, [1, x.length]) });
  return [Array.from(out.arousal.data), Array.from(out.category.data)];
}

export const five = (a, c) => [a[1], a[0], a[2] * c[0], a[2] * c[1], a[2] * c[2]];

export function clipStarts(length, window) {
  if (length <= window) return [0];
  const starts = [];
  for (let s = 0; s + window <= length; s += window / 2) starts.push(s);
  if (starts.at(-1) + window < length) starts.push(length - window);
  return starts;
}

export function timelineStarts(length, sr, win = 2, hop = 1) {
  const starts = [];
  for (let s = 0; s < Math.max(1, length - win * sr + 1); s += hop * sr) starts.push(s);
  return starts;
}

export function mergeMoments(rows) {
  const moments = [];
  for (const r of rows) {
    if (!r.flag) continue;
    const last = moments.at(-1);
    if (last && r.start <= last.end) {
      last.end = Math.max(last.end, r.end);
      last.peak = Math.max(last.peak, r.confidence);
    } else moments.push({ start: r.start, end: r.end, peak: r.confidence });
  }
  return moments;
}

async function analyse(y, report) {
  const m = await manifest;
  const sr = m.sample_rate;
  const labels = m.info.labels;
  const combine = (a, c) => (m.has_category ? five(a, c) : a);
  const describe = (p) => {
    const best = p.indexOf(Math.max(...p));
    return { label: labels[best], confidence: p[best], probabilities: Object.fromEntries(labels.map((l, i) => [l, p[i]])) };
  };
  const duration = y.length / sr;
  const times = timelineStarts(y.length, sr);
  const clips = clipStarts(y.length, m.max_sec * sr);
  // A window's cost grows with its length, so progress counts samples rather than windows.
  const total = times.length * 2 + clips.length * Math.min(m.max_sec, duration);
  let done = 0;
  const step = async (start, sec) => {
    const r = await score(y.subarray(start, start + sec * sr));
    done += Math.min(sec, duration);
    report('analyse', Math.min(1, done / total));
    return r;
  };
  report('analyse', 0);
  const flagLabel = labels.includes('angry') ? 'angry' : 'high';
  const timeline = [];
  for (const s of times) {
    const { label, confidence, probabilities } = describe(combine(...(await step(s, 2))));
    timeline.push({ start: s / sr, end: Math.min(s / sr + 2, duration), emotion: label, confidence, probabilities, flag: label === flagLabel });
  }
  const a = [0, 0, 0];
  const c = [0, 0, 0];
  for (const s of clips) {
    const [pa, pc] = await step(s, m.max_sec);
    for (let i = 0; i < 3; i++) {
      a[i] += pa[i] / clips.length;
      c[i] += pc[i] / clips.length;
    }
  }
  return {
    duration: Math.round(duration * 100) / 100,
    clip: { ...describe(combine(a, c)), transcript: '', seconds_scored: Math.round(duration * 100) / 100 },
    timeline,
    flag_label: flagLabel,
    moments: mergeMoments(timeline),
  };
}

self.onmessage = async ({ data: { id, type, samples } }) => {
  const report = (stage, value) => self.postMessage({ id, stage, value });
  try {
    if (type === 'info') return self.postMessage({ id, result: (await manifest).info });
    loading ??= load(report);
    try {
      await loading;
    } catch (e) {
      loading = undefined; // let "Try again" start over
      throw e;
    }
    self.postMessage({ id, result: await analyse(samples, report) });
  } catch (e) {
    self.postMessage({ id, error: String(e?.message ?? e) });
  }
};
