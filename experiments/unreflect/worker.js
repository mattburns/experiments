// Runs the reflection-separation model off the main thread.
// ONNX Runtime Web is the one outside dependency; it's pinned and loaded from a CDN.
import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs';

const MODEL_URL = new URL('./dsrnet_s.onnx', import.meta.url).href;
const MODEL_BYTES = 45372607;
const SIZES = [1024, 768, 512, 384];

let modelBytes = null;
let session = null;
let backend = null;

const post = (type, data = {}, transfer = []) => self.postMessage({ type, ...data }, transfer);

async function fetchModel() {
  const res = await fetch(MODEL_URL);
  if (!res.ok) throw new Error(`Couldn't download the model (HTTP ${res.status}).`);
  const reader = res.body.getReader();
  const chunks = [];
  let got = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    got += value.length;
    post('download', { fraction: Math.min(1, got / MODEL_BYTES) });
  }
  const bytes = new Uint8Array(got);
  let at = 0;
  for (const c of chunks) { bytes.set(c, at); at += c.length; }
  return bytes;
}

async function createSession(ep) {
  session = await ort.InferenceSession.create(modelBytes, {
    executionProviders: [ep],
    graphOptimizationLevel: 'all',
  });
  backend = ep;
}

async function init(force) {
  if (session) return;
  if (!modelBytes) modelBytes = await fetchModel();
  post('preparing');
  const eps = force ? [force] : (self.navigator.gpu ? ['webgpu', 'wasm'] : ['wasm']);
  let lastError;
  for (const ep of eps) {
    try { await createSession(ep); return; } catch (e) { lastError = e; }
  }
  throw lastError;
}

// Model input size: long side at most `side`, both dimensions multiples of 32, never upscaled.
function modelSize(W, H, side) {
  const k = Math.min(1, side / Math.max(W, H));
  const fit = (d) => Math.max(64, Math.round(d * k / 32) * 32);
  return [fit(W), fit(H)];
}

async function infer(bitmap, side) {
  const W = bitmap.width, H = bitmap.height;
  const [w, h] = modelSize(W, H, side);
  const small = new OffscreenCanvas(w, h).getContext('2d', { willReadFrequently: true });
  small.imageSmoothingQuality = 'high';
  small.drawImage(bitmap, 0, 0, w, h);
  const px = small.getImageData(0, 0, w, h).data;
  const n = w * h;
  const x = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    x[i] = px[i * 4] / 255;
    x[n + i] = px[i * 4 + 1] / 255;
    x[2 * n + i] = px[i * 4 + 2] / 255;
  }
  const out = await session.run({ image: new ort.Tensor('float32', x, [1, 3, h, w]) });
  const scene = out.scene.data, reflection = out.reflection.data;
  // What the model took away, kept as a signed difference so it can be applied at full resolution.
  const removed = new Float32Array(3 * n);
  for (let i = 0; i < 3 * n; i++) removed[i] = x[i] - scene[i];
  return { w, h, removed, reflection };
}

// The model works on a shrunken copy. Rather than upscaling its blurry output, upscale only the
// part it removed and subtract that from the full-resolution photo, which keeps the fine detail.
function compose(bitmap, { w, h, removed, reflection }) {
  const W = bitmap.width, H = bitmap.height;
  const ctx = new OffscreenCanvas(W, H).getContext('2d', { willReadFrequently: true });
  ctx.drawImage(bitmap, 0, 0);
  const orig = ctx.getImageData(0, 0, W, H).data;
  const sceneOut = new Uint8ClampedArray(W * H * 4);
  const reflOut = new Uint8ClampedArray(W * H * 4);
  const n = w * h;

  const x0 = new Int32Array(W), x1 = new Int32Array(W), fx = new Float32Array(W);
  for (let X = 0; X < W; X++) {
    const u = Math.min(w - 1, Math.max(0, (X + 0.5) * w / W - 0.5));
    x0[X] = Math.floor(u); x1[X] = Math.min(w - 1, x0[X] + 1); fx[X] = u - x0[X];
  }
  for (let Y = 0; Y < H; Y++) {
    const v = Math.min(h - 1, Math.max(0, (Y + 0.5) * h / H - 0.5));
    const y0 = Math.floor(v), y1 = Math.min(h - 1, y0 + 1), fy = v - y0;
    const r0 = y0 * w, r1 = y1 * w;
    for (let X = 0; X < W; X++) {
      const a = r0 + x0[X], b = r0 + x1[X], c = r1 + x0[X], d = r1 + x1[X];
      const wb = fx[X] * (1 - fy), wc = (1 - fx[X]) * fy, wd = fx[X] * fy, wa = 1 - wb - wc - wd;
      const o = (Y * W + X) * 4;
      for (let ch = 0; ch < 3; ch++) {
        const p = ch * n;
        const rem = removed[p + a] * wa + removed[p + b] * wb + removed[p + c] * wc + removed[p + d] * wd;
        const ref = reflection[p + a] * wa + reflection[p + b] * wb + reflection[p + c] * wc + reflection[p + d] * wd;
        sceneOut[o + ch] = orig[o + ch] - rem * 255;
        reflOut[o + ch] = ref * 255;
      }
      sceneOut[o + 3] = 255;
      reflOut[o + 3] = 255;
    }
  }
  return { W, H, scene: sceneOut.buffer, reflection: reflOut.buffer };
}

async function run(bitmap, side) {
  let sizes = SIZES.filter((s) => s <= side);
  if (!sizes.length) sizes = [SIZES[SIZES.length - 1]];
  let lastError;
  for (let i = 0; i < sizes.length; i++) {
    try {
      const t0 = performance.now();
      const result = await infer(bitmap, sizes[i]);
      const ms = performance.now() - t0;
      const img = compose(bitmap, result);
      post('result', { ...img, ms, backend, modelW: result.w, modelH: result.h, side: sizes[i] },
        [img.scene, img.reflection]);
      return;
    } catch (e) {
      // Usually the GPU running out of memory: step down a size, and as a last resort leave the GPU.
      lastError = e;
      if (i === sizes.length - 1 && backend === 'webgpu') {
        try {
          await createSession('wasm');
          post('backend', { backend });
          sizes.push(Math.min(512, sizes[i]));
        } catch (e2) { lastError = e2; }
      } else if (i < sizes.length - 1) {
        post('retry', { side: sizes[i + 1] });
      }
    }
  }
  throw lastError;
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === 'run') {
      await init(data.force);
      post('running', { backend });
      await run(data.bitmap, data.side);
      data.bitmap.close();
    }
  } catch (e) {
    post('error', { message: String((e && e.message) || e) });
  }
};
