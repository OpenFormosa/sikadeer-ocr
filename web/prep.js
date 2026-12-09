// Line image -> model input, and greedy CTC, for SikaDeer-Flash-OCR in the browser.
// fit() follows segment.py: bound the long side at 1280 (cv2.INTER_AREA), lift sides under 48 (cv2.INTER_CUBIC).
(function (root) {
  'use strict';
  const MAX_SIDE = 1280, MIN_SIDE = 48;

  // separable resampling: weights[dst] = [[src index, weight], ...]
  function areaWeights(n, m) {                           // n source pixels -> m < n pixels, box overlap
    const s = n / m, out = [];
    for (let d = 0; d < m; d++) {
      const a = d * s, b = (d + 1) * s, w = [];
      for (let i = Math.floor(a); i < Math.min(n, Math.ceil(b)); i++) {
        const ov = Math.min(b, i + 1) - Math.max(a, i);
        if (ov > 1e-9) w.push([i, ov / s]);
      }
      out.push(w);
    }
    return out;
  }
  function cubicWeights(n, m) {                          // OpenCV INTER_CUBIC, A = -0.75, edge pixels replicated
    const s = n / m, A = -0.75, out = [];
    const k = (x) => { x = Math.abs(x); return x <= 1 ? ((A + 2) * x - (A + 3)) * x * x + 1 : x < 2 ? ((A * x - 5 * A) * x + 8 * A) * x - 4 * A : 0; };
    for (let d = 0; d < m; d++) {
      const f = (d + 0.5) * s - 0.5, i0 = Math.floor(f), t = f - i0, w = [];
      for (let j = -1; j <= 2; j++) w.push([Math.min(n - 1, Math.max(0, i0 + j)), k(t - j)]);
      out.push(w);
    }
    return out;
  }
  function resize(img, W, H, area) {
    const ch = img.ch || 4, wx = (area ? areaWeights : cubicWeights)(img.w, W), wy = (area ? areaWeights : cubicWeights)(img.h, H);
    const tmp = new Float32Array(W * img.h * 3), out = new Uint8ClampedArray(W * H * 3);
    for (let y = 0; y < img.h; y++) for (let x = 0; x < W; x++) {
      let r = 0, g = 0, b = 0;
      for (const [i, w] of wx[x]) { const j = (y * img.w + i) * ch; r += w * img.data[j]; g += w * img.data[j + 1]; b += w * img.data[j + 2]; }
      const o = (y * W + x) * 3; tmp[o] = r; tmp[o + 1] = g; tmp[o + 2] = b;
    }
    for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
      let r = 0, g = 0, b = 0;
      for (const [i, w] of wy[y]) { const j = (i * W + x) * 3; r += w * tmp[j]; g += w * tmp[j + 1]; b += w * tmp[j + 2]; }
      const o = (y * W + x) * 3; out[o] = Math.round(r); out[o + 1] = Math.round(g); out[o + 2] = Math.round(b);
    }
    return { w: W, h: H, ch: 3, data: out };
  }

  function fit(img) {
    const h = img.h, w = img.w; let f = 1;
    if (Math.max(h, w) > MAX_SIDE) f = MAX_SIDE / Math.max(h, w);
    else if (Math.min(h, w) < MIN_SIDE) f = Math.min(MIN_SIDE / Math.min(h, w), MAX_SIDE / Math.max(h, w));
    if (f === 1) return img;
    const round = (x) => { const r = Math.round(x); return Math.abs(x % 1) === 0.5 && r % 2 ? r - 1 : r; };   // Python round()
    return resize(img, Math.max(8, round(w * f)), Math.max(8, round(h * f)), f < 1);
  }

  // RGB in [-1, 1], padded right / bottom with white to multiples of 32 -> {data, H, W, h, w}
  function toInput(img) {
    const ch = img.ch || 4, h = img.h, w = img.w, H = Math.ceil(h / 32) * 32, W = Math.ceil(w / 32) * 32;
    const x = new Float32Array(3 * H * W).fill(1);
    for (let y = 0; y < h; y++) for (let xx = 0; xx < w; xx++) {
      const j = (y * w + xx) * ch;
      for (let c = 0; c < 3; c++) x[c * H * W + y * W + xx] = img.data[j + c] / 127.5 - 1;
    }
    return { data: x, H, W, h, w };
  }

  // greedy CTC on log-probs [T, V] (first n frames): -> {text, conf}
  function ctcGreedy(logp, T, V, n, itos) {
    let prev = 0, text = '', conf = [];
    for (let t = 0; t < Math.min(n, T); t++) {
      let best = 0, bv = -Infinity; const o = t * V;
      for (let v = 0; v < V; v++) if (logp[o + v] > bv) { bv = logp[o + v]; best = v; }
      const p = Math.exp(bv);
      if (best !== 0 && best !== prev) { text += itos[best]; conf.push(p); } else if (best !== 0 && conf.length) conf[conf.length - 1] = Math.max(conf[conf.length - 1], p);
      prev = best;
    }
    return { text, conf };
  }

  const api = { fit, resize, toInput, ctcGreedy, MAX_SIDE, MIN_SIDE };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.SikaDeerPrep = api;
})(typeof self !== 'undefined' ? self : this);
