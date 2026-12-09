// Classical page layout for SikaDeer-Flash-OCR in the browser: a line-by-line port of src/sikadeer_flash/segment.py
// (which is SikaDeer-OCR's own line finder). No OpenCV: the few image operations it needs are written out below
// with OpenCV's conventions (8-connectivity, rectangular kernels anchored at floor(k/2), pixels outside the image
// ignored by erosion and dilation).
//
// Images are {w, h, data}: data is Uint8ClampedArray RGBA (canvas ImageData) or a Uint8Array RGB with ch = 3.
(function (root) {
  'use strict';

  // ---------------------------------------------------------------- basic image operations
  function gray(img) {                                   // cv2.COLOR_RGB2GRAY, fixed point as in OpenCV
    const n = img.w * img.h, ch = img.ch || 4, d = img.data, g = new Uint8Array(n);
    for (let i = 0, j = 0; i < n; i++, j += ch) g[i] = (d[j] * 4899 + d[j + 1] * 9617 + d[j + 2] * 1868 + 8192) >> 14;
    return g;
  }

  function minChannel(img) {                             // crop.min(axis=2)
    const n = img.w * img.h, ch = img.ch || 4, d = img.data, g = new Uint8Array(n);
    for (let i = 0, j = 0; i < n; i++, j += ch) g[i] = Math.min(d[j], d[j + 1], d[j + 2]);
    return g;
  }

  function gaussian1(g, w, h) {                          // cv2.GaussianBlur(g, (0, 0), 1.0): 7 taps, BORDER_REFLECT_101
    const k = [], s = 1.0; let sum = 0;
    for (let i = -3; i <= 3; i++) { const v = Math.exp(-(i * i) / (2 * s * s)); k.push(v); sum += v; }
    for (let i = 0; i < 7; i++) k[i] /= sum;
    const refl = (i, n) => (n === 1 ? 0 : i < 0 ? -i : i >= n ? 2 * n - 2 - i : i);
    const tmp = new Float32Array(w * h), out = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let a = 0; for (let t = -3; t <= 3; t++) a += k[t + 3] * g[y * w + refl(x + t, w)];
      tmp[y * w + x] = a;
    }
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let a = 0; for (let t = -3; t <= 3; t++) a += k[t + 3] * tmp[refl(y + t, h) * w + x];
      out[y * w + x] = Math.min(255, Math.max(0, Math.round(a)));
    }
    return out;
  }

  // 1-D running max / min over a window [i - a, i - a + K - 1] (a = floor(K / 2)), outside pixels ignored.
  function run1d(src, n, stride, off, K, isMax, dst) {
    const a = Math.floor(K / 2);
    // monotonic deque on indices
    const q = new Int32Array(n); let head = 0, tail = 0, next = 0;
    for (let i = 0; i < n; i++) {
      const lo = i - a, hi = Math.min(n - 1, i - a + K - 1);
      while (next <= hi) {
        const v = src[off + next * stride];
        while (tail > head) {
          const u = src[off + q[tail - 1] * stride];
          if (isMax ? u <= v : u >= v) tail--; else break;
        }
        q[tail++] = next++;
      }
      while (head < tail && q[head] < lo) head++;
      dst[off + i * stride] = head < tail ? src[off + q[head] * stride] : (isMax ? 0 : 255);
    }
  }

  function morph(g, w, h, kh, kw, isMax) {               // dilate (max) or erode (min) with a kh x kw rectangle
    let cur = g;
    if (kw > 1) { const o = new Uint8Array(w * h); for (let y = 0; y < h; y++) run1d(cur, w, 1, y * w, kw, isMax, o); cur = o; }
    if (kh > 1) { const o = new Uint8Array(w * h); for (let x = 0; x < w; x++) run1d(cur, h, w, x, kh, isMax, o); cur = o; }
    return cur === g ? g.slice() : cur;
  }
  const dilate = (g, w, h, kh, kw) => morph(g, w, h, kh, kw, true);
  const erode = (g, w, h, kh, kw) => morph(g, w, h, kh, kw, false);
  const opening = (g, w, h, kh, kw) => dilate(erode(g, w, h, kh, kw), w, h, kh, kw);
  const closing = (g, w, h, kh, kw) => erode(dilate(g, w, h, kh, kw), w, h, kh, kw);

  // connectedComponentsWithStats(bin, 8): labels in raster order of each component's first pixel.
  // Returns {n, labels, stats: [[x, y, w, h, area]] (index 0 = background), cen: [[cx, cy]]}
  function components(bin, w, h) {
    const lab = new Int32Array(w * h), parent = [0];
    const find = (a) => { while (parent[a] !== a) { parent[a] = parent[parent[a]]; a = parent[a]; } return a; };
    const unite = (a, b) => { a = find(a); b = find(b); if (a !== b) { if (a < b) parent[b] = a; else parent[a] = b; } return Math.min(a, b); };
    let next = 1;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const i = y * w + x; if (!bin[i]) continue;
      let l = 0;
      const nb = [];
      if (x > 0 && lab[i - 1]) nb.push(lab[i - 1]);
      if (y > 0) {
        if (x > 0 && lab[i - w - 1]) nb.push(lab[i - w - 1]);
        if (lab[i - w]) nb.push(lab[i - w]);
        if (x < w - 1 && lab[i - w + 1]) nb.push(lab[i - w + 1]);
      }
      if (!nb.length) { parent.push(next); l = next++; } else { l = nb[0]; for (let k = 1; k < nb.length; k++) l = unite(l, nb[k]); }
      lab[i] = l;
    }
    const remap = new Int32Array(next); let n = 1;
    const stats = [[0, 0, w, h, 0]], acc = [[0, 0]];
    for (let i = 0; i < w * h; i++) {
      if (!lab[i]) { stats[0][4]++; continue; }
      const r = find(lab[i]);
      if (!remap[r]) { remap[r] = n++; stats.push([1e9, 1e9, -1, -1, 0]); acc.push([0, 0]); }
      const L = remap[r]; lab[i] = L;
      const x = i % w, y = (i / w) | 0, s = stats[L];
      if (x < s[0]) s[0] = x; if (y < s[1]) s[1] = y; if (x > s[2]) s[2] = x; if (y > s[3]) s[3] = y;
      s[4]++; acc[L][0] += x; acc[L][1] += y;
    }
    const cen = [[0, 0]];
    for (let L = 1; L < n; L++) { const s = stats[L]; s[2] = s[2] - s[0] + 1; s[3] = s[3] - s[1] + 1; cen.push([acc[L][0] / s[4], acc[L][1] / s[4]]); }
    return { n, labels: lab, stats, cen };
  }

  function median(a) {
    if (!a.length) return NaN;
    const s = Float64Array.from(a).sort(); const m = s.length >> 1;
    return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
  }
  const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
  const std = (a) => { const m = mean(a); return Math.sqrt(a.reduce((x, y) => x + (y - m) * (y - m), 0) / a.length); };

  function crop(img, x0, y0, x1, y1) {
    const ch = img.ch || 4, w = x1 - x0, h = y1 - y0, out = new Uint8ClampedArray(w * h * ch);
    for (let y = 0; y < h; y++) out.set(img.data.subarray(((y0 + y) * img.w + x0) * ch, ((y0 + y) * img.w + x1) * ch), y * w * ch);
    return { w, h, ch, data: out };
  }

  // ---------------------------------------------------------------- segment.py
  function segments(profile, thr) {
    const out = []; let a = -1;
    for (let i = 0; i <= profile.length; i++) {
      const on = i < profile.length && profile[i] > thr;
      if (on && a < 0) a = i; else if (!on && a >= 0) { out.push([a, i]); a = -1; }
    }
    return out;
  }

  function mergeSmall(segs, frac = 0.4) {
    if (segs.length < 2) return segs;
    const med = median(segs.map(([a, b]) => b - a)), out = [];
    for (const [a, b] of segs) {
      if (out.length && (b - a) < frac * med) out[out.length - 1] = [out[out.length - 1][0], b];
      else if (out.length && (out[out.length - 1][1] - out[out.length - 1][0]) < frac * med) out[out.length - 1] = [out[out.length - 1][0], b];
      else out.push([a, b]);
    }
    return out;
  }

  function inkMap(g, w, h, blur) {                       // (close(g, 25x25) - g) > 28
    const gg = blur ? gaussian1(g, w, h) : g;
    const bg = closing(gg, w, h, 25, 25), ink = new Uint8Array(w * h);
    for (let i = 0; i < w * h; i++) ink[i] = bg[i] - gg[i] > 28 ? 1 : 0;
    return ink;
  }

  function splitLines(img, pad = 0.18) {
    const w = img.w, h = img.h;
    const ink = inkMap(gray(img), w, h, true);
    for (const [kh, kw] of [[1, Math.max(40, Math.floor(w / 3))], [Math.max(40, Math.floor(h / 3)), 1]]) {
      const rules = dilate(opening(ink, w, h, kh, kw), w, h, 3, 3);
      for (let i = 0; i < w * h; i++) if (rules[i]) ink[i] = 0;
    }
    let y0 = h, y1 = -1, x0 = w, x1 = -1, cnt = 0;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (ink[y * w + x]) {
      cnt++; if (y < y0) y0 = y; if (y > y1) y1 = y; if (x < x0) x0 = x; if (x > x1) x1 = x;
    }
    if (cnt < 8) return { vertical: false, boxes: [[0, 0, w, h]] };
    y1++; x1++;
    const rows = new Float32Array(y1 - y0), cols = new Float32Array(x1 - x0);
    for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) if (ink[y * w + x]) { rows[y - y0]++; cols[x - x0]++; }
    const rmax = Math.max(...rows), cmax = Math.max(...cols);
    const rs = mergeSmall(segments(rows, 0.03 * rmax)), cs = mergeSmall(segments(cols, 0.03 * cmax));
    const thR = median(rs.map(([a, b]) => b - a)), thC = median(cs.map(([a, b]) => b - a));
    const vertical = (y1 - y0) / Math.max(1, thC) > 1.15 * (x1 - x0) / Math.max(1, thR);
    const out = [];
    if (vertical) {
      const p = Math.trunc(thC * pad);
      for (const [a, b] of cs.slice().reverse()) out.push([Math.max(0, x0 + a - p), Math.max(0, y0 - p), Math.min(w, x0 + b + p), Math.min(h, y1 + p)]);
    } else {
      const p = Math.trunc(thR * pad);
      for (const [a, b] of rs) out.push([Math.max(0, x0 - p), Math.max(0, y0 + a - p), Math.min(w, x1 + p), Math.min(h, y0 + b + p)]);
    }
    return { vertical, boxes: out };
  }

  function findBlocks(img) {
    const w = img.w, h = img.h;
    const ink = inkMap(gray(img), w, h, false);
    const cc = components(ink, w, h);
    const hs = [];
    for (let k = 1; k < cc.n; k++) { const bh = cc.stats[k][3]; if (bh > 3 && bh < h * 0.1) hs.push(bh); }
    const ch = hs.length ? median(hs) : h / 60;
    const kx = Math.max(5, Math.trunc(2.0 * ch)), ky = Math.max(3, Math.trunc(0.9 * ch));
    const blob = dilate(ink, w, h, ky, kx);
    const cb = components(blob, w, h);
    let boxes = [];
    for (let k = 1; k < cb.n; k++) {
      const [x, y, bw, bh, a] = cb.stats[k];
      if (bw > w * 0.01 && bh > h * 0.004 && a > 0) boxes.push([x, y, x + bw, y + bh]);
    }
    if (!boxes.length) return [[0, 0, w, h]];
    const inside = (a, b) => {
      const ix = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])), iy = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
      return a !== b && ix * iy >= 0.9 * (a[2] - a[0]) * (a[3] - a[1]);
    };
    boxes = boxes.filter((a) => !boxes.some((b) => inside(a, b)));
    const byKey = (arr, key) => arr.map((v, i) => [key(v), i, v]).sort((p, q) => (p[0] - q[0]) || (p[1] - q[1])).map((p) => p[2]);
    let merged = true;
    while (merged) {
      merged = false;
      for (const a of byKey(boxes, (b) => b[2] - b[0])) {
        for (const b of boxes) {
          if (a === b || (b[2] - b[0]) <= (a[2] - a[0])) continue;
          const vy = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
          const gap = Math.max(b[0] - a[2], a[0] - b[2]);
          if (vy > 0.5 * (a[3] - a[1]) && gap < 2.5 * ch && (a[2] - a[0]) < 4 * ch) {
            b[0] = Math.min(a[0], b[0]); b[1] = Math.min(a[1], b[1]); b[2] = Math.max(a[2], b[2]); b[3] = Math.max(a[3], b[3]);
            boxes.splice(boxes.indexOf(a), 1); merged = true; break;
          }
        }
        if (merged) break;
      }
    }
    const wide = (b) => b[2] - b[0] >= 0.6 * w;
    const out = []; let run = [];
    const flush = () => {
      const cols = [];
      for (const b of byKey(run, (b) => b[0])) {
        let placed = false;
        for (const c of cols) {
          if (b[0] < c[c.length - 1][2] && b[2] > Math.min(...c.map((x) => x[0]))) { c.push(b); placed = true; break; }
        }
        if (!placed) cols.push([b]);
      }
      const rows = [];
      for (const b of byKey(run, (b) => (b[1] + b[3]) / 2)) {
        const r = rows.length ? rows[rows.length - 1] : null;
        if (r && Math.min(b[3], r[1]) - Math.max(b[1], r[0]) > 0.5 * (b[3] - b[1])) { r[0] = Math.min(r[0], b[1]); r[1] = Math.max(r[1], b[3]); r[2].push(b); }
        else rows.push([b[1], b[3], [b]]);
      }
      if (cols.length >= 2 && rows.length >= 3 && rows.filter((r) => r[2].length >= 2).length >= 0.6 * rows.length) {
        for (const r of rows) out.push(...byKey(r[2], (b) => b[0]));
      } else {
        for (const c of cols) out.push(...byKey(c, (b) => b[1]));
      }
      run = [];
    };
    for (const b of byKey(boxes, (b) => b[1])) { if (wide(b)) { flush(); out.push(b); } else run.push(b); }
    flush();
    return out;
  }

  function eraseRules(img, frac = 0.08) {
    const w = img.w, h = img.h, g = gray(img), ink = new Uint8Array(w * h);
    for (let i = 0; i < w * h; i++) ink[i] = g[i] < 160 ? 1 : 0;
    const hl = opening(ink, w, h, 1, Math.max(40, Math.trunc(w * frac)));
    const vl = opening(ink, w, h, Math.max(40, Math.trunc(h * frac)), 1);
    const both = new Uint8Array(w * h); let any = false;
    for (let i = 0; i < w * h; i++) { both[i] = hl[i] | vl[i]; if (both[i]) any = true; }
    if (!any) return img;
    const rules = dilate(both, w, h, 3, 3), ch = img.ch || 4, out = { w, h, ch, data: img.data.slice() };
    for (let i = 0; i < w * h; i++) if (rules[i]) { out.data[i * ch] = out.data[i * ch + 1] = out.data[i * ch + 2] = 255; }
    return out;
  }

  function findLeaders(img, minRun = 8, maxCv = 0.4) {
    const w = img.w, h = img.h, g = gray(img), ink = new Uint8Array(w * h);
    for (let i = 0; i < w * h; i++) ink[i] = g[i] < 160 ? 1 : 0;
    const cc = components(ink, w, h), st = cc.stats, n = cc.n;
    if (n <= minRun) return { runs: [], mask: null };
    const tall = [];
    for (let k = 1; k < n; k++) if (st[k][3] >= Math.max(8, Math.floor(h / 275))) tall.push(st[k][3]);
    const ch = tall.length ? median(tall) : 20.0, lim = Math.max(3.0, 0.4 * ch);
    const dots = [];
    for (let k = 1; k < n; k++) {
      const [, , bw, bh, a] = st[k];
      if (bw <= lim && bh <= lim && bw <= 2.5 * bh && bh <= 2.5 * bw && a >= 0.5 * bw * bh) dots.push(k);
    }
    const between = (a, b) => {
      const y0 = Math.min(st[a][1], st[b][1]), y1 = Math.max(st[a][1] + st[a][3], st[b][1] + st[b][3]);
      const x0 = st[a][0] + st[a][2], x1 = st[b][0];
      if (!(x1 > x0)) return false;
      for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) if (ink[y * w + x]) return true;
      return false;
    };
    const rows = [];
    const sortedDots = dots.map((k, i) => [cc.cen[k][1], i, k]).sort((p, q) => (p[0] - q[0]) || (p[1] - q[1])).map((p) => p[2]);
    for (const k of sortedDots) {
      const r = rows.length ? rows[rows.length - 1] : null;
      if (r && Math.abs(cc.cen[k][1] - r[0]) <= Math.max(2.0, 0.6 * lim)) { r[1].push(k); r[0] += (cc.cen[k][1] - r[0]) / r[1].length; }
      else rows.push([cc.cen[k][1], [k]]);
    }
    const runs = [], ids = new Set();
    for (const [, ks0] of rows) {
      const ks = ks0.map((k, i) => [st[k][0], i, k]).sort((p, q) => (p[0] - q[0]) || (p[1] - q[1])).map((p) => p[2]);
      let run = [ks[0]];
      for (const k of ks.slice(1).concat([null])) {
        const last = run[run.length - 1];
        const gap = k === null ? null : st[k][0] - (st[last][0] + st[last][2]);
        if (k !== null && gap > 0 && gap <= 1.2 * ch && !between(last, k)) { run.push(k); continue; }
        if (run.length >= minRun) {
          const xs = run.map((j) => st[j][0]), gaps = xs.slice(1).map((x, i) => x - xs[i]);
          const sz = run.map((j) => st[j][3]);
          if (std(gaps) <= maxCv * mean(gaps) && std(sz) <= 0.3 * mean(sz)) {
            runs.push({ x0: st[run[0]][0], x1: st[run[run.length - 1]][0] + st[run[run.length - 1]][2],
              y0: Math.min(...run.map((j) => st[j][1])), y1: Math.max(...run.map((j) => st[j][1] + st[j][3])), n: run.length });
            run.forEach((j) => ids.add(j));
          }
        }
        run = k !== null ? [k] : [];
      }
    }
    let mask = null;
    if (ids.size) { mask = new Uint8Array(w * h); for (let i = 0; i < w * h; i++) if (ids.has(cc.labels[i])) mask[i] = 1; }
    return { runs, mask };
  }

  function inkCols(img) {
    const g = minChannel(img); let lo = -1, hi = -1;
    for (let x = 0; x < img.w; x++) { let on = false; for (let y = 0; y < img.h; y++) if (g[y * img.w + x] < 160) { on = true; break; } if (on) { if (lo < 0) lo = x; hi = x; } }
    return lo < 0 ? null : [lo, hi + 1];
  }

  // layout(image) -> {blocks: [{bbox, lines: [{bbox, vertical, pieces: [[side, k]], dots}]}], crops: [{img, vertical}]}
  function layout(image, pad = 4) {
    const H = image.h, W = image.w, ch = image.ch || 4;
    image = eraseRules(image);
    const { runs, mask } = findLeaders(image);
    let seg = image;
    if (runs.length) {
      image = { w: W, h: H, ch, data: image.data.slice() };
      for (let i = 0; i < W * H; i++) if (mask[i]) image.data[i * ch] = image.data[i * ch + 1] = image.data[i * ch + 2] = 255;
      seg = { w: W, h: H, ch, data: image.data.slice() };
      for (const r of runs) for (let y = r.y0; y < r.y1; y++) for (let x = r.x0; x < r.x1; x++) { const j = (y * W + x) * ch; seg.data[j] = seg.data[j + 1] = seg.data[j + 2] = 0; }
    }
    const blocks = [], crops = [];
    for (let [X0, Y0, X1, Y1] of findBlocks(seg)) {
      X0 = Math.max(0, X0 - pad); Y0 = Math.max(0, Y0 - pad); X1 = Math.min(W, X1 + pad); Y1 = Math.min(H, Y1 + pad);
      const { vertical: v, boxes } = splitLines(crop(seg, X0, Y0, X1, Y1));
      const blk = { bbox: [X0, Y0, X1, Y1], lines: [] };
      for (const b of boxes) {
        if (b[2] - b[0] < 6 || b[3] - b[1] < 6) continue;
        const lx0 = X0 + b[0], ly0 = Y0 + b[1], lx1 = X0 + b[2], ly1 = Y0 + b[3];
        const lead = v ? null : (runs.find((r) => ly0 <= (r.y0 + r.y1) / 2 && (r.y0 + r.y1) / 2 <= ly1 && r.x0 >= lx0 - 2 && r.x1 <= lx1 + 2) || null);
        const pieces = [];
        if (lead) {
          for (const [side, a, z] of [['L', lx0, lead.x0], ['R', lead.x1, lx1]]) {
            if (!(z > a)) continue;
            const c = crop(image, a, ly0, z, ly1), cols = inkCols(c);
            if (cols) { pieces.push([side, crops.length]); crops.push({ img: crop(c, Math.max(0, cols[0] - 4), 0, Math.min(c.w, cols[1] + 4), c.h), vertical: v }); }
          }
        } else {
          pieces.push(['', crops.length]); crops.push({ img: crop(image, lx0, ly0, lx1, ly1), vertical: v });
        }
        blk.lines.push({ bbox: [lx0, ly0, lx1, ly1], vertical: v, pieces, dots: lead ? lead.n : 0 });
      }
      if (blk.lines.length) blocks.push(blk);
    }
    return { blocks, crops };
  }

  function joinLine(line, texts) {
    if (!line.pieces.length) return '.'.repeat(line.dots);
    let out = '';
    for (const [side, k] of line.pieces) {
      if (side === 'R') out += '.'.repeat(line.dots);
      out += texts[k];
      if (side === 'L' && line.pieces.length === 1) out += '.'.repeat(line.dots);
    }
    return out;
  }

  // page text; a block on the same row as the previous block's last line continues it after a space (segment.py join_blocks)
  function joinBlocks(blocks, lineText = (l) => l.text) {
    let out = '';
    blocks.forEach((b, k) => {
      if (k) {
        const p = blocks[k - 1].lines[blocks[k - 1].lines.length - 1].bbox, q = b.lines[0].bbox;
        const overlap = Math.min(p[3], q[3]) - Math.max(p[1], q[1]);
        const sameRow = !b.lines[0].vertical && q[0] >= p[2] - 2 && overlap > 0.5 * Math.min(p[3] - p[1], q[3] - q[1]);
        const h = Math.min(p[3] - p[1], q[3] - q[1]), gap = q[1] - p[3];
        out += sameRow ? ' ' : (!b.lines[0].vertical && gap >= 0 && gap < 0.8 * h ? '\n' : '\n\n');
      }
      out += b.lines.map(lineText).join('\n');
    });
    return out;
  }

  const api = { layout, joinLine, joinBlocks, splitLines, findBlocks, eraseRules, findLeaders, gray, components, crop };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.SikaDeerSegment = api;
})(typeof self !== 'undefined' ? self : this);
