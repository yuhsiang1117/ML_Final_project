// Demo-mode room assessment: an in-browser stand-in for app/pipeline/room.py, used while the
// server (YOLO-World + MobileSAM on a GPU) is unreachable. Without a detector, objects are found
// with graph-based segmentation (Felzenszwalb & Huttenlocher, 2004) on CIELAB colour, so they are
// colour regions rather than recognised things. Each region gets the same colour analysis as the
// single-object demo, and the room summary follows room.py, so the report reads the same.

import { rgbToLab, chroma, hue, deltaE2000, labToHex, lchToHex, colorName, chromaLevel, infantCategory } from "./color.js";
import { analyzeRegion } from "./mock.js";
import { stageFor } from "./ui.js";

const MAX_SIDE = 640;
const K = 200;            // segmentation scale: larger → fewer, bigger segments
const MIN_SEG = 0.0008;   // segments smaller than this share of the image are merged into a neighbour
const MIN_AREA = 0.003;   // objects smaller than 0.3 % of the image are ignored (room.py)
const BG_BORDER = 0.02;   // segments touching the frame that are at least this big are wall or floor
const BG_ANY = 0.25;      // any segment this big is background
const MAX_OBJECTS = 12;
const WEAK_EDGE = 1.0;    // neighbouring segments whose shared boundary is this faint are one surface (a gradient)
const TAP_DE = 8;         // fallback growth: pixels within this ΔE76 of the tapped colour …
const TAP_STEP = 2;       // … reached without crossing a step larger than this
const TAP_MAX = 0.3;
const LEVELS = ["low", "mid", "high"];
const CATEGORIES = ["紅", "黃", "綠", "藍", "紫"];
const HUES = { 紅: 35, 黃: 95, 綠: 150, 藍: 270, 紫: 320 };
const SQ2 = Math.SQRT2;

function readPixels(src) {
  const s = Math.min(1, MAX_SIDE / Math.max(src.width, src.height));
  const c = document.createElement("canvas");
  c.width = Math.max(1, Math.round(src.width * s));
  c.height = Math.max(1, Math.round(src.height * s));
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(src, 0, 0, c.width, c.height);
  return { W: c.width, H: c.height, data: ctx.getImageData(0, 0, c.width, c.height).data };
}

/** CIELAB per pixel (interleaved L, a, b) plus a 3×3 box-blurred copy that the segmentation uses. */
function labImages(data, W, H) {
  const N = W * H, lab = new Float32Array(N * 3), blur = new Float32Array(N * 3);
  for (let k = 0; k < N; k++) {
    const [L, a, b] = rgbToLab(data[k * 4], data[k * 4 + 1], data[k * 4 + 2]);
    lab[k * 3] = L; lab[k * 3 + 1] = a; lab[k * 3 + 2] = b;
  }
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      let L = 0, a = 0, b = 0, n = 0;
      for (let yy = Math.max(0, y - 1); yy <= Math.min(H - 1, y + 1); yy++) {
        for (let xx = Math.max(0, x - 1); xx <= Math.min(W - 1, x + 1); xx++) {
          const q = (yy * W + xx) * 3;
          L += lab[q]; a += lab[q + 1]; b += lab[q + 2]; n++;
        }
      }
      const p = (y * W + x) * 3;
      blur[p] = L / n; blur[p + 1] = a / n; blur[p + 2] = b / n;
    }
  }
  return { lab, blur };
}

const dist3 = (A, p, q) => Math.hypot(A[p * 3] - A[q * 3], A[p * 3 + 1] - A[q * 3 + 1], A[p * 3 + 2] - A[q * 3 + 2]);

/** Felzenszwalb–Huttenlocher segmentation on 4-neighbour ΔE76 edges. → { seg, n } */
function segment(blur, W, H) {
  const N = W * H, M = 2 * N;
  const ea = new Int32Array(M), eb = new Int32Array(M), ew = new Float32Array(M);
  let m = 0;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const p = y * W + x;
      if (x + 1 < W) { ea[m] = p; eb[m] = p + 1; ew[m] = dist3(blur, p, p + 1); m++; }
      if (y + 1 < H) { ea[m] = p; eb[m] = p + W; ew[m] = dist3(blur, p, p + W); m++; }
    }
  }
  // counting sort of the edges by weight, in 0.1 ΔE buckets
  const B = 2000, bucket = (w) => Math.min(B - 1, Math.floor(w * 10));
  const start = new Int32Array(B + 1);
  for (let e = 0; e < m; e++) start[bucket(ew[e]) + 1]++;
  for (let i = 0; i < B; i++) start[i + 1] += start[i];
  const order = new Int32Array(m);
  for (let e = 0; e < m; e++) order[start[bucket(ew[e])]++] = e;

  const parent = new Int32Array(N), size = new Int32Array(N).fill(1), thr = new Float32Array(N).fill(K);
  for (let i = 0; i < N; i++) parent[i] = i;
  const find = (x) => {
    while (parent[x] !== x) { parent[x] = parent[parent[x]]; x = parent[x]; }
    return x;
  };
  const join = (a, b) => {
    if (size[a] < size[b]) [a, b] = [b, a];
    parent[b] = a;
    size[a] += size[b];
    return a;
  };
  for (let i = 0; i < m; i++) {
    const e = order[i], a = find(ea[e]), b = find(eb[e]);
    if (a === b) continue;
    const w = ew[e];
    if (w <= thr[a] && w <= thr[b]) {
      const r = join(a, b);
      thr[r] = w + K / size[r];
    }
  }
  const minSize = Math.max(20, Math.round(N * MIN_SEG));
  for (let i = 0; i < m; i++) {
    const e = order[i], a = find(ea[e]), b = find(eb[e]);
    if (a !== b && (size[a] < minSize || size[b] < minSize)) join(a, b);
  }

  const seg = new Int32Array(N), ids = new Map();
  for (let p = 0; p < N; p++) {
    const r = find(p);
    let id = ids.get(r);
    if (id === undefined) { id = ids.size; ids.set(r, id); }
    seg[p] = id;
  }
  return { seg, n: ids.size };
}

/** Same surface under different light: similar hue and chroma, or two near-neutral colours. */
function sameSurface(p, q) {
  const Cp = chroma(p[1], p[2]), Cq = chroma(q[1], q[2]);
  if (Cp < 15 && Cq < 15) return Math.hypot(p[1] - q[1], p[2] - q[2]) < 6;
  if (Cp < 15 || Cq < 15) return false;
  const dh = Math.abs(hue(p[1], p[2]) - hue(q[1], q[2]));
  const r = Cp / Cq;
  return Math.min(dh, 360 - dh) < 12 && r > 0.7 && r < 1.4;
}

/** Area, colour sum, frame contact and shared boundaries (length, summed ΔE across them) of each segment. */
function regionStats(seg, n, blur, W, H) {
  const area = new Float64Array(n), sum = new Float64Array(n * 3), border = new Uint8Array(n);
  const adj = new Map(); // a * n + b (a < b) → [shared boundary length, summed ΔE76 across it]
  const touch = (p, q) => {
    const s = seg[p], t = seg[q];
    if (s === t) return;
    const k = s < t ? s * n + t : t * n + s, v = adj.get(k);
    if (v) { v[0]++; v[1] += dist3(blur, p, q); } else adj.set(k, [1, dist3(blur, p, q)]);
  };
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const p = y * W + x, s = seg[p];
      area[s]++;
      sum[s * 3] += blur[p * 3]; sum[s * 3 + 1] += blur[p * 3 + 1]; sum[s * 3 + 2] += blur[p * 3 + 2];
      if (x === 0 || y === 0 || x === W - 1 || y === H - 1) border[s] = 1;
      if (x + 1 < W) touch(p, p + 1);
      if (y + 1 < H) touch(p, p + W);
    }
  }
  return { area, sum, border, adj };
}

/** Join neighbouring segments separated only by a faint boundary (the bands of a wall gradient). */
function mergeWeak(seg, n, blur, W, H) {
  const { adj } = regionStats(seg, n, blur, W, H);
  const par = new Int32Array(n);
  for (let s = 0; s < n; s++) par[s] = s;
  const root = (x) => {
    while (par[x] !== x) { par[x] = par[par[x]]; x = par[x]; }
    return x;
  };
  for (const [k, [len, sumDE]] of adj) {
    if (len >= 4 && sumDE / len < WEAK_EDGE) {
      const a = root(Math.floor(k / n)), b = root(k % n);
      if (a !== b) par[b] = a;
    }
  }
  const ids = new Map(), out = new Int32Array(seg.length);
  for (let p = 0; p < seg.length; p++) {
    const r = root(seg[p]);
    let id = ids.get(r);
    if (id === undefined) { id = ids.size; ids.set(r, id); }
    out[p] = id;
  }
  return { seg: out, n: ids.size };
}

/**
 * Segments → object groups: drop the wall and floor, join shaded faces of one surface,
 * fold small fragments (highlights, edges) into the object they touch most.
 * → Int16Array owner map (0 = none, i = i-th object, largest first)
 */
function findObjects(seg, n, blur, W, H) {
  const N = W * H;
  const { area, sum, border, adj } = regionStats(seg, n, blur, W, H);
  const mean = (s) => [sum[s * 3] / area[s], sum[s * 3 + 1] / area[s], sum[s * 3 + 2] / area[s]];
  const bg = new Uint8Array(n);
  for (let s = 0; s < n; s++) bg[s] = (border[s] && area[s] >= BG_BORDER * N) || area[s] >= BG_ANY * N ? 1 : 0;

  // Segments hemmed in by the background also belong to it: thin lines (the corner where wall
  // meets floor) and shadows (a darker patch of the same floor colour).
  const edge = new Float64Array(n), bgEdge = new Float64Array(n), bgBest = new Int32Array(n).fill(-1), bgBestLen = new Float64Array(n);
  for (const [k, [len]] of adj) {
    const s = Math.floor(k / n), t = k % n;
    edge[s] += len; edge[t] += len;
    for (const [a, b] of [[s, t], [t, s]]) {
      if (!bg[b]) continue;
      bgEdge[a] += len;
      if (len > bgBestLen[a]) { bgBestLen[a] = len; bgBest[a] = b; }
    }
  }
  const extra = [];
  for (let s = 0; s < n; s++) {
    if (bg[s] || !edge[s]) continue;
    const hemmed = bgEdge[s] / edge[s];
    const thin = area[s] / edge[s] < 2.5 && hemmed >= 0.6;
    const b = bgBest[s], ms = mean(s);
    // same surface as the floor next to it: a darker patch (shadow), or a patch of a coloured floor
    // between objects. Near-neutral patches must be darker, so a beige toy against a beige wall stays.
    const floor = b >= 0 && sameSurface(ms, mean(b)) && (
      (hemmed >= 0.5 && ms[0] < mean(b)[0] - 3) || (hemmed >= 0.25 && chroma(ms[1], ms[2]) >= 15));
    if (thin || floor) extra.push(s);
  }
  for (const s of extra) bg[s] = 1;

  const par = new Int32Array(n);
  for (let s = 0; s < n; s++) par[s] = s;
  const root = (x) => {
    while (par[x] !== x) { par[x] = par[par[x]]; x = par[x]; }
    return x;
  };
  const unite = (a, b) => { a = root(a); b = root(b); if (a !== b) par[b] = a; };

  const nb = Array.from({ length: n }, () => []);
  for (const [k, [len]] of adj) {
    const s = Math.floor(k / n), t = k % n;
    if (bg[s] || bg[t]) continue;
    nb[s].push([t, len]);
    nb[t].push([s, len]);
    if (len >= 8 && sameSurface(mean(s), mean(t))) unite(s, t);
  }
  // small fragments (highlights, edges) join the object they touch most, unless they mostly touch background
  for (let s = 0; s < n; s++) {
    if (bg[s] || area[s] >= MIN_AREA * N) continue;
    let best = -1, bestLen = 0;
    for (const [t, len] of nb[s]) if (len > bestLen) { best = t; bestLen = len; }
    if (best >= 0 && bestLen >= bgEdge[s]) unite(best, s);
  }

  const groupArea = new Map();
  for (let s = 0; s < n; s++) if (!bg[s]) groupArea.set(root(s), (groupArea.get(root(s)) || 0) + area[s]);
  const keep = [...groupArea].filter(([, a]) => a >= MIN_AREA * N).sort((a, b) => b[1] - a[1]).slice(0, MAX_OBJECTS);
  const index = new Map(keep.map(([g], i) => [g, i + 1]));
  const owner = new Int16Array(N);
  for (let p = 0; p < N; p++) {
    const s = seg[p];
    if (!bg[s]) owner[p] = index.get(root(s)) || 0;
  }
  return { owner, count: keep.length };
}

/**
 * A tapped object (the point prompt of room.py). Take the fine segment under the tap, before the
 * faint-boundary merge, so a beige toy is cut along its outline even where it merged into the
 * wall; if that segment is the wall itself, grow from the tap without crossing an edge.
 * → pixel indices
 */
function tapRegion(owner, fine, blur, W, H, x, y) {
  const N = W * H, cap = TAP_MAX * N;
  const sx = Math.min(W - 1, Math.max(0, Math.round(x * W))), sy = Math.min(H - 1, Math.max(0, Math.round(y * H)));
  const seed = sy * W + sx;
  if (owner[seed]) return [];
  const own = [];
  for (let p = 0; p < N; p++) if (fine[p] === fine[seed] && !owner[p]) own.push(p);
  if (own.length >= 50 && own.length <= cap) return own;
  const m = [0, 0, 0];
  let n = 0;
  for (let yy = Math.max(0, sy - 2); yy <= Math.min(H - 1, sy + 2); yy++) {
    for (let xx = Math.max(0, sx - 2); xx <= Math.min(W - 1, sx + 2); xx++) {
      const q = (yy * W + xx) * 3;
      m[0] += blur[q]; m[1] += blur[q + 1]; m[2] += blur[q + 2]; n++;
    }
  }
  m[0] /= n; m[1] /= n; m[2] /= n;
  const near = (p) => Math.hypot(blur[p * 3] - m[0], blur[p * 3 + 1] - m[1], blur[p * 3 + 2] - m[2]) < TAP_DE;
  const seen = new Uint8Array(N), out = [seed];
  seen[seed] = 1;
  for (let i = 0; i < out.length && out.length < cap; i++) {
    const p = out[i], px = p % W;
    for (const q of [px > 0 ? p - 1 : -1, px + 1 < W ? p + 1 : -1, p - W, p + W]) {
      if (q < 0 || q >= N || seen[q]) continue;
      if (!owner[q] && near(q) && dist3(blur, p, q) < TAP_STEP) { seen[q] = 1; out.push(q); }
    }
  }
  return out;
}

/** Inner pixels (mask eroded by 2 px) and the band around the object (its local background). */
function bands(labels, id, box, area, W, H) {
  const r = Math.max(3, 0.25 * Math.sqrt(area)), R = Math.ceil(r) + 1;
  const x0 = Math.max(0, box[0] - R), x1 = Math.min(W - 1, box[2] + R);
  const y0 = Math.max(0, box[1] - R), y1 = Math.min(H - 1, box[3] + R);
  const cw = x1 - x0 + 1, ch = y1 - y0 + 1, d = new Float32Array(cw * ch);
  const isIn = (x, y) => x >= 0 && y >= 0 && x < W && y < H && labels[y * W + x] === id;
  for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) d[y * cw + x] = isIn(x + x0, y + y0) ? 0 : 1e9;
  // chamfer distance to the object, two passes
  for (let y = 0; y < ch; y++) {
    for (let x = 0; x < cw; x++) {
      const i = y * cw + x;
      let v = d[i];
      if (!v) continue;
      if (x > 0) v = Math.min(v, d[i - 1] + 1);
      if (y > 0) {
        v = Math.min(v, d[i - cw] + 1);
        if (x > 0) v = Math.min(v, d[i - cw - 1] + SQ2);
        if (x + 1 < cw) v = Math.min(v, d[i - cw + 1] + SQ2);
      }
      d[i] = v;
    }
  }
  for (let y = ch - 1; y >= 0; y--) {
    for (let x = cw - 1; x >= 0; x--) {
      const i = y * cw + x;
      let v = d[i];
      if (!v) continue;
      if (x + 1 < cw) v = Math.min(v, d[i + 1] + 1);
      if (y + 1 < ch) {
        v = Math.min(v, d[i + cw] + 1);
        if (x + 1 < cw) v = Math.min(v, d[i + cw + 1] + SQ2);
        if (x > 0) v = Math.min(v, d[i + cw - 1] + SQ2);
      }
      d[i] = v;
    }
  }
  const inner = [], all = [], ring = [];
  for (let y = 0; y < ch; y++) {
    for (let x = 0; x < cw; x++) {
      const gx = x + x0, gy = y + y0, k = gy * W + gx, v = d[y * cw + x];
      if (v === 0) {
        all.push(k);
        if (isIn(gx - 2, gy) && isIn(gx + 2, gy) && isIn(gx, gy - 2) && isIn(gx, gy + 2)) inner.push(k);
      } else if (v <= r) ring.push(k);
    }
  }
  return { inside: inner.length >= 50 ? inner : all, ring };
}

function suggestions(present, age) {
  let out = CATEGORIES.filter((c) => (present[c] || 0) < 0.02)
    .map((c) => ({ hex: lchToHex(c === "黃" ? 82 : 52, 70, HUES[c]), name: c, category: c }));
  if (age <= 1) out = out.filter((s) => s.category !== "藍"); // research: newborns respond to red more than blue
  if (age <= 3) out.unshift({ hex: "#111111", name: "黑白對比", pattern: true });
  return out;
}

/** @returns a result in the same shape the real /api/room returns (see api.js), with `labels` in place of `label_map`. */
export function roomMock(srcCanvas, age, points, config) {
  const { W, H, data } = readPixels(srcCanvas);
  const { lab, blur } = labImages(data, W, H);
  const fh = segment(blur, W, H);
  const { seg, n } = mergeWeak(fh.seg, fh.n, blur, W, H);
  const { owner, count } = findObjects(seg, n, blur, W, H);

  // taps claim pixels no object owns yet
  const sources = Array.from({ length: count }, () => ({ source: "region" }));
  for (const [x, y] of points) {
    const px = tapRegion(owner, fh.seg, blur, W, H, x, y);
    if (px.length < 50) continue;
    sources.push({ source: "tap" });
    for (const p of px) owner[p] = sources.length;
  }

  return analyzeLabels(data, lab, W, H, indexLabels(owner, sources, W, H, 50), age, config);
}

// The last polygon owns the overlap. Keep the original label map intact for undo.
export function outlineObject(work, result, vertices, age, config) {
  const { width: W, height: H, labels, objects } = result;
  const mask = document.createElement("canvas");
  mask.width = W;
  mask.height = H;
  const ctx = mask.getContext("2d");
  for (const [x, y] of vertices) ctx.lineTo(x * W, y * H);
  ctx.fill("evenodd");
  const pixels = ctx.getImageData(0, 0, W, H).data;
  const owner = new Uint16Array(labels);
  const sources = [...objects];
  const id = sources.push({ source: "manual" });
  const area = new Uint32Array(id);
  const covered = new Uint32Array(id);
  let size = 0;
  for (let i = 0; i < owner.length; i++) {
    const original = labels[i];
    area[original]++;
    if (pixels[4 * i + 3] < 128) continue;
    covered[original]++;
    owner[i] = id;
    size++;
  }
  if (size < 50) throw new Error("範圍太小，請多圈一些。");

  // Absorb thin remnants of mostly enclosed regions, without picking up
  // distant fragments of the same label or filling in nearby background.
  const merge = area.map((count, i) => Number(i > 0 && covered[i] > 0 && covered[i] >= 0.75 * count));
  if (merge.includes(1)) {
    ctx.closePath();
    ctx.lineJoin = "round";
    const margin = Math.max(3, Math.round(Math.min(W, H) * 0.04));
    ctx.lineWidth = 2 * margin;
    ctx.stroke();
    const band = ctx.getImageData(0, 0, W, H).data;
    for (let i = 0; i < owner.length; i++) {
      if (merge[labels[i]] && band[4 * i + 3] >= 128) owner[i] = id;
    }
  }
  return remeasure(work, result, owner, sources, age, config, 50);
}

// A union changes ownership only. Leave gaps, holes and unselected objects intact.
export function mergeRegions(work, result, selected, age, config) {
  const targets = new Set(result.objects.filter(o => selected.has(o.id)).map(o => o.id));
  if (targets.size < 2) throw new Error("請至少選取兩個分區。");
  const owner = new Uint16Array(result.labels);
  const sources = [...result.objects];
  const merged = sources.push({ source: "merged" });
  for (let i = 0; i < owner.length; i++) {
    if (targets.has(owner[i])) owner[i] = merged;
  }
  return remeasure(work, result, owner, sources, age, config, 1);
}

// After a manual edit, copy only the newly tapped region into unclaimed pixels.
export function addTappedRegion(work, result, { labels, added }, age, config) {
  const owner = new Uint16Array(result.labels);
  const sources = [...result.objects, added];
  let size = 0;
  for (let i = 0; i < owner.length; i++) {
    if (!owner[i] && labels[i] === added.id) {
      owner[i] = sources.length;
      size++;
    }
  }
  if (size < 50) throw new Error("沒能切出這件物品，請改用「圈選物件」。");
  return remeasure(work, result, owner, sources, age, config, 1);
}

function remeasure(work, result, owner, sources, age, config, minArea) {
  const { width: W, height: H } = work;
  const indexed = indexLabels(owner, sources, W, H, minArea);
  if (!result.mock) {
    const objects = indexed.order.map(i => {
      const { source, label, label_en, score } = sources[i - 1];
      return { source, label, label_en, score };
    });
    return { labels: indexed.labels, objects };
  }
  const data = work.getContext("2d").getImageData(0, 0, W, H).data;
  const { lab } = labImages(data, W, H);
  return analyzeLabels(data, lab, W, H, indexed, age, config);
}

// A single named colour needs a majority to describe the whole object.
// Combine clusters with the same name (e.g. sunlit and shaded faces).
function paletteLabel(colors) {
  const shares = new Map();
  for (const { name, ratio } of colors) shares.set(name, (shares.get(name) || 0) + ratio);
  const majority = [...shares].find(([, share]) => share > 0.5);
  if (!majority && shares.size > 1) return "多色物件";
  const name = majority ? majority[0] : colors[0].name;
  return name.endsWith("色") ? `${name}物品` : `${name}色物品`;
}

// Reuse the room measurements without running segmentation again.
function indexLabels(owner, sources, W, H, minArea) {
  const N = W * H;
  // per-object pixel stats, then ids by size (largest first), as room.py does
  const total = sources.length;
  const area = new Float64Array(total + 1), box = Array.from({ length: total + 1 }, () => [W, H, -1, -1]);
  const cx = new Float64Array(total + 1), cy = new Float64Array(total + 1);
  for (let p = 0; p < N; p++) {
    const o = owner[p];
    if (!o) continue;
    const x = p % W, y = (p - x) / W, b = box[o];
    area[o]++; cx[o] += x; cy[o] += y;
    if (x < b[0]) b[0] = x;
    if (y < b[1]) b[1] = y;
    if (x > b[2]) b[2] = x;
    if (y > b[3]) b[3] = y;
  }
  const order = [...Array(total).keys()].map((i) => i + 1).filter((o) => area[o] >= minArea).sort((a, b) => area[b] - area[a]);
  if (order.length > 255) throw new Error("分區已達上限，請先復原。");
  const newId = new Uint8Array(total + 1);
  order.forEach((o, i) => (newId[o] = i + 1));
  const labels = new Uint8Array(N);
  for (let p = 0; p < N; p++) labels[p] = newId[owner[p]];
  return { labels, order, sources, area, box, cx, cy };
}

function analyzeLabels(data, lab, W, H, indexed, age, config) {
  const { labels, order, sources, area, box, cx, cy } = indexed;
  const T = config.thresholds;
  const N = W * H;
  const objects = order.map((o, i) => {
    const id = i + 1, b = box[o];
    const { inside, ring } = bands(labels, id, b, area[o], W, H);
    const res = analyzeRegion(data, W, H, inside, ring, config, age, area[o]);
    const { source, label, label_en, score } = sources[o - 1];
    return {
      id,
      label: label_en ? label : source === "tap" ? "點選的物件" : paletteLabel(res.colors),
      label_en,
      source,
      score: score ?? 1,
      bbox: [b[0] / W, b[1] / H, (b[2] - b[0] + 1) / W, (b[3] - b[1] + 1) / H],
      centroid: [cx[o] / area[o] / W, cy[o] / area[o] / H],
      colors: res.colors, features: res.features, conditions: res.conditions, visibility: res.visibility,
    };
  });

  // room summary (room.py step 5)
  const weights = Object.fromEntries(objects.map((o, i) => [o.id, area[order[i]]]));
  const objArea = objects.reduce((s, o) => s + weights[o.id], 0) || 1;
  const catShare = {}, paletteIn = [];
  for (const o of objects) {
    for (const c of o.colors) {
      const w = (weights[o.id] * c.ratio) / objArea;
      paletteIn.push({ lab: c.lab, w });
      if (c.infant_category) catShare[c.infant_category] = (catShare[c.infant_category] || 0) + w;
    }
  }
  const clusters = [];
  for (const p of paletteIn.sort((a, b) => b.w - a.w)) {
    const near = clusters.find((c) => deltaE2000(c.lab, p.lab) < 10);
    if (near) {
      const w = near.w + p.w;
      near.lab = near.lab.map((v, i) => (v * near.w + p.lab[i] * p.w) / w);
      near.w = w;
    } else clusters.push({ lab: p.lab.slice(), w: p.w });
  }
  const wSum = clusters.reduce((s, c) => s + c.w, 0) || 1;
  const palette = clusters.map((c) => ({ ...c, ratio: c.w / wSum })).filter((c) => c.ratio >= 0.03)
    .sort((a, b) => b.ratio - a.ratio).slice(0, 8)
    .map((c) => ({
      hex: labToHex(...c.lab), name: colorName(c.lab), ratio: c.ratio,
      chroma_level: chromaLevel(chroma(c.lab[1], c.lab[2]), T.low_chroma, T.vivid),
      infant_category: infantCategory(c.lab, T.infant_category_min_chroma),
    }));

  let lowImg = 0, objPx = 0, vividPx = 0;
  for (let p = 0; p < N; p++) {
    const C = chroma(lab[p * 3 + 1], lab[p * 3 + 2]);
    if (C < T.low_chroma) lowImg++;
    if (labels[p]) { objPx++; if (C >= T.vivid) vividPx++; }
  }
  const stageLevel = (sid) => {
    if (!objects.length) return "low";
    const score = objects.reduce((s, o) => s + weights[o.id] * LEVELS.indexOf(o.visibility[sid]), 0) / objArea;
    return score >= 1.5 ? "high" : score >= 0.75 ? "mid" : "low";
  };
  const lowObj = objects.filter((o) => o.conditions.includes("low_chroma")).reduce((s, o) => s + weights[o.id], 0);
  const stage = stageFor(config, age);

  return {
    width: W, height: H, labels, objects,
    room: {
      n_objects: objects.length,
      object_coverage: objects.length ? objArea / N : 0,
      low_chroma_share_image: lowImg / N,
      low_chroma_share_objects: objects.length ? lowObj / objArea : 0,
      vivid_share_objects: objPx ? vividPx / objPx : 0,
      infant_categories: Object.fromEntries(Object.entries(catShare).sort((a, b) => b[1] - a[1])),
      palette,
      visibility: Object.fromEntries(config.stages.map((s) => [s.id, stageLevel(s.id)])),
      level_counts: Object.fromEntries(LEVELS.map((l) => [l, objects.filter((o) => o.visibility[stage.id] === l).length])),
    },
    suggestions: suggestions(catShare, age),
    mock: true,
  };
}
