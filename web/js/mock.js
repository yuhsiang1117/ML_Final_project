// Demo mode: an in-browser stand-in for the server pipeline (PLAN.md §4), used only while
// /api/analyze and /api/babyview are not implemented. It has no segmentation and no white
// balance (it analyses a circle/box the user picks), so its numbers are rough — but it follows
// the same contract and rules the backend must implement:
//   colours → conditions (stages.json "conditions") → per-stage visibility.

import {
  rgbToLab, toLinear, chroma, hue, deltaE76, deltaE2000, relLuminance, contrastRatio,
  labToHex, lchToHex, colorName, colorNameRule, infantCategory, chromaLevel, isBlue, isYellow,
} from "./color.js";

function downscale(src, maxSide) {
  const s = Math.min(1, maxSide / Math.max(src.width, src.height));
  const c = document.createElement("canvas");
  c.width = Math.max(1, Math.round(src.width * s));
  c.height = Math.max(1, Math.round(src.height * s));
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(src, 0, 0, c.width, c.height);
  return c;
}

/** Region tests in pixel space for the selection (circle around a point, or a box). */
function regionTests(sel, W, H) {
  if (sel.type === "box") {
    const { x, y, w, h } = sel;
    const ix0 = (x + w * 0.08) * W, ix1 = (x + w * 0.92) * W, iy0 = (y + h * 0.08) * H, iy1 = (y + h * 0.92) * H;
    const ox0 = (x - w * 0.15) * W, ox1 = (x + w * 1.15) * W, oy0 = (y - h * 0.15) * H, oy1 = (y + h * 1.15) * H;
    return {
      inside: (px, py) => px >= ix0 && px <= ix1 && py >= iy0 && py <= iy1,
      ring: (px, py) => px >= ox0 && px <= ox1 && py >= oy0 && py <= oy1 && !(px >= x * W && px <= (x + w) * W && py >= y * H && py <= (y + h) * H),
    };
  }
  const cx = sel.x * W, cy = sel.y * H, r = sel.r * Math.min(W, H);
  return {
    inside: (px, py) => (px - cx) ** 2 + (py - cy) ** 2 <= r * r,
    ring: (px, py) => {
      const d2 = (px - cx) ** 2 + (py - cy) ** 2;
      return d2 >= (r * 1.15) ** 2 && d2 <= (r * 1.6) ** 2;
    },
  };
}

function kmeans(points, k, iters = 12) {
  if (points.length <= k) return points.map((p) => ({ center: p, n: 1 }));
  const centers = [points[Math.floor(points.length / 2)]]; // deterministic farthest-point init
  while (centers.length < k) {
    let best = null, bestD = -1;
    for (let i = 0; i < points.length; i += 7) {
      const d = Math.min(...centers.map((c) => deltaE76(points[i], c)));
      if (d > bestD) { bestD = d; best = points[i]; }
    }
    centers.push(best);
  }
  const assign = new Array(points.length).fill(0);
  for (let it = 0; it < iters; it++) {
    for (let i = 0; i < points.length; i++) {
      let bi = 0, bd = Infinity;
      for (let j = 0; j < centers.length; j++) {
        const d = deltaE76(points[i], centers[j]);
        if (d < bd) { bd = d; bi = j; }
      }
      assign[i] = bi;
    }
    const sums = centers.map(() => [0, 0, 0, 0]);
    points.forEach((p, i) => { const s = sums[assign[i]]; s[0] += p[0]; s[1] += p[1]; s[2] += p[2]; s[3]++; });
    sums.forEach((s, j) => { if (s[3]) centers[j] = [s[0] / s[3], s[1] / s[3], s[2] / s[3]]; });
  }
  const counts = centers.map(() => 0);
  assign.forEach((a) => counts[a]++);
  return centers.map((c, j) => ({ center: c, n: counts[j] })).filter((c) => c.n > 0);
}

function mergeClusters(clusters, threshold = 10) {
  const list = clusters.slice().sort((a, b) => b.n - a.n);
  const out = [];
  for (const c of list) {
    const near = out.find((o) => deltaE2000(o.center, c.center) < threshold);
    if (near) {
      const n = near.n + c.n;
      near.center = near.center.map((v, i) => (v * near.n + c.center[i] * c.n) / n);
      near.n = n;
    } else out.push({ ...c });
  }
  return out;
}

const hexToRgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));

function suggestColors(colors, age) {
  const colorful = colors.filter((c) => chroma(c.lab[1], c.lab[2]) >= 20);
  let hues;
  if (!colorful.length) {
    hues = [35, 95, 285]; // red, yellow, blue
  } else {
    const h0 = hue(colorful[0].lab[1], colorful[0].lab[2]);
    hues = [h0 + 180, h0 + 120, h0 + 240].map((h) => h % 360)
      .filter((h) => colorful.every((c) => {
        const d = Math.abs(hue(c.lab[1], c.lab[2]) - h);
        return Math.min(d, 360 - d) > 35;
      }));
  }
  if (age <= 1) {
    // research: newborns respond to red more than blue
    hues = hues.filter((h) => !(h >= 200 && h < 290));
    if (!hues.some((h) => h >= 345 || h < 50)) hues.unshift(35);
  }
  const L = (h) => (h > 75 && h < 115 ? 82 : 52);
  const out = hues.map((h) => {
    const hex = lchToHex(L(h), 70, h);
    return { hex, name: colorNameRule(rgbToLab(...hexToRgb(hex))) };
  });
  if (age <= 3) out.unshift({ hex: "#111111", name: "黑白對比", pattern: true });
  return out;
}

/** Interpolate the baby-view parameter table for a given month. */
export function babyParams(table, month) {
  const keys = ["acuity", "a_scale", "b_scale", "chroma_threshold", "contrast"];
  if (month <= table[0].month) return table[0];
  for (let i = 1; i < table.length; i++) {
    const a = table[i - 1], b = table[i];
    if (month <= b.month) {
      const t = (month - a.month) / (b.month - a.month);
      return Object.fromEntries([["month", month], ...keys.map((k) => [k, a[k] + (b[k] - a[k]) * t])]);
    }
  }
  return table[table.length - 1];
}

export const LEVELS = ["low", "mid", "high"];

const areaWhere = (colors, pred) => colors.filter(pred).reduce((s, cl) => s + cl.ratio, 0);

/** Lowest value of each check that counts as [mid, high]; same numbers as stage_visibility in app/pipeline/analysis.py. */
export const COLOR_CUTS = [8, 25];
export const LIGHT_CUTS = [1.8, 3];
const MIN_SHARE = 0.2;

export const levelOf = (value, [mid, high]) => LEVELS[value >= high ? 2 : value >= mid ? 1 : 0];

/** The highest value that at least a fifth of the object's area reaches. */
function reached(colors, valueOf) {
  const values = colors.map(valueOf);
  return Math.max(0, ...values.filter((v) => areaWhere(colors, (cl) => valueOf(cl) >= v) >= MIN_SHARE));
}

/**
 * The two checks behind the visibility level, as measured (`raw`) and after the stage's limits (`value`).
 * Research: infants need saturated colour over a large enough area, so the colour check scales a* and b*
 * and subtracts a chroma threshold; luminance contrast can also carry the object.
 */
export function visibilityChecks(stage, colors, cr, table) {
  const p = babyParams(table, stage.min);
  return {
    color: {
      raw: reached(colors, ({ lab: [, a, b] }) => Math.hypot(a, b)),
      value: reached(colors, ({ lab: [, a, b] }) => Math.hypot(a * p.a_scale, b * p.b_scale) - p.chroma_threshold),
    },
    light: { raw: cr, value: 1 + (cr - 1) * p.contrast },
  };
}

/** How noticeable the object is for a stage: the better of the two checks. */
function visibilityFor(stage, colors, cr, table) {
  const { color, light } = visibilityChecks(stage, colors, cr, table);
  const levels = [levelOf(color.value, COLOR_CUTS), levelOf(light.value, LIGHT_CUTS)];
  return LEVELS[Math.max(...levels.map((l) => LEVELS.indexOf(l)))];
}

/** @returns a result in the same shape the real /api/analyze returns (see api.js). */
export function analyzeMock(srcCanvas, selection, age, config) {
  const c = downscale(srcCanvas, 320);
  const W = c.width, H = c.height;
  const data = c.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, W, H).data;
  const { inside, ring } = regionTests(selection, W, H);
  const ins = [], rng = [];
  for (let py = 0; py < H; py++) {
    for (let px = 0; px < W; px++) {
      if (inside(px, py)) ins.push(py * W + px);
      else if (ring(px, py)) rng.push(py * W + px);
    }
  }
  return { ...analyzeRegion(data, W, H, ins, rng, config, age), mask: selection, mock: true };
}

/**
 * Colour analysis of one region (the shared core of the single-object and room demos).
 * data: RGBA pixels of a W×H image; inside / ring: pixel indices of the object and of the
 * band around it that serves as its local background.
 */
export function analyzeRegion(data, W, H, inside, ring, config, age, maskArea = inside.length) {
  const T = config.thresholds;
  const labs = [], chromas = [];
  const inLin = [0, 0, 0, 0], ringLin = [0, 0, 0, 0], ringLab = [0, 0, 0];
  for (const k of inside) {
    const i = k * 4, r = data[i], g = data[i + 1], b = data[i + 2];
    const lab = rgbToLab(r, g, b);
    labs.push(lab);
    chromas.push(chroma(lab[1], lab[2]));
    inLin[0] += toLinear(r); inLin[1] += toLinear(g); inLin[2] += toLinear(b); inLin[3]++;
  }
  for (const k of ring) {
    const i = k * 4, r = data[i], g = data[i + 1], b = data[i + 2];
    const lab = rgbToLab(r, g, b);
    ringLab[0] += lab[0]; ringLab[1] += lab[1]; ringLab[2] += lab[2];
    ringLin[0] += toLinear(r); ringLin[1] += toLinear(g); ringLin[2] += toLinear(b); ringLin[3]++;
  }
  if (labs.length < 20) throw new Error("選取範圍太小，請點在物件上或放大取色範圍。");

  // dominant colours
  const step = Math.max(1, Math.floor(labs.length / 2500));
  const clusters = mergeClusters(kmeans(labs.filter((_, i) => i % step === 0), 6));
  const total = clusters.reduce((s, cl) => s + cl.n, 0);
  const colors = clusters
    .map((cl) => ({ lab: cl.center, ratio: cl.n / total }))
    .filter((cl) => cl.ratio >= 0.05)
    .sort((a, b) => b.ratio - a.ratio)
    .map((cl) => {
      const C = chroma(cl.lab[1], cl.lab[2]);
      return {
        lab: cl.lab, ratio: cl.ratio, hex: labToHex(...cl.lab), name: colorName(cl.lab),
        chroma_level: chromaLevel(C, T.low_chroma, T.vivid),
        infant_category: infantCategory(cl.lab, T.infant_category_min_chroma),
      };
    });
  const Cof = (cl) => chroma(cl.lab[1], cl.lab[2]);
  const sorted = chromas.slice().sort((a, b) => a - b);
  const chromaMain = sorted[Math.floor(sorted.length * 0.8)]; // chroma reached by the most saturated 20% of the object

  // object vs background
  const lumIn = relLuminance(inLin[0] / inLin[3], inLin[1] / inLin[3], inLin[2] / inLin[3]);
  const hasRing = ringLin[3] > 0;
  const lumRing = hasRing ? relLuminance(ringLin[0] / ringLin[3], ringLin[1] / ringLin[3], ringLin[2] / ringLin[3]) : lumIn;
  const cr = contrastRatio(lumIn, lumRing);
  const bgLab = hasRing ? ringLab.map((v) => v / ringLin[3]) : colors[0].lab;
  const bgDE = deltaE2000(colors[0].lab, bgLab);

  // conditions (stages.json "conditions")
  const vividArea = areaWhere(colors, (cl) => Cof(cl) >= T.vivid);
  // Room masks use an eroded interior for colour sampling only.
  const areaRatio = maskArea / (W * H);
  const chromatic = colors.filter((cl) => Cof(cl) >= T.infant_category_min_chroma);
  const conditions = [];
  if (chromaMain < T.low_chroma) conditions.push("low_chroma");
  if (vividArea >= 0.2) conditions.push("vivid");
  if (vividArea >= 0.5 && areaRatio >= 0.1) conditions.push("vivid_large");
  if (chromatic.some((cl) => isBlue(cl.lab))) conditions.push("blue");
  if (chromatic.some((cl) => isBlue(cl.lab) || isYellow(cl.lab))) conditions.push("blue_yellow");
  if (hasRing && chromaMain < T.low_chroma && chroma(bgLab[1], bgLab[2]) < T.low_chroma && bgDE < T.close_delta_e) conditions.push("close_low_chroma");
  if (hasRing && bgDE < T.close_delta_e && cr < T.low_luminance_contrast) conditions.push("low_bg_contrast");

  const visibility = Object.fromEntries(
    config.stages.map((s) => [s.id, visibilityFor(s, colors, cr, config.babyview)]));

  return {
    conditions,
    visibility,
    colors,
    features: {
      chroma_main: chromaMain,
      chroma_mean: chromas.reduce((s, v) => s + v, 0) / chromas.length,
      chroma_p90: sorted[Math.floor(sorted.length * 0.9)],
      high_chroma_ratio: chromas.filter((v) => v > 30).length / chromas.length,
      n_colors: colors.length,
      object_bg_delta_e: bgDE,
      contrast_ratio: cr,
      area_ratio: areaRatio,
    },
    suggestions: suggestColors(colors, age),
  };
}

/* ───────────── baby view ───────────── */

const LIN = new Float32Array(256).map((_, i) => toLinear(i));
const EPS = 216 / 24389, KAPPA = 24389 / 27;
const Xn = 0.95047, Zn = 1.08883;
const f = (t) => (t > EPS ? Math.cbrt(t) : (KAPPA * t + 16) / 116);
const finv = (t) => { const t3 = t * t * t; return t3 > EPS ? t3 : (116 * t - 16) / KAPPA; };
const GAM = new Uint8ClampedArray(4097).map((_, i) => 255 * (i <= 12 ? 12.92 * (i / 4096) : 1.055 * (i / 4096) ** (1 / 2.4) - 0.055));
const gam = (c) => GAM[c <= 0 ? 0 : c >= 1 ? 4096 : (c * 4096 + 0.5) | 0];

/**
 * Baby-view simulation following the research summary (stages.json "babyview"):
 *  1. low-pass to the age's visual acuity (decimal acuity × 30 ≈ cycles/degree; photo ≈ 60° wide)
 *  2. scale red–green (a*) and blue–yellow (b*) separately — blue–yellow matures later (4–8 weeks)
 *  3. subtract a chroma threshold so desaturated colours fade to grey first, vivid ones survive
 *  4. reduce luminance contrast
 */
export function babyViewMock(srcCanvas, month, table, out, degrees = 60) {
  const p = babyParams(table, month);
  const src = downscale(srcCanvas, 720);
  const W = src.width, H = src.height;
  const cpd = p.acuity * 30, ppd = W / degrees;
  const scale = Math.min(1, Math.max(0.015, (2 * cpd) / ppd));

  out.width = W; out.height = H;
  const ctx = out.getContext("2d");
  let small = src;
  ctx.imageSmoothingQuality = "high";
  if (scale < 1) {
    let cur = src, cw = W, ch = H;
    const tw = Math.max(4, Math.round(W * scale)), th = Math.max(3, Math.round(H * scale));
    while (cw / 2 > tw) {
      cw = Math.round(cw / 2); ch = Math.round(ch / 2);
      const t = document.createElement("canvas"); t.width = cw; t.height = ch;
      const tc = t.getContext("2d"); tc.imageSmoothingQuality = "high"; tc.drawImage(cur, 0, 0, cw, ch);
      cur = t;
    }
    small = document.createElement("canvas"); small.width = tw; small.height = th;
    const sc = small.getContext("2d", { willReadFrequently: true }); sc.imageSmoothingQuality = "high"; sc.drawImage(cur, 0, 0, tw, th);
  }

  const work = small.getContext("2d");
  const img = work.getImageData(0, 0, small.width, small.height);
  const d = img.data;
  const { a_scale: as, b_scale: bs, chroma_threshold: ct, contrast: k } = p;
  for (let i = 0; i < d.length; i += 4) {
    const R = LIN[d[i]], G = LIN[d[i + 1]], B = LIN[d[i + 2]];
    const fx = f((0.4124564 * R + 0.3575761 * G + 0.1804375 * B) / Xn);
    const fy = f(0.2126729 * R + 0.7151522 * G + 0.0721750 * B);
    const fz = f((0.0193339 * R + 0.1191920 * G + 0.9503041 * B) / Zn);
    let L = 116 * fy - 16, a = 500 * (fx - fy) * as, b = 200 * (fy - fz) * bs;
    const C = Math.hypot(a, b);
    const s = C > 0 ? Math.max(0, C - ct) / C : 0;
    a *= s; b *= s;
    L = 50 + k * (L - 50);
    const ny = (L + 16) / 116, X = Xn * finv(ny + a / 500), Y = finv(ny), Z = Zn * finv(ny - b / 200);
    d[i] = gam(3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z);
    d[i + 1] = gam(-0.9692660 * X + 1.8760108 * Y + 0.0415560 * Z);
    d[i + 2] = gam(0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z);
  }
  work.putImageData(img, 0, 0);
  ctx.drawImage(small, 0, 0, W, H);
  return out;
}
