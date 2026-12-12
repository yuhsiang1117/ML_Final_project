// 專案說明 › 色名分類器的訓練流程: five figures that walk through eval_colorname.py.
//   groups   – 85 photos collapse into the 50 duplicate groups (17 singles, 31 pairs, 2 triples)
//   features – the 43-dim LCh histogram, computed here from the two sample photos
//   models   – rule / logistic regression / kNN on toy points (labelled 示意); the LR line is
//              really trained by gradient descent and kNN really votes
//   cv       – GroupKFold(5): the greedy fold assignment, then five rounds of train / test
// Everything is drawn in its final state first; with motion allowed each figure plays when it
// scrolls into view.

import { $, $$, loadImage } from "./ui.js";
import { rgbToLab } from "./color.js";

const SVG = "http://www.w3.org/2000/svg";
const motion = () => document.documentElement.classList.contains("motion");
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// deterministic PRNG so the figures look the same on every visit
function rng(seed) {
  let s = seed >>> 0;
  return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 2 ** 32);
}
function shuffle(arr, rand) {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
  return arr;
}

/* ───────────── the 50 duplicate groups (docs/app-design-analysis.md §3.2) ─────────────
   68 of the 85 photos fall in 33 groups and give 37 within-group pairs, which pins the sizes
   down to 2 triples + 31 pairs; the other 17 photos are single. */
const GROUPS = [
  ...Array.from({ length: 2 }, () => 3),
  ...Array.from({ length: 31 }, () => 2),
  ...Array.from({ length: 17 }, () => 1),
].map((size, g) => ({ g, size, colour: size > 1 ? `lch(74% 40 ${(g * 137.508 + 20) % 360})` : null }));

// sklearn GroupKFold: largest groups first, each into the fold with the fewest photos so far
function groupKFold(k = 5) {
  const load = Array(k).fill(0);
  const folds = Array.from({ length: k }, () => []);
  for (const grp of [...GROUPS].sort((a, b) => b.size - a.size)) {
    const f = load.indexOf(Math.min(...load));
    load[f] += grp.size;
    folds[f].push(grp);
  }
  return { folds, load };
}

const tile = (grp, s, extra = {}) => {
  const i = document.createElement("i");
  if (grp.colour) i.style.setProperty("--c", grp.colour);
  else i.className = "is-single";
  i.style.setProperty("--g", grp.g);
  i.style.setProperty("--s", s);
  for (const [k, v] of Object.entries(extra)) i.style.setProperty(k, v);
  return i;
};

/* ───────────── 01 groups ───────────── */

function buildGroups(box) {
  const rand = rng(7);
  const photos = GROUPS.flatMap((grp) => Array.from({ length: grp.size }, (_, s) => ({ grp, s })));
  const spots = shuffle([...photos.keys()], rand); // where each photo sits before merging (17 × 5)
  const slots = shuffle([...GROUPS.keys()], rand); // where each group lands after merging (10 × 5)
  photos.forEach((p, idx) => {
    const a = spots[idx], b = slots[p.grp.g];
    box.append(tile(p.grp, p.s, { "--ax": a % 17, "--ay": Math.floor(a / 17), "--bx": b % 10, "--by": Math.floor(b / 10) }));
  });
  return { play: async () => { await sleep(700); box.classList.add("is-merged"); } };
}

/* ───────────── 03 features (eval_colorname.py: lch_histogram) ───────────── */

const HUE_BINS = 12, ACHROMATIC_C = 8, HIGH_C = 25, L_EDGES = [30, 60, 85];

function lchHistogram(data) {
  const n = data.length / 4;
  const lo = Array(HUE_BINS).fill(0), hi = Array(HUE_BINS).fill(0), light = [0, 0, 0, 0];
  const sumL = Array(HUE_BINS).fill(0), cnt = Array(HUE_BINS).fill(0);
  const Cs = new Float64Array(n);
  let sumC = 0, sumAllL = 0;
  for (let p = 0, i = 0; i < n; i++, p += 4) {
    const [L, a, b] = rgbToLab(data[p], data[p + 1], data[p + 2]);
    const C = Math.hypot(a, b);
    Cs[i] = C; sumC += C; sumAllL += L;
    if (C >= ACHROMATIC_C) {
      const h = ((Math.atan2(b, a) * 180) / Math.PI + 360) % 360;
      const bin = Math.min(HUE_BINS - 1, Math.floor(h / (360 / HUE_BINS)));
      (C >= HIGH_C ? hi : lo)[bin]++;
      sumL[bin] += L; cnt[bin]++;
    } else {
      light[L < L_EDGES[0] ? 0 : L < L_EDGES[1] ? 1 : L < L_EDGES[2] ? 2 : 3]++;
    }
  }
  Cs.sort();
  const pos = 0.9 * (n - 1), f = Math.floor(pos); // numpy's default (linear) percentile
  const p90 = Cs[f] + (Cs[Math.min(n - 1, f + 1)] - Cs[f]) * (pos - f);
  return {
    lo: lo.map((v) => v / n),
    hi: hi.map((v) => v / n),
    light: light.map((v) => v / n),
    hueL: sumL.map((v, j) => (cnt[j] ? v / cnt[j] / 100 : 0)),
    overall: [sumC / n / 100, p90 / 100, sumAllL / n / 100],
  };
}

async function featuresOf(src) {
  const img = await loadImage(src);
  const k = 400 / Math.max(img.naturalWidth, img.naturalHeight); // PIL thumbnail((400, 400))
  const w = Math.round(img.naturalWidth * k), h = Math.round(img.naturalHeight * k);
  const cv = document.createElement("canvas");
  cv.width = w; cv.height = h;
  const ctx = cv.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, 0, 0, w, h);
  const x0 = Math.floor(w / 4), y0 = Math.floor(h / 4); // centre 50%, as a[h//4:3h//4, w//4:3w//4]
  const { data } = ctx.getImageData(x0, y0, Math.floor((3 * w) / 4) - x0, Math.floor((3 * h) / 4) - y0);
  return lchHistogram(data);
}

const bar = (cls, colour) => {
  const s = document.createElement("span");
  s.className = cls;
  if (colour) s.style.setProperty("--c", colour);
  s.append(document.createElement("i"));
  return s;
};

function buildFeatures(box, read) {
  const hueMid = (j) => j * 30 + 15;
  box.innerHTML = `
    <div class="feat-top">
      <div class="feat-photo" aria-hidden="true"><img alt="" width="400" height="300"><span class="feat-crop"></span></div>
      <div class="feat-side"><b class="feat-dim" aria-hidden="true">43<small>維</small></b></div>
    </div>
    <div class="feat-main" aria-hidden="true">
      <div class="feat-grid">
        <span class="feat-h">色相</span>${Array.from({ length: 12 }, (_, j) =>
          `<span class="feat-hue" style="--c: lch(66% 46 ${hueMid(j)})">${j % 3 === 0 ? `<small>${j * 30}°</small>` : ""}</span>`).join("")}
        <span class="feat-h">低彩度</span><span class="feat-h">高彩度</span><span class="feat-h">平均明度</span>
      </div>
      <div class="feat-rest">
        <div class="feat-sub"><span class="feat-h">無彩色明度</span><div class="feat-row" data-row="light"></div></div>
        <div class="feat-sub"><span class="feat-h">整體</span><div class="feat-row" data-row="overall"></div></div>
      </div>
    </div>`;
  const grid = $(".feat-grid", box);
  const heads = $$(".feat-h", grid).slice(1);
  const rows = { lo: [], hi: [], hueL: [] };
  // place the three 12-bar rows after their row labels
  heads.forEach((head, r) => {
    const key = ["lo", "hi", "hueL"][r];
    let after = head;
    for (let j = 0; j < 12; j++) {
      const colour = key === "lo" ? `lch(72% 22 ${hueMid(j)})` : key === "hi" ? `lch(62% 62 ${hueMid(j)})` : null;
      const b = bar(`fb fb-${key}`, colour);
      after.after(b);
      after = b;
      rows[key].push(b);
    }
  });
  rows.light = [15, 45, 72, 93].map((L) => bar("fb fb-light", `lch(${L}% 0 0)`));
  rows.overall = ["平均彩度", "P90 彩度", "平均明度"].map((t) => {
    const b = bar("fb fb-all");
    b.title = t;
    return b;
  });
  $("[data-row=light]", box).append(...rows.light);
  $("[data-row=overall]", box).append(...rows.overall);

  $(".feat-side", box).append(read); // the live readout sits beside the photo
  const img = $(".feat-photo img", box);
  const cache = new Map();
  let token = 0;
  const name = (src) => (src.includes("beige") ? "米色範例" : "鮮豔範例");
  const pct = (v) => `${Math.round(v * 100)}%`;

  async function show(src) {
    const my = ++token;
    if (!cache.has(src)) cache.set(src, featuresOf(src));
    let f;
    try { f = await cache.get(src); } catch { return; }
    if (my !== token) return;
    img.src = src;
    const set = (list, values, scale) =>
      list.forEach((b, j) => {
        b.style.setProperty("--v", scale(values[j]).toFixed(3));
        b.dataset.value = values[j].toFixed(3);
      });
    const root = Math.sqrt; // pixel shares are skewed; √ keeps the small bins visible
    set(rows.lo, f.lo, root);
    set(rows.hi, f.hi, root);
    set(rows.hueL, f.hueL, (v) => v);
    set(rows.light, f.light, root);
    set(rows.overall, f.overall, (v) => Math.min(1, v));
    const lo = f.lo.reduce((a, b) => a + b, 0), hi = f.hi.reduce((a, b) => a + b, 0);
    const both = f.lo.map((v, j) => v + f.hi[j]);
    const top = both.indexOf(Math.max(...both));
    read.textContent = `${name(src)}：低彩度像素占 ${pct(lo)}、高彩度 ${pct(hi)}、無彩色 ${pct(1 - lo - hi)}，彩色像素最多落在色相 ${top * 30}–${top * 30 + 30}°。長條高度取像素比例的平方根。`;
  }
  return { show };
}

/* ───────────── 04 models: toy feature space (示意) ───────────── */

const W = 360, H = 240;
const CLASSES = [
  { key: "blue", name: "藍", colour: "#4C93EA", at: [92, 74] },
  { key: "yellow", name: "黃", colour: "#F4C20D", at: [268, 70] },
  { key: "beige", name: "米白", colour: "#E9DFCF", at: [190, 176] },
];

const LABEL_AT = [[60, 160], [196, 32], [300, 200]]; // inside each rule region, clear of the dots

function toyPoints() {
  const rand = rng(11);
  const gauss = () => (rand() + rand() + rand() - 1.5) * 1.15;
  return CLASSES.flatMap((c, ci) =>
    Array.from({ length: 12 }, () => ({ x: c.at[0] + gauss() * 46, y: c.at[1] + gauss() * 36, ci })));
}

const el = (tag, attrs = {}, parent) => {
  const n = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (parent) parent.append(n);
  return n;
};

// keep the part of the view box where w·(x, y) + b ≥ 0
function halfPlane(w, b) {
  let poly = [[0, 0], [W, 0], [W, H], [0, H]];
  const val = ([x, y]) => w[0] * x + w[1] * y + b;
  const out = [];
  poly.forEach((p, i) => {
    const q = poly[(i + 1) % poly.length], vp = val(p), vq = val(q);
    if (vp >= 0) out.push(p);
    if (vp * vq < 0) {
      const t = vp / (vp - vq);
      out.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]);
    }
  });
  poly = out;
  return poly.map((p) => p.map((v) => v.toFixed(1)).join(",")).join(" ");
}
function lineEnds(w, b) {
  const pts = [];
  if (Math.abs(w[1]) > 1e-9) for (const x of [0, W]) pts.push([x, -(w[0] * x + b) / w[1]]);
  if (Math.abs(w[0]) > 1e-9) for (const y of [0, H]) pts.push([-(w[1] * y + b) / w[0], y]);
  const inside = pts.filter(([x, y]) => x >= -0.5 && x <= W + 0.5 && y >= -0.5 && y <= H + 0.5);
  return inside.length >= 2 ? inside.slice(0, 2) : [[0, 0], [0, 0]];
}

// one-vs-rest logistic regression with class_weight="balanced", plain batch gradient descent
function trainLR(points, ci, steps = 90, lr = 0.8) {
  const xs = points.map((p) => [(p.x - W / 2) / (W / 2), (p.y - H / 2) / (H / 2)]);
  const ys = points.map((p) => (p.ci === ci ? 1 : 0));
  const npos = ys.reduce((a, b) => a + b, 0), n = ys.length;
  const cw = [n / (2 * (n - npos)), n / (2 * npos)];
  let w = [0.6, -0.9], b = 0.4; // a deliberately wrong start, so the line visibly moves
  const path = [];
  for (let t = 0; t <= steps; t++) {
    // back to view-box units: w·((x - W/2)/(W/2), (y - H/2)/(H/2)) + b
    path.push({ w: [w[0] / (W / 2), w[1] / (H / 2)], b: b - w[0] - w[1] });
    let g0 = 0, g1 = 0, gb = 0;
    xs.forEach(([x, y], i) => {
      const p = 1 / (1 + Math.exp(-(w[0] * x + w[1] * y + b)));
      const e = (p - ys[i]) * cw[ys[i]];
      g0 += e * x; g1 += e * y; gb += e;
    });
    w = [w[0] - (lr * g0) / n - lr * 0.02 * w[0], w[1] - (lr * g1) / n - lr * 0.02 * w[1]];
    b -= (lr * gb) / n;
  }
  return path;
}

function buildModels(box, read) {
  const pts = toyPoints();
  const svg = el("svg", { viewBox: `0 0 ${W} ${H}`, class: "space-svg" });
  const layer = el("g", {}, svg);
  const dots = el("g", { class: "space-dots" }, svg);
  pts.forEach((p) => {
    p.node = el("circle", { cx: p.x.toFixed(1), cy: p.y.toFixed(1), r: 5.2, fill: CLASSES[p.ci].colour }, dots);
  });
  const status = el("text", { x: 10, y: H - 10, class: "space-status" }, svg);
  box.append(svg);

  let run = 0;
  const clear = () => { layer.replaceChildren(); status.textContent = ""; pts.forEach((p) => p.node.classList.remove("is-miss", "is-near")); };

  // rule: hand-set colour regions around a fixed centre, not fitted to these points
  function rule(animate) {
    const c = [186, 118];
    const cuts = [-132, -12, 140]; // degrees, chosen by hand
    const R = 600;
    const owner = [1, 2, 0]; // region i (between cuts[i] and cuts[i+1]) is named CLASSES[owner[i]]
    const regions = cuts.map((a0, i) => {
      const a1 = cuts[(i + 1) % 3] + (i === 2 ? 360 : 0);
      const ptsAt = [c];
      for (let a = a0; a <= a1; a += 6) ptsAt.push([c[0] + R * Math.cos((a * Math.PI) / 180), c[1] + R * Math.sin((a * Math.PI) / 180)]);
      const poly = el("polygon", { points: ptsAt.map((p) => p.map((v) => v.toFixed(1)).join(",")).join(" "), class: "space-region", fill: CLASSES[owner[i]].colour }, layer);
      if (animate) poly.style.animationDelay = `${i * 0.25}s`;
      const [lx, ly] = LABEL_AT[owner[i]];
      const label = el("text", { x: lx, y: ly, class: "space-label", "text-anchor": "middle" }, layer);
      label.textContent = `${CLASSES[owner[i]].name}區`;
      return { a0, a1, ci: owner[i] };
    });
    cuts.forEach((a) => {
      const r = (a * Math.PI) / 180;
      el("line", { x1: c[0], y1: c[1], x2: (c[0] + R * Math.cos(r)).toFixed(1), y2: (c[1] + R * Math.sin(r)).toFixed(1), class: "space-cut" }, layer);
    });
    let miss = 0;
    pts.forEach((p) => {
      let a = (Math.atan2(p.y - c[1], p.x - c[0]) * 180) / Math.PI;
      const reg = regions.find((g) => (a >= g.a0 && a < g.a1) || (a + 360 >= g.a0 && a + 360 < g.a1));
      if (reg && reg.ci !== p.ci) { p.node.classList.add("is-miss"); miss++; }
    });
    status.textContent = `${miss} 個點落在錯的區`;
    read.textContent = "規則：色區的界線是人工訂的，不會從資料學，圈起來的點被分錯。";
  }

  // logistic regression: one line per colour, trained step by step
  async function lr(animate, my) {
    read.textContent = "Logistic regression：每個顏色各訓練一條界線，這裡畫出「藍／不是藍」和「黃／不是黃」兩條，線會隨訓練步數移到分得開的位置。";
    for (const ci of [0, 1]) {
      const path = trainLR(pts, ci);
      const g = el("g", { class: "space-lr" }, layer);
      const shade = el("polygon", { class: "space-region is-lr", fill: CLASSES[ci].colour }, g);
      const line = el("line", { class: "space-line", stroke: CLASSES[ci].colour }, g);
      const draw = ({ w, b }) => {
        shade.setAttribute("points", halfPlane(w, b));
        const [[x1, y1], [x2, y2]] = lineEnds(w, b);
        Object.entries({ x1, y1, x2, y2 }).forEach(([k, v]) => line.setAttribute(k, v.toFixed(1)));
      };
      if (!animate) { draw(path.at(-1)); continue; }
      for (let t = 0; t < path.length; t += 2) {
        if (my !== run) return;
        draw(path[t]);
        status.textContent = `${CLASSES[ci].name}：第 ${t} 步`;
        await sleep(t < 20 ? 45 : 22);
      }
      draw(path.at(-1));
    }
    status.textContent = "訓練完成";
  }

  // kNN: k = 5, distance-weighted vote
  async function knn(animate, my) {
    read.textContent = "kNN：新照片找特徵最接近的 5 張投票，距離越近票越重。";
    const queries = [[146, 104], [236, 128]];
    for (const [qx, qy] of queries) {
      const near = pts.map((p) => ({ p, d: Math.hypot(p.x - qx, p.y - qy) })).sort((a, b) => a.d - b.d).slice(0, 5);
      const votes = [0, 0, 0];
      near.forEach(({ p, d }) => (votes[p.ci] += 1 / Math.max(d, 1)));
      const win = votes.indexOf(Math.max(...votes));
      const g = el("g", { class: "space-knn" }, layer);
      near.forEach(({ p, d }, i) => {
        const ln = el("line", { x1: qx, y1: qy, x2: p.x.toFixed(1), y2: p.y.toFixed(1), class: "space-edge", pathLength: 1, "stroke-width": (1 + 40 / Math.max(d, 8)).toFixed(2) }, g);
        if (animate) ln.style.animationDelay = `${i * 0.12}s`;
        p.node.classList.add("is-near");
      });
      const q = el("circle", { cx: qx, cy: qy, r: 8, class: "space-query" }, g);
      if (animate) {
        await sleep(900);
        if (my !== run) return;
      }
      q.style.fill = CLASSES[win].colour; // a CSS fill would beat the attribute
      q.classList.add("is-done");
      status.textContent = `5 個鄰居投票：${CLASSES[win].name}`;
      if (animate) await sleep(900);
      if (my !== run) return;
    }
  }

  const modes = { rule, lr, knn };
  return {
    show(mode, animate = motion()) {
      const my = ++run;
      clear();
      box.dataset.mode = mode;
      modes[mode](animate, my);
    },
  };
}

/* ───────────── 05 GroupKFold(5) ───────────── */

function buildCV(box, button) {
  const { folds, load } = groupKFold(5);
  const head = folds.map((f, i) => {
    const col = document.createElement("div");
    col.className = "cv-fold";
    col.style.setProperty("--f", i);
    col.innerHTML = `<span class="cv-name"><b>第 ${i + 1} 折</b><small>${load[i]} 張</small></span>`;
    const stacks = document.createElement("div");
    stacks.className = "cv-stacks";
    for (const grp of f) {
      const st = document.createElement("span");
      st.className = "cv-stack";
      for (let s = 0; s < grp.size; s++) st.append(tile(grp, s));
      stacks.append(st);
    }
    col.append(stacks);
    return col;
  });
  const rounds = folds.map((_, r) => {
    const row = document.createElement("div");
    row.className = "cv-round";
    row.style.setProperty("--r", r);
    row.innerHTML = `<span class="cv-rn">第 ${r + 1} 輪</span>` +
      folds.map((__, f) => `<span class="cv-cell ${f === r ? "is-test" : "is-train"}"><i></i><small>${f === r ? "測試" : "訓練"}</small></span>`).join("");
    return row;
  });
  const merge = document.createElement("div");
  merge.className = "cv-merge";
  merge.innerHTML = `<span class="cv-rn">合併</span><span class="cv-merge-bar"><i></i><small>5 輪的預測拼回 85 張，每張剛好一次</small></span>`;
  const grid = document.createElement("div");
  grid.className = "cv-grid";
  grid.append(Object.assign(document.createElement("span"), { className: "cv-corner" }), ...head, ...rounds);
  box.append(grid, merge);

  // final state: every round done
  const finish = () => {
    box.dataset.round = "done";
    rounds.forEach((r) => r.classList.add("is-done"));
  };
  finish();

  let step = 0, paused = false, playing = false, timer = 0;
  const label = (t) => { button.textContent = t; };
  const tick = () => {
    if (paused) return;
    if (step < 5) {
      box.dataset.round = String(step);
      rounds[step].classList.add("is-running");
      head.forEach((h, f) => h.classList.toggle("is-test", f === step));
      timer = setTimeout(() => {
        rounds[step].classList.remove("is-running");
        rounds[step].classList.add("is-done");
        step++;
        tick();
      }, 1900);
    } else {
      head.forEach((h) => h.classList.remove("is-test"));
      box.dataset.round = "merge";
      timer = setTimeout(() => { box.dataset.round = "done"; playing = false; label("重播"); }, 1600);
    }
  };
  const play = () => {
    clearTimeout(timer);
    step = 0; paused = false; playing = true;
    rounds.forEach((r) => r.classList.remove("is-done", "is-running"));
    box.dataset.round = "ready";
    label("暫停");
    timer = setTimeout(tick, 350);
  };
  button.addEventListener("click", () => {
    if (!playing) return play();
    paused = !paused;
    label(paused ? "繼續" : "暫停");
    box.classList.toggle("is-paused", paused);
    if (!paused) {
      // resume the current round from its start
      rounds[step]?.classList.remove("is-running");
      tick();
    } else clearTimeout(timer);
  });
  const reset = () => { box.dataset.round = "ready"; rounds.forEach((r) => r.classList.remove("is-done", "is-running")); };
  return { play, finish, reset };
}

/* ───────────── wiring ───────────── */

export function initTrain() {
  const root = $(".train");
  if (!root) return;
  const steps = $$(".tstep", root);
  const plays = new Map();

  const groupsBox = $("[data-fig=groups]", root);
  if (groupsBox) plays.set(groupsBox.closest(".tstep"), buildGroups(groupsBox).play);

  const featBox = $("[data-fig=features]", root);
  if (featBox) {
    const feat = buildFeatures(featBox, $(".feat-read", root));
    const current = () => $("input[name=featSample]:checked", root).value;
    $$("input[name=featSample]", root).forEach((r) => r.addEventListener("change", () => feat.show(current())));
    // compute when the figure gets near the screen, not on page load
    const near = new IntersectionObserver((es) => {
      if (es.some((e) => e.isIntersecting)) { near.disconnect(); feat.show(current()); }
    }, { rootMargin: "400px 0px" });
    near.observe(featBox);
  }

  const modelBox = $("[data-fig=models]", root);
  if (modelBox) {
    const models = buildModels(modelBox, $(".space-read", root));
    const current = () => $("input[name=trainModel]:checked", root).value;
    $$("input[name=trainModel]", root).forEach((r) => r.addEventListener("change", () => models.show(current())));
    models.show(current(), false);
    plays.set(modelBox.closest(".tstep"), () => models.show(current(), true));
  }

  const cvBox = $("[data-fig=cv]", root);
  const cvBtn = $(".cv-play", root);
  if (cvBox && cvBtn) {
    const cv = buildCV(cvBox, cvBtn);
    if (motion()) {
      cvBtn.hidden = false;
      cvBtn.textContent = "播放";
      cv.reset();
      plays.set(cvBox.closest(".tstep"), cv.play);
    }
  }

  if (!motion()) return;
  root.dataset.armed = "";
  const io = new IntersectionObserver((entries) => {
    for (const e of entries) {
      if (!e.isIntersecting) continue;
      io.unobserve(e.target);
      e.target.classList.add("is-live");
      plays.get(e.target)?.();
    }
  }, { threshold: 0.3 });
  steps.forEach((s) => io.observe(s));
}
