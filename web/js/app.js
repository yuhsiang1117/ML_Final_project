import "./i18n.js";
import * as api from "./api.js";
import { createBabyFrames, createBabyView } from "./babyview.js";
import { initRoom } from "./room.js";
import { initRecords } from "./records-ui.js";
import { initAsk } from "./ask.js";
import { initHero, setScale } from "./hero.js";
import { initAbout } from "./about.js";
import { renderWhy } from "./explain.js";
import { createOverlay, initFolds, loadAnime, reducedMotion, revealResult } from "./motion.js";
import {
  $, $$, MAX_AGE, VIS, MARK, cssPx, el, formatAge, stageFor as stageForCfg, toast, storage, wait, loadImage, loadLabels, findOutline, toCanvas, findingItem,
  renderStageStrip, renderColorList, renderSuggestionList, fillList, setLoadingSteps, runLoadingSteps,
} from "./ui.js";

const MAX_PICKS = 8;
const DOT = 12;
const AGE_KEY = "bbb.ageMonths";
const MAX_SIDE = 1280;

const state = {
  config: null,
  age: 6,
  image: null, // canvas holding the (downscaled) photo
  boxes: [],
  shapes: null, // label map of the boxes: { data, W, H, outline }
  selection: null,
  size: 0.2,
  mock: false,
  result: null,
  roomResult: null,
};

const stageFor = (age) => stageForCfg(state.config, age);
let objBaby;
let objCrop;
let heroFrames;
let tweenRun = 0;
let recordsApi;
let askApi;
let roomApi;
let loadingRun = 0;
let scan = {};
let depth = 0;
const pages = [{ scan }]; // one entry per step in the browser history, so Back brings its photo and result back

/* ───────────────────────── navigation ───────────────────────── */

// Screens further along the flow slide in from the right; going back slides the other way.
const ORDER = { home: 0, select: 1, loading: 2, result: 3, room: 3, records: 3, ask: 3 };
const vtTypes = typeof ViewTransition !== "undefined" && "types" in ViewTransition.prototype;
let current = "home";
let lastY = 0;
history.scrollRestoration = "manual";

function leavePage() {
  pages[depth].y = window.scrollY;
  if (current === "room") pages[depth].room = roomApi.save();
}

function useScan(next) {
  const { image, boxes, shapes, selection, result } = state;
  Object.assign(scan, { image, boxes, shapes, selection, result });
  scan = next;
  Object.assign(state, scan);
  renderPicks();
}

function show(screen, push = true, { back, y = 0 } = {}) {
  if ((screen === "select" || screen === "result") && !state.image) screen = "home";
  if (screen === "result" && !state.result) screen = "select";
  if (screen === "room" && !state.roomResult) screen = "home";
  if (push && screen !== current) {
    leavePage();
    pages.length = ++depth;
    pages.push({});
    history.pushState({ screen, depth }, "");
  }
  pages[depth].scan = scan;
  const update = () => {
    $$(".screen").forEach((s) => (s.hidden = s.dataset.screen !== screen));
    $("#backBtn").hidden = !depth;
    if (screen === "select") drawSelect();
    updateBadge();
    window.scrollTo(0, y);
    lastY = window.scrollY;
    document.body.classList.remove("reading");
  };
  const types = [back ?? ORDER[screen] < ORDER[current] ? "backward" : "forward"];
  if (screen === current || !document.startViewTransition || reducedMotion.matches) update();
  else if (vtTypes) document.startViewTransition({ update, types });
  else document.startViewTransition(update); // older engines: plain cross-fade
  current = screen;
  if (screen === "home") drawHero();
}

function showLoading(image, sel) {
  const cv = $("#loadingPhoto"), ctx = cv.getContext("2d");
  cv.width = image.width;
  cv.height = image.height;
  ctx.drawImage(image, 0, 0);
  if (state.shapes && sel?.type === "box") drawShapes(ctx);
  else if (sel?.type === "box") dimAround(ctx, sel);
  show("loading");
  const run = ++loadingRun;
  return () => run !== loadingRun || current !== "loading";
}

window.addEventListener("scroll", () => {
  const y = Math.max(0, window.scrollY);
  if (Math.abs(y - lastY) < 8) return;
  const atEnd = y + window.innerHeight > document.documentElement.scrollHeight - 80;
  document.body.classList.toggle("reading", y > lastY && y > 60 && !atEnd);
  lastY = y;
}, { passive: true });

window.addEventListener("popstate", (e) => {
  leavePage();
  const to = pages[e.state?.depth] ? e.state.depth : 0, back = to < depth, page = pages[to];
  depth = to;
  if (e.state?.screen === "loading") return back || to === pages.length - 1 ? history.back() : history.forward();
  if (page.scan !== scan) {
    useScan(page.scan);
    if (state.result) renderResult();
  }
  if (page.room) roomApi.load(page.room);
  show(to ? e.state.screen : "home", false, { back, y: page.y });
  if (current === "result") renderAge();
});

/* ───────────────────────── age ───────────────────────── */

function setAge(m, save = true) {
  tweenRun++;
  state.age = Math.max(0, Math.min(MAX_AGE, m));
  const st = stageFor(state.age);
  moveSliders(state.age);
  $$(".age-range").forEach((r) => r.setAttribute("aria-valuetext", formatAge(state.age)));
  $("#ageValue").textContent = formatAge(state.age);
  $("#ageChip").innerHTML = formatAge(state.age).replace("未滿 1", "&lt;1").replace(/ (.+)/, " <small>$1</small>");
  $("#stageName").textContent = st.label;
  $("#stageSummary").textContent = `${st.title}：${st.summary}`;
  if (save) storage.set(AGE_KEY, String(state.age));
  if (current === "home") drawHero();
  if (current === "result") renderAge();
  if (current === "room") roomApi.ageChanged();
}

function moveSliders(value) {
  for (const range of $$(".age-range")) {
    range.value = value;
    range.style.setProperty("--control-value", value);
  }
}

function paintAge(value) {
  moveSliders(value);
  if (current === "home") drawHero(value);
  if (current === "result") objBaby.renderCrop(objCrop.canvas, value, objCrop.degrees);
}

function slideAge(e) {
  const value = Number(e.target.value), age = Math.round(value);
  tweenRun++;
  if (age !== state.age) setAge(age);
  paintAge(value);
}

function stepAge(e) {
  const by = { ArrowLeft: -1, ArrowDown: -1, ArrowRight: 1, ArrowUp: 1 }[e.key];
  if (!by) return;
  e.preventDefault();
  setAge(state.age + by);
}

function drawHero(age = state.age) {
  $(".hero-view").style.setProperty("--p", age / MAX_AGE);
  heroFrames?.draw(age);
}

function tween(from, to, ms, paint) {
  if (reducedMotion.matches) return paint(to);
  const run = ++tweenRun, start = performance.now();
  const step = (now) => {
    if (run !== tweenRun) return;
    const t = Math.min(1, Math.max(0, now - start) / ms);
    paint(from + (to - from) * (1 - (1 - t) ** 3));
    if (t < 1) requestAnimationFrame(step);
  };
  step(start);
}

function glideAge(by) {
  const from = Number($("#ageRange").value);
  setAge(state.age + by);
  tween(from, state.age, 240, paintAge);
}

/* ───────────────────────── single object: image input ───────────────────────── */

async function useImage(src, revoke = false) {
  try {
    const image = toCanvas(await loadImage(src), MAX_SIDE);
    useScan({ image, boxes: [], shapes: null, selection: null, result: null });
    show("select");
    runDetect();
  } catch (e) {
    toast(e.message);
  } finally {
    if (revoke) URL.revokeObjectURL(src);
  }
}

const roomMode = () => current === "home" && $("#homeMode [value=room]").checked;
const openPhoto = (...photo) => (roomMode() ? roomApi.start : useImage)(...photo);

function setHomeMode() {
  const mode = roomMode() ? "room" : "toy";
  $$("[data-toy]").forEach((n) => (n.textContent = n.dataset[mode]));
  if (!reducedMotion.matches) $(".mode-word").animate({ opacity: [0, 1], translate: ["0 .3em", "0 0"] }, { duration: 240, easing: "ease-out" });
}

function onFile(e) {
  const f = e.target.files?.[0];
  e.target.value = "";
  if (!f) return;
  if (!f.type.startsWith("image/")) return toast("請選擇照片檔");
  openPhoto(URL.createObjectURL(f), true);
}

/* ───────────────────────── single object: select screen ───────────────────────── */

async function runDetect() {
  const img = state.image;
  const status = $("#detectStatus");
  status.hidden = false;
  status.textContent = "尋找物件中…";
  try {
    const res = await api.detect(img);
    if (img !== state.image) return;
    setMock(res.mock);
    state.boxes = mainFirst(res.boxes || []);
    $("#selectHint").textContent = state.mock
      ? "點一下要分析的物件，圓圈範圍內的顏色會被分析。"
      : "點一下照片裡的物件，馬上分析。";
  } catch (e) {
    if (img === state.image) toast(e.message);
  } finally {
    if (img === state.image) {
      status.hidden = true;
      $("#sizeControl").hidden = !state.mock;
      $("#analyzeBtn").hidden = !state.mock;
      renderPicks();
      drawSelect();
      if (state.boxes.length) addShapes(scan);
    }
  }
}

/** The outlines need about a second more than the boxes, so they fade in when they are ready. */
async function addShapes(mine) {
  const res = await api.outlines(state.image, state.boxes);
  if (!res) return;
  const shapes = await loadLabels(res.label_map);
  shapes.outline = findOutline(shapes.data, shapes.W, shapes.H, Math.max(2, Math.round(Math.max(shapes.W, shapes.H) / 400)));
  mine.shapes = shapes;
  if (scan !== mine) return;
  state.shapes = shapes;
  if (current !== "select") return;
  const start = performance.now();
  const step = (now) => {
    if (state.shapes !== shapes || state.selection) return;
    const t = reducedMotion.matches ? 1 : Math.min(1, Math.max(0, now - start) / 300);
    drawSelect(t);
    if (t < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

const sameBox = (a, b) => a?.type === "box" && a.x === b.x && a.y === b.y;

/** Outline every object and dim the rest of the photo, or everything but the chosen object. */
function drawShapes(ctx, alpha = 1) {
  const { data, W, H, outline } = state.shapes;
  const chosen = state.boxes.findIndex((b) => sameBox(state.selection, b)) + 1;
  const layer = el("canvas", { width: W, height: H }), lc = layer.getContext("2d");
  const img = lc.createImageData(W, H), px = new Uint32Array(img.data.buffer);
  const mark = parseInt(MARK.slice(5) + MARK.slice(3, 5) + MARK.slice(1, 3), 16);
  for (let i = 0; i < px.length; i++) {
    const id = data[i];
    if (outline[i] && (!chosen || id === chosen)) px[i] = (0xff000000 | (chosen ? mark : 0xffffff)) >>> 0;
    else if (chosen ? id !== chosen : !id) px[i] = chosen ? 0xa6000000 : 0x73000000;
  }
  lc.putImageData(img, 0, 0);
  ctx.globalAlpha = alpha;
  ctx.drawImage(layer, 0, 0, ctx.canvas.width, ctx.canvas.height);
  ctx.globalAlpha = 1;
}

function mainFirst(boxes) {
  const weight = (b) => b.score * Math.sqrt(b.w * b.h);
  return [...boxes].sort((a, b) => b.score - a.score).slice(0, MAX_PICKS).sort((a, b) => weight(b) - weight(a));
}

/** Where each numbered dot sits, in canvas pixels: the middle of its box, moved down when another dot is there. */
function dotSpots(cv, r) {
  const spots = [];
  for (const b of state.boxes) {
    const x = Math.max(r, Math.min(cv.width - r, (b.x + b.w / 2) * cv.width));
    let y = (b.y + b.h / 2) * cv.height;
    while (spots.some((s) => Math.hypot(s.x - x, s.y - y) < r * 2.4)) y += r;
    spots.push({ x, y: Math.max(r, Math.min(cv.height - r, y)) });
  }
  return spots;
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.roundRect ? ctx.roundRect(x, y, w, h, r) : ctx.rect(x, y, w, h);
}

function dimAround(ctx, sel) {
  const { width: W, height: H } = ctx.canvas;
  ctx.save();
  ctx.fillStyle = "rgba(0,0,0,.35)";
  ctx.beginPath();
  ctx.rect(0, 0, W, H);
  if (sel.type === "box") ctx.rect(sel.x * W, sel.y * H, sel.w * W, sel.h * H);
  else ctx.arc(sel.x * W, sel.y * H, sel.r * Math.min(W, H), 0, Math.PI * 2);
  ctx.fill("evenodd");
  ctx.restore();
}

function renderPicks() {
  const ul = $("#objectPicks"), img = state.image;
  $("#selectHint").hidden = state.boxes.length > 0;
  ul.innerHTML = "";
  state.boxes.forEach((b, i) => {
    const W = img.width, H = img.height, S = 144;
    const side = Math.min(W, H, Math.sqrt(b.w * W * b.h * H) * 1.1);
    const x = Math.max(0, Math.min(W - side, (b.x + b.w / 2) * W - side / 2));
    const y = Math.max(0, Math.min(H - side, (b.y + b.h / 2) * H - side / 2));
    const cv = el("canvas", { width: S, height: S });
    cv.getContext("2d").drawImage(img, x, y, side, side, 0, 0, S, S);
    const btn = el("button", { type: "button" }, cv, el("i", { "aria-hidden": "true" }, String(i + 1)), el("span", {}, b.label || "物件"));
    btn.addEventListener("click", () => pick(b));
    ul.append(el("li", { style: `--i:${i}` }, btn));
  });
  ul.scrollLeft = 0;
}

function pick(b) {
  select({ type: "box", x: b.x, y: b.y, w: b.w, h: b.h, label: b.label });
}

function select(sel) {
  state.selection = sel;
  $("#analyzeBtn").disabled = false;
  drawSelect();
  if (!state.mock) runAnalyze();
}

function drawSelect(alpha = 1) {
  const cv = $("#selectCanvas"), img = state.image;
  if (!img) return;
  cv.width = img.width;
  cv.height = img.height;
  const ctx = cv.getContext("2d");
  ctx.drawImage(img, 0, 0);
  const W = cv.width, H = cv.height, u = Math.max(W, H) / 400;
  const sel = state.selection;

  if (state.shapes && sel?.type !== "point") drawShapes(ctx, alpha);
  else if (sel && (sel.type === "box" || state.mock)) dimAround(ctx, sel);

  if (!state.shapes && sel?.type === "box") {
    ctx.lineWidth = 2.5 * u;
    ctx.strokeStyle = MARK;
    roundRect(ctx, sel.x * W, sel.y * H, sel.w * W, sel.h * H, 4 * u);
    ctx.stroke();
  }

  const r = DOT * cssPx(cv);
  ctx.font = `700 ${r * 1.1}px system-ui, sans-serif`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  dotSpots(cv, r).forEach(({ x, y }, i) => {
    const b = state.boxes[i], active = sameBox(sel, b);
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fillStyle = active ? MARK : "#1D1B18";
    ctx.fill();
    ctx.lineWidth = r / 5;
    ctx.strokeStyle = "#fff";
    ctx.stroke();
    ctx.fillStyle = "#fff";
    ctx.fillText(String(i + 1), x, y + r * 0.05);
  });

  if (sel?.type === "point") {
    const x = sel.x * W, y = sel.y * H;
    if (state.mock) {
      ctx.strokeStyle = "#fff";
      ctx.lineWidth = 2.5 * u;
      ctx.setLineDash([6 * u, 4 * u]);
      ctx.beginPath();
      ctx.arc(x, y, sel.r * Math.min(W, H), 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.fillStyle = MARK;
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 2 * u;
    ctx.beginPath();
    ctx.arc(x, y, 6 * u, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }
}

function onSelectTap(e) {
  const rect = $("#selectCanvas").getBoundingClientRect();
  const x = (e.clientX - rect.left) / rect.width;
  const y = (e.clientY - rect.top) / rect.height;
  const cv = $("#selectCanvas"), px = cssPx(cv);
  const near = dotSpots(cv, DOT * px).map((s, i) => ({ i, d: Math.hypot(s.x - x * cv.width, s.y - y * cv.height) / px }))
    .sort((a, b) => a.d - b.d)[0];
  if (near?.d < 22) return pick(state.boxes[near.i]);
  const map = state.shapes, id = map?.data[Math.floor(y * map.H) * map.W + Math.floor(x * map.W)];
  if (id) return pick(state.boxes[id - 1]);
  const hit = state.boxes
    .filter((b) => x >= b.x && x <= b.x + b.w && y >= b.y && y <= b.y + b.h)
    .sort((a, b) => a.w * a.h - b.w * b.h)[0];
  if (hit) pick(hit);
  else select({ type: "point", x, y, r: state.size });
}

function setSize(btn) {
  state.size = parseFloat(btn.dataset.size);
  $$("#sizeControl button").forEach((b) => b.setAttribute("aria-checked", String(b === btn)));
  if (state.selection?.type === "point") state.selection.r = state.size;
  drawSelect();
}

/* ───────────────────────── single object: analysis ───────────────────────── */

async function runAnalyze() {
  setLoadingSteps(["切出物件", "計算色彩特徵", "判斷明顯程度"]);
  const stale = showLoading(state.image, state.selection);
  const stop = runLoadingSteps();
  try {
    const [res] = await Promise.all([
      api.analyze(state.image, state.selection, state.age, state.config),
      wait(1500),
    ]);
    if (stale()) return stop(false);
    stop();
    await wait(200);
    if (stale()) return;
    setMock(res.mock);
    state.result = res;
    await renderResult();
    if (stale()) return;
    history.replaceState({ screen: "result", depth }, "");
    show("result", false);
    revealResult($('[data-screen="result"]'));
    objBaby.sweep();
  } catch (e) {
    stop(false);
    if (stale()) return;
    history.back();
    toast(e.message || "分析失敗，請再試一次");
  }
}

/* ───────────────────────── single object: result ───────────────────────── */

function renderResult() {
  const r = state.result;
  renderColorStrip($("#colorStrip"), r.colors);
  renderFeatures(r);
  objCrop = cropObject();
  renderAge();
  recordsApi?.onResultRendered(r);
  return drawOutline(objCrop);
}

function renderAge() {
  const r = state.result;
  const st = stageFor(state.age);
  const level = r.visibility[st.id] || "mid";

  $("#resultHero").className = `result-hero verdict lvl-${level}`;
  $("#visAge").textContent = `對 ${formatAge(state.age)}（${st.label}）的孩子`;
  $("#visLevel span").textContent = VIS[level].label;
  renderWhy(st, r, level, state.config);
  renderFindings(st, r.conditions);
  renderStageStrip($("#stageStrip"), state.config.stages, r.visibility, st.id);
  renderColorList($("#colorList"), r.colors, state.age);
  renderSuggestions(r, level);
  renderMilestone(st);
  objBaby.renderCrop(objCrop.canvas, state.age, objCrop.degrees);
  recordsApi?.resetAdvice();
}

/** The object's colours as one strip, each block as wide as its share of the area. */
function renderColorStrip(box, colors) {
  box.innerHTML = "";
  for (const c of colors) {
    const pct = Math.round(c.ratio * 100);
    const [r, g, b] = [1, 3, 5].map((i) => parseInt(c.hex.slice(i, i + 2), 16));
    const dark = 0.2126 * r + 0.7152 * g + 0.0722 * b > 150;
    box.append(el("i", { style: `--c:${c.hex};--f:${c.ratio}`, class: dark ? "on-light" : "on-dark" }, pct >= 8 ? `${pct}%` : ""));
  }
}

function renderFindings(stage, conditions) {
  const ul = $("#findings");
  ul.innerHTML = "";
  const list = state.config.rules.filter((r) => r.stage === stage.id && conditions.includes(r.condition));
  list.forEach((f) => ul.append(findingItem({ ...f, why: state.config.conditions[f.condition] })));
  if (!list.length) {
    const hasRules = state.config.rules.some((x) => x.stage === stage.id);
    ul.append(findingItem({
      level: "info",
      text: hasRules ? "這個物品沒有觸發此階段的提醒。" : "研究資料目前沒有提供這個年齡階段的色彩提醒。",
    }));
  }
}

function cropObject() {
  const img = state.image, sel = state.result.mask || state.selection;
  const W = img.width, H = img.height;
  let cx = sel.x * W, cy = sel.y * H, w = (sel.r || 0.25) * Math.min(W, H) * 3.4;
  if (sel.type !== "point") {
    cx += (sel.w * W) / 2;
    cy += (sel.h * H) / 2;
    w = Math.max(sel.w * W, (sel.h * H * 4) / 3) * 1.3;
  }
  w = Math.min(w, W, (H * 4) / 3);
  const h = w * 0.75;
  const x = Math.max(0, Math.min(W - w, cx - w / 2));
  const y = Math.max(0, Math.min(H - h, cy - h / 2));
  const canvas = el("canvas", { width: 560, height: 420 });
  canvas.getContext("2d").drawImage(img, x, y, w, h, 0, 0, 560, 420);
  return { canvas, x: x / W, y: y / H, w: w / W, h: h / H, degrees: (60 * w) / W };
}

async function drawOutline(crop) {
  const cv = $("#objOutline"), res = state.result, sel = res.mask || state.selection;
  const W = (cv.width = 560), H = (cv.height = 420), ctx = cv.getContext("2d");
  if (sel.type === "png") {
    const mask = await loadImage(sel.data);
    if (state.result !== res) return;
    const shape = el("canvas", { width: W, height: H }), sc = shape.getContext("2d");
    sc.drawImage(mask, crop.x * mask.width, crop.y * mask.height, crop.w * mask.width, crop.h * mask.height, 0, 0, W, H);
    sc.globalCompositeOperation = "source-in";
    sc.fillStyle = "#fff";
    sc.fillRect(0, 0, W, H);
    for (let a = 0; a < 16; a++) ctx.drawImage(shape, 3 * Math.cos((a * Math.PI) / 8), 3 * Math.sin((a * Math.PI) / 8));
    ctx.globalCompositeOperation = "destination-out";
    ctx.drawImage(shape, 0, 0);
    return;
  }
  const px = (v) => ((v - crop.x) / crop.w) * W, py = (v) => ((v - crop.y) / crop.h) * H;
  ctx.strokeStyle = "#fff";
  ctx.lineWidth = 4;
  ctx.setLineDash([14, 9]);
  ctx.beginPath();
  if (sel.type === "box") ctx.rect(px(sel.x), py(sel.y), (sel.w / crop.w) * W, (sel.h / crop.h) * H);
  else ctx.arc(px(sel.x), py(sel.y), (sel.r * Math.min(state.image.width, state.image.height) * W) / (crop.w * state.image.width), 0, Math.PI * 2);
  ctx.stroke();
}

function renderSuggestions(r, level) {
  const good = level === "high";
  $("#suggestTitle").textContent = good ? "也可以搭配" : "建議搭配這些顏色";
  $("#suggestText").textContent = good
    ? "這件物品已經很明顯，再搭配下面的顏色可以讓環境更豐富。"
    : "把這些顏色的物品放在旁邊，可以補足色彩與明暗對比。";
  renderSuggestionList($("#suggestList"), r.suggestions);
}

function renderMilestone(st) {
  $("#milestoneTitle").textContent = st.title;
  $("#milestoneStage").textContent = st.label;
  fillList($("#milestoneColor"), st.color_vision);
  fillList($("#milestoneWorld"), st.world);
  $("#milestoneWorldWrap").hidden = !st.world.length;
  $("#milestoneTip").hidden = !st.example;
  $("#milestoneTip").textContent = st.example ? `生活舉例：${st.example}` : "";
}

/**
 * One colour metric as a bar on its own scale. Ticks mark the stages.json
 * thresholds, the hatched zone is the side of the threshold that triggers a reminder.
 */
function gauge({ label, desc, value, text, min = 0, max, ticks = [], zone, kind = "plain", flag, vars = "" }) {
  const pos = (x) => ((Math.min(Math.max(x, min), max) - min) / (max - min)).toFixed(4);
  let style = `--v:${pos(value)}${vars}`;
  if (zone) style += `;--z0:${pos(zone[0])};--z1:${pos(zone[1])}`;
  return el("li", { class: `metric metric-${kind}${flag ? ` is-${flag.tone}` : ""}`, style },
    el("div", { class: "metric-head" },
      el("b", {}, label),
      el("span", { class: "metric-val" }, text, flag ? el("em", { class: "metric-flag" }, flag.text) : null)),
    el("div", { class: "metric-bar", "aria-hidden": "true" },
      zone ? el("i", { class: "metric-zone" }) : null,
      el("i", { class: "metric-fill" }),
      ...ticks.map((t) => el("i", { class: "metric-tick", style: `--at:${pos(t)}` }))),
    ticks.length
      ? el("div", { class: "metric-ticks", "aria-hidden": "true" }, ...ticks.map((t) => el("span", { style: `--at:${pos(t)}` }, String(t))))
      : null,
    el("small", {}, desc));
}

function renderFeatures(r) {
  const f = r.features;
  const T = state.config.thresholds;
  const CMAX = 80;
  const chromaVars = `;--lo:${T.low_chroma / CMAX};--hi:${T.vivid / CMAX}`;
  const chromaFlag = (c) => (c < T.low_chroma ? { tone: "warn", text: "低彩度" } : c >= T.vivid ? { tone: "good", text: "高彩度" } : null);
  const de = f.object_bg_delta_e, cr = f.contrast_ratio;
  const list = $("#featureTable");
  list.innerHTML = "";
  list.append(
    gauge({
      label: "主要彩度", kind: "chroma", value: f.chroma_main, text: f.chroma_main.toFixed(1), max: CMAX,
      ticks: [T.adult_neutral, T.low_chroma, T.vivid], zone: [0, T.low_chroma], vars: chromaVars, flag: chromaFlag(f.chroma_main),
      desc: `物件中最鮮豔的 20% 像素的 CIELAB 彩度。低於 ${T.low_chroma} 對嬰幼兒算低彩度，${T.vivid} 以上算高彩度；大人大約低於 ${T.adult_neutral} 才會看成無彩色。`,
    }),
    gauge({
      label: "平均彩度", kind: "chroma", value: f.chroma_mean, text: f.chroma_mean.toFixed(1), max: CMAX,
      ticks: [T.low_chroma, T.vivid], zone: [0, T.low_chroma], vars: chromaVars,
      desc: "選取範圍內所有像素的平均，刻度和上一列相同。",
    }),
    gauge({
      label: "高彩度像素比例", value: f.high_chroma_ratio, text: `${Math.round(f.high_chroma_ratio * 100)}%`, max: 1,
      desc: "彩度超過 30 的像素佔選取範圍的比例。",
    }),
    el("li", { class: "metric" },
      el("div", { class: "metric-head" }, el("b", {}, "主要顏色"), el("span", { class: "metric-val" }, `${f.n_colors} 種`)),
      el("div", { class: "metric-strip", "aria-hidden": "true" },
        ...r.colors.map((c) => el("i", { style: `--c:${c.hex};--f:${c.ratio}`, title: `${c.name || c.hex} ${Math.round(c.ratio * 100)}%` }))),
      el("small", {}, "佔面積 5% 以上的顏色，色條寬度是各自的面積比例。")),
    gauge({
      label: "與背景的色差", value: de, text: de.toFixed(1), max: 50,
      ticks: [T.close_delta_e], zone: [0, T.close_delta_e],
      flag: de < T.close_delta_e ? { tone: "warn", text: "與背景相近" } : { tone: "good", text: "和背景有區隔" },
      desc: `物件主色和周圍一圈背景的 ${r.mock ? "ΔE00（示範模式：未做分割）" : "ΔE00（CIEDE2000）"}，低於 ${T.close_delta_e} 視為顏色相近。`,
    }),
    gauge({
      label: "與背景的亮度對比", value: cr, text: `${cr.toFixed(2)} : 1`, min: 1, max: 5,
      ticks: [T.low_luminance_contrast], zone: [1, T.low_luminance_contrast],
      flag: cr < T.low_luminance_contrast ? { tone: "warn", text: "明暗接近" } : null,
      desc: `WCAG 亮度對比，從 1 : 1 起算，刻度到 5 : 1 為止。低於 ${T.low_luminance_contrast} : 1 時物件和背景的明暗幾乎一樣。`,
    }),
    el("li", { class: "metric" },
      el("div", { class: "metric-head" }, el("b", {}, "偵測到的條件")),
      r.conditions.length
        ? el("ul", { class: "cond-tags" }, ...r.conditions.map((c) => el("li", {}, state.config.conditions[c] || c)))
        : el("p", { class: "muted small" }, "沒有觸發任何提醒規則。"),
      el("small", {}, "對應研究資料的提醒規則。")),
  );
  $("#featureNote").textContent = r.mock
    ? "示範模式：數值由瀏覽器估算（未做物件分割與白平衡校正），僅供介面展示。"
    : "數值由伺服器只用物件遮罩內的像素計算（尚未做白平衡校正）。";
}

/* ───────────────────────── mode badge ───────────────────────── */

/** Shown while the last analysis ran in demo mode; room assessment falls back too (mock-room.js). */
function updateBadge() {
  const screen = $$(".screen").find((s) => !s.hidden)?.dataset.screen;
  $("#modeBadge").hidden = !(state.mock && ["home", "select", "result", "room", "records"].includes(screen));
}

function setMock(mock) {
  state.mock = mock;
  updateBadge();
}

/* ───────────────────────── init ───────────────────────── */

// Every button is wired only after the config arrives, so a single dropped request must not end the boot.
async function loadConfig(tries = 3) {
  for (let i = 0; i < tries; i++) {
    try {
      const res = await fetch("data/stages.json", { cache: "no-cache" });
      if (res.ok) return await res.json();
    } catch {}
    await wait(400 * (i + 1));
  }
  return null;
}

function initAgePop() {
  const box = $("#agePop"), chip = $("#ageChip");
  const pop = createOverlay(box, { opacity: 0, scale: .94 }, { ms: 200 });
  chip.addEventListener("click", () => {
    const at = chip.getBoundingClientRect();
    box.style.top = `${at.bottom + 10}px`;
    box.style.right = `${document.documentElement.clientWidth - at.right}px`;
    pop.open();
  });
}

async function init() {
  loadAnime();
  initFolds();
  initHero();
  initAbout();
  state.config = await loadConfig();
  if (!state.config) {
    toast("無法載入設定檔 data/stages.json，請重新整理再試一次。", 6000);
    return;
  }
  try { sessionStorage.removeItem("boot-retry"); } catch {}
  const saved = parseInt(storage.get(AGE_KEY), 10);
  setAge(Number.isFinite(saved) ? saved : 6, false);
  setScale(state.config.thresholds);
  history.replaceState({ screen: "home", depth }, "");

  objBaby = createBabyView($("#objBaby"), () => state.config);
  roomApi = initRoom({ state, show, showLoading, getConfig: () => state.config, setMock });
  recordsApi = initRecords({ state, show, getConfig: () => state.config });
  askApi = initAsk({ state, show });

  initAgePop();
  for (const range of $$(".age-range")) {
    range.addEventListener("input", slideAge);
    range.addEventListener("change", () => glideAge(0));
    range.addEventListener("keydown", stepAge);
  }
  $$("[data-age-step]").forEach((b) => b.addEventListener("click", () => glideAge(Number(b.dataset.ageStep))));
  $("#homeMode").addEventListener("change", setHomeMode);
  $("#fileCamera").addEventListener("change", onFile);
  $("#fileAlbum").addEventListener("change", onFile);
  $$("[data-sample]").forEach((b) => b.addEventListener("click", () => openPhoto(b.dataset.sample)));
  $$("[data-go]").forEach((b) => b.addEventListener("click", () => {
    if (b.dataset.go === "records") recordsApi?.openRecords();
    else if (b.dataset.go === "ask") askApi?.open();
    else show(b.dataset.go);
  }));
  $("#recordsNewScanBtn")?.addEventListener("click", () => $("#fileCamera").click());
  $("#selectCanvas").addEventListener("click", onSelectTap);
  $$("#sizeControl button").forEach((b) => b.addEventListener("click", () => setSize(b)));
  $("#analyzeBtn").addEventListener("click", runAnalyze);
  $("#rescanBtn").addEventListener("click", () => $("#fileCamera").click());
  $("#backBtn").addEventListener("click", () => history.back());
  $("#modeBadge").addEventListener("click", () =>
    toast("示範模式：連不到分析伺服器，物件切割與顏色分析改由瀏覽器估算，數值僅供介面展示。", 5000));

  loadImage("samples/colorful.jpg").then((img) => {
    heroFrames = createBabyFrames(toCanvas(img, 360), state.config.babyview, $("#heroBaby"), 60);
    const age = state.age;
    drawHero(reducedMotion.matches ? age : 0);
    return heroFrames.prepare().then(() => age === state.age && tween(0, age, 1400, drawHero));
  }).catch(() => {});

  const h = await api.health();
  if (!h) setMock(true);
}

init();
