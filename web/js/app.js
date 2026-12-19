import * as api from "./api.js";
import { createBabyView } from "./babyview.js";
import { initRoom } from "./room.js";
import { initRecords } from "./records-ui.js";
import { initHero, setScale } from "./hero.js";
import { initAbout } from "./about.js";
import { loadAnime, reducedMotion, revealResult } from "./motion.js";
import {
  $, $$, VIS, MARK, el, formatAge, stageFor as stageForCfg, toast, storage, wait, loadImage, toCanvas, findingItem,
  renderStageStrip, renderColorList, renderSuggestionList, fillList, setLoadingSteps, runLoadingSteps,
} from "./ui.js";

const AGE_KEY = "bbb.ageMonths";
const MAX_AGE = 60;
const MAX_SIDE = 1280;

const state = {
  config: null,
  age: 6,
  image: null, // canvas holding the (downscaled) photo
  boxes: [],
  selection: null,
  size: 0.2,
  mock: false,
  result: null,
  roomResult: null,
  pendingCategory: "",
  pendingName: "",
};

const stageFor = (age) => stageForCfg(state.config, age);
let objBaby;
let recordsApi;
let analyzeRun = 0;

/* ───────────────────────── navigation ───────────────────────── */

// Screens further along the flow slide in from the right; going back slides the other way.
const ORDER = { home: 0, select: 1, loading: 2, result: 3, room: 3, records: 3 };
const vtTypes = typeof ViewTransition !== "undefined" && "types" in ViewTransition.prototype;
let current = "home";

function show(screen, push = true) {
  if ((screen === "select" || screen === "result") && !state.image) screen = "home";
  if (screen === "result" && !state.result) screen = "select";
  if (screen === "room" && !state.roomResult) screen = "home";
  const update = () => {
    $$(".screen").forEach((s) => (s.hidden = s.dataset.screen !== screen));
    updateBadge();
    window.scrollTo(0, 0);
  };
  const types = [ORDER[screen] < ORDER[current] ? "backward" : "forward"];
  if (screen === current || !document.startViewTransition || reducedMotion.matches) update();
  else if (vtTypes) document.startViewTransition({ update, types });
  else document.startViewTransition(update); // older engines: plain cross-fade
  current = screen;
  if (push && history.state?.screen !== screen) history.pushState({ screen }, "");
}

window.addEventListener("popstate", (e) => {
  const screen = e.state?.screen || "home";
  if (screen === "loading") history.back();
  else show(screen, false);
});

/* ───────────────────────── age ───────────────────────── */

function setAge(m, save = true) {
  state.age = Math.max(0, Math.min(MAX_AGE, m));
  const st = stageFor(state.age);
  const range = $("#ageRange");
  range.value = state.age;
  range.style.setProperty("--attr-min", range.min);
  range.style.setProperty("--attr-max", range.max);
  range.style.setProperty("--control-value", state.age);
  range.setAttribute("aria-valuetext", formatAge(state.age));
  $("#ageValue").textContent = formatAge(state.age);
  $("#ageChip").textContent = formatAge(state.age);
  $("#stageName").textContent = st.label;
  $("#stageSummary").textContent = `${st.title}：${st.summary}`;
  if (save) storage.set(AGE_KEY, String(state.age));
}

/* ───────────────────────── single object: image input ───────────────────────── */

async function useImage(src, revoke = false) {
  try {
    state.image = toCanvas(await loadImage(src), MAX_SIDE);
    state.selection = null;
    state.result = null;
    state.boxes = [];
    recordsApi?.resetDraft();
    show("select");
    drawSelect();
    runDetect();
  } catch (e) {
    toast(e.message);
  } finally {
    if (revoke) URL.revokeObjectURL(src);
  }
}

function onFile(e) {
  const f = e.target.files?.[0];
  e.target.value = "";
  if (!f) return;
  if (!f.type.startsWith("image/")) return toast("請選擇照片檔");
  useImage(URL.createObjectURL(f), true);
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
    state.boxes = res.boxes || [];
    if (state.boxes.length) {
      if (!state.selection) {
        const b = state.boxes[0];
        state.selection = { type: "box", x: b.x, y: b.y, w: b.w, h: b.h, label: b.label };
      }
      $("#selectHint").textContent = `找到 ${state.boxes.length} 個物件，點選要分析的那一個；沒框到的話直接點物件。`;
    } else {
      $("#selectHint").textContent = state.mock
        ? "點一下要分析的物件，圓圈範圍內的顏色會被分析。"
        : "沒有自動找到物件，請直接點一下要分析的物件。";
    }
  } catch (e) {
    if (img === state.image) toast(e.message);
  } finally {
    if (img === state.image) {
      status.hidden = true;
      $("#sizeControl").hidden = !state.mock;
      $("#analyzeBtn").disabled = !state.selection;
      drawSelect();
    }
  }
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.roundRect ? ctx.roundRect(x, y, w, h, r) : ctx.rect(x, y, w, h);
}

function drawSelect() {
  const cv = $("#selectCanvas"), img = state.image;
  if (!img) return;
  cv.width = img.width;
  cv.height = img.height;
  const ctx = cv.getContext("2d");
  ctx.drawImage(img, 0, 0);
  const W = cv.width, H = cv.height, u = Math.max(W, H) / 400;
  const sel = state.selection;

  if (sel && (sel.type === "box" || state.mock)) { // dim everything outside the selection
    ctx.save();
    ctx.fillStyle = "rgba(0,0,0,.35)";
    ctx.beginPath();
    ctx.rect(0, 0, W, H);
    if (sel.type === "box") ctx.rect(sel.x * W, sel.y * H, sel.w * W, sel.h * H);
    else ctx.arc(sel.x * W, sel.y * H, sel.r * Math.min(W, H), 0, Math.PI * 2);
    ctx.fill("evenodd");
    ctx.restore();
  }

  ctx.lineWidth = 2 * u;
  ctx.font = `${7 * u}px system-ui, sans-serif`;
  for (const b of state.boxes) {
    const active = sel?.type === "box" && sel.x === b.x && sel.y === b.y;
    ctx.strokeStyle = active ? MARK : "rgba(255,255,255,.9)";
    roundRect(ctx, b.x * W, b.y * H, b.w * W, b.h * H, 4 * u);
    ctx.stroke();
    if (b.label) {
      const tw = ctx.measureText(b.label).width + 8 * u;
      ctx.fillStyle = active ? MARK : "rgba(0,0,0,.6)";
      const ty = Math.max(b.y * H, 11 * u);
      ctx.fillRect(b.x * W, ty - 11 * u, tw, 11 * u);
      ctx.fillStyle = "#fff";
      ctx.fillText(b.label, b.x * W + 4 * u, ty - 3 * u);
    }
  }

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
  const hit = state.boxes
    .filter((b) => x >= b.x && x <= b.x + b.w && y >= b.y && y <= b.y + b.h)
    .sort((a, b) => a.w * a.h - b.w * b.h)[0];
  state.selection = hit
    ? { type: "box", x: hit.x, y: hit.y, w: hit.w, h: hit.h, label: hit.label }
    : { type: "point", x, y, r: state.size };
  $("#analyzeBtn").disabled = false;
  drawSelect();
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
  show("loading");
  const stop = runLoadingSteps();
  const run = ++analyzeRun;
  const stale = () => run !== analyzeRun || history.state?.screen !== "loading";
  try {
    const [res] = await Promise.all([
      api.analyze(state.image, state.selection, state.age, state.config),
      wait(1500),
    ]);
    if (stale()) return stop(false);
    setMock(res.mock);
    state.result = res;
    stop();
    await wait(200);
    renderResult();
    history.replaceState({ screen: "result" }, "");
    show("result", false);
    revealResult($('[data-screen="result"]'));
  } catch (e) {
    stop(false);
    if (stale()) return;
    history.back();
    toast(e.message || "分析失敗，請再試一次");
  }
}

/* ───────────────────────── single object: result ───────────────────────── */

/** Main chroma on a 0–80 scale, with the low-chroma and vivid thresholds marked. */
function renderMeter(c, T) {
  const max = 80, m = $("#chromaMeter");
  m.style.setProperty("--low", T.low_chroma / max);
  m.style.setProperty("--vivid", T.vivid / max);
  m.style.setProperty("--v", Math.min(c, max) / max);
  $("#chromaValue").textContent = c.toFixed(0);
  $("#tickLow").textContent = T.low_chroma;
  $("#tickVivid").textContent = T.vivid;
  m.setAttribute("aria-label", `主要彩度 ${c.toFixed(0)}（低於 ${T.low_chroma} 為低彩度，${T.vivid} 以上為高彩度）`);
}

function renderResult() {
  const r = state.result;
  const st = stageFor(state.age);
  const level = r.visibility[st.id] || "mid";

  $("#resultHero").className = `result-hero verdict lvl-${level}`;
  $("#visAge").textContent = `對 ${formatAge(state.age)}（${st.label}）的孩子`;
  $("#visLevel span").textContent = VIS[level].label;
  $("#visHint").textContent = VIS[level].hint;
  renderMeter(r.features.chroma_main, state.config.thresholds);
  renderFindings(st, r.conditions);

  drawThumb();
  renderStageStrip($("#stageStrip"), state.config.stages, r.visibility, st.id);
  renderColorList($("#colorList"), r.colors, state.age);
  renderColorStrip($("#colorStrip"), r.colors);
  renderSuggestions(r, level);
  renderMilestone(st);
  renderFeatures(r);
  objBaby.render(state.image, state.age);
  recordsApi?.onResultRendered(r);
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
  list.forEach((f) => ul.append(findingItem(f)));
  if (!list.length) {
    const hasRules = state.config.rules.some((x) => x.stage === stage.id);
    ul.append(findingItem({
      level: "info",
      text: hasRules ? "這個物品沒有觸發此階段的提醒。" : "研究資料目前沒有提供這個年齡階段的色彩提醒。",
    }));
  }
}

function drawThumb() {
  const cv = $("#resultThumb"), img = state.image, sel = state.result.mask || state.selection;
  const W = img.width, H = img.height, m = Math.min(W, H);
  let cx, cy, size;
  if (sel.type === "box" || sel.type === "png") {
    cx = (sel.x + sel.w / 2) * W; cy = (sel.y + sel.h / 2) * H;
    size = Math.max(sel.w * W, sel.h * H) * 1.25;
  } else if (sel.type === "point") {
    cx = sel.x * W; cy = sel.y * H; size = (sel.r || 0.25) * m * 2.6;
  } else {
    cx = W / 2; cy = H / 2; size = m;
  }
  size = Math.min(size, m);
  const sx = Math.max(0, Math.min(W - size, cx - size / 2));
  const sy = Math.max(0, Math.min(H - size, cy - size / 2));
  const S = 480;
  cv.width = cv.height = S;
  const ctx = cv.getContext("2d");
  ctx.drawImage(img, sx, sy, size, size, 0, 0, S, S);
  const k = S / size;
  ctx.strokeStyle = "#fff";
  ctx.lineWidth = 5;
  ctx.setLineDash([14, 9]);
  if (sel.type === "box") {
    ctx.strokeRect((sel.x * W - sx) * k, (sel.y * H - sy) * k, sel.w * W * k, sel.h * H * k);
  } else if (sel.type === "point" && state.result.mock) {
    ctx.beginPath();
    ctx.arc((cx - sx) * k, (cy - sy) * k, sel.r * m * k, 0, Math.PI * 2);
    ctx.stroke();
  } else if (sel.type === "png") {
    loadImage(sel.data).then((mask) => {
      ctx.globalAlpha = 0.35;
      ctx.drawImage(mask, sx * mask.width / W, sy * mask.height / H, size * mask.width / W, size * mask.height / H, 0, 0, S, S);
      ctx.globalAlpha = 1;
    });
  }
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

async function init() {
  loadAnime();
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
  history.replaceState({ screen: "home" }, "");

  objBaby = createBabyView($("#objBaby"), () => state.config);
  initRoom({ state, show, getConfig: () => state.config, setMock });
  recordsApi = initRecords({ state, show, getConfig: () => state.config });

  $("#ageRange").addEventListener("input", (e) => setAge(parseInt(e.target.value, 10)));
  $("#ageMinus").addEventListener("click", () => setAge(state.age - 1));
  $("#agePlus").addEventListener("click", () => setAge(state.age + 1));
  $("#fileCamera").addEventListener("change", onFile);
  $("#fileAlbum").addEventListener("change", onFile);
  $$("[data-sample]").forEach((b) => b.addEventListener("click", () => useImage(b.dataset.sample)));
  $$("[data-go]").forEach((b) => b.addEventListener("click", () => {
    if (b.dataset.go === "records") recordsApi?.openRecords();
    else show(b.dataset.go);
  }));
  $("#recordsNewScanBtn")?.addEventListener("click", () => $("#fileCamera").click());
  $("#selectCanvas").addEventListener("click", onSelectTap);
  $$("#sizeControl button").forEach((b) => b.addEventListener("click", () => setSize(b)));
  $("#analyzeBtn").addEventListener("click", runAnalyze);
  $("#rescanBtn").addEventListener("click", () => $("#fileCamera").click());
  $("#modeBadge").addEventListener("click", () =>
    toast("示範模式：連不到分析伺服器，物件切割與顏色分析改由瀏覽器估算，數值僅供介面展示。", 5000));

  const h = await api.health();
  if (!h) setMock(true);
}

init();
