// Shared UI helpers used by the single-object flow (app.js) and the room flow (room.js).

export const $ = (s, el = document) => el.querySelector(s);
export const $$ = (s, el = document) => [...el.querySelectorAll(s)];

export const VIS = {
  high: { label: "明顯", hint: "顏色或明暗對比足夠，容易引起注意。" },
  mid: { label: "普通", hint: "看得到，但不算特別突出。" },
  low: { label: "不太明顯", hint: "在這個年齡的眼中較不突出，可搭配鮮豔或高對比的物品。" },
};
export const LEVEL_COLORS = { high: "#1D8048", mid: "#A56C00", low: "#7D766B" }; // = --good / --ok / --low in style.css
export const cssPx = (cv) => cv.width / (cv.clientWidth || cv.width);
export const MARK = "#FF5A36"; // selection marks drawn on photos
export const MAX_AGE = 12;
const FINDING_ICON = { positive: "circle-check", notice: "circle-alert", info: "info" };
export const CHROMA_TAG = { low: "低彩度", mid: "中彩度", high: "高彩度" };

export function el(tag, attrs = {}, ...children) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") n.className = v;
    else if (k === "style") n.style.cssText = v;
    else n.setAttribute(k, v);
  }
  n.append(...children.filter((c) => c != null && c !== false));
  return n;
}

export function formatAge(m) {
  if (m === 0) return "未滿 1 個月";
  if (m < 12) return `${m} 個月`;
  const y = Math.floor(m / 12), r = m % 12;
  return r ? `${y} 歲 ${r} 個月` : `${y} 歲`;
}

export const stageFor = (config, age) =>
  config.stages.find((s) => age >= s.min && age <= s.max) || config.stages.at(-1);

let toastTimer;
export function toast(msg, ms = 3200) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove("show"), ms);
}

export const storage = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { localStorage.setItem(k, v); } catch {} },
};

export const wait = (ms) => new Promise((r) => setTimeout(r, ms));

export function loadImage(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error("無法讀取這張照片"));
    img.src = src;
  });
}

/** Draw an image (or canvas) into a new canvas no larger than `maxSide`. */
export function toCanvas(img, maxSide) {
  const w = img.naturalWidth || img.width, h = img.naturalHeight || img.height;
  const s = Math.min(1, maxSide / Math.max(w, h));
  const c = document.createElement("canvas");
  c.width = Math.round(w * s);
  c.height = Math.round(h * s);
  c.getContext("2d").drawImage(img, 0, 0, c.width, c.height);
  return c;
}

export function fillList(ul, items) {
  ul.innerHTML = "";
  items.forEach((t) => ul.append(el("li", {}, t)));
}

/** A reminder card (rule from stages.json, or a room-level finding). `why`: what in the photo triggered it. */
export function findingItem({ level = "info", title, text, source, why }) {
  const icon = el("span", { class: "icon", "aria-hidden": "true" });
  icon.innerHTML = `<svg class="lucide"><use href="icons.svg#${FINDING_ICON[level] || "info"}"/></svg>`;
  return el("li", { class: `finding ${level}` },
    icon,
    el("div", {}, title && el("b", {}, title), text && el("p", {}, text),
      why && el("small", {}, `出現原因：${why}`), source && el("small", {}, `出處：${source}`)));
}

export function renderStageStrip(ol, stages, visibility, currentId) {
  ol.innerHTML = "";
  for (const s of stages.filter((stage) => stage.min <= MAX_AGE)) {
    const lvl = visibility[s.id] || "mid";
    const cur = s.id === currentId;
    ol.append(el("li", {
      class: `lvl-${lvl}${cur ? " current" : ""}`,
      title: `${s.label}：${VIS[lvl].label}`,
      "aria-label": `${s.label}：${VIS[lvl].label}${cur ? "（目前年齡）" : ""}`,
    }, el("i", { "aria-hidden": "true" }), s.label));
  }
}

/** Colour rows: swatch, adult colour name, chroma band, infant category (from 3 months), share bar. */
export function renderColorList(ul, colors, age) {
  ul.innerHTML = "";
  const showInfant = age >= 3; // research: colour categorisation emerges around 3–4 months
  for (const c of colors) {
    const pct = Math.round(c.ratio * 100);
    ul.append(el("li", {},
      el("span", { class: "swatch", style: `background:${c.hex}` }),
      el("div", { class: "color-meta" },
        el("b", {}, c.name,
          el("span", { class: `chroma-tag ${c.chroma_level}` }, CHROMA_TAG[c.chroma_level]),
          showInfant && c.infant_category && el("span", { class: "infant-tag", title: "4–6 個月起，嬰兒會把顏色歸為藍、紅、黃、綠、紫五類" }, `寶寶色類：${c.infant_category}`)),
        el("div", { class: "bar" }, el("i", { style: `width:${pct}%;background:${c.hex}` }))),
      el("span", { class: "color-pct" }, `${pct}%`)));
  }
}

export function renderSuggestionList(ul, suggestions) {
  ul.innerHTML = "";
  for (const s of suggestions) {
    ul.append(el("li", {},
      el("span", { class: `swatch${s.pattern ? " pattern" : ""}`, style: s.pattern ? "" : `background:${s.hex}` }),
      s.name));
  }
}

/** Steps shown on the shared loading screen. */
export function setLoadingSteps(texts) {
  const ol = $("#loadingSteps");
  ol.innerHTML = "";
  texts.forEach((t) => ol.append(el("li", {}, t)));
}

/** Animate the loading steps; returns a function that stops the ticker and marks all done. */
export function runLoadingSteps() {
  const steps = $$("#loadingSteps li");
  let i = 0;
  steps[0]?.classList.add("active");
  const ticker = setInterval(() => {
    if (i < steps.length - 1) {
      steps[i].classList.replace("active", "done");
      steps[++i].classList.add("active");
    }
  }, 450);
  return (ok = true) => {
    clearInterval(ticker);
    if (ok) steps.forEach((li) => { li.classList.remove("active"); li.classList.add("done"); });
  };
}

/** Read a label map (pixel value = object number, 0 = none). */
export async function loadLabels(src) {
  const img = await loadImage(src), W = img.naturalWidth, H = img.naturalHeight;
  const ctx = el("canvas", { width: W, height: H }).getContext("2d", { willReadFrequently: true });
  ctx.drawImage(img, 0, 0);
  const d = ctx.getImageData(0, 0, W, H).data, data = new Uint8Array(W * H);
  for (let i = 0; i < data.length; i++) data[i] = d[i * 4];
  return { data, W, H };
}

/** Mark the edge pixels (R thick) of every object; specks and pinholes smaller than G are left out. */
export function findOutline(L, W, H, R) {
  const out = new Uint8Array(W * H), G = R * 4;
  for (let y = 0, i = 0; y < H; y++) {
    for (let x = 0; x < W; x++, i++) {
      const id = L[i];
      if (!id) continue;
      const edge = (step, ahead, behind) => {
        if (ahead < G || L[i + step * G] === id || (behind >= G && L[i - step * G] !== id)) return false;
        for (let k = 1; k <= R; k++) if (L[i + step * k] !== id) return true;
        return false;
      };
      const r = W - 1 - x, b = H - 1 - y;
      if (edge(1, r, x) || edge(-1, x, r) || edge(W, b, y) || edge(-W, y, b)) out[i] = 1;
    }
  }
  return out;
}
