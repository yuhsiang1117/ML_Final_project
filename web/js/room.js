// Room assessment: the server cuts every object out of a room photo (YOLO-World + MobileSAM),
// analyses each one, and summarises the room. This module draws the segmentation overlay,
// lets the user tap objects (details) or empty spots (add a missed object), and renders the report.

import * as api from "./api.js";
import { createBabyView } from "./babyview.js";
import { revealResult } from "./motion.js";
import {
  $, $$, el, VIS, LEVEL_COLORS, MARK, CHROMA_TAG, formatAge, stageFor, toast, findingItem, renderStageStrip,
  renderColorList, renderSuggestionList, setLoadingSteps, runLoadingSteps, loadImage, toCanvas, wait,
} from "./ui.js";

const MAX_SIDE = 1600;
const CATEGORIES = ["紅", "黃", "綠", "藍", "紫"];
const CAT_HEX = { 紅: "#D7263D", 黃: "#F4C20D", 綠: "#2BA84A", 藍: "#1B6CA8", 紫: "#7A3CAA" };
const hexToRgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));

export function initRoom({ state, show, getConfig, setMock }) {
  const room = { image: null, work: null, points: [], result: null, labels: null, selected: null, mode: "level" };
  const baby = createBabyView($("#roomBaby"), getConfig);

  /* ───────── run analysis ───────── */

  async function start(src, revoke = false) {
    try {
      room.image = toCanvas(await loadImage(src), MAX_SIDE);
    } catch (e) {
      return toast(e.message);
    } finally {
      if (revoke) URL.revokeObjectURL(src);
    }
    room.points = [];
    room.selected = null;
    setLoadingSteps(["偵測家具與玩具", "切出每件物品", "分析每件物品的顏色", "整理房間報告"]);
    show("loading");
    const stop = runLoadingSteps();
    try {
      const [res] = await Promise.all([api.room(room.image, state.age, room.points, getConfig()), wait(1200)]);
      stop();
      await apply(res);
      history.replaceState({ screen: "room" }, "");
      show("room", false);
      revealResult($('[data-screen="room"]'));
    } catch (e) {
      stop(false);
      history.back();
      toast(e.message || "分析失敗，請再試一次");
    }
  }

  /** Re-run with the current taps (stays on the room screen). */
  async function rerun(message) {
    const status = $("#roomStatus");
    status.textContent = message;
    status.hidden = false;
    try {
      await apply(await api.room(room.image, state.age, room.points, getConfig()));
    } catch (e) {
      room.points.pop();
      toast(e.message);
    } finally {
      status.hidden = true;
    }
  }

  async function apply(res) {
    room.result = res;
    state.roomResult = res;
    setMock(!!res.mock);
    const W = res.width, H = res.height;
    if (res.labels) {
      room.labels = res.labels; // demo mode hands over the label map directly
    } else {
      const mapImg = await loadImage(res.label_map);
      const c = el("canvas", { width: W, height: H });
      const ctx = c.getContext("2d", { willReadFrequently: true });
      ctx.drawImage(mapImg, 0, 0);
      const d = ctx.getImageData(0, 0, W, H).data;
      room.labels = new Uint8Array(W * H);
      for (let i = 0; i < room.labels.length; i++) room.labels[i] = d[i * 4];
    }
    room.work = el("canvas", { width: W, height: H });
    room.work.getContext("2d").drawImage(room.image, 0, 0, W, H);
    if (room.selected && !res.objects.some((o) => o.id === room.selected)) room.selected = null;
    render();
  }

  /* ───────── overlay ───────── */

  function drawOverlay() {
    const res = room.result, W = res.width, H = res.height, L = room.labels;
    const cv = $("#roomCanvas");
    cv.width = W;
    cv.height = H;
    const ctx = cv.getContext("2d");
    ctx.drawImage(room.work, 0, 0);
    const img = ctx.getImageData(0, 0, W, H), d = img.data;
    const stage = stageFor(getConfig(), state.age);
    const tint = { 0: null };
    for (const o of res.objects) tint[o.id] = hexToRgb(LEVEL_COLORS[o.visibility[stage.id]]);
    const sel = room.selected, tintOn = room.mode === "level";

    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = y * W + x, id = L[i], p = i * 4;
        const edge = (x + 1 < W && L[i + 1] !== id) || (y + 1 < H && L[i + W] !== id);
        if (edge && (id || L[i + 1] || L[i + W])) {
          d[p] = d[p + 1] = d[p + 2] = 255;
          continue;
        }
        if (sel && id !== sel) {
          d[p] *= 0.4; d[p + 1] *= 0.4; d[p + 2] *= 0.4;
        } else if (tintOn && id) {
          const t = tint[id];
          d[p] = d[p] * 0.55 + t[0] * 0.45;
          d[p + 1] = d[p + 1] * 0.55 + t[1] * 0.45;
          d[p + 2] = d[p + 2] * 0.55 + t[2] * 0.45;
        }
      }
    }
    ctx.putImageData(img, 0, 0);

    const r = Math.max(W, H) / 48;
    ctx.font = `700 ${r * 1.1}px system-ui, sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (const o of res.objects) {
      const x = o.centroid[0] * W, y = o.centroid[1] * H;
      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fillStyle = LEVEL_COLORS[o.visibility[stage.id]];
      ctx.fill();
      ctx.lineWidth = r / 5;
      ctx.strokeStyle = "#fff";
      ctx.stroke();
      ctx.fillStyle = "#fff";
      ctx.fillText(String(o.id), x, y + r * 0.05);
    }
    for (const [px, py] of room.points) {
      ctx.beginPath();
      ctx.arc(px * W, py * H, r / 3, 0, Math.PI * 2);
      ctx.fillStyle = MARK;
      ctx.fill();
    }
  }

  function onTap(e) {
    if (!room.result) return;
    const cv = $("#roomCanvas"), rect = cv.getBoundingClientRect();
    const x = (e.clientX - rect.left) / rect.width, y = (e.clientY - rect.top) / rect.height;
    const W = room.result.width, H = room.result.height;
    const id = room.labels[Math.min(H - 1, Math.floor(y * H)) * W + Math.min(W - 1, Math.floor(x * W))];
    if (id) {
      select(id === room.selected ? null : id, true);
    } else {
      room.points.push([x, y]);
      rerun("切出你點選的物件…");
    }
  }

  function select(id, fromCanvas = false) {
    room.selected = id;
    drawOverlay();
    $$("#roomObjects details").forEach((d) => {
      const mine = Number(d.dataset.id) === id;
      d.classList.toggle("selected", mine);
      if (mine && fromCanvas) {
        d.open = true;
        d.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    });
  }

  /* ───────── report ───────── */

  function roomFindings(res, stage, cfg) {
    const objs = res.objects, r = res.room, out = [];
    if (!objs.length) {
      return [{ level: "info", text: "沒有偵測到物件。點一下照片上的家具或玩具，就能把它加入分析。" }];
    }
    const ruleFor = (...conds) => cfg.rules.find((x) => x.stage === stage.id && conds.includes(x.condition));

    if (r.low_chroma_share_objects >= 0.5) {
      const rule = ruleFor("low_chroma");
      out.push({
        level: "notice", title: "大部分物品是低彩度",
        text: `房間裡約 ${Math.round(r.low_chroma_share_objects * 100)}% 的物品面積屬於低彩度。${rule ? rule.text : ""}`,
        source: rule ? rule.source : "本工具量測",
      });
    }

    const present = CATEGORIES.filter((c) => (r.infant_categories[c] || 0) >= 0.02);
    if (state.age >= 3) {
      if (present.length < 3) {
        out.push({
          level: "notice", title: "寶寶能分類的色類偏少",
          text: `目前房間裡有${present.length ? `「${present.join("、")}」` : "的色類很少"}。嬰兒約 4–6 個月起會把顏色歸為紅、黃、綠、藍、紫五類，可補充其他色類的物品。`,
          source: "Skelton et al., 2022",
        });
      } else {
        out.push({ level: "positive", title: "色類豐富", text: `房間裡有 ${present.join("、")} 等 ${present.length} 個寶寶能分類的色類。`, source: "Skelton et al., 2022" });
      }
    } else if (r.vivid_share_objects < 0.2) {
      out.push({
        level: "notice", title: "鮮豔的大面積色彩較少",
        text: "新生兒對大面積、高彩度的顏色較容易產生反應；相較於藍色，對紅色的反應較明顯。",
        source: "Skelton et al., 2022",
      });
    } else {
      out.push({ level: "positive", title: "有大面積的鮮豔色彩", text: "新生兒對大面積、高彩度的顏色較容易產生反應。", source: "Skelton et al., 2022" });
    }

    const blend = objs.filter((o) => o.conditions.includes("low_bg_contrast") || o.conditions.includes("close_low_chroma"));
    if (blend.length) {
      const rule = ruleFor("low_bg_contrast", "close_low_chroma");
      out.push({
        level: "notice", title: `${blend.length} 件物品和周圍顏色相近`,
        text: `${blend.map((o) => `#${o.id} ${o.label}`).join("、")} 與周圍的色差與明暗對比都小，較不容易從環境中被區分出來。${rule ? rule.text : ""}`,
        source: rule ? rule.source : "本工具量測",
      });
    }
    return out;
  }

  function renderPalette(palette) {
    const bar = $("#roomPalette"), legend = $("#roomPaletteLegend");
    bar.innerHTML = "";
    legend.innerHTML = "";
    for (const p of palette) {
      bar.append(el("i", { style: `flex:${p.ratio};background:${p.hex}`, title: `${p.name} ${Math.round(p.ratio * 100)}%` }));
      legend.append(el("li", {},
        el("span", { class: "dot", style: `background:${p.hex}` }),
        `${p.name} ${Math.round(p.ratio * 100)}%`,
        el("span", { class: `chroma-tag ${p.chroma_level}` }, CHROMA_TAG[p.chroma_level])));
    }
  }

  function renderCategories(shares) {
    const row = $("#roomCats");
    row.innerHTML = "";
    for (const c of CATEGORIES) {
      const v = shares[c] || 0, on = v >= 0.02;
      row.append(el("li", { class: on ? "on" : "off", "aria-label": `${c}：${on ? `佔 ${Math.round(v * 100)}%` : "沒有"}` },
        el("span", { class: "cat-dot", style: on ? `background:${CAT_HEX[c]}` : `border-color:${CAT_HEX[c]}` }),
        el("b", {}, c), el("small", {}, on ? `${Math.round(v * 100)}%` : "無")));
    }
  }

  function objectThumb(o) {
    const res = room.result, W = res.width, H = res.height;
    const [bx, by, bw, bh] = o.bbox;
    const size = Math.min(Math.max(bw * W, bh * H) * 1.15, Math.max(W, H));
    const cx = (bx + bw / 2) * W, cy = (by + bh / 2) * H;
    const sx = Math.max(0, Math.min(W - size, cx - size / 2)), sy = Math.max(0, Math.min(H - size, cy - size / 2));
    const N = 96, cv = el("canvas", { width: N, height: N, class: "obj-thumb", "aria-hidden": "true" });
    const ctx = cv.getContext("2d");
    ctx.drawImage(room.work, sx, sy, size, size, 0, 0, N, N);
    const img = ctx.getImageData(0, 0, N, N), d = img.data;
    for (let y = 0; y < N; y++) {
      for (let x = 0; x < N; x++) {
        const px = Math.floor(sx + (x / N) * size), py = Math.floor(sy + (y / N) * size);
        if (px >= W || py >= H || room.labels[py * W + px] !== o.id) {
          const p = (y * N + x) * 4;
          d[p] = d[p] * 0.3 + 255 * 0.7; d[p + 1] = d[p + 1] * 0.3 + 255 * 0.7; d[p + 2] = d[p + 2] * 0.3 + 255 * 0.7;
        }
      }
    }
    ctx.putImageData(img, 0, 0);
    return cv;
  }

  function renderObjects(objs, stage, cfg) {
    const ul = $("#roomObjects");
    ul.innerHTML = "";
    $("#roomObjTitle").textContent = `物件（${objs.length}）`;
    for (const o of objs) {
      const lvl = o.visibility[stage.id];
      const rules = cfg.rules.filter((r) => r.stage === stage.id && o.conditions.includes(r.condition));
      const colors = el("ul", { class: "color-list" });
      renderColorList(colors, o.colors, state.age);
      const f = o.features;
      const det = el("details", { class: `obj lvl-${lvl}`, "data-id": String(o.id) },
        el("summary", {},
          el("span", { class: "obj-num" }, String(o.id)),
          objectThumb(o),
          el("div", { class: "obj-head" },
            el("b", {}, o.label),
            el("span", { class: "obj-level" }, el("i", { class: "vis-dot", "aria-hidden": "true" }), VIS[lvl].label),
            el("span", { class: "obj-swatches", "aria-hidden": "true" },
              ...o.colors.slice(0, 4).map((c) => el("i", { style: `background:${c.hex}` }))),
            o.source === "tap" && el("small", { class: "muted" }, "點選加入"))),
        el("div", { class: "obj-body" },
          colors,
          rules.length ? el("ul", { class: "findings" }, ...rules.map(findingItem)) : null,
          el("p", { class: "muted small" },
            `主要彩度 ${f.chroma_main.toFixed(1)}・與周圍色差 ΔE00 ${f.object_bg_delta_e.toFixed(1)}・亮度對比 ${f.contrast_ratio.toFixed(2)}:1・佔畫面 ${Math.round(f.area_ratio * 100)}%`)));
      det.addEventListener("toggle", () => {
        if (det.open) select(o.id);
        else if (room.selected === o.id) select(null);
      });
      ul.append(det);
    }
  }

  function render() {
    const res = room.result, cfg = getConfig(), stage = stageFor(cfg, state.age), r = res.room;
    const lvl = r.visibility[stage.id];
    $("#roomSummary").className = `panel verdict lvl-${lvl}`;
    $("#roomAge").textContent = `對 ${formatAge(state.age)}（${stage.label}）的孩子，這個房間`;
    $("#roomLevel span").textContent = `整體${VIS[lvl].label}`;
    const counts = $("#roomCounts");
    counts.innerHTML = "";
    for (const k of ["high", "mid", "low"]) {
      counts.append(el("span", { class: `count lvl-${k}` }, el("i", { "aria-hidden": "true" }), `${VIS[k].label} ${r.level_counts[k]} 件`));
    }
    const fl = $("#roomFindings");
    fl.innerHTML = "";
    roomFindings(res, stage, cfg).forEach((f) => fl.append(findingItem(f)));

    $("#roomHint").textContent = (res.mock ? "示範模式：物品是依顏色切出的色塊，不是辨識出來的物件。" : "") + (res.objects.length
      ? `找到 ${res.objects.length} 件物品。點物品看細節；沒被找到的物品，點一下照片上的位置即可加入。`
      : "沒有自動找到物品，點一下照片上的家具或玩具即可加入。");
    $("#roomClearPoints").hidden = !room.points.length;

    renderPalette(r.palette);
    renderCategories(r.infant_categories);
    $("#roomCatsCard").hidden = state.age < 3;
    renderStageStrip($("#roomStrip"), cfg.stages, r.visibility, stage.id);
    renderObjects(res.objects, stage, cfg);
    renderSuggestionList($("#roomSuggest"), res.suggestions);
    $("#roomSuggestCard").hidden = !res.suggestions.length;
    drawOverlay();
    baby.render(room.work, state.age);
  }

  /* ───────── wiring ───────── */

  const onFile = (e) => {
    const f = e.target.files?.[0];
    e.target.value = "";
    if (!f) return;
    if (!f.type.startsWith("image/")) return toast("請選擇照片檔");
    start(URL.createObjectURL(f), true);
  };
  $("#roomCamera").addEventListener("change", onFile);
  $("#roomAlbum").addEventListener("change", onFile);
  $$("[data-room-sample]").forEach((b) => b.addEventListener("click", () => start(b.dataset.roomSample)));
  $("#roomCanvas").addEventListener("click", onTap);
  $("#roomRescan").addEventListener("click", () => $("#roomCamera").click());
  $("#roomClearPoints").addEventListener("click", () => {
    room.points = [];
    rerun("重新分析…");
  });
  $$("#roomMode button").forEach((b) => b.addEventListener("click", () => {
    room.mode = b.dataset.mode;
    $$("#roomMode button").forEach((x) => x.setAttribute("aria-checked", String(x === b)));
    drawOverlay();
  }));
}
