// Room assessment: the server cuts every object out of a room photo (YOLO-World + MobileSAM),
// analyses each one, and summarises the room. This module draws the segmentation overlay,
// lets the user tap objects (details) or empty spots (add a missed object), and renders the report.

import * as api from "./api.js";
import { addTappedRegion, mergeRegions, outlineObject } from "./mock-room.js";
import { createBabyView } from "./babyview.js";
import { createOverlay, reducedMotion, revealResult } from "./motion.js";
import {
  $, $$, el, cssPx, VIS, LEVEL_COLORS, MARK, CHROMA_TAG, formatAge, stageFor, toast, findingItem, renderStageStrip,
  renderColorList, renderSuggestionList, setLoadingSteps, runLoadingSteps, loadImage, loadLabels, findOutline, toCanvas, wait,
} from "./ui.js";

const MAX_SIDE = 1600;
const CATEGORIES = ["紅", "黃", "綠", "藍", "紫"];
const CAT_HEX = { 紅: "#D7263D", 黃: "#F4C20D", 綠: "#2BA84A", 藍: "#1B6CA8", 紫: "#7A3CAA" };
const hexToRgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));

export function initRoom({ state, show, showLoading, getConfig, setMock }) {
  const room = { image: null, work: null, points: [], result: null, labels: null, selected: null, mode: "level", edits: [] };
  let adding = false;
  let vertices = null;
  let merging = null;
  const strokes = [];
  let pen = null;
  let frame = 0;
  const regionColors = ["#b52d64", "#0069b4", "#148059", "#a25300", "#7139bc", "#007b85",
    "#ae381f", "#4e6d1b", "#4352b6", "#966124", "#952e97", "#265b73"];
  const regionColor = (id) => regionColors[(id - 1) % regionColors.length];
  const baby = createBabyView($("#roomBaby"), getConfig);
  let roomRun = 0;
  function setMeasuring(active, message = "正在重新計算色彩與對比…") {
    const status = $("#roomStatus");
    if (active) status.textContent = message;
    status.hidden = !active;
    $(".room-edit").inert = active;
    $("#roomObjects").inert = active;
  }
  const box = $("#objSheet");
  const oneColumn = matchMedia("(max-width: 959px)");
  let restY = null; // where the page was before it made room for the sheet

  /* ───────── run analysis ───────── */

  async function start(src, revoke = false) {
    const run = ++roomRun;
    adding = false;
    setMeasuring(false);
    let image;
    try {
      image = toCanvas(await loadImage(src), MAX_SIDE);
    } catch (e) {
      return toast(e.message);
    } finally {
      if (revoke) URL.revokeObjectURL(src);
    }
    if (run !== roomRun) return;
    setLoadingSteps(["偵測家具與玩具", "切出每件物品", "分析每件物品的顏色", "整理房間報告"]);
    const stale = showLoading(image);
    const stop = runLoadingSteps();
    try {
      const [res] = await Promise.all([analyze(image, []), wait(1200)]);
      if (stale()) return stop(false);
      stop();
      room.selected = null;
      room.edits = [];
      merging = null;
      vertices = null;
      apply(res, image, []);
      history.replaceState({ ...history.state, screen: "room" }, "");
      show("room", false);
      revealResult($('[data-screen="room"]'));
    } catch (e) {
      stop(false);
      if (stale()) return;
      history.back();
      toast(e.message || "分析失敗，請再試一次");
    }
  }

  async function addPoint(x, y) {
    const run = ++roomRun;
    const image = room.image;
    setMeasuring(true, "切出你點選的物件…");
    try {
      const res = await analyze(image, [[x, y]]);
      if (run !== roomRun) return;
      if (res.width !== room.result.width || res.height !== room.result.height || !!res.mock !== !!room.result.mock) {
        throw new Error("分析模式已變更，請重新載入照片。");
      }
      const id = res.labels[Math.floor(y * res.height) * res.width + Math.floor(x * res.width)];
      const added = res.objects.find(o => o.id === id && o.source === "tap");
      if (!added) return toast("沒能切出這件物品，請改用「圈選物件」。");
      await commitEdit(addTappedRegion, { labels: res.labels, added }, [...room.points, [x, y]]);
    } catch (e) {
      if (run !== roomRun) return;
      toast(e.message);
    } finally {
      if (run === roomRun) setMeasuring(false);
    }
  }

  async function analyze(image, points) {
    const res = await api.room(image, state.age, points, getConfig());
    if (res.labels) return res; // demo mode hands over the label map directly
    ({ data: res.labels } = await loadLabels(res.label_map));
    return res;
  }

  function apply(res, image, points) {
    Object.assign(room, { image, points, result: res, labels: res.labels });
    state.roomResult = res;
    setMock(!!res.mock);
    const W = res.width, H = res.height;
    room.work = el("canvas", { width: W, height: H });
    room.work.getContext("2d").drawImage(room.image, 0, 0, W, H);
    room.selected = null;
    sheet.shut();
    render();
  }

  /* ───────── overlay ───────── */

  const outlines = new WeakMap(); // label map -> its outline, so a tap does not search every pixel again

  // Put the badge deep inside its own region, even for a ring or a merged sofa.
  // Two chamfer passes approximate distance to the nearest boundary in O(W*H).
  const badgeCache = new WeakMap();
  function badgeCenters(labels, W, H, objects) {
    if (badgeCache.has(labels)) return badgeCache.get(labels);
    const dist = new Uint16Array(labels.length);
    const centers = new Map();
    for (let i = 0; i < labels.length; i++) {
      const id = labels[i], x = i % W;
      if (!id) continue;
      if (!x || i < W || x === W - 1 || i >= labels.length - W ||
          labels[i - 1] !== id || labels[i + 1] !== id || labels[i - W] !== id || labels[i + W] !== id) continue;
      dist[i] = Math.min(dist[i - 1] + 3, dist[i - W] + 3, dist[i - W - 1] + 4, dist[i - W + 1] + 4);
    }
    for (let i = labels.length - 1; i >= 0; i--) {
      const id = labels[i];
      if (!id) continue;
      if (dist[i]) {
        dist[i] = Math.min(dist[i], dist[i + 1] + 3, dist[i + W] + 3, dist[i + W - 1] + 4, dist[i + W + 1] + 4);
      }
      const best = centers.get(id);
      if (best && dist[i] < best.depth) continue;
      const [cx, cy] = objects[id - 1].centroid;
      const x = i % W, y = Math.floor(i / W);
      const offset = (x - cx * W) ** 2 + (y - cy * H) ** 2;
      if (!best || dist[i] > best.depth || offset < best.offset) {
        centers.set(id, { x, y, depth: dist[i], offset });
      }
    }
    badgeCache.set(labels, centers);
    return centers;
  }

  function badgeRadius(cv) {
    return Math.max(Math.max(cv.width, cv.height) / 48, 11 * cssPx(cv));
  }

  function drawOverlay() {
    const res = room.result, W = res.width, H = res.height, L = room.labels;
    const cv = $("#roomCanvas");
    cv.width = W;
    cv.height = H;
    if (!cv.clientWidth) return;
    const ctx = cv.getContext("2d");
    ctx.drawImage(room.work, 0, 0);
    if (vertices) {
      drawPolygon(ctx, vertices, cssPx(cv));
      return;
    }
    const img = ctx.getImageData(0, 0, W, H), d = img.data;
    const stage = stageFor(getConfig(), state.age);
    const tint = { 0: null };
    const sel = room.selected;
    const regions = !!merging || room.mode === "regions";
    const focus = merging?.size ? merging : sel ? new Set([sel]) : null;
    for (const o of res.objects) {
      tint[o.id] = hexToRgb(regions ? regionColor(o.id) : LEVEL_COLORS[o.visibility[stage.id]]);
    }
    const R = Math.max(2, Math.round(Math.max(W, H) / 400)); // outline thickness
    const WHITE = [255, 255, 255];
    if (!outlines.has(L)) outlines.set(L, findOutline(L, W, H, R));
    const outline = outlines.get(L);

    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = y * W + x, id = L[i], p = i * 4;
        if (id) {
          if (outline[i]) { // object boundary
            const c = regions ? (focus && !focus.has(id) ? [45, 45, 45] : WHITE) : tint[id];
            d[p] = c[0]; d[p + 1] = c[1]; d[p + 2] = c[2];
            continue;
          }
        }
        if (regions && id && (!focus || focus.has(id))) {
          for (let j = 0; j < 3; j++) d[p + j] = d[p + j] * 0.48 + tint[id][j] * 0.52;
        }
        const dim = focus ? !focus.has(id) : !id;
        if (dim) {
          const k = focus ? 0.35 : 0.55;
          d[p] *= k; d[p + 1] *= k; d[p + 2] *= k;
        }
      }
    }
    ctx.putImageData(img, 0, 0);

    const badges = badgeCenters(L, W, H, res.objects);
    const r = badgeRadius(cv);
    ctx.font = `700 ${r * 1.1}px system-ui, sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (const o of res.objects) {
      const { x, y } = badges.get(o.id);
      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fillStyle = regions ? regionColor(o.id) : LEVEL_COLORS[o.visibility[stage.id]];
      ctx.fill();
      ctx.lineWidth = merging?.has(o.id) ? r / 3 : r / 5;
      ctx.strokeStyle = "#fff";
      ctx.stroke();
      ctx.fillStyle = "#fff";
      ctx.fillText(String(o.id), x, y + r * 0.05);
    }
    if (merging) return;
    for (const [px, py] of room.points) {
      ctx.beginPath();
      ctx.arc(px * W, py * H, r / 3, 0, Math.PI * 2);
      ctx.fillStyle = MARK;
      ctx.fill();
    }
  }

  function drawPolygon(ctx, points, scale) {
    const { width, height } = ctx.canvas;
    ctx.beginPath();
    for (const [x, y] of points) ctx.lineTo(x * width, y * height);
    if (points.length >= 3) {
      ctx.closePath();
      ctx.fillStyle = "rgba(0, 148, 173, .32)";
      ctx.fill("evenodd");
    }
    ctx.strokeStyle = "#123942";
    ctx.lineWidth = 4 * scale;
    ctx.stroke();
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 2 * scale;
    ctx.stroke();
    // Mark taps and the end of a stroke, keeping the freehand line visible.
    for (const i of new Set([...strokes, points.length - 1])) {
      if (i < 0) continue;
      const [x, y] = points[i];
      ctx.beginPath();
      ctx.arc(x * width, y * height, 4 * scale, 0, 2 * Math.PI);
      ctx.fillStyle = "#006e81";
      ctx.fill();
      ctx.stroke();
    }
  }

  function updateEditor() {
    const editing = !!vertices;
    const busy = adding || editing || !!merging;
    $("#tapActions").hidden = !adding;
    $("#roomCanvas").classList.toggle("adding", adding);
    $("#roomCanvas").classList.toggle("drawing", editing);
    if (!editing) {
      strokes.length = 0;
      pen = null;
      cancelAnimationFrame(frame);
      frame = 0;
    }
    $("#regionActions").hidden = busy;
    $("#mergeStart").disabled = room.result.objects.length < 2;
    $("#mergeActions").hidden = !merging;
    if (merging) {
      $("#mergeApply").disabled = merging.size < 2;
      $("#mergeSelection").textContent = merging.size
        ? [...merging].sort((a, b) => a - b).map(id => "#" + id).join("、")
        : "尚未選取";
    }
    $("#regionDrawing").hidden = !editing;
    $("#regionBack").disabled = !vertices?.length;
    $("#regionApply").disabled = !editing || vertices.length < 3;
    $("#regionUndo").hidden = busy || !room.edits.length;
    const mode = merging ? "regions" : room.mode;
    $$("#roomMode button").forEach((b) => {
      b.disabled = busy;
      b.tabIndex = b.dataset.mode === mode ? 0 : -1;
      b.setAttribute("aria-checked", String(b.dataset.mode === mode));
    });
    $("#regionHint").textContent = editing
      ? "沿物件邊緣拖曳或逐點圈選，圈內會合成一件。"
      : merging ? "點照片或清單選取至少兩區，再點一次取消選取。"
      : adding ? ""
      : room.edits.length ? ""
      : !room.result.objects.length ? "請先按「單擊補選」或「圈選物件」。"
      : "";
  }

  function spotAt(e) {
    const rect = $("#roomCanvas").getBoundingClientRect();
    const x = (e.clientX - rect.left) / rect.width, y = (e.clientY - rect.top) / rect.height;
    const W = room.result.width, H = room.result.height;
    const inside = x >= 0 && x < 1 && y >= 0 && y < 1;
    if (!inside) return { x, y, id: 0 };
    // Hit the actual pixel when adding, even if a nearby number overlaps it.
    if (!vertices && !adding) {
      const badges = badgeCenters(room.labels, W, H, room.result.objects);
      const radius = badgeRadius($("#roomCanvas"));
      for (const [id, center] of badges) {
        if (Math.hypot(center.x - x * W, center.y - y * H) <= radius) return { x, y, id };
      }
    }
    return { x, y, id: room.labels[Math.floor(y * H) * W + Math.floor(x * W)] };
  }

  function beginStroke(e) {
    if (!vertices || pen || !e.isPrimary || e.button !== 0) return;
    const canvas = e.currentTarget;
    canvas.setPointerCapture(e.pointerId);
    pen = { id: e.pointerId, rect: canvas.getBoundingClientRect() };
    strokes.push(vertices.length);
    trace(e);
  }

  function trace(e) {
    if (pen?.id !== e.pointerId) return;
    const { left, top, width, height } = pen.rect;
    const x = Math.max(0, Math.min(1, (e.clientX - left) / width));
    const y = Math.max(0, Math.min(1, (e.clientY - top) / height));
    const last = vertices.at(-1);
    if (last && Math.hypot((last[0] - x) * width, (last[1] - y) * height) < 4) return;
    vertices.push([x, y]);
    if (!frame) frame = requestAnimationFrame(() => {
      frame = 0;
      drawOverlay();
    });
  }

  function endStroke(e) {
    if (pen?.id !== e.pointerId) return;
    if (e.type === "pointerup") trace(e);
    else vertices.length = strokes.pop();
    pen = null;
    if (strokes.at(-1) === vertices.length) strokes.pop();
    updateEditor();
    drawOverlay();
  }

  function onTap(e) {
    if (!room.result) return;
    if (!$("#roomStatus").hidden) return;
    const { x, y, id } = spotAt(e);
    if (vertices) {
      // Physical clicks have already been handled by the pointer events.
      if (e.detail || pen) return;
      strokes.push(vertices.length);
      vertices.push([x, y]);
      updateEditor();
      drawOverlay();
      return;
    }
    if (merging) {
      if (id) toggleRegion(id);
      return;
    }
    if (adding) {
      if (id) return toast("這裡已有分區。請點未標記的物品，或取消後用「圈選物件」拆分。");
      setAdding(false);
      addPoint(x, y);
      return;
    }
    if (id) select(id === room.selected && !oneColumn.matches ? null : id, true);
    else select(null);
  }

  function select(id, fromCanvas = false) {
    room.selected = id;
    drawOverlay();
    $$("#roomObjects details").forEach((d) => {
      const mine = Number(d.dataset.id) === id;
      d.classList.toggle("selected", mine);
      if (mine && fromCanvas && !oneColumn.matches) {
        d.open = true;
        d.scrollIntoView({ behavior: "smooth", block: "nearest" });
      }
    });
    if (id && fromCanvas && oneColumn.matches) openSheet(room.result.objects.find((o) => o.id === id));
  }

  /* ───────── object sheet (one-column screens) ───────── */

  const glideTo = (top) => window.scrollTo({ top, behavior: reducedMotion.matches ? "instant" : "smooth" });

  function settle() {
    select(null);
    if (restY !== null) glideTo(restY);
    restY = null;
  }

  const sheet = createOverlay(box, { translate: "0 100%" }, {
    ms: 320,
    onLeave: settle,
    onOutside(e) {
      const { id } = spotAt(e);
      if (id && id !== room.selected) select(id, true);
      else sheet.close();
    },
  });

  function openSheet(o) {
    const cfg = getConfig(), stage = stageFor(cfg, state.age);
    box.className = `obj-sheet lvl-${o.visibility[stage.id]}`;
    $(".obj-top", box).replaceChildren(...sheetHead(o, stage));
    $(".obj-body", box).replaceWith(sheetBody(o, stage, cfg));
    if (box.open) return;
    sheet.open();
    const photo = $("#roomCanvas").getBoundingClientRect();
    const hidden = photo.bottom + 12 - (window.innerHeight - box.offsetHeight);
    const covered = Math.min(hidden, photo.top + o.bbox[1] * photo.height - 72); // the object stays below the top buttons
    if (covered <= 0) return;
    restY = window.scrollY;
    glideTo(restY + covered);
  }

  function initSheet() {
    let drag = null;
    const grip = $(".obj-top", box);
    grip.addEventListener("pointerdown", (e) => {
      if (drag) return;
      drag = { y: e.clientY, at: e.timeStamp, by: 0 };
      grip.setPointerCapture(e.pointerId);
      box.style.transition = "none";
    });
    grip.addEventListener("pointermove", (e) => {
      if (!drag) return;
      drag.by = Math.max(0, e.clientY - drag.y);
      box.style.translate = `0 ${drag.by}px`;
    });
    const drop = (e) => {
      if (!drag) return;
      const flick = drag.by > 24 && drag.by / (e.timeStamp - drag.at) > .4;
      box.style.transition = "";
      if (drag.by > 100 || flick) sheet.close();
      else box.style.translate = "";
      drag = null;
    };
    grip.addEventListener("pointerup", drop);
    grip.addEventListener("pointercancel", drop);
  }

  /* ───────── report ───────── */

  function roomFindings(res, stage, cfg) {
    const objs = res.objects, r = res.room, out = [];
    if (!objs.length) {
      return [{ level: "info", text: "請先按「單擊補選」或「圈選物件」。" }];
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

    const blend = objs.filter((o) => o.visibility[stage.id] !== "high"
      && (o.conditions.includes("low_bg_contrast") || o.conditions.includes("close_low_chroma")));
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
      bar.append(el("i", { style: `flex:${p.ratio * 100};background:${p.hex}`, title: `${p.name} ${Math.round(p.ratio * 100)}%` }));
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

  function objectThumb(o, N = 96) {
    const res = room.result, W = res.width, H = res.height;
    const [bx, by, bw, bh] = o.bbox;
    const size = Math.min(Math.max(bw * W, bh * H) * 1.15, Math.max(W, H));
    const cx = (bx + bw / 2) * W, cy = (by + bh / 2) * H;
    const sx = Math.max(0, Math.min(W - size, cx - size / 2)), sy = Math.max(0, Math.min(H - size, cy - size / 2));
    const cv = el("canvas", { width: N, height: N, class: "obj-thumb", "aria-hidden": "true" });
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

  function objectHead(o, stage) {
    return [
      el("span", { class: "obj-num", style: merging || room.mode === "regions" ? `--region-color:${regionColor(o.id)}` : "" }, String(o.id)),
      objectThumb(o),
      el("div", { class: "obj-head" },
        el("b", {}, o.label),
        el("span", { class: "obj-level" }, el("i", { class: "vis-dot", "aria-hidden": "true" }), VIS[o.visibility[stage.id]].label),
        el("span", { class: "obj-swatches", "aria-hidden": "true" },
          ...o.colors.slice(0, 4).map((c) => el("i", { style: `background:${c.hex}` }))),
        o.source === "tap" && el("small", { class: "muted" }, "點選加入"),
        o.source === "manual" && el("small", { class: "muted" }, "手動圈選"),
        o.source === "merged" && el("small", { class: "muted" }, "已合併")),
    ];
  }

  function sheetHead(o, stage) {
    return [
      objectThumb(o, 264),
      el("div", {},
        el("small", {}, `${formatAge(state.age)}寶寶看「${o.label}」`),
        el("strong", { class: "vis-level" }, el("i", { class: "vis-dot", "aria-hidden": "true" }), VIS[o.visibility[stage.id]].label)),
    ];
  }

  function sheetBody(o, stage, cfg) {
    return el("div", { class: "obj-body" },
      el("p", {}, VIS[o.visibility[stage.id]].hint),
      el("ul", { class: "sheet-colors" }, ...o.colors.filter((c) => c.ratio >= .05).map((c) =>
        el("li", { style: `--c:${c.hex};--f:${c.ratio * 100}` }, el("b", {}, c.name), el("small", {}, `${Math.round(c.ratio * 100)}%`)))),
      el("details", { class: "disclosure" }, el("summary", {}, "詳細數據"), ...objectBody(o, stage, cfg).childNodes));
  }

  function objectBody(o, stage, cfg) {
    const rules = cfg.rules.filter((r) => r.stage === stage.id && o.conditions.includes(r.condition));
    const colors = el("ul", { class: "color-list" });
    renderColorList(colors, o.colors, state.age);
    const f = o.features;
    return el("div", { class: "obj-body" },
      colors,
      rules.length ? el("ul", { class: "findings" }, ...rules.map(findingItem)) : null,
      el("p", { class: "muted small" },
        `主要彩度 ${f.chroma_main.toFixed(1)}・與周圍色差 ΔE00 ${f.object_bg_delta_e.toFixed(1)}・亮度對比 ${f.contrast_ratio.toFixed(2)}:1・佔畫面 ${Math.round(f.area_ratio * 100)}%`));
  }

  function renderObjects(objs, stage, cfg) {
    const ul = $("#roomObjects");
    ul.innerHTML = "";
    $("#roomObjTitle").textContent = `物件（${objs.length}）`;
    for (const o of objs) {
      if (merging) {
        const choice = el("button", { type: "button", class: "obj merge-choice", "data-id": o.id,
          "aria-pressed": String(merging.has(o.id)) }, ...objectHead(o, stage));
        choice.addEventListener("click", () => toggleRegion(o.id));
        ul.append(choice);
        continue;
      }
      const det = el("details", { class: `obj lvl-${o.visibility[stage.id]}`, "data-id": String(o.id) },
        el("summary", {}, ...objectHead(o, stage)), objectBody(o, stage, cfg));
      det.addEventListener("toggle", () => {
        if (!det.isConnected) return;
        if (det.open) select(o.id);
        else if (room.selected === o.id) select(null);
      });
      ul.append(det);
    }
  }

  function render() {
    room.age = state.age;
    const res = room.result, cfg = getConfig(), stage = stageFor(cfg, state.age), r = res.room;
    const lvl = r.visibility[stage.id];
    $("#roomSummary").className = `panel verdict lvl-${lvl}`;
    $("#roomAge").textContent = `對 ${formatAge(state.age)}（${stage.label}）的孩子，這個房間`;
    $("#roomLevel span").textContent = `整體${VIS[lvl].label}`;
    const counts = $("#roomCounts");
    const levels = res.objects.map((o) => o.visibility[stage.id]);
    counts.innerHTML = "";
    for (const k of ["high", "mid", "low"]) {
      counts.append(el("span", { class: `count lvl-${k}` }, el("i", { "aria-hidden": "true" }), `${VIS[k].label} ${levels.filter((v) => v === k).length} 件`));
    }
    const fl = $("#roomFindings");
    fl.innerHTML = "";
    roomFindings(res, stage, cfg).forEach((f) => fl.append(findingItem(f)));

    const count = res.objects.length;
    $("#roomHint").textContent = `找到 ${count} 件物品`;
    updateEditor();

    renderPalette(r.palette);
    renderCategories(r.infant_categories);
    $("#roomCatsCard").hidden = state.age < 3;
    renderStageStrip($("#roomStrip"), cfg.stages, r.visibility, stage.id);
    renderObjects(res.objects, stage, cfg);
    renderSuggestionList($("#roomSuggest"), res.suggestions);
    $("#roomSuggestCard").hidden = !res.suggestions.length;
    drawOverlay();
    baby.render(room.work, state.age);
    resetAdvice();
  }

  /* ───────── AI advice (VLM container) ───────── */

  let adviceInfo = null; // /api/advice/health result, or null when the service is not running

  async function refreshAdviceInfo() {
    adviceInfo = await api.adviceHealth();
    const card = $("#roomAdviceCard");
    card.hidden = !adviceInfo;
    if (!adviceInfo) return;
    $("#adviceMode").textContent = adviceInfo.mode === "agy" ? "Gemini" : "本地模型";
    $("#adviceNotice").textContent = adviceInfo.external
      ? "按下後，這張照片和分析結果會傳送到 Google Gemini 產生建議。AI 建議僅供參考，可能有錯誤。"
      : "由伺服器上的視覺語言模型產生，照片不會傳到外部。AI 建議僅供參考，可能有錯誤。";
    if (adviceInfo.error && !adviceInfo.loading) {
      setAdviceStatus(`AI 建議目前無法使用：${adviceInfo.error}`);
      $("#adviceBtn").disabled = true;
    } else if (!adviceInfo.ready) {
      setAdviceStatus("模型載入中，第一次可能需要幾分鐘…");
    }
  }

  function setAdviceStatus(text) {
    const s = $("#adviceStatus");
    s.textContent = text || "";
    s.hidden = !text;
  }

  /** Compact, measured facts for the model (colour judgments come from our CIELAB analysis). */
  function adviceContext() {
    const res = room.result, cfg = getConfig(), st = stageFor(cfg, state.age), r = res.room;
    const present = CATEGORIES.filter((c) => (r.infant_categories[c] || 0) >= 0.02);
    return {
      age: formatAge(state.age),
      stage: { label: st.label, title: st.title, summary: st.summary, example: st.example },
      room: {
        level: VIS[r.visibility[st.id]].label,
        low_chroma_share: r.low_chroma_share_objects,
        categories_present: present,
        categories_missing: CATEGORIES.filter((c) => !present.includes(c)),
        palette: r.palette.map((p) => `${p.name} ${Math.round(p.ratio * 100)}%（${CHROMA_TAG[p.chroma_level]}）`),
      },
      objects: res.objects.map((o) => ({
        id: o.id,
        label: o.label,
        level: VIS[o.visibility[st.id]].label,
        colors: o.colors.slice(0, 4).map((c) => `${c.name}（${CHROMA_TAG[c.chroma_level]}）`),
        notes: o.conditions.map((c) => cfg.conditions[c]).filter(Boolean),
      })),
      rules: cfg.rules.filter((x) => x.stage === st.id).map(({ title, text, source }) => ({ title, text, source })),
    };
  }

  function resetAdvice() {
    $("#adviceResult").hidden = true;
    $("#adviceBtn").hidden = false;
    $("#adviceBtn").disabled = !!(adviceInfo?.error && !adviceInfo?.loading);
    $("#adviceBtn").textContent = "產生建議";
    if (adviceInfo && !adviceInfo.error) setAdviceStatus("");
  }

  async function runAdvice() {
    const btn = $("#adviceBtn");
    btn.disabled = true;
    const started = Date.now();
    const tick = setInterval(() => {
      setAdviceStatus(`AI 正在看你的房間…（${Math.round((Date.now() - started) / 1000)} 秒）`);
    }, 1000);
    setAdviceStatus("AI 正在看你的房間…");
    try {
      const a = await api.advice(room.work, adviceContext());
      renderAdvice(a);
      setAdviceStatus("");
      btn.textContent = "重新產生";
    } catch (e) {
      setAdviceStatus(e.message);
      refreshAdviceInfo();
    } finally {
      clearInterval(tick);
      btn.disabled = false;
    }
  }

  function objectChips(ids) {
    const objs = room.result.objects;
    return ids.map((id) => objs.find((o) => o.id === id)).filter(Boolean).map((o) => {
      const b = el("button", { class: "obj-chip", type: "button" }, `#${o.id} ${o.label}`);
      b.addEventListener("click", () => {
        select(o.id, true);
        if (!oneColumn.matches) $("#roomCanvas").scrollIntoView({ behavior: "smooth", block: "center" });
      });
      return b;
    });
  }

  function renderAdvice(a) {
    $("#adviceSummary").textContent = a.summary;
    const sl = $("#adviceSuggestions");
    sl.innerHTML = "";
    for (const s of a.suggestions) {
      sl.append(el("li", {}, el("b", {}, s.title), el("p", {}, s.detail),
        s.objects?.length ? el("div", { class: "obj-chips" }, ...objectChips(s.objects)) : null));
    }
    const al = $("#adviceActivities");
    al.innerHTML = "";
    for (const act of a.activities) al.append(el("li", {}, el("b", {}, act.title), el("p", {}, act.detail)));
    $("#adviceActivitiesWrap").hidden = !a.activities.length;
    $("#adviceMeta").textContent = `${a.mode === "agy" ? "Gemini（Antigravity CLI）" : a.model}・${a.elapsed_s} 秒`
      + (a.format_ok ? "" : "・模型沒有照格式回答，以上為原始內容");
    $("#adviceResult").hidden = false;
  }

  /* ───────── wiring ───────── */

  initSheet();
  refreshAdviceInfo();
  $("#adviceBtn").addEventListener("click", runAdvice);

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
  function toggleRegion(id) {
    if (merging.has(id)) merging.delete(id);
    else merging.add(id);
    $(`#roomObjects [data-id="${id}"]`).setAttribute("aria-pressed", String(merging.has(id)));
    updateEditor();
    drawOverlay();
  }

  function setMergeMode(active) {
    room.selected = null;
    merging = active ? new Set() : null;
    const cfg = getConfig();
    renderObjects(room.result.objects, stageFor(cfg, state.age), cfg);
    updateEditor();
    drawOverlay();
  }

  function setAdding(active) {
    adding = active;
    select(null);
    updateEditor();
    if (active) $("#tapCancel").focus({ preventScroll: true });
  }

  $("#tapStart").addEventListener("click", () => {
    if ($("#roomStatus").hidden) setAdding(true);
  });
  $("#tapCancel").addEventListener("click", () => {
    setAdding(false);
    $("#tapStart").focus({ preventScroll: true });
  });
  document.addEventListener("keydown", (e) => {
    if (adding && e.key === "Escape") $("#tapCancel").click();
  });
  $("#mergeStart").addEventListener("click", () => {
    if ($("#roomStatus").hidden) setMergeMode(true);
  });
  $("#mergeCancel").addEventListener("click", () => setMergeMode(false));
  $("#mergeApply").addEventListener("click", () => {
    if (merging?.size >= 2) commitEdit(mergeRegions, merging);
  });
  $("#regionStart").addEventListener("click", () => {
    if (!$("#roomStatus").hidden) return;
    select(null);
    vertices = [];
    updateEditor();
    drawOverlay();
  });
  $("#regionBack").addEventListener("click", () => {
    if (pen) return;
    vertices.length = strokes.pop();
    updateEditor();
    drawOverlay();
  });
  $("#regionCancel").addEventListener("click", () => {
    vertices = null;
    updateEditor();
    drawOverlay();
  });
  $("#regionApply").addEventListener("click", () => {
    if (!pen) commitEdit(outlineObject, vertices);
  });

  async function commitEdit(edit, selection, points = room.points) {
    const status = $("#roomStatus");
    if (!status.hidden && edit !== addTappedRegion) return;
    const run = ++roomRun;
    try {
      let next = edit(room.work, room.result, selection, state.age, getConfig());
      if (!room.result.mock) {
        if (!room.result.originalUpload || typeof api.remeasureRoom !== "function") {
          throw new Error("網頁版本已更新，請重新整理後再載入照片。");
        }
        setMeasuring(true);
        next = await api.remeasureRoom(room.result.originalUpload, next, state.age);
        if (run !== roomRun) return;
      }
      // Keep the original and nine recent results to bound memory on phones.
      const history = [...room.edits, { result: room.result, mode: room.mode, points: room.points }];
      if (history.length > 10) history.splice(1, 1);
      room.edits = history;
      vertices = null;
      merging = null;
      room.mode = "regions";
      apply(next, room.image, points);
    } catch (error) {
      if (run === roomRun) toast(error.message);
    } finally {
      if (run === roomRun) setMeasuring(false);
    }
  }
  $("#regionUndo").addEventListener("click", () => {
    const previous = room.edits.at(-1);
    room.edits = room.edits.slice(0, -1);
    room.mode = previous.mode;
    apply(previous.result, room.image, previous.points);
  });
  const canvas = $("#roomCanvas");
  canvas.addEventListener("pointerdown", beginStroke);
  canvas.addEventListener("pointermove", trace);
  canvas.addEventListener("pointerup", endStroke);
  canvas.addEventListener("pointercancel", endStroke);
  canvas.addEventListener("lostpointercapture", endStroke);
  canvas.addEventListener("click", onTap);
  new ResizeObserver(() => room.result && drawOverlay()).observe($("#roomCanvas"));
  $("#roomRescan").addEventListener("click", () => $("#roomCamera").click());
  const modes = $$("#roomMode button");
  $("#roomMode").addEventListener("keydown", (event) => {
    const step = { ArrowLeft: -1, ArrowUp: -1, ArrowRight: 1, ArrowDown: 1 }[event.key];
    if (!step) return;
    event.preventDefault();
    const next = modes[(modes.indexOf(event.target) + step + modes.length) % modes.length];
    next.focus();
    next.click();
  });
  modes.forEach((b) => b.addEventListener("click", () => {
    room.mode = b.dataset.mode;
    updateEditor();
    drawOverlay();
    $$("#roomObjects details").forEach((d) => {
      $(".obj-num", d).style.setProperty("--region-color", room.mode === "regions" ? regionColor(+d.dataset.id) : "");
    });
  }));

  let ageTimer;

  return {
    start,
    ageChanged() {
      clearTimeout(ageTimer);
      ageTimer = setTimeout(render, 150);
    },
    save() {
      roomRun++;
      setMeasuring(false);
      if (adding) setAdding(false);
      if (merging) setMergeMode(false);
      if (vertices) $("#regionCancel").click();
      restY = room.selected = null;
      sheet.shut();
      return { ...room };
    },
    load(saved) {
      if (saved.result === room.result && room.age === state.age) return;
      Object.assign(room, saved);
      setMock(!!room.result.mock);
      state.roomResult = room.result;
      render();
    },
  };
}
