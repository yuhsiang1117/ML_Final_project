// API layer. Calls the FastAPI backend; when an endpoint is not implemented yet
// (404/405/501) it falls back to the in-browser demo (mock.js, mock-room.js) and flags `mock: true`.
// The same happens for one request when Caddy is up but the API is not (502/503/504: the container
// is starting, reloading or stopped); the next request tries the server again.
// Add ?demo to the page URL to force the demo even when the server is up (e.g. for a presentation).
//
// ── API contract (app/main.py; /api/babyview not implemented yet) ────────
// POST /api/detect     form: image(jpeg)
//   → { boxes: [{ x, y, w, h, label, score }] }            (x,y,w,h normalised 0–1)
// POST /api/outlines   form: image(jpeg), boxes(JSON, from /api/detect)
//   → { label_map: "data:image/png;base64,…" }             (pixel value = position in boxes from 1, 0 = none)
// POST /api/analyze    form: image(jpeg), age_months(int), selection(JSON)
//   selection = { type: "point", x, y } | { type: "box", x, y, w, h }
//   → { conditions: ["low_chroma", "blue", ...],      // keys of stages.json "conditions"
//       visibility: { "<stage id>": "high"|"mid"|"low", ... },   // every stage in stages.json
//       colors: [{ hex, name, ratio, lab: [L,a,b],
//                  chroma_level: "low"|"mid"|"high", infant_category: "紅"|"黃"|"綠"|"藍"|"紫"|null }],
//       features: { chroma_main /* 80th-percentile chroma */, chroma_mean, chroma_p90, high_chroma_ratio, n_colors,
//                   object_bg_delta_e, contrast_ratio, area_ratio },
//       suggestions: [{ hex, name, pattern? }],
//       mask: { type: "png", data: "data:image/png;base64,...", x, y, w, h /* bbox, normalised */ } | selection }
//   The reminder cards are composed in the UI from `conditions` + stages.json "rules",
//   so wording stays editable by the education team in one file.
// POST /api/babyview   form: image(jpeg), age_months(int)  → image/jpeg
//   (parameters: stages.json "babyview"; see mock.js babyViewMock for the reference model)

import { loadNameModel } from "./color.js";
import { analyzeMock, babyViewMock } from "./mock.js";
import { roomMock } from "./mock-room.js";

class NotImplemented extends Error {}

const FORCE_DEMO = new URLSearchParams(location.search).has("demo");

// endpoints that answered 404/405/501 — skipped for the rest of the page session
const missing = new Set();

async function post(path, form) {
  if (FORCE_DEMO || missing.has(path)) throw new NotImplemented(path);
  let r;
  try {
    r = await fetch(path, { method: "POST", body: form });
  } catch (e) {
    throw new NotImplemented(String(e)); // no server reachable → demo mode
  }
  if ([404, 405, 501].includes(r.status)) {
    missing.add(path);
    throw new NotImplemented(`${path} ${r.status}`);
  }
  // gateway errors are temporary: demo for this request only, not added to `missing`
  if ([502, 503, 504].includes(r.status)) throw new NotImplemented(`${path} ${r.status}`);
  if (!r.ok) {
    let msg = `${r.status}`;
    try { msg = (await r.json()).detail || msg; } catch {}
    throw new Error(`伺服器錯誤：${msg}`);
  }
  return r;
}

function canvasToBlob(canvas, maxSide = 1600) {
  const s = Math.min(1, maxSide / Math.max(canvas.width, canvas.height));
  let c = canvas;
  if (s < 1) {
    c = document.createElement("canvas");
    c.width = Math.round(canvas.width * s);
    c.height = Math.round(canvas.height * s);
    c.getContext("2d").drawImage(canvas, 0, 0, c.width, c.height);
  }
  return new Promise((res) => c.toBlob(res, "image/jpeg", 0.92));
}

export async function health() {
  if (FORCE_DEMO) return null;
  try {
    const r = await fetch("/api/health");
    return r.ok ? await r.json() : null;
  } catch {
    return null;
  }
}

export async function detect(canvas) {
  const form = new FormData();
  form.append("image", await canvasToBlob(canvas), "photo.jpg");
  try {
    const r = await post("/api/detect", form);
    return { ...(await r.json()), mock: false };
  } catch (e) {
    if (e instanceof NotImplemented) return { boxes: [], mock: true };
    throw e;
  }
}

/** The cut-out shapes of detected boxes, or null when the server cannot make them. */
export async function outlines(canvas, boxes) {
  const form = new FormData();
  form.append("image", await canvasToBlob(canvas), "photo.jpg");
  form.append("boxes", JSON.stringify(boxes));
  try {
    return await (await post("/api/outlines", form)).json();
  } catch {
    return null;
  }
}

export async function analyze(canvas, selection, age, config) {
  const form = new FormData();
  form.append("image", await canvasToBlob(canvas), "photo.jpg");
  form.append("age_months", String(age));
  form.append("selection", JSON.stringify(selection));
  try {
    const r = await post("/api/analyze", form);
    return { ...(await r.json()), mock: false };
  } catch (e) {
    if (e instanceof NotImplemented) await loadNameModel();
    if (e instanceof NotImplemented) return analyzeMock(canvas, selection, age, config);
    throw e;
  }
}

/**
 * Room assessment (server: YOLO-World + MobileSAM on a GPU). Without the server, mock-room.js
 * segments the photo by colour in the browser and returns the same shape, with `labels`
 * (Uint8Array, W×H) in place of `label_map` and `mock: true`.
 * POST /api/room  form: image(jpeg), age_months(int), points(JSON [[x,y],…] normalised taps)
 *   → { width, height, label_map: "data:image/png;base64,…" (pixel value = object id, 0 = none),
 *       objects: [{ id, label, source: "detected"|"tap", score, bbox, centroid,
 *                   colors, features, conditions, visibility }],   // same shapes as /api/analyze
 *       room: { n_objects, object_coverage, low_chroma_share_image, low_chroma_share_objects,
 *               vivid_share_objects, infant_categories: {紅: share, …}, palette: [colour],
 *               visibility: {stage: level}, level_counts: {low, mid, high} },
 *       suggestions: [{ hex, name, category?, pattern? }] }
 */
export async function room(canvas, age, points, config) {
  const form = new FormData();
  form.append("image", await canvasToBlob(canvas), "room.jpg");
  form.append("age_months", String(age));
  form.append("points", JSON.stringify(points));
  try {
    const result = await (await post("/api/room", form)).json();
    // Keep the exact bytes used by the first analysis, avoiding JPEG re-encoding.
    result.originalUpload = form.get("image");
    return result;
  } catch (e) {
    if (e instanceof NotImplemented) await loadNameModel();
    if (e instanceof NotImplemented) return roomMock(canvas, age, points, config);
    throw e;
  }
}

// Never switch an existing backend assessment to demo measurements on failure.
export async function remeasureRoom(originalUpload, edit, age) {
  const form = new FormData();
  form.append("image", originalUpload, "room.jpg");
  form.append("labels", new Blob([edit.labels]), "labels.bin");
  form.append("objects", JSON.stringify(edit.objects));
  form.append("age_months", String(age));
  try {
    const response = await post("/api/room/remeasure", form);
    return { ...(await response.json()), originalUpload, labels: edit.labels };
  } catch (error) {
    if (error instanceof NotImplemented) throw new Error("暫時無法連線到後端，請稍後重試。");
    throw error;
  }
}

/** VLM advice service status: { mode: "local"|"agy", model, ready, loading, error, external } or null. */
export async function adviceHealth() {
  try {
    const r = await fetch("/api/advice/health", { cache: "no-store" });
    return r.ok ? await r.json() : null;
  } catch {
    return null;
  }
}

/**
 * POST /api/advice  form: image(jpeg), context(JSON summary of the room analysis)
 *   → { mode, model, summary, suggestions: [{title, detail, objects: [id]}],
 *       activities: [{title, detail}], format_ok, elapsed_s }
 */
export async function advice(canvas, context) {
  const form = new FormData();
  form.append("image", await canvasToBlob(canvas), "room.jpg");
  form.append("context", JSON.stringify(context));
  let r;
  try {
    r = await fetch("/api/advice", { method: "POST", body: form });
  } catch {
    throw new Error("連不到 AI 建議服務。");
  }
  if (!r.ok) {
    let msg = `${r.status}`;
    try { msg = (await r.json()).detail || msg; } catch {}
    throw new Error(`AI 建議失敗：${msg}`);
  }
  return r.json();
}

/**
 * POST /api/advice/object  form: image(jpeg), context(JSON summary of single-object analysis + similar records)
 *   → { mode, model, summary, explanation, tips: [str], activity: {title, detail}|null, format_ok, elapsed_s }
 */
export async function objectAdvice(canvas, context) {
  const form = new FormData();
  form.append("image", await canvasToBlob(canvas, 1024), "object.jpg");
  form.append("context", JSON.stringify(context));
  let r;
  try {
    r = await fetch("/api/advice/object", { method: "POST", body: form });
  } catch {
    throw new Error("連不到 AI 解說服務。");
  }
  if (!r.ok) {
    let msg = `${r.status}`;
    try { msg = (await r.json()).detail || msg; } catch {}
    throw new Error(`AI 解說失敗：${msg}`);
  }
  return r.json();
}

export async function babyView(canvas, age, config, outCanvas) {
  const form = new FormData();
  form.append("image", await canvasToBlob(canvas), "photo.jpg");
  form.append("age_months", String(age));
  try {
    const r = await post("/api/babyview", form);
    const bmp = await createImageBitmap(await r.blob());
    outCanvas.width = canvas.width;
    outCanvas.height = canvas.height;
    outCanvas.getContext("2d").drawImage(bmp, 0, 0, canvas.width, canvas.height);
    return { mock: false };
  } catch (e) {
    if (e instanceof NotImplemented) {
      babyViewMock(canvas, age, config.babyview, outCanvas);
      return { mock: true };
    }
    throw e;
  }
}

/** One parenting question, answered only from the research notes. */
export async function ask(question, age) {
  let r;
  try {
    r = await fetch("/api/advice/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, age_months: Math.round(age) }),
    });
  } catch {
    throw new Error("連不到問答服務，請稍後再試。");
  }
  if (!r.ok) {
    let msg = `${r.status}`;
    try { msg = (await r.json()).detail || msg; } catch {}
    throw new Error(`沒辦法回答：${msg}`);
  }
  return r.json();
}
