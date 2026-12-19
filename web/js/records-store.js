// Dual-mode observation record store:
// - Uses FastAPI /api/records* when the server is reachable (unless ?demo is set).
// - Falls back seamlessly to browser localStorage (`bbb.records.v1`) in demo/offline mode,
//   running the exact same CIELAB ΔE00 colour-similarity matching and analytics locally.

import { deltaE2000 } from "./color.js";

const STORE_KEY = "bbb.records.v1";
const FORCE_DEMO = new URLSearchParams(location.search).has("demo");
const INFANT_CATS = ["紅", "黃", "綠", "藍", "紫"];
const CHROMA_LABELS = { high: "高彩度", mid: "中彩度", low: "低彩度" };
const POS_HINTS = ["主動伸手", "持續注視", "微笑", "興奮", "抓握", "反覆把玩", "喜歡", "專注"];
const NEG_HINTS = ["轉頭", "避開", "推開", "抗拒", "哭", "不喜歡"];

let preferLocal = FORCE_DEMO;

/* ───────────────────────── local storage helpers ───────────────────────── */

function readLocal() {
  try {
    const raw = localStorage.getItem(STORE_KEY);
    const arr = raw ? JSON.parse(raw) : [];
    return Array.isArray(arr) ? arr : [];
  } catch {
    return [];
  }
}

function writeLocal(records) {
  try {
    localStorage.setItem(STORE_KEY, JSON.stringify(records));
  } catch {
    // If quota is exceeded, drop thumbnails on the oldest records and retry once.
    const trimmed = records.map((r, i) => (i >= 15 ? { ...r, thumbnail: "" } : r));
    try { localStorage.setItem(STORE_KEY, JSON.stringify(trimmed)); } catch {}
  }
}

export function inferSentiment(reactions = [], note = "", explicit = null) {
  if (["positive", "neutral", "negative"].includes(explicit)) return explicit;
  const text = `${reactions.join(" ")} ${note || ""}`;
  const pos = POS_HINTS.some((k) => text.includes(k));
  const neg = NEG_HINTS.some((k) => text.includes(k));
  if (pos && !neg) return "positive";
  if (neg && !pos) return "negative";
  return "neutral";
}

async function apiJson(path, options = {}) {
  if (preferLocal) throw new Error("LOCAL_FALLBACK");
  let r;
  try {
    r = await fetch(path, {
      ...options,
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    });
  } catch {
    throw new Error("LOCAL_FALLBACK");
  }
  if ([404, 405, 501].includes(r.status)) {
    preferLocal = true;
    throw new Error("LOCAL_FALLBACK");
  }
  if ([502, 503, 504].includes(r.status)) {
    throw new Error("LOCAL_FALLBACK");
  }
  if (!r.ok) {
    let msg = `${r.status}`;
    try { msg = (await r.json()).detail || msg; } catch {}
    throw new Error(msg);
  }
  return r.json();
}

/* ───────────────────────── colour similarity (mirrors app/pipeline/similarity.py) ───────────────────────── */

function normalizeColors(colors) {
  const valid = (colors || [])
    .filter((c) => c && Array.isArray(c.lab) && c.lab.length === 3)
    .map((c) => ({ ...c, ratio: Math.max(0, Number(c.ratio) || 0) }));
  const total = valid.reduce((s, c) => s + c.ratio, 0);
  return valid.map((c) => ({ ...c, _w: total > 0 ? c.ratio / total : 1 / valid.length }));
}

export function colorDistance(colorsA, colorsB) {
  const A = normalizeColors(colorsA);
  const B = normalizeColors(colorsB);
  if (!A.length || !B.length) return null;

  let bestPairDe = Infinity;
  let bestPairWeight = 0;
  let bestPairName = "";

  let dAB = 0;
  for (const ca of A) {
    let minDe = Infinity;
    for (const cb of B) {
      const de = deltaE2000(ca.lab, cb.lab);
      if (de < minDe) minDe = de;
      if (de < bestPairDe) {
        bestPairDe = de;
        bestPairWeight = Math.min(ca._w, cb._w);
        bestPairName = cb.name || ca.name || "";
      }
    }
    dAB += ca._w * minDe;
  }

  let dBA = 0;
  for (const cb of B) {
    let minDe = Infinity;
    for (const ca of A) {
      const de = deltaE2000(cb.lab, ca.lab);
      if (de < minDe) minDe = de;
    }
    dBA += cb._w * minDe;
  }

  const weightedDe = 0.5 * (dAB + dBA);
  const similarity = Math.max(0, Math.min(1, 1 - weightedDe / 35));

  const catsA = new Set(A.map((c) => c.infant_category).filter(Boolean));
  const catsB = new Set(B.map((c) => c.infant_category).filter(Boolean));
  const sharedCategories = INFANT_CATS.filter((c) => catsA.has(c) && catsB.has(c));

  const namesA = new Set(A.map((c) => c.name).filter(Boolean));
  const namesB = new Set(B.map((c) => c.name).filter(Boolean));
  const sharedNames = [...namesA].filter((n) => namesB.has(n)).sort();

  let reason;
  if (weightedDe <= 12) reason = `顏色非常接近（ΔE00 ${weightedDe.toFixed(1)}）`;
  else if (sharedCategories.length) reason = `都是「${sharedCategories.join("、")}」色系（ΔE00 ${weightedDe.toFixed(1)}）`;
  else if (sharedNames.length) reason = `都有「${sharedNames.slice(0, 2).join("、")}」（ΔE00 ${weightedDe.toFixed(1)}）`;
  else if (bestPairName && bestPairDe <= 16) reason = `主色「${bestPairName}」很像（ΔE00 ${bestPairDe.toFixed(1)}）`;
  else reason = `整體配色相近（ΔE00 ${weightedDe.toFixed(1)}）`;

  return {
    weighted_de: Number(weightedDe.toFixed(2)),
    best_pair_de: Number(bestPairDe.toFixed(2)),
    best_pair_weight: Number(bestPairWeight.toFixed(3)),
    similarity: Number(similarity.toFixed(3)),
    shared_categories: sharedCategories,
    shared_names: sharedNames,
    reason,
  };
}

function findSimilarLocal(colors, records, { limit = 5, maxDe = 24, excludeId = null } = {}) {
  const scored = [];
  for (const rec of records) {
    if (excludeId && rec.id === excludeId) continue;
    const recColors = rec.analysis?.colors || [];
    const dist = colorDistance(colors, recColors);
    if (!dist) continue;
    const isMatch = dist.weighted_de <= maxDe || (dist.best_pair_de <= 16 && dist.best_pair_weight >= 0.2);
    if (!isMatch) continue;
    const effSim = Math.max(dist.similarity, Number((Math.max(0, 1 - dist.best_pair_de / 30) * 0.85).toFixed(3)));
    scored.push({ effSim, created: rec.created_at || "", rec: { ...rec, match: { ...dist, similarity: effSim } } });
  }
  scored.sort((a, b) => (b.effSim - a.effSim) || b.created.localeCompare(a.created));
  return scored.slice(0, limit).map((x) => x.rec);
}

/* ───────────────────────── analytics (mirrors app/pipeline/similarity.py) ───────────────────────── */

export function summarizeLocal(records) {
  const total = records.length;
  const sentimentCounts = { positive: 0, neutral: 0, negative: 0 };
  const catStats = Object.fromEntries(INFANT_CATS.map((c) => [c, [0, 0]]));
  const chromaStats = { high: [0, 0], mid: [0, 0], low: [0, 0] };
  const itemCatStats = {};
  const stageStats = {};
  const reactionCounts = {};

  for (const rec of records) {
    const sent = ["positive", "neutral", "negative"].includes(rec.sentiment) ? rec.sentiment : "neutral";
    sentimentCounts[sent] += 1;
    const isPos = sent === "positive" ? 1 : 0;

    for (const tag of rec.reactions || []) reactionCounts[tag] = (reactionCounts[tag] || 0) + 1;

    const analysis = rec.analysis || {};
    const seenCats = new Set((analysis.colors || []).map((c) => c.infant_category).filter((c) => c && catStats[c]));
    for (const c of seenCats) {
      catStats[c][0] += 1;
      catStats[c][1] += isPos;
    }

    const cm = analysis.chroma_main;
    const band = cm == null ? "mid" : cm < 20 ? "low" : cm < 40 ? "mid" : "high";
    chromaStats[band][0] += 1;
    chromaStats[band][1] += isPos;

    const itemCat = rec.category || "未分類";
    if (!itemCatStats[itemCat]) itemCatStats[itemCat] = [0, 0];
    itemCatStats[itemCat][0] += 1;
    itemCatStats[itemCat][1] += isPos;

    const stId = rec.stage_id || `${rec.age_months ?? 0}m`;
    const stLabel = rec.stage_label || `${rec.age_months ?? 0} 個月`;
    if (!stageStats[stId]) stageStats[stId] = { stage_id: stId, stage_label: stLabel, count: 0, positive_count: 0 };
    stageStats[stId].count += 1;
    stageStats[stId].positive_count += isPos;
  }

  const rate = (pos, cnt) => (cnt ? Number((pos / cnt).toFixed(3)) : 0);

  const byInfantCategory = INFANT_CATS
    .filter((c) => catStats[c][0] > 0)
    .map((c) => ({ category: c, count: catStats[c][0], positive_count: catStats[c][1], positive_rate: rate(catStats[c][1], catStats[c][0]) }))
    .sort((a, b) => (b.positive_rate - a.positive_rate) || (b.count - a.count));

  const byChroma = ["high", "mid", "low"]
    .filter((lvl) => chromaStats[lvl][0] > 0)
    .map((lvl) => ({ level: lvl, label: CHROMA_LABELS[lvl], count: chromaStats[lvl][0], positive_count: chromaStats[lvl][1], positive_rate: rate(chromaStats[lvl][1], chromaStats[lvl][0]) }));

  const byItemCategory = Object.entries(itemCatStats)
    .map(([category, [count, positive_count]]) => ({ category, count, positive_count, positive_rate: rate(positive_count, count) }))
    .sort((a, b) => (b.count - a.count) || (b.positive_rate - a.positive_rate));

  const byStage = Object.values(stageStats).map((s) => ({ ...s, positive_rate: rate(s.positive_count, s.count) }));

  const topReactions = Object.entries(reactionCounts)
    .map(([reaction, count]) => ({ reaction, count }))
    .sort((a, b) => b.count - a.count)
    .slice(0, 6);

  const highlights = [];
  if (total === 0) {
    highlights.push("目前還沒有紀錄，多拍幾次並記下寶寶的反應，這裡就會幫你整理出他喜歡的顏色。");
  } else {
    const posPct = Math.round((sentimentCounts.positive / total) * 100);
    highlights.push(`目前已經記了 ${total} 筆，其中有 ${sentimentCounts.positive} 次（${posPct}%）寶寶看起來很感興趣。`);
    if (byInfantCategory.length) {
      const top = byInfantCategory[0];
      highlights.push(`目前看來，寶寶對「${top.category}」色系最有興趣（${top.positive_count}/${top.count} 次，${Math.round(top.positive_rate * 100)}%）。`);
    }
    const highC = byChroma.find((x) => x.level === "high");
    const lowC = byChroma.find((x) => x.level === "low");
    if (highC && lowC) {
      highlights.push(`鮮豔（高彩度）的東西讓寶寶感興趣的比例是 ${Math.round(highC.positive_rate * 100)}%（${highC.count} 次），淡色／米色（低彩度）則是 ${Math.round(lowC.positive_rate * 100)}%（${lowC.count} 次）。`);
    }
    if (topReactions.length) {
      highlights.push(`寶寶最常出現的反應是「${topReactions[0].reaction}」（${topReactions[0].count} 次）。`);
    }
  }

  return {
    total,
    sentiment_counts: sentimentCounts,
    by_infant_category: byInfantCategory,
    by_chroma: byChroma,
    by_item_category: byItemCategory,
    by_stage: byStage,
    top_reactions: topReactions,
    highlights,
  };
}

/* ───────────────────────── public CRUD API ───────────────────────── */

export async function listRecords({ category = "", q = "", ageMin = null, ageMax = null } = {}) {
  const qs = new URLSearchParams();
  if (category) qs.set("category", category);
  if (q) qs.set("q", q);
  if (ageMin != null) qs.set("age_min", String(ageMin));
  if (ageMax != null) qs.set("age_max", String(ageMax));
  try {
    const data = await apiJson(`/api/records${qs.toString() ? `?${qs}` : ""}`);
    return { records: data.records || [], local: false };
  } catch (e) {
    if (e.message !== "LOCAL_FALLBACK") throw e;
    const needle = q.trim().toLowerCase();
    const items = readLocal().filter((r) => {
      if (category && r.category !== category) return false;
      if (ageMin != null && r.age_months < ageMin) return false;
      if (ageMax != null && r.age_months > ageMax) return false;
      if (needle) {
        const hay = `${r.name} ${r.note} ${r.category} ${(r.reactions || []).join(" ")}`.toLowerCase();
        if (!hay.includes(needle)) return false;
      }
      return true;
    });
    return { records: items, local: true };
  }
}

export async function createRecord(payload) {
  try {
    const data = await apiJson("/api/records", { method: "POST", body: JSON.stringify(payload) });
    return { record: data.record, local: false };
  } catch (e) {
    if (e.message !== "LOCAL_FALLBACK") throw e;
    const now = new Date().toISOString();
    const rec = {
      id: `rec_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
      created_at: now,
      updated_at: now,
      name: (payload.name || "").trim(),
      category: (payload.category || "").trim() || "未分類",
      age_months: Number(payload.age_months ?? 6),
      stage_id: payload.stage_id || "",
      stage_label: payload.stage_label || "",
      reactions: Array.isArray(payload.reactions) ? payload.reactions : [],
      sentiment: inferSentiment(payload.reactions, payload.note, payload.sentiment),
      note: (payload.note || "").trim(),
      thumbnail: payload.thumbnail || "",
      analysis: payload.analysis || { colors: [], conditions: [] },
    };
    const all = [rec, ...readLocal()];
    writeLocal(all);
    return { record: rec, local: true };
  }
}

export async function updateRecord(id, patch) {
  try {
    const data = await apiJson(`/api/records/${encodeURIComponent(id)}`, { method: "PATCH", body: JSON.stringify(patch) });
    return { record: data.record, local: false };
  } catch (e) {
    if (e.message !== "LOCAL_FALLBACK") throw e;
    const all = readLocal();
    const idx = all.findIndex((r) => r.id === id);
    if (idx === -1) throw new Error("找不到這筆觀察紀錄");
    const prev = all[idx];
    const reactions = patch.reactions ?? prev.reactions;
    const note = patch.note !== undefined ? patch.note.trim() : prev.note;
    const updated = {
      ...prev,
      ...patch,
      name: patch.name !== undefined ? patch.name.trim() : prev.name,
      category: patch.category !== undefined ? (patch.category.trim() || "未分類") : prev.category,
      note,
      reactions,
      sentiment: inferSentiment(reactions, note, patch.sentiment),
      updated_at: new Date().toISOString(),
    };
    all[idx] = updated;
    writeLocal(all);
    return { record: updated, local: true };
  }
}

export async function deleteRecord(id) {
  try {
    await apiJson(`/api/records/${encodeURIComponent(id)}`, { method: "DELETE" });
    return { local: false };
  } catch (e) {
    if (e.message !== "LOCAL_FALLBACK") throw e;
    writeLocal(readLocal().filter((r) => r.id !== id));
    return { local: true };
  }
}

export async function findSimilar(colors, { limit = 5, maxDe = 24, excludeId = null } = {}) {
  try {
    const data = await apiJson("/api/records/similar", {
      method: "POST",
      body: JSON.stringify({ colors, limit, max_de: maxDe, exclude_id: excludeId }),
    });
    return { matches: data.matches || [], totalRecords: data.total_records ?? 0, local: false };
  } catch (e) {
    if (e.message !== "LOCAL_FALLBACK") throw e;
    const all = readLocal();
    return { matches: findSimilarLocal(colors, all, { limit, maxDe, excludeId }), totalRecords: all.length, local: true };
  }
}

export async function getInsights() {
  try {
    const data = await apiJson("/api/records/insights");
    return { ...data, local: false };
  } catch (e) {
    if (e.message !== "LOCAL_FALLBACK") throw e;
    return { ...summarizeLocal(readLocal()), local: true };
  }
}

/** Sample observation records for quick demonstration when the archive is empty. */
export async function seedDemoRecords() {
  const samples = [
    {
      name: "紅色木頭積木",
      category: "建構玩具",
      age_months: 6,
      stage_id: "6-12m",
      stage_label: "6–12 個月",
      reactions: ["主動伸手", "持續注視"],
      sentiment: "positive",
      note: "寶寶看到紅色積木會主動伸手，並持續注視它一段時間。",
      analysis: {
        visibility_level: "high",
        chroma_main: 72.0,
        chroma_mean: 64.5,
        conditions: ["vivid"],
        colors: [
          { hex: "#D7263D", name: "紅", ratio: 0.78, lab: [48.5, 67.2, 31.8], chroma_level: "high", infant_category: "紅" },
          { hex: "#F4C20D", name: "黃", ratio: 0.22, lab: [81.2, 5.4, 79.1], chroma_level: "high", infant_category: "黃" },
        ],
      },
    },
    {
      name: "米色針織小熊",
      category: "扮演玩具",
      age_months: 5,
      stage_id: "4-6m",
      stage_label: "4–6 個月",
      reactions: ["短暫看一眼", "沒有特別注意"],
      sentiment: "neutral",
      note: "放在米色床圍旁邊時，寶寶看了一眼就轉去看彩色吊飾。",
      analysis: {
        visibility_level: "low",
        chroma_main: 14.2,
        chroma_mean: 11.8,
        conditions: ["low_chroma", "close_low_chroma"],
        colors: [
          { hex: "#DCCDB4", name: "米色", ratio: 0.84, lab: [83.1, 2.4, 14.1], chroma_level: "low", infant_category: null },
          { hex: "#C9B497", name: "米色", ratio: 0.16, lab: [74.6, 4.1, 17.5], chroma_level: "low", infant_category: null },
        ],
      },
    },
    {
      name: "藍黃感官軟球",
      category: "感官玩具",
      age_months: 8,
      stage_id: "6-12m",
      stage_label: "6–12 個月",
      reactions: ["抓握探索", "微笑／興奮"],
      sentiment: "positive",
      note: "滾動時會笑著追視並雙手抓起來捏，對黃色面特別有興趣。",
      analysis: {
        visibility_level: "high",
        chroma_main: 68.5,
        chroma_mean: 58.0,
        conditions: ["vivid", "blue", "blue_yellow"],
        colors: [
          { hex: "#2168C4", name: "藍", ratio: 0.55, lab: [44.2, 8.1, -55.4], chroma_level: "high", infant_category: "藍" },
          { hex: "#F4C20D", name: "黃", ratio: 0.45, lab: [81.2, 5.4, 79.1], chroma_level: "high", infant_category: "黃" },
        ],
      },
    },
  ];
  const created = [];
  for (const s of samples) {
    const { record } = await createRecord(s);
    created.push(record);
  }
  return created;
}
