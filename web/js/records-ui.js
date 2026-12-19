// Observation records UI:
// 1. Optional category & item name picker on the select screen
// 2. Similar-colour past records recall on the result screen
// 3. Parent reaction logging form on the result screen
// 4. Single-object AI explanation card (using /api/advice/object when VLM is available)
// 5. Full observation archive & preference-analytics screen (`data-screen="records"`)

import * as api from "./api.js";
import * as store from "./records-store.js";
import { $, $$, VIS, el, formatAge, stageFor, toast } from "./ui.js";

const SENTIMENT_BADGE = {
  positive: { label: "很感興趣", cls: "is-positive" },
  neutral: { label: "反應平平", cls: "is-neutral" },
  negative: { label: "不太喜歡", cls: "is-negative" },
};

function formatDate(iso) {
  if (!iso) return "";
  try {
    const d = new Date(iso);
    return `${d.getMonth() + 1}/${d.getDate()}`;
  } catch {
    return "";
  }
}

function captureThumbDataUrl(canvas) {
  if (!canvas || !canvas.width || !canvas.height) return "";
  const S = 240;
  const out = document.createElement("canvas");
  out.width = out.height = S;
  out.getContext("2d").drawImage(canvas, 0, 0, S, S);
  try {
    return out.toDataURL("image/jpeg", 0.76);
  } catch {
    return "";
  }
}

export function initRecords({ state, show, getConfig }) {
  let allRecords = [];
  let activeFilterCat = "";
  let searchQuery = "";
  let editingId = null;
  let lastSimilarMatches = [];
  let vlmHealth = null;

  const defaultCategories = () => getConfig()?.record_categories || [
    "家具", "操作玩具", "扮演玩具", "建構玩具", "感官玩具", "自然物品", "繪本",
  ];
  const reactionTags = () => getConfig()?.reaction_tags || [];

  function mergedCategories() {
    const set = new Set(defaultCategories());
    for (const r of allRecords) {
      if (r.category && r.category !== "未分類") set.add(r.category);
    }
    return [...set];
  }

  /* ───────────────────────── topbar count ───────────────────────── */

  async function refreshCount() {
    try {
      const { records } = await store.listRecords();
      allRecords = records;
      const badge = $("#recordsCount");
      if (badge) {
        badge.textContent = String(records.length);
        badge.hidden = records.length === 0;
      }
      renderSelectCategories();
      renderResultCategoryChips();
    } catch {}
  }

  /* ───────────────────────── select screen: optional category & name ───────────────────────── */

  function renderSelectCategories() {
    const box = $("#selectCatChips");
    if (!box) return;
    box.innerHTML = "";
    const cur = state.pendingCategory || "";
    for (const cat of mergedCategories()) {
      const btn = el("button", {
        type: "button",
        class: `pill-chip${cur === cat ? " active" : ""}`,
        "aria-pressed": String(cur === cat),
      }, cat);
      btn.addEventListener("click", () => {
        state.pendingCategory = state.pendingCategory === cat ? "" : cat;
        renderSelectCategories();
      });
      box.append(btn);
    }
  }

  function resetDraft() {
    state.pendingCategory = "";
    state.pendingName = "";
    const selName = $("#selectItemName");
    if (selName) selName.value = "";
    renderSelectCategories();
  }

  /* ───────────────────────── result screen: similar past records ───────────────────────── */

  async function loadSimilarForResult(result) {
    const sec = $("#similarRecordsSec");
    const list = $("#similarRecordsList");
    const hint = $("#similarRecordsHint");
    if (!sec || !list) return;

    const colors = result?.colors || [];
    if (!colors.length) {
      sec.hidden = true;
      lastSimilarMatches = [];
      return;
    }

    try {
      const { matches, totalRecords } = await store.findSimilar(colors, { limit: 4 });
      lastSimilarMatches = matches;
      list.innerHTML = "";
      if (!matches.length) {
        sec.hidden = false;
        hint.textContent = totalRecords
          ? "目前還沒有顏色類似的紀錄，把這次記下來，下次就能對照看看囉。"
          : "還沒存過任何紀錄；記下寶寶對這個東西的反應，下次拍到類似顏色就會出現在這裡。";
        return;
      }
      sec.hidden = false;
      hint.textContent = `以前也有拍過 ${matches.length} 筆顏色很像的東西，看看寶寶當時的反應：`;
      for (const rec of matches) {
        const swatches = (rec.analysis?.colors || []).slice(0, 4).map((c) =>
          el("i", { class: "mini-swatch", style: `background:${c.hex}`, title: c.name || c.hex }));
        const rx = (rec.reactions || []).map((t) => el("span", { class: "rx-pill" }, t));
        const bodyText = rec.note || (rec.reactions?.length ? rec.reactions.join("、") : "已留存色彩觀察");
        const sent = SENTIMENT_BADGE[rec.sentiment] || SENTIMENT_BADGE.neutral;
        list.append(
          el("li", { class: "similar-card" },
            rec.thumbnail
              ? el("img", { class: "sim-thumb", src: rec.thumbnail, alt: rec.name || rec.category })
              : el("div", { class: "sim-thumb sim-thumb-empty", "aria-hidden": "true" }, ...swatches),
            el("div", { class: "sim-body" },
              el("div", { class: "sim-meta" },
                el("span", { class: "meta-bracket" }, `[分類：${rec.category || "未分類"}]`),
                el("span", { class: "meta-bracket" }, `[年齡：${formatAge(rec.age_months)}]`),
                rec.name && el("strong", { class: "sim-name" }, rec.name),
                el("span", { class: `sent-tag ${sent.cls}` }, sent.label),
              ),
              el("p", { class: "sim-note" }, `[記錄：${bodyText}]`),
              rx.length ? el("div", { class: "rx-row" }, ...rx) : null,
              el("div", { class: "sim-foot" },
                el("span", { class: "sim-swatches", "aria-hidden": "true" }, ...swatches),
                el("small", { class: "muted" }, `${rec.match?.reason || "顏色相近"}・${formatDate(rec.created_at)}`),
              ),
            ),
          )
        );
      }
    } catch {
      sec.hidden = true;
      lastSimilarMatches = [];
    }
  }

  /* ───────────────────────── result screen: save observation form ───────────────────────── */

  let selectedReactions = new Set();
  let selectedResultCategory = "";

  function renderResultCategoryChips() {
    const box = $("#recCatChips");
    if (!box) return;
    box.innerHTML = "";
    for (const cat of mergedCategories()) {
      const active = selectedResultCategory === cat;
      const btn = el("button", {
        type: "button",
        class: `pill-chip${active ? " active" : ""}`,
        "aria-pressed": String(active),
      }, cat);
      btn.addEventListener("click", () => {
        selectedResultCategory = active ? "" : cat;
        const custom = $("#recCustomCat");
        if (custom && selectedResultCategory) custom.value = "";
        renderResultCategoryChips();
      });
      box.append(btn);
    }
  }

  function renderReactionChips() {
    const box = $("#recReactionChips");
    if (!box) return;
    box.innerHTML = "";
    for (const tag of reactionTags()) {
      const active = selectedReactions.has(tag.label);
      const btn = el("button", {
        type: "button",
        class: `pill-chip pill-${tag.sentiment}${active ? " active" : ""}`,
        "aria-pressed": String(active),
      }, tag.label);
      btn.addEventListener("click", () => {
        if (active) selectedReactions.delete(tag.label);
        else selectedReactions.add(tag.label);
        renderReactionChips();
      });
      box.append(btn);
    }
  }

  function prepareResultForm() {
    selectedReactions = new Set();
    selectedResultCategory = state.pendingCategory || "";
    const nameInput = $("#recItemName");
    if (nameInput) {
      const detected = state.selection?.label || "";
      nameInput.value = state.pendingName || detected;
    }
    const custom = $("#recCustomCat");
    if (custom) custom.value = "";
    const note = $("#recNote");
    if (note) note.value = "";
    const savedMsg = $("#recSavedMsg");
    if (savedMsg) savedMsg.hidden = true;
    renderResultCategoryChips();
    renderReactionChips();
  }

  async function onSaveObservation(e) {
    e.preventDefault();
    const r = state.result;
    if (!r) return;
    const st = stageFor(getConfig(), state.age);
    const customCat = ($("#recCustomCat")?.value || "").trim();
    const category = customCat || selectedResultCategory || "未分類";
    const name = ($("#recItemName")?.value || "").trim();
    const note = ($("#recNote")?.value || "").trim();
    const reactions = [...selectedReactions];

    if (!name && !note && !reactions.length) {
      toast("至少幫它取個名字、選一個反應，或寫句筆記再存喔。");
      return;
    }

    const btn = $("#recSaveBtn");
    btn.disabled = true;
    try {
      const payload = {
        name,
        category,
        age_months: state.age,
        stage_id: st.id,
        stage_label: st.label,
        reactions,
        note,
        thumbnail: captureThumbDataUrl($("#resultThumb")),
        analysis: {
          visibility_level: r.visibility?.[st.id] || "mid",
          chroma_main: r.features?.chroma_main,
          chroma_mean: r.features?.chroma_mean,
          object_bg_delta_e: r.features?.object_bg_delta_e,
          contrast_ratio: r.features?.contrast_ratio,
          conditions: r.conditions || [],
          colors: r.colors || [],
        },
      };
      const { local } = await store.createRecord(payload);
      await refreshCount();
      const msg = $("#recSavedMsg");
      if (msg) {
        msg.hidden = false;
        msg.textContent = local
          ? "已經存起來囉！下次拍到類似顏色的東西時會自動顯示。"
          : "已經存起來囉！下次拍到類似顏色的東西時會自動顯示。";
      }
      toast("已存好這筆紀錄");
      await loadSimilarForResult(r);
    } catch (err) {
      toast(err.message || "儲存失敗，請再試一次");
    } finally {
      btn.disabled = false;
    }
  }

  /* ───────────────────────── result screen: single-object AI explanation ───────────────────────── */

  async function refreshObjAdviceAvailability() {
    const card = $("#objAdviceCard");
    if (!card) return;
    $("#objAdviceResult").hidden = true;
    $("#objAdviceStatus").hidden = true;
    $("#objAdviceBtn").disabled = false;
    $("#objAdviceBtn").textContent = "幫我整理成白話";

    vlmHealth = await api.adviceHealth();
    if (!vlmHealth) {
      card.hidden = true;
      return;
    }
    card.hidden = false;
    $("#objAdviceMode").textContent = vlmHealth.mode === "agy" ? "Gemini" : "本地 AI";
    $("#objAdviceNotice").textContent = vlmHealth.external
      ? "會將這張照片、色彩量測結果與相似色過往紀錄送到 Google Gemini 產生白話解說。"
      : `由本機伺服器（${vlmHealth.model}）依量測結果、研究規則與相似色紀錄產生解說，照片不離開伺服器。`;
  }

  async function onRequestObjAdvice() {
    const r = state.result;
    if (!r || !state.image) return;
    const btn = $("#objAdviceBtn");
    const status = $("#objAdviceStatus");
    const box = $("#objAdviceResult");
    btn.disabled = true;
    box.hidden = true;
    status.hidden = false;
    status.textContent = "整理量測結果、規則與過往觀察中…";

    const cfg = getConfig();
    const st = stageFor(cfg, state.age);
    const level = r.visibility?.[st.id] || "mid";
    const matchedRules = cfg.rules
      .filter((rule) => rule.stage === st.id && (r.conditions || []).includes(rule.condition))
      .map((rule) => ({ title: rule.title, text: rule.text, source: rule.source }));

    const context = {
      age: formatAge(state.age),
      stage: { label: st.label, title: st.title, summary: st.summary, example: st.example || "" },
      item: {
        name: ($("#recItemName")?.value || state.pendingName || state.selection?.label || "").trim(),
        category: ($("#recCustomCat")?.value || selectedResultCategory || state.pendingCategory || "").trim(),
        level: VIS[level]?.label || level,
        chroma_main: r.features?.chroma_main ?? 0,
        colors: (r.colors || []).map((c) => `${c.name} ${Math.round(c.ratio * 100)}%`),
        conditions: (r.conditions || []).map((c) => cfg.conditions?.[c] || c),
      },
      rules: matchedRules,
      similar_records: lastSimilarMatches.slice(0, 3).map((rec) => ({
        category: rec.category,
        name: rec.name,
        age: formatAge(rec.age_months),
        reactions: rec.reactions || [],
        note: rec.note || "",
        reason: rec.match?.reason || "",
      })),
    };

    try {
      const res = await api.objectAdvice(state.image, context);
      status.hidden = true;
      box.hidden = false;
      $("#objAdviceSummary").textContent = res.summary || "";
      $("#objAdviceExplanation").textContent = res.explanation || "";
      const tipsUl = $("#objAdviceTips");
      tipsUl.innerHTML = "";
      (res.tips || []).forEach((t) => tipsUl.append(el("li", {}, t)));
      $("#objAdviceTipsWrap").hidden = !(res.tips && res.tips.length);

      const actWrap = $("#objAdviceActivityWrap");
      if (res.activity && (res.activity.title || res.activity.detail)) {
        actWrap.hidden = false;
        $("#objAdviceActivityTitle").textContent = res.activity.title || "親子互動建議";
        $("#objAdviceActivityDetail").textContent = res.activity.detail || "";
      } else {
        actWrap.hidden = true;
      }
      $("#objAdviceMeta").textContent = `${res.model || res.mode}・${res.elapsed_s ?? 0} 秒`;
      btn.textContent = "重新產生解說";
    } catch (err) {
      status.textContent = err.message || "AI 解說失敗，請稍後再試";
    } finally {
      btn.disabled = false;
    }
  }

  /* ───────────────────────── archive & insights screen ───────────────────────── */

  function renderRateBars(ul, items, labelKey) {
    ul.innerHTML = "";
    if (!items.length) {
      ul.append(el("li", { class: "muted small" }, "尚無足夠資料"));
      return;
    }
    for (const item of items) {
      const pct = Math.round((item.positive_rate || 0) * 100);
      ul.append(
        el("li", { class: "insight-bar-row" },
          el("div", { class: "insight-bar-head" },
            el("b", {}, item[labelKey]),
            el("span", { class: "muted small" }, `${item.positive_count}/${item.count} 次感興趣（${pct}%）`),
          ),
          el("div", { class: "insight-bar" },
            el("i", { style: `width:${pct}%` }),
          ),
        )
      );
    }
  }

  async function renderRecordsScreen() {
    const [listRes, insights] = await Promise.all([
      store.listRecords({ category: activeFilterCat, q: searchQuery }),
      store.getInsights(),
    ]);
    const filtered = listRes.records;
    if (!activeFilterCat && !searchQuery) allRecords = filtered;

    // Storage mode note
    const modeNote = $("#recordsModeNote");
    if (modeNote) {
      modeNote.textContent = listRes.local
        ? "目前資料存在這台手機或電腦的瀏覽器裡（示範模式）。"
        : "目前資料存在伺服器的資料庫裡。";
    }

    // Insights highlights
    const hl = $("#insightsHighlights");
    hl.innerHTML = "";
    (insights.highlights || []).forEach((line) => hl.append(el("li", {}, line)));

    renderRateBars($("#insightsByColor"), insights.by_infant_category || [], "category");
    renderRateBars($("#insightsByChroma"), insights.by_chroma || [], "label");
    renderRateBars($("#insightsByCategory"), insights.by_item_category || [], "category");

    // Category filter bar
    const filterBox = $("#recordsFilterCats");
    filterBox.innerHTML = "";
    const cats = ["", ...mergedCategories()];
    for (const cat of cats) {
      const active = activeFilterCat === cat;
      const btn = el("button", {
        type: "button",
        class: `pill-chip${active ? " active" : ""}`,
        "aria-pressed": String(active),
      }, cat || "全部");
      btn.addEventListener("click", () => {
        activeFilterCat = cat;
        renderRecordsScreen();
      });
      filterBox.append(btn);
    }

    // Seed demo button visibility
    $("#seedDemoRecordsBtn").hidden = insights.total > 0;
    $("#exportRecordsBtn").hidden = insights.total === 0;

    // Records list
    const list = $("#recordsList");
    list.innerHTML = "";
    if (!filtered.length) {
      list.append(
        el("li", { class: "records-empty muted" },
          insights.total === 0
            ? "還沒有任何紀錄喔！拍完玩具後就能在結果頁記下寶寶的反應，也可以先點右上角「載入範例看看」。"
            : "找不到符合條件的紀錄。")
      );
      return;
    }

    for (const rec of filtered) {
      if (editingId === rec.id) {
        list.append(renderEditCard(rec));
        continue;
      }
      const swatches = (rec.analysis?.colors || []).slice(0, 5).map((c) =>
        el("i", { class: "mini-swatch", style: `background:${c.hex}`, title: `${c.name || c.hex} ${Math.round((c.ratio || 0) * 100)}%` }));
      const sent = SENTIMENT_BADGE[rec.sentiment] || SENTIMENT_BADGE.neutral;
      const editBtn = el("button", { type: "button", class: "link small" }, "修改");
      editBtn.addEventListener("click", () => { editingId = rec.id; renderRecordsScreen(); });
      const delBtn = el("button", { type: "button", class: "link small link-danger" }, "刪除");
      delBtn.addEventListener("click", async () => {
        if (!confirm(`確定刪除「${rec.name || rec.category}」這筆觀察紀錄嗎？`)) return;
        await store.deleteRecord(rec.id);
        await refreshCount();
        await renderRecordsScreen();
        toast("已刪除紀錄");
      });

      list.append(
        el("li", { class: "record-card" },
          rec.thumbnail
            ? el("img", { class: "rec-thumb", src: rec.thumbnail, alt: rec.name || rec.category })
            : el("div", { class: "rec-thumb sim-thumb-empty", "aria-hidden": "true" }, ...swatches),
          el("div", { class: "rec-body" },
            el("div", { class: "rec-head" },
              el("div", { class: "rec-title-row" },
                el("span", { class: "tag" }, rec.category || "未分類"),
                el("strong", {}, rec.name || "未命名物品"),
                el("span", { class: `sent-tag ${sent.cls}` }, sent.label),
              ),
              el("small", { class: "muted" }, `${formatAge(rec.age_months)}・${formatDate(rec.created_at)}`),
            ),
            rec.note ? el("p", { class: "rec-note" }, rec.note) : null,
            rec.reactions?.length
              ? el("div", { class: "rx-row" }, ...rec.reactions.map((t) => el("span", { class: "rx-pill" }, t)))
              : null,
            el("div", { class: "rec-foot" },
              el("div", { class: "sim-swatches" },
                ...swatches,
                rec.analysis?.chroma_main != null
                  ? el("small", { class: "muted" }, `主要彩度 ${Number(rec.analysis.chroma_main).toFixed(0)}`)
                  : null,
              ),
              el("div", { class: "rec-actions" }, editBtn, delBtn),
            ),
          ),
        )
      );
    }
  }

  function renderEditCard(rec) {
    const nameIn = el("input", { type: "text", class: "field-input", value: rec.name || "", placeholder: "物件名稱" });
    const catIn = el("input", { type: "text", class: "field-input", value: rec.category || "", placeholder: "分類（可自由輸入）", list: "catDatalist" });
    const noteIn = el("textarea", { class: "field-input", rows: "2", placeholder: "觀察筆記" }, rec.note || "");
    const saveBtn = el("button", { type: "button", class: "btn btn-primary btn-sm" }, "儲存修改");
    const cancelBtn = el("button", { type: "button", class: "btn btn-secondary btn-sm" }, "取消");

    saveBtn.addEventListener("click", async () => {
      await store.updateRecord(rec.id, {
        name: nameIn.value,
        category: catIn.value || "未分類",
        note: noteIn.value,
      });
      editingId = null;
      await refreshCount();
      await renderRecordsScreen();
      toast("已更新紀錄");
    });
    cancelBtn.addEventListener("click", () => { editingId = null; renderRecordsScreen(); });

    const datalist = el("datalist", { id: "catDatalist" }, ...mergedCategories().map((c) => el("option", { value: c })));
    return el("li", { class: "record-card record-card-edit" },
      datalist,
      el("div", { class: "edit-grid" },
        el("label", {}, el("span", { class: "small muted" }, "物件名稱"), nameIn),
        el("label", {}, el("span", { class: "small muted" }, "分類"), catIn),
      ),
      el("label", { class: "edit-note" }, el("span", { class: "small muted" }, "觀察筆記"), noteIn),
      el("div", { class: "rec-actions" }, cancelBtn, saveBtn),
    );
  }

  function onExportJson() {
    const blob = new Blob([JSON.stringify(allRecords, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `beyond-beige-records-${new Date().toISOString().slice(0, 10)}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  /* ───────────────────────── wiring ───────────────────────── */

  $("#selectItemName")?.addEventListener("input", (e) => { state.pendingName = e.target.value; });
  $("#recForm")?.addEventListener("submit", onSaveObservation);
  $("#objAdviceBtn")?.addEventListener("click", onRequestObjAdvice);
  $("#openRecordsBtn")?.addEventListener("click", () => {
    show("records");
    renderRecordsScreen();
  });
  $("#recordsSearch")?.addEventListener("input", (e) => {
    searchQuery = e.target.value;
    renderRecordsScreen();
  });
  $("#seedDemoRecordsBtn")?.addEventListener("click", async () => {
    await store.seedDemoRecords();
    await refreshCount();
    await renderRecordsScreen();
    toast("已放入 3 筆範例紀錄");
  });
  $("#exportRecordsBtn")?.addEventListener("click", onExportJson);

  refreshCount();

  return {
    resetDraft,
    onResultRendered(result) {
      prepareResultForm();
      loadSimilarForResult(result);
      refreshObjAdviceAvailability();
    },
    openRecords() {
      show("records");
      renderRecordsScreen();
    },
  };
}
