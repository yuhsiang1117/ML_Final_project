// Parenting Q&A (`data-screen="ask"`): sends one question to the vlm service, which looks it up in the
// education team's research notes and answers only from what it finds (vlm/rag.py, vlm/qa.py).
// Questions and answers are not saved, here or on the server.

import * as api from "./api.js";
import { $, el, formatAge } from "./ui.js";

// Shown as buttons, for the youngest age group that fits.
const EXAMPLES = [
  [1, ["剛出生的寶寶看得到顏色嗎？", "抱著餵奶的時候，寶寶看得到我的臉嗎？", "淡色的玩具寶寶看得到嗎？"]],
  [3, ["寶寶什麼時候會追著東西看？", "淡色的玩具寶寶看得到嗎？", "要怎麼陪寶寶練習看東西？"]],
  [6, ["淡色的玩具寶寶看得到嗎？", "寶寶什麼時候會伸手抓東西？", "挑繪本要注意什麼？"]],
  [12, ["玩具藏起來，寶寶會去找嗎？", "挑繪本要注意什麼？", "幾歲會說出顏色的名字？"]],
];

export function initAsk({ state, show }) {
  let run = 0;

  const status = (text) => {
    $("#askStatus").textContent = text || "";
    $("#askStatus").hidden = !text;
  };

  function renderIntro() {
    $("#askAge").textContent = formatAge(state.age);
    const box = $("#askExamples");
    box.innerHTML = "";
    for (const q of EXAMPLES.find(([max]) => state.age <= max)?.[1] || EXAMPLES.at(-1)[1]) {
      const b = el("button", { class: "pill-chip", type: "button" }, q);
      b.addEventListener("click", () => { $("#askInput").value = q; ask(q); });
      box.append(b);
    }
  }

  async function refreshHealth() {
    const h = await api.adviceHealth();
    const ok = Boolean(h?.qa);
    document.querySelectorAll("[data-ask]").forEach((n) => (n.hidden = !ok));
    if (!ok) return;
    $("#askMode").textContent = h.mode === "agy" ? "Gemini" : "本地 AI";
    $("#askNotice").textContent = h.external
      ? "你的問題和寶寶月齡會送到 Google Gemini 整理答案，請不要輸入姓名等個人資料。問題不會被保存。"
      : "問題只在我們的伺服器上處理，不會傳到外部，也不會被保存。";
  }

  /** Jump to a source and open it. */
  function openSource(n) {
    const d = $(`#askSource${n}`);
    d.open = true;
    d.scrollIntoView({ behavior: "smooth", block: "center" });
  }

  function render(r, question) {
    $("#askQuestion").textContent = question;
    const points = $("#askPoints"), sources = $("#askSources"), notes = $("#askNotes");
    [points, sources, notes].forEach((n) => (n.innerHTML = ""));

    $("#askLead").textContent = !r.answerable ? "" : r.style === "pick" ? "研究資料裡相關的原文：" : "根據研究資料整理：";
    $("#askLead").hidden = !r.answerable;
    $("#askNone").textContent = r.message;
    $("#askNone").hidden = r.answerable;
    for (const p of r.points) {
      const ref = el("button", { class: "ask-ref", type: "button", "aria-label": `看出處 ${p.source}` }, String(p.source));
      ref.addEventListener("click", () => openSource(p.source));
      points.append(el("li", {}, p.about && el("small", {}, p.about), el("p", {}, p.text, ref)));
    }
    for (const n of r.notes) {
      notes.append(el("li", {}, el("span", {}, n.text), n.link && el("a", { href: n.link.url, target: "_blank", rel: "noopener" }, n.link.label)));
    }
    for (const s of r.sources) {
      sources.append(el("li", {}, el("details", { id: `askSource${s.n}` },
        el("summary", {}, el("span", { class: "ask-num" }, String(s.n)), el("span", {}, s.title)),
        ...s.text.split("\n").map((line) => el("p", {}, line)),
        s.caveat && el("p", { class: "ask-caveat" }, `注意：${s.caveat}`),
        el("p", { class: "muted small" }, "出處：", ...(s.works.length
          ? s.works.flatMap((w, i) => [i ? "、" : "", w.url ? el("a", { href: w.url, target: "_blank", rel: "noopener" }, w.label) : w.label])
          : ["幼教系整理"])))));
    }
    $("#askSourcesWrap").hidden = !r.sources.length;
    $("#askMeta").textContent = `${r.model}・${r.elapsed_s} 秒`;
    $("#askResult").hidden = false;
  }

  async function ask(question) {
    const q = question.trim();
    if (q.length < 2) return status("請先輸入問題。");
    const mine = ++run, btn = $("#askBtn"), started = Date.now();
    btn.disabled = true;
    $("#askResult").hidden = true;
    const tick = () => status(`正在查研究資料…（${Math.round((Date.now() - started) / 1000)} 秒）`);
    tick();
    const timer = setInterval(tick, 1000);
    let done = "";
    try {
      const r = await api.ask(q, state.age);
      if (mine === run) render(r, q);
    } catch (e) {
      done = e.message;
    } finally {
      clearInterval(timer);
      if (mine === run) {
        status(done);
        btn.disabled = false;
      }
    }
  }

  $("#askForm").addEventListener("submit", (e) => {
    e.preventDefault();
    ask($("#askInput").value);
  });
  refreshHealth();

  return {
    open() {
      renderIntro();
      refreshHealth();
      show("ask");
    },
  };
}
