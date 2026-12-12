// Home page extras: the 說明 dialog (research background) and the 專案說明 band.
// The dialog opens and closes declaratively (command / commandfor, closedby="any"); the two
// fallbacks below cover browsers without those attributes. The band is drawn lit; with motion
// allowed it is "armed" here, so each pipeline step lights up and the numbers count up as they
// scroll into view.

import { $, $$ } from "./ui.js";
import { initTrain } from "./train.js";

export function initAbout() {
  initDialog();
  initMethod();
  initTrain();
}

function initDialog() {
  const dialog = $("#bgDialog");
  if (!dialog) return;

  // Invoker commands: Safari before 26.2, Chrome before 135, Firefox before 144.
  if (!("commandForElement" in HTMLButtonElement.prototype)) {
    document.addEventListener("click", (e) => {
      const btn = e.target.closest?.("button[commandfor]");
      const target = btn && document.getElementById(btn.getAttribute("commandfor"));
      if (!(target instanceof HTMLDialogElement)) return;
      const cmd = btn.getAttribute("command");
      if (cmd === "show-modal" && !target.open) target.showModal();
      else if (cmd === "close" && target.open) target.close();
    });
  }

  // Light dismiss where closedby is missing (Safari). Test the pointer position, not the
  // target: the dialog is also the target for its own padding.
  if (!("closedBy" in HTMLDialogElement.prototype)) {
    const outside = (e) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    let pressedOutside = false;
    dialog.addEventListener("pointerdown", (e) => { pressedOutside = outside(e); });
    dialog.addEventListener("pointerup", (e) => { if (pressedOutside && outside(e)) dialog.close(); });
  }

  // reopen at the top
  dialog.addEventListener("toggle", (e) => { if (e.newState === "open") dialog.scrollTop = 0; });
}

const easeOut = (t) => 1 - (1 - t) ** 3;

function countUp(node, delay) {
  const to = Number(node.dataset.count);
  const dec = Number(node.dataset.dec || 0);
  const start = performance.now() + delay;
  const tick = (now) => {
    const t = Math.min(1, Math.max(0, (now - start) / 1300));
    node.textContent = (to * easeOut(t)).toFixed(dec);
    if (t < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

function initMethod() {
  const band = $("#method");
  if (!band || !document.documentElement.classList.contains("motion")) return;

  const counters = $$("[data-count]", band);
  counters.forEach((n) => (n.textContent = (0).toFixed(Number(n.dataset.dec || 0))));
  band.dataset.armed = "";

  const parts = [...$$(".flow > li", band), $(".stats", band), $(".models", band), $(".arch", band)];
  const io = new IntersectionObserver((entries) => {
    for (const e of entries) {
      if (!e.isIntersecting) continue;
      io.unobserve(e.target);
      e.target.classList.add("is-live");
      if (e.target.matches(".stats")) counters.forEach((n, i) => countUp(n, i * 120));
    }
  }, { threshold: 0.35 });
  parts.forEach((p) => io.observe(p));
}
