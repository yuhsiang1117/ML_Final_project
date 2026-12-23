// Language switch. The app is written in Chinese; in English mode this module swaps the text on the page
// using en.js, as it appears, and remembers the Chinese so the switch works both ways without a reload.
// Text with no translation stays in Chinese. New text: add it to en.js (EXACT, or PATTERNS when it has values in it).

import { EXACT, PATTERNS } from "./en.js";

const KEY = "bbb.lang";
const CJK = /[\u4e00-\u9fff]/;
const ATTRS = ["aria-label", "placeholder", "title", "alt"];
const root = document.documentElement;
const seen = new WeakMap(); // node → { "" or attribute: { zh, shown } }
let lang = "zh";

function translate(text) {
  const key = text.replace(/\s+/g, " ").trim();
  if (!CJK.test(key)) return text;
  let out = Object.hasOwn(EXACT, key) ? EXACT[key] : undefined;
  for (let i = 0; out === undefined && i < PATTERNS.length; i++) {
    const m = key.match(PATTERNS[i][0]);
    if (m) out = PATTERNS[i][1](translate, ...m.slice(1));
  }
  return out === undefined ? text : text.match(/^\s*/)[0] + out + text.match(/\s*$/)[0];
}

/** Text for the current language, for the few places that are not on the page (dialogs, form values). */
export const t = (zh) => (lang === "en" ? translate(zh) : zh);

function swap(node, attr, now, write) {
  let known = seen.get(node);
  if (!known?.[attr] && !CJK.test(now)) return;
  if (!known) seen.set(node, (known = {}));
  if (known[attr]?.shown !== now) known[attr] = { zh: now }; // the app wrote something new
  const next = (known[attr].shown = t(known[attr].zh));
  if (next !== now) write(next);
}

const swapText = (n) => swap(n, "", n.data, (v) => (n.data = v));
const swapAttr = (n, a) => n.hasAttribute(a) && swap(n, a, n.getAttribute(a), (v) => n.setAttribute(a, v));

function walk(node) {
  if (node.nodeType === Node.TEXT_NODE) return swapText(node);
  if (node.nodeType !== Node.ELEMENT_NODE || /^(script|style|textarea)$/i.test(node.tagName)) {
    if (node.tagName === "TEXTAREA") swapAttr(node, "placeholder");
    return;
  }
  ATTRS.forEach((a) => swapAttr(node, a));
  node.childNodes.forEach(walk);
}

const observer = new MutationObserver((changes) => {
  for (const c of changes) {
    if (c.type === "childList") c.addedNodes.forEach(walk);
    else if (c.type === "attributes") swapAttr(c.target, c.attributeName);
    else swapText(c.target);
  }
});

function setLang(next) {
  lang = next;
  root.lang = lang === "en" ? "en" : "zh-Hant";
  button.title = lang === "en" ? "中文" : "English";
  button.setAttribute("aria-label", lang === "en" ? "切換成中文" : "Switch to English");
  observer.disconnect();
  walk(root);
  if (lang === "en") observer.observe(root, { subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: ATTRS });
}

const button = document.querySelector("#langBtn");
button.addEventListener("click", () => {
  const next = lang === "en" ? "zh" : "en";
  try { localStorage.setItem(KEY, next); } catch {}
  setLang(next);
});

if (root.lang === "en") setLang("en"); // set in index.html before first paint
root.classList.remove("lang-wait");
