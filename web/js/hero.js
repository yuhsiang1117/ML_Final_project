// Home hero: a row of swatches from beige to vivid. Their chroma labels are computed here
// (CIELAB, same formula as the analysis) and, on load, the vivid swatches turn from beige to
// their own colour while the number counts up: the project's point in one moment. It runs
// when the strip scrolls into view, since the strip now sits below the first screen.

import { rgbToLab, chroma } from "./color.js";
import { $, $$ } from "./ui.js";
import { loadAnime } from "./motion.js";

const BEIGE = "#D8C9AF"; // keep in sync with --beige in style.css
const hexToRgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
const chromaOf = (hex) => {
  const [, a, b] = rgbToLab(...hexToRgb(hex));
  return Math.round(chroma(a, b));
};

/** Threshold labels under the swatches, from stages.json. */
export function setScale(thresholds) {
  if (!thresholds) return;
  $("#scaleLow").textContent = `低彩度（< ${thresholds.low_chroma}）`;
  $("#scaleHigh").textContent = `高彩度（≥ ${thresholds.vivid}）`;
}

/** Resolves once at least half of the element is on screen. */
const inView = (node) => new Promise((resolve) => {
  const io = new IntersectionObserver((entries) => {
    if (entries.some((e) => e.isIntersecting)) { io.disconnect(); resolve(); }
  }, { threshold: 0.5 });
  io.observe(node);
});

export async function initHero() {
  const list = $(".hero-chips");
  list.dataset.run = ""; // tells the fallback in index.html that the modules are running
  const chips = $$(".hero-chip", list);
  for (const li of chips) {
    li.style.setProperty("--c", li.dataset.hex);
    li.dataset.c = String(chromaOf(li.dataset.hex));
    $(".chip-c", li).textContent = li.dataset.c;
  }

  const vivid = chips.filter((li) => li.classList.contains("vivid"));
  const finish = () => {
    list.classList.add("css-fade");
    vivid.forEach((li) => {
      li.classList.add("on");
      $(".chip-c", li).textContent = li.dataset.c;
    });
  };
  if (!document.documentElement.classList.contains("motion")) return finish();

  // start from beige and wait until the strip is on screen; if anime.js is slow or
  // offline by then, a CSS fade finishes the job
  const beigeC = chromaOf(BEIGE);
  vivid.forEach((li) => ($(".chip-c", li).textContent = String(beigeC)));
  const animeReady = loadAnime();
  await inView(list);
  const anime = await Promise.race([animeReady, new Promise((r) => setTimeout(() => r(null), 1400))]);
  if (!anime || list.classList.contains("css-fade")) return finish();

  const { animate, stagger } = anime;
  animate($$(".chip-swatch", list), { scaleY: [0, 1], duration: 700, delay: stagger(60), ease: "outExpo" });
  vivid.forEach((li, i) => {
    const swatch = $(".chip-swatch", li), num = $(".chip-c", li);
    const delay = 650 + i * 280, n = { v: beigeC };
    animate(swatch, {
      backgroundColor: [BEIGE, li.dataset.hex], duration: 900, delay, ease: "outQuad",
      onComplete: () => li.classList.add("on"),
    });
    animate(swatch, { y: [{ to: -10, duration: 280, ease: "outQuad" }, { to: 0, duration: 700, ease: "outBounce" }], delay });
    animate(n, {
      v: Number(li.dataset.c), duration: 900, delay, ease: "outQuad",
      onUpdate: () => (num.textContent = String(Math.round(n.v))),
    });
  });
}
