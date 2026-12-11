// Motion layer. Everything it touches is already drawn in its final state, so when anime.js
// cannot load (offline) or the user prefers reduced motion, nothing runs and the page stays still.

const ANIME_URL = "https://cdn.jsdelivr.net/npm/animejs@5.0.1/dist/bundles/anime.esm.min.js";
export const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");

let lib = null;
let loading = null;

/** Load anime.js once; resolves to the module or null. */
export function loadAnime() {
  if (reducedMotion.matches) return Promise.resolve(null);
  loading ??= import(ANIME_URL).then((m) => (lib = m), () => null);
  return loading;
}

/**
 * Grow the data marks of a freshly shown result (colour share bars, palette, stage dots).
 * Runs only when anime.js is already loaded, so nothing flashes from full to empty.
 */
export function revealResult(root) {
  if (!lib || reducedMotion.matches) return;
  const { animate, stagger } = lib;
  const bars = root.querySelectorAll(".color-list .bar > i, .palette-bar > i");
  if (bars.length) animate(bars, { scaleX: [0, 1], duration: 900, delay: stagger(60, { start: 120 }), ease: "outExpo" });
  const strip = root.querySelectorAll(".color-strip > i");
  if (strip.length) animate(strip, { scaleX: [0, 1], duration: 900, delay: stagger(70, { start: 160 }), ease: "outExpo" });
  const ages = root.querySelectorAll(".stage-strip li i");
  if (ages.length) animate(ages, { scaleX: [0, 1], duration: 620, delay: stagger(45, { start: 260 }), ease: "outQuart" });
  const dots = root.querySelectorAll(".cat-row li.on .cat-dot");
  if (dots.length) animate(dots, { scale: [0, 1], duration: 520, delay: stagger(30, { start: 220 }), ease: "outBack(2)" });
  const level = root.querySelector(".result-hero .vis-level span");
  if (level) animate(level, { opacity: [0, 1], translateY: [18, 0], duration: 800, delay: 60, ease: "outExpo" });
  const tiles = root.querySelectorAll(".suggest-band .suggest-list li");
  if (tiles.length) animate(tiles, { opacity: [0, 1], translateY: [24, 0], duration: 700, delay: stagger(60, { start: 300 }), ease: "outExpo" });
  const dot = root.querySelector(".verdict .vis-dot");
  if (dot) animate(dot, { scale: [0.2, 1], duration: 1000, delay: 80, ease: "outElastic(1, .5)" });
}
