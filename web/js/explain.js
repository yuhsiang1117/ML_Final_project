// "Why this result": turns the two checks behind the visibility level into one sentence, two bars and the working.

import { COLOR_CUTS, LEVELS, LIGHT_CUTS, levelOf, visibilityChecks } from "./mock.js";
import { $, MAX_AGE, VIS, fillList } from "./ui.js";

const CHECKS = {
  color: { cuts: COLOR_CUTS, from: 0, to: 60, text: { high: "顏色夠鮮豔", mid: "顏色有一點鮮豔", low: "顏色偏淡" } },
  light: { cuts: LIGHT_CUTS, from: 1, to: 6, text: { high: "和背景的明暗差很多", mid: "和背景的明暗有一點差別", low: "和背景的明暗差不多" } },
};
const rank = (level) => LEVELS.indexOf(level);

/** Place a value on a bar whose three levels are equally wide. */
function place(v, { cuts: [mid, high], from, to }) {
  const stops = [from, mid, high, to];
  const i = v < mid ? 0 : v < high ? 1 : 2;
  const t = (v - stops[i]) / (stops[i + 1] - stops[i]);
  return (i + Math.min(1, Math.max(0, t))) / 3;
}

/** `level` is the result to explain. Server values arrive rounded, so a check right on a limit follows it. */
export function explain(stage, result, level, table) {
  const values = visibilityChecks(stage, result.colors, result.features.contrast_ratio, table);
  const checks = Object.entries(CHECKS).map(([id, c]) => {
    const { raw, value } = values[id];
    const own = levelOf(value, c.cuts);
    return { id, raw, value, level: rank(own) > rank(level) ? level : own, rawLevel: levelOf(raw, c.cuts), at: place(value, c), rawAt: place(raw, c) };
  });
  if (!checks.some((c) => c.level === level)) checks.reduce((a, b) => (b.at > a.at ? b : a)).level = level;

  // a colour that is vivid in the photo but not for this age is not a pale colour
  const text = (c) => (c.id === "color" && c.level === "low" && c.rawLevel === "high"
    ? "這個月齡還不容易看出它的顏色" : CHECKS[c.id].text[c.level]);
  const [first, second] = [...checks].sort((a, b) => rank(a.level) - rank(b.level));
  const reason = `${text(first)}，${first.level === second.level ? "" : "但"}${text(second)}。`;
  return { checks, reason, tie: first.level === second.level };
}

/** The level only ever rises with age, so its first and last stage tell the whole story. */
export function ageEffect(stages, visibility) {
  const shown = stages.filter((s) => s.min <= MAX_AGE);
  const first = visibility[shown[0].id], last = visibility[shown.at(-1).id];
  if (first === last) return `這件物品從出生到 ${MAX_AGE} 個月都是「${VIS[first].label}」。`;
  const change = shown.find((s) => visibility[s.id] === last);
  return `同一件物品，${shown[0].label}時是「${VIS[first].label}」，到 ${change.label}變成「${VIS[last].label}」。`;
}

export function renderWhy(stage, result, level, config) {
  const { checks, reason, tie } = explain(stage, result, level, config.babyview);
  $("#visWhy").textContent = reason;
  $("#reasonTitle").textContent = `為什麼是「${VIS[level].label}」？`;
  $("#whyRule").textContent = tie ? "我們看兩件事，這次兩項的結果一樣。" : "我們看兩件事，用結果比較好的那一項。";
  $("#whyBaby").textContent = `${stage.label}寶寶看到的`;
  for (const c of checks) {
    const li = $(`#check-${c.id}`), used = !tie && c.level === level;
    li.className = `check lvl-${c.level}`;
    li.style.setProperty("--v", c.at);
    li.style.setProperty("--raw", c.rawAt);
    $(".check-level", li).textContent = VIS[c.level].label;
    $(".check-used", li).hidden = !used;
  }
  $("#ageEffect").textContent = ageEffect(config.stages, result.visibility);

  const [color, light] = checks;
  const cuts = ([mid, high]) => `${mid} 以上是普通，${high} 以上是明顯`;
  fillList($("#howSteps"), [
    "量照片裡的顏色和明暗。這一步和月齡無關。",
    `依 ${stage.label}寶寶的視覺能力調整：彩度 ${color.raw.toFixed(1)} → ${color.value.toFixed(1)}，明暗對比 ${light.raw.toFixed(2)} → ${light.value.toFixed(2)}。`,
    `兩項各分三級。彩度 ${cuts(COLOR_CUTS)}；明暗對比 ${cuts(LIGHT_CUTS)}。`,
    `用比較好的那一項當結果：${VIS[level].label}。`,
  ]);
}
