// sRGB ⇄ CIELAB (D65) helpers used by the demo-mode analysis and the result UI.

const Xn = 0.95047, Yn = 1.0, Zn = 1.08883;
const EPS = 216 / 24389, KAPPA = 24389 / 27;

export const toLinear = (c) => {
  c /= 255;
  return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4;
};
const toGamma = (c) => (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055);

const f = (t) => (t > EPS ? Math.cbrt(t) : (KAPPA * t + 16) / 116);
const finv = (t) => (t ** 3 > EPS ? t ** 3 : (116 * t - 16) / KAPPA);

export function rgbToLab(r, g, b) {
  const R = toLinear(r), G = toLinear(g), B = toLinear(b);
  const X = 0.4124564 * R + 0.3575761 * G + 0.1804375 * B;
  const Y = 0.2126729 * R + 0.7151522 * G + 0.0721750 * B;
  const Z = 0.0193339 * R + 0.1191920 * G + 0.9503041 * B;
  const fx = f(X / Xn), fy = f(Y / Yn), fz = f(Z / Zn);
  return [116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)];
}

function labToLinearRgb(L, a, b) {
  const fy = (L + 16) / 116, fx = fy + a / 500, fz = fy - b / 200;
  const X = Xn * finv(fx), Y = Yn * finv(fy), Z = Zn * finv(fz);
  return [
    3.2404542 * X - 1.5371385 * Y - 0.4985314 * Z,
    -0.9692660 * X + 1.8760108 * Y + 0.0415560 * Z,
    0.0556434 * X - 0.2040259 * Y + 1.0572252 * Z,
  ];
}

export function labToRgb(L, a, b) {
  return labToLinearRgb(L, a, b).map((c) => Math.round(Math.min(1, Math.max(0, toGamma(c))) * 255));
}

/** LCh → hex, reducing chroma until the colour fits in sRGB. */
export function lchToHex(L, C, hDeg) {
  const h = (hDeg * Math.PI) / 180;
  for (let c = C; c >= 0; c -= 2) {
    const lin = labToLinearRgb(L, c * Math.cos(h), c * Math.sin(h));
    if (lin.every((v) => v >= -0.001 && v <= 1.001)) return rgbToHex(...labToRgb(L, c * Math.cos(h), c * Math.sin(h)));
  }
  return rgbToHex(...labToRgb(L, 0, 0));
}

export const rgbToHex = (r, g, b) => "#" + [r, g, b].map((v) => v.toString(16).padStart(2, "0")).join("").toUpperCase();
export const labToHex = (L, a, b) => rgbToHex(...labToRgb(L, a, b));

export const chroma = (a, b) => Math.hypot(a, b);
export const hue = (a, b) => ((Math.atan2(b, a) * 180) / Math.PI + 360) % 360;
export const deltaE76 = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);

/** WCAG relative luminance from linear RGB channel means. */
export const relLuminance = (rLin, gLin, bLin) => 0.2126 * rLin + 0.7152 * gLin + 0.0722 * bLin;
export const contrastRatio = (l1, l2) => (Math.max(l1, l2) + 0.05) / (Math.min(l1, l2) + 0.05);

/** CIEDE2000 colour difference (Sharma, Wu & Dalal 2005). */
export function deltaE2000([L1, a1, b1], [L2, a2, b2]) {
  const rad = Math.PI / 180, deg = 180 / Math.PI;
  const C1 = Math.hypot(a1, b1), C2 = Math.hypot(a2, b2), Cb = (C1 + C2) / 2;
  const G = 0.5 * (1 - Math.sqrt(Cb ** 7 / (Cb ** 7 + 25 ** 7)));
  const ap1 = (1 + G) * a1, ap2 = (1 + G) * a2;
  const Cp1 = Math.hypot(ap1, b1), Cp2 = Math.hypot(ap2, b2);
  const hp = (b, ap) => (b === 0 && ap === 0 ? 0 : (Math.atan2(b, ap) * deg + 360) % 360);
  const hp1 = hp(b1, ap1), hp2 = hp(b2, ap2);
  const dL = L2 - L1, dC = Cp2 - Cp1;
  let dh = 0;
  if (Cp1 * Cp2 !== 0) {
    dh = hp2 - hp1;
    if (dh > 180) dh -= 360; else if (dh < -180) dh += 360;
  }
  const dH = 2 * Math.sqrt(Cp1 * Cp2) * Math.sin((dh / 2) * rad);
  const Lb = (L1 + L2) / 2, Cpb = (Cp1 + Cp2) / 2;
  let hb = hp1 + hp2;
  if (Cp1 * Cp2 !== 0) {
    if (Math.abs(hp1 - hp2) <= 180) hb /= 2;
    else hb = hp1 + hp2 < 360 ? (hb + 360) / 2 : (hb - 360) / 2;
  }
  const T = 1 - 0.17 * Math.cos((hb - 30) * rad) + 0.24 * Math.cos(2 * hb * rad)
    + 0.32 * Math.cos((3 * hb + 6) * rad) - 0.2 * Math.cos((4 * hb - 63) * rad);
  const dTheta = 30 * Math.exp(-(((hb - 275) / 25) ** 2));
  const Rc = 2 * Math.sqrt(Cpb ** 7 / (Cpb ** 7 + 25 ** 7));
  const Sl = 1 + (0.015 * (Lb - 50) ** 2) / Math.sqrt(20 + (Lb - 50) ** 2);
  const Sc = 1 + 0.045 * Cpb, Sh = 1 + 0.015 * Cpb * T;
  const Rt = -Math.sin(2 * dTheta * rad) * Rc;
  return Math.sqrt((dL / Sl) ** 2 + (dC / Sc) ** 2 + (dH / Sh) ** 2 + Rt * (dC / Sc) * (dH / Sh));
}

/**
 * Fixed LCh regions with the client's 14-class label set (紅 橙 黃 綠 藍 紫 粉紅 棕 米色 黑 白 灰 …).
 * Names the clean colours we suggest; photo colours use colorName.
 */
export function colorNameRule([L, a, b]) {
  const C = chroma(a, b), h = hue(a, b);
  if (C < 6) return L > 85 ? "白" : L > 30 ? "灰" : "黑";
  if (C < 20 && h >= 50 && h < 100 && L >= 60) return "米色";
  if (h >= 20 && h < 80 && L < 58 && C < 45) return "棕";
  if (h >= 345 || h < 40) return L > 65 ? "粉紅" : "紅";
  if (h < 78) return "橙";
  if (h < 110) return "黃";
  if (h < 200) return "綠";
  if (h < 290) return "藍";
  return L > 65 && C < 40 ? "粉紅" : "紫";
}

let nameModel = null;

/** Load the colour-name weights (written by experiments/colorname_model.py, shared with the server). */
export async function loadNameModel() {
  nameModel ??= await fetch("data/color_names.json").then((r) => (r.ok ? r.json() : null)).catch(() => null);
}

/** Everyday name of a colour measured in a photo: logistic regression, same as color.py's color_name. */
export function colorName(lab) {
  if (!nameModel) return colorNameRule(lab);
  const C = chroma(lab[1], lab[2]), h = Math.atan2(lab[2], lab[1]), L = lab[0] / 100, w = C / (C + 8);
  const x = [L, L * L, C / 100, Math.min(C, 20) / 20,
    ...[1, 2, 3].flatMap((k) => [w * Math.cos(k * h), w * Math.sin(k * h)]),
    L * w * Math.cos(h), L * w * Math.sin(h), (L * C) / 100];
  const score = nameModel.coef.map((row, i) => row.reduce((s, v, j) => s + v * x[j], nameModel.intercept[i]));
  return nameModel.names[score.indexOf(Math.max(...score))];
}

/** Infant colour category (Skelton et al., 2022: blue, red, yellow, green, purple) or null. */
export function infantCategory([, a, b], minChroma = 20) {
  if (chroma(a, b) < minChroma) return null;
  const h = hue(a, b);
  if (h >= 345 || h < 50) return "紅";
  if (h >= 78 && h < 110) return "黃";
  if (h >= 110 && h < 200) return "綠";
  if (h >= 200 && h < 290) return "藍";
  if (h >= 290) return "紫";
  return null;
}

export const isBlue = ([, a, b]) => { const h = hue(a, b); return h >= 200 && h < 290; };
export const isYellow = ([, a, b]) => { const h = hue(a, b); return h >= 78 && h < 110; };

/** low / mid / high chroma band for infants (thresholds from stages.json). */
export const chromaLevel = (C, low = 20, vivid = 40) => (C < low ? "low" : C < vivid ? "mid" : "high");
