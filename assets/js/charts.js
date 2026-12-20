// Small SVG plotting helpers. Charts are redrawn at the container's real pixel
// width, so text stays readable on a phone.
const NS = "http://www.w3.org/2000/svg";
export function el(tag, attrs = {}, parent) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}

function niceTicks(lo, hi, n = 5) {
  const span = hi - lo || 1, step0 = span / n, mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => span / s <= n) || mag * 10;
  const out = []; for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-12; v += step) out.push(+v.toFixed(12));
  return out;
}
function logTicks(lo, hi) {
  const out = []; for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) { const v = 10 ** e; if (v >= lo * 0.999 && v <= hi * 1.001) out.push(v); }
  return out;
}
export function fmt(v) {
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (a >= 1e5 || a < 1e-3) { const e = Math.floor(Math.log10(a)); const m = v / 10 ** e; return (Math.abs(m - 1) < 1e-9 ? "" : m.toFixed(1).replace(/\.0$/, "") + "×") + "10" + sup(e); }
  if (a >= 1000) return v.toLocaleString(document.documentElement.lang === "tr" ? "tr-TR" : "en-US", { maximumFractionDigits: 0 });
  return String(+v.toPrecision(3));
}
const SUP = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
function sup(n) { return String(n).split("").map((c) => SUP[c]).join(""); }

// frame(host, spec) -> {svg, sx, sy, plot, w, h}
export function frame(host, spec) {
  host.innerHTML = "";
  const W = Math.max(260, host.clientWidth || 600);
  const H = spec.height || Math.round(Math.min(360, Math.max(220, W * 0.55)));
  const m = Object.assign({ t: 14, r: 14, b: 42, l: 54 }, spec.margin || {});
  const svg = el("svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, class: "chart", role: "img",
    "aria-label": spec.label || "" }, host);
  if (spec.label) el("title", {}, svg).textContent = spec.label;
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const scale = (ax, a, b) => {
    if (ax.log) { const l0 = Math.log10(ax.domain[0]), l1 = Math.log10(ax.domain[1]); return (v) => a + (Math.log10(Math.max(v, 1e-300)) - l0) / (l1 - l0) * (b - a); }
    return (v) => a + (v - ax.domain[0]) / (ax.domain[1] - ax.domain[0]) * (b - a);
  };
  const sx = scale(spec.x, m.l, m.l + iw), sy = scale(spec.y, m.t + ih, m.t);
  const axes = el("g", { class: "axes" }, svg);
  const xt = spec.x.ticks || (spec.x.log ? logTicks(...spec.x.domain) : niceTicks(...spec.x.domain, Math.max(3, Math.floor(iw / 90))));
  const yt = spec.y.ticks || (spec.y.log ? logTicks(...spec.y.domain) : niceTicks(...spec.y.domain, Math.max(3, Math.floor(ih / 50))));
  for (const v of yt) {
    el("line", { x1: m.l, x2: m.l + iw, y1: sy(v), y2: sy(v), class: "grid" }, axes);
    el("text", { x: m.l - 7, y: sy(v), class: "tick", "text-anchor": "end", "dominant-baseline": "middle" }, axes).textContent = (spec.y.fmt || fmt)(v);
  }
  for (const v of xt) {
    el("line", { x1: sx(v), x2: sx(v), y1: m.t + ih, y2: m.t + ih + 4, class: "tickmark" }, axes);
    el("text", { x: sx(v), y: m.t + ih + 17, class: "tick", "text-anchor": "middle" }, axes).textContent = (spec.x.fmt || fmt)(v);
  }
  el("line", { x1: m.l, x2: m.l + iw, y1: m.t + ih, y2: m.t + ih, class: "axis" }, axes);
  if (spec.x.label) el("text", { x: m.l + iw / 2, y: H - 6, class: "axlabel", "text-anchor": "middle" }, axes).textContent = spec.x.label;
  if (spec.y.label) el("text", { x: 12, y: m.t + ih / 2, class: "axlabel", "text-anchor": "middle", transform: `rotate(-90 12 ${m.t + ih / 2})` }, axes).textContent = spec.y.label;
  const defs = el("defs", {}, svg);
  const id = "c" + Math.random().toString(36).slice(2, 8);
  const cp = el("clipPath", { id }, defs); el("rect", { x: m.l, y: m.t - 2, width: iw, height: ih + 4 }, cp);
  const plot = el("g", { "clip-path": `url(#${id})` }, svg);
  return { svg, sx, sy, plot, W, H, m, iw, ih };
}

export function line(f, pts, cls, extra = {}) {
  const d = pts.filter((p) => isFinite(p[0]) && isFinite(p[1])).map((p, i) => (i ? "L" : "M") + f.sx(p[0]).toFixed(1) + "," + f.sy(p[1]).toFixed(1)).join("");
  return el("path", Object.assign({ d, class: "ln " + (cls || "") }, extra), f.plot);
}
export function dots(f, pts, cls, r = 3, titles) {
  const g = el("g", { class: "dots " + (cls || "") }, f.plot);
  pts.forEach((p, i) => {
    const c = el("circle", { cx: f.sx(p[0]).toFixed(1), cy: f.sy(p[1]).toFixed(1), r }, g);
    if (titles) el("title", {}, c).textContent = titles(p, i);
  });
  return g;
}
export function text(f, x, y, s, cls, anchor = "start") {
  const t = el("text", { x, y, class: "ann " + (cls || ""), "text-anchor": anchor }, f.svg); t.textContent = s; return t;
}

// Redraw a chart whenever its host changes width.
export function responsive(host, draw) {
  let w = 0;
  const ro = new ResizeObserver(() => { if (Math.abs(host.clientWidth - w) > 4) { w = host.clientWidth; draw(); } });
  ro.observe(host); draw(); w = host.clientWidth;
  return { redraw: draw, stop: () => ro.disconnect() };
}
