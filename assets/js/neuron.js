// The activation playground: y = clip(b1 tanh a + b2 sigmoid a + b3 relu a + b4 a sigmoid a + b5 a).
import { frame, line, el, responsive } from "./charts.js?v=ec42908011";

export function init(root) {
  const sliders = Array.from(root.querySelectorAll("[data-beta]"));
  const host = root.querySelector("#neuron-chart");
  host.classList.remove("empty");
  const beta = () => sliders.map((s) => +s.value);
  const draw = () => {
    const b = beta();
    const f = frame(host, { height: 210, x: { domain: [-5, 5] }, y: { domain: [-5.6, 5.6], ticks: [-5, 0, 5] }, margin: { l: 34, b: 26 }, label: "activation" });
    el("rect", { x: f.m.l, y: f.sy(5.6), width: f.iw, height: f.sy(5) - f.sy(5.6), class: "band" }, f.plot);
    el("rect", { x: f.m.l, y: f.sy(-5), width: f.iw, height: f.sy(-5.6) - f.sy(-5), class: "band" }, f.plot);
    el("line", { x1: f.sx(0), x2: f.sx(0), y1: f.m.t, y2: f.m.t + f.ih, class: "grid" }, f.plot);
    const pts = [];
    for (let i = 0; i <= 200; i++) {
      const a = -5 + 10 * i / 200, sg = 1 / (1 + Math.exp(-a));
      const y = b[0] * Math.tanh(a) + b[1] * sg + b[2] * Math.max(0, a) + b[3] * a * sg + b[4] * a;
      pts.push([a, Math.max(-5, Math.min(5, y))]);
    }
    line(f, pts, "k-emns", { "stroke-width": 2.2 });
  };
  const ch = responsive(host, draw);
  sliders.forEach((s) => s.addEventListener("input", () => { s.nextElementSibling.textContent = (+s.value).toFixed(2); ch.redraw(); }));
  root.querySelector("[data-beta-reset]").addEventListener("click", () => {
    sliders.forEach((s, i) => { s.value = i === 0 ? 1 : 0; s.nextElementSibling.textContent = (+s.value).toFixed(2); }); ch.redraw();
  });
}
