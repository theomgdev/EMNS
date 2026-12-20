// The live parameter field at the top of the page.
import { liveWorker } from "./pool.js?v=454997c82e";

const MAX_STEPS = 30000;

export function init(root, T, canWork) {
  const canvas = root.querySelector("#hero-canvas");
  const ctx = canvas.getContext("2d");
  const btn = root.querySelector("[data-hero-toggle]");
  const dot = root.querySelector("[data-live]");
  const ro = Object.fromEntries(Array.from(root.querySelectorAll("[data-ro]")).map((e) => [e.dataset.ro, e]));
  const reducedNote = document.querySelector("[data-reduced]");
  const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let worker = null, meta = null, snap = null, userPaused = reduced, visible = false, step = 0.02, layout = null, done = false;
  if (reduced && reducedNote) reducedNote.hidden = false;

  const css = () => { const s = getComputedStyle(document.documentElement); return { ink: s.getPropertyValue("--ink").trim(), ghost: s.getPropertyValue("--c-ghost").trim(), muted: s.getPropertyValue("--ink-3").trim(), accent: s.getPropertyValue("--accent").trim() }; };
  let C = css();
  document.addEventListener("themechange", () => { C = css(); draw(); });
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { C = css(); draw(); });

  function computeLayout() {
    if (!meta) return null;
    const W = canvas.clientWidth || 500;
    const rows = []; // [label, startIndex, count]
    let idx = 0;
    meta.slices.forEach(([start, nOut, nIn], l) => {
      const width = 10 + 3 * nIn;
      for (let j = 0; j < nOut; j++) rows.push([j === 0 ? (l === meta.slices.length - 1 ? "out" : "L" + (l + 1)) : "", start + j * width, width, l]);
      idx = start + nOut * width;
    });
    const maxRow = Math.max(...rows.map((r) => r[2]));
    const ghostN = meta.kinds.length - meta.nReal;
    for (let g = 0; g < ghostN; g += maxRow) rows.push([g === 0 ? "ghost" : "", meta.nReal + g, Math.min(maxRow, ghostN - g), 99]);
    const left = 40, pitch = Math.max(7, Math.min(15, (W - left - 6) / maxRow));
    const rowH = pitch * 0.98, gap = pitch * 0.7;
    let y = pitch * 0.9, prevL = 0;
    const pos = new Array(meta.kinds.length);
    const labels = [];
    rows.forEach(([lab, s, n, l]) => {
      if (l !== prevL) y += gap; prevL = l;
      if (lab) labels.push([lab, y]);
      for (let k = 0; k < n; k++) pos[s + k] = [left + pitch * (k + 0.5), y];
      y += rowH;
    });
    const H = Math.ceil(y + pitch * 0.4);
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    canvas.style.height = H + "px"; canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { pos, labels, R: pitch * 0.36, W, H };
  }

  function draw() {
    if (!layout || !snap) return;
    const { pos, labels, R, W, H } = layout;
    ctx.clearRect(0, 0, W, H);
    ctx.font = "10px 'JetBrains Mono', ui-monospace, monospace"; ctx.fillStyle = C.muted; ctx.textBaseline = "middle";
    labels.forEach(([s, y]) => ctx.fillText(s, 4, y));
    // importance as percentile among real parameters
    let pct = null;
    if (snap.H) {
      const idx = Array.from(snap.H, (_, i) => i).sort((a, b) => snap.H[a] - snap.H[b]);
      pct = new Float32Array(snap.H.length); idx.forEach((i, k) => { pct[i] = k / (idx.length - 1); });
    }
    for (let i = 0; i < pos.length; i++) {
      const [x, y] = pos[i], r = snap.r[i], ghost = i >= meta.nReal;
      const lw = 0.45 + r * R * 2.1;
      const rad = Math.max(1, R - lw / 2 + 0.4);
      ctx.beginPath(); ctx.arc(x, y, rad, 0, Math.PI * 2);
      if (!ghost) {
        ctx.globalAlpha = pct ? 0.07 + 0.88 * Math.pow(pct[i], 1.6) : 0.12;
        ctx.fillStyle = C.ink; ctx.fill(); ctx.globalAlpha = 1;
        ctx.setLineDash([]); ctx.strokeStyle = C.ink;
      } else { ctx.setLineDash([1.6, 1.6]); ctx.strokeStyle = C.ghost; }
      ctx.lineWidth = lw; ctx.stroke();
    }
    ctx.setLineDash([]);
  }

  function setPaused(p) {
    if (worker) worker.postMessage({ type: "hero-pause", paused: p || !visible || document.hidden || done });
    const showPaused = p || done;
    dot.classList.toggle("paused", showPaused || !visible);
    btn.textContent = showPaused ? btn.dataset.resume : btn.dataset.pause;
  }
  function start() {
    if (!canWork) return;
    if (worker) worker.terminate();
    done = false;
    worker = liveWorker();
    worker.onmessage = (ev) => {
      const m = ev.data;
      if (m.kind === "init") { meta = m; layout = computeLayout(); return; }
      if (m.kind !== "progress") return;
      snap = m; draw();
      ro.step.textContent = m.epoch.toLocaleString(T.lang === "tr" ? "tr-TR" : "en-US");
      ro.mse.textContent = m.mse.toFixed(4);
      ro.rReal.textContent = m.rReal.toFixed(3);
      ro.rGhost.textContent = m.rGhost.toFixed(3);
      ro.spear.textContent = m.spear === null ? "…" : (m.spear >= 0 ? "+" : "") + m.spear.toFixed(2);
      if (m.epoch >= MAX_STEPS && !done) { done = true; setPaused(true); }
    };
    worker.postMessage({ type: "hero", seed: 0, step, order: "post", uniform: true, chunk: 30, interval: 50 });
    setPaused(userPaused);
  }

  btn.addEventListener("click", () => {
    if (done) { userPaused = false; start(); return; }
    if (reducedNote) reducedNote.hidden = true;
    userPaused = !userPaused; setPaused(userPaused);
  });
  root.querySelectorAll("[data-hero-step]").forEach((b) => b.addEventListener("click", () => {
    root.querySelectorAll("[data-hero-step]").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
    step = +b.dataset.heroStep; snap = null; start();
  }));
  new IntersectionObserver((e) => { visible = e[0].isIntersecting; setPaused(userPaused); }).observe(root);
  document.addEventListener("visibilitychange", () => setPaused(userPaused));
  let rw = canvas.clientWidth;
  new ResizeObserver(() => { if (Math.abs(canvas.clientWidth - rw) > 4) { rw = canvas.clientWidth; layout = computeLayout(); draw(); } }).observe(canvas);
  start();
}
