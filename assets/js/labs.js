// The four labs and the charts of the paper's own numbers.
import { frame, line, dots, el, text, responsive, fmt } from "./charts.js?v=c50db1f730";
import { runJob } from "./pool.js?v=c50db1f730";

const $ = (s, r = document) => r.querySelector(s);
const radio = (root, name) => { const c = root.querySelector(`input[name="${name}"]:checked`); return c ? c.value : null; };
const setRadio = (root, name, v) => { const c = root.querySelector(`input[name="${name}"][value="${v}"]`); if (c) c.checked = true; };
const f3 = (v) => (v === null || v === undefined || !isFinite(v) ? "–" : v.toFixed(3));
const f4 = (v) => (v === null || v === undefined || !isFinite(v) ? "–" : v.toFixed(4));
const loc = (T) => (T.lang === "tr" ? "tr-TR" : "en-US");
const num = (T, v) => Math.round(v).toLocaleString(loc(T));
const fill = (s, ...a) => a.reduce((o, v, i) => o.replace(`{${i}}`, v), s);

function runner(root, T) {
  const btn = $("[data-run]", root), bar = $(".progress i", root), status = $(".status", root);
  return {
    btn,
    busy(on) { btn.textContent = on ? T.lab.stop : T.lab.again; btn.classList.toggle("is-running", on); if (!on) bar.style.width = "100%"; else bar.style.width = "0"; },
    prog(f, msg) { bar.style.width = Math.round(100 * Math.min(1, f)) + "%"; if (msg !== undefined) status.textContent = msg; },
    say(msg) { status.textContent = msg; },
  };
}
function seedOf(root) { const v = Math.floor(+$("[data-seed]", root).value); return isFinite(v) && v >= 0 ? v % 10000 : 0; }
function charted(id, draw) {
  const h = document.getElementById(id); if (!h) return null;
  h.classList.remove("empty");
  return responsive(h, () => draw(h));
}

// ------------------------------------------------------------------ paper charts
let e1 = null, e4 = null, paperDone = false;
async function data() {
  if (!e1) [e1, e4] = await Promise.all([fetch(new URL("../data/e1.json", import.meta.url)).then((r) => r.json()), fetch(new URL("../data/e4.json", import.meta.url)).then((r) => r.json())]);
}
function dotRows(host, rows, opts) {
  // rows: [{label, cls, values, mean}]
  const rowH = 38;
  const f = frame(host, { height: rows.length * rowH + 44, x: opts.x, y: { domain: [0, rows.length], ticks: [] }, margin: { l: 12, r: 16, t: 6, b: 38 }, label: opts.label });
  rows.forEach((r, i) => {
    const y = 6 + i * rowH;
    text(f, f.m.l, y + 12, r.label, r.hl ? "strong" : "");
    if (r.mean !== undefined) el("line", { x1: f.sx(r.mean), x2: f.sx(r.mean), y1: y + 16, y2: y + 34, class: "ln meanbar " + r.cls }, f.svg);
    const g = el("g", { class: "dots " + r.cls }, f.svg);
    r.values.forEach((v, k) => {
      const c = el("circle", { cx: f.sx(v), cy: y + 25 + ((k % 3) - 1) * 3.2, r: 3.4, "fill-opacity": 0.7 }, g);
      el("title", {}, c).textContent = `${r.label}: ${fmt(v)}`;
    });
  });
  if (opts.ref !== undefined) { el("line", { x1: f.sx(opts.ref), x2: f.sx(opts.ref), y1: 4, y2: f.H - f.m.b, class: "ln k-ink2 dashed faint" }, f.svg); }
  return f;
}
export async function paperCharts(T) {
  if (paperDone) return; paperDone = true;
  await data();
  const names = T.lang === "tr"
    ? { "mean predictor": "Ortalamayı tahmin et", "linear least squares": "Doğrusal en küçük kareler", "EMNS (released code)": "EMNS, yayımlanan", "EMNS, resistance frozen": "EMNS, direnç donmuş", "EMNS, no resistance (r=0)": "EMNS, direnç yok (r = 0)", "EMNS, no early stop": "EMNS, erken durma yok", "EMNS, fixed tanh neurons": "EMNS, sabit tanh nöronlar", "(1+1)-ES, 1/5 rule, EMNS net": "(1+1)-ES, EMNS ağı", "(1+1)-ES, 1/5 rule, tanh MLP": "(1+1)-ES, tanh MLP [3,16,16,1]", "Adam, tanh MLP [3, 8, 5, 1], val. stop": "Adam, tanh MLP [3,8,5,1]", "Adam, tanh MLP [3, 16, 16, 1], val. stop": "Adam, tanh MLP [3,16,16,1]" }
    : { "mean predictor": "Predict the mean", "linear least squares": "Linear least squares", "EMNS (released code)": "EMNS, released", "EMNS, resistance frozen": "EMNS, resistance frozen", "EMNS, no resistance (r=0)": "EMNS, no resistance (r = 0)", "EMNS, no early stop": "EMNS, no early stop", "EMNS, fixed tanh neurons": "EMNS, fixed tanh neurons", "(1+1)-ES, 1/5 rule, EMNS net": "(1+1)-ES, EMNS network", "(1+1)-ES, 1/5 rule, tanh MLP": "(1+1)-ES, tanh MLP [3,16,16,1]", "Adam, tanh MLP [3, 8, 5, 1], val. stop": "Adam, tanh MLP [3,8,5,1]", "Adam, tanh MLP [3, 16, 16, 1], val. stop": "Adam, tanh MLP [3,16,16,1]" };
  const cls = (m) => (m.startsWith("EMNS") ? "k-emns" : m.startsWith("(1+1)") ? "k-es" : m.startsWith("Adam") ? "k-adam" : "k-ink2");
  const rows = e1.table.filter((r) => names[r.method]).map((r) => ({ label: `${names[r.method]}  ·  ${r.mean.toFixed(4)}`, cls: cls(r.method), values: r.seeds, mean: r.mean, hl: r.method === "EMNS (released code)" }));
  charted("l2-paper", (h) => dotRows(h, rows, { x: { domain: [0.0012, 0.1], log: true, label: T.lab2.paperX, ticks: [0.002, 0.005, 0.01, 0.02, 0.05, 0.1] }, label: T.lab2.paperH }));
  const m3 = T.lab3.methods, tr = T.lang === "tr";
  const order = [["released", m3.released[0], "k-emns"], ["rand-resist", m3["rand-resist"][0], "k-ghost"], ["ZO-resist", m3["zo-resist"][0], "k-zo"], ["FD-resist", m3["fd-resist"][0], "k-fd"],
    ["ZO-anchor", m3["zo-anchor"][0], "k-misc"], ["FD-anchor", tr ? "FD çapa" : "FD anchor", "k-misc"], ["Adam sequential", tr ? "Adam, sıralı" : "Adam, sequential", "k-adam"], ["Adam + EWC (GN)", "Adam + EWC (Gauss-Newton)", "k-adam"]];
  const rows3 = order.map(([k, n, c]) => { const v = e4[k].map((x) => x.AB); const m = v.reduce((a, b) => a + b, 0) / v.length; return { label: `${n}  ·  ${m.toFixed(3)}`, cls: c, values: v, mean: m }; });
  const aa = e4.released.reduce((a, x) => a + x.AA, 0) / e4.released.length;
  charted("l3-paper", (h) => dotRows(h, rows3, { x: { domain: [0, 0.26], label: T.lab3.paperX }, ref: aa, label: T.lab3.paperH }));
}

// ------------------------------------------------------------------ lab 1
const KIND_CLS = (k) => (k === "ghost" ? "ghost" : k.startsWith("agg") ? "agg" : k.startsWith("act") ? "act" : "syn");
const KCLS = { agg: "k-misc", act: "k-zo", syn: "k-ink", ghost: "k-ghost hollow" };
const PAPER_CELLS = {
  "post|0.02": { rTop: "0.150", rReal: "0.150", rGhost: "0.150", spear: "0.009 ± 0.060" },
  "post|1": { rTop: "0.163", rReal: "0.165", rGhost: "0.162", spear: "−0.015 ± 0.054" },
  "pre|0.02": { rTop: "0.150", rReal: "0.150", rGhost: "0.150", spear: "0.008 ± 0.036" },
  "pre|1": { rTop: "0.157", rReal: "0.162", rGhost: "0.161", spear: "0.016 ± 0.051" },
};
function lab1(root, T) {
  const L = T.lab1, R = runner(root, T);
  const PRE = {
    audit: { order: "post", step: "0.02", init: "handset", ghosts: "0", epochs: "10000", early: true },
    ghost: { order: "post", step: "0.02", init: "uniform", ghosts: "100", epochs: "10000", early: false },
    eq2: { order: "post", step: "1", init: "uniform", ghosts: "100", epochs: "10000", early: false },
    pre: { order: "pre", step: "1", init: "uniform", ghosts: "100", epochs: "10000", early: false },
  };
  const chips = root.querySelectorAll("[data-preset]");
  chips.forEach((c) => c.addEventListener("click", () => {
    const p = PRE[c.dataset.preset];
    chips.forEach((x) => x.setAttribute("aria-pressed", String(x === c)));
    for (const k of ["order", "step", "init", "ghosts", "epochs"]) setRadio(root, "l1-" + k, p[k]);
    $("[data-early]", root).checked = p.early;
  }));
  root.querySelectorAll(".controls input").forEach((i) => i.addEventListener("change", () => chips.forEach((x) => x.setAttribute("aria-pressed", "false"))));
  const legend = $("#l1-legend");
  legend.innerHTML = Object.entries(L.kinds).map(([k, n]) => `<span><i class="sw c-sw-${{ agg: "misc", act: "zo", syn: "ink", ghost: "ghost" }[k]}"></i>${n}</span>`).join("");
  let job = null, lossChart = null, curve = [];
  const drawLoss = (h) => {
    const ys = curve.filter((v) => v > 0);
    const lo = ys.length ? Math.min(...ys) : 0.005, hi = ys.length ? Math.max(...ys) : 0.1;
    const f = frame(h, { x: { domain: [0, cfg.epochs], label: L.cLossX }, y: { domain: [lo * 0.85, hi * 1.15], log: true, label: L.cLossY }, label: L.cLoss });
    line(f, curve.map((v, i) => [i * (stepsDone / Math.max(1, curve.length - 1)), v]), "k-emns");
  };
  let cfg = {}, stepsDone = 0;
  R.btn.addEventListener("click", async () => {
    if (job) { job.cancel(); job = null; R.busy(false); return; }
    cfg = { type: "audit", seed: seedOf(root), order: radio(root, "l1-order"), step: +radio(root, "l1-step"), init: radio(root, "l1-init"),
      ghosts: +radio(root, "l1-ghosts"), epochs: +radio(root, "l1-epochs"), patience: $("[data-early]", root).checked ? 100 : 1e9 };
    R.busy(true); $("#l1-verdict").textContent = ""; curve = []; stepsDone = 0;
    if (!lossChart) lossChart = charted("l1-loss", drawLoss);
    job = runJob(cfg, (m) => {
      if (m.phase === "curvature") { R.prog(0.97, L.curvNote); return; }
      curve = m.curve; stepsDone = m.epoch; R.prog(m.epoch / m.total, `${num(T, m.epoch)} / ${num(T, m.total)}`); lossChart.redraw();
    });
    try {
      const res = await job.promise; job = null;
      curve = res.curve; stepsDone = res.epochs; lossChart.redraw();
      showAudit(res); R.busy(false);
      R.say(res.stoppedAt !== null ? `${num(T, res.epochs)} · ${T.lab.earlyStop}` : num(T, res.epochs));
    } catch (e) { job = null; R.busy(false); if (e.message !== "cancelled") R.say(T.lab.err + " " + e.message); }
  });
  function showAudit(res) {
    const n = res.nReal, H = res.H;
    const order = Array.from(H, (_, i) => i).sort((a, b) => H[a] - H[b]);
    const pct = new Float64Array(n); order.forEach((i, k) => { pct[i] = k / (n - 1); });
    const kinds = res.kinds.map(KIND_CLS);
    const rmin = Math.min(...res.r), rmax = Math.max(...res.r), pad = Math.max(0.01, (rmax - rmin) * 0.12);
    const groups = (fn) => { const g = { agg: [], act: [], syn: [], ghost: [] }; res.r.forEach((r, i) => { const p = fn(i, r); if (p) g[kinds[i]].push(p); }); return g; };
    charted("l1-imp", (h) => {
      const hasG = res.r.length > n;
      const f = frame(h, { x: { domain: [hasG ? -0.16 : -0.03, 1], ticks: [0, 0.25, 0.5, 0.75, 1], label: L.cImpX }, y: { domain: [rmin - pad, rmax + pad], label: L.cImpY }, label: L.cImp });
      const g = groups((i, r) => (i < n ? [pct[i], r] : [-0.135 + 0.11 * ((i * 0.618) % 1), r]));
      if (res.r.length > n) { el("rect", { x: f.sx(-0.15), y: f.m.t, width: f.sx(-0.015) - f.sx(-0.15), height: f.ih, class: "band" }, f.plot); text(f, f.sx(-0.083), f.m.t + 11, L.ghostStrip, "", "middle"); }
      for (const [k, pts] of Object.entries(g)) if (pts.length) dots(f, pts, KCLS[k], 2.3, (p) => `r = ${p[1].toFixed(4)}`);
    });
    const third = root.querySelector("[data-l1-third]");
    if (cfg.init === "handset") {
      third.textContent = L.cInit;
      charted("l1-init", (h) => {
        const f = frame(h, { x: { domain: [0, 0.36], label: L.cInitX }, y: { domain: [0, 0.36], label: L.cInitY }, label: L.cInit });
        line(f, [[0, 0], [0.36, 0.36]], "k-ink2 dashed faint");
        const g = groups((i, r) => [res.r0[i] + ((i * 0.618) % 1 - 0.5) * 0.008, r]);
        for (const [k, pts] of Object.entries(g)) if (pts.length) dots(f, pts, KCLS[k], 2.3, (p) => `r = ${p[1].toFixed(4)}`);
      });
    } else {
      third.textContent = L.cDist;
      charted("l1-init", (h) => {
        const lo = rmin - pad, hi = rmax + pad, B = 24, w = (hi - lo) / B;
        const hist = (arr) => { const c = new Array(B).fill(0); arr.forEach((v) => { c[Math.min(B - 1, Math.max(0, Math.floor((v - lo) / w)))]++; }); return c.map((x) => x / arr.length); };
        const hr = hist(res.r.slice(0, n)), hg = res.r.length > n ? hist(res.r.slice(n)) : null;
        const top = Math.max(...hr, ...(hg || [0])) * 1.15;
        const f = frame(h, { x: { domain: [lo, hi], label: L.cDistX }, y: { domain: [0, top], label: L.cDistY }, label: L.cDist });
        const step = (c) => { const p = []; c.forEach((v, i) => { p.push([lo + i * w, v], [lo + (i + 1) * w, v]); }); return p; };
        line(f, step(hr), "k-ink"); if (hg) line(f, step(hg), "k-ghost dashed");
      });
    }
    charted("l1-hist", (h) => {
      const lo = -4, hi = 4, B = 32, w = (hi - lo) / B, c = new Array(B).fill(0);
      res.dz.forEach((v) => { if (v >= lo && v < hi) c[Math.floor((v - lo) / w)]++; });
      const dens = c.map((x) => x / (res.dz.length * w));
      const f = frame(h, { x: { domain: [lo, hi], label: L.cHistX }, y: { domain: [0, Math.max(0.45, ...dens) * 1.1], label: L.cHistY }, label: L.cHist });
      dens.forEach((d, i) => el("rect", { x: f.sx(lo + i * w) + 0.5, y: f.sy(d), width: Math.max(0.5, f.sx(lo + w) - f.sx(lo) - 1), height: f.sy(0) - f.sy(d), class: "bar k-emns", style: "opacity:.45" }, f.plot));
      const g = []; for (let x = lo; x <= hi; x += 0.05) g.push([x, Math.exp(-x * x / 2) / Math.sqrt(2 * Math.PI)]);
      line(f, g, "k-ink");
      text(f, f.sx(1.3), f.sy(0.36), "N(0, 1)");
    });
    const s = res.stats, key = `${cfg.order}|${cfg.step}`;
    const audit = cfg.order === "post" && cfg.step === 0.02 && cfg.init === "handset";
    const cell = cfg.init === "uniform" ? PAPER_CELLS[key] || {} : {};
    const ref = audit ? { corr0: "0.9996", maxDr: "0.0065", dz: "0.91 ± 0.17", spear: "0.01 ± 0.07" } : cell;
    const rows = [
      ["corr0", s.corr0 === null ? null : s.corr0.toFixed(4)], ["maxDr", f4(s.maxAbsDr)], ["rTop", f3(s.rTop)], ["rReal", f3(s.rReal)],
      ["rGhost", s.rGhost === null ? null : f3(s.rGhost)], ["sdReal", f3(s.rSdReal)], ["spear", (s.spear >= 0 ? "+" : "") + s.spear.toFixed(3)],
      ["dz", s.dzSd.toFixed(2)], ["test", f4(s.testMse)], ["epochs", num(T, res.epochs)],
    ].filter(([, v]) => v !== null);
    $("#l1-stats tbody").innerHTML = rows.map(([k, v]) => `<tr><td>${L.stats[k]}</td><td class="num">${v}</td><td class="num">${ref[k] || "–"}</td></tr>`).join("");
    $("#l1-verdict").textContent = s.rGhost !== null
      ? fill(L.verdictGhost, Math.abs(s.rTop - s.rGhost).toFixed(3)) + " " + fill(L.verdictNoGhost, (s.spear >= 0 ? "+" : "") + s.spear.toFixed(2))
      : fill(L.verdictNoGhost, (s.spear >= 0 ? "+" : "") + s.spear.toFixed(2));
  }
}

// ------------------------------------------------------------------ lab 2
const L2_CLS = { emns: "k-emns", "emns-full": "k-misc", "emns-fixed": "k-zo", "es-mlp": "k-es", adam: "k-adam" };
const L2_PAPER = { emns: "EMNS (released code)", "emns-full": "EMNS, no early stop", "emns-fixed": "EMNS, fixed tanh neurons", "es-mlp": "(1+1)-ES, 1/5 rule, tanh MLP", adam: "Adam, tanh MLP [3, 8, 5, 1], val. stop" };
function lab2(root, T) {
  const L = T.lab2, R = runner(root, T), keys = Object.keys(L.methods);
  let jobs = [], state = {}, budget = 10000, curveChart = null, sliceChart = null;
  const drawCurve = (h) => {
    const f = frame(h, { x: { domain: [30, budget], log: true, label: L.cCurveX }, y: { domain: [0.0015, 0.15], log: true, label: L.cCurveY, ticks: [0.002, 0.005, 0.01, 0.02, 0.05, 0.1] }, label: L.cCurve });
    for (const k of keys) if (state[k] && state[k].curve) line(f, state[k].curve, L2_CLS[k] + (k === "emns-full" ? " dashed" : ""));
  };
  const drawSlice = (h) => {
    const f = frame(h, { x: { domain: [-3, 3], label: L.cSliceX }, y: { domain: [-0.6, 0.6], label: L.cSliceY }, label: L.cSlice });
    const any = keys.find((k) => state[k] && state[k].res);
    if (any) line(f, state[any].res.xs.map((x, i) => [x, state[any].res.target[i]]), "k-ink2 dashed", { "stroke-width": 2 });
    for (const k of keys) if (state[k] && state[k].res) line(f, state[k].res.xs.map((x, i) => [x, state[k].res.pred[i]]), L2_CLS[k] + (k === "emns-full" ? " dashed" : ""));
  };
  R.btn.addEventListener("click", async () => {
    if (jobs.length) { jobs.forEach((j) => j.cancel()); jobs = []; R.busy(false); return; }
    await data();
    const seed = seedOf(root); budget = +radio(root, "l2-budget"); state = {};
    R.busy(true);
    if (!curveChart) curveChart = charted("l2-curve", drawCurve);
    if (!sliceChart) sliceChart = charted("l2-slice", drawSlice);
    curveChart.redraw(); sliceChart.redraw(); $("#l2-table tbody").innerHTML = "";
    let pending = 0;
    const tick = () => { const p = keys.reduce((a, k) => a + Math.min(1, (state[k] && state[k].evals || 0) / budget), 0) / keys.length; R.prog(p, `${keys.length - pending} / ${keys.length}`); };
    jobs = keys.map((k) => {
      state[k] = { curve: [] }; pending++;
      const j = runJob({ type: "bench", seed, method: k, budget }, (m) => { state[k].curve = m.curve; state[k].evals = m.evals; curveChart.redraw(); tick(); });
      j.promise.then((res) => { state[k].res = res; state[k].curve = res.curve; state[k].evals = budget; pending--; tick(); curveChart.redraw(); sliceChart.redraw(); table(); }).catch(() => { pending--; });
      return j;
    });
    await Promise.allSettled(jobs.map((j) => j.promise));
    if (jobs.length) { jobs = []; R.busy(false); R.say(""); }
  });
  function table() {
    const paper = Object.fromEntries(e1.table.map((r) => [r.method, r.mean]));
    $("#l2-table tbody").innerHTML = keys.filter((k) => state[k].res).map((k) => {
      const r = state[k].res;
      const note = r.stoppedAt !== null && r.stoppedAt !== undefined ? ` <span class="note">(${L.stopped} ${num(T, r.stoppedAt)})</span>` : "";
      return `<tr><td><i class="sw c-sw-${L2_CLS[k].slice(2)}" style="display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:.4rem"></i>${L.methods[k]}${note}</td><td class="num">${r.nParams}</td><td class="num">${num(T, r.evals)}</td><td class="num"><strong>${r.testMse.toFixed(4)}</strong></td><td class="num">${paper[L2_PAPER[k]].toFixed(4)}</td></tr>`;
    }).join("");
  }
}

// ------------------------------------------------------------------ lab 3
const L3_KEYS = ["released", "rand-resist", "zo-resist", "fd-resist", "zo-anchor", "joint"];
const L3_CLS = { released: "k-emns", "rand-resist": "k-ghost", "zo-resist": "k-zo", "fd-resist": "k-fd", "zo-anchor": "k-misc", joint: "k-ink" };
function lab3(root, T) {
  const L = T.lab3, R = runner(root, T);
  let jobs = [], A = null, B = {}, chart = null;
  const draw = (h) => {
    const f = frame(h, { height: Math.min(380, Math.max(240, h.clientWidth * 0.5)), x: { domain: [-3, 3], label: L.cSliceX }, y: { domain: [-0.7, 0.7], label: L.cSliceY }, label: L.cSlice });
    el("rect", { x: f.sx(-3), y: f.m.t, width: f.sx(0) - f.sx(-3), height: f.ih, class: "band" }, f.plot);
    text(f, f.sx(-1.5), f.m.t + 12, L.taskA, "", "middle"); text(f, f.sx(1.5), f.m.t + 12, L.taskB, "", "middle");
    if (!A) return;
    line(f, A.xs.map((x, i) => [x, A.target[i]]), "k-ink2 dashed", { "stroke-width": 2 });
    line(f, A.xs.map((x, i) => [x, A.predA[i]]), "k-ink2 faint");
    for (const k of L3_KEYS) if (B[k]) line(f, B[k].xs.map((x, i) => [x, B[k].pred[i]]), L3_CLS[k], { "stroke-width": k === "joint" ? 1.2 : 1.8 });
  };
  R.btn.addEventListener("click", async () => {
    if (jobs.length) { jobs.forEach((j) => j.cancel()); jobs = []; R.busy(false); return; }
    const seed = seedOf(root), epochs = +radio(root, "l3-epochs");
    A = null; B = {}; R.busy(true); $("#l3-table tbody").innerHTML = ""; $("#l3-extra").textContent = "";
    if (!chart) chart = charted("l3-slice", draw); chart.redraw();
    try {
      const ja = runJob({ type: "contA", seed, epochs }, (m) => { if (m.phase) R.prog(0.3, L.phaseA); else R.prog(0.3 * m.epoch / m.total, L.phaseA); });
      jobs = [ja];
      A = await ja.promise; chart.redraw();
      R.prog(0.32, L.phaseB);
      const done = new Set(), prog = {};
      const upd = () => R.prog(0.32 + 0.68 * L3_KEYS.reduce((a, k) => a + (done.has(k) ? 1 : prog[k] || 0), 0) / L3_KEYS.length, L.phaseB);
      jobs = L3_KEYS.map((k) => {
        const j = runJob({ type: "contB", seed, epochs, method: k, state: A.state, hzo: A.hzo, hfd: A.hfd }, (m) => { prog[k] = m.epoch / m.total; upd(); });
        j.promise.then((res) => { B[k] = res; done.add(k); upd(); chart.redraw(); table(); }).catch(() => {});
        return j;
      });
      await Promise.allSettled(jobs.map((j) => j.promise));
      if (jobs.length) {
        jobs = []; R.busy(false); R.say("");
        const pct = Math.round(100 * A.negFrac) + "%";
        $("#l3-extra").textContent = fill(L.extra, A.spearZoFd.toFixed(2), T.lang === "tr" ? "%" + Math.round(100 * A.negFrac) : pct);
      }
    } catch (e) { jobs = []; R.busy(false); if (e.message !== "cancelled") R.say(T.lab.err + " " + e.message); }
  });
  function table() {
    const done = L3_KEYS.filter((k) => B[k]);
    const best = Math.min(...done.filter((k) => k !== "joint").map((k) => B[k].AafterB));
    $("#l3-table tbody").innerHTML = done.map((k) => {
      const r = B[k], joint = k === "joint";
      return `<tr${!joint && r.AafterB === best ? ' class="hl"' : ""}><td><i class="sw c-sw-${L3_CLS[k].slice(2)}" style="display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:.4rem"></i>${L.methods[k][0]}</td><td class="num">${joint ? "–" : f4(A.AafterA)}</td><td class="num"><strong>${f4(r.AafterB)}</strong></td><td class="num">${f4(r.BafterB)}</td><td class="num">${joint ? "–" : f4(r.AafterB - A.AafterA)}</td></tr>`;
    }).join("");
  }
}

// ------------------------------------------------------------------ lab 4
function lab4(root, T) {
  const L = T.lab4, R = runner(root, T);
  let jobs = [], pts = [], chart = null;
  const draw = (h) => {
    const f = frame(h, { height: Math.min(380, Math.max(250, h.clientWidth * 0.55)), x: { domain: [7, 14000], log: true, label: L.cX }, y: { domain: [4, 4e5], log: true, label: L.cY }, label: L.cY });
    line(f, [[7, 15.3 * 7], [14000, 15.3 * 14000]], "k-emns dashed", { "stroke-width": 1.4 });
    line(f, [[7, 9], [14000, 9]], "k-adam dashed", { "stroke-width": 1.4 });
    dots(f, pts.filter((p) => p.evals).map((p) => [p.d, p.evals]), "k-ink", 4.5, (p) => `d = ${p[0]}: ${num(T, p[1])}`);
  };
  R.btn.addEventListener("click", async () => {
    if (jobs.length) { jobs.forEach((j) => j.cancel()); jobs = []; R.busy(false); return; }
    const dims = Array.from(root.querySelectorAll("[data-dim]:checked")).map((c) => +c.value);
    if (!dims.length) return;
    const seed = seedOf(root); pts = []; R.busy(true);
    if (!chart) chart = charted("l4-chart", draw); chart.redraw();
    $("#l4-table tbody").innerHTML = "";
    const prog = {}, total = dims.reduce((a, d) => a + 15.3 * d, 0);
    const upd = () => R.prog(dims.reduce((a, d) => a + Math.min(15.3 * d, prog[d] || 0), 0) / total, "");
    jobs = dims.map((d) => {
      const j = runJob({ type: "scale", d, seed }, (m) => { prog[d] = m.used; upd(); });
      j.promise.then((res) => { prog[d] = 15.3 * d; pts.push(res); pts.sort((a, b) => a.d - b.d); chart.redraw(); upd(); table(); }).catch(() => {});
      return j;
    });
    await Promise.allSettled(jobs.map((j) => j.promise));
    if (jobs.length) {
      jobs = []; R.busy(false);
      const ok = pts.filter((p) => p.evals);
      if (ok.length >= 2) {
        const xs = ok.map((p) => Math.log(p.d)), ys = ok.map((p) => Math.log(p.evals));
        const mx = xs.reduce((a, b) => a + b) / xs.length, my = ys.reduce((a, b) => a + b) / ys.length;
        const slope = xs.reduce((a, x, i) => a + (x - mx) * (ys[i] - my), 0) / xs.reduce((a, x) => a + (x - mx) ** 2, 0);
        R.say(fill(T.lab4.slope, slope.toFixed(2)));
      } else R.say("");
    }
  });
  function table() {
    $("#l4-table tbody").innerHTML = pts.map((p) => `<tr><td class="num" style="text-align:left">${num(T, p.d)}</td><td class="num">${p.evals ? num(T, p.evals) : "–"}</td><td class="num">${p.evals ? (p.evals / p.d).toFixed(1) : "–"}</td><td class="num">${p.gd}</td></tr>`).join("");
  }
}

// ------------------------------------------------------------------ entry
const inited = new WeakSet();
export function init(root, T, canWork) {
  if (inited.has(root)) return; inited.add(root); root.dataset.ready = "1";
  if (!canWork) { $(".lab-body", root).innerHTML = `<p>${T.lab.noWorker}</p>`; return; }
  root.querySelectorAll(".chart-host.empty").forEach((h) => { h.dataset.empty = T.lab.empty; });
  const kind = root.dataset.lab;
  if (kind === "resistance") lab1(root, T);
  else if (kind === "benchmark") lab2(root, T);
  else if (kind === "continual") lab3(root, T);
  else if (kind === "scaling") lab4(root, T);
}
