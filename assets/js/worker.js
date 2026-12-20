// One job per worker. The page sends {type, ...params}; the worker answers with
// {kind: "progress", ...} messages and finally {kind: "done", ...}.
import * as E from "./emns-core.js?v=ec42908011";

const post = (m, transfer) => self.postMessage(m, transfer || []);
const nowMs = () => performance.now();

// Points along x1 with the other inputs at 0, for drawing what a net learned.
function sliceX(d, n = 121, lo = -3, hi = 3) {
  const X = new Float64Array(n * d), xs = [];
  for (let i = 0; i < n; i++) { const v = lo + (hi - lo) * i / (n - 1); X[i * d] = v; xs.push(v); }
  return { X, xs, n };
}
function subsample(arr, maxN = 400) {
  if (arr.length <= maxN) return Array.from(arr);
  const out = [], step = arr.length / maxN;
  for (let i = 0; i < maxN; i++) out.push(arr[Math.floor(i * step)]);
  return out;
}

// ------------------------------------------------------------------ hero
// A slow, endless run of the demo network for the live parameter field.
let heroRun = null;
function hero(p) {
  const D = E.regressionData(p.seed, 200, 400);
  const net = new E.EMNS([3, 8, 5, 1], 0.01, new E.RNG(p.seed), 100, 0.15);
  if (p.uniform) net.r.fill(0.15);
  const r0 = net.r.slice();
  let st = net.trainer(D.X, D.y, D.N, { epochs: 1e9, patience: 1e9, resistanceStep: p.step, order: p.order });
  heroRun = { net, st, D, r0, paused: false, H: null, p };
  const loss = (t) => net.mse(D.X, D.y, D.N, t);
  let lastCurv = -1e9;
  const tick = () => {
    if (!heroRun || heroRun.net !== net) return;
    if (!heroRun.paused) {
      st.step(p.chunk || 25);
      if (st.epoch - lastCurv >= 1500) { heroRun.H = E.fdCurvature(loss, net.theta, 1e-3, net.nReal); lastCurv = st.epoch; }
      const real = net.r.subarray(0, net.nReal), ghost = net.r.subarray(net.nReal);
      post({ kind: "progress", epoch: st.epoch, mse: -st.cur, mu: net.mutationRate,
        theta: Float32Array.from(net.theta), r: Float32Array.from(net.r),
        H: heroRun.H ? Float32Array.from(heroRun.H.subarray(0, net.nReal)) : null,
        rReal: E.meanSd(real)[0], rGhost: E.meanSd(ghost)[0], rSdReal: E.meanSd(real)[1],
        corr0: E.pearson(r0, net.r), spear: heroRun.H ? E.spearman(real, heroRun.H.subarray(0, net.nReal)) : null });
    }
    setTimeout(tick, p.interval || 60);
  };
  post({ kind: "init", kinds: net.kinds, nReal: net.nReal, slices: net.slices, layerSizes: net.layerSizes });
  tick();
}

// ------------------------------------------------------------------ lab 1
function audit(p) {
  const D = E.regressionData(p.seed);
  const net = new E.EMNS([3, 8, 5, 1], 0.01, new E.RNG(p.seed), p.ghosts, 0.15);
  if (p.init === "uniform") net.r.fill(0.15);
  const r0 = net.r.slice();
  const st = net.trainer(D.X, D.y, D.N, { epochs: p.epochs, patience: p.patience, resistanceStep: p.step, order: p.order });
  let t = nowMs();
  while (!st.done) {
    st.step(200);
    if (nowMs() - t > 120 || st.done) {
      t = nowMs();
      post({ kind: "progress", epoch: st.epoch, total: p.epochs, curve: subsample(st.perf.map((v) => -v), 300),
        rMean: E.meanSd(net.r.subarray(0, net.nReal))[0] });
    }
  }
  post({ kind: "progress", phase: "curvature" });
  const H = E.fdCurvature((th) => net.mse(D.X, D.y, D.N, th), net.theta, 1e-3, net.nReal).subarray(0, net.nReal);
  const real = net.r.subarray(0, net.nReal), ghost = net.r.subarray(net.nReal);
  // spread of a selection-blind random walk made of the kept increments (Proposition 1)
  let v = 0; for (let i = 0; i < st.kept.length; i++) if (st.kept[i]) v += (st.mu[i] * p.step) ** 2;
  const dz = Array.from(net.r, (x, i) => (x - r0[i]) / (Math.sqrt(v) * (1 - r0[i]) || 1));
  const sorted = Array.from(H).sort((a, b) => a - b), q90 = sorted[Math.floor(0.9 * sorted.length)];
  const top = Array.from(real).filter((_, i) => H[i] >= q90);
  post({ kind: "done", epochs: st.epoch, stoppedAt: st.stoppedAt, curve: subsample(st.perf.map((x) => -x), 300),
    r0: Array.from(r0), r: Array.from(net.r), kinds: net.kinds, H: Array.from(H), nReal: net.nReal,
    dz: dz.slice(0, net.nReal),
    stats: {
      corr0: p.init === "uniform" ? null : E.pearson(r0.subarray(0, net.nReal), real),
      maxAbsDr: Math.max(...Array.from(real, (x, i) => Math.abs(x - r0[i]))),
      rTop: E.meanSd(top)[0], rReal: E.meanSd(real)[0], rGhost: net.nGhost ? E.meanSd(ghost)[0] : null,
      rSdReal: E.meanSd(real)[1], spear: E.spearman(Float64Array.from(real, (x, i) => x - r0[i]), H),
      testMse: net.mse(D.Xt, D.yt, D.Nt), dzMean: E.meanSd(dz.slice(0, net.nReal))[0], dzSd: E.meanSd(dz.slice(0, net.nReal))[1],
    } });
}

// ------------------------------------------------------------------ lab 2
function bench(p) {
  const D = E.regressionData(p.seed);
  const S = sliceX(3); const live = 600; // live test error on the first 600 test points
  const XtLive = D.Xt.subarray(0, live * 3), ytLive = D.yt.subarray(0, live);
  const curve = []; let t = nowMs();
  const report = (evals, testLive, force) => {
    curve.push([evals, testLive]);
    if (force || nowMs() - t > 150) { t = nowMs(); post({ kind: "progress", evals, total: p.budget, curve }); }
  };
  let pred, testMse, evals, nParams;
  if (p.method.startsWith("emns")) {
    const net = new E.EMNS([3, 8, 5, 1], 0.01, new E.RNG(p.seed));
    const o = { epochs: p.budget, patience: 100 };
    if (p.method === "emns-full") o.patience = 1e9;
    if (p.method === "emns-fixed") { net.freezeExtraBases(); o.patience = 1e9; }
    const st = net.trainer(D.X, D.y, D.N, o);
    while (!st.done) { st.step(250); report(st.proposals + 1, net.mse(XtLive, ytLive, live, st.bestTheta)); }
    report(st.proposals + 1, net.mse(XtLive, ytLive, live), true);
    testMse = net.mse(D.Xt, D.yt, D.Nt); pred = net.forward(S.X, S.n); evals = st.proposals + 1; nParams = net.nParams;
    if (st.stoppedAt !== null) p.stoppedAt = st.stoppedAt;
  } else if (p.method === "es-mlp") {
    const m = new E.MLP([3, 16, 16, 1], new E.RNG(p.seed));
    const st = E.onePlusOneES((th) => m.mse(D.X, D.y, D.N, th), m.theta, p.budget, 0.05, new E.RNG(50 + p.seed));
    while (!st.done) { st.step(250); report(st.used, m.mse(XtLive, ytLive, live, st.th)); }
    report(st.used, m.mse(XtLive, ytLive, live, st.th), true);
    m.theta = st.th; testMse = m.mse(D.Xt, D.yt, D.Nt); pred = m.forward(S.X, S.n); evals = st.used; nParams = m.nParams;
  } else if (p.method === "adam") {
    // Adam on 160 points, early-stopped on the other 40, a step counted as 3 forward passes
    const m = new E.MLP([3, 8, 5, 1], new E.RNG(p.seed));
    const Xa = D.X.subarray(0, 160 * 3), ya = D.y.subarray(0, 160), Xv = D.X.subarray(160 * 3), yv = D.y.subarray(160);
    let best = Infinity, bestTh = m.theta.slice(), steps = 0;
    for (let k = 0; k < 300; k++) {
      m.adam(Xa, ya, 160, 10, 0.01);
      const v = m.mse(Xv, yv, 40);
      if (v < best) { best = v; bestTh = m.theta.slice(); steps = (k + 1) * 10; }
      report(3 * (k + 1) * 10, m.mse(XtLive, ytLive, live, bestTh));
    }
    report(3 * 3000, m.mse(XtLive, ytLive, live, bestTh), true);
    m.theta = bestTh; testMse = m.mse(D.Xt, D.yt, D.Nt); pred = m.forward(S.X, S.n); evals = 3 * steps; nParams = m.nParams;
  }
  const target = E.targetFn(S.X, S.n, 3);
  post({ kind: "done", testMse, evals, nParams, curve, xs: S.xs, pred: Array.from(pred), target: Array.from(target),
    stoppedAt: p.stoppedAt ?? null });
}

// ------------------------------------------------------------------ lab 3
function netState(net) {
  return { theta: net.theta, r: net.r, mu: net.mutationRate, last: net.lastPerformance, hl: net.historyLen, rng: net.rng.state() };
}
function restore(st) {
  const net = new E.EMNS([2, 8, 4, 1], 0.01, new E.RNG(0));
  net.theta = Float64Array.from(st.theta); net.r = Float64Array.from(st.r); net.mutationRate = st.mu;
  net.lastPerformance = st.last; net.historyLen = st.hl; net.rng = E.RNG.from(st.rng);
  return net;
}
function sliceF2() {
  const n = 121, X = new Float64Array(n * 2), xs = [];
  for (let i = 0; i < n; i++) { const v = -3 + 6 * i / (n - 1); X[2 * i] = v; xs.push(v); }
  return { X, xs, n };
}
function contA(p) {
  const D = E.splitData(p.seed);
  const net = new E.EMNS([2, 8, 4, 1], 0.01, new E.RNG(p.seed));
  const st = net.trainer(D.XA, D.yA, D.n, { epochs: p.epochs, patience: 1e9, record: true, recordFrom: Math.floor(p.epochs / 2) });
  let t = nowMs();
  while (!st.done) {
    st.step(200);
    if (nowMs() - t > 150) { t = nowMs(); post({ kind: "progress", epoch: st.epoch, total: p.epochs }); }
  }
  post({ kind: "progress", phase: "importance" });
  const lossA = (th) => net.mse(D.XA, D.yA, D.n, th);
  const hzo = E.zoCurvatureFromStream(st.Z, st.S, st.dL);
  const hfd = E.fdCurvature(lossA, net.theta);
  const S = sliceF2();
  post({ kind: "done", state: netState(net), hzo: Array.from(hzo), hfd: Array.from(hfd),
    AafterA: net.mse(D.XAt, D.yAt, D.nt), BafterA: net.mse(D.XBt, D.yBt, D.nt), spearZoFd: E.spearman(hzo, hfd),
    xs: S.xs, predA: Array.from(net.forward(S.X, S.n)), target: Array.from(E.f2(S.X, S.n)),
    negFrac: Array.from(hfd).filter((v) => v < 0).length / hfd.length });
}
function contB(p) {
  const D = E.splitData(p.seed);
  let net;
  if (p.method === "joint") {
    net = new E.EMNS([2, 8, 4, 1], 0.01, new E.RNG(p.seed));
    const X = new Float64Array(D.XA.length + D.XB.length); X.set(D.XA); X.set(D.XB, D.XA.length);
    const y = new Float64Array(2 * D.n); y.set(D.yA); y.set(D.yB, D.n);
    const st = net.trainer(X, y, 2 * D.n, { epochs: 2 * p.epochs, patience: 1e9 });
    let t = nowMs();
    while (!st.done) { st.step(200); if (nowMs() - t > 150) { t = nowMs(); post({ kind: "progress", epoch: st.epoch, total: 2 * p.epochs }); } }
  } else {
    net = restore(p.state);
    const o = { epochs: p.epochs, patience: 1e9 };
    const hzo = Float64Array.from(p.hzo), hfd = Float64Array.from(p.hfd);
    if (["zo-resist", "fd-resist", "rand-resist"].includes(p.method)) {
      let r = E.importanceToResistance(p.method === "fd-resist" ? hfd : hzo);
      if (p.method === "rand-resist") {
        const g = new E.RNG(p.seed + 99); r = r.slice();
        for (let i = r.length - 1; i > 0; i--) { const j = Math.floor(g.random() * (i + 1)); [r[i], r[j]] = [r[j], r[i]]; }
      }
      net.r.set(r); o.freezeResistance = true;
    } else if (p.method === "zo-anchor" || p.method === "fd-anchor") {
      const h = p.method === "fd-anchor" ? hfd : hzo;
      net.anchor = Float64Array.from(p.state.theta); net.anchorWeight = Float64Array.from(h, (v) => 0.5 * Math.max(v, 0));
    }
    const st = net.trainer(D.XB, D.yB, D.n, o);
    let t = nowMs();
    while (!st.done) { st.step(200); if (nowMs() - t > 150) { t = nowMs(); post({ kind: "progress", epoch: st.epoch, total: p.epochs }); } }
  }
  const S = sliceF2();
  post({ kind: "done", AafterB: net.mse(D.XAt, D.yAt, D.nt), BafterB: net.mse(D.XBt, D.yBt, D.nt),
    xs: S.xs, pred: Array.from(net.forward(S.X, S.n)) });
}

// ------------------------------------------------------------------ lab 4
function scale(p) {
  const d = p.d, rs = new E.RNG(p.seed);
  const ws = rs.fillNormal(new Float64Array(d));
  const lam = Float64Array.from({ length: d }, (_, i) => 10 ** (d > 1 ? i / (d - 1) : 0));
  const f = (w) => { let s = 0; for (let i = 0; i < d; i++) { const q = w[i] - ws[i]; s += lam[i] * q * q; } return s; };
  const f0 = f(new Float64Array(d)), tgt = 0.01 * f0;
  const st = E.onePlusOneES(f, new Float64Array(d), 400 * d + 1000, 1 / Math.sqrt(d), new E.RNG(10 + p.seed), tgt);
  let t = nowMs();
  while (!st.done) { st.step(500); if (nowMs() - t > 150) { t = nowMs(); post({ kind: "progress", used: st.used, ratio: st.f / f0 }); } }
  // gradient descent with step 1/(2 lambda_max)
  const w = new Float64Array(d); let k = 0;
  while (f(w) > tgt) { for (let i = 0; i < d; i++) w[i] -= (1 / (2 * lam[d - 1])) * 2 * lam[i] * (w[i] - ws[i]); k++; }
  post({ kind: "done", d, evals: st.f <= tgt ? st.used : null, gd: k });
}

self.onmessage = (ev) => {
  const p = ev.data;
  try {
    if (p.type === "hero") hero(p);
    else if (p.type === "hero-pause") { if (heroRun) heroRun.paused = p.paused; }
    else if (p.type === "audit") audit(p);
    else if (p.type === "bench") bench(p);
    else if (p.type === "contA") contA(p);
    else if (p.type === "contB") contB(p);
    else if (p.type === "scale") scale(p);
  } catch (err) {
    post({ kind: "error", message: String(err && err.message || err) });
  }
};
