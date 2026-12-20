// Sanity check: does the browser port reproduce the paper's statistics?
import * as E from "../assets/js/emns-core.js";
const t0 = Date.now();
const which = process.argv[2] || "all";
function emnsRun(seed, variant) {
  const D = E.regressionData(seed);
  const net = new E.EMNS([3, 8, 5, 1], 0.01, new E.RNG(seed));
  const o = { epochs: 10000, patience: 100 };
  if (variant === "fixed") { net.freezeExtraBases(); o.patience = 1e9; }
  if (variant === "full") o.patience = 1e9;
  const st = net.trainer(D.X, D.y, D.N, o); while (!st.done) st.step(1000);
  return [net.mse(D.Xt, D.yt, D.Nt), st.proposals];
}
if (which === "all" || which === "e1") {
  for (const v of ["released", "full", "fixed"]) {
    const r = []; for (let s = 0; s < 10; s++) r.push(emnsRun(s, v));
    console.log(v, E.meanSd(r.map(x => x[0])).map(x => x.toFixed(4)), r.map(x => x[0].toFixed(3)).join(" "), "evals", E.meanSd(r.map(x=>x[1]))[0].toFixed(0), ((Date.now()-t0)/1000).toFixed(1)+"s");
  }
  const r = [];
  for (let s = 0; s < 10; s++) {
    const D = E.regressionData(s); const m = new E.MLP([3, 16, 16, 1], new E.RNG(s));
    const st = E.onePlusOneES(t => m.mse(D.X, D.y, D.N, t), m.theta, 10000, 0.05, new E.RNG(50 + s));
    while (!st.done) st.step(1000); r.push(m.mse(D.Xt, D.yt, D.Nt, st.th));
  }
  console.log("ES mlp", E.meanSd(r).map(x => x.toFixed(4)), ((Date.now()-t0)/1000).toFixed(1)+"s");
}
if (which === "all" || which === "e2") {
  for (const [order, step] of [["post", 0.02], ["pre", 1.0]]) {
    const rows = [];
    for (let s = 0; s < 4; s++) {
      const D = E.regressionData(s);
      const net = new E.EMNS([3, 8, 5, 1], 0.01, new E.RNG(s), 100, 0.15); net.r.fill(0.15);
      const st = net.trainer(D.X, D.y, D.N, { epochs: 10000, patience: 1e9, resistanceStep: step, order });
      while (!st.done) st.step(2000);
      const H = E.fdCurvature(t => net.mse(D.X, D.y, D.N, t), net.theta, 1e-3, net.nReal).subarray(0, net.nReal);
      const real = net.r.subarray(0, net.nReal), ghost = net.r.subarray(net.nReal);
      rows.push([E.meanSd(real)[0], E.meanSd(ghost)[0], E.spearman(real, H), E.meanSd(real)[1]]);
    }
    console.log(order, step, rows.map(r => r.map(x => x.toFixed(3)).join("/")).join("  "), ((Date.now()-t0)/1000).toFixed(1)+"s");
  }
}
if (which === "all" || which === "e5") {
  const pts = [];
  for (const d of [10, 100, 1000]) {
    const rs = new E.RNG(0); const ws = rs.fillNormal(new Float64Array(d));
    const lam = Float64Array.from({ length: d }, (_, i) => 10 ** (d > 1 ? i / (d - 1) : 0));
    const f = w => { let s = 0; for (let i = 0; i < d; i++) { const q = w[i] - ws[i]; s += lam[i] * q * q; } return s; };
    const f0 = f(new Float64Array(d));
    const st = E.onePlusOneES(f, new Float64Array(d), 400 * d + 1000, 1 / Math.sqrt(d), new E.RNG(10), 0.01 * f0);
    while (!st.done) st.step(5000);
    pts.push([d, st.used]); console.log("d", d, st.used, (st.used / d).toFixed(1));
  }
}
console.log("total", ((Date.now()-t0)/1000).toFixed(1)+"s");
