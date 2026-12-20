// EMNS in the browser.
//
// A line-by-line port of emns/core.py, emns/importance.py and emns/baselines.py
// from the repository (main branch). Same network, same learner, same order of
// operations. One honest difference: the random numbers come from a small
// seeded generator (xoshiro128** + Box-Muller), not from NumPy's Mersenne
// Twister, so seed 3 here is not seed 3 in the paper. The distributions are
// the same; individual runs are not.

// ---------------------------------------------------------------- random
export class RNG {
  constructor(seed = 0) {
    // splitmix32 to spread the seed over the state
    let s = (seed >>> 0) ^ 0x9e3779b9;
    const sm = () => {
      s = (s + 0x9e3779b9) | 0;
      let z = s;
      z = Math.imul(z ^ (z >>> 16), 0x85ebca6b);
      z = Math.imul(z ^ (z >>> 13), 0xc2b2ae35);
      return (z ^ (z >>> 16)) >>> 0;
    };
    this.a = sm(); this.b = sm(); this.c = sm(); this.d = sm();
    this.spare = null;
  }
  u32() {
    const r = Math.imul(rotl(Math.imul(this.b, 5), 7), 9);
    const t = this.b << 9;
    this.c ^= this.a; this.d ^= this.b; this.b ^= this.c; this.a ^= this.d;
    this.c ^= t; this.d = rotl(this.d, 11);
    return r >>> 0;
  }
  random() { return (this.u32() + 0.5) / 4294967296; }
  normal() {
    if (this.spare !== null) { const v = this.spare; this.spare = null; return v; }
    const u = this.random(), v = this.random();
    const rad = Math.sqrt(-2 * Math.log(u)), th = 2 * Math.PI * v;
    this.spare = rad * Math.sin(th);
    return rad * Math.cos(th);
  }
  fillNormal(arr) { for (let i = 0; i < arr.length; i++) arr[i] = this.normal(); return arr; }
  clone() { const r = new RNG(0); Object.assign(r, this); return r; }
  state() { return { a: this.a, b: this.b, c: this.c, d: this.d, spare: this.spare }; }
  static from(st) { const r = new RNG(0); Object.assign(r, st); return r; }
}
function rotl(x, k) { return (x << k) | (x >>> (32 - k)); }

const clip = (x, lo, hi) => (x < lo ? lo : x > hi ? hi : x);

// ---------------------------------------------------------------- network
// Per-neuron layout, identical to the original object order:
//   5 aggregation coefficients (linear, quadratic, sqrt, sin, gaussian)
//   5 activation coefficients  (tanh, sigmoid, relu, swish, linear)
//   then for every input synapse: weight, bias, gain
export const AGG_INIT = [1, 0, 0, 0, 0];
export const AGG_RES = [0.3, 0.1, 0.1, 0.05, 0.05];
export const ACT_INIT = [1, 0, 0, 0, 0];
export const ACT_RES = [0.3, 0.1, 0.1, 0.05, 0.15];
export const SYN_RES = [0.2, 0.1, 0.2];
export const KIND_NAMES = ["agg_linear", "agg_quadratic", "agg_sqrt", "agg_sin", "agg_gaussian",
  "act_tanh", "act_sigmoid", "act_relu", "act_swish", "act_linear"];
export const EXTRA_BASES = ["agg_quadratic", "agg_sqrt", "agg_sin", "agg_gaussian",
  "act_sigmoid", "act_relu", "act_swish", "act_linear"];

export class EMNS {
  constructor(layerSizes, mutationRate = 0.01, rng = new RNG(0), nGhost = 0, ghostResistance = 0.1) {
    this.layerSizes = layerSizes.slice();
    this.mutationRate = mutationRate;
    this.rng = rng;
    const values = [], res = [], kinds = [];
    this.slices = [];
    let start = 0;
    for (let l = 0; l + 1 < layerSizes.length; l++) {
      const nIn = layerSizes[l], nOut = layerSizes[l + 1];
      const width = 10 + 3 * nIn;
      for (let j = 0; j < nOut; j++) {
        const w = []; for (let k = 0; k < nIn; k++) w.push(rng.normal() * 0.05);
        values.push(...AGG_INIT, ...ACT_INIT); res.push(...AGG_RES, ...ACT_RES); kinds.push(...KIND_NAMES);
        for (let k = 0; k < nIn; k++) {
          values.push(w[k], 0, 1); res.push(...SYN_RES); kinds.push("syn_weight", "syn_bias", "syn_gain");
        }
      }
      this.slices.push([start, nOut, nIn]);
      start += width * nOut;
    }
    this.nReal = start;
    this.nGhost = nGhost;
    const P = start + nGhost;
    this.theta = new Float64Array(P); this.r = new Float64Array(P);
    this.theta.set(values);
    for (let i = 0; i < P; i++) this.r[i] = clip(i < start ? res[i] : ghostResistance, 0, 1);
    this.kinds = kinds.concat(Array(nGhost).fill("ghost"));
    this.frozen = new Uint8Array(P);
    this.anchor = null; this.anchorWeight = null;
    this.lastPerformance = -Infinity; this.historyLen = 0;
    this._buf = null;
  }
  get nParams() { return this.nReal + this.nGhost; }

  // X: Float64Array, row-major N x d. Returns Float64Array N x nOut(last).
  forward(X, N, theta = this.theta) {
    let h = X, nPrev = this.layerSizes[0];
    for (const [start, nOut, nIn] of this.slices) {
      const out = new Float64Array(N * nOut);
      const width = 10 + 3 * nIn;
      for (let j = 0; j < nOut; j++) {
        const o = start + j * width;
        const a0 = theta[o], a1 = theta[o + 1], a2 = theta[o + 2], a3 = theta[o + 3], a4 = theta[o + 4];
        const c0 = theta[o + 5], c1 = theta[o + 6], c2 = theta[o + 7], c3 = theta[o + 8], c4 = theta[o + 9];
        for (let n = 0; n < N; n++) {
          let s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0;
          const row = n * nPrev;
          for (let k = 0; k < nIn; k++) {
            const p = o + 10 + 3 * k;
            let s = theta[p + 2] * theta[p] * h[row + k] + theta[p + 1];
            s = s < -10 ? -10 : s > 10 ? 10 : s;
            s1 += s; s2 += s * s; s3 += Math.sqrt(s < 0 ? -s : s); s4 += Math.sin(s); s5 += Math.exp(-s * s);
          }
          let x = a0 * s1 + a1 * s2 + a2 * s3 + a3 * s4 + a4 * s5;
          x = x < -5 ? -5 : x > 5 ? 5 : x;
          const sg = 1 / (1 + Math.exp(-x));
          let y = c0 * Math.tanh(x) + c1 * sg + c2 * (x > 0 ? x : 0) + c3 * x * sg + c4 * x;
          out[n * nOut + j] = y < -5 ? -5 : y > 5 ? 5 : y;
        }
      }
      h = out; nPrev = nOut;
    }
    return h;
  }
  mse(X, y, N, theta = this.theta) {
    const out = this.forward(X, N, theta);
    let s = 0; for (let n = 0; n < N; n++) { const d = out[n] - y[n]; s += d * d; }
    return s / N;
  }
  penalty(theta) {
    if (!this.anchor) return 0;
    let s = 0; for (let i = 0; i < this.nReal; i++) { const d = theta[i] - this.anchor[i]; s += this.anchorWeight[i] * d * d; }
    return s;
  }
  performance(X, y, N, theta = this.theta) { return -(this.mse(X, y, N, theta) + this.penalty(theta)); }

  adaptMutationRate(perf) {
    if (this.historyLen > 0) {
      const change = perf - this.lastPerformance;
      if (change > 0.001) this.mutationRate *= 0.98;
      else if (change < -0.001) this.mutationRate *= 1.01;
      else this.mutationRate *= 0.999;
    }
    this.mutationRate = clip(this.mutationRate, 0.001, 0.1);
    this.lastPerformance = perf; this.historyLen++;
  }

  // The original training loop, step for step, written as a resumable object
  // so a Web Worker can report progress between chunks.
  trainer(X, y, N, opts = {}) {
    const o = Object.assign({ epochs: 10000, patience: 50, resistanceStep: 0.02, revertProb: 0.7,
      freezeResistance: false, record: false, recordFrom: 0, order: "post" }, opts);
    const net = this, rng = this.rng, P = this.nParams;
    const st = { epoch: 0, done: false, cur: this.performance(X, y, N), stagnation: 0, accepted: 0,
      proposals: 0, stoppedAt: null, perf: [], mu: [], kept: [], Z: [], S: [], dL: [] };
    st.best = st.cur; st.bestTheta = this.theta.slice(); st.bestR = this.r.slice();
    const zv = new Float64Array(P), zr = new Float64Array(P), sigma = new Float64Array(P);
    st.step = (n) => {
      for (let it = 0; it < n && !st.done; it++) {
        const savedT = net.theta.slice(), savedR = net.r.slice();
        net.adaptMutationRate(st.cur);
        const mu = net.mutationRate;
        for (let i = 0; i < P; i++) { zv[i] = rng.normal(); zr[i] = rng.normal(); }
        const rs = mu * o.resistanceStep;
        if (o.order === "pre" && !o.freezeResistance)
          for (let i = 0; i < P; i++) if (!net.frozen[i]) net.r[i] = clip(net.r[i] + zr[i] * rs * (1 - net.r[i]), 0, 0.95);
        for (let i = 0; i < P; i++) {
          sigma[i] = net.frozen[i] ? 0 : mu * (1 - net.r[i]);
          net.theta[i] = clip(net.theta[i] + zv[i] * sigma[i], -10, 10);
        }
        if (o.order === "post" && !o.freezeResistance)
          for (let i = 0; i < P; i++) if (!net.frozen[i]) net.r[i] = clip(net.r[i] + zr[i] * rs * (1 - net.r[i]), 0, 0.95);
        const nw = net.performance(X, y, N);
        st.proposals++;
        if (o.record && st.epoch >= o.recordFrom) {
          st.Z.push(Float32Array.from(zv.subarray(0, net.nReal)));
          st.S.push(Float32Array.from(sigma.subarray(0, net.nReal)));
          st.dL.push(st.cur - nw);
        }
        let kept = true;
        if (nw > st.cur) {
          st.cur = nw; st.accepted++;
          if (nw > st.best) { st.best = nw; st.bestTheta = net.theta.slice(); st.bestR = net.r.slice(); st.stagnation = 0; }
        } else if (rng.random() < o.revertProb) {
          net.theta = savedT; net.r = savedR; kept = false;
        } else { st.cur = nw; st.stagnation++; }
        st.kept.push(kept); st.perf.push(st.cur); st.mu.push(net.mutationRate);
        st.epoch++;
        if (st.stagnation >= o.patience) { st.stoppedAt = st.epoch - 1; st.done = true; }
        if (st.epoch >= o.epochs) st.done = true;
      }
      if (st.done && !st.finished) {
        st.finished = true;
        net.theta = st.bestTheta.slice(); net.r = st.bestR.slice();
      }
      return st;
    };
    return st;
  }
  freezeExtraBases() { this.kinds.forEach((k, i) => { if (EXTRA_BASES.includes(k)) this.frozen[i] = 1; }); }
}

// ---------------------------------------------------------------- data
export function targetFn(X, N, d) {
  const y = new Float64Array(N);
  for (let n = 0; n < N; n++) {
    const x = X.subarray(n * d, n * d + d);
    let v = d >= 2 ? Math.sin(x[0]) + 0.5 * Math.cos(x[1]) + (d > 2 ? 0.2 * Math.tanh(x[2]) : 0) : Math.sin(x[0]);
    y[n] = 0.5 * Math.tanh(v);
  }
  return y;
}
// The demo task of the paper (sec. 6): 200 noisy training points, 5,000 clean test points.
export function regressionData(seed, nTrain = 200, nTest = 5000, d = 3, noise = 0.1) {
  const rs = new RNG(1000 + seed);
  const X = rs.fillNormal(new Float64Array(nTrain * d));
  const y = targetFn(X, nTrain, d); for (let i = 0; i < nTrain; i++) y[i] += noise * rs.normal();
  const Xt = rs.fillNormal(new Float64Array(nTest * d));
  return { X, y, N: nTrain, Xt, yt: targetFn(Xt, nTest, d), Nt: nTest, d };
}
// The split task of sec. 7: one function, two halves of input space.
export function f2(X, N) {
  const y = new Float64Array(N);
  for (let n = 0; n < N; n++) y[n] = 0.5 * Math.tanh(Math.sin(X[2 * n]) + 0.5 * Math.cos(X[2 * n + 1]));
  return y;
}
export function splitData(seed, n = 200, nt = 2000) {
  const rs = new RNG(2000 + seed);
  const half = (sign, m) => {
    const X = new Float64Array(m * 2); let k = 0;
    while (k < m) {
      const a = rs.normal(), b = rs.normal();
      if ((sign < 0 && a < 0) || (sign > 0 && a >= 0)) { X[2 * k] = a; X[2 * k + 1] = b; k++; }
    }
    return X;
  };
  const XA = half(-1, n), XB = half(1, n);
  const yA = f2(XA, n), yB = f2(XB, n);
  for (let i = 0; i < n; i++) yA[i] += 0.05 * rs.normal();
  for (let i = 0; i < n; i++) yB[i] += 0.05 * rs.normal();
  const XAt = half(-1, nt), XBt = half(1, nt);
  return { XA, yA, XB, yB, XAt, yAt: f2(XAt, nt), XBt, yBt: f2(XBt, nt), n, nt };
}

// ---------------------------------------------------------------- importance
export function fdCurvature(loss, theta, h = 1e-3, upto = theta.length) {
  const f0 = loss(theta), out = new Float64Array(theta.length), t = theta.slice();
  for (let i = 0; i < upto; i++) {
    const v = t[i];
    t[i] = v + h; const fp = loss(t);
    t[i] = v - h; const fm = loss(t);
    t[i] = v;
    out[i] = (fp + fm - 2 * f0) / (h * h);
  }
  return out;
}
export function zoCurvatureFromStream(Z, S, dL) {
  const K = dL.length, d = Z[0].length;
  let m = 0; for (const v of dL) m += v; m /= K;
  const acc = new Float64Array(d), cnt = new Float64Array(d);
  for (let k = 0; k < K; k++) {
    const z = Z[k], s = S[k], dl = dL[k] - m;
    for (let i = 0; i < d; i++) if (s[i] > 0) { acc[i] += dl * (z[i] * z[i] - 1) / (s[i] * s[i]); cnt[i]++; }
  }
  for (let i = 0; i < d; i++) acc[i] /= Math.max(cnt[i], 1);
  return acc;
}
export function importanceToResistance(h, rMax = 0.95) {
  const pos = Array.from(h).filter((v) => v > 0).sort((a, b) => a - b);
  const kappa = pos.length ? median(pos) : 1;
  return Float64Array.from(h, (v) => { const p = Math.max(v, 0); return rMax * p / (p + kappa); });
}

// ---------------------------------------------------------------- baselines
export class MLP {
  constructor(sizes, rng) {
    this.sizes = sizes.slice(); const parts = [];
    for (let l = 0; l + 1 < sizes.length; l++) {
      const a = sizes[l], b = sizes[l + 1];
      for (let i = 0; i < a * b; i++) parts.push(rng.normal() / Math.sqrt(a));
      for (let i = 0; i < b; i++) parts.push(0);
    }
    this.theta = Float64Array.from(parts);
  }
  get nParams() { return this.theta.length; }
  forward(X, N, th = this.theta, keep = false) {
    let h = X, off = 0; const acts = [];
    const L = this.sizes.length - 1;
    for (let l = 0; l < L; l++) {
      const a = this.sizes[l], b = this.sizes[l + 1];
      acts.push(h);
      const out = new Float64Array(N * b);
      for (let n = 0; n < N; n++) for (let j = 0; j < b; j++) {
        let z = th[off + a * b + j];
        for (let i = 0; i < a; i++) z += h[n * a + i] * th[off + i * b + j];
        out[n * b + j] = l < L - 1 ? Math.tanh(z) : z;
      }
      off += a * b + b; h = out;
    }
    return keep ? { out: h, acts } : h;
  }
  mse(X, y, N, th = this.theta) {
    const o = this.forward(X, N, th); let s = 0;
    for (let n = 0; n < N; n++) { const d = o[n] - y[n]; s += d * d; }
    return s / N;
  }
  grad(X, y, N, th = this.theta) {
    const { out, acts } = this.forward(X, N, th, true);
    const L = this.sizes.length - 1;
    const offs = []; let off = 0;
    for (let l = 0; l < L; l++) { offs.push(off); off += this.sizes[l] * this.sizes[l + 1] + this.sizes[l + 1]; }
    const g = new Float64Array(th.length);
    let d = new Float64Array(N); for (let n = 0; n < N; n++) d[n] = 2 * (out[n] - y[n]) / N;
    for (let l = L - 1; l >= 0; l--) {
      const a = this.sizes[l], b = this.sizes[l + 1], A = acts[l], o = offs[l];
      for (let n = 0; n < N; n++) for (let j = 0; j < b; j++) {
        const dj = d[n * b + j];
        for (let i = 0; i < a; i++) g[o + i * b + j] += A[n * a + i] * dj;
        g[o + a * b + j] += dj;
      }
      if (l > 0) {
        const nd = new Float64Array(N * a);
        for (let n = 0; n < N; n++) for (let i = 0; i < a; i++) {
          let s = 0; for (let j = 0; j < b; j++) s += d[n * b + j] * th[o + i * b + j];
          const av = A[n * a + i]; nd[n * a + i] = s * (1 - av * av);
        }
        d = nd;
      }
    }
    return g;
  }
  adam(X, y, N, steps, lr = 0.01) {
    if (!this._adam) this._adam = { m: new Float64Array(this.theta.length), v: new Float64Array(this.theta.length), t: 0 };
    const S = this._adam, b1 = 0.9, b2 = 0.999, eps = 1e-8;
    for (let k = 0; k < steps; k++) {
      const g = this.grad(X, y, N); S.t++;
      for (let i = 0; i < g.length; i++) {
        S.m[i] = b1 * S.m[i] + (1 - b1) * g[i]; S.v[i] = b2 * S.v[i] + (1 - b2) * g[i] * g[i];
        this.theta[i] -= lr * (S.m[i] / (1 - b1 ** S.t)) / (Math.sqrt(S.v[i] / (1 - b2 ** S.t)) + eps);
      }
    }
    return this;
  }
}

// (1+1)-ES with Rechenberg's 1/5 success rule, as a resumable object.
export function onePlusOneES(loss, theta0, evals, sigma0 = 0.05, rng = new RNG(0), target = null) {
  const n = theta0.length, c = 0.817, windowLen = Math.max(10, Math.floor(n / 5));
  const st = { th: theta0.slice(), sigma: sigma0, succ: 0, k: 1, used: 1, done: false };
  st.f = loss(st.th);
  const cand = new Float64Array(n);
  st.step = (m) => {
    for (let it = 0; it < m && !st.done; it++) {
      if (st.k >= evals) { st.done = true; break; }
      for (let i = 0; i < n; i++) cand[i] = st.th[i] + st.sigma * rng.normal();
      const fc = loss(cand); st.used++;
      if (fc <= st.f) { st.th.set(cand); st.f = fc; st.succ++; }
      if (st.k % windowLen === 0) {
        const rate = st.succ / windowLen;
        st.sigma = rate > 0.2 ? st.sigma / c : rate < 0.2 ? st.sigma * c : st.sigma;
        st.succ = 0;
      }
      st.k++;
      if (target !== null && st.f <= target) st.done = true;
    }
    if (st.k >= evals) st.done = true;
    return st;
  };
  return st;
}

// ---------------------------------------------------------------- stats
export function median(a) {
  const s = Array.from(a).sort((x, y) => x - y), m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}
function ranks(a) {
  const idx = Array.from(a, (_, i) => i).sort((i, j) => a[i] - a[j]);
  const r = new Float64Array(a.length); idx.forEach((i, k) => { r[i] = k; }); return r;
}
export function pearson(a, b) {
  const n = a.length; let ma = 0, mb = 0;
  for (let i = 0; i < n; i++) { ma += a[i]; mb += b[i]; } ma /= n; mb /= n;
  let sab = 0, saa = 0, sbb = 0;
  for (let i = 0; i < n; i++) { const x = a[i] - ma, y = b[i] - mb; sab += x * y; saa += x * x; sbb += y * y; }
  return sab / Math.sqrt(saa * sbb);
}
export function spearman(a, b) { return pearson(ranks(a), ranks(b)); }
export function meanSd(a) {
  const n = a.length; let m = 0; for (const v of a) m += v; m /= n;
  let s = 0; for (const v of a) s += (v - m) ** 2;
  return [m, n > 1 ? Math.sqrt(s / (n - 1)) : 0];
}
