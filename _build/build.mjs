import { mark, loops, favicon } from "./art.mjs";
// Builds the EMNS site into the root of the `web` branch.
//   cd _build && npm install && node build.mjs
// Inputs: content/*.mjs, the paper (paper/EMNS.md from the main branch, copied
// to _build/src/EMNS.md), figures and results JSON in _build/src/.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import katex from "katex";
import { marked } from "marked";
import en from "./content/en.mjs";
import tr from "./content/tr.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, "..");
const SRC = path.join(HERE, "src");
const NM = path.join(HERE, "node_modules");
const SITE = "https://theomgdev.github.io/EMNS/";
const REPO = "https://github.com/theomgdev/EMNS";
const PORTFOLIO = "https://theomgdev.github.io/";
const DATE = "2026-12-20";
const UPDATED = new Date().toISOString().slice(0, 10);
const write = (rel, s) => { const p = path.join(ROOT, rel); fs.mkdirSync(path.dirname(p), { recursive: true }); fs.writeFileSync(p, s); };
const copy = (from, rel) => { const p = path.join(ROOT, rel); fs.mkdirSync(path.dirname(p), { recursive: true }); fs.copyFileSync(from, p); };
const esc = (s) => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const strip = (s) => String(s).replace(/<[^>]+>/g, "").replace(/\$([^$]+)\$/g, "$1");

// ------------------------------------------------------------------ math
function tex(s, display) {
  return katex.renderToString(s, { displayMode: display, throwOnError: false, output: "html", strict: "ignore" });
}
function math(html) {
  return html.replace(/\$\$([\s\S]+?)\$\$/g, (_, m) => `<div class="eq">${tex(m.trim(), true)}</div>`)
    .replace(/\$([^$\n]+?)\$/g, (_, m) => tex(m, false));
}

// ------------------------------------------------------------------ assets
function assets() {
  // The local CK typefaces are committed with the site.
  // KaTeX: CSS with woff2 only
  let kcss = fs.readFileSync(path.join(NM, "katex/dist/katex.min.css"), "utf8");
  kcss = kcss.replace(/src:url\((fonts\/[^)]+\.woff2)\) format\("woff2"\)(,url\([^)]+\) format\("[^"]+"\))*/g, 'src:url($1) format("woff2")');
  write("assets/katex/katex.min.css", kcss);
  for (const f of fs.readdirSync(path.join(NM, "katex/dist/fonts"))) if (f.endsWith(".woff2")) copy(path.join(NM, "katex/dist/fonts", f), "assets/katex/fonts/" + f);
  for (const f of fs.readdirSync(path.join(SRC, "figures"))) copy(path.join(SRC, "figures", f), "assets/fig/" + f);
  // the paper's raw numbers, slimmed for the charts
  const e1 = JSON.parse(fs.readFileSync(path.join(SRC, "results/e1_benchmark.json")));
  const e4 = JSON.parse(fs.readFileSync(path.join(SRC, "results/e4_continual.json"), "utf8").replace(/\bNaN\b/g, "null"));
  write("assets/data/e1.json", JSON.stringify({ note: e1.note, table: e1.table.map((r) => ({ method: r.method, mean: r.test_mse_mean, sd: r.test_mse_sd, evals: r.evals_mean, params: r.params, seeds: r.per_seed })) }));
  const raw = e4.part_b_raw;
  write("assets/data/e4.json", JSON.stringify(Object.fromEntries(Object.entries(raw).map(([k, v]) => [k, v.map((x) => ({ AA: x.A_after_A, AB: x.A_after_B, BB: x.B_after_B }))]))));
}

// ------------------------------------------------------------------ shared bits
const ICON_MOON = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round"/></svg>`;

function jsonld(t) {
  const author = { "@type": "Person", name: "Cahit Karahan", url: PORTFOLIO, sameAs: ["https://github.com/theomgdev"] };
  const g = [
    { "@type": "ScholarlyArticle", "@id": SITE + "paper/#article", headline: "Does Mutation Resistance Learn What Matters? Evolvable Modular Neural Systems, Revisited",
      alternativeHeadline: "EMNS v2", name: "EMNS: Evolvable Modular Neural Systems, revisited", author, datePublished: DATE, dateModified: UPDATED, version: "2.0",
      inLanguage: "en", url: SITE + "paper/", mainEntityOfPage: SITE + "paper/", image: SITE + "assets/img/og.png",
      description: en.description, abstract: strip(en.hero.lede.join(" ")),
      keywords: ["evolution strategies", "self-adaptation", "gradient-free learning", "continual learning", "metaplasticity", "neuroevolution", "catastrophic forgetting", "zeroth-order optimization"],
      license: "https://opensource.org/licenses/MIT", isBasedOn: REPO + "/blob/main/archive/README_v1.md",
      isAccessibleForFree: true, about: [{ "@type": "Thing", name: "Evolution strategy" }, { "@type": "Thing", name: "Catastrophic interference" }, { "@type": "Thing", name: "Metaplasticity" }],
      citation: refs.map((r) => strip(r)).slice(0, 40), associatedMedia: { "@id": SITE + "#code" } },
    { "@type": "SoftwareSourceCode", "@id": SITE + "#code", name: "EMNS", codeRepository: REPO, programmingLanguage: ["Python", "JavaScript"],
      runtimePlatform: "NumPy", license: "https://opensource.org/licenses/MIT", author, version: "2.0.0", description: "Faithful vectorised EMNS learner, baselines, gradient-free importance estimators and every experiment of the paper." },
    { "@type": "WebSite", "@id": SITE + "#site", url: SITE, name: "EMNS", inLanguage: ["en", "tr"], author, publisher: author },
  ];
  return `<script type="application/ld+json">${JSON.stringify({ "@context": "https://schema.org", "@graph": g })}</script>`;
}

function head({ t, title, description, canonical, base, extra = "", alt = true, type = "website" }) {
  return `<!doctype html>
<html lang="${t.lang}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${esc(title)}</title>
<meta name="description" content="${esc(description)}">
<meta name="author" content="Cahit Karahan">
<link rel="canonical" href="${canonical}">
${alt ? `<link rel="alternate" hreflang="en" href="${SITE}">
<link rel="alternate" hreflang="tr" href="${SITE}tr/">
<link rel="alternate" hreflang="x-default" href="${SITE}">` : ""}
<meta name="theme-color" content="#f8f7f2" media="(prefers-color-scheme: light)">
<meta name="theme-color" content="#13120e" media="(prefers-color-scheme: dark)">
<meta property="og:type" content="${type}">
<meta property="og:site_name" content="EMNS">
<meta property="og:title" content="${esc(title.replace(/ \| Cahit Karahan$/, ""))}">
<meta property="og:description" content="${esc(description)}">
<meta property="og:url" content="${canonical}">
<meta property="og:image" content="${SITE}assets/img/og.png">
<meta property="og:image:width" content="1200">
<meta property="og:image:height" content="630">
<meta property="og:image:alt" content="${esc(t.ogAlt)}">
<meta property="og:locale" content="${t.lang === "tr" ? "tr_TR" : "en_US"}">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="${esc(title.replace(/ \| Cahit Karahan$/, ""))}">
<meta name="twitter:description" content="${esc(description)}">
<meta name="twitter:image" content="${SITE}assets/img/og.png">
<link rel="icon" href="${base}favicon.svg" type="image/svg+xml">
<link rel="icon" href="${base}assets/img/favicon-32.png" sizes="32x32" type="image/png">
<link rel="apple-touch-icon" href="${base}assets/img/apple-touch-icon.png">
<link rel="sitemap" type="application/xml" href="${base}sitemap.xml">
<link rel="preload" href="${base}assets/fonts/monasans-normal-latin.woff2" as="font" type="font/woff2" crossorigin>
<link rel="preload" href="${base}assets/fonts/literata-normal-latin.woff2" as="font" type="font/woff2" crossorigin>
<link rel="stylesheet" href="${base}assets/css/site.css?v=${V}">
<link rel="stylesheet" href="${base}assets/katex/katex.min.css" media="print" onload="this.media='all'">
<script>(function(){try{var t=localStorage.getItem("emns-theme");if(t)document.documentElement.dataset.theme=t;}catch(e){}})();</script>
${extra}
</head>`;
}

function header(t, base, active) {
  const n = t.nav;
  const home = base + (t.lang === "tr" ? "tr/" : "");
  return `<a class="skip" href="#main">${n.skip}</a>
<header class="top"><div class="top-in">
<a class="brand" href="${PORTFOLIO}${t.lang === "tr" ? "tr/" : ""}" aria-label="Cahit Karahan"><svg viewBox="0 0 76 42" aria-hidden="true">${mark}</svg><span>Cahit Karahan</span></a>
<a class="project" href="${home}">EMNS</a>
<nav aria-label="${t.lang === "tr" ? "Ana menü" : "Main"}">
<a class="opt" href="${home}#experiments">${n.lab}</a>
<a class="opt" href="${home}#results">${n.results}</a>
<a href="${base}paper/"${active === "paper" ? ' aria-current="page"' : ""}>${n.paper}</a>
<a class="opt" href="${home}#cite">${n.cite}</a>
<a class="opt" href="${REPO}" rel="noopener" lang="en">GitHub</a>
<a class="language" aria-label="${n.other}" href="${base}${n.otherHref}" hreflang="${t.lang === "en" ? "tr" : "en"}" lang="${t.lang === "en" ? "tr" : "en"}">${t.lang === "tr" ? "EN" : "TR"}</a>
<button class="theme-btn" type="button" data-theme-toggle aria-label="${n.theme}" title="${n.theme}">${ICON_MOON}</button>
</nav></div></header>`;
}

function footer(t, base) {
  const f = t.footer;
  const tr = t.lang === "tr";
  return `<footer class="foot"><div class="wrap">
<nav class="row related" aria-label="${tr ? "Diğer araştırmalar" : "More research"}"><a href="${PORTFOLIO}${tr ? "tr/arastirma/" : "research/"}">${tr ? "Tüm araştırmalarım" : "All my research"} ↗</a><a href="${PORTFOLIO}UTI/">UTI</a><a href="${PORTFOLIO}who-put-this-here/">Who Put This Here?</a></nav>
<div class="row"><span>${f.made} <a href="${PORTFOLIO}">Cahit Karahan</a></span><a href="${REPO}">github.com/theomgdev/EMNS</a><a href="${REPO}/discussions">Discussions</a><a href="${REPO}/tree/web">${f.src}</a></div>
<div class="row"><span>${f.license}</span><span>${f.privacy}</span><span>v2.0 · ${DATE}</span></div>
</div></footer>`;
}

// ------------------------------------------------------------------ code blocks
function hl(code, lang) {
  let s = esc(code);
  if (lang === "bash") s = s.replace(/(#[^\n]*)/g, '<span class="tok-c">$1</span>');
  if (lang === "python") {
    s = s.replace(/(#[^\n]*)/g, '<span class="tok-c">$1</span>')
      .replace(/(&quot;[^&\n]*?&quot;|'[^'\n]*')/g, '<span class="tok-s">$1</span>')
      .replace(/\b(import|from|as|print|for|in|def|return)\b/g, '<span class="tok-k">$1</span>');
  }
  return s;
}
const codeBlock = (code, lang, t) => `<div class="code"><pre><code class="language-${lang}">${hl(code, lang)}</code></pre><button class="copy" type="button" data-copy data-label="${t.repro.copy}" data-done="${t.repro.copied}">${t.repro.copy}</button></div>`;

const BIBTEX = `@misc{karahan2026emns,
  author       = {Karahan, Cahit},
  title        = {Does Mutation Resistance Learn What Matters?
                  {E}volvable {M}odular {N}eural {S}ystems, Revisited},
  year         = {2026},
  month        = dec,
  version      = {2.0},
  howpublished = {\\url{https://github.com/theomgdev/EMNS}},
  url          = {https://theomgdev.github.io/EMNS/},
  note         = {Code, data and interactive experiments at the URL}
}`;
const PLAIN = "Karahan, C. (2026). Does mutation resistance learn what matters? Evolvable Modular Neural Systems, revisited (Version 2.0). https://theomgdev.github.io/EMNS/";

// ------------------------------------------------------------------ index sections
const nf = (t, n) => n.toLocaleString(t.lang === "tr" ? "tr-TR" : "en-US");
function seg(name, opts, checked) {
  return `<span class="seg" role="radiogroup">${opts.map(([v, l]) => `<label><input type="radio" name="${name}" value="${v}"${String(v) === String(checked) ? " checked" : ""}><span>${l}</span></label>`).join("")}</span>`;
}
function labShell(t, name, inner) {
  return `<div class="lab" data-lab="${name}"><div class="lab-bar"><span class="badge">${t.lab.badge}</span><span>JS · Web Workers · CPU</span></div><div class="lab-body">${inner}<p class="port-note">${t.lab.portNote}</p></div></div>`;
}
const runRow = (t, extra = "") => `<div class="runrow"><button class="btn solid" type="button" data-run>${t.lab.run}</button>${extra}<div class="progress" aria-hidden="true"><i></i></div><span class="status" role="status" aria-live="polite"></span></div>`;
const host = (id, label, empty) => `<div class="chart-host empty" id="${id}" data-empty="${esc(empty || "")}" role="figure" aria-label="${esc(label)}"></div>`;

function heroSection(t, base) {
  const h = t.hero;
  const mean = t.lang === "tr" ? "0,150" : "0.150";
  return `<section class="hero"><div class="wrap">
<div class="hero-grid">
<div>
<p class="kicker" lang="en">${h.kicker}</p>
<h1>${h.h1.slice(0, -1)}<span class="q">.</span></h1>
<p class="intro">${h.intro}</p>
<div class="cta"><a class="btn solid" href="#live">${h.ctaLab} <span aria-hidden="true">↓</span></a><a href="${base}paper/">${h.ctaPaper}</a></div>
</div>
<figure class="result">
<div class="orbits">
<svg viewBox="0 0 544 290" xmlns:xlink="http://www.w3.org/1999/xlink" aria-hidden="true">${loops("var(--ink)", "var(--signal)")}</svg>
<span>${mean}</span><span>${mean}</span>
</div>
<figcaption>
<div class="specimens"><span>${h.active}</span><span>${h.ghosts}</span></div>
${h.result} <a href="${base}paper/#52-a-control-group-ghost-parameters">${h.source}</a>
</figcaption></figure>
</div>
<nav class="jump" id="experiments" aria-label="${h.jump}"><strong>${h.jump}</strong>
${["resistance", "benchmark", "continual", "scaling"].map((lab,i) => `<a href="#lab-${lab}"><span>0${i+1}</span>${h.links[i]}</a>`).join("")}
</nav>
</div></section>`;
}

function demoSection(t) {
  const h = t.hero;
  const ring = (w, fill) => `<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="5.5" fill="${fill}" stroke="var(--ink)" stroke-width="${w}"/></svg>`;
  return `<section class="sec" id="live"><div class="wrap hero-grid">
<div>
<p class="kicker">EMNS v2.0 · ${t.lang === "tr" ? "20 Aralık 2026" : "20 December 2026"}</p>
<h2>${h.question}</h2>
<p class="figcap">${h.hypothesis}</p>
<p class="figcap" id="hero-cap">${h.caption}</p>
<p class="note" data-reduced hidden>${h.reduced}</p>
<div class="cta"><a href="#lab-resistance">${h.links[0]} ↓</a><a href="${REPO}">${h.ctaCode} ↗</a></div>
</div>
<figure class="field" id="hero-field" aria-labelledby="hero-cap">
<div class="field-head"><span><span class="live-dot" data-live></span>${h.figTitle}</span><button class="btn small" type="button" data-hero-toggle data-pause="${h.play}" data-resume="${h.resume}">${h.play}</button></div>
<canvas id="hero-canvas" height="300" aria-hidden="true"></canvas>
<div class="legend-row"><span>${ring(2.6, "none")}${h.legendRing}</span><span>${ring(1, "var(--ink)")}${h.legendFill}</span><span><svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="5.5" fill="none" stroke="var(--c-ghost)" stroke-width="1.2" stroke-dasharray="2 2"/></svg>${h.legendGhost}</span></div>
<div class="field-controls"><span>${h.stepLabel}</span><span class="seg"><button type="button" aria-pressed="true" data-hero-step="0.02">${h.stepReleased}</button><button type="button" aria-pressed="false" data-hero-step="1">${h.stepEq2}</button></span></div>
<dl class="readouts" aria-live="off">${Object.entries(h.readouts).map(([k, l]) => `<div><dt>${l}</dt><dd data-ro="${k}">–</dd></div>`).join("")}</dl>
</figure>
</div></section>`;
}

function summarySection(t) {
  const s = t.summary;
  return `<section class="sec" id="${s.id}"><div class="wrap">
<p class="kicker">${s.kicker}</p><h2>${s.h2}</h2>
<ol class="ledger">${s.rows.map((r) => `<li><div class="big">${r.big}</div><div><h3>${r.q}</h3><p>${r.a}</p></div><div class="refs"><a href="paper/#${secId(r.ref)}">${s.sec} ${r.ref}</a><a href="${r.lab}">${s.run} →</a></div></li>`).join("")}</ol>
</div></section>`;
}
function secId(ref) {
  const n = ref.replace("§", "").split(/[–-]/)[0];
  return { 4: "4-reproducing-the-original-claims", 5: "5-does-resistance-learn-importance", 6: "6-where-the-accuracy-comes-from", 7: "7-giving-resistance-something-real-to-remember", 8: "8-the-scaling-wall-measured-on-a-cpu" }[n] || "";
}

function howSection(t) {
  const h = t.how;
  const eqs = String.raw`$$s_k = \operatorname{clip}_{[-10,10]}\big(g_k w_k x_k + b_k\big)$$
$$a = \operatorname{clip}_{[-5,5]}\Big(\alpha_1 \textstyle\sum_k s_k + \alpha_2 \sum_k s_k^2 + \alpha_3 \sum_k \sqrt{|s_k|} + \alpha_4 \sum_k \sin s_k + \alpha_5 \sum_k e^{-s_k^2}\Big)$$
$$y = \operatorname{clip}_{[-5,5]}\big(\beta_1 \tanh a + \beta_2\,\sigma(a) + \beta_3 \operatorname{ReLU}(a) + \beta_4\, a\,\sigma(a) + \beta_5\, a\big)$$`;
  const prop = String.raw`$$\mathbb E\big[r_i^{(T)} - r_i^{(0)}\big] = 0, \qquad \operatorname{Var}\big[r_i^{(T)} - r_i^{(0)}\big] \approx (0.02)^2\,(1 - r_i)^2 \sum_{t \le T} \mu_t^2\, \mathbb 1[K_t]$$`;
  const lanes = `<div class="lanes"><svg viewBox="0 0 520 150" role="img" aria-label="${esc(h.orderH)}">
<text class="lane-lbl" x="0" y="28">${h.laneVal}</text><text class="lane-lbl" x="0" y="78">${h.laneRes}</text><text class="lane-lbl" x="0" y="128">${h.laneSel}</text>
<rect class="box" x="92" y="12" width="170" height="26" rx="2"/><text x="177" y="29" text-anchor="middle">${h.laneA}</text>
<rect class="box hot" x="282" y="62" width="170" height="26" rx="2"/><text x="367" y="79" text-anchor="middle">${h.laneB}</text>
<rect class="box" x="92" y="112" width="170" height="26" rx="2"/><text x="177" y="129" text-anchor="middle">${h.laneC}</text>
<path class="arrow" d="M177 38 V108" marker-end="url(#ah)"/>
<path class="blind" d="M367 90 V125 H272"/><text class="blind-t" x="372" y="118">✕</text><text class="blind-t" x="282" y="146">${h.laneNote}</text>
<defs><marker id="ah" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L8 4 L0 8 z" fill="var(--ink-3)"/></marker></defs>
</svg></div>`;
  return `<section class="sec" id="${h.id}"><div class="wrap">
<p class="kicker">${h.kicker}</p><h2>${h.h2}</h2>
<div class="prose"><p class="lead">${h.intro}</p></div>
<div class="two">
<div>
<h3>${h.neuronH}</h3><p>${h.neuronP}</p>${eqs}<p>${h.neuronCount}</p>
<div class="playground" id="neuron-play"><h4>${h.playH}</h4><p>${h.playP}</p>
${host("neuron-chart", h.playH, "")}
<div class="sliders">${h.bases.map((b, i) => `<label><span>β${i + 1} ${b}</span><input type="range" min="-1.5" max="1.5" step="0.05" value="${i === 0 ? 1 : 0}" data-beta="${i}" aria-label="β${i + 1} ${b}"><output>${i === 0 ? "1.00" : "0.00"}</output></label>`).join("")}</div>
<p style="margin:0.7rem 0 0"><button class="btn small" type="button" data-beta-reset>${h.reset}</button></p>
</div>
</div>
<div>
<h3>${h.learnerH}</h3><p>${h.learnerP}</p>
<ol class="steps">${h.steps.map((s) => `<li>${s}</li>`).join("")}</ol>
<div class="callout"><h4>${h.orderH}</h4><p>${h.orderP}</p></div>
${lanes}
<div class="prop"><h4>${h.propH}</h4><p>${h.propP}</p>${prop}<p>${h.propAfter}</p></div>
<h3>${h.fieldH}</h3><p>${h.fieldP}</p>
</div>
</div>
</div></section>`;
}

function lab1Section(t) {
  const L = t.lab1;
  const inner = `<div class="presets"><span>${L.presets}</span>
<button class="chip" type="button" data-preset="audit" aria-pressed="false">${L.p1}</button>
<button class="chip" type="button" data-preset="ghost" aria-pressed="true">${L.p2}</button>
<button class="chip" type="button" data-preset="eq2" aria-pressed="false">${L.p3}</button>
<button class="chip" type="button" data-preset="pre" aria-pressed="false">${L.p4}</button></div>
<div class="controls">
<div class="ctl">${L.order}${seg("l1-order", [["post", L.post], ["pre", L.pre]], "post")}</div>
<div class="ctl">${L.step}${seg("l1-step", [["0.02", "0.02"], ["1", "1"]], "0.02")}</div>
<div class="ctl">${L.init}${seg("l1-init", [["handset", L.handset], ["uniform", L.uniform]], "uniform")}</div>
<div class="ctl">${L.ghosts}${seg("l1-ghosts", [["0", "0"], ["100", "100"]], "100")}</div>
<div class="ctl">${L.steps}${seg("l1-epochs", [2000, 5000, 10000].map((v) => [String(v), nf(t, v)]), "10000")}</div>
<label class="ctl">${t.lab.seed}<input type="number" min="0" max="9999" value="0" data-seed></label>
<label class="check"><input type="checkbox" data-early>${L.early}</label>
</div>
${runRow(t)}
<div class="grid2">
<div class="panel"><h4>${L.cImp}</h4>${host("l1-imp", L.cImp, "")}<div class="legend" id="l1-legend"></div></div>
<div class="panel"><h4 data-l1-third>${L.cInit}</h4>${host("l1-init", L.cInit, "")}</div>
<div class="panel"><h4>${L.cLoss}</h4>${host("l1-loss", L.cLoss, "")}</div>
<div class="panel"><h4>${L.cHist}</h4>${host("l1-hist", L.cHist, "")}</div>
</div>
<p class="verdict" id="l1-verdict" aria-live="polite"></p>
<div class="table-wrap"><table class="stat-table" id="l1-stats"><thead><tr><th></th><th class="num">${t.lab.you}</th><th class="num">${t.lab.paperSays}</th></tr></thead><tbody></tbody></table></div>`;
  return `<section class="sec" id="${L.id}"><div class="wrap">
<p class="kicker">${L.kicker}</p><h2>${L.h2}</h2><div class="prose"><p>${L.intro}</p></div>
${labShell(t, "resistance", inner)}
<figure class="plate"><img src="assets/fig/fig3_ghost_control.png" width="1108" height="482" loading="lazy" alt="${t.lang === "tr" ? "Makaledeki Şekil 3: dört varyant için en önemli parametrelerin, tüm gerçek parametrelerin ve hayaletlerin direnci, ve önemle Spearman korelasyonu." : "Figure 3 of the paper: resistance of top-importance parameters, all real parameters and ghosts, and Spearman correlation with importance, for four variants."}"><figcaption>${t.lang === "tr" ? "Makaledeki Şekil 3: dört varyantın hepsinde en önemli parametreler, sıradan parametreler ve hayaletler benzer dirençlerle bitiriyor (8 tohum)." : "Figure 3 of the paper: under all four variants the most important parameters, the ordinary ones and the ghosts end with similar resistance (8 seeds)."}</figcaption></figure>
</div></section>`;
}

function lab2Section(t) {
  const L = t.lab2;
  const meth = Object.entries(L.methods);
  const inner = `<h3 style="margin-top:0">${L.raceH}</h3><p style="font-size:0.98rem;color:var(--ink-2)">${L.raceP}</p>
<div class="controls"><label class="ctl">${t.lab.seed}<input type="number" min="0" max="9999" value="0" data-seed></label>
<div class="ctl">${L.budget}${seg("l2-budget", [2000, 5000, 10000].map((v) => [String(v), nf(t, v)]), "10000")}</div></div>
${runRow(t)}
<div class="legend">${meth.map(([k, l]) => `<span><i class="sw line${k === "emns-full" ? " dash" : ""} c-sw-${colorOf(k)}"></i>${l}</span>`).join("")}<span><i class="sw line dash c-sw-ink2"></i>${L.target}</span></div>
<div class="grid2" style="margin-top:0.6rem">
<div class="panel"><h4>${L.cCurve}</h4>${host("l2-curve", L.cCurve, "")}</div>
<div class="panel"><h4>${L.cSlice}</h4>${host("l2-slice", L.cSlice, "")}</div>
</div>
<div class="table-wrap"><table id="l2-table"><thead><tr>${L.th.map((h, i) => `<th${i ? ' class="num"' : ""}>${h}</th>`).join("")}</tr></thead><tbody></tbody></table></div>
<p class="note">${L.adamNote}</p>`;
  return `<section class="sec" id="${L.id}"><div class="wrap">
<p class="kicker">${L.kicker}</p><h2>${L.h2}</h2><div class="prose"><p>${L.intro}</p></div>
<h3>${L.paperH}</h3><div class="prose"><p style="font-size:1rem;color:var(--ink-2)">${L.paperP}</p></div>
${host("l2-paper", L.paperH, "")}
${labShell(t, "benchmark", inner)}
</div></section>`;
}
function colorOf(k) {
  return { emns: "emns", "emns-full": "misc", "emns-fixed": "zo", "es-mlp": "es", adam: "adam",
    released: "emns", "rand-resist": "ghost", "zo-resist": "zo", "fd-resist": "fd", "zo-anchor": "misc", joint: "ink" }[k];
}

function lab3Section(t) {
  const L = t.lab3;
  const inner = `<div class="controls"><label class="ctl">${t.lab.seed}<input type="number" min="0" max="9999" value="0" data-seed></label>
<div class="ctl">${L.perTask}${seg("l3-epochs", [["3000", L.quick], ["6000", L.paperSize]], "6000")}</div></div>
${runRow(t)}
<div class="legend" id="l3-legend">${Object.entries(L.methods).map(([k, [n]]) => `<span><i class="sw line c-sw-${colorOf(k)}"></i>${n}</span>`).join("")}<span><i class="sw line c-sw-ink2"></i>${L.afterA}</span></div>
<div class="panel" style="margin-top:0.6rem"><h4>${L.cSlice}</h4>${host("l3-slice", L.cSlice, "")}</div>
<div class="table-wrap"><table id="l3-table"><thead><tr>${L.th.map((h, i) => `<th${i ? ' class="num"' : ""}>${h}</th>`).join("")}</tr></thead><tbody></tbody></table></div>
<p class="note" id="l3-extra"></p>
<p class="note">${L.oneSeed}</p>`;
  return `<section class="sec" id="${L.id}"><div class="wrap">
<p class="kicker">${L.kicker}</p><h2>${L.h2}</h2><div class="prose"><p>${L.intro}</p>
<h3>${L.methodsH}</h3><div class="table-wrap"><table><tbody>${Object.entries(L.methods).map(([k, [n, d]]) => `<tr><td style="white-space:nowrap"><i class="sw c-sw-${colorOf(k)}" style="display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:0.45rem"></i><strong>${n}</strong></td><td style="color:var(--ink-2)">${d}</td></tr>`).join("")}</tbody></table></div></div>
${labShell(t, "continual", inner)}
<h3>${L.paperH}</h3><div class="prose"><p style="font-size:1rem;color:var(--ink-2)">${L.paperP}</p></div>
${host("l3-paper", L.paperH, "")}
</div></section>`;
}

function lab4Section(t) {
  const L = t.lab4;
  const dims = [10, 30, 100, 300, 1000, 3000, 10000];
  const inner = `<div class="controls"><div class="ctl">${L.dims}<span style="display:flex;flex-wrap:wrap;gap:0.3rem 0.8rem">${dims.map((d) => `<label class="check"><input type="checkbox" value="${d}" data-dim${d < 10000 ? " checked" : ""}>${nf(t, d)}</label>`).join("")}</span></div>
<label class="ctl">${t.lab.seed}<input type="number" min="0" max="9999" value="0" data-seed></label></div>
<p class="note" style="margin-top:-0.4rem">${L.big}</p>
${runRow(t)}
${host("l4-chart", L.cY, "")}
<div class="legend"><span><i class="sw line c-sw-emns"></i>${L.law}</span><span><i class="sw line c-sw-adam"></i>${L.gd}</span><span><i class="sw c-sw-ink"></i>${L.yours}</span></div>
<div class="table-wrap"><table id="l4-table"><thead><tr>${L.th.map((h, i) => `<th${i ? ' class="num"' : ""}>${h}</th>`).join("")}</tr></thead><tbody></tbody></table></div>`;
  return `<section class="sec" id="${L.id}"><div class="wrap">
<p class="kicker">${L.kicker}</p><h2>${L.h2}</h2><div class="prose"><p>${L.intro}</p></div>
${labShell(t, "scaling", inner)}
<div class="prose"><h3>${L.calcH}</h3><p>${L.calcP}</p>
<p><label class="ctl" style="display:inline-flex">${L.calcLabel} <input type="number" id="calc-d" min="1" step="1" value="1000000" style="width:9rem"></label></p>
<p id="calc-out" aria-live="polite"></p><p>${L.gpuP}</p></div>
</div></section>`;
}

function claimsSection(t) {
  const C = t.claims;
  const group = (s) => (["holds", "refuted"].includes(s) ? s : ["changed", "partly"].includes(s) ? "changed" : "other");
  return `<section class="sec" id="${C.id}"><div class="wrap">
<p class="kicker">${C.kicker}</p><h2>${C.h2}</h2><div class="prose"><p>${C.intro}</p></div>
<div class="filters" role="group" aria-label="Filter"><button class="chip" type="button" data-filter="all" aria-pressed="true">${C.all}</button>${C.filters.map(([k, l]) => `<button class="chip" type="button" data-filter="${k}" aria-pressed="false">${l}</button>`).join("")}</div>
<div class="table-wrap"><table class="claims"><thead><tr>${C.th.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>
${C.rows.map(([c, s, note, ev], i) => `<tr data-group="${group(s)}"><td>${i + 1}</td><td>${c}${note ? `<br><span class="ev" style="font-size:0.86rem;color:var(--ink-2)">${note}</span>` : ""}</td><td><span class="st st-${s}">${C.status[s]}</span></td><td class="ref">${ev}</td></tr>`).join("")}
</tbody></table></div>
</div></section>`;
}

function nextSection(t) {
  const N = t.next;
  return `<section class="sec" id="${N.id}"><div class="wrap">
<p class="kicker">${N.kicker}</p><h2>${N.h2}</h2>
<blockquote class="quote">${N.quote}</blockquote>
<div class="prose"><p>${N.intro}</p></div>
<div class="dirs">${N.items.map(([h, p, f], i) => `<article><span class="n">0${i + 1}</span><h3>${h}</h3><p>${p}</p><p class="fail">${N.fail} ${f.replace(/^Fails if /, "")}</p></article>`).join("")}</div>
<div class="prose"><p>${N.discuss} <a href="${REPO}/discussions">${N.discussLink}</a>.</p></div>
</div></section>`;
}

function faqSection(t) {
  const F = t.faq;
  return `<section class="sec faq" id="${F.id}"><div class="wrap"><div class="prose">
<p class="kicker">${F.kicker}</p><h2>${F.h2}</h2>
${F.items.map(([q, a]) => `<details><summary>${q}</summary><p>${a}</p></details>`).join("")}
</div></div></section>`;
}

function reproSection(t) {
  const R = t.repro;
  const sh = `git clone https://github.com/theomgdev/EMNS && cd EMNS
pip install -r requirements.txt
python -m pytest -q        # includes a bit-exact check against the 2025 code
bash reproduce.sh          # every experiment and figure, ~40 min on 4 CPU cores`;
  const py = `import numpy as np
from emns import EMNS, make_demo_data

X, y = make_demo_data(n_samples=200, n_features=3, noise=0.1)
net = EMNS([3, 8, 5, 1], mutation_rate=0.01, rng=np.random.RandomState(0))
history = net.train(X, y, epochs=10_000, patience=10**9)
print(net.mse(X, y), net.n_params)`;
  return `<section class="sec" id="${R.id}"><div class="wrap"><div class="prose">
<p class="kicker">${R.kicker}</p><h2>${R.h2}</h2><p>${R.p}</p>
${codeBlock(sh, "bash", t)}
<h3>${R.useH}</h3>
${codeBlock(py, "python", t)}
</div></div></section>`;
}

function citeSection(t) {
  const C = t.cite, H = t.history;
  return `<section class="sec" id="${C.id}"><div class="wrap"><div class="prose">
<p class="kicker">${C.kicker}</p><h2>${C.h2}</h2><p>${C.p}</p>
<h3>BibTeX</h3>${codeBlock(BIBTEX, "bibtex", t)}
<h3>${C.plain}</h3>${codeBlock(PLAIN, "text", t)}
<h3>${H.h}</h3>
<div class="table-wrap"><table class="history"><tbody>${H.rows.map(([v, d, s]) => `<tr><td>${v}</td><td>${d}</td><td>${s}</td></tr>`).join("")}</tbody></table></div>
</div></div></section>`;
}

function i18nJSON(t) {
  const call = (f, n) => f(...Array.from({ length: n }, (_, i) => `{${i}}`));
  const j = {
    lang: t.lang, lab: t.lab, hero: t.hero,
    lab1: Object.assign({}, t.lab1, { verdictGhost: call(t.lab1.verdictGhost, 1), verdictNoGhost: call(t.lab1.verdictNoGhost, 1) }),
    lab2: t.lab2, lab3: Object.assign({}, t.lab3, { extra: call(t.lab3.extra, 2) }),
    lab4: Object.assign({}, t.lab4, { calcOut: call(t.lab4.calcOut, 2) }),
  };
  return `<script type="application/json" id="i18n">${JSON.stringify(j).replace(/</g, "\\u003c")}</script>`;
}

function indexPage(t) {
  const base = t.lang === "tr" ? "../" : "";
  const canonical = SITE + (t.lang === "tr" ? "tr/" : "");
  const body = math([heroSection(t, base), demoSection(t), summarySection(t), howSection(t), lab1Section(t), lab2Section(t), lab3Section(t), lab4Section(t), claimsSection(t), nextSection(t), faqSection(t), reproSection(t), citeSection(t)].join("\n"));
  let html = `${head({ t, title: t.title, description: t.description, canonical, base, extra: jsonld(t) })}
<body>
${header(t, base, "home")}
<main id="main">
${body}
</main>
${footer(t, base)}
${i18nJSON(t)}
<script type="module" src="${base}assets/js/site.js?v=${V}"></script>
</body></html>`;
  if (base) html = html.replace(/(src|href)="(assets\/|paper\/)/g, `$1="${base}$2`);
  return html;
}

// ------------------------------------------------------------------ paper page
let refs = [];
function slug(s) { return strip(s).toLowerCase().replace(/[^a-z0-9\s-]/g, "").trim().replace(/\s+/g, "-"); }
function paperPage() {
  let md = fs.readFileSync(path.join(SRC, "EMNS.md"), "utf8");
  // references for Scholar
  const refBlock = md.split("## References")[1].split("\n---")[0];
  refs = refBlock.trim().split(/\n\s*\n/).map((s) => s.trim()).filter(Boolean);
  // protect math from markdown
  const store = [];
  md = md.replace(/\$\$([\s\S]+?)\$\$/g, (_, m) => { store.push(`<div class="eq">${tex(m.trim(), true)}</div>`); return `\n@@M${store.length - 1}@@\n`; })
    .replace(/\$([^$\n]+?)\$/g, (_, m) => { store.push(tex(m, false)); return `@@M${store.length - 1}@@`; });
  let html = marked.parse(md, { gfm: true });
  html = html.replace(/<p>@@M(\d+)@@<\/p>/g, (_, i) => store[+i]).replace(/@@M(\d+)@@/g, (_, i) => store[+i]);
  // links into the repository
  html = html.replace(/href="\.\.\/([^"]+)"/g, (_, p) => `href="${REPO}/${/\.[a-z]+$/i.test(p) ? "blob" : "tree"}/main/${p}"`);
  // figures
  html = html.replace(/<p><img src="\.\.\/figures\/([^"]+)" alt="([^"]*)"><\/p>\s*<p><em>([\s\S]*?)<\/em><\/p>/g, (_, f, alt, cap) => {
    const dims = { "fig1_resistance_audit.png": [1131, 498], "fig2_benchmark.png": [1188, 550], "fig3_ghost_control.png": [1108, 482], "fig4_continual.png": [1265, 473], "fig5_scaling.png": [1103, 498] }[f] || [1100, 500];
    return `<figure class="plate"><img src="../assets/fig/${f}" width="${dims[0]}" height="${dims[1]}" loading="lazy" alt="${esc(strip(cap))}"><figcaption>${cap}</figcaption></figure>`;
  });
  html = html.replace(/<table>/g, '<div class="table-wrap"><table>').replace(/<\/table>/g, "</table></div>");
  // heading ids and TOC
  const toc = [];
  html = html.replace(/<h([23])>([\s\S]*?)<\/h\1>/g, (_, lv, inner) => {
    const id = slug(inner);
    if (lv === "2" || /^\d+\.\d/.test(strip(inner))) toc.push([lv, id, strip(inner)]);
    return `<h${lv} id="${id}">${inner}<a class="h-anchor" href="#${id}" aria-label="Link to this section">#</a></h${lv}>`;
  });
  // "run it" links under sections that have a lab
  const tries = { "5-does-resistance-learn-importance": "lab-resistance", "6-where-the-accuracy-comes-from": "lab-benchmark", "7-giving-resistance-something-real-to-remember": "lab-continual", "8-the-scaling-wall-measured-on-a-cpu": "lab-scaling" };
  for (const [id, lab] of Object.entries(tries)) html = html.replace(new RegExp(`(<h2 id="${id}">[\\s\\S]*?</h2>)`), `$1<p class="try"><span>▸</span><a href="../#${lab}">Run this experiment in your browser</a></p>`);
  // abstract box and references styling
  html = html.replace(/(<h2 id="abstract">[\s\S]*?<\/h2>)\s*(<p>[\s\S]*?<\/p>)/, '$1<div class="abstract">$2</div>');
  html = html.replace(/(<h2 id="references">[\s\S]*?<\/h2>)([\s\S]*?)(<hr>)/, '$1<div class="refs">$2</div>$3');
  // author line: drop the first-version pointer paragraph into the meta bar
  html = html.replace(/<p><strong>Cahit Karahan<\/strong>[\s\S]*?<\/p>\s*<hr>/, "");
  const t = en;
  const title = "Does Mutation Resistance Learn What Matters? Evolvable Modular Neural Systems, Revisited";
  const absText = strip(md.split("## Abstract")[1].split("\n---")[0]).replace(/@@M\d+@@/g, "").replace(/\*\*/g, "").replace(/\s+/g, " ").trim();
  const citeMeta = [
    ["citation_title", title], ["citation_author", "Karahan, Cahit"], ["citation_publication_date", "2026/12/20"], ["citation_online_date", "2026/12/20"],
    ["citation_date", "2026/12/20"], ["citation_language", "en"], ["citation_abstract_html_url", SITE + "paper/"], ["citation_fulltext_html_url", SITE + "paper/"],
    ["citation_public_url", SITE + "paper/"], ["citation_technical_report_number", "EMNS v2.0"],
    ["citation_keywords", "evolution strategies; self-adaptation; gradient-free learning; continual learning; metaplasticity; neuroevolution"],
    ["dc.title", title], ["dc.creator", "Cahit Karahan"], ["dc.date", DATE], ["dc.type", "Text"], ["dc.language", "en"],
    ...refs.map((r) => ["citation_reference", strip(marked.parseInline(r))]),
  ].map(([k, v]) => `<meta name="${k}" content="${esc(v)}">`).join("\n");
  const desc = absText.slice(0, 157).replace(/\s\S*$/, "") + "…";
  const page = `${head({ t, title: "Does Mutation Resistance Learn What Matters? (EMNS v2 paper) | Cahit Karahan", description: desc, canonical: SITE + "paper/", base: "../", alt: false, type: "article",
    extra: citeMeta + `\n<meta property="article:author" content="${PORTFOLIO}">\n<meta property="article:published_time" content="${DATE}">\n` + jsonld(t) })}
<body>
${header(t, "../", "paper")}
<main id="main" class="wrap">
<div class="paper-grid">
<aside class="toc"><details open><summary class="toc-title">Contents</summary><nav aria-label="Contents"><ol>${toc.map(([lv, id, s]) => `<li class="l${lv}"><a href="#${id}">${esc(s)}</a></li>`).join("")}</ol></nav></details></aside>
<article class="paper" id="article">
${html.replace(/^([\s\S]*?<\/h3>)/, `$1<div class="paper-meta"><span><a href="${PORTFOLIO}" rel="author">Cahit Karahan</a></span><span>Version 2.0 · <time datetime="${DATE}">20 December 2026</time></span><a href="${REPO}/blob/main/paper/EMNS.md">Markdown source</a><a href="../#cite">Cite</a><a href="../#lab-resistance">Interactive lab</a><a href="${REPO}/blob/main/archive/README_v1.md">Version 1 (2025)</a></div>`)}
</article>
</div>
</main>
${footer(t, "../")}
<script type="module" src="../assets/js/site.js?v=${V}"></script>
</body></html>`;
  return page;
}

// ------------------------------------------------------------------ misc pages
function notFound() {
  const t = en;
  return `${head({ t, title: "Page not found | EMNS", description: en.description, canonical: SITE, base: "/EMNS/", alt: false }).replace("<head>", '<head>\n<meta name="robots" content="noindex">')}
<body>${header(t, "/EMNS/", "")}
<main id="main" class="wrap nf"><div class="big">404</div><h1>${t.notFound.title}</h1><p>${t.notFound.p}</p><p><a class="btn solid" href="/EMNS/">${t.notFound.home}</a> <a class="btn" href="/EMNS/tr/">Türkçe</a></p></main>
<script type="module" src="/EMNS/assets/js/site.js?v=${V}"></script></body></html>`;
}
function sitemap() {
  const u = (loc, alt, pri) => `  <url><loc>${loc}</loc><lastmod>${UPDATED}</lastmod><priority>${pri}</priority>${alt ? `
    <xhtml:link rel="alternate" hreflang="en" href="${SITE}"/>
    <xhtml:link rel="alternate" hreflang="tr" href="${SITE}tr/"/>
    <xhtml:link rel="alternate" hreflang="x-default" href="${SITE}"/>` : ""}</url>`;
  return `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" xmlns:xhtml="http://www.w3.org/1999/xhtml">
${u(SITE, true, "1.0")}
${u(SITE + "tr/", true, "0.8")}
${u(SITE + "paper/", false, "0.9")}
</urlset>
`;
}

// ------------------------------------------------------------------ cache busting
// Every module import gets ?v=<hash of all JS and CSS>, so a new deploy never
// mixes old and new modules from the browser cache.
import { createHash } from "node:crypto";
function versionAssets() {
  const jsDir = path.join(ROOT, "assets/js");
  const files = fs.readdirSync(jsDir).filter((f) => f.endsWith(".js")).sort();
  const clean = (s) => s.replace(/(\.js)\?v=[0-9a-f]+/g, "$1");
  const h = createHash("sha1");
  for (const f of files) h.update(clean(fs.readFileSync(path.join(jsDir, f), "utf8")));
  h.update(fs.readFileSync(path.join(ROOT, "assets/css/site.css")));
  const v = h.digest("hex").slice(0, 10);
  for (const f of files) {
    const p = path.join(jsDir, f);
    const s = clean(fs.readFileSync(p, "utf8")).replace(/(["'])(\.\/[a-z-]+\.js)\1/g, `$1$2?v=${v}$1`);
    fs.writeFileSync(p, s);
  }
  return v;
}

// ------------------------------------------------------------------ go
assets();
const V = versionAssets();
const paper = paperPage();
write("paper/index.html", paper);
write("index.html", indexPage(en));
write("tr/index.html", indexPage(tr));
write("404.html", notFound());
write("sitemap.xml", sitemap());
write("robots.txt", `User-agent: *\nAllow: /\n\nSitemap: ${SITE}sitemap.xml\n`);
write(".nojekyll", "");
write("favicon.svg", favicon);
console.log("built", UPDATED, "refs", refs.length);
