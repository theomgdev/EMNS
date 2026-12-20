// Page wiring. Heavy parts (the live field, the labs) load only when needed.
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));

// theme
const themeBtn = $("[data-theme-toggle]");
if (themeBtn) themeBtn.addEventListener("click", () => {
  const root = document.documentElement;
  const dark = root.dataset.theme === 'dark';
  root.dataset.theme = dark ? "light" : "dark";
  document.querySelector('meta[name=theme-color]').content = dark ? '#f8f7f2' : '#151513';
  try { localStorage.setItem("emns-theme", root.dataset.theme); } catch (e) { /* private mode */ }
  document.dispatchEvent(new CustomEvent("themechange"));
});

// copy buttons
$$("[data-copy]").forEach((b) => b.addEventListener("click", async () => {
  const code = b.parentElement.querySelector("code").innerText;
  try { await navigator.clipboard.writeText(code); b.textContent = b.dataset.done; setTimeout(() => { b.textContent = b.dataset.label; }, 1600); } catch (e) { /* ignore */ }
}));

// claims filter
const filters = $$("[data-filter]");
filters.forEach((b) => b.addEventListener("click", () => {
  filters.forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
  $$(".claims tbody tr").forEach((tr) => { tr.hidden = b.dataset.filter !== "all" && tr.dataset.group !== b.dataset.filter; });
}));

// paper table of contents: highlight the section in view
const contents = $(".toc details");
if (contents && matchMedia("(max-width: 1099px)").matches) contents.open = false;
const tocLinks = $$(".toc a");
if (tocLinks.length && "IntersectionObserver" in window) {
  const map = new Map(tocLinks.map((a) => [decodeURIComponent(a.hash.slice(1)), a]));
  const io = new IntersectionObserver((ents) => {
    ents.forEach((e) => { if (e.isIntersecting) { tocLinks.forEach((a) => a.classList.remove("active")); const a = map.get(e.target.id); if (a) a.classList.add("active"); } });
  }, { rootMargin: "-15% 0px -75% 0px" });
  map.forEach((_, id) => { const h = document.getElementById(id); if (h) io.observe(h); });
}

// load a module when its element comes near the viewport
function whenNear(el, load) {
  if (!el) return;
  if (!("IntersectionObserver" in window)) { load(); return; }
  const io = new IntersectionObserver((ents) => { if (ents.some((e) => e.isIntersecting)) { io.disconnect(); load(); } }, { rootMargin: "400px 0px" });
  io.observe(el);
}
const i18nEl = $("#i18n");
const T = i18nEl ? JSON.parse(i18nEl.textContent) : null;
const canWork = typeof Worker !== "undefined";

whenNear($("#neuron-play"), () => import("./neuron.js?v=454997c82e").then((m) => m.init($("#neuron-play"))));
if (T) {
  whenNear($("#hero-field"), () => import("./hero.js?v=454997c82e").then((m) => m.init($("#hero-field"), T, canWork)));
  const labs = $$("[data-lab]");
  whenNear($("#results"), () => import("./labs.js?v=454997c82e").then((m) => m.paperCharts(T)));
  const loadLab = (el) => import("./labs.js?v=454997c82e").then((m) => m.init(el, T, canWork));
  labs.forEach((el) => {
    whenNear(el, () => loadLab(el));
    // a click that lands before the lab has loaded still starts it
    el.addEventListener("click", (e) => {
      const run = e.target.closest("[data-run]");
      if (run && !el.dataset.ready) { e.preventDefault(); loadLab(el).then(() => run.click()); }
    });
  });
  const calc = $("#calc-d");
  if (calc) {
    const out = $("#calc-out"), loc = T.lang === "tr" ? "tr-TR" : "en-US";
    const upd = () => {
      const d = Math.max(1, Math.round(+calc.value || 1)), e = 15.3 * d;
      const f = (v) => v >= 1e6 ? (v / 1e6).toLocaleString(loc, { maximumFractionDigits: 1 }) + (T.lang === "tr" ? " milyon" : " million") : Math.round(v).toLocaleString(loc);
      out.innerHTML = T.lab4.calcOut.replace("{0}", d.toLocaleString(loc)).replace("{1}", f(e));
    };
    calc.addEventListener("input", upd); upd();
  }
}
