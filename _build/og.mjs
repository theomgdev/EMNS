// Renders the social card and PNG icons with resvg (no browser needed).
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Resvg } from "@resvg/resvg-js";
import wawoff from "wawoff2";
const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, "..");
const NM = path.join(HERE, "node_modules");
const tmp = path.join(HERE, ".fonts"); fs.mkdirSync(tmp, { recursive: true });
const conv = async (src, out) => { const p = path.join(tmp, out); if (!fs.existsSync(p)) fs.writeFileSync(p, await wawoff.decompress(fs.readFileSync(src))); return p; };
const serif = await conv(path.join(NM, "@fontsource-variable/source-serif-4/files/source-serif-4-latin-opsz-normal.woff2"), "serif.ttf");
const mono = await conv(path.join(NM, "@fontsource/ibm-plex-mono/files/ibm-plex-mono-latin-400-normal.woff2"), "mono.ttf");
const mono6 = await conv(path.join(NM, "@fontsource/ibm-plex-mono/files/ibm-plex-mono-latin-600-normal.woff2"), "mono6.ttf");
const render = (svg, w, out) => {
  const r = new Resvg(svg, { fitTo: { mode: "width", value: w }, font: { fontFiles: [serif, mono, mono6], loadSystemFonts: false, defaultFontFamily: "Source Serif 4" } });
  fs.mkdirSync(path.dirname(path.join(ROOT, out)), { recursive: true });
  fs.writeFileSync(path.join(ROOT, out), r.render().asPng());
};
// deterministic pseudo-random field of rings
let s = 7; const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647);
let rings = "";
const cols = 13, rows = 15, x0 = 790, y0 = 92, p = 27;
for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) {
  const ghost = j >= 12, r = 0.05 + 0.3 * rnd(), imp = rnd();
  const x = x0 + i * p, y = y0 + j * p + (ghost ? 14 : 0);
  const lw = 0.8 + r * 14;
  rings += ghost
    ? `<circle cx="${x}" cy="${y}" r="${(9.6 - lw / 2).toFixed(1)}" fill="none" stroke="#8b8679" stroke-width="${lw.toFixed(1)}" stroke-dasharray="2.4 2.4"/>`
    : `<circle cx="${x}" cy="${y}" r="${(9.6 - lw / 2).toFixed(1)}" fill="#1d1b17" fill-opacity="${(0.06 + 0.8 * imp ** 1.8).toFixed(2)}" stroke="#1d1b17" stroke-width="${lw.toFixed(1)}"/>`;
}
const og = `<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="630" viewBox="0 0 1200 630">
<rect width="1200" height="630" fill="#f4f1e9"/>
<rect x="0" y="0" width="1200" height="10" fill="#b23c12"/>
<text x="72" y="112" font-family="IBM Plex Mono" font-size="22" letter-spacing="3" fill="#8f2f0c">EMNS · VERSION 2.0 · PAPER + LIVE LAB</text>
<text font-family="Source Serif 4" font-size="74" fill="#1d1b17" letter-spacing="-1.5">
<tspan x="68" y="222">Does mutation</tspan><tspan x="68" y="304">resistance learn</tspan><tspan x="68" y="386">what matters<tspan fill="#b23c12">?</tspan></tspan></text>
<text font-family="Source Serif 4" font-size="31" fill="#48443c"><tspan x="72" y="462">Controlled tests say no. Resistance can store</tspan><tspan x="72" y="502">importance, but it can’t discover it.</tspan></text>
<text x="72" y="572" font-family="IBM Plex Mono" font-size="21" fill="#757064">Cahit Karahan · theomgdev.github.io/EMNS</text>
${rings}
<text x="790" y="556" font-family="IBM Plex Mono" font-size="15" fill="#757064">ring = resistance · dashed = ghost</text>
</svg>`;
render(og, 1200, "assets/img/og.png");
const icon = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" rx="6" fill="#1d1b17"/><circle cx="16" cy="16" r="9.5" fill="none" stroke="#f4f1e9" stroke-width="4.2"/><circle cx="16" cy="16" r="3" fill="#ef7a45"/></svg>`;
render(icon, 32, "assets/img/favicon-32.png");
render(icon.replace('rx="6"', 'rx="0"'), 180, "assets/img/apple-touch-icon.png");
console.log("og done");
