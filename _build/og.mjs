import { mark, loops, favicon } from "./art.mjs";
// Renders the social card and PNG icons with resvg (no browser needed).
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Resvg } from "@resvg/resvg-js";
import wawoff from "wawoff2";
const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, "..");
const tmp = path.join(HERE, ".fonts"); fs.mkdirSync(tmp, { recursive: true });
const conv = async (src, out) => { const p = path.join(tmp, out); if (!fs.existsSync(p)) fs.writeFileSync(p, await wawoff.decompress(fs.readFileSync(src))); return p; };
const sans = await conv(path.join(ROOT, "assets/fonts/monasans-normal-latin.woff2"), "mona.ttf");
const mono = await conv(path.join(ROOT, "assets/fonts/jetbrainsmono-latin.woff2"), "jet.ttf");
const render = (svg, w, out) => {
  const r = new Resvg(svg, { fitTo: { mode: "width", value: w }, font: { fontFiles: [sans, mono], loadSystemFonts: false, defaultFontFamily: "Mona Sans ExtraLight" } });
  fs.mkdirSync(path.dirname(path.join(ROOT, out)), { recursive: true });
  fs.writeFileSync(path.join(ROOT, out), r.render().asPng());
};
const og = `<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="1200" height="630" viewBox="0 0 1200 630">
<rect width="1200" height="630" fill="#f8f7f2"/>
<g transform="translate(58 56)">${mark.replace("currentColor", "#191916")}</g>
<g font-family="Mona Sans ExtraLight" font-weight="800" fill="#191916" stroke-linejoin="round">
<text x="154" y="87" font-size="26" stroke="#191916" stroke-width="1.1">Cahit Karahan</text>
<text x="60" y="192" font-family="JetBrains Mono" font-size="18" fill="#ad370b" letter-spacing="2">EMNS  /  GHOST CONTROL</text>
<text font-size="86" stroke="#191916" stroke-width="4.5" letter-spacing="0.6">
<tspan x="55" y="290">My network</tspan><tspan x="55" y="381">protected</tspan><tspan x="55" y="472">ghosts<tspan stroke="#ff4a12" fill="#ff4a12">.</tspan></tspan></text>
<g transform="translate(596 138)">
${loops("#191916", "#ff4a12")}
<g text-anchor="middle" stroke-width="1.2" font-size="28">
<text x="143" y="155" stroke="#191916">0.150</text>
<text x="401" y="155" stroke="#ad370b" fill="#ad370b">0.150</text>
<text x="143" y="328" font-size="20" stroke="#191916" stroke-width="0.5">Top 10% by importance</text>
<text x="401" y="328" font-size="20" stroke="#ad370b" stroke-width="0.5" fill="#ad370b">100 unused parameters</text>
</g></g>
<path d="M60 528 H1140" stroke="#bbbab1"/>
<g font-size="23" stroke="#191916" stroke-width="0.5">
<text x="60" y="580">theomgdev.github.io/EMNS</text>
<text x="1140" y="580" text-anchor="end">Mean mutation resistance after 10,000 steps</text>
</g></g></svg>`;
render(og, 1200, "assets/img/og.png");
render(favicon, 32, "assets/img/favicon-32.png");
render(favicon.replace('rx="14"', 'rx="0"'), 180, "assets/img/apple-touch-icon.png");
console.log("og done");
