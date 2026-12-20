# EMNS website (`web` branch)

This branch holds only the website for **EMNS: Does Mutation Resistance Learn What Matters?**
It is served by GitHub Pages at **https://theomgdev.github.io/EMNS/**.

The paper, the library and the experiments live on [`main`](https://github.com/theomgdev/EMNS/tree/main).

## What's here

```
index.html, tr/, paper/, 404.html   generated pages (English, Turkish, full paper)
assets/js/emns-core.js              line-by-line JS port of emns/core.py, importance.py, baselines.py
assets/js/worker.js                 the four in-browser labs, one Web Worker per run
assets/js/{site,hero,labs,charts,pool,neuron}.js   page wiring and small SVG charts
assets/css/site.css                 all styling (light and dark)
assets/data/                        the paper's raw results (from results/ on main)
_build/                             build script, page copy (content/en.mjs, content/tr.mjs), sources
```

No framework, no bundler, no analytics, no third-party requests.

## Build

```bash
cd _build
npm install
npm run build      # writes the pages, sitemap, social card and icons into the branch root
npm run check      # checks that the JS port reproduces the paper's statistics (takes ~2 minutes)
```

To refresh the paper page after editing `paper/EMNS.md` on `main`:

```bash
git show main:paper/EMNS.md > _build/src/EMNS.md && (cd _build && npm run build)
```

MIT licensed, like the rest of the repository.
