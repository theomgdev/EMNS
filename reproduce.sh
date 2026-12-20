#!/usr/bin/env bash
# Re-runs every experiment and figure in the paper. CPU only, about 40 minutes on 4 cores.
set -euo pipefail
cd "$(dirname "$0")/experiments"
python e1_benchmark.py
python e2_resistance.py
python e4_continual.py
python e4b_anchor_diagnostic.py
python e5_scaling.py
python e5b_quadratic_probe.py
python make_figures.py
echo "Done: results/ and figures/ are up to date."
