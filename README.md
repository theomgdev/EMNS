# EMNS: Evolvable Modular Neural Systems, revisited

**Does mutation resistance learn what matters?** This repository is the second version of EMNS, a gradient-free network in which every parameter mutates at every step and carries a *resistance* that shrinks its own mutations. Version 1 (June 2025) claimed that resistance co-evolves to protect the important parameters. Version 2 tests that claim with exact reproduction, control groups, ablations and a bit of theory, and keeps the part of the idea that survives.

🌐 **Website, with every experiment runnable in your browser:** [theomgdev.github.io/EMNS](https://theomgdev.github.io/EMNS/)

📄 **Read the paper:** [`paper/EMNS.md`](paper/EMNS.md) · 🇹🇷 [Türkçe özet](README_TR.md) · 🗄️ [Version 1, archived](archive/README_v1.md) · 💬 [Discussions](https://github.com/theomgdev/EMNS/discussions)

![Resistance audit](figures/fig1_resistance_audit.png)

## The short version

| Question | Answer | Where |
|---|---|---|
| Are the original numbers real? | Yes, reproduced to the last digit (epoch 6986, MSE 0.004533), but the "test set" was 3 hand-picked inputs | §4 |
| Does resistance learn which parameters matter? | **No.** Final vs initial resistance: r = 0.9996. In the released code resistance is changed after it is used, so selection never sees it (Proposition 1). Ghost parameters that never touch the output end with the same resistance as the most important ones, under all four variants tested | §5 |
| How accurate is EMNS, measured properly? | 0.022 ± 0.025 test MSE (2 of 10 runs stall at a constant output). Removing the evolvable bases helps in 9/10 seeds (0.0060). A plain (1+1)-ES on a plain tanh net does best: 0.0038, level with Adam | §6 |
| Can resistance protect old knowledge? | Only if something measures importance for it. Curvature-based resistance cuts forgetting (7/8 seeds, p = 0.04); shuffled resistance does nothing; an EWC-style anchor makes it worse | §7 |
| Would a GPU make it scale? | It would make each evaluation cheap, but a mutation-only learner needs **15.3·d** evaluations on a well-conditioned problem (slope 0.98, d = 10 to 10,000) against a constant number of gradient steps | §8 |

The idea that survives: **resistance is a good place to store importance and a poor way to discover it.**

## Quick start

```bash
git clone https://github.com/theomgdev/EMNS && cd EMNS
pip install -r requirements.txt
python -m pytest -q                       # includes a bit-exact check against the original code
```

```python
import numpy as np
from emns import EMNS, make_demo_data

X, y = make_demo_data(n_samples=200, n_features=3, noise=0.1)
net = EMNS([3, 8, 5, 1], mutation_rate=0.01, rng=np.random.RandomState(0))
history = net.train(X, y, epochs=10_000, patience=10**9)   # the full budget works better than early stopping
print(net.mse(X, y), net.n_params)
```

`EMNS.train` reproduces the original learner step for step by default. Switches for the experiments: `resistance_step` (0.02 released, 1.0 = original Eq. 2), `order="pre"` (classic self-adaptation), `freeze_resistance`, `n_ghost`, `record=True` (keeps every proposal for the zeroth-order curvature estimate in `emns/importance.py`), and a quadratic `anchor`.

## Reproduce everything

```bash
bash reproduce.sh        # about 40 minutes on 4 CPU cores, no GPU needed
```

| Script | What it answers | Output |
|---|---|---|
| `experiments/e1_benchmark.py` | Honest benchmark and ablations | `results/e1_benchmark.json` |
| `experiments/e2_resistance.py` | Resistance audit, ghost control | `results/e2_resistance.json` |
| `experiments/e4_continual.py` | Forgetting with and without measured importance | `results/e4_continual.json` |
| `experiments/e4b_anchor_diagnostic.py` | Why the quadratic anchor fails | `results/e4b_anchor_diagnostic.json` |
| `experiments/e5_scaling.py`, `e5b_quadratic_probe.py` | Cost versus dimension | `results/e5_*.json` |
| `experiments/make_figures.py` | All figures | `figures/` |

## Repository layout

```
emns/            the library: faithful vectorised EMNS, baselines, importance estimators
experiments/     one script per question, all CPU-only
results/         raw JSON behind every number in the paper
figures/         figures used in the paper
paper/EMNS.md    the paper (version 2)
tests/           equivalence with the original code, estimator and baseline checks
archive/         version 1: original README/paper, code, images, notes
```

## Questions, ideas and reproductions

Ask anything, share an idea, or post your numbers in [Discussions](https://github.com/theomgdev/EMNS/discussions). Turkish is welcome too. Bug reports and corrections to the paper go to [issues](https://github.com/theomgdev/EMNS/issues); see [CONTRIBUTING.md](CONTRIBUTING.md) for what helps most.

## Citing

If this is useful to you, please cite it with the metadata in [`CITATION.cff`](CITATION.cff) (GitHub shows a "Cite this repository" button).

## License

MIT, see [`LICENSE`](LICENSE).
