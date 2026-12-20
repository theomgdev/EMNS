# Does Mutation Resistance Learn What Matters?

### Evolvable Modular Neural Systems, revisited with experiments, controls and a theory of why the first version worked less than it seemed

**Cahit Karahan**
Version 2.0, December 2026 (version 1 was June 2025, kept in [`archive/README_v1.md`](../archive/README_v1.md))

---

## Abstract

In June 2025 I published Evolvable Modular Neural Systems (EMNS), a gradient-free network in which every parameter is mutated at every step and carries its own *resistance*, a number between 0 and 1 that shrinks its mutations. The promise was that resistance would co-evolve, settle high on the parameters that matter and low on the rest, and so give stability, modularity and protection against forgetting for free. This paper puts that promise under controlled tests. I rewrote the learner so that it reproduces the original code bit for bit (same seed, same 6,986 epochs, same reported numbers) but runs about a hundred times faster, and then asked four questions. **Does resistance learn importance?** No. In the released code the final resistances correlate with their hand-set initial values at r = 0.9996, and the small changes that do happen match a random walk that selection cannot see. I show why: the resistance of a step is changed *after* it was used, so selection is blind to it (Proposition 1). Even with the order fixed and the step enlarged, "ghost" parameters that never touch the output end with the same resistance as the most important real ones. **How good is the learner?** On its own demo task, scored on 5,000 fresh inputs instead of 3 hand-picked ones, the released configuration reaches a test MSE of 0.022 ± 0.025, worse than ordinary least squares on average because 2 of 10 runs stop early at a constant output. Removing the evolvable activation and aggregation bases makes it better, not worse (0.0060), and a textbook (1+1) evolution strategy on a plain tanh network does best of all gradient-free methods (0.0038, on par with Adam at 0.0040). **Can resistance protect old knowledge if we give it a real importance signal?** Partly. Setting resistance from curvature after task A cuts forgetting in a split regression task (paired win in 7 of 8 seeds for a zeroth-order estimate, p = 0.04), while the EWC-style quadratic anchor that should have worked better makes forgetting worse, because 44% of the diagonal curvatures at the point the learner stops are negative and the quadratic model misjudges the real loss rise by about 7×. **What would a GPU buy?** Less than hoped. On a well-conditioned quadratic the evaluations a mutation-only learner needs grow as 15.3·d (log-log slope 0.98, d from 10 to 10,000), against a constant 9 gradient steps. The vision of EMNS survives in a narrower and, I think, more useful form: resistance is a good container for *metaplasticity*, but evolution alone does not fill it. Something has to measure importance and pour it in.

---

## 1. Why look again

The first version of this paper was written in one burst of excitement, and it shows. It had a lovely idea at its heart: stop optimising and let everything mutate, all the time, but let each parameter grow a shell. Parameters that matter would harden, parameters that don't would stay soft, and a network would sort itself out with no gradient, no backpropagation and no one telling each weight what it did right.

It also had a table that scored EMNS 8.6 out of 10 against 3.4 for Transformers, a "test MSE of 0.004533" and a row of green check marks. None of those numbers came from a controlled experiment. The table came from nowhere, the test MSE came from three inputs, and the check marks came from hope.

I still like the idea. That is exactly why it deserved better than hope. So this version does what the first one skipped: it reproduces the original results exactly, measures them properly, builds control groups, writes down the mathematics of what the learner really does, and then asks what part of the dream can be rescued. Where the original was wrong I say so plainly, because a claim that can't survive its own author's tests was never going to survive anyone else's.

**What this paper contributes.**

1. A faithful, vectorised re-implementation of EMNS that retraces the original object-per-number code exactly (unit-tested), and reproduces every number in the original proof of concept to the last printed digit (§4).
2. A short proof that, in the released learner, resistance is invisible to selection, so its changes form a selection-blind random walk, plus the measurement that confirms it (§5.1).
3. A ghost-parameter control that tests "resistance learns importance" directly, under the released code, the paper's own equation and the classic self-adaptive order. All four fail (§5.2).
4. An honest benchmark with ablations showing where EMNS's accuracy comes from and where it is lost (§6).
5. A repair: resistance fed by a measured importance signal, tested against shuffled-importance and EWC-style controls, including a diagnosis of why the quadratic anchor fails for this learner (§7).
6. A CPU-sized answer to the scaling question: the 15.3·d law, and what it means for a GPU version (§8).

Every number in this paper is produced by a script in [`experiments/`](../experiments) and stored in [`results/`](../results). Running `bash reproduce.sh` on a laptop CPU takes about 40 minutes.

---

## 2. EMNS in one page

Before testing a system it helps to describe it exactly as the code runs it, which is not exactly as the first paper described it.

### 2.1 The network

Each neuron $j$ with inputs $x_1,\dots,x_n$ first passes every input through a synapse with weight, bias and gain,

$$s_k = \operatorname{clip}_{[-10,10]}\big(g_k w_k x_k + b_k\big),$$

then aggregates the synapse outputs with five evolvable coefficients,

$$a = \operatorname{clip}_{[-5,5]}\Big(\alpha_1 \textstyle\sum_k s_k + \alpha_2 \sum_k s_k^2 + \alpha_3 \sum_k \sqrt{|s_k|} + \alpha_4 \sum_k \sin s_k + \alpha_5 \sum_k e^{-s_k^2}\Big),$$

and finally applies an activation that is itself a learned mix of five bases,

$$y = \operatorname{clip}_{[-5,5]}\big(\beta_1 \tanh a + \beta_2\,\sigma(a) + \beta_3 \operatorname{ReLU}(a) + \beta_4\, a\,\sigma(a) + \beta_5\, a\big).$$

The coefficients start at $\alpha = \beta = (1,0,0,0,0)$, so every neuron begins as a plain tanh unit. A neuron with $n$ inputs has $10 + 3n$ parameters; the demo network $[3, 8, 5, 1]$ has 347.

### 2.2 The learner

Every parameter $\theta_i$ has a resistance $r_i \in [0, 0.95]$. One training step, as the code runs it:

1. Adapt a global rate $\mu$ from the last performance change (×0.98 if better by more than 0.001, ×1.01 if worse by more than 0.001, ×0.999 otherwise; clipped to $[0.001, 0.1]$).
2. Mutate every value: $\theta_i \leftarrow \operatorname{clip}\big(\theta_i + \mu (1 - r_i)\, z_i\big)$, with $z_i \sim \mathcal N(0,1)$.
3. **Then** mutate every resistance: $r_i \leftarrow \operatorname{clip}_{[0,0.95]}\big(r_i + 0.02\,\mu (1 - r_i)\,\zeta_i\big)$, with $\zeta_i \sim \mathcal N(0,1)$.
4. Evaluate the training MSE. If it improved, keep everything. If not, revert values *and* resistances with probability 0.7, otherwise keep the worse state.
5. Stop when 50 to 100 worse states have been kept since the last best (the "patience"), and return the best state.

Two details matter a great deal later. The factor 0.02 in step 3 is not in the original paper's Eq. (2), which wrote the resistance update with the same step size as the values. And step 3 comes *after* step 2, so the resistance a parameter is mutated with is always the old one.

### 2.3 What EMNS is, in the language of the field

Strip away the names and the learner is a **(1+1) evolution strategy** (Rechenberg, 1973; Schwefel, 1981; Beyer & Schwefel, 2002) with:

* individual step sizes $\sigma_i = \mu(1-r_i)$, one per parameter;
* a global step-size rule in the spirit of Rechenberg's 1/5 success rule, keyed to improvement size instead of success frequency;
* a non-elitist acceptance (30% of worse moves survive), which is closer to a fixed-temperature Metropolis walk than to a strict (1+1)-ES;
* a self-adaptation scheme for the $\sigma_i$, in which the strategy parameters ride along with the object parameters and are expected to be shaped by selection.

That last point is the heart of EMNS, and self-adaptation is old, well studied territory (Schwefel, 1981; Hansen & Ostermeier, 2001; Meyer-Nieberg & Beyer, 2007). Seeing EMNS this way is not a demotion. It tells us which questions have known answers, and which ones are genuinely open.

---

## 3. Where EMNS sits

**Evolution strategies and neuroevolution.** Gradient-free training of networks has a long history, from NEAT, which evolves topology and weights together (Stanley & Miikkulainen, 2002), to large-scale ES for reinforcement learning (Salimans et al., 2017) and simple genetic algorithms with millions of weights (Such et al., 2017). The theory of the (1+1)-ES on the sphere gives a best normalised progress of about 0.202 per generation, so the number of evaluations to a fixed accuracy grows linearly with dimension (Rechenberg, 1973; Beyer, 2001). CMA-ES learns a full covariance and removes most of the conditioning cost, at $O(d^2)$ memory (Hansen & Ostermeier, 2001).

**Self-adaptation.** Letting step sizes evolve with the solution is the classic way to tune them without a schedule. It works because the strategy parameter is mutated first and then used, so a good step size is rewarded through the offspring it produces. With many individual step sizes the selection pressure on each one is weak, which is why learning rates for them are scaled like $1/\sqrt{2\sqrt d}$ and why individual step sizes adapt slowly (Beyer & Schwefel, 2002; Meyer-Nieberg & Beyer, 2007).

**Metaplasticity and consolidation.** Resistance is, biologically, an idea about the *plasticity of plasticity* (Abraham & Bear, 1996): a synapse's history changes how easily it changes next. Cascade and multi-timescale models show how such variables can make memories last (Benna & Fusi, 2016), and metaplastic binarized networks show that a hidden "consolidation" variable can reduce forgetting in practice (Laborieux et al., 2021).

**Importance-weighted protection.** In deep learning the same intuition became elastic weight consolidation, which anchors each weight with a strength given by the diagonal Fisher information (Kirkpatrick et al., 2017), synaptic intelligence, which accumulates each weight's contribution to the loss along the trajectory (Zenke et al., 2017), and memory aware synapses, which use output sensitivity (Aljundi et al., 2018). All three need a *measured* importance. For squared error near a good fit the Fisher and the Gauss-Newton curvature coincide (Martens, 2020), and the cheap "empirical" Fisher can be a poor stand-in (Kunstner et al., 2019). Catastrophic forgetting itself goes back to McCloskey and Cohen (1989); see French (1999) for a review.

**Sensitivity-scaled mutation.** Closest to EMNS in spirit are *safe mutations* (Lehman et al., 2018), which scale each weight's mutation by how much it moves the network's outputs. Their key move is the one EMNS skipped: importance is measured, not hoped for.

**Gradient-free curvature.** With Gaussian perturbations, Stein-type identities turn function differences into gradient and Hessian estimates (Nesterov & Spokoiny, 2017; Balasubramanian & Ghadimi, 2022), and simultaneous perturbation methods do the same with Bernoulli directions (Spall, 2000). Section 7 asks whether the losses an EMNS run computes anyway can be recycled this way.

**Learnable activations.** Mixing basis functions inside a unit, as EMNS does, is related to rational activations (Molina et al., 2020) and to Kolmogorov-Arnold networks (Liu et al., 2024), both of which are trained by gradients.

---

## 4. Reproducing the original claims

### 4.1 Bit-exact reproduction

The new implementation ([`emns/core.py`](../emns/core.py)) keeps the original parameter order and the original order of random draws, so with the same seed both versions must walk the same path. The unit test [`tests/test_equivalence.py`](../tests/test_equivalence.py) checks this for 300 steps on a small network (values agree to $10^{-9}$, resistances to $10^{-12}$). On the demo from the original README:

| Quantity | Original README | This implementation |
|---|---|---|
| Early stop at epoch | 6986 | 6986 |
| Best training performance | -0.017052 | -0.0170517 |
| Final mutation rate | 0.001000 | 0.001 |
| Resistance mean / std | 0.1520 / 0.0702 | 0.15198 / 0.07022 |
| "Test MSE" | 0.004533 | 0.0045331 |
| Run time | not reported | 4.3 s |

So the original numbers were real. What they meant is a different story.

### 4.2 What the numbers meant

**The test set had three points.** The "test MSE 0.004533" is the mean squared error on three inputs typed into the demo script. On 5,000 fresh inputs and noise-free targets the same trained network has an MSE of 0.0115, and the target function has a variance of 0.0696.

**The resistance "hierarchy" is the initialisation.** The original paper read the final resistances (linear aggregation 0.3020, quadratic 0.1013, sine 0.0508, Gaussian 0.0475) as a learned hierarchy. The code initialises them at 0.30, 0.10, 0.05 and 0.05. Across all 347 parameters, final and initial resistance correlate at r = 0.9996, and the largest change of any resistance is 0.0065 (Figure 1a).

![Figure 1](../figures/fig1_resistance_audit.png)

*Figure 1. (a) Final versus initial resistance in the original demo run: every parameter sits on the diagonal, grouped by the six hand-set starting values. (b) The changes that do occur, divided by the spread a selection-blind random walk would produce (§5.1), follow the standard normal curve.*

**The continual-learning demo could not measure forgetting.** Task 1 asked for $0.5\tanh(\sin x_1)$ and task 2 for $0.5\tanh(\cos x_2)$, on the same inputs. No function does both, and the best possible compromise, the average of the two targets, has a summed MSE of 0.0826. The README reported a task 1 "retention" MSE of 0.0555 and a task 2 MSE of 0.1179. Predicting zero everywhere gives 0.0826 and 0.0828. So after training on task 2, the network was *worse at task 2 than a constant*: it had mostly failed to learn the new task, and that is why it kept some of the old one. Section 7 repeats the experiment on a task where remembering is possible.

**The comparison table had no data behind it.** Table 1 of version 1 (scores from 1.5 to 9.0 across modularity, biological plausibility and so on) was never measured. I withdraw it.

---

## 5. Does resistance learn importance?

This is the central claim, so it gets a theory and a control group.

### 5.1 Why resistance is invisible to selection in the released code

**Proposition 1 (selection blindness).** In the released learner, let $\zeta_i^{(t)}$ be the resistance noise drawn at step $t$ and $K_t$ the event that step $t$ is kept. Then $\zeta_i^{(t)}$ and $K_t$ are independent given the past, and before clipping

$$\mathbb E\big[r_i^{(T)} - r_i^{(0)}\big] = 0, \qquad \operatorname{Var}\big[r_i^{(T)} - r_i^{(0)}\big] \approx (0.02)^2\,(1 - r_i)^2 \sum_{t \le T} \mu_t^2\, \mathbb 1[K_t].$$

*Proof sketch.* The candidate network at step $t$ is $\theta + \mu_t(1-r^{(t)}) \odot z$, built from the old resistance $r^{(t)}$. Whether it is kept depends on its loss and on an independent coin, neither of which involves $\zeta^{(t)}$. The kept resistance increments are therefore a random subsample of i.i.d. zero-mean Gaussians, chosen without looking at them. Summing them gives a martingale with the stated variance; the slow change of $(1-r_i)$ adds only a second-order drift. $\square$

In words, a resistance that went up and a resistance that went down have exactly the same chance of surviving, because neither has been used yet. Selection cannot favour a good resistance it never saw. The data agree. Across 10 seeds, the observed changes have a mean of $-0.03 \pm 0.05$ and a spread of $0.91 \pm 0.17$ in units of the predicted standard deviation (1 and 0 would be a perfect match; Figure 1b), and their rank correlation with the parameters' true importance, measured as the finite-difference diagonal curvature of the training loss, is $0.01 \pm 0.07$.

### 5.2 A control group: ghost parameters

Proposition 1 only covers the released order. The classic self-adaptive order changes the resistance first and then uses it, so selection does see it. Maybe EMNS just needed that, and a bigger resistance step (the paper's own Eq. 2 uses step 1 instead of 0.02).

To test "resistance learns importance" directly I added 100 *ghost parameters* to the network. Ghosts are mutated, selected and reverted exactly like real parameters, but the forward pass never reads them. Whatever happens to a ghost's resistance cannot be about importance, so ghosts are the control group. I also set every resistance, real or ghost, to 0.15 at the start, so that any structure would have to emerge. Then I ran 10,000 steps per run, 8 seeds, for all four combinations of order and step size.

| Order | Resistance step | Mean $r$: top 10% curvature | Mean $r$: all real | Mean $r$: ghosts | Spearman($r$, curvature) |
|---|---|---|---|---|---|
| released ("post") | 0.02 | 0.150 | 0.150 | 0.150 | 0.009 ± 0.060 |
| released ("post") | 1 (paper Eq. 2) | 0.163 | 0.165 | 0.162 | -0.015 ± 0.054 |
| self-adaptive ("pre") | 0.02 | 0.150 | 0.150 | 0.150 | 0.008 ± 0.036 |
| self-adaptive ("pre") | 1 | 0.157 | 0.162 | 0.161 | 0.016 ± 0.051 |

![Figure 3](../figures/fig3_ghost_control.png)

*Figure 3. (a) Final resistance of the most important parameters, of all real parameters and of ghosts that never touch the output. (b) Rank correlation between resistance and true importance. Error bars are standard deviations over 8 seeds.*

In every cell the most important parameters, the ordinary ones and the useless ghosts end with the same resistance, and the rank correlation with importance is zero within noise. With step 1 the resistances do spread (standard deviation about 0.09), so this is not a case of nothing moving. Things move, they just don't move toward importance.

Why does even the self-adaptive order fail? Because a single accept or reject decision is one bit of information about all $d$ step sizes at once. The share of that bit that belongs to parameter $i$ shrinks roughly like $1/d$, which is the reason individual step sizes in ES are known to adapt slowly and need carefully scaled learning rates (Beyer & Schwefel, 2002; Meyer-Nieberg & Beyer, 2007). With 347 parameters and 10,000 steps the signal never rises above the noise.

**Verdict.** The claim that resistance co-evolves to protect valuable parameters is refuted for the released code, for the paper's own equation and for the textbook alternative. This is the biggest correction in this paper, and I'm grateful for it, because it points at exactly what is missing: a measurement.

---

## 6. Where the accuracy comes from

If resistance does not do the work, what does? I scored everything on the same demo task: 200 noisy training points ($y = 0.5\tanh(\sin x_1 + 0.5\cos x_2 + 0.2\tanh x_3) + \varepsilon$, noise s.d. 0.1), 5,000 fresh noise-free test points, 10 seeds, and a budget of 10,000 loss evaluations for every mutation-based method.

| Method | Parameters | Test MSE (mean ± s.d.) | Evaluations |
|---|---|---|---|
| Predict the mean | 1 | 0.0703 ± 0.0008 | 0 |
| Linear least squares | 4 | 0.0178 ± 0.0009 | 1 |
| **EMNS, released configuration** | 347 | **0.0221 ± 0.0246** | 5,841 |
| EMNS, resistance frozen | 347 | 0.0175 ± 0.0186 | 5,749 |
| EMNS, no resistance ($r = 0$) | 347 | 0.0276 ± 0.0277 | 4,296 |
| EMNS, no early stop | 347 | 0.0091 ± 0.0019 | 10,001 |
| EMNS, fixed tanh neurons (bases frozen) | 347 | 0.0060 ± 0.0018 | 9,829 |
| (1+1)-ES, 1/5 rule, EMNS network | 347 | 0.0167 ± 0.0179 | 10,000 |
| (1+1)-ES, 1/5 rule, tanh MLP [3,16,16,1] | 353 | **0.0038 ± 0.0007** | 10,000 |
| Adam, tanh MLP [3,8,5,1], validation stop | 83 | 0.0040 ± 0.0011 | ≈ 950 |
| Adam, tanh MLP [3,16,16,1], validation stop | 353 | 0.0056 ± 0.0019 | ≈ 600 |

![Figure 2](../figures/fig2_benchmark.png)

*Figure 2. Test MSE per method; bars are means and dots are the 10 individual seeds.*

Four things stand out.

**The mean hides a bimodal story.** In 8 of 10 seeds the released EMNS lands between 0.008 and 0.012, better than linear regression. In the other 2 it stops at 0.069, which is the error of predicting the mean: the network outputs a near-constant function and the patience rule ends the run before it escapes. Running the full budget removes both stalls and improves 8 of 10 seeds (Wilcoxon signed-rank, p = 0.008).

**Resistance contributes nothing measurable.** Freezing all resistances at their initial values changes nothing (better in 4 of 10 seeds, p = 1.0).

**The evolvable bases hurt.** Freezing the eight extra aggregation and activation coefficients, so that every neuron stays a plain tanh unit, makes the network better in 9 of 10 seeds (p = 0.004). Each extra basis adds parameters that a one-bit-per-step learner has to search through, and the multiplicative couplings ($g\cdot w$, coefficients times whole sums) make the landscape rougher.

**A plain ES on a plain network is the best gradient-free learner here**, with an error ten times smaller than the released EMNS and level with Adam. Adam needed roughly a tenth of the evaluations.

On this task, then, the honest summary is: mutation-only learning works, EMNS's specific additions do not help it, and the original claim of "performance comparable to gradient-based methods" is true only for the stripped-down version, at ten times the evaluation cost.

---

## 7. Giving resistance something real to remember

Section 5 says resistance does not discover importance by itself. The natural next question is the one that keeps the EMNS vision alive: if we *tell* resistance what matters, does it protect old knowledge?

### 7.1 A task where remembering is possible

I split one function, $0.5\tanh(\sin x_1 + 0.5\cos x_2)$, across input space: task A uses inputs with $x_1 < 0$, task B those with $x_1 \ge 0$ (200 noisy points each, noise s.d. 0.05). A single network can fit both halves, as joint training confirms, so anything lost on A while learning B is forgetting. The EMNS network is $[2, 8, 4, 1]$ (286 parameters), trained with the EMNS learner for 6,000 proposals per task, no early stop, 8 seeds.

### 7.2 Two ways to measure importance without gradients

**Finite differences (FD).** Perturb each parameter by $\pm h$ and read the diagonal curvature $H_{ii}$. This costs $2d = 572$ evaluations, a tenth of one task's training budget, and needs no gradient. I treat it as the oracle.

**Recycling the training stream (ZO).** Each EMNS proposal $\varepsilon_i = \sigma_i z_i$ already produces a loss change $\Delta L$. For Gaussian $z$, $\mathbb E[z_j(z_i^2-1)] = 0$ and $\mathbb E[z_j z_k (z_i^2 - 1)] = 2\delta_{ij}\delta_{ik}$, so a second-order expansion of $\Delta L$ gives

$$\mathbb E\!\left[\frac{\Delta L\,(z_i^2 - 1)}{\sigma_i^2}\right] = H_{ii} + O(\sigma),$$

an unbiased diagonal curvature estimate from losses the learner has already paid for (the second-order Stein identity; Nesterov & Spokoiny, 2017; Balasubramanian & Ghadimi, 2022). I use the last 3,000 proposals of task A and subtract the mean $\Delta L$ as a control variate.

Importance becomes resistance through $r_i = 0.95\, h_i^+ / (h_i^+ + \kappa)$, with $\kappa$ the median positive $h$, and resistances are frozen while task B is learned. The control is the same set of resistance values randomly shuffled across parameters. I also test the EWC route (Kirkpatrick et al., 2017): a penalty $\tfrac12 \sum_i h_i^+ (\theta_i - \theta_{A,i})^2$, which is the quadratic model of task A's loss, so its strength needs no tuning.

### 7.3 Results

| Method | Task A after A | Task A after B | Task B after B | Forgetting | Wins vs released (A after B) |
|---|---|---|---|---|---|
| EMNS, released (resistance carried over) | 0.016 ± 0.007 | 0.069 ± 0.059 | 0.0050 | 0.053 | |
| + shuffled resistance (control) | 0.016 | 0.066 ± 0.070 | 0.0051 | 0.050 | 3 / 8, p = 0.95 |
| + ZO resistance | 0.016 | **0.047 ± 0.050** | 0.0036 | **0.031** | **7 / 8, p = 0.04** |
| + FD resistance (oracle) | 0.016 | **0.039 ± 0.034** | 0.0032 | **0.023** | 5 / 8, p = 0.46 |
| + ZO anchor (EWC-style) | 0.016 | 0.102 ± 0.073 | 0.0109 | 0.086 | 1 / 8, worse, p = 0.02 |
| + FD anchor (EWC-style) | 0.016 | 0.097 ± 0.075 | 0.0076 | 0.081 | 1 / 8, worse, p = 0.04 |
| EMNS, joint training (reference) | | 0.0084 | 0.0037 | | |
| Adam, sequential | 0.0007 | 0.025 ± 0.019 | 0.0009 | 0.024 | |
| Adam + EWC (Gauss-Newton diagonal) | 0.0007 | 0.021 ± 0.022 | 0.0016 | 0.020 | |
| Adam, joint (reference) | | 0.0008 | 0.0009 | | |

Values are test MSE on 2,000 fresh noise-free points per task, mean ± s.d. over 8 seeds; p-values are two-sided Wilcoxon signed-rank tests on the paired seeds.

![Figure 4](../figures/fig4_continual.png)

*Figure 4. Error on the old task after learning the new one (orange) and on the new task (blue), mean ± standard error over 8 seeds. The dashed line is the error on task A right after learning it.*

Read with the caution that 8 seeds deserve, the picture is:

* **Importance-driven resistance helps, and importance is the reason.** Both curvature-based resistances reduce forgetting on average while also learning task B slightly *better*, and the shuffled control, which has exactly the same resistance values in the wrong places, does nothing. This is the first evidence in the EMNS line of work that resistance can act as memory, and it needed an external measurement to get there.
* **The cheap estimate worked at least as well as the oracle, for reasons I don't fully understand.** The ZO estimate agrees poorly with the FD curvature at the end point (Spearman 0.07 ± 0.04), yet it gives the most consistent improvement. One hypothesis is that an estimate averaged along the last part of the trajectory describes the region the learner actually wanders through better than the curvature at a single, poorly converged point (see below). I flag this as open, not as a finding.
* **The quadratic anchor, the textbook answer, makes things worse.** Section 7.4 explains why.
* **The gap to joint training is still large** (0.039 versus 0.008), and Adam forgets less than any EMNS variant. In this small regression task, EWC with an exact Gauss-Newton diagonal barely helps Adam either (4 of 8 seeds), in line with the known limits of diagonal importance in small networks.

### 7.4 Why the quadratic anchor fails here

An anchor is only as good as the quadratic model behind it. For each seed I took the FD curvature at the end of task A, let the released learner run task B unprotected, and compared the predicted rise in task A's training loss, $\tfrac12\sum_i h_i d_i^2$, with the real one ([`experiments/e4b_anchor_diagnostic.py`](../experiments/e4b_anchor_diagnostic.py)).

* **44% ± 20% of the diagonal curvatures are negative** at the point where the EMNS learner stops. A mutation-only learner with a probabilistic acceptance does not settle in a minimum; it settles somewhere rough, and the clipping in every neuron makes the surface piecewise.
* The diagonal model **overestimates the real rise by about 7×** (median ratio of real to predicted 0.14), and the exact quadratic along the actual displacement is not better (it even gets the sign wrong in some seeds).
* The learner travels far: the parameter displacement during task B has norm 0.82, well outside the neighbourhood where a second-order model holds.

A penalty built on that model pins the wrong parameters hard and leaves the network to fit task B with whatever is left, which hurts both tasks. Resistance only slows parameters down (at most to 5% of the normal step), so it degrades gracefully when the importance estimate is rough. That is a small, real argument for the resistance idea over hard anchors in gradient-free learners.

---

## 8. The scaling wall, measured on a CPU

The original paper called EMNS linear in time and highly parallelisable. Both are true for a *single evaluation*. The question that matters is how many evaluations are needed, and a GPU cannot change that number.

**A clean probe.** On $f(w) = \sum_i \lambda_i (w_i - w_i^*)^2$ with $\lambda$ spread over $[1, 10]$, every size has the same condition number, so only the dimension changes. A (1+1)-ES with the 1/5 rule needs **15.3·d evaluations** to reach 1% of the initial loss (log-log slope 0.98 for $d = 10$ to $10{,}000$, three seeds each), exactly the linear law that ES theory predicts (Rechenberg, 1973; Beyer, 2001). Gradient descent needs 9 steps at every size (Figure 5a).

**A neural probe.** On teacher-student tanh networks (8 inputs, students from 41 to 2,561 parameters, target 5% of the target variance) the ES needs 1,700 to 11,700 evaluations, against 75 to 1,100 for Adam (counting a step as 3 forward passes), a gap that widens from about 4× to about 75× as the student grows (Figure 5b). The growth is gentler than linear here because wider students make this particular target easier, so I don't extrapolate from it. The EMNS learner on EMNS networks did not reach the target at any size within 30,000 proposals (best 5% to 13% of the variance).

![Figure 5](../figures/fig5_scaling.png)

*Figure 5. (a) Cost to reach 1% of the initial loss on a quadratic of fixed condition number. (b) Evaluations to fit a random teacher network, for students of growing size.*

**What this means for a GPU version.** A GPU makes each evaluation cheap, but the count still grows with $d$. At a million parameters the clean law asks for about $1.5 \times 10^7$ full passes over the data to reach even a modest accuracy on a perfectly conditioned problem, while a gradient method asks for tens. Population-based ES can spread those evaluations across many workers (Salimans et al., 2017), which buys wall-clock time but not total compute. So the GPU experiments this project might still want are not "make EMNS big"; they are the ones in §9.2, where mutation is used only where gradients cannot go.

---

## 9. What survives, and where to go

### 9.1 The original claims, one by one

| # | Claim in version 1 | Status | Evidence |
|---|---|---|---|
| 1 | Every parameter is mutated at every step, no gates | **Holds** (as a description of the code) | §2.2 |
| 2 | Resistance co-evolves and protects valuable parameters | **Refuted** | §5, Fig. 1, Fig. 3 |
| 3 | Critical parameters reach resistance 0.7 to 0.9 | **Refuted** (none above 0.31; values are the initialisation) | §4.2 |
| 4 | Test MSE 0.004533 | **Corrected**: true on 3 inputs; 0.022 ± 0.025 on 5,000 | §4.2, §6 |
| 5 | Performance comparable to gradient methods | **Changed**: true only for stripped-down EMNS, at about 10× the evaluations | §6 |
| 6 | Minimal catastrophic forgetting | **Refuted** for the released system; **partly rescued** with measured importance | §4.2, §7 |
| 7 | Mutation rate adapts to a stable low value | **Holds, trivially**: it reaches the clip floor 0.001 | §4.1 |
| 8 | Modularity emerges through resistance clustering | **Not supported**: resistance does not move enough to cluster | §5 |
| 9 | Linear time, highly parallel | **Changed**: per evaluation yes, but evaluations grow as 15.3·d | §8 |
| 10 | Evolvable aggregation and activation add power | **Refuted on the demo task**: removing them helps in 9/10 seeds | §6 |
| 11 | 82.5% classification accuracy | **Not re-tested** (archived code still runs) | |
| 12 | Comparative scores (EMNS 8.6/10) | **Withdrawn**: never measured | §4.2 |
| 13 | Biological plausibility, hardware efficiency, BCI and quantum applications | **Out of scope**: no evidence either way in this work | |

### 9.2 The narrower vision that I think is worth chasing

The idea that survives is this: **resistance is a good place to store importance, and a poor way to discover it.** Put differently, EMNS had the right container and no pump. A few directions follow, each small enough to test on a CPU and each with a clear way to fail:

1. **Measure, then resist.** Use FD or stream-recycled curvature, or output sensitivity as in safe mutations (Lehman et al., 2018), to set resistance at task boundaries, and study how often it must be refreshed.
2. **Resistance per module, not per number.** Self-adaptation fails because one bit per step is spread over $d$ step sizes. Sharing resistance across a neuron or a block cuts $d$ by an order of magnitude and might let selection see it. This is the cleanest way to test the "modularity" part of the original dream.
3. **Mutation only where gradients can't go.** Train the differentiable bulk with gradients and let mutation plus resistance handle the non-differentiable parts (discrete structure, gating, topology). This is where a GPU experiment would actually be informative.
4. **Understand the ZO surprise.** Find out whether trajectory-averaged curvature is a better importance measure for rough, non-converged learners than point curvature, with more seeds and more tasks.

### 9.3 Limitations

Everything here is small: networks of a few hundred parameters, two-input and three-input regression, 8 to 10 seeds. That was a deliberate choice (CPU only, and the claims under test were made at this scale), but it means the continual-learning effects in §7 are suggestive, not established; only one comparison passes p < 0.05, and without correction for the five comparisons made. I did not re-run the classification demo or test the dynamic-growth code path. The neural scaling probe confounds size with difficulty, which is why its slope is not used for extrapolation.

---

## 10. Reproducibility

```bash
pip install -r requirements.txt
python -m pytest -q          # equivalence with the original code, estimator checks
bash reproduce.sh            # all experiments and figures, about 40 minutes on 4 CPU cores
```

| Script | Section | Output |
|---|---|---|
| `experiments/e1_benchmark.py` | §6 | `results/e1_benchmark.json`, Fig. 2 |
| `experiments/e2_resistance.py` | §4.2, §5 | `results/e2_resistance.json`, Fig. 1, Fig. 3 |
| `experiments/e4_continual.py` | §4.2, §7 | `results/e4_continual.json`, Fig. 4 |
| `experiments/e4b_anchor_diagnostic.py` | §7.4 | `results/e4b_anchor_diagnostic.json` |
| `experiments/e5_scaling.py`, `e5b_quadratic_probe.py` | §8 | `results/e5_*.json`, Fig. 5 |
| `experiments/make_figures.py` | all | `figures/*.png` |

## Acknowledgments

The re-implementation, the experiments and much of the drafting of this version were done with the help of Claude, an AI assistant made by Anthropic, working from my direction and my first paper. The ideas that were wrong in version 1 were mine, and so are the ones that are still wrong here.

## References

Abraham, W. C., & Bear, M. F. (1996). Metaplasticity: the plasticity of synaptic plasticity. *Trends in Neurosciences*, 19(4), 126–130.

Aljundi, R., Babiloni, F., Elhoseiny, M., Rohrbach, M., & Tuytelaars, T. (2018). Memory aware synapses: Learning what (not) to forget. In *Proceedings of the European Conference on Computer Vision (ECCV)*. arXiv:1711.09601.

Balasubramanian, K., & Ghadimi, S. (2022). Zeroth-order nonconvex stochastic optimization: Handling constraints, high dimensionality, and saddle points. *Foundations of Computational Mathematics*, 22, 35–76. doi:10.1007/s10208-021-09499-8.

Benna, M. K., & Fusi, S. (2016). Computational principles of synaptic memory consolidation. *Nature Neuroscience*, 19(12), 1697–1706.

Beyer, H.-G. (2001). *The Theory of Evolution Strategies*. Natural Computing Series. Springer.

Beyer, H.-G., & Schwefel, H.-P. (2002). Evolution strategies: A comprehensive introduction. *Natural Computing*, 1(1), 3–52. doi:10.1023/A:1015059928466.

French, R. M. (1999). Catastrophic forgetting in connectionist networks. *Trends in Cognitive Sciences*, 3(4), 128–135.

Hansen, N., & Ostermeier, A. (2001). Completely derandomized self-adaptation in evolution strategies. *Evolutionary Computation*, 9(2), 159–195.

Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. In *International Conference on Learning Representations (ICLR)*. arXiv:1412.6980.

Kirkpatrick, J., Pascanu, R., Rabinowitz, N., et al. (2017). Overcoming catastrophic forgetting in neural networks. *Proceedings of the National Academy of Sciences*, 114(13), 3521–3526.

Kunstner, F., Balles, L., & Hennig, P. (2019). Limitations of the empirical Fisher approximation for natural gradient descent. In *Advances in Neural Information Processing Systems 32*. arXiv:1905.12558.

Laborieux, A., Ernoult, M., Hirtzlin, T., & Querlioz, D. (2021). Synaptic metaplasticity in binarized neural networks. *Nature Communications*, 12, 2549. doi:10.1038/s41467-021-22768-y.

Lehman, J., Chen, J., Clune, J., & Stanley, K. O. (2018). Safe mutations for deep and recurrent neural networks through output gradients. In *Proceedings of the Genetic and Evolutionary Computation Conference (GECCO)*. arXiv:1712.06563.

Liu, Z., Wang, Y., Vaidya, S., et al. (2024). KAN: Kolmogorov-Arnold networks. arXiv:2404.19756.

Martens, J. (2020). New insights and perspectives on the natural gradient method. *Journal of Machine Learning Research*, 21(146), 1–76.

McCloskey, M., & Cohen, N. J. (1989). Catastrophic interference in connectionist networks: The sequential learning problem. *Psychology of Learning and Motivation*, 24, 109–165.

Meyer-Nieberg, S., & Beyer, H.-G. (2007). Self-adaptation in evolutionary algorithms. In F. G. Lobo, C. F. Lima, & Z. Michalewicz (Eds.), *Parameter Setting in Evolutionary Algorithms* (pp. 47–75). Springer. doi:10.1007/978-3-540-69432-8_3.

Molina, A., Schramowski, P., & Kersting, K. (2020). Padé activation units: End-to-end learning of flexible activation functions in deep networks. In *International Conference on Learning Representations (ICLR)*. arXiv:1907.06732.

Nesterov, Y., & Spokoiny, V. (2017). Random gradient-free minimization of convex functions. *Foundations of Computational Mathematics*, 17(2), 527–566. doi:10.1007/s10208-015-9296-2.

Rechenberg, I. (1973). *Evolutionsstrategie: Optimierung technischer Systeme nach Prinzipien der biologischen Evolution*. Frommann-Holzboog.

Salimans, T., Ho, J., Chen, X., Sidor, S., & Sutskever, I. (2017). Evolution strategies as a scalable alternative to reinforcement learning. arXiv:1703.03864.

Schwefel, H.-P. (1981). *Numerical Optimization of Computer Models*. Wiley.

Spall, J. C. (2000). Adaptive stochastic approximation by the simultaneous perturbation method. *IEEE Transactions on Automatic Control*, 45(10), 1839–1853.

Stanley, K. O., & Miikkulainen, R. (2002). Evolving neural networks through augmenting topologies. *Evolutionary Computation*, 10(2), 99–127.

Such, F. P., Madhavan, V., Conti, E., Lehman, J., Stanley, K. O., & Clune, J. (2017). Deep neuroevolution: Genetic algorithms are a competitive alternative for training deep neural networks for reinforcement learning. arXiv:1712.06567.

Zenke, F., Poole, B., & Ganguli, S. (2017). Continual learning through synaptic intelligence. In *Proceedings of the 34th International Conference on Machine Learning (ICML)*, PMLR 70, 3987–3995.

---

## Appendix A. Settings

| Setting | Value |
|---|---|
| Demo network | [3, 8, 5, 1], 347 parameters, initial $\mu = 0.01$ |
| Training data (§6) | 200 points, $x \sim \mathcal N(0, I_3)$, noise s.d. 0.1, seed $1000 + s$ |
| Test data (§6) | 5,000 points, noise-free targets |
| Mutation budget (§6) | 10,000 proposals, patience 100 (released) |
| Ghost control (§5.2) | 100 ghosts, all resistances start at 0.15, 10,000 proposals, 8 seeds |
| Continual task (§7) | [2, 8, 4, 1], 286 parameters, 6,000 proposals per task, 8 seeds |
| Resistance map (§7) | $r = 0.95\,h^+/(h^+ + \kappa)$, $\kappa$ = median positive $h$ |
| FD curvature step | $h = 10^{-3}$ |
| Adam | learning rate 0.01, $\beta = (0.9, 0.999)$, full batch |
| (1+1)-ES | 1/5 rule, factor 0.817, window $\max(10, d/5)$ |

## Appendix B. The second-order Stein identity used in §7.2

For $z \sim \mathcal N(0, I)$, write $\Delta L = \sum_j \sigma_j g_j z_j + \tfrac12 \sum_{j,k} \sigma_j \sigma_k H_{jk} z_j z_k + O(\|\sigma\|^3)$. Multiply by $(z_i^2 - 1)$ and take expectations. Odd moments vanish, so the gradient term drops out. For the quadratic term, $\mathbb E[z_j z_k (z_i^2 - 1)]$ is 0 unless $j = k$; for $j = k \ne i$ it is $\mathbb E[z_j^2]\,\mathbb E[z_i^2 - 1] = 0$, and for $j = k = i$ it is $\mathbb E[z_i^4] - \mathbb E[z_i^2] = 3 - 1 = 2$. Hence $\mathbb E[\Delta L (z_i^2 - 1)] = \sigma_i^2 H_{ii} + O(\|\sigma\|^3)$. Subtracting any constant from $\Delta L$ keeps the estimator unbiased because $\mathbb E[z_i^2 - 1] = 0$; using the mean as that constant removes most of the variance. The variance still grows with $\big(\sum_j \sigma_j^2 H_{jj}\big)^2 / (\sigma_i^4 H_{ii}^2)$, roughly $d^2$ for evenly spread curvature, which is why a few thousand samples give only a coarse ranking at $d \approx 300$.
