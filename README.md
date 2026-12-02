# MH6832 Assignment 1 — Portfolio optimization in a binomial market

The code builds a finite, time-homogeneous MDP for a 13-stock weekly binomial market with a finite
portfolio menu and a wealth grid that exits at a lower and an upper level. It then maximises expected
discounted CARA utility in three ways:

| Task | File | Method | Deliverables |
|---|---|---|---|
| — | `env.py`, `config.py` | The market, wealth grid, portfolio menu and MDP (exact model + sampler) | design report |
| 1 | `task1_value_iteration.py` | Value iteration under the known law | Figure 1 |
| 2 | `task2_policy_iteration.py` | Policy iteration under the known law | Figure 2, Table 1 |
| 3 | `task3_monte_carlo.py` | First-visit Monte Carlo control: exploring starts and ε-greedy (ε = 0.05, 0.25) | Figure 3, Table 2 |

`common.py` holds the code shared by the three tasks: the DP algorithms, tie rules, tolerances and plot style.

## Setup

Tested with Python 3.12.7 on Windows 11. Any recent Python 3.10+ should work.

```bash
python -m venv .venv
```
```bash
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```
```bash
pip install -r requirements.txt
```

Dependencies: `numpy==1.26.4` and `matplotlib==3.9.2`. Nothing else is required.

## How to run and reproduce the reported results

Run from the repository root, in this order. Every run is deterministic: the market is generated from
seed 2603914, and Task 3 draws all of its random numbers from that seed.

```bash
python env.py                       # print the market / grid / menu design report and checks
python task1_value_iteration.py     # Task 1  (~5 s)
python task2_policy_iteration.py    # Task 2  (~5 s)
python task3_monte_carlo.py         # Task 3  (~4 min: 3 runs x 300,000 episodes + 2 x 20,000 test episodes)
```

Each task file runs on its own. Task 2 and Task 3 compute the policy-iteration benchmark v* themselves,
so they don't depend on files written by earlier tasks.

Optional:
```bash
python task3_monte_carlo.py --quick       # 2,000-episode smoke test (does NOT reproduce the reported numbers)
python task3_monte_carlo.py --plot-only   # redraw Figure 3 from results/mc_runs.npz without retraining
```

### Expected results (as reported)

| Quantity | Value |
|---|---|
| Task 1: sweeps to reach η = 1e-8 | 319 |
| Task 1: v_K(x0), greedy portfolio at x0 | 16.919440, balanced80 |
| Task 2: improvement rounds; v_{π_j}(x0) | 2; 16.217128 → 16.908438 → 16.919440 |
| Task 2: max_x \|v_VI − v*\| (bound γη/(1−γ) = 1.9e-7) | 1.56e-7; portfolios agree at all 80 states |
| Task 3: final gap v*(x0) − v_{π_n}(x0), n = 300,000 | ES 0.20185, ε=0.05 0.21804, ε=0.25 0.65256 |
| Task 3, Table 2: ES greedy (Low / High / mean weeks) | 0.0367 / 0.9634 / 127.2 ± 0.6 |
| Task 3, Table 2: ε = 0.05 (Low / High / mean weeks) | 0.0495 / 0.9505 / 134.8 ± 0.7 |

### Outputs

| File | Written by | Contents |
|---|---|---|
| `results/fig1_value_iteration.png`, `report/value_iteration.pdf` | Task 1 | Figure 1 |
| `results/task1_summary.md` | Task 1 | tolerance, sweeps, error bound, final value, greedy policy |
| `results/fig2_policy_iteration.png`, `report/policy_iteration.pdf` | Task 2 | Figure 2 |
| `results/table1_policies.md` / `.csv` | Task 2 | Table 1 (portfolio by policy round and wealth, plus the VI greedy choice) |
| `results/task2_summary.md` | Task 2 | evaluation accuracy, rounds, VI–PI agreement, tie analysis |
| `results/vstar.npy`, `results/pistar.npy` | Task 2 | benchmark v* and π* |
| `results/fig3_mc_control.png`, `report/exploration_sensitivity.pdf` | Task 3 | Figure 3 |
| `results/table2_test.md` | Task 3 | Table 2 (exit fractions and mean weeks to exit, with exact values) |
| `results/task3_summary.md` | Task 3 | seeds, start distribution, gap at every checkpoint, final policies, visit counts |
| `results/task3_discussion.md` | written by hand from the Task 3 output | Figure 3 caption and discussion |
| `results/mc_runs.npz` | Task 3 | gap curves, final Q-tables and policies |

The `results/` folder in this repository already contains the outputs of the runs above.

## Design summary (details in `config.py` and `env.py`)

- **Market:** d = 13 independent stocks. For each stock a weekly mean μᵢ ~ U[0.05%, 0.40%], a
  volatility σᵢ ~ U[1.5%, 5%] and an up-probability pᵢ ~ U[0.45, 0.60] are drawn with seed 2603914
  (redrawn until the pᵢ are distinct). Then r⁺ = μ + σ√((1−p)/p) and r⁻ = μ − σ√(p/(1−p)),
  so each stock matches its mean and volatility exactly.
- **Grid:** x0 = 100, L = 90, H = 110, step 0.25 (80 states). A whole-dollar grid was rejected: rounding
  down loses about $0.50 a week, more than the best drift of $0.40, which made High practically unreachable.
- **Menu (dollars in each stock):** defensive80, balanced80, quality80, volatile100, concentrated100.
  min b(a) = 80 ≤ L. At x0, concentrated100 has both a higher mean and a higher variance than
  balanced80, as the brief requires.
- **Objective:** U(y) = 1 − exp(−0.02 y), γ = 0.95. The reward is the utility of the unprojected wealth Y;
  the next budget is the projected grid wealth.
- **Exact model:** all 2¹³ = 8192 return vectors are enumerated to build R[s, a] and P[s, a, s'].
  Tasks 1 and 2 use this model, and Task 3 uses it only to evaluate frozen policies.
- **Sampler (Task 3 training):** independent Bernoulli draws for each stock and week. Sixteen consecutive
  all-down weeks force an exit to Low under any policy, so every episode ends.

## Settings reported in the write-up

| Setting | Value | Where |
|---|---|---|
| VI tolerance η | 1e-8 | `common.ETA` |
| Tie tolerance (Tasks 1–2) | 1e-10 | `common.TIE_TOL` |
| PI initial policy | defensive80 at every wealth | `common.INIT_ACTION` |
| PI evaluation | exact linear solve (I − γP_π)v = r_π | `env.MarketMDP.evaluate_policy` |
| MC initial estimates / tie rule | q̂₀ = 0; lowest menu index among maximisers | `task3_monte_carlo.greedy_from_q` |
| MC seeds | `SeedSequence(2603914).spawn(5)`: streams 0–2 train ES / ε=0.05 / ε=0.25, streams 3–4 test | `task3_monte_carlo.main` |
| Exploring-starts distribution | uniform over all 320 feasible (x, a) pairs | `task3_monte_carlo.main` |
| ε values | 0.05, 0.25 | `task3_monte_carlo.EPS1/EPS2` |
| Training budget / checkpoints | 300,000 episodes per run; 17 log-spaced checkpoints | `N_EPISODES`, `N_CHECKPOINTS` |
| Test episodes (Table 2) | 20,000 per policy | `N_TEST` |

## Report

`report/report.tex` is the filled-in course template. It includes the three vector figures that
Tasks 1–3 write to `report/`. To compile, use any LaTeX distribution, for example
[Tectonic](https://tectonic-typesetting.github.io/):

```bash
cd report
tectonic report.tex
```

You can also upload `report/report.tex` and the three figure PDFs to Overleaf.
