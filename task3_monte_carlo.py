"""
Task 3: first-visit Monte Carlo control (Sutton & Barto 5.3-5.4), both methods:
exploring starts and on-policy eps-greedy control (two fixed eps).

TRAINING uses sampled weekly returns only: each week every stock is an independent
Bernoulli draw (r+ w.p. p, else r-). The known law (env.P, env.R) is used ONLY to
evaluate frozen policies at checkpoints and for the v* benchmark (policy iteration, Task 2).

Runs (each with its own q_hat_0 = 0, its own RNG stream, same episode budget):
  ES        exploring starts: (X0, A0) uniform over all feasible pairs, then greedy
  eps=EPS1  on-policy eps-greedy from x0
  eps=EPS2  on-policy eps-greedy from x0
Tie rule everywhere: among maximisers of q_hat(x, .), the lowest menu index.

Outputs
  results/fig3_mc_control.png, results/exploration_sensitivity.pdf   (Figure 3)
  results/table2_test.md                                            (Table 2)
  results/task3_summary.md                                          (set-up, all checkpoints, policies)
  results/mc_runs.npz                                               (curves and final policies)

Run:  python task3_monte_carlo.py              full run, ~4 min
      python task3_monte_carlo.py --quick      2,000-episode smoke test (not the reported results)
      python task3_monte_carlo.py --plot-only  redraw Figure 3 from results/mc_runs.npz
"""
from __future__ import annotations

import bisect
import math
import os
import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from matplotlib.ticker import LogLocator, FuncFormatter

import env as envmod
from common import RESULTS as OUT, C_SURF, style_axes, save_figure, benchmark

# ----------------------------------------------------------------- settings
N_EPISODES = 300_000         # training budget per run (same for all three)
EPS1, EPS2 = 0.05, 0.25      # the two fixed exploration rates
N_CHECKPOINTS = 16           # log-spaced checkpoints in [0, N_EPISODES] (plus n = 0)
N_TEST = 20_000              # fresh test episodes per policy for Table 2
MAX_STEPS = 50_000           # safety cap per episode (never expected to bind; reported)
BLOCK = 65_536               # pre-drawn weeks of returns per refill

RUN_COLORS = {"ES": "#2a78d6", f"eps={EPS1}": "#eb6834", f"eps={EPS2}": "#1baf7a"}


class Sampler:
    """Simulates the MDP from SAMPLED returns. Pre-draws blocks of Bernoulli weeks and
    the resulting dollar gain of every menu portfolio, so a step is a list lookup."""

    def __init__(self, E: envmod.MarketMDP, rng: np.random.Generator):
        self.E, self.rng = E, rng
        self.grid = E.grid.tolist()
        self.L, self.H, self.alpha = E.L, E.H, E.alpha
        self.LOW, self.HIGH, self.n_grid = E.LOW, E.HIGH, E.n_grid
        self.feas = [np.flatnonzero(E.feasible[s]).tolist() for s in range(E.n_grid)]
        self._refill()

    def _refill(self):
        E = self.E
        up = self.rng.random((BLOCK, E.d)) < E.p
        Z = np.where(up, E.r_plus, E.r_minus)
        self.gains = (Z @ E.menu.T).tolist()           # (BLOCK, n_actions)
        self.u_act = self.rng.random((BLOCK, 2)).tolist()  # for eps-greedy choices
        self.i = 0

    def week(self):
        if self.i == BLOCK:
            self._refill()
        g, u = self.gains[self.i], self.u_act[self.i]
        self.i += 1
        return g, u

    def project(self, y):
        if y < self.L - 1e-9:
            return self.LOW
        if y >= self.H - 1e-9:
            return self.HIGH
        return bisect.bisect_right(self.grid, y + 1e-9) - 1

    def episode(self, greedy, eps, s0, a0=None):
        """One episode to exit. greedy: list of greedy actions per grid state.
        eps: exploration rate (0 => deterministic). a0: forced first action (ES).
        Returns lists states, actions, rewards."""
        S, A, R = [], [], []
        s, first = s0, True
        while s < self.n_grid:
            g, u = self.week()
            if first and a0 is not None:
                a = a0
            elif eps > 0 and u[0] < eps:
                fa = self.feas[s]
                a = fa[int(u[1] * len(fa))]
            else:
                a = greedy[s]
            first = False
            y = self.grid[s] + g[a]
            S.append(s); A.append(a); R.append(1.0 - math.exp(-self.alpha * y))
            s = self.project(y)
            if len(S) >= MAX_STEPS:
                break
        return S, A, R, s


def greedy_from_q(Q, feasible, s_idx, greedy):
    """Update greedy[s] = lowest-index argmax of Q[s, feasible] for s in s_idx."""
    for s in s_idx:
        q = np.where(feasible[s], Q[s], -np.inf)
        greedy[s] = int(np.argmax(q))          # argmax returns the lowest index on ties


def policy_matrix(E, greedy, eps):
    pi = np.zeros((E.n_states, E.n_actions))
    for s in range(E.n_grid):
        fa = E.feasible[s]
        pi[s, fa] = eps / fa.sum()
        pi[s, greedy[s]] += 1 - eps
    return pi


def mc_control(E, kind, eps, rng, n_episodes, checkpoints, es_pairs=None):
    """First-visit MC control. kind in {'ES', 'eps'}."""
    sim = Sampler(E, rng)
    Q = np.zeros((E.n_states, E.n_actions))
    N = np.zeros((E.n_states, E.n_actions), dtype=np.int64)
    greedy = [0] * E.n_grid
    greedy_from_q(Q, E.feasible, range(E.n_grid), greedy)   # q_hat_0 = 0 -> index 0 everywhere
    init_greedy = list(greedy)
    gamma = E.gamma
    ck = set(checkpoints)
    snaps, lens, capped = {}, [], 0
    if 0 in ck:
        snaps[0] = list(greedy)
    for n in range(1, n_episodes + 1):
        if kind == "ES":
            s0, a0 = es_pairs[int(rng.integers(len(es_pairs)))]
            S, A, R, s_end = sim.episode(greedy, 0.0, s0, a0)
        else:
            S, A, R, s_end = sim.episode(greedy, eps, E.x0_idx)
        capped += s_end < E.n_grid
        lens.append(len(S))
        # discounted returns backwards; first visit = earliest index of (s, a)
        T = len(S)
        G = 0.0
        Gt = [0.0] * T
        for t in range(T - 1, -1, -1):
            G = R[t] + gamma * G
            Gt[t] = G
        seen = set()
        for t in range(T):
            sa = (S[t], A[t])
            if sa in seen:
                continue
            seen.add(sa)
            N[sa] += 1
            Q[sa] += (Gt[t] - Q[sa]) / N[sa]
        greedy_from_q(Q, E.feasible, set(S), greedy)   # unvisited states keep previous choice
        if n in ck:
            snaps[n] = list(greedy)
    return dict(Q=Q, N=N, snaps=snaps, lens=np.array(lens), capped=capped,
                init_greedy=init_greedy)


def test_policy(E, pi_greedy, eps, rng, n):
    sim = Sampler(E, rng)
    ends, lens = [], []
    for _ in range(n):
        S, _, _, s_end = sim.episode(pi_greedy, eps, E.x0_idx)
        ends.append(s_end); lens.append(len(S))
    ends, lens = np.array(ends), np.array(lens)
    return dict(low=np.mean(ends == E.LOW), high=np.mean(ends == E.HIGH),
                unfinished=np.mean(ends < E.n_grid),
                mean_len=lens.mean(), se_len=lens.std(ddof=1) / math.sqrt(n),
                med_len=np.median(lens), p95_len=np.percentile(lens, 95))


def plot_fig3(checkpoints, curves):
    """curves: label -> dict(gap, gap_greedy, eps). Solid = evaluated policy (ES greedy,
    eps runs WITH exploration); dashed = greedy part of the eps runs (diagnostic)."""
    fig, ax = plt.subplots(figsize=(7.4, 1.95), facecolor=C_SURF)
    xs = np.array(checkpoints, float)
    xs_plot = np.where(xs == 0, 1, xs)                  # n = 0 drawn at 1 on the log axis
    for label, c in curves.items():
        col = RUN_COLORS[label]
        eps = c["eps"]
        nice = "exploring starts (greedy)" if eps == 0 else rf"$\varepsilon={eps}$ ($\varepsilon$-greedy)"
        ax.plot(xs_plot, c["gap"], color=col, lw=1.6, marker="o", ms=3.5,
                markeredgecolor=C_SURF, markeredgewidth=0.8, label=nice)
        if eps > 0:
            ax.plot(xs_plot, c["gap_greedy"], color=col, lw=0.8, ls="--",
                    label=rf"$\varepsilon={eps}$: greedy part only")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax.set_xlabel("training episodes $n$ ($n=0$ drawn at 1)")
    ax.set_ylabel(r"$v^*(x_0)-v_{\pi_n}(x_0)$")
    ax.legend(frameon=False, loc="lower left", ncol=2)
    style_axes(ax)
    save_figure(fig, "fig3_mc_control.png", "exploration_sensitivity.pdf")


def plot_only():
    d = np.load(os.path.join(OUT, "mc_runs.npz"))
    labels = ["ES", f"eps={EPS1}", f"eps={EPS2}"]
    plot_fig3(d["checkpoints"].tolist(),
              {lab: dict(gap=d[f"gap_{lab}"], gap_greedy=d[f"gapg_{lab}"],
                         eps=0.0 if lab == "ES" else float(lab.split("=")[1])) for lab in labels})


def main(quick=False):
    os.makedirs(OUT, exist_ok=True)
    E = envmod.load()
    names = E.menu_names
    v_star, pi_star = benchmark(E)          # policy-iteration benchmark (Task 2), exact
    i0 = E.x0_idx
    n_ep = 2_000 if quick else N_EPISODES
    n_test = 2_000 if quick else N_TEST
    checkpoints = sorted(set([0] + np.unique(np.round(
        np.logspace(1, np.log10(n_ep), N_CHECKPOINTS))).astype(int).tolist()))

    # independent RNG streams from the master seed: 3 training + 2 test
    streams = np.random.SeedSequence(E.seed).spawn(5)
    es_pairs = [(s, a) for s in range(E.n_grid) for a in range(E.n_actions) if E.feasible[s, a]]

    runs = {"ES": ("ES", 0.0), f"eps={EPS1}": ("eps", EPS1), f"eps={EPS2}": ("eps", EPS2)}
    results = {}
    for k, (label, (kind, eps)) in enumerate(runs.items()):
        t0 = time.time()
        res = mc_control(E, kind, eps, np.random.default_rng(streams[k]), n_ep, checkpoints, es_pairs)
        res["time"] = time.time() - t0
        # exact evaluation of each frozen pi_n from x0 (ES: greedy; eps: keep exploration)
        res["gap"], res["gap_greedy"], res["g_x0"] = [], [], []
        for n in checkpoints:
            g = res["snaps"][n]
            v = E.evaluate_policy(policy_matrix(E, g, eps))
            vg = E.evaluate_policy(np.array(g))
            res["gap"].append(v_star[i0] - v[i0])
            res["gap_greedy"].append(v_star[i0] - vg[i0])
            res["g_x0"].append(names[g[i0]])
        res["eps"], res["kind"] = eps, kind
        results[label] = res
        print(f"{label}: {res['time']:.1f}s, mean episode length {res['lens'].mean():.1f}, "
              f"capped {res['capped']}, final gap {res['gap'][-1]:.4f}, g(x0) {res['g_x0'][0]} -> {res['g_x0'][-1]}",
              flush=True)

    plot_fig3(checkpoints, {lab: dict(gap=r["gap"], gap_greedy=r["gap_greedy"], eps=r["eps"])
                            for lab, r in results.items()})

    # ---------------- Table 2 (fresh episodes, fresh streams)
    test_label = f"eps={EPS1}"
    tests = {
        "ES (greedy)": test_policy(E, results["ES"]["snaps"][n_ep], 0.0,
                                   np.random.default_rng(streams[3]), n_test),
        f"{test_label} (with exploration)": test_policy(E, results[test_label]["snaps"][n_ep], EPS1,
                                                        np.random.default_rng(streams[4]), n_test),
    }
    exact = {
        "ES (greedy)": E.exit_stats(np.array(results["ES"]["snaps"][n_ep])),
        f"{test_label} (with exploration)": E.exit_stats(policy_matrix(E, results[test_label]["snaps"][n_ep], EPS1)),
    }
    exact["optimal pi* (reference)"] = E.exit_stats(pi_star)
    T2 = ["| policy (from x0) | episodes | Low exit | High exit | mean weeks ± s.e. | median | 95th pct | exact E[tau] | exact P(High) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, r in tests.items():
        et, ph = exact[k]
        T2.append(f"| {k} | {n_test} | {r['low']:.4f} | {r['high']:.4f} | {r['mean_len']:.1f} ± {r['se_len']:.1f} "
                  f"| {r['med_len']:.0f} | {r['p95_len']:.0f} | {et[i0]:.1f} | {ph[i0]:.4f} |")
    et, ph = exact["optimal pi* (reference)"]
    T2.append(f"| optimal pi* (reference, exact only) | - | {1-ph[i0]:.4f} | {ph[i0]:.4f} | - | - | - | {et[i0]:.1f} | {ph[i0]:.4f} |")
    with open(os.path.join(OUT, "table2_test.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(T2) + "\n")

    # ---------------- policy comparison by wealth
    def pol_line(g):
        return " ".join(f"{E.grid[s]:g}:{names[g[s]][:4]}" for s in range(E.n_grid))
    agree = {lab: int(np.sum(np.array(r["snaps"][n_ep]) == pi_star)) for lab, r in results.items()}

    # ---------------- summary
    S = ["# Task 3 summary", "",
         "## Set-up",
         f"- Training uses SAMPLED returns only (independent Bernoulli draws per stock and week); "
         f"the known law is used only to evaluate frozen policies and for v*.",
         f"- Seeds: master {E.seed}; numpy SeedSequence({E.seed}).spawn(5) -> streams 0-2 train "
         f"ES / eps={EPS1} / eps={EPS2}, streams 3-4 test.",
         f"- q_hat_0 = 0 for every run; tie rule = lowest menu index among maximisers, so the initial "
         f"greedy policy is '{names[results['ES']['init_greedy'][0]]}' at every wealth.",
         f"- ES start distribution: uniform over all {len(es_pairs)} feasible (x, a) pairs "
         f"(prob {1/len(es_pairs):.5f} each). eps-greedy runs start at x0 = {E.x0:g}.",
         f"- Budget: {n_ep} episodes per run; checkpoints n = {checkpoints}.",
         f"- Episodes run to exit; m = {E.m_force} consecutive all-down weeks force Low, so tau < inf a.s.; "
         f"safety cap {MAX_STEPS} steps was hit "
         + ", ".join(f"{r['capped']}x ({lab})" for lab, r in results.items()) + ".",
         f"- Evaluation of frozen pi_n: exact linear solve from x0 under the known law; ES uses the greedy "
         f"policy, eps runs keep their exploration.", "",
         "## Training runs",
         "| run | time (s) | mean training episode length | final gap | final gap of greedy part | g_n(x0) first -> last | states agreeing with pi* |",
         "|---|---|---|---|---|---|---|"]
    for lab, r in results.items():
        S.append(f"| {lab} | {r['time']:.0f} | {r['lens'].mean():.1f} | {r['gap'][-1]:.5f} | "
                 f"{r['gap_greedy'][-1]:.5f} | {r['g_x0'][0]} -> {r['g_x0'][-1]} | {agree[lab]}/{E.n_grid} |")
    S += ["", "## Gap at every checkpoint (v*(x0) - v_pi_n(x0))",
          "| n | " + " | ".join(results) + " |", "|---|" + "---|" * len(results)]
    for i, n in enumerate(checkpoints):
        S.append(f"| {n} | " + " | ".join(f"{r['gap'][i]:.5f} ({r['g_x0'][i]})" for r in results.values()) + " |")
    S += ["", "## Table 2", *T2, "",
          "## Final policies by wealth",
          f"- pi*: {pol_line(pi_star)}"]
    for lab, r in results.items():
        S.append(f"- {lab}: {pol_line(r['snaps'][n_ep])}")
    S += ["", "## Visit counts N(x0, a) at the end of training"]
    for lab, r in results.items():
        S.append(f"- {lab}: " + ", ".join(f"{names[a]}={r['N'][i0, a]}" for a in range(E.n_actions)))
    with open(os.path.join(OUT, "task3_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(S) + "\n")
    np.savez(os.path.join(OUT, "mc_runs.npz"), checkpoints=checkpoints,
             **{f"gap_{k}": r["gap"] for k, r in results.items()},
             **{f"gapg_{k}": r["gap_greedy"] for k, r in results.items()},
             **{f"final_{k}": np.array(r["snaps"][n_ep]) for k, r in results.items()},
             **{f"Q_{k}": r["Q"] for k, r in results.items()})
    print("\n".join(S))


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        plot_only()
    else:
        main(quick="--quick" in sys.argv)
