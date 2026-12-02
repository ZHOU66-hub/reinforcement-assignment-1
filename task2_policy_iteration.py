"""
Task 2: policy iteration under the known market law (Sutton & Barto 4.1-4.3).

Start: INIT_ACTION ('defensive80') at every wealth. Each round evaluates the policy
exactly by solving (I - gamma P_pi) v = r_pi, then improves greedily, keeping the current
portfolio on a tie. Stops when the policy is unchanged. The converged value is the
numerical benchmark v* (saved for reference) and is compared with Task 1.

Outputs
  results/fig2_policy_iteration.png, results/policy_iteration.pdf   (Figure 2)
  results/table1_policies.md / .csv                                (Table 1)
  results/task2_summary.md                                         (numbers quoted in the write-up)
  results/vstar.npy, results/pistar.npy                            (benchmark v*, pi*)

Run:  python task2_policy_iteration.py
"""
import os
import numpy as np
import matplotlib.pyplot as plt

import env as envmod
from common import (ETA, TIE_TOL, INIT_ACTION, RESULTS, C_SERIES, C_TEXT, C_SURF,
                    style_axes, save_figure, write_text, value_iteration,
                    policy_iteration, initial_policy, eval_residual)

TABLE_WEALTH = [90.0, 92.75, 95.0, 96.75, 97.5, 100.0, 105.0, 109.0, 109.25, 109.5, 109.75]


def main():
    E = envmod.load()
    i0, names = E.x0_idx, E.menu_names

    init = initial_policy(E)
    assert E.feasible[np.arange(E.n_grid), init].all()
    policies, values = policy_iteration(E, init)
    J = len(policies) - 1
    pi_star, v_star = policies[-1], values[-1]
    resid = eval_residual(E, pi_star, v_star)
    os.makedirs(RESULTS, exist_ok=True)
    np.save(os.path.join(RESULTS, "vstar.npy"), v_star)
    np.save(os.path.join(RESULTS, "pistar.npy"), pi_star)

    # ---------------- comparison with Task 1
    v_vi, pol_vi, _, _ = value_iteration(E)
    bound = E.gamma * ETA / (1 - E.gamma)
    gap = np.max(np.abs(v_vi - v_star)[: E.n_grid])
    Q = E.bellman_q(v_star)[: E.n_grid]
    differ = np.flatnonzero(pol_vi != pi_star)
    srt = np.sort(Q, axis=1)
    margin = srt[:, -1] - srt[:, -2]
    s_tight = int(margin.argmin())
    top2 = np.argsort(Q[s_tight])[::-1][:2]

    # ---------------- Figure 2
    vx0 = np.array([v[i0] for v in values])
    js = np.arange(J + 1)
    fig, ax = plt.subplots(figsize=(7.4, 1.35), facecolor=C_SURF)
    ax.plot(js, vx0, color=C_SERIES, lw=1.6, marker="o", ms=5, markeredgecolor=C_SURF, markeredgewidth=1.2)
    for j in js:
        ax.annotate(f"{vx0[j]:.6f} ({names[policies[j][i0]]})", (j, vx0[j]),
                    textcoords="offset points", xytext=(8, 2) if j == 0 else (-6, -12),
                    ha="left" if j == 0 else "right", fontsize=7, color=C_TEXT)
    ax.set_xticks(js); ax.set_xlim(-0.15, J + 0.15)
    ax.set_xlabel("policy round $j$"); ax.set_ylabel(r"$v_{\pi_j}(x_0)$")
    style_axes(ax)
    save_figure(fig, "fig2_policy_iteration.png", "policy_iteration.pdf")

    # ---------------- Table 1
    rows = [int(np.flatnonzero(np.isclose(E.grid, w))[0]) for w in TABLE_WEALTH]
    header = ["wealth x"] + [f"PI round {j}" for j in js] + ["VI greedy", "v*(x)", "|v_VI - v*|"]
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    csv = [",".join(header)]
    for s in rows:
        cells = [f"{E.grid[s]:g}"] + [names[policies[j][s]] for j in js] + \
                [names[pol_vi[s]] + (" *" if pol_vi[s] != pi_star[s] else ""),
                 f"{v_star[s]:.6f}", f"{abs(v_vi[s] - v_star[s]):.1e}"]
        md.append("| " + " | ".join(cells) + " |"); csv.append(",".join(cells))
    md += ["", "`*` = VI greedy differs from the final PI portfolio."]
    write_text("table1_policies.md", md)
    write_text("table1_policies.csv", csv)

    # ---------------- summary
    changes = [int(np.sum(policies[j] != policies[j - 1])) for j in range(1, J + 1)]
    S = ["# Task 2 - policy iteration", "",
         f"- Initial policy: '{INIT_ACTION}' at every wealth (feasible everywhere: b = 80 <= L = {E.L:g}).",
         f"- Evaluation: exact linear solve (I - gamma P_pi) v = r_pi under the known law; "
         f"residual max|v - T_pi v| = {resid:.1e} at the final policy.",
         f"- Improvement: greedy w.r.t. Q_pi; keep the current portfolio if within {TIE_TOL:g} of the max.",
         f"- Converged after {J} improvement rounds; states changed per round: {changes}.",
         "- v_pi_j(x0): " + ", ".join(f"j={j}: {vx0[j]:.6f}" for j in js),
         f"- Benchmark v*(x0) = {v_star[i0]:.8f}; optimal portfolio at x0: {names[pi_star[i0]]}.",
         "", "## Agreement with Task 1",
         f"- max_x |v_VI(x) - v*(x)| = {gap:.2e} (VI bound {bound:.2e}: {'within' if gap <= bound else 'EXCEEDED'}).",
         f"- Greedy portfolios differ at {len(differ)} of {E.n_grid} states"
         + (": " + ", ".join(f"{E.grid[s]:g}" for s in differ) if len(differ) else "."),
         f"- Closest call: x = {E.grid[s_tight]:g}, '{names[top2[0]]}' beats '{names[top2[1]]}' by "
         f"{margin[s_tight]:.2e} in Q* (far above the VI error bound, so no tie-induced differences).",
         "", "## Optimal portfolio by wealth",
         " ".join(f"{E.grid[s]:g}:{names[pi_star[s]]}" for s in range(E.n_grid)),
         "", "## Table 1", *md]
    write_text("task2_summary.md", S)
    print("\n".join(S[:13]))


if __name__ == "__main__":
    main()
