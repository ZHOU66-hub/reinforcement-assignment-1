"""
Task 1: value iteration under the known market law (Sutton & Barto 4.4).

v_{k+1}(x) = max_{a in A(x)} E_Z[ U_alpha(y) + gamma v_k(Phi_G(y)) ],  y = x + a.Z,
from v_0 = 0, terminal values kept at 0, stopping when max_x |v_{k+1} - v_k| <= ETA.
The expectation is exact: all 2^d return vectors are enumerated in env.MarketMDP.

Outputs
  results/fig1_value_iteration.png, results/value_iteration.pdf   (Figure 1)
  results/task1_summary.md                                       (numbers quoted in the write-up)

Run:  python task1_value_iteration.py
"""
import numpy as np
import matplotlib.pyplot as plt

import env as envmod
from common import (ETA, TIE_TOL, C_SERIES, C_REF, C_TEXT, C_MUTED, C_SURF,
                    style_axes, save_figure, write_text, value_iteration, benchmark)


def main():
    E = envmod.load()
    i0, names = E.x0_idx, E.menu_names

    v_vi, pol_vi, tr_x0, tr_diff = value_iteration(E)
    K = len(tr_diff)
    bound = E.gamma * ETA / (1 - E.gamma)           # ||v_K - v*|| <= gamma*eta/(1-gamma)
    v_star, _ = benchmark(E)                        # PI benchmark, drawn as a reference line

    # ---------------- Figure 1
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 1.75), facecolor=C_SURF)
    ks = np.arange(len(tr_x0))
    a1.plot(ks, tr_x0, color=C_SERIES, lw=1.6)
    a1.axhline(v_star[i0], color=C_REF, lw=0.8, ls="--")
    a1.text(K, v_star[i0] - 0.4, f"PI benchmark {v_star[i0]:.6f}", ha="right", va="top",
            fontsize=7, color=C_TEXT)
    a1.set_xlabel("sweep $k$"); a1.set_ylabel(r"$v_k(x_0)$")
    style_axes(a1)
    err = np.abs(tr_x0 - v_star[i0])
    a2.semilogy(ks[err > 0], err[err > 0], color=C_SERIES, lw=1.6, label=r"$|v_k(x_0)-v^*(x_0)|$")
    a2.semilogy(np.arange(1, K + 1), tr_diff, color=C_REF, lw=0.9, ls="--", label=r"$\max_x|v_k-v_{k-1}|$")
    a2.axhline(ETA, color=C_MUTED, lw=0.7, ls=":")
    a2.text(2, ETA * 1.6, rf"$\eta=10^{{{int(np.log10(ETA))}}}$", fontsize=7, color=C_MUTED)
    a2.set_xlabel("sweep $k$"); a2.set_ylabel("error (log)")
    a2.legend(frameon=False, loc="upper right")
    style_axes(a2)
    save_figure(fig, "fig1_value_iteration.png", "value_iteration.pdf")

    # ---------------- summary
    S = ["# Task 1 - value iteration", "",
         f"- Model: d = {E.d} stocks, 2^{E.d} = {2**E.d} return vectors enumerated exactly; "
         f"{E.n_grid} grid states [{E.grid[0]:g}, {E.grid[-1]:g}], {E.n_actions} portfolios; "
         f"alpha = {E.alpha}, gamma = {E.gamma}.",
         f"- v_0 = 0; terminal values fixed at 0; synchronous sweeps over all grid states.",
         f"- Tolerance eta = {ETA:g}; stopped after K = {K} sweeps (last max-change {tr_diff[-1]:.2e}).",
         f"- Error bound ||v_K - v*||_inf <= gamma*eta/(1-gamma) = {bound:.2e}.",
         f"- Final v_K(x0) = {v_vi[i0]:.8f} at x0 = {E.x0:g}.",
         f"- Greedy portfolio at x0: {names[pol_vi[i0]]} (tie rule: lowest menu index within {TIE_TOL:g}).",
         f"- |v_K(x0) - v*(x0)| = {abs(v_vi[i0] - v_star[i0]):.2e} against the policy-iteration benchmark.",
         "", "## Greedy portfolio by wealth",
         " ".join(f"{E.grid[s]:g}:{names[pol_vi[s]]}" for s in range(E.n_grid))]
    write_text("task1_summary.md", S)
    print("\n".join(S[:9]))


if __name__ == "__main__":
    main()
