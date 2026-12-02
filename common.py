"""
Shared pieces for Tasks 1-3: dynamic-programming algorithms under the known law,
tie rules, numerical settings, and figure styling/saving.
"""
from __future__ import annotations

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results")     # PNG figures, tables, summaries, saved arrays
REPORT = os.path.join(ROOT, "report")       # vector figures included by report/report.tex

# ----------------------------------------------------------- numerical settings
ETA = 1e-8                    # Task 1: VI stops when max_x |v_{k+1}(x) - v_k(x)| <= ETA
TIE_TOL = 1e-10               # action values within TIE_TOL are treated as tied
INIT_ACTION = "defensive80"   # Task 2: initial policy (this portfolio at every wealth)

# ----------------------------------------------------------- figure styling
C_SERIES, C_REF = "#2a78d6", "#52514e"
C_TEXT, C_MUTED, C_GRID, C_SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "pdf.fonttype": 42})


def style_axes(ax):
    ax.set_facecolor(C_SURF)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(C_MUTED)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=C_MUTED)
    ax.grid(True, color=C_GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def save_figure(fig, png_name, pdf_name):
    """Save the same figure as results/<png_name> (300 dpi) and report/<pdf_name> (vector)."""
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(REPORT, exist_ok=True)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(RESULTS, png_name), dpi=300, facecolor=C_SURF)
    fig.savefig(os.path.join(REPORT, pdf_name), facecolor=C_SURF)
    plt.close(fig)


def write_text(name, lines):
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, name), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ----------------------------------------------------------- tie rules
def greedy_lowest_index(Q):
    """Among actions within TIE_TOL of the row maximum, take the lowest menu index.
    Infeasible actions must already be -inf in Q."""
    best = Q.max(axis=1, keepdims=True)
    return np.argmax(Q >= best - TIE_TOL, axis=1)


def greedy_keep_current(Q, current):
    """Policy-iteration improvement: keep the current portfolio if it is (within TIE_TOL)
    a maximiser, otherwise move to the lowest-index maximiser."""
    new = greedy_lowest_index(Q)
    keep = Q[np.arange(len(Q)), current] >= Q.max(axis=1) - TIE_TOL
    return np.where(keep, current, new)


# ----------------------------------------------------------- Task 1 algorithm
def value_iteration(E, eta=ETA, max_sweeps=100_000):
    """Synchronous VI from v_0 = 0 with terminal values fixed at 0.
    Returns final v, greedy policy, v_k(x0) trace (k = 0..K), max-change trace (k = 1..K)."""
    v = np.zeros(E.n_states)
    trace_x0, trace_diff = [v[E.x0_idx]], []
    for _ in range(max_sweeps):
        v_new = E.bellman_q(v).max(axis=1)
        v_new[E.n_grid:] = 0.0
        diff = np.max(np.abs(v_new - v)[: E.n_grid])
        v = v_new
        trace_x0.append(v[E.x0_idx]); trace_diff.append(diff)
        if diff <= eta:
            break
    policy = greedy_lowest_index(E.bellman_q(v)[: E.n_grid])
    return v, policy, np.array(trace_x0), np.array(trace_diff)


# ----------------------------------------------------------- Task 2 algorithm
def policy_iteration(E, init_policy, max_rounds=1000):
    """Exact evaluation (linear solve) + greedy improvement until the policy is unchanged.
    Returns the list of policies pi_0..pi_J and their value functions."""
    pi = np.array(init_policy)
    policies, values = [], []
    for _ in range(max_rounds):
        v = E.evaluate_policy(pi)
        policies.append(pi.copy()); values.append(v)
        pi_new = greedy_keep_current(E.bellman_q(v)[: E.n_grid], pi)
        if np.array_equal(pi_new, pi):
            break
        pi = pi_new
    return policies, values


def initial_policy(E):
    return np.full(E.n_grid, E.menu_names.index(INIT_ACTION))


def benchmark(E):
    """v* and pi* from converged policy iteration (the numerical benchmark)."""
    policies, values = policy_iteration(E, initial_policy(E))
    return values[-1], policies[-1]


def eval_residual(E, pi, v):
    """max_x |v(x) - (T_pi v)(x)|: accuracy of an exact policy evaluation."""
    Q = E.bellman_q(v)[: E.n_grid]
    return np.max(np.abs(Q[np.arange(E.n_grid), pi] - v[: E.n_grid]))
