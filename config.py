"""
YOUR design choices for the MH6832 binomial-market MDP.

The constraints the assignment imposes are written next to each field;
env.MarketMDP checks all of them on construction and names any that fail.

Run:   python env.py
It prints a design report (market stats, menu risk/return, the nontrivial
pair, reachability of High, forced-exit length m, model size).
"""
import numpy as np

# ---------------------------------------------------------------------------
# Market: d >= 10 stocks, weekly return Z_i = r_plus[i] w.p. p[i], else r_minus[i]
# ---------------------------------------------------------------------------
D_STOCKS = 13            # d >= 10; exact enumeration = 2^13 = 8192 outcomes (cheap)

SEED = 2603914           # master seed: generates the market below; later tasks spawn from it

# Stock parameters are DRAWN from SEED, calibrated to realistic weekly equity moments.
# Each stock i gets a target weekly mean mu_i, weekly sd sigma_i and up-probability p_i;
# the two-point law matching them is
#     r_i^+ = mu_i + sigma_i * sqrt((1-p_i)/p_i),   r_i^- = mu_i - sigma_i * sqrt(p_i/(1-p_i)).
# Bounds (weekly; annualised with 52 weeks in brackets):
MU_BOUNDS = (0.0005, 0.0040)     # mean     0.05%-0.40%   (~2.6%-23% p.a.)
SIGMA_BOUNDS = (0.015, 0.050)    # sd       1.5%-5.0%     (~11%-36% p.a.)
P_BOUNDS = (0.45, 0.60)          # P(up week)
DECIMALS = 4                     # rounding of r+, r-; p rounded to 3 dp


def generate_market(d, seed=SEED):
    """Draw (r_plus, r_minus, p) for d stocks from `seed`. Constraints guaranteed:
    r+ > 0, r- in (-1, 0), p in (0, 1) pairwise distinct (redrawn until distinct after rounding)."""
    rng = np.random.default_rng(seed)
    while True:
        mu = rng.uniform(*MU_BOUNDS, size=d)
        sigma = rng.uniform(*SIGMA_BOUNDS, size=d)
        p = np.round(rng.uniform(*P_BOUNDS, size=d), 3)
        if len(np.unique(p)) == d:
            break
    r_plus = np.round(mu + sigma * np.sqrt((1 - p) / p), DECIMALS)
    r_minus = np.round(mu - sigma * np.sqrt(p / (1 - p)), DECIMALS)
    assert np.all(r_plus > 0) and np.all((r_minus > -1) & (r_minus < 0))
    return r_plus.tolist(), r_minus.tolist(), p.tolist()


if D_STOCKS is not None:
    R_PLUS, R_MINUS, P_UP = generate_market(D_STOCKS)
else:
    R_PLUS = R_MINUS = P_UP = None

# ---------------------------------------------------------------------------
# Wealth grid G = {g_0 < ... < g_{m-1}} with g_0 = L, g_{m-1} < H, x0 in G
# ---------------------------------------------------------------------------
# $100 start, exit band +/-10%; quarter-dollar grid {90, 90.25, ..., 109.75} = 80 states.
# Pilot findings (see README / env.exit_stats):
#  * a whole-dollar grid floors away ~$0.50/week, more than the best portfolio's mean
#    gain ($0.40/week), so High was essentially unreachable in practice (P(High) ~ 0);
#  * step 0.25 cuts that bias to ~$0.125/week, and the optimal policy now exits High
#    with probability ~0.95; 80 states keeps Task-3 state-action coverage manageable.
L = 90.0
H = 110.0
X0 = 100.0
GRID = None
GRID_STEP = 0.25

# ---------------------------------------------------------------------------
# Portfolio menu D: finite set of dollar-allocation vectors a in [0,inf)^d, a != 0
#   - need min_a b(a) <= L  (so every grid state has a feasible action)
#   - need a, b in A(x0) with E[a.Z] > E[b.Z] and Var(a.Z) > Var(b.Z)
# Each row is one portfolio (length d). Name them for readable tables/captions.
# ---------------------------------------------------------------------------
# Stock indices below refer to the seed-2603914 draw with d = 13:
#   lowest sd:        8, 5, 3        highest Sharpe (mu/sd):  5, 8, 7
#   highest sd:       9, 4, 1        all 13 for equal weight
def _alloc(dollars, stocks):
    a = np.zeros(D_STOCKS)
    a[list(stocks)] = dollars / len(stocks)
    return a.tolist()

MENU = [
    _alloc(80.0,  [8, 5, 3]),            # defensive: low-vol stocks   (min budget 80 <= L)
    # (a $40 version let the agent "park": its gains are mostly floored away, so the
    #  cumulative-utility optimum sat still and episodes ran ~340+ weeks on average)
    _alloc(80.0,  range(D_STOCKS)),      # balanced: equal weight, diversified
    _alloc(80.0,  [5, 8, 7]),            # quality: best mean per unit risk
    _alloc(100.0, [9, 4, 1]),            # volatile: high variance, mediocre mean
    _alloc(100.0, [5]),                  # concentrated: all-in on the highest-mean stock
]
MENU_NAMES = ["defensive80", "balanced80", "quality80", "volatile100", "concentrated100"]

# ---------------------------------------------------------------------------
# Objective
# ---------------------------------------------------------------------------
# alpha * x0 = 2: moderate relative risk aversion at the start; U(80)=0.80, U(100)=0.86, U(120)=0.91
ALPHA = 0.02
# effective horizon 1/(1-gamma) = 20 weeks
GAMMA = 0.95


def build():
    """Collect the values above into the dict consumed by env.MarketMDP."""
    grid = GRID
    if grid is None and GRID_STEP is not None and L is not None and H is not None:
        n = int(np.floor((H - L) / GRID_STEP - 1e-12)) + 1
        grid = [L + k * GRID_STEP for k in range(n)]
        grid = [g for g in grid if g < H]
    return dict(
        d=D_STOCKS, r_plus=R_PLUS, r_minus=R_MINUS, p=P_UP,
        L=L, H=H, x0=X0, grid=grid,
        menu=MENU, menu_names=MENU_NAMES,
        alpha=ALPHA, gamma=GAMMA, seed=SEED,
    )
