"""
Binomial-market portfolio MDP with random horizon (MH6832 individual assignment).

State space  X = G ∪ {Low, High}. Indices: 0..n_grid-1 are grid points,
             LOW = n_grid, HIGH = n_grid + 1 (absorbing, value 0).
Action       index into the finite menu D; feasible at x iff b(a) <= x.
Transition   Y = x + a·Z ;  reward U_alpha(Y) (unprojected) ; X' = Phi_G(Y).

Two interfaces over ONE definition of the dynamics:
  * exact model  (Tasks 1-2, and exact evaluation of frozen policies in Task 3)
        R[s, a]      expected one-step reward  E[U_alpha(Y)]
        P[s, a, s']  transition probabilities onto all n_grid + 2 states
  * sampler      (Task 3 training: returns are SAMPLED, the law is not used)
        reset(), step(a)
"""
from __future__ import annotations

import itertools
import numpy as np

_TOL = 1e-9  # guards floating error in b(a) <= x and in the floor projection


class DesignError(ValueError):
    """Raised when a parameter violates a constraint from the assignment."""


class MarketMDP:
    # ------------------------------------------------------------------ setup
    def __init__(self, cfg: dict, build_model: bool = True):
        missing = [k for k, v in cfg.items() if v is None and k != "menu_names"]
        if missing:
            raise DesignError(f"config.py: still unset -> {', '.join(missing)}")

        self.d = int(cfg["d"])
        self.r_plus = np.asarray(cfg["r_plus"], float)
        self.r_minus = np.asarray(cfg["r_minus"], float)
        self.p = np.asarray(cfg["p"], float)
        self.L, self.H, self.x0 = float(cfg["L"]), float(cfg["H"]), float(cfg["x0"])
        self.grid = np.asarray(cfg["grid"], float)
        self.menu = np.atleast_2d(np.asarray(cfg["menu"], float))
        names = cfg.get("menu_names")
        self.menu_names = list(names) if names else [f"a{k}" for k in range(len(self.menu))]
        self.alpha, self.gamma = float(cfg["alpha"]), float(cfg["gamma"])
        self.seed = int(cfg["seed"])

        self.n_grid = len(self.grid)
        self.LOW, self.HIGH = self.n_grid, self.n_grid + 1
        self.n_states = self.n_grid + 2
        self.n_actions = len(self.menu)
        self.budget = self.menu.sum(axis=1)                       # b(a)

        self._validate_basic()
        # feasible[s, a]  for grid states s (terminal rows all False)
        self.feasible = np.zeros((self.n_states, self.n_actions), bool)
        self.feasible[: self.n_grid] = self.budget[None, :] <= self.grid[:, None] + _TOL
        self.x0_idx = int(np.flatnonzero(np.isclose(self.grid, self.x0))[0])

        # per-stock moments (independence => portfolio moments add up)
        self.mu = self.p * self.r_plus + (1 - self.p) * self.r_minus
        self.var = self.p * (1 - self.p) * (self.r_plus - self.r_minus) ** 2
        self.port_mean = self.menu @ self.mu
        self.port_var = (self.menu ** 2) @ self.var

        self.rng = np.random.default_rng(self.seed)
        self.R = self.P = None
        if build_model:
            self._build_model()
        self._validate_design()
        self.m_force = self._forced_exit_length()

    # -------------------------------------------------------------- utilities
    def U(self, y):
        return 1.0 - np.exp(-self.alpha * np.asarray(y, float))

    def project(self, y):
        """Phi_G: wealth -> state index (vectorised)."""
        y = np.asarray(y, float)
        idx = np.searchsorted(self.grid, y + _TOL, side="right") - 1
        idx = np.where(y < self.L - _TOL, self.LOW, idx)
        idx = np.where(y >= self.H - _TOL, self.HIGH, idx)
        return idx.astype(int)

    def actions(self, s: int) -> np.ndarray:
        """Indices of A(x) for state index s."""
        return np.flatnonzero(self.feasible[s])

    def is_terminal(self, s: int) -> bool:
        return s >= self.n_grid

    # ------------------------------------------------------ exact known law
    def _outcomes(self):
        """All 2^d return vectors with probabilities (exact enumeration)."""
        bits = np.array(list(itertools.product([0, 1], repeat=self.d)), dtype=bool)
        Z = np.where(bits, self.r_plus, self.r_minus)                 # (2^d, d)
        prob = np.prod(np.where(bits, self.p, 1 - self.p), axis=1)    # (2^d,)
        return Z, prob

    def _build_model(self):
        Z, prob = self._outcomes()
        gain = self.menu @ Z.T                                        # (n_a, 2^d)
        # compress each action's gain distribution to unique values
        self.gain_dist = []
        for k in range(self.n_actions):
            v, inv = np.unique(np.round(gain[k], 12), return_inverse=True)
            w = np.bincount(inv, weights=prob)
            self.gain_dist.append((v, w))

        R = np.zeros((self.n_states, self.n_actions))
        P = np.zeros((self.n_states, self.n_actions, self.n_states))
        for s in range(self.n_grid):
            x = self.grid[s]
            for a in self.actions(s):
                v, w = self.gain_dist[a]
                y = x + v
                R[s, a] = w @ self.U(y)
                np.add.at(P[s, a], self.project(y), w)
        self.R, self.P = R, P
        assert np.allclose(P[: self.n_grid].sum(-1)[self.feasible[: self.n_grid]], 1.0)

    def bellman_q(self, v: np.ndarray) -> np.ndarray:
        """Q[s,a] = E[U(Y) + gamma v(Phi(Y))]; terminal values forced to 0; infeasible = -inf."""
        v = np.array(v, float)
        v[self.n_grid:] = 0.0
        Q = self.R + self.gamma * self.P @ v
        return np.where(self.feasible, Q, -np.inf)

    def evaluate_policy(self, pi: np.ndarray) -> np.ndarray:
        """Exact v_pi for a (possibly stochastic) policy pi[s, a] (rows of grid states).
        Accepts a deterministic policy as an int array of action indices."""
        pi = np.asarray(pi)
        if pi.ndim == 1:
            M = np.zeros((self.n_states, self.n_actions))
            M[np.arange(self.n_grid), pi[: self.n_grid]] = 1.0
            pi = M
        pi = pi[: self.n_grid]
        if np.any(pi[~self.feasible[: self.n_grid]] > 0):
            raise ValueError("policy puts mass on infeasible actions")
        r_pi = (pi * self.R[: self.n_grid]).sum(1)
        P_pi = np.einsum("sa,sat->st", pi, self.P[: self.n_grid, :, : self.n_grid])
        v = np.zeros(self.n_states)
        v[: self.n_grid] = np.linalg.solve(np.eye(self.n_grid) - self.gamma * P_pi, r_pi)
        return v

    def _as_matrix(self, pi):
        pi = np.asarray(pi)
        if pi.ndim == 1:
            M = np.zeros((self.n_states, self.n_actions))
            M[np.arange(self.n_grid), pi[: self.n_grid]] = 1.0
            return M
        return pi

    def exit_stats(self, pi):
        """Exact, under the known law: expected weeks to exit E[tau] and P(exit High),
        per grid state, for policy pi."""
        pi = self._as_matrix(pi)[: self.n_grid]
        P = np.einsum("sa,sat->st", pi, self.P[: self.n_grid])
        A = np.eye(self.n_grid) - P[:, : self.n_grid]
        e_tau = np.linalg.solve(A, np.ones(self.n_grid))
        p_high = np.linalg.solve(A, P[:, self.HIGH])
        return e_tau, p_high

    def pilot(self, pi, n_episodes=1000, start=None, rng=None, max_steps=100_000):
        """Simulated pilot of episode lengths with SAMPLED returns.
        Returns dict(lengths, high_frac, low_frac, capped)."""
        pi = self._as_matrix(pi)
        rng = rng if rng is not None else np.random.default_rng(self.seed)
        lengths, ends = [], []
        for _ in range(n_episodes):
            s = self.reset(start, rng=rng); done = False
            while not done and self._t < max_steps:
                a = rng.choice(self.n_actions, p=pi[s])
                _, s, done, _ = self.step(a)
            lengths.append(self._t); ends.append(s)
        ends = np.array(ends)
        return dict(lengths=np.array(lengths), high_frac=np.mean(ends == self.HIGH),
                    low_frac=np.mean(ends == self.LOW), capped=np.mean(ends < self.n_grid))

    # ------------------------------------------------------- sampler (Task 3)
    def reset(self, s: int | None = None, rng=None) -> int:
        self._s = self.x0_idx if s is None else int(s)
        self._t, self._down_streak = 0, 0
        if rng is not None:
            self.rng = rng
        return self._s

    def sample_Z(self) -> np.ndarray:
        up = self.rng.random(self.d) < self.p
        return np.where(up, self.r_plus, self.r_minus)

    def step(self, a: int):
        """One week from the current state. Returns (reward, next_state, done, info)."""
        s = self._s
        if self.is_terminal(s):
            raise RuntimeError("episode already ended; call reset()")
        if not self.feasible[s, a]:
            raise ValueError(f"action {a} infeasible at x={self.grid[s]}")
        Z = self.sample_Z()
        y = self.grid[s] + self.menu[a] @ Z
        s_next = int(self.project(y))
        all_down = bool(np.all(Z < 0))
        self._down_streak = self._down_streak + 1 if all_down else 0
        self._t += 1
        done = self.is_terminal(s_next)
        # sanity: m consecutive all-down weeks must have forced Low
        assert done or self._down_streak < self.m_force
        self._s = s_next
        return float(self.U(y)), s_next, done, {"y": y, "t": self._t, "all_down": all_down}

    # ------------------------------------------------------------ validation
    def _validate_basic(self):
        e = []
        if self.d < 10:
            e.append(f"d={self.d} < 10")
        for nm, arr in (("r_plus", self.r_plus), ("r_minus", self.r_minus), ("p", self.p)):
            if arr.shape != (self.d,):
                e.append(f"{nm} has length {arr.size}, expected d={self.d}")
        if e:
            raise DesignError("; ".join(e))
        if not np.all(self.r_plus > 0):
            e.append("need r_plus > 0")
        if not np.all((self.r_minus > -1) & (self.r_minus < 0)):
            e.append("need r_minus in (-1, 0)")
        if not np.all((self.p > 0) & (self.p < 1)):
            e.append("need p in (0, 1)")
        if len(np.unique(self.p)) != self.d:
            e.append("p_i must be pairwise distinct")
        if not (0 < self.L < self.x0 < self.H):
            e.append("need 0 < L < x0 < H")
        g = self.grid
        if g.ndim != 1 or len(g) < 2 or not np.all(np.diff(g) > 0):
            e.append("grid must be strictly increasing")
        elif not np.isclose(g[0], self.L):
            e.append(f"grid[0]={g[0]} must equal L={self.L}")
        elif not g[-1] < self.H:
            e.append(f"grid max {g[-1]} must be < H={self.H}")
        if not np.any(np.isclose(g, self.x0)):
            e.append("x0 must be a grid point")
        if self.menu.shape[1] != self.d:
            e.append(f"menu rows must have length d={self.d}")
        elif np.any(self.menu < 0) or np.any(self.menu.sum(1) <= 0):
            e.append("menu vectors must be >= 0 and nonzero")
        elif self.budget.min() > self.L + _TOL:
            e.append(f"need min b(a) <= L; got {self.budget.min()}")
        if len(self.menu_names) != len(self.menu):
            e.append("MENU_NAMES length must match MENU")
        if not self.alpha > 0:
            e.append("alpha must be > 0")
        if not 0 < self.gamma < 1:
            e.append("gamma must be in (0, 1)")
        if e:
            raise DesignError("; ".join(e))

    def nontrivial_pairs(self):
        """(a, b) in A(x0) with E[a.Z] > E[b.Z] and Var(a.Z) > Var(b.Z)."""
        A0 = self.actions(self.x0_idx)
        return [(i, j) for i in A0 for j in A0
                if self.port_mean[i] > self.port_mean[j] + 1e-12
                and self.port_var[i] > self.port_var[j] + 1e-12]

    def high_reachable(self) -> bool:
        """BFS over positive-probability transitions from x0 under any admissible actions."""
        seen, frontier = {self.x0_idx}, [self.x0_idx]
        while frontier:
            s = frontier.pop()
            if s == self.HIGH:
                return True
            if self.is_terminal(s):
                continue
            for a in self.actions(s):
                if self.P is not None:
                    nxt = np.flatnonzero(self.P[s, a] > 0)
                else:  # only best/worst outcome needed for HIGH reachability
                    v = np.array([self.menu[a] @ self.r_minus, self.menu[a] @ self.r_plus])
                    nxt = self.project(self.grid[s] + v)
                for t in nxt:
                    if t not in seen:
                        seen.add(int(t)); frontier.append(int(t))
        return False

    def _validate_design(self):
        if not self.nontrivial_pairs():
            raise DesignError("menu is trivial: no a,b in A(x0) with higher mean AND higher variance")
        if not self.high_reachable():
            raise DesignError("High is not reachable from x0 under any admissible policy")

    def _forced_exit_length(self) -> int:
        """Smallest m such that m consecutive all-down weeks force exit to Low from ANY grid
        state under ANY policy. Each all-down week loses >= delta = min_a sum a_i |r_i^-| > 0,
        and flooring onto the grid never increases wealth."""
        delta = float((self.menu @ (-self.r_minus)).min())
        return int(np.floor((self.grid[-1] - self.L) / delta + _TOL)) + 1

    # ---------------------------------------------------------------- report
    def report(self) -> str:
        lines = ["=== Market ===",
                 f"d = {self.d}, outcomes enumerated = 2^{self.d} = {2 ** self.d}",
                 " i     r+       r-       p      E[Z_i]    sd(Z_i)"]
        for i in range(self.d):
            lines.append(f"{i:2d}  {self.r_plus[i]:+.4f}  {self.r_minus[i]:+.4f}  {self.p[i]:.3f}"
                         f"  {self.mu[i]:+.5f}  {np.sqrt(self.var[i]):.5f}")
        lines += ["", "=== Grid ===",
                  f"L={self.L}, H={self.H}, x0={self.x0} (index {self.x0_idx}), "
                  f"{self.n_grid} grid points [{self.grid[0]} .. {self.grid[-1]}]",
                  "", "=== Menu ===",
                  " k  name            b(a)     E[a.Z]    sd(a.Z)   feasible from x>="]
        for k in range(self.n_actions):
            lines.append(f"{k:2d}  {self.menu_names[k]:<14s} {self.budget[k]:7.2f}  "
                         f"{self.port_mean[k]:+8.4f}  {np.sqrt(self.port_var[k]):8.4f}   "
                         f"{self.grid[self.feasible[:self.n_grid, k]].min() if self.feasible[:, k].any() else '-'}")
        pairs = self.nontrivial_pairs()
        i, j = max(pairs, key=lambda ij: self.port_mean[ij[0]] - self.port_mean[ij[1]])
        lines += ["", "=== Checks ===",
                  f"|A(x0)| = {len(self.actions(self.x0_idx))}",
                  f"nontrivial pairs at x0: {len(pairs)}; e.g. a={self.menu_names[i]} vs b={self.menu_names[j]}: "
                  f"E {self.port_mean[i]:+.4f} > {self.port_mean[j]:+.4f}, "
                  f"Var {self.port_var[i]:.4f} > {self.port_var[j]:.4f}",
                  f"High reachable from x0: {self.high_reachable()}",
                  f"forced-exit length m (consecutive all-down weeks): {self.m_force}",
                  f"alpha={self.alpha}, gamma={self.gamma}, value bound 1/(1-gamma)={1/(1-self.gamma):.3f}",
                  f"U(L)={self.U(self.L):.4f}, U(x0)={self.U(self.x0):.4f}, U(H)={self.U(self.H):.4f}",
                  f"model: R{None if self.R is None else self.R.shape}, "
                  f"P{None if self.P is None else self.P.shape}, seed={self.seed}"]
        return "\n".join(lines)


def load() -> MarketMDP:
    import config
    return MarketMDP(config.build())


if __name__ == "__main__":
    print(load().report())
