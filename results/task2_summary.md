# Task 2 - policy iteration

- Initial policy: 'defensive80' at every wealth (feasible everywhere: b = 80 <= L = 90).
- Evaluation: exact linear solve (I - gamma P_pi) v = r_pi under the known law; residual max|v - T_pi v| = 3.6e-15 at the final policy.
- Improvement: greedy w.r.t. Q_pi; keep the current portfolio if within 1e-10 of the max.
- Converged after 2 improvement rounds; states changed per round: [80, 9].
- v_pi_j(x0): j=0: 16.217128, j=1: 16.908438, j=2: 16.919440
- Benchmark v*(x0) = 16.91944033; optimal portfolio at x0: balanced80.

## Agreement with Task 1
- max_x |v_VI(x) - v*(x)| = 1.56e-07 (VI bound 1.90e-07: within).
- Greedy portfolios differ at 0 of 80 states.
- Closest call: x = 96.75, 'quality80' beats 'balanced80' by 9.92e-05 in Q* (far above the VI error bound, so no tie-induced differences).

## Optimal portfolio by wealth
90:quality80 90.25:quality80 90.5:quality80 90.75:quality80 91:quality80 91.25:balanced80 91.5:quality80 91.75:quality80 92:quality80 92.25:quality80 92.5:quality80 92.75:quality80 93:quality80 93.25:quality80 93.5:quality80 93.75:quality80 94:quality80 94.25:quality80 94.5:quality80 94.75:quality80 95:quality80 95.25:quality80 95.5:quality80 95.75:quality80 96:quality80 96.25:quality80 96.5:quality80 96.75:quality80 97:balanced80 97.25:balanced80 97.5:balanced80 97.75:balanced80 98:balanced80 98.25:balanced80 98.5:balanced80 98.75:balanced80 99:balanced80 99.25:balanced80 99.5:balanced80 99.75:balanced80 100:balanced80 100.25:balanced80 100.5:balanced80 100.75:balanced80 101:balanced80 101.25:balanced80 101.5:balanced80 101.75:balanced80 102:balanced80 102.25:balanced80 102.5:balanced80 102.75:balanced80 103:balanced80 103.25:balanced80 103.5:balanced80 103.75:balanced80 104:balanced80 104.25:balanced80 104.5:balanced80 104.75:balanced80 105:balanced80 105.25:balanced80 105.5:balanced80 105.75:balanced80 106:balanced80 106.25:balanced80 106.5:balanced80 106.75:balanced80 107:balanced80 107.25:balanced80 107.5:balanced80 107.75:balanced80 108:balanced80 108.25:balanced80 108.5:balanced80 108.75:balanced80 109:balanced80 109.25:defensive80 109.5:volatile100 109.75:volatile100

## Table 1
| wealth x | PI round 0 | PI round 1 | PI round 2 | VI greedy | v*(x) | |v_VI - v*| |
|---|---|---|---|---|---|---|
| 90 | defensive80 | quality80 | quality80 | quality80 | 5.898361 | 4.4e-08 |
| 92.75 | defensive80 | balanced80 | quality80 | quality80 | 14.788881 | 1.4e-07 |
| 95 | defensive80 | quality80 | quality80 | quality80 | 16.462443 | 1.5e-07 |
| 96.75 | defensive80 | balanced80 | quality80 | quality80 | 16.852287 | 1.5e-07 |
| 97.5 | defensive80 | balanced80 | balanced80 | balanced80 | 16.924405 | 1.5e-07 |
| 100 | defensive80 | balanced80 | balanced80 | balanced80 | 16.919440 | 1.3e-07 |
| 105 | defensive80 | balanced80 | balanced80 | balanced80 | 15.187376 | 6.1e-08 |
| 109 | defensive80 | balanced80 | balanced80 | balanced80 | 7.560978 | 1.7e-08 |
| 109.25 | defensive80 | volatile100 | defensive80 | defensive80 | 6.894509 | 1.5e-08 |
| 109.5 | defensive80 | volatile100 | volatile100 | volatile100 | 6.072298 | 1.6e-08 |
| 109.75 | defensive80 | volatile100 | volatile100 | volatile100 | 5.805890 | 1.5e-08 |

`*` = VI greedy differs from the final PI portfolio.
