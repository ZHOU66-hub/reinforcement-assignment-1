# Task 1 - value iteration

- Model: d = 13 stocks, 2^13 = 8192 return vectors enumerated exactly; 80 grid states [90, 109.75], 5 portfolios; alpha = 0.02, gamma = 0.95.
- v_0 = 0; terminal values fixed at 0; synchronous sweeps over all grid states.
- Tolerance eta = 1e-08; stopped after K = 319 sweeps (last max-change 9.53e-09).
- Error bound ||v_K - v*||_inf <= gamma*eta/(1-gamma) = 1.90e-07.
- Final v_K(x0) = 16.91944020 at x0 = 100.
- Greedy portfolio at x0: balanced80 (tie rule: lowest menu index within 1e-10).
- |v_K(x0) - v*(x0)| = 1.28e-07 against the policy-iteration benchmark.

## Greedy portfolio by wealth
90:quality80 90.25:quality80 90.5:quality80 90.75:quality80 91:quality80 91.25:balanced80 91.5:quality80 91.75:quality80 92:quality80 92.25:quality80 92.5:quality80 92.75:quality80 93:quality80 93.25:quality80 93.5:quality80 93.75:quality80 94:quality80 94.25:quality80 94.5:quality80 94.75:quality80 95:quality80 95.25:quality80 95.5:quality80 95.75:quality80 96:quality80 96.25:quality80 96.5:quality80 96.75:quality80 97:balanced80 97.25:balanced80 97.5:balanced80 97.75:balanced80 98:balanced80 98.25:balanced80 98.5:balanced80 98.75:balanced80 99:balanced80 99.25:balanced80 99.5:balanced80 99.75:balanced80 100:balanced80 100.25:balanced80 100.5:balanced80 100.75:balanced80 101:balanced80 101.25:balanced80 101.5:balanced80 101.75:balanced80 102:balanced80 102.25:balanced80 102.5:balanced80 102.75:balanced80 103:balanced80 103.25:balanced80 103.5:balanced80 103.75:balanced80 104:balanced80 104.25:balanced80 104.5:balanced80 104.75:balanced80 105:balanced80 105.25:balanced80 105.5:balanced80 105.75:balanced80 106:balanced80 106.25:balanced80 106.5:balanced80 106.75:balanced80 107:balanced80 107.25:balanced80 107.5:balanced80 107.75:balanced80 108:balanced80 108.25:balanced80 108.5:balanced80 108.75:balanced80 109:balanced80 109.25:defensive80 109.5:volatile100 109.75:volatile100
