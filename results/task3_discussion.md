# Task 3: captions and discussion (numbers from `python tasks3.py`, seed 2603914)

## Figure 3 caption
**Figure 3.** First-visit MC control trained on sampled returns, 300,000 episodes per run, q̂₀ = 0 and lowest-index tie rule. The gap v*(x₀) − v_{πₙ}(x₀) at x₀ = 100 is plotted against training episodes n (log–log, 17 checkpoints; n = 0 drawn at 1). Each frozen πₙ is evaluated exactly under the known law. Exploring starts (blue) is evaluated greedy. The ε = 0.05 (orange) and ε = 0.25 (green) runs keep their exploration (solid); dashed lines show their greedy part only. gₙ(x₀) at the first and last checkpoints: ES defensive80 → balanced80; ε = 0.05 defensive80 → balanced80; ε = 0.25 defensive80 → balanced80. Final gaps: 0.202 (ES), 0.218 (ε = 0.05), 0.653 (ε = 0.25).

## Effect of ε
- An ε-greedy policy can never reach v*. Even when its greedy part equals π*, exploration costs **0.116** (ε = 0.05) or **0.598** (ε = 0.25) at x₀, computed exactly from the ε-greedy version of π*.
- **ε = 0.25** ends at 0.653, just above its floor of 0.598. Almost all of its remaining gap is the cost of exploring.
- **ε = 0.05** ends at 0.218 against a floor of 0.116, so about half its gap is still estimation error.
- **Trade-off:** more exploration gives better estimates for portfolios the agent seldom chooses. As a result, the greedy part of the ε = 0.25 run is *better* (gap 0.052) than that of ε = 0.05 (0.094). Larger ε learns a better policy but behaves worse while it explores.

## Effect of the training budget
- For n ≲ 300 every curve is noisy and often worse than the starting policy (defensive80 everywhere, gap 0.70–1.18 depending on ε). With q̂₀ = 0, a few noisy episode returns are enough to switch the greedy choice.
- From about 10³ episodes the gaps shrink steadily but slowly. Monte Carlo error falls roughly like 1/√N(x, a).
- After 300k episodes each run still differs from π* at 23–27 of the 80 wealth levels. In Q* the best two portfolios are separated by as little as 1e‑4 (quality80 vs balanced80 between $91 and $97), far below the Monte Carlo noise in the estimated returns. These wrong choices are individually cheap, but together they make up the remaining 0.2 gap.
- Exploring starts spreads its starts over all 320 feasible (x, a) pairs, so it collects only about 900 visits each for volatile100 and concentrated100 at x₀, against about 12,700 for ε = 0.05. Its advantage is that it is evaluated greedy, with no exploration cost.

## Table 2 (20,000 fresh episodes each from x₀, separate test seed streams)
| policy (from x₀) | Low exit | High exit | mean weeks ± s.e. | median | 95th pct | exact E[τ] | exact P(High) |
|---|---|---|---|---|---|---|---|
| final ES policy (greedy) | 0.0367 | 0.9634 | 127.2 ± 0.6 | 102 | 306 | 127.3 | 0.9634 |
| final ε = 0.05 policy (with exploration) | 0.0495 | 0.9505 | 134.8 ± 0.7 | 106 | 337 | 134.1 | 0.9524 |
| optimal π* (exact reference) | 0.0463 | 0.9537 | – | – | – | 166.4 | 0.9537 |

The simulated fractions and mean lengths agree with the exact values to within sampling error.

## Relating a portfolio choice to the outcomes
- Between $97 and $109, π* holds **balanced80**, the lowest-variance portfolio (mean +$0.18/week, sd $0.70).
- At many of those wealth levels the ES policy holds **quality80** instead (higher mean +$0.30, sd $0.87).
- The extra drift pushes wealth up faster. Compared with π*, the ES policy exits at High *more* often (96.3% vs 95.4%) and exits at Low less often (3.7% vs 4.6%).
- But its episodes are about 39 weeks shorter on average (127 vs 166). Utility is collected every week until exit, so fewer weeks means less total utility, and that costs 0.20 in value.
- The ε = 0.05 policy's random trades sometimes put it in volatile100 or concentrated100, which explains its higher Low-exit rate (5.0%).
