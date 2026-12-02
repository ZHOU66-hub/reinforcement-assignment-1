# Task 3 summary

## Set-up
- Training uses SAMPLED returns only (independent Bernoulli draws per stock and week); the known law is used only to evaluate frozen policies and for v*.
- Seeds: master 2603914; numpy SeedSequence(2603914).spawn(5) -> streams 0-2 train ES / eps=0.05 / eps=0.25, streams 3-4 test.
- q_hat_0 = 0 for every run; tie rule = lowest menu index among maximisers, so the initial greedy policy is 'defensive80' at every wealth.
- ES start distribution: uniform over all 320 feasible (x, a) pairs (prob 0.00313 each). eps-greedy runs start at x0 = 100.
- Budget: 300000 episodes per run; checkpoints n = [0, 10, 20, 40, 79, 156, 311, 618, 1228, 2442, 4856, 9655, 19197, 38168, 75888, 150885, 300000].
- Episodes run to exit; m = 16 consecutive all-down weeks force Low, so tau < inf a.s.; safety cap 50000 steps was hit 0x (ES), 0x (eps=0.05), 0x (eps=0.25).
- Evaluation of frozen pi_n: exact linear solve from x0 under the known law; ES uses the greedy policy, eps runs keep their exploration.

## Training runs
| run | time (s) | mean training episode length | final gap | final gap of greedy part | g_n(x0) first -> last | states agreeing with pi* |
|---|---|---|---|---|---|---|
| ES | 46 | 89.3 | 0.20185 | 0.20185 | defensive80 -> balanced80 | 53/80 |
| eps=0.05 | 55 | 126.7 | 0.21804 | 0.09405 | defensive80 -> balanced80 | 57/80 |
| eps=0.25 | 50 | 112.4 | 0.65256 | 0.05222 | defensive80 -> balanced80 | 57/80 |

## Gap at every checkpoint (v*(x0) - v_pi_n(x0))
| n | ES | eps=0.05 | eps=0.25 |
|---|---|---|---|
| 0 | 0.70231 (defensive80) | 0.80319 (defensive80) | 1.17704 (defensive80) |
| 10 | 0.68313 (defensive80) | 1.24556 (defensive80) | 1.83992 (quality80) |
| 20 | 0.78336 (defensive80) | 1.11906 (quality80) | 2.00735 (quality80) |
| 40 | 1.13556 (concentrated100) | 0.75823 (balanced80) | 2.18027 (concentrated100) |
| 79 | 1.29757 (balanced80) | 0.84447 (quality80) | 1.86505 (concentrated100) |
| 156 | 1.17071 (balanced80) | 1.04530 (quality80) | 1.59778 (defensive80) |
| 311 | 1.35329 (defensive80) | 1.12497 (quality80) | 1.06516 (defensive80) |
| 618 | 0.97335 (defensive80) | 0.72007 (balanced80) | 1.18430 (defensive80) |
| 1228 | 0.85379 (defensive80) | 0.65216 (balanced80) | 0.90667 (defensive80) |
| 2442 | 0.81807 (defensive80) | 0.59942 (balanced80) | 0.88019 (defensive80) |
| 4856 | 0.77308 (defensive80) | 0.45665 (balanced80) | 0.90488 (defensive80) |
| 9655 | 0.48368 (defensive80) | 0.43419 (balanced80) | 0.87639 (defensive80) |
| 19197 | 0.37120 (defensive80) | 0.40302 (balanced80) | 0.80506 (defensive80) |
| 38168 | 0.40058 (quality80) | 0.28377 (balanced80) | 0.72840 (balanced80) |
| 75888 | 0.29482 (balanced80) | 0.28074 (balanced80) | 0.68378 (balanced80) |
| 150885 | 0.23714 (balanced80) | 0.25522 (balanced80) | 0.67266 (balanced80) |
| 300000 | 0.20185 (balanced80) | 0.21804 (balanced80) | 0.65256 (balanced80) |

## Table 2
| policy (from x0) | episodes | Low exit | High exit | mean weeks ± s.e. | median | 95th pct | exact E[tau] | exact P(High) |
|---|---|---|---|---|---|---|---|---|
| ES (greedy) | 20000 | 0.0367 | 0.9634 | 127.2 ± 0.6 | 102 | 306 | 127.3 | 0.9634 |
| eps=0.05 (with exploration) | 20000 | 0.0495 | 0.9505 | 134.8 ± 0.7 | 106 | 337 | 134.1 | 0.9524 |
| optimal pi* (reference, exact only) | - | 0.0463 | 0.9537 | - | - | - | 166.4 | 0.9537 |

## Final policies by wealth
- pi*: 90:qual 90.25:qual 90.5:qual 90.75:qual 91:qual 91.25:bala 91.5:qual 91.75:qual 92:qual 92.25:qual 92.5:qual 92.75:qual 93:qual 93.25:qual 93.5:qual 93.75:qual 94:qual 94.25:qual 94.5:qual 94.75:qual 95:qual 95.25:qual 95.5:qual 95.75:qual 96:qual 96.25:qual 96.5:qual 96.75:qual 97:bala 97.25:bala 97.5:bala 97.75:bala 98:bala 98.25:bala 98.5:bala 98.75:bala 99:bala 99.25:bala 99.5:bala 99.75:bala 100:bala 100.25:bala 100.5:bala 100.75:bala 101:bala 101.25:bala 101.5:bala 101.75:bala 102:bala 102.25:bala 102.5:bala 102.75:bala 103:bala 103.25:bala 103.5:bala 103.75:bala 104:bala 104.25:bala 104.5:bala 104.75:bala 105:bala 105.25:bala 105.5:bala 105.75:bala 106:bala 106.25:bala 106.5:bala 106.75:bala 107:bala 107.25:bala 107.5:bala 107.75:bala 108:bala 108.25:bala 108.5:bala 108.75:bala 109:bala 109.25:defe 109.5:vola 109.75:vola
- ES: 90:qual 90.25:qual 90.5:qual 90.75:qual 91:qual 91.25:bala 91.5:qual 91.75:bala 92:qual 92.25:qual 92.5:bala 92.75:qual 93:bala 93.25:qual 93.5:bala 93.75:qual 94:qual 94.25:qual 94.5:qual 94.75:qual 95:bala 95.25:bala 95.5:qual 95.75:bala 96:qual 96.25:qual 96.5:qual 96.75:bala 97:qual 97.25:qual 97.5:qual 97.75:bala 98:qual 98.25:qual 98.5:bala 98.75:qual 99:bala 99.25:bala 99.5:bala 99.75:defe 100:bala 100.25:qual 100.5:bala 100.75:defe 101:bala 101.25:bala 101.5:defe 101.75:qual 102:bala 102.25:bala 102.5:defe 102.75:bala 103:bala 103.25:bala 103.5:qual 103.75:bala 104:bala 104.25:qual 104.5:bala 104.75:defe 105:qual 105.25:defe 105.5:bala 105.75:bala 106:bala 106.25:bala 106.5:bala 106.75:bala 107:bala 107.25:bala 107.5:bala 107.75:bala 108:bala 108.25:bala 108.5:bala 108.75:defe 109:qual 109.25:defe 109.5:vola 109.75:vola
- eps=0.05: 90:defe 90.25:qual 90.5:defe 90.75:defe 91:bala 91.25:bala 91.5:qual 91.75:qual 92:bala 92.25:defe 92.5:bala 92.75:qual 93:qual 93.25:bala 93.5:qual 93.75:bala 94:defe 94.25:qual 94.5:qual 94.75:qual 95:qual 95.25:qual 95.5:qual 95.75:defe 96:qual 96.25:bala 96.5:qual 96.75:qual 97:defe 97.25:bala 97.5:bala 97.75:bala 98:bala 98.25:bala 98.5:qual 98.75:bala 99:bala 99.25:qual 99.5:defe 99.75:qual 100:bala 100.25:bala 100.5:defe 100.75:bala 101:defe 101.25:bala 101.5:bala 101.75:defe 102:bala 102.25:bala 102.5:qual 102.75:defe 103:bala 103.25:bala 103.5:defe 103.75:bala 104:bala 104.25:bala 104.5:bala 104.75:bala 105:bala 105.25:bala 105.5:bala 105.75:bala 106:bala 106.25:bala 106.5:bala 106.75:bala 107:bala 107.25:bala 107.5:bala 107.75:bala 108:bala 108.25:bala 108.5:bala 108.75:bala 109:bala 109.25:defe 109.5:vola 109.75:vola
- eps=0.25: 90:defe 90.25:qual 90.5:defe 90.75:qual 91:bala 91.25:bala 91.5:qual 91.75:qual 92:qual 92.25:defe 92.5:bala 92.75:qual 93:bala 93.25:bala 93.5:qual 93.75:qual 94:bala 94.25:defe 94.5:defe 94.75:qual 95:qual 95.25:defe 95.5:bala 95.75:bala 96:bala 96.25:bala 96.5:defe 96.75:bala 97:bala 97.25:bala 97.5:bala 97.75:defe 98:bala 98.25:bala 98.5:bala 98.75:bala 99:bala 99.25:bala 99.5:defe 99.75:bala 100:bala 100.25:qual 100.5:bala 100.75:bala 101:bala 101.25:defe 101.5:defe 101.75:bala 102:bala 102.25:bala 102.5:bala 102.75:bala 103:bala 103.25:bala 103.5:bala 103.75:bala 104:bala 104.25:bala 104.5:bala 104.75:bala 105:bala 105.25:bala 105.5:bala 105.75:bala 106:bala 106.25:bala 106.5:bala 106.75:defe 107:bala 107.25:bala 107.5:bala 107.75:bala 108:bala 108.25:bala 108.5:bala 108.75:bala 109:bala 109.25:defe 109.5:vola 109.75:vola

## Visit counts N(x0, a) at the end of training
- ES: defensive80=9472, balanced80=94686, quality80=12490, volatile100=873, concentrated100=979
- eps=0.05: defensive80=12588, balanced80=295773, quality80=13195, volatile100=12841, concentrated100=12724
- eps=0.25: defensive80=66836, balanced80=259948, quality80=49971, volatile100=50476, concentrated100=50221
