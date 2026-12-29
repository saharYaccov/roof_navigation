# Moss Court hyperparameter sweep (E2 in the report)

This folder holds the measured results of the sweep, run on 2026-12-07.

## The experiment

- Map: Moss Court. Methods: Q-learning, SARSA, Dyna-Q, Dyna-Q+.
- Seeds 100–104 for every setting. Budget: 400,000 real steps per run. Evaluation every 5,000 steps.
- No teacher (`guide=false`) unless swept. Fixed stair clock: every episode starts in the same
  phase. Shortest route: 30 steps. Step allowance: 112.
- 335 distinct runs. Sweeps vary one setting at a time from the defaults
  (α=0.2, γ=0.97, ε 0.30→0.05 over 30K, n=10, κ=0.002, initial Q=0).

## Results (mean training steps until the greedy policy first reaches the roof)

| Setting | Q-learning | SARSA | Dyna-Q | Dyna-Q+ |
|---|---|---|---|---|
| Defaults | 218K | 202K | 26K | 24K |
| α = 0.05 | 0/5 reached | 0/5 at end | 60K | 74K |
| α = 0.5 | 95K | 94K | 16K | 17K |
| n = 0 / 5 / 20 / 50 | — | — | 218K / 32K / 16K / 14K | 218K / 48K / 17K / 11K |
| κ = 0 / 0.01 / 0.05 | — | — | — | 23K / 4 of 5 at end / 0 of 5 |
| Teacher on | 118K | 146K | 63K | 63K |
| Stair interval 10 | 1/5 at end | 0/5 at end | 37K, 5/5 | 50K, 5/5 |
| Clock: open/closed only | 65K | 64K | 12K | 15K |
| Clock: none | 40K | 39K | 11K | 1 of 5 at end |

γ (0.9–0.99), initial ε (0.1–0.3) and initial Q (0 vs −33.3) had small effects.
Full table with SD: `results/moss_sweep/summary.md`.

## Main findings

- The learning rate α and the number of planning steps n matter most. Q-learning and SARSA
  gain the most from a higher α.
- A large exploration bonus stops Dyna-Q+: κ = 0.05 fails on every seed, while κ = 0 works.
- The teacher helps Q-learning and SARSA but slows Dyna-Q and Dyna-Q+.

## Limitation

The clock rows above are not evidence about waiting. With a fixed clock and a fixed start the
episode is deterministic, so the agent can memorise a timed route without seeing the clock.
The clock is therefore tested separately with a random clock phase (`results/clock_teacher/`).
The tuning is repeated on a larger map in `results/tune_fern_td/` and `results/tune_fern_dyna/`.

## Drawing the figure again

Run `python report_figures.py` from the inner `roof_navigation` folder. It draws the report
figure of the sweep from the files here, without training. The experiments page does the same:
choose E2 and open the saved results.
