# Handoff: Moss Court hyperparameter sweep, and next steps

Written for the Claude session on the other machine. Everything in `results/moss_sweep/` is
measured output from a cloud session on 2026-12-07. It never reached GitHub.

## What to do with this package

1. Copy `results/moss_sweep/` into the repo as `roof_navigation/results/moss_sweep/`.
   The folder `experiments/runs/` is git-ignored on `main`, which is why the results go under
   `results/`, next to `results/timed_training/`.
2. Commit it on a new branch and push.
3. To redraw the figures with the current `experiment_plots.py`: unpack `runs_raw.tar.gz` and
   `curves.csv.gz` into `experiments/runs/moss_sweep/` together with `config.json` and
   `groups.json`, then run `python experiments.py plot experiments/runs/moss_sweep`.
   The run IDs were computed before `random_phase` and `floor_bonus` existed, so a new
   `run` command with `moss_sweep.json` will train again rather than resume. `plot` reads the
   saved files and is not affected.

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

## How this fits INSIGHTS.md

- It supports insights 1, 3, 4 and 5 on a second map.
- It partly tests insight 6 (Dyna-Q+ and κ): on Moss Court κ=0.05 fails on every seed and κ=0
  works. INSIGHTS.md should say this, and that hyperparameters *were* tuned on Moss Court,
  only not on the larger maps.
- Teacher guidance helps Q-learning and SARSA but slows Dyna-Q and Dyna-Q+.

## Known flaw

The clock rows above are not evidence about waiting. With a fixed clock and a fixed start the
episode is deterministic, so the agent can memorise a timed route without seeing the clock.

## Next steps, in order

1. Commit and push `results/moss_sweep/` (above).
2. Run `experiments/clock_teacher.json` (random clock phase, all 10 phases evaluated,
   observe full/gate/none, teacher on/off, 5 methods, seeds 100–104). This is the experiment
   that answers the research question. It has never been run.
3. Optional: Dyna-Q+ on Cedar Atrium with smaller κ (0 and 0.0005), to test insight 6 directly.
4. Choose `observe` and `guide` from step 2, then run `experiments/final_evaluation.json`
   (seeds 200–209, Moss Court and Fern Gallery).
5. Update INSIGHTS.md with steps 1–4.
