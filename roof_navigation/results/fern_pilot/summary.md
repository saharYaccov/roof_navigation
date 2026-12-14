| map | setting | value | method | seeds | reached roof | final trip (mean ± SD) | shortest | steps to first success (mean ± SD) | steps to optimal (mean ± SD) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| Fern Gallery | baseline |  | Q-learning | 1 | 1/1 | 88.5 ± 0.0 | 85.5 | 4.4M ± 0 (1) | — |
| Fern Gallery | baseline |  | SARSA | 1 | 1/1 | 85.5 ± 0.0 | 85.5 | 5.4M ± 0 (1) | 7.4M ± 0 (1) |
| Fern Gallery | baseline |  | Dyna-Q | 1 | 1/1 | 85.5 ± 0.0 | 85.5 | 500K ± 0 (1) | 1M ± 0 (1) |
| Fern Gallery | baseline |  | Dyna-Q+ | 1 | 0/1 | 131.5 ± 0.0 | 85.5 | 1.6M ± 0 (1) | — |
| Fern Gallery | baseline |  | Experience Replay Q | 1 | 1/1 | 85.5 ± 0.0 | 85.5 | 1.2M ± 0 (1) | 9.7M ± 0 (1) |

Counts in parentheses are the seeds that reached that point within the budget. Budget: 10,000,000 real steps per run. A failed trip counts as the step allowance.
