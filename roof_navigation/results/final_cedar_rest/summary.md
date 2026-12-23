| map | setting | value | method | seeds | reached roof | final trip (mean ± SD) | shortest | steps to first success (mean ± SD) | steps to optimal (mean ± SD) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| Cedar Atrium | baseline |  | Experience Replay Q | 5 | 5/5 | 184.1 ± 0.9 | 183.5 | 12.2M ± 1.27M (5) | 31.8M ± 24.1M (3) |
| Cedar Atrium | baseline |  | SARSA | 5 | 0/5 | 262.5 ± 54.4 | 183.5 | 66M ± 7.68M (5) | — |
| Cedar Atrium | baseline |  | Expected SARSA | 5 | 2/5 | 204.0 ± 16.2 | 183.5 | 64.8M ± 7.14M (5) | — |
| Cedar Atrium | baseline |  | Dyna-Q+ | 5 | 0/5 | 448.0 ± 0.0 | 183.5 | — | — |
| Cedar Atrium | baseline |  | Double Q-learning | 5 | 0/5 | 448.0 ± 0.0 | 183.5 | — | — |
| Cedar Atrium | baseline |  | Monte Carlo control | 5 | 0/5 | 448.0 ± 0.0 | 183.5 | — | — |

Counts in parentheses are the seeds that reached that point within the budget. Budget: 80,000,000 real steps per run. A failed trip counts as the step allowance.
