| map | setting | value | method | seeds | reached roof | final trip (mean ± SD) | shortest | steps to first success (mean ± SD) | steps to optimal (mean ± SD) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| Moss Court | baseline |  | Expected SARSA | 10 | 10/10 | 30.8 ± 1.2 | 28.5 | 245K ± 25.8K (10) | 225K ± 0 (1) |
| Moss Court | baseline |  | Double Q-learning | 10 | 10/10 | 31.4 ± 1.2 | 28.5 | 432K ± 37.4K (10) | — |
| Moss Court | baseline |  | Monte Carlo control | 10 | 0/10 | 112.0 ± 0.0 | 28.5 | — | — |

Counts in parentheses are the seeds that reached that point within the budget. Budget: 1,500,000 real steps per run. A failed trip counts as the step allowance.
