| map | setting | value | method | seeds | reached roof | final trip (mean ± SD) | shortest | steps to first success (mean ± SD) | steps to optimal (mean ± SD) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| Moss Court | baseline |  | Q-learning | 10 | 10/10 | 30.3 ± 1.0 | 28.5 | 232K ± 23.7K (10) | 225K ± 0 (1) |
| Moss Court | baseline |  | SARSA | 10 | 10/10 | 30.0 ± 0.7 | 28.5 | 252K ± 21.9K (10) | 250K ± 0 (1) |
| Moss Court | baseline |  | Dyna-Q | 10 | 10/10 | 29.9 ± 1.5 | 28.5 | 42.5K ± 12.1K (10) | 188K ± 275K (4) |
| Moss Court | baseline |  | Dyna-Q+ | 10 | 10/10 | 28.6 ± 0.1 | 28.5 | 37.5K ± 13.2K (10) | 57.5K ± 12.1K (10) |
| Moss Court | baseline |  | Experience Replay Q | 10 | 10/10 | 29.6 ± 1.3 | 28.5 | 50K ± 0 (10) | 425K ± 588K (4) |

Counts in parentheses are the seeds that reached that point within the budget. Budget: 1,500,000 real steps per run. A failed trip counts as the step allowance.
