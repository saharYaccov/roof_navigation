| map | setting | value | method | seeds | reached roof | final trip (mean ± SD) | shortest | steps to first success (mean ± SD) | steps to optimal (mean ± SD) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| Fern Gallery | baseline |  | Q-learning | 10 | 10/10 | 87.2 ± 2.2 | 85.5 | 5M ± 365K (10) | 5.57M ± 153K (3) |
| Fern Gallery | baseline |  | SARSA | 10 | 9/10 | 88.8 ± 4.4 | 85.5 | 5.06M ± 830K (10) | 6.75M ± 70.7K (2) |
| Fern Gallery | baseline |  | Dyna-Q | 10 | 10/10 | 85.5 ± 0.0 | 85.5 | 690K ± 242K (10) | 1.25M ± 706K (10) |
| Fern Gallery | baseline |  | Dyna-Q+ | 10 | 1/10 | 162.2 ± 33.5 | 85.5 | 1.48M ± 641K (10) | — |
| Fern Gallery | baseline |  | Experience Replay Q | 10 | 10/10 | 86.3 ± 1.1 | 85.5 | 1.15M ± 135K (10) | 3.2M ± 2.01M (6) |

Counts in parentheses are the seeds that reached that point within the budget. Budget: 10,000,000 real steps per run. A failed trip counts as the step allowance.
