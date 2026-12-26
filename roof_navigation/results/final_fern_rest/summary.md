| map | setting | value | method | seeds | reached roof | final trip (mean ± SD) | shortest | steps to first success (mean ± SD) | steps to optimal (mean ± SD) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| Fern Gallery | baseline |  | Expected SARSA | 10 | 10/10 | 87.1 ± 2.2 | 85.5 | 5.18M ± 503K (10) | 6.45M ± 265K (4) |
| Fern Gallery | baseline |  | Double Q-learning | 10 | 10/10 | 93.6 ± 3.3 | 85.5 | 8.61M ± 563K (10) | — |
| Fern Gallery | baseline |  | Monte Carlo control | 10 | 0/10 | 224.0 ± 0.0 | 85.5 | — | — |

Counts in parentheses are the seeds that reached that point within the budget. Budget: 10,000,000 real steps per run. A failed trip counts as the step allowance.
