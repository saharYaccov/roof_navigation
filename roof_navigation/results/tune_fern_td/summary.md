| map | setting | value | method | seeds | reached roof | final trip (mean ± SD) | shortest | steps to first success (mean ± SD) | steps to optimal (mean ± SD) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| Fern Gallery | learning rate α | 0.1 | Q-learning | 5 | 3/5 | 115.7 ± 14.5 | 85.5 | 8.4M ± 794K (5) | — |
| Fern Gallery | learning rate α | 0.1 | SARSA | 5 | 0/5 | 184.9 ± 43.4 | 85.5 | 8.67M ± 580K (3) | — |
| Fern Gallery | learning rate α | 0.2 | Q-learning | 5 | 5/5 | 87.9 ± 2.5 | 85.5 | 4.46M ± 311K (5) | 8.6M ± 212K (2) |
| Fern Gallery | learning rate α | 0.2 | SARSA | 5 | 5/5 | 89.3 ± 2.3 | 85.5 | 4.71M ± 503K (5) | 7.4M ± 0 (1) |
| Fern Gallery | learning rate α | 0.5 | Q-learning | 5 | 5/5 | 87.5 ± 2.4 | 85.5 | 1.88M ± 75.8K (5) | 5.35M ± 4.17M (2) |
| Fern Gallery | learning rate α | 0.5 | SARSA | 5 | 5/5 | 86.9 ± 1.3 | 85.5 | 2.12M ± 390K (5) | 5.05M ± 2.71M (4) |
| Fern Gallery | learning rate α | 0.8 | Q-learning | 5 | 5/5 | 88.6 ± 4.3 | 85.5 | 1.52M ± 152K (5) | 5.92M ± 896K (3) |
| Fern Gallery | learning rate α | 0.8 | SARSA | 5 | 5/5 | 104.7 ± 5.0 | 85.5 | 1.79M ± 139K (5) | — |
| Fern Gallery | initial ε | 0.1 | Q-learning | 5 | 5/5 | 88.1 ± 3.1 | 85.5 | 4.45M ± 362K (5) | 6.42M ± 1.59M (2) |
| Fern Gallery | initial ε | 0.1 | SARSA | 5 | 5/5 | 88.1 ± 2.7 | 85.5 | 4.58M ± 239K (5) | 6.8M ± 0 (1) |
| Fern Gallery | initial ε | 0.3 | Q-learning | 5 | 5/5 | 87.9 ± 2.5 | 85.5 | 4.46M ± 311K (5) | 8.6M ± 212K (2) |
| Fern Gallery | initial ε | 0.3 | SARSA | 5 | 5/5 | 89.3 ± 2.3 | 85.5 | 4.71M ± 503K (5) | 7.4M ± 0 (1) |
| Fern Gallery | initial ε | 0.5 | Q-learning | 5 | 5/5 | 88.7 ± 2.3 | 85.5 | 4.39M ± 435K (5) | 5.65M ± 0 (1) |
| Fern Gallery | initial ε | 0.5 | SARSA | 5 | 5/5 | 87.9 ± 2.5 | 85.5 | 4.21M ± 455K (5) | 6.5M ± 0 (1) |

Counts in parentheses are the seeds that reached that point within the budget. Budget: 10,000,000 real steps per run. A failed trip counts as the step allowance.
