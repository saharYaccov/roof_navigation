| map | setting | value | method | seeds | reached roof | final trip (mean ± SD) | shortest | steps to first success (mean ± SD) | steps to optimal (mean ± SD) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| Moss Court | clock in the Q-table key | full clock | Q-learning | 5 | 5/5 | 31.1 ± 2.1 | 28.5 | 223K ± 16K (5) | 220K ± 0 (1) |
| Moss Court | clock in the Q-table key | full clock | SARSA | 5 | 5/5 | 29.3 ± 1.3 | 28.5 | 218K ± 19.2K (5) | 232K ± 10.4K (3) |
| Moss Court | clock in the Q-table key | full clock | Dyna-Q | 5 | 5/5 | 29.3 ± 1.3 | 28.5 | 29K ± 8.22K (5) | 143K ± 175K (3) |
| Moss Court | clock in the Q-table key | full clock | Dyna-Q+ | 5 | 5/5 | 28.5 ± 0.0 | 28.5 | 33K ± 10.4K (5) | 46K ± 5.48K (5) |
| Moss Court | clock in the Q-table key | full clock | Experience Replay Q | 5 | 5/5 | 31.1 ± 1.8 | 28.5 | 46K ± 2.24K (5) | 45K ± 0 (1) |
| Moss Court | clock in the Q-table key | open/closed only | Q-learning | 5 | 5/5 | 28.7 ± 0.2 | 28.5 | 65K ± 5K (5) | 140K ± 39.4K (4) |
| Moss Court | clock in the Q-table key | open/closed only | SARSA | 5 | 5/5 | 28.5 ± 0.0 | 28.5 | 64K ± 6.52K (5) | 95K ± 42K (5) |
| Moss Court | clock in the Q-table key | open/closed only | Dyna-Q | 5 | 5/5 | 28.5 ± 0.0 | 28.5 | 12K ± 2.74K (5) | 16K ± 2.24K (5) |
| Moss Court | clock in the Q-table key | open/closed only | Dyna-Q+ | 5 | 5/5 | 29.7 ± 2.7 | 28.5 | 15K ± 0 (5) | 25K ± 6.12K (5) |
| Moss Court | clock in the Q-table key | open/closed only | Experience Replay Q | 5 | 5/5 | 28.5 ± 0.0 | 28.5 | 13K ± 2.74K (5) | 18K ± 4.47K (5) |
| Moss Court | clock in the Q-table key | no clock | Q-learning | 5 | 5/5 | 28.5 ± 0.0 | 28.5 | 40K ± 0 (5) | 40K ± 0 (5) |
| Moss Court | clock in the Q-table key | no clock | SARSA | 5 | 5/5 | 28.5 ± 0.0 | 28.5 | 40K ± 3.54K (5) | 40K ± 3.54K (5) |
| Moss Court | clock in the Q-table key | no clock | Dyna-Q | 5 | 5/5 | 28.5 ± 0.0 | 28.5 | 8K ± 2.74K (5) | 11K ± 5.48K (5) |
| Moss Court | clock in the Q-table key | no clock | Dyna-Q+ | 5 | 3/5 | 61.9 ± 45.7 | 28.5 | 14K ± 2.24K (5) | 14K ± 2.24K (5) |
| Moss Court | clock in the Q-table key | no clock | Experience Replay Q | 5 | 5/5 | 28.5 ± 0.0 | 28.5 | 10K ± 0 (5) | 13K ± 6.71K (5) |
| Moss Court | teacher guidance | pure RL | Q-learning | 5 | 5/5 | 31.1 ± 2.1 | 28.5 | 223K ± 16K (5) | 220K ± 0 (1) |
| Moss Court | teacher guidance | pure RL | SARSA | 5 | 5/5 | 29.3 ± 1.3 | 28.5 | 218K ± 19.2K (5) | 232K ± 10.4K (3) |
| Moss Court | teacher guidance | pure RL | Dyna-Q | 5 | 5/5 | 29.3 ± 1.3 | 28.5 | 29K ± 8.22K (5) | 143K ± 175K (3) |
| Moss Court | teacher guidance | pure RL | Dyna-Q+ | 5 | 5/5 | 28.5 ± 0.0 | 28.5 | 33K ± 10.4K (5) | 46K ± 5.48K (5) |
| Moss Court | teacher guidance | pure RL | Experience Replay Q | 5 | 5/5 | 31.1 ± 1.8 | 28.5 | 46K ± 2.24K (5) | 45K ± 0 (1) |
| Moss Court | teacher guidance | with teacher | Q-learning | 5 | 5/5 | 28.5 ± 0.0 | 28.5 | 113K ± 20.8K (5) | 164K ± 22.5K (5) |
| Moss Court | teacher guidance | with teacher | SARSA | 5 | 4/5 | 30.5 ± 3.4 | 28.5 | 107K ± 13.5K (5) | 212K ± 15.2K (5) |
| Moss Court | teacher guidance | with teacher | Dyna-Q | 5 | 5/5 | 28.5 ± 0.0 | 28.5 | 63K ± 4.47K (5) | 68K ± 2.74K (5) |
| Moss Court | teacher guidance | with teacher | Dyna-Q+ | 5 | 5/5 | 28.7 ± 0.2 | 28.5 | 71K ± 5.48K (5) | 76K ± 2.24K (5) |
| Moss Court | teacher guidance | with teacher | Experience Replay Q | 5 | 5/5 | 28.5 ± 0.0 | 28.5 | 70K ± 9.35K (5) | 80K ± 7.91K (5) |

Counts in parentheses are the seeds that reached that point within the budget. Budget: 400,000 real steps per run. A failed trip counts as the step allowance.
