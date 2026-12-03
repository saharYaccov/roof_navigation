# Roof Navigation · sonexaII

Can an agent learn when to wait for the stairs? In this reinforcement learning project, sonexaII starts on the ground floor of a building and must reach a flag on the roof. The first four maps use four floors and staircases that close and reopen together. The fifth map is a moving three-layer cube. The agent can walk north, south, east or west, take the stairs up or down, or wait one turn.

The Python app includes trained policies for all five maps. Open the standalone [HTML replay](building_heatmap.html) in a browser for a recorded demonstration of the original four maps, or run the Gradio app to play, train models and compare their decisions. The interface is in Hebrew. A [Hebrew user guide](docs/README.he.md) covers the controls.

![The agent on the ground floor of Moss Court, with all four floors and the active floor plan visible](assets/sonexII_preview.gif)

## Run locally

Use Python 3.11 or newer. The project was tested with Python 3.14.3 on macOS. Open the folder containing `app.py` in PyCharm or a terminal. Install the pinned [dependencies](requirements.txt) once.

**macOS or Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py --open-browser
```

**Windows PowerShell**

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py --open-browser
```

The terminal prints the local address. Keep the terminal open during the session and press Ctrl+C to stop the server. In PyCharm, select the project’s `.venv` interpreter and run `app.py` with the parameter `--open-browser`. On macOS you can also double-click `Start_sonexII.command` after installing the dependencies.

## Play a first game

1. Select **Moss Court** and **Q-learning** from the map and model lists.
2. Select **משחק אמיתי** (real game) and press **התחלת משחק** (start game). Watch the floor plan as the agent waits for the red stairs to open and climbs towards the green flag.
3. At the finish, inspect the step count, elapsed time and full action chart. A successful scored game earns two points. A failed or abandoned scored game costs two points.

| Map | Floor size | Navigation challenge |
| --- | --- | --- |
| Moss Court | 8 × 8 | Corridors and one upward staircase on each floor below the roof |
| Fern Gallery | 16 × 16 | Boxes block direct routes |
| Cedar Atrium | 32 × 32 | Purple trap tiles drop the agent from L2 to L1 |
| Olympus Citadel | 64 × 64 | Orange lava tiles open on the third entry. A fall from L0 ends the game |
| Gods’ Cube | 8 × 8 | Three layers with moving tiles and a limited number of steps on the roof |

The default clock on the original four maps starts with five closed turns, followed by five open turns. On Cedar Atrium and Olympus Citadel, the optional random clock draws a new duration of four to eight turns at each change.

### Play Gods’ Cube

Select **5 · Gods' Cube**, **Random Forest**, **משחק אמיתי** (real game) and **התחלת משחק** (start game). Every fifth action triggers the layer where the agent lands. Layer 1 turns clockwise and then counterclockwise, carrying the agent and the stairs. On layer 2, either 14 or 18 distinct pairs of tiles swap with layer 1. The stairs stay open. On layer 3, the farthest corner is row 1, column 8, ten walking steps from the landing. Rows and columns start at 1.

The policy table shows the roof budget **E**. On first arrival, E becomes half the number of actions taken on the two lower layers, rounded down. The table then shows the fixed allowance and how many roof actions remain. The animation pauses play during each transformation.

## Train and evaluate

The nine reinforcement learning methods are Q-learning, Dyna-Q, Dyna-Q+, SARSA, Expected SARSA, Double Q-learning, Monte Carlo control, Experience Replay Q and Monte Carlo Tree Search. Two supervised models predict the next action from route demonstrations, a Random Forest and a neural network with five hidden layers.

In the app, open **אימון אוטומטי מקובץ JSON** (automatic training) and press **התחלת אימון אוטומטי**. The progress bar tracks the RL jobs, neural training and final games. All eleven policies play the same map with the same stair settings and seed. The final table records each outcome, step count and elapsed time. The matching game table uses ✓ for a pass and ✗ for a failure.

To run the same family evaluation from a terminal, use the project interpreter. For example, on macOS or Linux:

```bash
.venv/bin/python auto_train.py --all-models auto_train.json
```

The supplied [configuration](auto_train.json) selects Moss Court, seed 7 and a budget of 40,000 environment steps per RL model. A successful convergence check can end training early. The family run trains the RL models and the neural network and evaluates the bundled Random Forest alongside them. To train only the configured RL method, omit `--all-models`. Compatible automatic runs resume from local checkpoints in `auto_runs/`.

To rebuild the [cube policies and their measured outcomes](models/cube_policies.json), run `python train_policies.py --cube --seed 7 --steps 2500`. For resumable automatic cube training, set `building` to `"Gods' Cube"`, `stair_interval` to `5` and `random_stairs` to `false` in the configuration.

## Recorded results

The [bundled policy evaluation](results/post_training_results.tsv) contains one measured game per model per map, with seed 7 and a fixed five-turn stair interval. These counts describe the 44 games on the four original maps.

| Map | Reached the roof | Failed |
| --- | ---: | ---: |
| Moss Court | 11 | 0 |
| Fern Gallery | 11 | 0 |
| Cedar Atrium | 7 | 4 |
| Olympus Citadel | 4 | 7 |

In the separate [Gods’ Cube evaluation](models/cube_policies.json), the bundled Random Forest reached the flag in 30 steps and Monte Carlo Tree Search in 48. The other nine policies used their step allowance. These results apply to seed 7 and the current cube layout.

The [automatic training comparisons](results/automatic_comparisons.tsv) contain 271 recorded model outcomes from 28 saved comparison reports. Use the source report identifier to group rows from the same run. The record type distinguishes older evaluations from the later final-test protocol. Each row includes the map, seed, stair settings, training budget, steps and measured elapsed time. Timings depend on the machine and run.

The [original course report](results/course_report.txt.gz) is a losslessly compressed UTF-8 text file. The full per-update ZIP is generated locally. To rebuild the course experiment, run `train_policies.py --seed 7 --steps 80000` with the project interpreter. This rewrites the bundled course policy and HTML replay and creates `results/course_report.txt` and `results/course_training_records.zip`. Restart the app to see downloads for the regenerated files.

## Repository layout

| Location | Contents |
| --- | --- |
| [app.py](app.py) | Gradio interface for training, real games and replay |
| [building.py](building.py), [navigation.py](navigation.py) | Map rules, state transitions and frozen-policy execution |
| [rl_agent.py](rl_agent.py), [mcts.py](mcts.py), [neural_policy.py](neural_policy.py) | Learning and action-selection algorithms |
| [auto_train.py](auto_train.py), [train_policies.py](train_policies.py) | Resumable training and course experiment entry points |
| [models/](models/) | Portable trained policies used for the first game |
| [results/](results/) | Recorded evaluations and the course report |
| [assets/](assets/) | Project preview and the chart-download script |
| [docs/](docs/) | Hebrew operating guide, terminal commands and original design notes |
| [tests/](tests/) | Tests for map rules, model behavior, training and result synchronization |

Each installation creates its own `mission_history.sqlite3`, `auto_runs/` and `experiment_history/` as needed. The [.gitignore](.gitignore) keeps those local files, virtual environments and IDE settings out of version control.

## Run the tests

From the repository root, run the following with the project interpreter:

```bash
python -m unittest discover -s tests -v
```
