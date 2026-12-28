"""Playable methods. Search is used internally to label forest examples and evaluate paths."""

RL_LABELS = {
    "Q": "Q-learning",
    "Dyna": "Dyna-Q",
    "Plus": "Dyna-Q+",
    "Sarsa": "SARSA",
    "Expected": "Expected SARSA",
    "Double": "Double Q-learning",
    "MC": "Monte Carlo control",
    "ReplayQ": "Experience Replay Q",
    "MCTS": "Monte Carlo Tree Search",
}
RL_NAMES = tuple(RL_LABELS)
SUPERVISED_LABELS = {"Forest": "Random Forest", "Neural": "Next-action Neural Network"}
NAMES = {**RL_LABELS, **SUPERVISED_LABELS}
PLANNERS = ("Dyna", "Plus", "ReplayQ")
