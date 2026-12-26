# Roof Navigation — sonexaII

A 3D navigation simulator and reinforcement learning project. sonexaII explores multi-floor buildings, timed staircases, traps, lava, and the Gods' Cube rotating map. The project includes five maps, an interactive Gradio app, saved demonstration policies, training tools, and experiment documentation.

## Live demo

[Open Roof Navigation on Hugging Face](https://huggingface.co/spaces/sahar-yaccov/roof-navigation)

## Run locally

Python 3.11 to 3.14 is required (3.13 recommended; the pinned packages do not support 3.15 yet).

```bash
cd roof_navigation
python3 start.py    # Windows: py start.py
```

The first run creates `.venv`, installs `requirements.txt` and opens the browser. Later runs open the app at once. See [`roof_navigation/README.md`](roof_navigation/README.md) for manual setup and gameplay instructions.

Training outputs and local game history are generated at runtime and are intentionally excluded from the source repository. The demonstration policy files are included.

## Project

- [Application and source](roof_navigation/)
- [Detailed Hebrew documentation](roof_navigation/README.md)
- [Experiment notes](roof_navigation/docs/EXPERIMENTS_HE.md)
- [Tests](roof_navigation/tests/)

Created by Sahar & Daniel.

<p align="center">
  <a href="https://huggingface.co/spaces/sahar-yaccov/roof-navigation">
    <img src="Image/roof_navigation_banner.png" alt="Roof Navigation simulator" width="100%" />
  </a>
</p>
