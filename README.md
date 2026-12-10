# Roof Navigation — sonexaII

A 3D navigation simulator and reinforcement learning project. sonexaII explores multi-floor buildings, timed staircases, traps, lava, and the Gods' Cube rotating map. The project includes five maps, an interactive Gradio app, saved demonstration policies, training tools, and experiment documentation.

## Live demo

[Open Roof Navigation on Hugging Face](https://huggingface.co/spaces/sahar-yaccov/roof-navigation)

## Run locally

See [`roof_navigation/README.md`](roof_navigation/README.md) for setup and gameplay instructions. Quick start on macOS or Linux:

```bash
cd roof_navigation
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py --open-browser
```

On Windows, create and activate the environment with `py -3 -m venv .venv` and `.venv\\Scripts\\Activate.ps1`, then install the same requirements and run `python app.py --open-browser`.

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
