#!/bin/zsh
set -u
cd -- "${0:A:h}" || exit 1
for interpreter in "./.venv/bin/python" "python3"; do
    if "$interpreter" -c 'from importlib.metadata import version; assert version("gradio").split(".")[0] == "6"; import matplotlib' >/dev/null 2>&1; then
        exec "$interpreter" -B app.py --open-browser
    fi
done
echo 'Install the dependencies in requirements.txt (see README.md), then run this launcher again.'
exit 1
