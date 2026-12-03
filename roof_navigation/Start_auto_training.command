#!/bin/zsh
cd -- "${0:A:h}" || exit 1
for interpreter in "./.venv/bin/python" "python3"; do
    if "$interpreter" -c 'import numpy, orjson, sklearn' 2>/dev/null; then
        exec "$interpreter" -B auto_train.py --all-models "${1:-auto_train.json}"
    fi
done
echo 'Install the dependencies in requirements.txt first (see README.md).'
exit 1
