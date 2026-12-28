#!/bin/zsh
cd -- "${0:A:h}" || exit 1
for interpreter in "./.venv/bin/python" "$HOME/PycharmProjects/.venv/bin/python3" "python3"; do
    if "$interpreter" -c 'import sys; assert sys.version_info >= (3, 11)' 2>/dev/null; then
        exec "$interpreter" -B -m training.auto_train --all-models "${1:-auto_train.json}"
    fi
done
echo 'Python 3.11 or newer is required.'
exit 1
