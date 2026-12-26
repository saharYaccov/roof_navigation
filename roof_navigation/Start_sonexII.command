#!/bin/zsh
# Double-click to install what is missing and open the app.
cd -- "${0:A:h}" || exit 1
if ! command -v python3 >/dev/null; then
    echo 'Install Python 3.13 from https://www.python.org/downloads/ and run this launcher again.'
    exit 1
fi
exec python3 start.py "$@"
