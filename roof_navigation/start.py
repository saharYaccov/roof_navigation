"""Install what is missing and open the app. Works on Windows, macOS and Linux:

    python start.py          (macOS and Linux: python3 start.py)

The first run creates .venv in this folder and installs requirements.txt into it (internet needed, a few
minutes). Later runs open the app at once. Extra arguments go to app.py, for example --port 7870.
This file uses only the standard library and old syntax, so that an old Python can still explain what is wrong.
"""

import glob
import hashlib
import os
import subprocess
import sys

OLDEST, NEWEST = (3, 11), (3, 14)  # the versions the packages in requirements.txt are built for
ROOT = os.path.dirname(os.path.abspath(__file__))
VENV = os.path.join(ROOT, ".venv")
PYTHON = (
    os.path.join(VENV, "Scripts", "python.exe") if os.name == "nt" else os.path.join(VENV, "bin", "python")
)
REQUIREMENTS = os.path.join(ROOT, "requirements.txt")
STAMP = os.path.join(VENV, "installed_requirements.txt")


def version(command):
    """(major, minor) of a Python command, or None when it does not run."""
    try:
        text = subprocess.check_output(
            command + ["-c", "import sys; print(*sys.version_info[:2])"],
            stderr=subprocess.DEVNULL,
            timeout=30,
        )
        return tuple(int(part) for part in text.split())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def supported(found):
    return found is not None and OLDEST <= found <= NEWEST


def find_python():
    """The current Python when it fits, otherwise another one installed on this computer."""
    if supported(sys.version_info[:2]):
        return [sys.executable]
    for minor in range(NEWEST[1], OLDEST[1] - 1, -1):
        name = "3.%d" % minor
        commands = (
            [["py", "-" + name]]
            if os.name == "nt"
            else [["python" + name]]
            + [
                [path]
                for path in (
                    glob.glob("/opt/homebrew/bin/python" + name)
                    + glob.glob("/usr/local/bin/python" + name)
                    + glob.glob("/Library/Frameworks/Python.framework/Versions/%s/bin/python3" % name)
                )
            ]
        )
        for command in commands:
            if supported(version(command)):
                return command
    raise SystemExit(
        "This project needs Python %d.%d to %d.%d, and this is Python %d.%d.\n"
        "Install Python 3.13 from https://www.python.org/downloads/ and run start.py again."
        % (OLDEST + NEWEST + tuple(sys.version_info[:2]))
    )


def prepare():
    """Create the environment and install the packages, only when something is missing or changed."""
    if os.path.isdir(VENV):
        if not supported(version([PYTHON])):
            raise SystemExit(
                "The folder %s does not work on this computer (it may come from another one).\n"
                "Delete it and run start.py again." % VENV
            )
    else:
        print("First run: creating the environment...", flush=True)
        if subprocess.call(find_python() + ["-m", "venv", VENV]):
            raise SystemExit(
                "Could not create the environment. On Ubuntu or Debian run: sudo apt install python3-venv\n"
                "Then delete the folder %s and run start.py again." % VENV
            )
    with open(REQUIREMENTS, "rb") as stream:
        wanted = hashlib.sha256(stream.read().replace(b"\r\n", b"\n")).hexdigest()
    if os.path.isfile(STAMP):
        with open(STAMP) as stream:
            if stream.read().strip() == wanted:
                return
    print("Installing the packages. The first time takes a few minutes...", flush=True)
    if subprocess.call([PYTHON, "-m", "pip", "install", "--disable-pip-version-check", "-r", REQUIREMENTS]):
        raise SystemExit("The installation failed. Check the internet connection and run start.py again.")
    with open(STAMP, "w") as stream:
        stream.write(wanted)


def main(package_missing=False):
    if package_missing and os.path.isfile(STAMP):
        os.remove(STAMP)
    prepare()
    print("Opening the app. Keep this window open, and press Ctrl+C here to stop.", flush=True)
    try:
        return subprocess.call(
            [PYTHON, os.path.join(ROOT, "app.py"), "--open-browser"] + sys.argv[1:],
            cwd=ROOT,
            env=dict(os.environ, SONEXA_STARTED="1"),
        )
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
