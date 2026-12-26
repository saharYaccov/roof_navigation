"""Project folders, in one place, so a module can move without breaking file access."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
POLICY_DIR = ROOT / "policies"
RESULTS_DIR = ROOT / "results"
DOCS_DIR = ROOT / "docs"
