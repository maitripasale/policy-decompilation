"""Filesystem locations shared by the backend modules."""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(ROOT, "src")
RESULTS = os.path.join(ROOT, "results")
WEB = os.path.join(ROOT, "app", "web")

if SRC not in sys.path:
    sys.path.insert(0, SRC)


def project_path(relative: str) -> str:
    """Absolute path for a path stored relative to the project root (as in results.json)."""
    return relative if os.path.isabs(relative) else os.path.join(ROOT, relative)
