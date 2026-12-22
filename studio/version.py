"""Version of SAVES Studio, as written in the ``VERSION`` file."""

from __future__ import annotations

from pathlib import Path


def app_version() -> str:
    """The version, or "" when the file is not beside the code.

    The Windows build carries ``VERSION`` in the folder of its modules, so the
    same path works installed and from the source code.
    """
    try:
        return (Path(__file__).resolve().parents[1] / "VERSION").read_text(encoding="utf-8").strip()
    except OSError:
        return ""
