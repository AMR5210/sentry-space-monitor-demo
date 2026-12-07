"""Versioned system prompts (plain text files: v1.txt, v2.txt, ...)."""
from __future__ import annotations

import re
from pathlib import Path

_DIR = Path(__file__).parent


def list_versions() -> list[str]:
    return sorted(p.stem for p in _DIR.glob("v*.txt"))


def version_number(version: str) -> int:
    """'v5' -> 5, so that v10 sorts after v9 (list_versions sorts as text)."""
    if not re.fullmatch(r"v\d+", version):
        raise ValueError(f"Bad version '{version}'. Expected v<number>, for example v5.")
    return int(version[1:])


def load_prompt(version: str) -> str:
    path = _DIR / f"{version}.txt"
    if not path.exists():
        raise ValueError(f"Unknown prompt version '{version}'. Available: {', '.join(list_versions())}")
    return path.read_text(encoding="utf-8").strip()
