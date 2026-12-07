"""Settings. Provider and model are config values, never hard-coded."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RUNS_DIR = ROOT / "runs"


def _load_dotenv(path: Path) -> None:
    """Tiny .env reader (KEY=VALUE lines). Real environment variables win."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    provider: str
    model: str
    max_tokens: int
    effort: str = ""  # optional; passed to the claude CLI as --effort when set


def get_settings() -> Settings:
    return Settings(
        provider=os.environ.get("SENTRY_PROVIDER", "mock").lower(),
        model=os.environ.get("SENTRY_MODEL", ""),
        max_tokens=int(os.environ.get("SENTRY_MAX_TOKENS", "600")),
        effort=os.environ.get("SENTRY_EFFORT", "").strip().lower(),
    )
