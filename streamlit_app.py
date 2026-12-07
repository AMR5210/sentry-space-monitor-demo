"""Entry point of the HOSTED demo (replay mode): `streamlit run streamlit_app.py`.

Streamlit Community Cloud: main file path `streamlit_app.py`. Hugging Face Spaces (Streamlit SDK): `app_file: streamlit_app.py`. No secret and no API key is needed or read.

The page runs the real code (date parser, router, guards, tools, corrections, outbox), but its model is a replay of RECORDED real answers (`data/replay/manifest.json`); a question that was not
recorded gets "Live model is off in this hosted demo". The sidebar, the top of the page and every answer say so. The package is used from this checkout (not pip-installed): `sentry.config`
finds `data/` relative to the source file, so an installed copy would look in the wrong place; that is why `requirements.txt` lists only third-party packages.
"""
from __future__ import annotations

import os
import runpy
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

work = Path(tempfile.gettempdir()) / "sentry_replay"
os.environ["SENTRY_UI_PROVIDER"] = "replay"  # forced, not defaulted: a stray variable on the host cannot turn a live model on
os.environ["SENTRY_UI_LOCK_PROVIDER"] = "1"
os.environ["SENTRY_UI_MCP"] = "0"  # tools in-process: no subprocess servers on a hosted container
os.environ.setdefault("SENTRY_UI_WORKDIR", str(work))
os.environ.setdefault("SENTRY_AUDIT_LOG", str(work / "audit.jsonl"))

runpy.run_path(str(ROOT / "src" / "sentry" / "app" / "ui.py"), run_name="__main__")
