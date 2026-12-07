"""Run the five scenarios through one spike and print the results as JSON, or count the lines of the spikes.

    python -m sentry.app.spikes.run_spike langgraph [--out results.json]       (the project venv)
    runs/a4/venv_crewai/Scripts/python -m sentry.app.spikes.run_spike crewai --out results.json
    python -m sentry.app.spikes.run_spike loc                (non-blank, non-comment lines; the docstring-free count excludes imports too)
CrewAI prints its own console panels to stdout, so use --out to get clean JSON.
"""
from __future__ import annotations

import ast
import importlib
import json
import sys
from pathlib import Path

from .common import SCENARIOS

HERE = Path(__file__).parent
FILES = {"langgraph_min": HERE / "langgraph_min.py", "crewai_flow": HERE / "crewai_flow.py", "graph (full app)": HERE.parent / "graph.py"}


def loc(path: Path) -> dict[str, int]:
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    doc_lines: set[int] = set()
    import_lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)) and ast.get_docstring(node, clean=False) is not None:
            first = node.body[0]
            doc_lines.update(range(first.lineno, first.end_lineno + 1))
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            import_lines.update(range(node.lineno, node.end_lineno + 1))
    code = [i for i, line in enumerate(text.splitlines(), start=1) if line.strip() and not line.strip().startswith("#") and i not in doc_lines]
    return {"code_lines": len(code), "code_lines_without_imports": len([i for i in code if i not in import_lines])}


def main(argv: list[str]) -> int:
    which = argv[0] if argv else "langgraph"
    if which == "loc":
        print(json.dumps({name: loc(p) for name, p in FILES.items() if p.exists()}, indent=1))
        return 0
    module = importlib.import_module({"langgraph": ".langgraph_min", "crewai": ".crewai_flow"}[which], package=__package__)
    results = json.dumps({name: module.run(name) for name in SCENARIOS}, indent=1)
    if "--out" in argv:
        Path(argv[argv.index("--out") + 1]).write_text(results + "\n", encoding="utf-8")
    else:
        print(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
