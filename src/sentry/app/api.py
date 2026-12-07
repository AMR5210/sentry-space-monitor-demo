"""The HTTP API of the React front end (`landing/`): a thin Starlette layer over `service.py`.

    python -m sentry.app.api                      # http://127.0.0.1:8765 (the same SENTRY_UI_* environment as the Streamlit page)
    python -m sentry.app.api --port 8766

Dev: run this, then `npm run dev` in `landing/` (http://localhost:5180, which proxies /api here). Built: `npm run build` in `landing/`, and this server also serves `landing/dist` at / (one URL).

Rules: JSON in, JSON out; errors are {"error": message} with a real status code (403 a role that may not, 400 bad input, 404 unknown, 409 busy, 413 too long). A POST must be application/json, so a web page
on another origin cannot send one without a CORS preflight, and CORS only allows the Vite dev origins plus SENTRY_API_CORS (comma-separated). It binds to 127.0.0.1 by default: there is no authentication
(the role is chosen by the client, as in the Streamlit app), so anyone who can reach the port can act as the owner. Only landing/dist and the one placeholder clip are ever served from disk.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route

from ..config import ROOT
from . import answer_view as av
from .roles import PermissionDenied
from .service import Service, ServiceError

log = logging.getLogger("sentry.api")
DEFAULT_CORS = ["http://localhost:5180", "http://127.0.0.1:5180"]
DIST = ROOT / "landing" / "dist"
MAX_BODY = 64 * 1024


def fail(message: str, status: int) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


async def read_json(request: Request) -> dict[str, Any]:
    if request.method == "POST":
        if "application/json" not in request.headers.get("content-type", ""):
            raise ServiceError("Send application/json.", 415)
        raw = await request.body()
        if len(raw) > MAX_BODY:
            raise ServiceError("The request is too large.", 413)
        if not raw.strip():
            return {}
        try:
            data = json.loads(raw)
        except ValueError:
            raise ServiceError("The body is not valid JSON.") from None
        if not isinstance(data, dict):
            raise ServiceError("The body must be a JSON object.")
        return data
    return {}


def endpoint(fn: Callable[[Service, Request, dict], Any]) -> Callable[[Request], Any]:
    """Wraps a handler: parses the body, runs it in a worker thread (a first call can build a Runtime), and maps the service's refusals to HTTP errors."""
    async def handler(request: Request) -> Response:
        service: Service = request.app.state.service
        try:
            data = await read_json(request)
            return JSONResponse(await run_in_threadpool(fn, service, request, data))
        except PermissionDenied as exc:
            return fail(str(exc), 403)
        except ServiceError as exc:
            return fail(str(exc), exc.status)
        except Exception:  # noqa: BLE001 - the page gets a plain message, the log gets the stack
            log.exception("unhandled error in %s", request.url.path)
            return fail("Something went wrong on the server.", 500)

    return handler


def q(request: Request, name: str) -> str | None:
    return request.query_params.get(name)


# ----- handlers (service, request, body) -> JSON -------------------------------------------------------------------------------------------------------
def h_health(s: Service, r: Request, d: dict) -> dict:
    return {"ok": True, "provider": s.cfg.provider}


def h_config(s: Service, r: Request, d: dict) -> dict:
    return s.config()


def h_session(s: Service, r: Request, d: dict) -> dict:
    return s.start_session(d.get("role"))


def h_ask(s: Service, r: Request, d: dict) -> dict:
    return s.ask(d.get("session_id"), d.get("question"), d.get("role"))


def h_resume(s: Service, r: Request, d: dict) -> dict:
    return s.resume(d.get("session_id"), bool(d.get("approve")), d.get("role"))


def h_job(s: Service, r: Request, d: dict) -> dict:
    return s.job(r.path_params["job_id"])


def h_messages(s: Service, r: Request, d: dict) -> dict:
    return s.messages(q(r, "session_id"), q(r, "role"))


def h_presets(s: Service, r: Request, d: dict) -> dict:
    return s.alert_presets(q(r, "session_id"))


def h_simulate(s: Service, r: Request, d: dict) -> dict:
    return s.simulate(d.get("session_id"), d.get("preset"), d.get("role"), d.get("label"), d.get("description"))


def h_last_alert(s: Service, r: Request, d: dict) -> dict:
    return {"last_alert": s.session(q(r, "session_id")).last_alert}


def h_outbox(s: Service, r: Request, d: dict) -> dict:
    return s.outbox(q(r, "session_id"))


def h_corrections(s: Service, r: Request, d: dict) -> dict:
    return s.corrections(q(r, "session_id"), q(r, "role"))


def h_propose(s: Service, r: Request, d: dict) -> dict:
    return s.propose(d.get("session_id"), d.get("pattern"), d.get("person_role"), d.get("when"), d.get("role"))


def h_confirm(s: Service, r: Request, d: dict) -> dict:
    return s.confirm(d.get("session_id"), r.path_params["correction_id"], d.get("role"))


def h_delete(s: Service, r: Request, d: dict) -> dict:
    return s.delete(q(r, "session_id"), r.path_params["correction_id"], q(r, "role"))


async def clip(request: Request) -> Response:
    """The placeholder clip (or its still-frame fallback). FileResponse answers byte-range requests, which the video element needs to start at an offset."""
    kind, _ = av.load_clip()
    path = {"video": av.CLIP_PATH, "image": av.STILL_PATH}.get(kind or "")
    if path is None:
        return fail("The placeholder clip is not in this checkout.", 404)
    return FileResponse(path, media_type="video/mp4" if kind == "video" else "image/png", headers={"Cache-Control": "public, max-age=3600"})


async def spa(request: Request) -> Response:
    """The built React app: a file inside landing/dist, else index.html (client-side routing). Nothing outside dist is ever served; unknown /api paths are 404."""
    rel = request.path_params.get("path", "")
    dist: Path | None = request.app.state.dist
    if rel.startswith("api/") or rel == "api" or dist is None or not (dist / "index.html").is_file():
        return fail("Not found.", 404)
    root = dist.resolve()
    candidate = (root / rel).resolve()
    if rel and root in candidate.parents and candidate.is_file():
        return FileResponse(candidate)
    return FileResponse(root / "index.html")


def create_app(service: Service | None = None, *, dist: Path | str | None = DIST, cors: list[str] | None = None, warm: bool = True) -> Starlette:
    service = service or Service.from_env()
    if cors is None:
        cors = [*DEFAULT_CORS, *[o.strip() for o in os.environ.get("SENTRY_API_CORS", "").split(",") if o.strip()]]

    @asynccontextmanager
    async def lifespan(app: Starlette):
        if warm:
            threading.Thread(target=service.warm, name="sentry-warm", daemon=True).start()  # build the shared Runtime in the background so the first request does not wait for it
        yield
        service.close()

    routes = [
        Route("/api/health", endpoint(h_health)),
        Route("/api/config", endpoint(h_config)),
        Route("/api/session", endpoint(h_session), methods=["POST"]),
        Route("/api/ask", endpoint(h_ask), methods=["POST"]),
        Route("/api/resume", endpoint(h_resume), methods=["POST"]),
        Route("/api/jobs/{job_id}", endpoint(h_job)),
        Route("/api/messages", endpoint(h_messages)),
        Route("/api/alerts/presets", endpoint(h_presets)),
        Route("/api/alerts/simulate", endpoint(h_simulate), methods=["POST"]),
        Route("/api/alerts/last", endpoint(h_last_alert)),
        Route("/api/outbox", endpoint(h_outbox)),
        Route("/api/corrections", endpoint(h_corrections), methods=["GET"]),
        Route("/api/corrections", endpoint(h_propose), methods=["POST"]),
        Route("/api/corrections/{correction_id}/confirm", endpoint(h_confirm), methods=["POST"]),
        Route("/api/corrections/{correction_id}", endpoint(h_delete), methods=["DELETE"]),
        Route("/api/clip", clip),
        Route("/{path:path}", spa),
    ]
    app = Starlette(routes=routes, lifespan=lifespan,
                    middleware=[Middleware(CORSMiddleware, allow_origins=cors, allow_methods=["GET", "POST", "DELETE"], allow_headers=["Content-Type"], max_age=600)])
    app.state.service = service
    app.state.dist = Path(dist) if dist else None
    return app


def main(argv: list[str] | None = None) -> int:
    import uvicorn

    ap = argparse.ArgumentParser(description="The Sentry API for the React front end.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    app = create_app()
    cfg = app.state.service.cfg
    dist = app.state.dist
    print(f"Sentry API on http://{args.host}:{args.port} (provider {cfg.provider}, events {cfg.events_path.name}, audit {cfg.audit_path})")
    print(f"React app: {'served from ' + str(dist) if dist and (dist / 'index.html').is_file() else 'not built (npm run build in landing/), or use npm run dev on http://localhost:5180'}")
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print("WARNING: there is no authentication; anyone who can reach this port can act as the owner.")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
