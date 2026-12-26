"""
Lightweight Localhost Live-Sync Server for USD Composer Icon Review Gallery (Q1.4a).

Serves `scratch/icons_preview/` on http://127.0.0.1:8765/PREVIEW_GALLERY.html and provides
GET /api/reviews + POST /api/reviews so every dropdown change and comment edit writes
atomically to `scratch/icons_preview/icon_reviews.json` in real time.

Usage (isolated PowerShell, outside sandbox when opening in user's browser):
    .\runtime\python\python.exe -s -B -X faulthandler scripts\review_gallery_server.py
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import pathlib
import threading
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_DIR = ROOT / "scratch" / "icons_preview"
REVIEWS_FILENAME = "icon_reviews.json"
VALID_STATUSES = frozenset({"pending", "approved", "need_fix", "fixed", "redesign"})
_WRITE_LOCK = threading.Lock()


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_reviews(rev_path: pathlib.Path) -> Dict[str, Any]:
    if rev_path.is_file():
        try:
            data = json.loads(rev_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("reviews"), dict):
                return data
        except Exception:
            pass
    return {"schema_version": 1, "updated_at": _utc_now_iso(), "reviews": {}}


def _sanitize_payload(payload: Any) -> Dict[str, Any]:
    if not isinstance(payload, dict) or not isinstance(payload.get("reviews"), dict):
        raise ValueError("Payload must be a JSON object containing a 'reviews' dict")
    clean_reviews: Dict[str, Dict[str, str]] = {}
    for rel, rec in payload["reviews"].items():
        if not isinstance(rel, str) or not isinstance(rec, dict):
            continue
        status = str(rec.get("status", "pending"))
        if status not in VALID_STATUSES:
            status = "pending"
        comment = str(rec.get("comment", ""))
        agent_note = str(rec.get("agent_note", ""))
        updated_at = str(rec.get("updated_at") or _utc_now_iso())
        if status != "pending" or comment.strip() or agent_note.strip():
            clean_reviews[rel] = {
                "status": status,
                "comment": comment,
                "agent_note": agent_note,
                "updated_at": updated_at,
            }
    return {
        "schema_version": 1,
        "updated_at": _utc_now_iso(),
        "reviews": clean_reviews,
    }


def make_handler(serve_dir: pathlib.Path):
    rev_path = serve_dir / REVIEWS_FILENAME

    class ReviewGalleryHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, directory=str(serve_dir), **kwargs)

        def log_message(self, format: str, *args) -> None:
            # Suppress noisy static GET logs cleanly
            if args and ("/api/reviews" in str(args[0]) or "404" in str(args)):
                super().log_message(format, *args)

        def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
            raw = (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            clean_path = self.path.split("?", 1)[0]
            if clean_path == "/":
                self.path = "/PREVIEW_GALLERY.html"
                super().do_GET()
                return
            if clean_path == "/api/reviews":
                with _WRITE_LOCK:
                    data = _load_reviews(rev_path)
                self._send_json(HTTPStatus.OK, data)
                return
            super().do_GET()

        def do_POST(self) -> None:
            clean_path = self.path.split("?", 1)[0]
            if clean_path != "/api/reviews":
                self.send_error(HTTPStatus.NOT_FOUND, "Unsupported endpoint")
                return
            length = int(self.headers.get("Content-Length", "0") or "0")
            if length <= 0 or length > 2 * 1024 * 1024:
                self.send_error(HTTPStatus.BAD_REQUEST, "Invalid Content-Length")
                return
            try:
                body = self.rfile.read(length)
                payload = json.loads(body.decode("utf-8"))
                clean_data = _sanitize_payload(payload)
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
                return

            with _WRITE_LOCK:
                serve_dir.mkdir(parents=True, exist_ok=True)
                tmp_path = serve_dir / f".{REVIEWS_FILENAME}.tmp"
                tmp_path.write_text(json.dumps(clean_data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                os.replace(tmp_path, rev_path)
            self._send_json(HTTPStatus.OK, {"ok": True, "count": len(clean_data["reviews"])})

    return ReviewGalleryHandler


def main() -> int:
    parser = argparse.ArgumentParser(description="Live review server for USD Composer icon gallery.")
    parser.add_argument("--dir", default=str(DEFAULT_DIR), help="Preview directory path")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default 8765)")
    args = parser.parse_args()

    serve_dir = pathlib.Path(args.dir).resolve()
    serve_dir.mkdir(parents=True, exist_ok=True)
    if not (serve_dir / REVIEWS_FILENAME).is_file():
        (serve_dir / REVIEWS_FILENAME).write_text(
            json.dumps(_load_reviews(serve_dir / REVIEWS_FILENAME), indent=2) + "\n",
            encoding="utf-8",
        )

    server = ThreadingHTTPServer((args.host, args.port), make_handler(serve_dir))
    print(f"ICON_REVIEW_SERVER = http://{args.host}:{args.port}/PREVIEW_GALLERY.html", flush=True)
    print(f"REVIEWS_FILE       = {serve_dir / REVIEWS_FILENAME}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
