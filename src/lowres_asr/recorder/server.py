"""Small stdlib HTTP server for the recording page (no extra dependencies).

Endpoints: GET / (page), GET /api/prompts, POST /api/consent, POST /api/record/<prompt_id>
(header X-Speaker, body WAV), POST /api/withdraw.
"""

from __future__ import annotations

import argparse
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .store import CONSENT_TEXT, ConsentError, Profile, Store

STATIC = Path(__file__).parent / "static"
MAX_BODY = 20 * 1024 * 1024


def make_handler(store: Store, prompts: dict[str, str]) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, obj: Any) -> None:
            self._send(status, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

        def _body(self) -> bytes:
            raw = self.headers.get("Content-Length")
            if (
                raw is None or not raw.isascii() or not raw.isdigit()
            ):  # missing, negative or not a number
                raise ValueError("a valid Content-Length is required")
            n = int(raw)
            if n > MAX_BODY:
                raise ValueError("body too large")
            return self.rfile.read(n)

        def do_GET(self) -> None:
            if self.path == "/":
                page = (STATIC / "index.html").read_bytes()
                self._send(HTTPStatus.OK, page, "text/html; charset=utf-8")
            elif self.path == "/api/prompts":
                self._json(
                    HTTPStatus.OK,
                    {
                        "consent_text": CONSENT_TEXT,
                        "prompts": [{"id": k, "text": v} for k, v in prompts.items()],
                    },
                )
            elif self.path == "/health":
                self._json(HTTPStatus.OK, {"status": "ok"})
            else:
                self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self) -> None:
            try:
                if self.path == "/api/consent":
                    data = json.loads(self._body() or b"{}")
                    profile = Profile(
                        str(data.get("age_group", "")),
                        str(data.get("gender", "")),
                        str(data.get("region", "")),
                    )
                    sid = store.give_consent(data.get("agreed") is True, profile)
                    self._json(HTTPStatus.OK, {"speaker_id": sid})
                elif self.path.startswith("/api/record/"):
                    prompt_id = self.path.rsplit("/", 1)[1]
                    if prompt_id not in prompts:
                        self._json(HTTPStatus.NOT_FOUND, {"error": "unknown prompt"})
                        return
                    store.save_recording(self.headers.get("X-Speaker", ""), prompt_id, self._body())
                    self._json(HTTPStatus.OK, {"saved": prompt_id})
                elif self.path == "/api/withdraw":
                    data = json.loads(self._body() or b"{}")
                    self._json(
                        HTTPStatus.OK, {"deleted": store.withdraw(str(data.get("speaker_id", "")))}
                    )
                else:
                    self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            except ConsentError as e:
                self._json(HTTPStatus.FORBIDDEN, {"error": str(e)})
            except (ValueError, json.JSONDecodeError) as e:
                self._json(HTTPStatus.BAD_REQUEST, {"error": str(e)})

        def log_message(self, format: str, *args: Any) -> None:
            return

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("recordings"))
    ap.add_argument("--prompts", type=Path, required=True, help="JSON object {prompt_id: text}")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    prompts: dict[str, str] = json.loads(a.prompts.read_text(encoding="utf-8"))
    server = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(Store(a.data), prompts))
    print(f"recording tool on http://127.0.0.1:{a.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
