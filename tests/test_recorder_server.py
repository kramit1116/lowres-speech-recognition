from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from lowres_asr.recorder.server import make_handler
from lowres_asr.recorder.store import Store

WAV = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 20


@pytest.fixture
def base(tmp_path: Path) -> Iterator[str]:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Store(tmp_path), {"p1": "वाक्य"}))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def call(
    url: str, data: bytes | None = None, headers: dict[str, str] | None = None
) -> tuple[int, dict[str, object]]:
    req = urllib.request.Request(url, data=data, headers=headers or {})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


ADULT = {"age_group": "18-30", "gender": "female"}


def test_full_flow(base: str) -> None:
    assert call(base + "/api/prompts")[1]["prompts"] == [{"id": "p1", "text": "वाक्य"}]
    code, body = call(base + "/api/consent", json.dumps({"agreed": True, **ADULT}).encode())
    assert code == 200
    sid = str(body["speaker_id"])
    assert call(base + "/api/record/p1", WAV, {"X-Speaker": sid})[0] == 200
    assert call(base + "/api/withdraw", json.dumps({"speaker_id": sid}).encode())[1] == {
        "deleted": 1
    }
    assert call(base + "/api/record/p1", WAV, {"X-Speaker": sid})[0] == 403


def test_refuses_without_consent(base: str) -> None:
    assert call(base + "/api/consent", json.dumps({"agreed": "yes"}).encode())[0] == 403
    assert call(base + "/api/record/p1", WAV, {"X-Speaker": "abc"})[0] == 403
    assert call(base + "/api/record/nope", WAV, {"X-Speaker": "abc"})[0] == 404


def raw_post(base: str, length: str) -> bytes:
    """POST a recording with a hand-written Content-Length (urllib would correct it)."""
    import socket

    host, port = base.removeprefix("http://").split(":")
    head = (
        "POST /api/record/p1 HTTP/1.1\r\nHost: x\r\nX-Speaker: abc\r\n"
        f"Content-Length: {length}\r\n\r\n"
    )
    with socket.create_connection((host, int(port)), timeout=5) as s:
        s.sendall(head.encode() + WAV)
        s.shutdown(socket.SHUT_WR)
        return s.recv(4096)


@pytest.mark.parametrize("length", ["-1", "abc", "1.5", " -1"])
def test_bad_content_length_is_refused_not_read_to_the_end(base: str, length: str) -> None:
    assert raw_post(base, length).startswith(b"HTTP/1.0 400")


def test_under_18_is_refused_over_http_and_nothing_is_stored(base: str) -> None:
    code, body = call(
        base + "/api/consent",
        json.dumps({"agreed": True, "age_group": "under 18", "gender": "male"}).encode(),
    )
    assert code == 403 and "under 18" in str(body["error"])
    assert (
        call(base + "/api/consent", json.dumps({"agreed": True, "gender": "male"}).encode())[0]
        == 400
    )


def test_page_has_no_preselected_age_or_under_18_option(base: str) -> None:
    with urllib.request.urlopen(base + "/") as r:
        page = r.read().decode()
    assert "under 18</option>" not in page
    assert '<select id="age"><option value="" selected disabled>' in page
    assert "prefer not to say</option>" in page


def test_example_prompts_file_loads_and_is_served(tmp_path: Path) -> None:
    path = Path(__file__).resolve().parents[1] / "examples" / "prompts.json"
    prompts = json.loads(path.read_text(encoding="utf-8"))
    assert prompts and all(
        isinstance(k, str) and isinstance(v, str) and v for k, v in prompts.items()
    )
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Store(tmp_path), prompts))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        _, body = call(f"http://127.0.0.1:{srv.server_address[1]}/api/prompts")
    finally:
        srv.shutdown()
    served = body["prompts"]
    assert isinstance(served, list)
    assert [p["id"] for p in served] == list(prompts)
