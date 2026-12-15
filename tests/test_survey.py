import json

import survey


def fake(url: str) -> tuple[int, str]:
    if "api/datasets" in url:
        return 200, json.dumps(
            [{"id": "org/ds", "gated": False, "tags": ["license:cc-by-4.0", "language:bho"]}]
        )
    if url.endswith("README.md"):
        return 200, "card text"
    return 404, ""


def test_run_collects_search_cards_and_pages() -> None:
    r = survey.run(fake)
    assert r["search"]["bhojpuri"][0]["licence_tags"] == ["license:cc-by-4.0"]
    assert r["cards"]["org/ds"] == "card text"
    assert all(p["status"] == 404 for p in r["pages"].values())


def test_search_error_is_recorded_not_raised() -> None:
    out = survey.hub_search("x", lambda u: (0, "boom"))
    assert out[0]["error"] == "HTTP 0"
