"""Evidence probe for the language choice (runs in a private Kaggle kernel with internet).

It does not assume dataset names: it asks the Hugging Face Hub API what exists for each search term
and records id, licence, gating, tags and the card head. It also fetches a few official pages.
Everything goes to /kaggle/working/survey.json (the same code path is tested offline).
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from typing import Any

TERMS = [
    "respin",
    "vaani",
    "bhojpuri",
    "maithili",
    "magahi",
    "magadhi",
    "indicvoices",
    "fleurs",
    "madasr",
]
PAGES = [
    "https://spiredatasets.ee.iisc.ac.in/respincorpus",
    "https://huggingface.co/datasets/ARTPARK-IISc/Vaani",
    "https://huggingface.co/datasets/ai4bharat/IndicVoices",
    "https://huggingface.co/datasets/google/fleurs",
    "https://commonvoice.mozilla.org/en/datasets",
]
Fetch = Callable[[str], tuple[int, str]]


def http_get(url: str) -> tuple[int, str]:
    req = urllib.request.Request(url, headers={"User-Agent": "lowres-asr-survey/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, r.read(400_000).decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, ""
    except Exception as e:  # network errors are data here, not failures
        return 0, f"{type(e).__name__}: {e}"


def hub_search(term: str, fetch: Fetch) -> list[dict[str, Any]]:
    q = urllib.parse.urlencode({"search": term, "limit": 50, "full": "true"})
    status, body = fetch(f"https://huggingface.co/api/datasets?{q}")
    if status != 200:
        return [{"error": f"HTTP {status}", "detail": body[:200]}]
    out = []
    for d in json.loads(body):
        tags = d.get("tags", [])
        out.append(
            {
                "id": d.get("id"),
                "gated": d.get("gated"),
                "downloads": d.get("downloads"),
                "licence_tags": [t for t in tags if t.startswith("license:")],
                "language_tags": [t for t in tags if t.startswith("language:")][:15],
                "task_tags": [t for t in tags if t.startswith("task_categories:")],
            }
        )
    return out


def card_head(dataset_id: str, fetch: Fetch) -> str:
    status, body = fetch(f"https://huggingface.co/datasets/{dataset_id}/raw/main/README.md")
    return body[:6000] if status == 200 else f"HTTP {status}"


def run(fetch: Fetch = http_get) -> dict[str, Any]:
    report: dict[str, Any] = {
        "date": time.strftime("%Y-%m-%d"),
        "search": {},
        "pages": {},
        "cards": {},
    }
    seen: set[str] = set()
    for term in TERMS:
        found = hub_search(term, fetch)
        report["search"][term] = found
        for d in found:
            i = d.get("id")
            if isinstance(i, str) and i not in seen and len(seen) < 25:
                seen.add(i)
                report["cards"][i] = card_head(i, fetch)
    for url in PAGES:
        status, body = fetch(url)
        report["pages"][url] = {"status": status, "head": body[:4000]}
    return report


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "/kaggle/working/survey.json"
    with open(out, "w") as f:
        json.dump(run(), f, ensure_ascii=False, indent=1)
    print("wrote", out)
