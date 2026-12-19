"""On-disk store for consented recordings.

Layout under ``root``::

    speakers/<speaker_id>/consent.json      consent text version, time, licence, withdrawn flag
    speakers/<speaker_id>/<prompt_id>.wav   the recordings
    manifest.jsonl                          rebuilt from disk by ``export_manifest``

The speaker id is a random token, never a name. Rules enforced here, not in the page:
no recording without a consent record, no recording after withdrawal, and withdrawal deletes
the audio.
"""

from __future__ import annotations

import json
import re
import secrets
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path

CONSENT_VERSION = "2"
CONSENT_TEXT = (
    "I am 18 or older. I agree that my voice recordings and the answers below may be used to "
    "train and test "
    "speech recognition models, and may be shared as part of an open dataset under CC BY 4.0. "
    "My name is not stored. I can withdraw at any time and my recordings will be deleted."
)
_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
# Speakers must be adults: a minor cannot release recordings under CC BY 4.0 alone.
# "under 18" is refused, and so is a missing answer: nobody is recorded under a default.
AGE_GROUPS = ("18-30", "31-50", "over 50", "prefer not to say")
GENDERS = ("female", "male", "other / prefer not to say")


class ConsentError(Exception):
    """Raised when a request would store audio without valid consent."""


@dataclass(frozen=True)
class Profile:
    age_group: str
    gender: str
    region: str


def _valid_id(value: str) -> str:
    if not _ID.fullmatch(value):
        raise ValueError(f"invalid id: {value!r}")
    return value


class Store:
    def __init__(self, root: Path) -> None:
        self.root = root
        self._lock = (
            threading.Lock()
        )  # save and withdraw must not interleave: a save after withdrawal would keep audio
        (root / "speakers").mkdir(parents=True, exist_ok=True)

    def _dir(self, speaker_id: str) -> Path:
        return self.root / "speakers" / _valid_id(speaker_id)

    def _consent(self, speaker_id: str) -> dict[str, object]:
        path = self._dir(speaker_id) / "consent.json"
        if not path.exists():
            raise ConsentError("no consent on file")
        data: dict[str, object] = json.loads(path.read_text(encoding="utf-8"))
        if data.get("withdrawn"):
            raise ConsentError("consent withdrawn")
        return data

    def give_consent(self, agreed: bool, profile: Profile) -> str:
        if not agreed:
            raise ConsentError("consent not given")
        if profile.age_group == "under 18":
            raise ConsentError("recordings from people under 18 are not accepted")
        if profile.age_group not in AGE_GROUPS:
            raise ValueError(f"choose an age group: {', '.join(AGE_GROUPS)}")
        if profile.gender not in GENDERS:
            raise ValueError(f"choose a gender: {', '.join(GENDERS)}")
        speaker_id = secrets.token_hex(8)
        folder = self._dir(speaker_id)
        folder.mkdir(parents=True)
        record = {
            "consent_version": CONSENT_VERSION,
            "consent_text": CONSENT_TEXT,
            "given_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "license": "CC-BY-4.0",
            "withdrawn": False,
            "profile": {
                "age_group": profile.age_group,
                "gender": profile.gender,
                "region": profile.region,
            },
        }
        (folder / "consent.json").write_text(json.dumps(record, ensure_ascii=False), "utf-8")
        return speaker_id

    def save_recording(self, speaker_id: str, prompt_id: str, wav: bytes) -> Path:
        if not wav.startswith(b"RIFF") or wav[8:12] != b"WAVE":
            raise ValueError("not a WAV file")
        with self._lock:
            self._consent(speaker_id)
            path = self._dir(speaker_id) / f"{_valid_id(prompt_id)}.wav"
            path.write_bytes(wav)
        return path

    def withdraw(self, speaker_id: str) -> int:
        """Delete every recording and mark consent withdrawn. Returns files deleted."""
        folder = self._dir(speaker_id)
        consent = folder / "consent.json"
        with self._lock:
            if not consent.exists():
                raise ConsentError("no consent on file")
            record = json.loads(consent.read_text(encoding="utf-8"))
            record["withdrawn"] = True  # mark first, so a save that starts later is refused
            record["profile"] = {}
            consent.write_text(json.dumps(record, ensure_ascii=False), "utf-8")
            deleted = 0
            for wav in folder.glob("*.wav"):
                wav.unlink()
                deleted += 1
        return deleted

    def erase(self, speaker_id: str) -> None:
        shutil.rmtree(self._dir(speaker_id))

    def export_manifest(self, prompts: dict[str, str]) -> list[dict[str, object]]:
        """One row per recording of a speaker whose consent is still valid."""
        rows: list[dict[str, object]] = []
        for folder in sorted((self.root / "speakers").iterdir()):
            try:
                consent = self._consent(folder.name)
            except ConsentError:
                continue
            for wav in sorted(folder.glob("*.wav")):
                rows.append(
                    {
                        "audio": str(wav.relative_to(self.root)),
                        "speaker": folder.name,
                        "text": prompts.get(wav.stem, ""),
                        "license": consent["license"],
                        "profile": consent["profile"],
                    }
                )
        (self.root / "manifest.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8"
        )
        return rows
