from __future__ import annotations

import json
from pathlib import Path

import pytest

from lowres_asr.recorder.store import ConsentError, Profile, Store

WAV = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 20
PROFILE = Profile("18-30", "f", "Patna")


def test_no_consent_no_speaker(tmp_path: Path) -> None:
    store = Store(tmp_path)
    with pytest.raises(ConsentError):
        store.give_consent(False, PROFILE)
    assert list((tmp_path / "speakers").iterdir()) == []


def test_recording_needs_a_consent_record(tmp_path: Path) -> None:
    store = Store(tmp_path)
    with pytest.raises(ConsentError):
        store.save_recording("deadbeef", "p1", WAV)
    assert not list(tmp_path.rglob("*.wav"))


def test_save_and_manifest(tmp_path: Path) -> None:
    store = Store(tmp_path)
    sid = store.give_consent(True, PROFILE)
    store.save_recording(sid, "p1", WAV)
    rows = store.export_manifest({"p1": "नमस्ते"})
    assert len(rows) == 1 and rows[0]["text"] == "नमस्ते" and rows[0]["license"] == "CC-BY-4.0"
    lines = (tmp_path / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0])["speaker"] == sid


def test_withdraw_deletes_audio_and_blocks_more(tmp_path: Path) -> None:
    store = Store(tmp_path)
    sid = store.give_consent(True, PROFILE)
    store.save_recording(sid, "p1", WAV)
    store.save_recording(sid, "p2", WAV)
    assert store.withdraw(sid) == 2
    assert not list(tmp_path.rglob("*.wav"))
    with pytest.raises(ConsentError):
        store.save_recording(sid, "p3", WAV)
    assert store.export_manifest({}) == []
    saved = json.loads((tmp_path / "speakers" / sid / "consent.json").read_text("utf-8"))
    assert saved["profile"] == {} and saved["withdrawn"] is True


def test_rejects_path_tricks_and_non_wav(tmp_path: Path) -> None:
    store = Store(tmp_path)
    sid = store.give_consent(True, PROFILE)
    with pytest.raises(ValueError):
        store.save_recording(sid, "../../evil", WAV)
    with pytest.raises(ValueError):
        store.save_recording("../x", "p1", WAV)
    with pytest.raises(ValueError):
        store.save_recording(sid, "p1", b"not audio")
