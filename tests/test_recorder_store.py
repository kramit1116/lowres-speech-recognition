from __future__ import annotations

import json
from pathlib import Path

import pytest

from lowres_asr.recorder.store import ConsentError, Profile, Store

WAV = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 20
PROFILE = Profile("18-30", "female", "Patna")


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


def test_id_with_trailing_newline_is_rejected(tmp_path: Path) -> None:
    store = Store(tmp_path)
    with pytest.raises(ValueError):
        store.withdraw("abc\n")


def test_save_racing_withdraw_never_leaves_audio(tmp_path: Path) -> None:
    import threading

    from lowres_asr.recorder.store import ConsentError

    wav = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 20
    for _ in range(30):
        store = Store(tmp_path / str(_))
        sid = store.give_consent(True, PROFILE)

        def saver(store: Store = store, sid: str = sid) -> None:
            for i in range(20):
                try:
                    store.save_recording(sid, f"p{i}", wav)
                except ConsentError:
                    return

        t = threading.Thread(target=saver)
        t.start()
        store.withdraw(sid)
        t.join()
        assert list((tmp_path / str(_) / "speakers" / sid).glob("*.wav")) == []


@pytest.mark.parametrize("age", ["under 18", "", "17", "UNDER 18"])
def test_minors_and_missing_age_are_refused_and_nothing_is_stored(tmp_path: Path, age: str) -> None:
    store = Store(tmp_path)
    with pytest.raises((ConsentError, ValueError)):
        store.give_consent(True, Profile(age, "female", ""))
    assert list((tmp_path / "speakers").iterdir()) == []


def test_under_18_gets_a_clear_message(tmp_path: Path) -> None:
    with pytest.raises(ConsentError, match="under 18"):
        Store(tmp_path).give_consent(True, Profile("under 18", "female", ""))


@pytest.mark.parametrize("age", ["18-30", "31-50", "over 50", "prefer not to say"])
def test_adult_and_undisclosed_age_groups_are_accepted(tmp_path: Path, age: str) -> None:
    assert Store(tmp_path).give_consent(True, Profile(age, "other / prefer not to say", ""))


def test_missing_gender_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        Store(tmp_path).give_consent(True, Profile("18-30", "", ""))


def test_stored_consent_states_the_speaker_is_an_adult(tmp_path: Path) -> None:
    import json

    from lowres_asr.recorder.store import CONSENT_TEXT, CONSENT_VERSION

    assert CONSENT_VERSION == "2"
    assert CONSENT_TEXT.startswith("I am 18 or older.")
    sid = Store(tmp_path).give_consent(True, Profile("prefer not to say", "male", ""))
    saved = json.loads(next(tmp_path.rglob("consent.json")).read_text())
    assert saved["consent_version"] == "2"
    assert saved["consent_text"].startswith("I am 18 or older.")
    assert sid in str(next(tmp_path.rglob("consent.json")))
