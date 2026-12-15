import random

from lowres_asr.splits import Utt, components, leaks, make_splits


def _corpus(n_spk: int = 60, n_sent: int = 40, per: int = 8, seed: int = 1) -> list[Utt]:
    rng = random.Random(seed)
    out = []
    for s in range(n_spk):
        for k, t in enumerate(rng.sample(range(n_sent), per)):
            out.append(Utt(f"u{s}_{k}", f"spk{s}", f"वाक्य {t} बा", 6.0))
    return out


def test_shared_sentence_links_speakers_into_one_component() -> None:
    utts = [
        Utt("1", "a", "एक वाक्य", 3),
        Utt("2", "b", "एक वाक्य।", 3),  # same after normalisation
        Utt("3", "c", "दूसरा", 3),
    ]
    sizes = sorted(len(c) for c in components(utts))
    assert sizes == [1, 2]


def test_no_speaker_or_sentence_crosses_splits() -> None:
    utts = _corpus()
    splits = make_splits(utts, {"dev": 0.1, "test": 0.1}, seed=3)
    assert leaks(splits) == {"speakers": set(), "sentences": set()}
    assert sum(len(v) for v in splits.values()) == len(utts)


def test_speaker_only_split_would_leak_sentences() -> None:
    utts = _corpus()
    by_speaker = {
        "train": [u for u in utts if int(u.speaker[3:]) % 2 == 0],
        "test": [u for u in utts if int(u.speaker[3:]) % 2 == 1],
    }
    assert leaks(by_speaker)["sentences"]  # the reason the graph split exists


def test_targets_are_roughly_met_and_deterministic() -> None:
    utts = _corpus(n_spk=400, n_sent=200000, per=8)
    a = make_splits(utts, {"dev": 0.3, "test": 0.3}, seed=7)
    b = make_splits(utts, {"dev": 0.3, "test": 0.3}, seed=7)
    assert {k: [u.uid for u in v] for k, v in a.items()} == {
        k: [u.uid for u in v] for k, v in b.items()
    }
    for name in ("dev", "test"):
        assert 0.3 <= sum(u.duration for u in a[name]) / 3600 < 0.7
    assert len(a["train"]) > len(a["dev"])


def test_giant_component_is_visible() -> None:
    # Few distinct sentences shared by everyone: one component, so no clean split can exist.
    utts = _corpus(n_spk=100, n_sent=10, per=8)
    assert len(components(utts)) == 1
