import random

from lowres_asr.datapipe import Row, apply_audio_filters, build_plan, manifest
from lowres_asr.splits import Utt, leaks

WORDS = ("खेत पानी गाँव धान बीज खाद मिट्टी फसल बाजार किसान सड़क नदी पेड़ दूध घर").split()  # noqa: SIM905


def corpus(n_spk: int, per: int, seed: int, offset: int = 0) -> list[Row]:
    rng = random.Random(seed)
    rows = []
    for i in range(n_spk * per):
        text = " ".join(rng.choices(WORDS, k=7))
        rows.append(Row(offset + i, f"s{i // per}", text, 5.0, "F", "D1", "18-30"))
    return rows


def test_splits_share_no_speaker_or_sentence() -> None:
    test = corpus(5, 20, 1)
    train = corpus(60, 20, 2, offset=0)
    plan = build_plan(test, train, dev_hours=0.2, train_hours=1.0, per_speaker_hours=0.05)

    def u(rows: list[Row], t: str) -> list[Utt]:
        return [Utt(f"{t}{r.idx}", r.speaker, r.text, r.duration) for r in rows]

    bad = leaks({"train": u(plan.train, "a"), "dev": u(plan.dev, "b"), "test": u(plan.test, "c")})
    assert not bad["speakers"] and not bad["sentences"]
    assert plan.dev and plan.train and plan.test


def test_train_speaker_in_test_is_removed_and_counted() -> None:
    test = [Row(0, "same", "खेत में पानी है", 3.0)]
    train = [
        Row(0, "same", "बाजार जाना है", 3.0),
        Row(1, "other", "खेत में पानी है", 3.0),
        Row(2, "third", "दूध बहुत अच्छा है", 3.0),
    ]
    plan = build_plan(test, train, dev_hours=0.0001, train_hours=1.0)
    ids = {r.idx for r in plan.train} | {r.idx for r in plan.dev}
    assert ids == {2}
    assert plan.dropped["train_clean"]["shares_speaker_with_test"] == 1
    assert plan.dropped["train_clean"]["shares_sentence_with_test"] == 1


def test_budget_and_speaker_cap() -> None:
    train = corpus(40, 30, 3)
    plan = build_plan([], train, dev_hours=0.01, train_hours=0.5, per_speaker_hours=0.02)
    hours = sum(r.duration for r in plan.train) / 3600
    assert 0.5 <= hours < 0.5 + 0.02
    per: dict[str, float] = {}
    for r in plan.train:
        per[r.speaker] = per.get(r.speaker, 0) + r.duration
    assert max(per.values()) <= 0.02 * 3600 + 5.0


def test_text_filters_applied_to_all_splits() -> None:
    test = [Row(0, "a", "", 5.0), Row(1, "a", "खेत में पानी है", 0.2)]
    plan = build_plan(test, [], dev_hours=0.01)
    assert plan.test == []
    assert plan.dropped["test"] == {"duration": 1, "empty_text": 1}


def test_plan_is_deterministic_and_audio_filter_applies() -> None:
    a = build_plan(corpus(5, 20, 1), corpus(60, 20, 2), dev_hours=0.2, train_hours=1.0)
    b = build_plan(corpus(5, 20, 1), corpus(60, 20, 2), dev_hours=0.2, train_hours=1.0)
    assert manifest(a, "d", "r", "mg") == manifest(b, "d", "r", "mg")
    drop = a.train[0].idx
    c = apply_audio_filters(a, {"train": {drop: "silent"}})
    assert drop not in {r.idx for r in c.train}
    assert c.dropped["audio_train"] == {"silent": 1}


def test_shared_prompt_pool_still_gives_dev_and_train() -> None:
    # Every speaker reads from the same 300 prompts: the speaker-sentence graph is one component.
    # Regression: the first real Magahi run put all 120 h into dev and none into train.
    rng = random.Random(7)
    prompts = [" ".join(rng.choices(WORDS, k=9)) + f" {i}" for i in range(300)]
    train = [
        Row(s * 100 + j, f"spk{s}", rng.choice(prompts), 5.0, "F", "D1", "18-30")
        for s in range(40)
        for j in range(100)
    ]
    plan = build_plan([], train, dev_hours=0.3, train_hours=2.0, per_speaker_hours=0.1)
    assert 0.3 <= sum(r.duration for r in plan.dev) / 3600 < 0.3 + 0.2
    assert plan.train
    assert {r.speaker for r in plan.dev}.isdisjoint({r.speaker for r in plan.train})
    assert {r.text for r in plan.dev}.isdisjoint({r.text for r in plan.train})
    assert plan.dropped["train_clean"]["shares_sentence_with_dev"] > 0
