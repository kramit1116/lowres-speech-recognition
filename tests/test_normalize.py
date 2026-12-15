from lowres_asr.normalize import has_latin, normalize


def test_nfc_and_nukta_variants_agree() -> None:
    assert normalize("ज़रूर") == normalize("जरूर")
    assert normalize("ज़रूर") == normalize("जरूर")


def test_chandrabindu_maps_to_anusvara() -> None:
    assert normalize("हँस") == normalize("हंस")


def test_digits_unified() -> None:
    assert normalize("२०२४ में 5 लोग") == "2024 में 5 लोग"


def test_punctuation_and_danda_removed() -> None:
    assert normalize("का हाल बा? ठीक बा।") == "का हाल बा ठीक बा"
    assert normalize("राम, श्याम; मोहन!") == "राम श्याम मोहन"


def test_zero_width_removed_and_whitespace_collapsed() -> None:
    assert normalize("क‍म  \n  हो") == "कम हो"


def test_matras_are_preserved() -> None:
    assert normalize("कि") != normalize("की")
    assert normalize("कु") != normalize("कू")


def test_latin_lowercased_and_flagged() -> None:
    assert normalize("Phone चार्ज") == "phone चार्ज"
    assert has_latin("phone चार्ज")
    assert not has_latin("फोन चार्ज")


def test_idempotent() -> None:
    s = "ज़रूर, २ लोग आइल बा।"
    assert normalize(normalize(s)) == normalize(s)


def test_empty() -> None:
    assert normalize("  ।  ") == ""
