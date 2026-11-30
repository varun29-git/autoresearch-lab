"""Checks of the Indic IF generator: mix, gold checkers, script filter, no API."""
from collections import Counter

from spark_cpt.if_indic_gen import (HELDOUT, KINDS, LANGS, N_REQUESTS, PER, TARGETS, TRAIN, assemble,
                                    format_spec, gold_of, keep, native_question, request_body, seeds,
                                    slot, target_of)
from spark_cpt.target_language import NAMES, explicit_target


HI = ("मैं पुणे में रहता हूँ और कल पहली बार UPI से किराया भेजना है। अभी तक मैं नकद देता था, "
      "फोन पर PhonePe तो है लेकिन गलती से गलत नंबर पर पैसे चले जाएँगे इसका डर है। माँ कहती हैं "
      "QR से भेजो, भाई कहता है नंबर से। मैंने एक रुपये का टेस्ट ट्रांसफर भी नहीं किया। मुझे पूरा "
      "तरीका बताओ: ऐप कैसे खोलूँ, नाम कैसे जाँचूँ, और अगर राशि गलत चली जाए तो तुरंत क्या करूँ।")
TA = ("நான் சென்னையிலிருந்து நாளை காலை ஆறு மணிக்கு பெங்களூருக்கு ரயில் போகணும். IRCTC ல "
      "முதல் முறை டிக்கெட் புக் பண்றேன், ஆதார் லிங்க் ஆகி இருக்கான்னு கூட தெரியல. RAC வந்தா "
      "என்ன ஆகும், பேமெண்ட் fail ஆனா டிக்கெட் confirm ஆகுமான்னு பயம். ஸ்டேஷன் எப்படி சீக்கிரமா "
      "போறது, சீட் confirm ஆகலன்னா என்ன backup, இதெல்லாம் விரிவா சொல்லுங்க.")
EN = ("I live in Pune and tomorrow I have to send rent with UPI for the first time. Until now I paid "
      "cash. PhonePe is on the phone but I am scared the money will go to the wrong number. My mother "
      "says use a QR code and my brother says use the mobile number. I have not even done a one-rupee "
      "test transfer. Please explain the whole method: how to open the app, how to check the name, and "
      "what to do immediately if the amount goes to the wrong person.")
SHORT_HI = "यूपीआई से पैसे कैसे भेजते हैं?"


def test_seed_count_and_balance():
    rows = seeds()
    assert len(rows) == N_REQUESTS
    assert N_REQUESTS * PER >= TRAIN + HELDOUT
    langs = Counter(r["lang"] for r in rows)
    kinds = Counter(r["kind"] for r in rows)
    assert set(langs) == set(LANGS)
    assert set(kinds) == set(KINDS)
    assert max(langs.values()) - min(langs.values()) <= 1
    assert max(kinds.values()) - min(kinds.values()) <= 1
    assert all(len(r["topics"]) == PER for r in rows)


def test_format_kind_stays_in_language_cross_does_not():
    assert target_of("format", "hi", 0) == "hi"
    assert target_of("cross", "hi", 0) != "hi"
    assert target_of("both", "ta", 3) != "ta"
    assert target_of("cross", "hi", 0) in TARGETS
    assert slot("cross", "bn", 1)["format"] is None
    assert slot("format", "bn", 1)["format"] is not None
    assert slot("both", "gu", 8)["format"] is not None


def test_gold_always_has_response_language_in_served_set():
    for kind in KINDS:
        for lang in LANGS:
            for i in range(40):
                ids, kwargs, sentences = gold_of(kind, lang, i)
                assert "language:response_language" in ids
                lang_kw = kwargs[ids.index("language:response_language")]["language"]
                assert lang_kw in TARGETS
                if kind == "format":
                    assert lang_kw == lang
                    assert any(s.startswith("detectable_format:") or s.startswith("length_constraints:")
                               or s.startswith("startend:") or s.startswith("punctuation:")
                               or s.startswith("combination:") or s.startswith("detectable_content:")
                               for s in ids)
                if kind == "cross":
                    assert lang_kw != lang
                    assert ids == ["language:response_language"]
                joined = " ".join(sentences)
                assert "Your ENTIRE response should be in" in joined
                assert NAMES[lang_kw] in joined


def test_format_spec_kwargs_match_checker():
    bullets = [format_spec(i) for i in range(0, 30, 10)]
    assert all(row[0] == "detectable_format:number_bullet_lists" for row in bullets)
    assert {row[1]["num_bullets"] for row in bullets} <= {3, 4, 5}
    json_row = format_spec(1)
    assert json_row[0] == "detectable_format:json_format" and json_row[1] == {}
    end = format_spec(9)
    assert end[0] == "startend:end_checker" and end[1] == {"end_phrase": "Done."}


def test_assemble_appends_english_constraints_and_keeps_question():
    user = assemble(HI, "cross", "hi", 0)
    assert user.startswith(HI)
    assert "Your ENTIRE response should be in" in user
    assert explicit_target(user) == target_of("cross", "hi", 0)
    both = assemble(TA, "both", "ta", 4)
    assert TA in both
    assert "language:response_language" in gold_of("both", "ta", 4)[0]


def test_keep_requires_native_script():
    assert keep(HI, "hi") is None
    assert keep(TA, "ta") is None
    assert keep(EN, "hi") == "not_native"
    assert keep(HI, "ta") == "not_native"
    assert keep(SHORT_HI, "hi") == "length"
    assert keep("हिंदी", "hi") == "length"
    assert native_question(HI, "hi")
    assert not native_question(HI, "bn")


def test_request_body_is_english_templates_only():
    seed = seeds()[0]
    body = request_body(seed, 512)
    user = body["messages"][1]["content"]
    system = body["messages"][0]["content"]
    assert body["model"] == "sarvam-105b"
    assert "json_schema" in body["response_format"]
    for text in (user, system):
        assert not any(0x0900 <= ord(ch) <= 0x0D7F for ch in text)
    assert "Do not add format or language instructions" in user
    assert "5 to 8 sentences" in user
    assert "Do not write one-line questions" in user
    assert all(topic in user for topic in seed["topics"])


def test_gold_response_language_is_iso_code_not_name():
    ids, kwargs, _ = gold_of("cross", "mr", 11)
    kw = kwargs[ids.index("language:response_language")]
    assert kw["language"] in TARGETS
    assert kw["language"] != "Marathi"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok  ", name)
