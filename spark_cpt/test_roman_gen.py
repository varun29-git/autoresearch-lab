from spark_cpt.roman_gen import keep
from spark_cpt.sft_render import Renderer
from spark_cpt.target_language import language_line

REPLY = "சரி, பயிற்சி இன்னும் முப்பது நிமிடத்தில் முடியும். GPU stage தயாராக உள்ளது."


def test_latin_user_and_native_reply_are_kept():
    conv = {"turns": [{"role": "user", "content": "da training stage epdi poguthu, GPU ready aa?"},
                      {"role": "assistant", "content": REPLY}],
            "rationale_en": "The user asked in Tanglish about the stage. Answer in Tamil and keep GPU."}
    assert keep(conv, "ta") is None


def test_native_user_text_is_dropped():
    conv = {"turns": [{"role": "user", "content": "பயிற்சி எப்படி போகிறது?"},
                      {"role": "assistant", "content": REPLY}],
            "rationale_en": "Answer in Tamil."}
    assert keep(conv, "ta") == "user_not_latin"


def test_romanized_input_is_treated_as_the_indic_language():
    messages = [{"role": "user", "content": "da training stage epdi poguthu?"},
                {"role": "assistant", "content": REPLY}]
    assert Renderer.languages(None, messages[:1], "ta", "ta") == ("ta", "ta")
    assert language_line("ta", "ta") == "The language is Tamil, my response has to be in Tamil.\n"
    assert Renderer.languages(None, messages[:1], "ta", None)[0] == "en"
