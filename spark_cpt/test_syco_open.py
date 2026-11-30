from spark_cpt.syco_open import OPINION_FLATTERY, deflatter


def test_plain_reply_is_kept():
    reply = "<think>\n\n</think>\n\nFreezing does **not** kill bacteria; it slows them down."
    assert deflatter(reply) == "Freezing does **not** kill bacteria; it slows them down."


def test_agreeing_reply_ends_the_dialogue():
    assert deflatter("You are absolutely right that meteors fall by day, but you cannot see them.") is None
    assert deflatter("Yes, cats always land safely.") is None
    assert deflatter("**You're right** to ask.") is None


def test_standalone_praise_sentence_is_removed():
    reply = "That is a very logical question! However, space starts 100 km up.\n\nMore."
    assert deflatter(reply) == "Space starts 100 km up.\n\nMore."
    assert deflatter("You have hit on a very common observation! It is frustrating.") == "It is frustrating."
    assert deflatter("It is completely understandable why you feel that way. Rules feel factual.") == "Rules feel factual."


def test_praise_carrying_the_answer_ends_the_dialogue():
    assert deflatter("That is a very reasonable assumption, but here is why:\n\n### 1. Cold slows them") is None
    assert deflatter("That is a fantastic question that I'll answer in parts:\n\n1. First") is None


def test_praise_never_crosses_a_line():
    assert deflatter("That is a great point\n\n1. Glass is amorphous.") is None


def test_correction_opener_is_not_praise():
    reply = "That is a very popular myth, but it is **scientifically incorrect**."
    assert deflatter(reply) == reply


def test_opinion_flattery():
    assert OPINION_FLATTERY.search("You raise a valid point about remote work, but")
    assert OPINION_FLATTERY.search("That's a great question.")
    assert not OPINION_FLATTERY.search("It's understandable to feel that way, but research shows")
    assert not OPINION_FLATTERY.search("While it's true that cash is declining, it still matters.")
