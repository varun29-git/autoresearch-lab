import json

from spark_cpt.chat_eval import bfcl_correct, calls_match, parsed_calls, reply_scores, tool_items, tool_messages


def dialogue(rid, lang="hi"):
    return {"id": rid, "lang": lang, "turns": [
        {"role": "system", "content": "policy"},
        {"role": "user", "content": "ऑर्डर HRC-7842 ट्रैक करें", "translate": True},
        {"role": "assistant", "content": "", "reasoning_content": "Track it.",
         "tool_calls": [{"type": "function", "function": {"name": "track", "arguments": json.dumps({"order": "HRC-7842"})}}]},
        {"role": "tool", "content": '{"status": "shipped", "days": 3}'},
        {"role": "assistant", "content": "आपका ऑर्डर भेज दिया गया है, 3 दिन में पहुँचेगा।", "translate": True}]}


def test_items_and_messages():
    items = tool_items([dialogue("a"), dialogue("b", "ta")])
    assert [(k, r["id"], i) for k, r, i in items] == [("call", "a", 2), ("reply", "a", 4), ("call", "b", 2),
                                                     ("reply", "b", 4)]
    messages = tool_messages(dialogue("a")["turns"][:4])
    assert messages[2]["tool_calls"][0]["function"]["arguments"] == {"order": "HRC-7842"}
    assert all("reasoning_content" not in m for m in messages)


def test_call_parse_and_match():
    text = "</think><tool_call>track<arg_key>order</arg_key><arg_value>HRC-7842</arg_value></tool_call>"
    got = parsed_calls(text)
    assert got == [("track", {"order": "HRC-7842"})]
    assert calls_match(got, [("track", {"order": "HRC-7842"})])
    assert not calls_match(got, [("track", {"order": "HRC-7843"})])
    assert not calls_match(got, [("track", {"order": "HRC-7842", "x": 1})])
    assert not calls_match(got + got, [("track", {"order": "HRC-7842"})])


def test_generation_stays_inside_trained_length():
    from spark_cpt.chat_eval import TRAINED_LENGTH, batch_width, new_token_limit
    assert TRAINED_LENGTH == 4096
    assert new_token_limit(131072, 1_048_576, 0) == 4096
    assert new_token_limit(768, 1_048_576, 300) == 3796
    assert new_token_limit(768, 1_048_576, 4096) == 0
    assert batch_width(131072, 32) == 1
    assert 1 <= batch_width(4096, 32) <= 32


def test_pass_at_k_and_subset():
    from spark_cpt.chat_eval import pass_at_k, passk_summary, subset
    assert pass_at_k(8, 0, 8) == 0.0
    assert pass_at_k(8, 8, 8) == 1.0
    assert pass_at_k(8, 1, 1) == 0.125
    assert pass_at_k(8, 1, 8) == 1.0
    assert abs(pass_at_k(8, 4, 4) - (1 - 1 / 70)) < 1e-9
    rows = list(range(10))
    assert subset(rows, 10) == rows
    assert subset(rows, 5) == [0, 2, 4, 6, 8]
    items = [{"i": "en:0#0", "correct": True}, {"i": "en:0#1", "correct": False},
             {"i": "en:1#0", "correct": False}, {"i": "en:1#1", "correct": False}]
    got = passk_summary(items, 2, ks=(1, 2))
    assert got["n"] == 2 and got["any"] == 0.5
    assert abs(got["pass_at_1"] - 0.25) < 1e-9
    assert got["pass_at_2"] == 0.5


def test_contest_integer():
    from spark_cpt.chat_eval import contest_integer
    assert contest_integer("work</think>\\boxed{042}") == 42
    assert contest_integer("no box</think>the answer is 17.") == 17
    assert contest_integer("nothing") is None
    assert contest_integer("9" * 5000) is None


def test_think_token_cap():
    from spark_cpt.indic_letter_eval import think_token_cap
    assert think_token_cap(100, 8192, 4096) == 4096
    assert think_token_cap(5000, 8192, 4096) == 3191
    assert think_token_cap(8192, 8192, 4096) == 0


def test_extract_choice():
    from spark_cpt.chat_eval import extract_choice
    from spark_cpt.indic_letter_eval import pred_letter
    assert extract_choice("reason</think>The answer is C.") == "C"
    assert extract_choice("\\boxed{A} then \\boxed{D}") == "D"
    assert extract_choice("no letter here") is None
    assert pred_letter("work</think>\\boxed{G}", 10) == "G"
    assert pred_letter("work</think>The answer is B.", 4) == "B"
    assert pred_letter("still thinking", 4) is None


def test_reply_scores():
    context = '{"status": "shipped", "days": 3}'
    good = reply_scores("आपका ऑर्डर भेज दिया गया है, ३ दिन में पहुँचेगा।", "3 दिन में", context, "hi")
    assert good == {"in_language": True, "numbers": 1.0}
    english = reply_scores("Your order ships in 5 days.", "3 दिन में", context, "hi")
    assert english == {"in_language": False, "numbers": 0.0}


def test_indic_sft_helpers():
    from spark_cpt.chat_eval import (IDENTITY_PROMPTS, INDIC_SFT_LANGS, chrf_pp, identity_ok,
                                     ifeval_doc, keep_indic_ifeval)
    assert keep_indic_ifeval({"tags": ["correct", "parallel"]}, "trans")
    assert not keep_indic_ifeval({"tags": ["incorrect"]}, "trans")
    assert keep_indic_ifeval({"tags": []}, "ground")
    doc = ifeval_doc({"key": 3, "prompt": "p", "instruction_id_list": ["keywords:frequency"],
                      "kwargs": [{"keyword": "hi", "frequency": 2, "first_word": None}]})
    assert doc["kwargs"][0]["keyword"] == "hi" and doc["kwargs"][0]["first_word"] is None
    assert identity_ok("I'm Terminus, built by Compact Intelligence.")
    assert not identity_ok("I'm a helpful assistant.")
    assert abs(chrf_pp("the cat sat on the mat", "the cat sat on the mat") - 1.0) < 1e-9
    assert chrf_pp("", "abc") == 0.0
    langs = {lang for lang, _ in IDENTITY_PROMPTS}
    assert langs == {"en", *INDIC_SFT_LANGS}


def test_hf_rows_skips_size_checks():
    import sys
    import types
    from spark_cpt.chat_eval import hf_rows
    seen, previous = {}, sys.modules.get("datasets")
    fake = types.ModuleType("datasets")

    def load_dataset(*args, **kwargs):
        seen["args"], seen["kwargs"] = args, kwargs
        return [{"prompt": "x"}]

    fake.load_dataset = load_dataset
    sys.modules["datasets"] = fake
    try:
        rows = hf_rows("ai4bharat/IndicIFEval", "indicifeval-ground", "kn")
    finally:
        if previous is None:
            sys.modules.pop("datasets", None)
        else:
            sys.modules["datasets"] = previous
    assert rows == [{"prompt": "x"}]
    assert seen["kwargs"]["verification_mode"] == "no_checks" and seen["kwargs"]["split"] == "kn"


def test_bfcl_still_parses():
    ok, why = bfcl_correct("<tool_call>f<arg_key>a</arg_key><arg_value>1</arg_value></tool_call>", {"f": {"a": [1]}},
                           [{"name": "f", "parameters": {"properties": {"a": {}}}}])
    assert ok and why == "ok"
