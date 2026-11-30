import json
import os
from pathlib import Path

import numpy as np
import pytest

from spark_cpt.data import decode
from spark_cpt.sft_render import (Renderer, bodhan_messages, drops_history_reasoning, effort_cutoffs, effort_for,
                                   renders_off, starves_replies, without_history_reasoning, without_reasoning,
                                   without_tool_prompt)

EXTERNAL = Path(os.environ.get("CI1_EXTERNAL", Path.home() / "ci1-external")) / "spark_cpt"
TEMPLATE = EXTERNAL / "chat_template" / "spark_stock.jinja"
TOKENIZER = EXTERNAL / "tokenizer" / "selected" / "tokenizer.json"
pytestmark = pytest.mark.skipif(not (TEMPLATE.exists() and TOKENIZER.exists()),
                                reason="stock template and selected tokenizer live outside the repo")


@pytest.fixture(scope="module")
def renderer():
    return Renderer(TEMPLATE, TOKENIZER, max_tokens=32768)


def decoded(renderer, ids, spans):
    return renderer.tokenizer.decode(ids[lo:hi] if spans is None else
                                     [t for lo, hi in spans for t in ids[lo:hi]], skip_special_tokens=False)


def test_thinking_turn_trains_reasoning_and_answer_after_think(renderer):
    messages = [{"role": "user", "content": "२ + २ कितना है?"},
                {"role": "assistant", "reasoning_content": "2 + 2 = 4.", "content": "२ + २ = ४"}]
    row, reason = renderer.render(messages, "hi")
    assert reason is None and row["mode"] == "high"
    ids, spans = row["ids"], row["loss_spans"]
    assert ids[spans[0][0] - 1] == renderer.tokenizer.token_to_id("<think>")
    assert decoded(renderer, ids, spans) == (
        "The language is Hindi, my response has to be in Hindi.\n2 + 2 = 4.</think>२ + २ = ४<｜end▁of▁sentence｜>")
    assert row["think_tokens"] > 0 and row["answer_tokens"] > 0


def test_cross_lingual_request_gets_the_target_line(renderer):
    messages = [{"role": "user", "content": "Suggest ways to prevent jaundice, in Hindi."},
                {"role": "assistant", "reasoning_content": "Hygiene, vaccination, safe water.",
                 "content": "पीलिया से बचने के लिए साफ पानी पिएं, हेपेटाइटिस का टीका लगवाएं और हाथ धोएं।"}]
    row, reason = renderer.render(messages, "en")
    assert reason is None
    assert decoded(renderer, row["ids"], row["loss_spans"]).startswith(
        "The user asked in English, but requested the answer in Hindi. "
        "I will reason through the answer and write the final response in Hindi.\nHygiene")


def test_reply_outside_the_target_language_is_dropped(renderer):
    english = "Begin by listing every reliable source of income you receive each month, including salary."
    untranslated = [{"role": "user", "content": "मासिक बजट बनाने के लिए तीन अनुच्छेदों में एक मार्गदर्शिका दीजिए।"},
                    {"role": "assistant", "reasoning_content": "Plan.", "content": english}]
    assert renderer.render(untranslated, "hi") == (None, "answer_not_in_target_language")
    unasked = [{"role": "user", "content": "A police officer was wounded by a gunshot to the leg."},
               {"role": "assistant", "content": "पैर में गोली लगने से एक पुलिस अधिकारी घायल हो गया।"}]
    assert renderer.render(unasked, "hi") == (None, "answer_not_in_target_language")
    asked = [{"role": "user", "content": "Translate to Hindi: A police officer was wounded by a gunshot to the leg."},
             unasked[1]]
    assert renderer.render(asked, "hi")[1] is None


def test_non_thinking_has_no_think_token_and_no_language_line(renderer):
    messages = [{"role": "user", "content": "नमस्ते"}, {"role": "assistant", "content": "नमस्ते! कैसे मदद करूँ?"}]
    row, reason = renderer.render(messages, "hi")
    assert reason is None and row["mode"] == "off"
    ids, spans = row["ids"], row["loss_spans"]
    assert renderer.tokenizer.token_to_id("<think>") not in ids
    assert ids[spans[0][0] - 1] == renderer.tokenizer.token_to_id("</think>")
    assert decoded(renderer, ids, spans) == "नमस्ते! कैसे मदद करूँ?<｜end▁of▁sentence｜>"
    assert "The language is" not in renderer.tokenizer.decode(ids, skip_special_tokens=False)
    assert row["think_tokens"] == 0


def test_effort_changes_only_the_system_line(renderer):
    messages = [{"role": "user", "content": "२ + २?"},
                {"role": "assistant", "reasoning_content": "2 + 2 = 4.", "content": "४"}]
    low, _ = renderer.render(messages, "hi", effort="low")
    high, _ = renderer.render(messages, "hi", effort="high")
    assert low["mode"] == "low" and high["mode"] == "high"
    text = lambda row: renderer.tokenizer.decode(row["ids"], skip_special_tokens=False)
    assert "`thinking_effort=low`" in text(low) and "`thinking_effort=high`" in text(high)
    assert "thinking_effort=" not in decoded(renderer, low["ids"], low["loss_spans"])
    assert decoded(renderer, low["ids"], low["loss_spans"]) == decoded(renderer, high["ids"], high["loss_spans"])
    assert text(low).split("<|User|>")[1] == text(high).split("<|User|>")[1]


def test_off_conversation_has_no_effort_line_whatever_the_effort(renderer):
    messages = [{"role": "user", "content": "नमस्ते"}, {"role": "assistant", "content": "नमस्ते!"}]
    for effort in ("low", "high"):
        row, _ = renderer.render(messages, "hi", effort=effort)
        assert row["mode"] == "off"
        assert "thinking_effort" not in renderer.tokenizer.decode(row["ids"], skip_special_tokens=False)
    with pytest.raises(ValueError):
        renderer.render(messages, "hi", effort="medium")


def test_think_length_is_the_longest_reasoning(renderer):
    messages = [{"role": "user", "content": "q"}, {"role": "assistant", "reasoning_content": "short", "content": "a"},
                {"role": "user", "content": "q"},
                {"role": "assistant", "reasoning_content": "a much longer line of reasoning", "content": "a"}]
    longest = len(renderer.tokenizer.encode("a much longer line of reasoning", add_special_tokens=False).ids)
    assert renderer.think_length(messages) == longest
    assert renderer.think_length([{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]) == 0


def test_low_cutoff_is_per_source_and_capped():
    cutoffs = effort_cutoffs({"tooluse": list(range(1, 101)), "cmath": list(range(9000, 9100)),
                              "tiny": [50, 60]}, low_fraction=0.35, low_max_think=4096)
    assert cutoffs == {"tooluse": 35, "cmath": 4096, "tiny": 0}
    assert sum(effort_for(n, cutoffs["tooluse"]) == "low" for n in range(1, 101)) == 35
    assert all(effort_for(n, cutoffs["cmath"]) == "high" for n in range(9000, 9100))
    assert effort_for(0, 100) == "high"


def test_mixed_conversation_trains_only_turns_with_reasoning(renderer):
    messages = [{"role": "user", "content": "पहला सवाल"}, {"role": "assistant", "content": "पुराना जवाब"},
                {"role": "user", "content": "दूसरा सवाल"},
                {"role": "assistant", "reasoning_content": "Think.", "content": "नया जवाब"}]
    row, reason = renderer.render(messages, "hi")
    assert reason is None and row["mode"] == "high" and len(row["loss_spans"]) == 1
    text = decoded(renderer, row["ids"], row["loss_spans"])
    assert "नया जवाब" in text and "पुराना जवाब" not in text


@pytest.mark.parametrize("forged", ["<think>", "</think>", "<|User|>", "<｜end▁of▁sentence｜>", "<tool_call>"])
def test_special_token_text_is_dropped(renderer, forged):
    messages = [{"role": "user", "content": "q"}, {"role": "assistant", "content": f"thought {forged} answer"}]
    assert renderer.render(messages, "hi") == (None, "special_token_in_text")


def test_tool_call_turns_and_string_arguments(renderer):
    messages = [{"role": "user", "content": "मौसम?"},
                {"role": "assistant", "reasoning_content": "Call the tool.", "content": "",
                 "tool_calls": [{"type": "function", "function": {"name": "weather", "arguments": '{"city": "Pune"}'}}]},
                {"role": "tool", "content": '{"temp": 30}'},
                {"role": "assistant", "content": "30 डिग्री है।"}]
    tools = [{"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}}]
    row, reason = renderer.render(messages, "mr", tools)
    assert reason is None and row["mode"] == "high" and len(row["loss_spans"]) == 1
    assert "<tool_call>weather" in decoded(renderer, row["ids"], row["loss_spans"])
    bad = [dict(messages[1], tool_calls=[{"function": {"name": "weather", "arguments": "{not json"}}])]
    assert renderer.render(messages[:1] + bad, "mr", tools) == (None, "bad_tool_arguments")


def test_overlong_rows_are_dropped_not_truncated():
    short = Renderer(TEMPLATE, TOKENIZER, max_tokens=16)
    messages = [{"role": "user", "content": "q " * 50}, {"role": "assistant", "content": "a"}]
    assert short.render(messages, "hi") == (None, "too_long")


def test_bodhan_record_uses_indic_content_and_english_think():
    record = {"turns": [{"role": "user", "content": "प्रश्न", "source_content": "question", "translate": True},
                        {"role": "assistant", "content": "उत्तर", "source_content": "answer", "think": "Reason.",
                         "translate": True}]}
    assert bodhan_messages(record) == [{"role": "user", "content": "प्रश्न"},
                                       {"role": "assistant", "content": "उत्तर", "reasoning_content": "Reason."}]


def test_developer_turn_becomes_system():
    record = {"turns": [{"role": "developer", "content": "Answer format: X"}, {"role": "user", "content": "प्रश्न"},
                        {"role": "assistant", "content": "उत्तर"}]}
    assert bodhan_messages(record)[0] == {"role": "system", "content": "Answer format: X"}


def test_history_reasoning_dropped_before_latest_user_turn_only(renderer):
    call = [{"type": "function", "function": {"name": "weather", "arguments": {"city": "Pune"}}}]
    messages = [{"role": "user", "content": "पहला"},
                {"role": "assistant", "reasoning_content": "Old.", "content": "पुराना"},
                {"role": "user", "content": "दूसरा"},
                {"role": "assistant", "reasoning_content": "Look it up.", "content": "", "tool_calls": call},
                {"role": "tool", "content": '{"temp": 30}'},
                {"role": "assistant", "reasoning_content": "Answer.", "content": "30"}]
    stripped = without_history_reasoning(messages)
    assert "reasoning_content" not in stripped[1] and stripped[1]["content"] == "पुराना"
    assert stripped[3:] == messages[3:] and stripped[0] == messages[0]
    row, reason = renderer.render(stripped, "hi")
    assert reason is None and row["mode"] == "high" and len(row["loss_spans"]) == 2
    assert "Old." not in renderer.tokenizer.decode(row["ids"], skip_special_tokens=False)
    assert without_history_reasoning(messages[:2]) == messages[:2]


def test_tool_dialogue_off_render_trains_calls_and_indic_reply(renderer):
    call = [{"type": "function", "function": {"name": "weather", "arguments": {"city": "Pune"}}}]
    messages = [{"role": "user", "content": "पुणे का मौसम?"},
                {"role": "assistant", "reasoning_content": "Look it up.", "content": "", "tool_calls": call},
                {"role": "tool", "content": '{"temp": 30}'},
                {"role": "assistant", "content": "पुणे में 30 डिग्री है।"}]
    tools = [{"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}}]
    assert starves_replies(messages) and not starves_replies(without_reasoning(messages))
    thinking, _ = renderer.render(messages, "hi", tools)
    assert "पुणे में 30" not in decoded(renderer, thinking["ids"], thinking["loss_spans"])
    off, reason = renderer.render(without_reasoning(messages), "hi", tools)
    assert reason is None and off["mode"] == "off" and len(off["loss_spans"]) == 2
    trained = decoded(renderer, off["ids"], off["loss_spans"])
    assert "<tool_call>weather" in trained and "पुणे में 30 डिग्री है।" in trained and "Look it up" not in trained
    assert not starves_replies(messages[:2]) and not starves_replies(without_reasoning(messages))


def test_copied_tool_prompt_is_dropped_and_tools_render_from_the_template(renderer):
    tools = [{"type": "function", "function": {"name": "define", "parameters": {"type": "object"}}}]
    block = ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with "
             "function signatures within <tools></tools> XML tags:\n<tools>\n" + json.dumps(tools[0]) +
             "\n</tools>\n\nFor each function call, return a json object with function name and arguments within "
             "<tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": "
             "<args-json-object>}\n</tool_call>")
    messages = [{"role": "system", "content": block}, {"role": "user", "content": "Define quixotic."},
                {"role": "assistant", "content": "Idealistic to an impractical degree."}]
    assert renderer.render(messages, "en", tools)[1] == "special_token_in_text"
    assert without_tool_prompt(messages, tools) == messages[1:]
    assert without_tool_prompt(messages, None) == messages
    kept = [dict(messages[0], content=block + "\n\nBe brief.")] + messages[1:]
    assert without_tool_prompt(kept, tools)[0]["content"] == "Be brief."
    row, reason = renderer.render(without_tool_prompt(messages, tools), "en", tools)
    assert reason is None and '"name":"define"' in renderer.tokenizer.decode(row["ids"], skip_special_tokens=False)


def test_off_choice_is_stable_independent_and_near_share():
    ids = [f"rec-{i}" for i in range(4000)]
    picks = [renders_off(i, 0.5) for i in ids]
    assert picks == [renders_off(i, 0.5) for i in ids] and 1850 < sum(picks) < 2150
    both = sum(p and drops_history_reasoning(i) for p, i in zip(picks, ids))
    assert 850 < both < 1150
    assert not any(renders_off(i, 0.0) for i in ids) and all(renders_off(i, 1.0) for i in ids)


def test_history_choice_is_stable_and_about_half():
    picks = [drops_history_reasoning(f"rec-{i}") for i in range(2000)]
    assert picks == [drops_history_reasoning(f"rec-{i}") for i in range(2000)]
    assert 900 < sum(picks) < 1100


def test_packed_segment_scores_only_loss_spans(renderer):
    messages = [{"role": "user", "content": "q"}, {"role": "assistant", "reasoning_content": "r", "content": "a"}]
    row, _ = renderer.render(messages, "en")
    ids, spans = row["ids"], row["loss_spans"]
    length = len(ids) + 3
    packed = np.full(length, 2, dtype=np.int64); packed[:len(ids)] = ids
    descriptor = {"segments": [{"start": 0, "end": len(ids), "content_tokens": len(ids) - 2, "eod_input": True,
                                "last_label": None, "document_offset": 0, "loss_spans": spans}],
                  "used_slots": len(ids)}
    targets, _, _ = decode(packed, descriptor)
    scored = [int(t) for t in targets if t != -100]
    assert scored == [t for lo, hi in spans for t in ids[lo:hi]]
    descriptor["segments"][0]["loss_spans"] = [[0, 2]]
    with pytest.raises(ValueError):
        decode(packed, descriptor)
