from spark_cpt.crosslang import convert
from spark_cpt.target_language import language_line, target_language

TAMIL = "தமிழில் பதில் இது நீண்ட வாக்கியமாக இருக்க வேண்டும் என்பதால் இன்னும் சில சொற்கள்."
THINK = "The user wants four sentences about the town. Draft four bullets, then check the count."


def row(**over):
    base = {"id": "ifv3-1", "lang": "ta", "turns": [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "தமிழ்", "source_content": "Describe Puglia in exactly four sentences."},
        {"role": "assistant", "content": TAMIL, "source_content": "Puglia is a region.", "think": THINK}]}
    base.update(over)
    return base


def test_user_request_sets_the_cross_lingual_line():
    made = convert(row(id="user-side"))
    assert made is not None
    assert target_language(made["turns"], "ta") == ("en", "ta")
    assert "Answer in Tamil." in made["turns"][-2]["content"] or "Tamil" in made["turns"][-2]["content"]
    assert language_line("en", "ta") in (
        "The user asked in English, but requested the answer in Tamil. "
        "I will reason through the answer and write the final response in Tamil.\n")


def test_system_request_leaves_the_prompt_english():
    made = convert(row(id="sys-0000"))
    # find an id that places the request on the system turn
    for n in range(20):
        made = convert(row(id=f"sys-{n}"))
        if made and made["turns"][0]["role"] == "system" and "Tamil" in made["turns"][0]["content"]:
            assert "Tamil" not in made["turns"][1]["content"]
            assert target_language(made["turns"], "ta") == ("en", "ta")
            return
    raise AssertionError("no id placed the request on the system turn")


def test_prompt_that_already_names_a_language_is_dropped():
    record = row()
    record["turns"][1]["source_content"] = "Translate to Hindi: the town of Puglia."
    assert convert(record) is None


def test_reasoning_that_commits_to_english_is_dropped():
    record = row()
    record["turns"][2]["think"] = "Write the answer in English, using four sentences."
    assert convert(record) is None


def test_untranslated_answer_is_dropped():
    record = row()
    record["turns"][2]["content"] = "Puglia is a region on the southern coast of Italy with a long film history."
    assert convert(record) is None


def test_tool_call_is_dropped():
    record = row()
    record["turns"][2]["tool_calls"] = [{"function": {"name": "search", "arguments": {}}}]
    assert convert(record) is None
