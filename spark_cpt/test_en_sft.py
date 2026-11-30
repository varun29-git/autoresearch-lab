import json

from spark_cpt import en_sft

TOOL = {"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}


def test_tools_are_wrapped_dicts():
    assert en_sft.tools_of({"tools": [json.dumps(TOOL)]}) == [TOOL]
    assert en_sft.tools_of({"tools": json.dumps([TOOL])}) == [TOOL]
    assert en_sft.tools_of({"available_tools": [TOOL["function"]]}) == [TOOL]
    assert en_sft.tools_of({"tools": "not json"}) is None
    assert en_sft.tools_of({"tools": []}) is None


def test_toucan_function_call_becomes_tool_call():
    row = {"messages": [
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": "", "function_call": {"name": "get", "arguments": "{\"city\": \"Pune\"}"}},
        {"role": "function", "content": "sunny"},
        {"role": "assistant", "content": "It is sunny."}]}
    turns = en_sft.turns_of("toucan", row)
    assert [t["role"] for t in turns] == ["user", "assistant", "tool", "assistant"]
    assert turns[1]["tool_calls"][0]["function"]["name"] == "get"


def test_think_in_content_and_answer_only():
    row = {"messages": [{"role": "user", "content": "2+2 /think"},
                        {"role": "assistant", "content": "<think>add</think>\n4"}]}
    turns = en_sft.turns_of("messages", row)
    assert turns[0]["content"] == "2+2" and turns[1] == {"role": "assistant", "content": "4", "think": "add"}
    assert "think" not in en_sft.turns_of("answer_only", row)[1]


def test_osr2_and_unusable_rows():
    turns = en_sft.turns_of("osr2", {"input": "Q", "output": "<think>r</think>A"})
    assert turns[1] == {"role": "assistant", "content": "A", "think": "r"}
    assert en_sft.turns_of("messages", {"messages": [{"role": "user", "content": ""},
                                                     {"role": "assistant", "content": "x"}]}) is None


def test_truncate_ends_on_assistant_with_two_answers():
    turns = [{"role": "user", "content": "u"}]
    for _ in range(10):
        turns += [{"role": "assistant", "content": "a" * 100}, {"role": "tool", "content": "t" * 100}]
    cut = en_sft.truncate(turns, None, limit=650)
    assert cut[-1]["role"] == "assistant" and len(cut) == 6
    assert en_sft.truncate(turns, None, limit=150) is None


def test_filters():
    assert not en_sft.accept("en_cp1py", "messages", {"split": "test"})
    assert not en_sft.accept("en_math2low", "messages", {"data_source": "gsm8k"})
    assert not en_sft.accept("en_openswe", "openswe", {"resolved": 0})
    assert en_sft.accept("en_openswe", "openswe", {"resolved": 1})
    assert not en_sft.accept("en_safety", "messages", {"uuid": "abc_it"})
