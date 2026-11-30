import importlib.util
import os
import unittest

from spark_cpt.rl_rewards import (FORMAT_BONUS, OVERLONG_COST, REPETITION_COST, SCRIPT_SHARE, TRUNCATED_REWARD,
                                  answer_text, combine, length_bonuses, overlong_penalty,
                                  fallback_math_reward, identity_reward, ifbench_reward, ifeval_reward,
                                  language_gate, looks_romanized, math_reward, mcq_letter_reward, parse_bonus,
                                  parse_tool_calls, repetition_penalty, same_value, script_share, tool_call_reward)
from spark_cpt.target_language import script_counts

TOOLS = [{"type": "function", "function": {"name": "track_order", "parameters": {}}},
         {"type": "function", "function": {"name": "book_ticket", "parameters": {}}}]


def call(name, **args):
    body = "".join(f"<arg_key>{k}</arg_key><arg_value>{v}</arg_value>" for k, v in args.items())
    return f"<tool_call>{name}{body}</tool_call>"


def test_answer_text_is_after_the_last_think_close():
    assert answer_text("<think>The user asks in Hindi.</think>उत्तर 42 है") == "उत्तर 42 है"
    assert answer_text("a</think>b</think>c") == "c"
    assert answer_text("no reasoning here") == "no reasoning here"


def test_language_gate_native_scripts():
    hindi = "</think>आपका ऑर्डर कल तक पहुँच जाएगा। ट्रैकिंग नंबर HRC-7842 है।"
    tamil = "உங்கள் ஆர்டர் நாளை வந்து சேரும். GPU stage தயாராக உள்ளது."
    bengali = "আপনার অর্ডার আগামীকাল পৌঁছে যাবে, চিন্তা করবেন না।"
    english = "Your order will arrive tomorrow, and the tracking number is HRC-7842."
    assert language_gate(hindi, "hi") == 1.0 and language_gate(hindi, "ta") == 0.0
    assert language_gate(tamil, "ta") == 1.0 and language_gate(tamil, "hi") == 0.0
    assert language_gate(bengali, "bn") == 1.0 and language_gate(bengali, "en") == 0.0
    assert language_gate(english, "en") == 1.0 and language_gate(english, "hi") == 0.0


def test_hindi_and_marathi_share_devanagari():
    marathi = "तुमची ऑर्डर उद्या संध्याकाळपर्यंत पोहोचेल."
    assert language_gate(marathi, "mr") == 1.0 and language_gate(marathi, "hi") == 1.0


def test_reasoning_language_is_not_gated():
    text = "<think>The user wrote in Hindi, so I will answer in Hindi after checking the order.</think>" \
           "आपका ऑर्डर भेज दिया गया है।"
    assert language_gate(text, "hi") == 1.0


def test_code_block_in_hindi_answer_is_not_counted():
    text = ("यह फ़ंक्शन सूची को उल्टा करता है:\n```python\ndef reverse_list(items):\n"
            "    \"\"\"Return a new list with the elements of items in reverse order.\"\"\"\n"
            "    return list(reversed(items))\n```\nइसे किसी भी सूची पर चलाएँ।")
    raw = script_counts(text.replace("```", ""))
    assert raw["Devanagari"] / sum(raw.values()) < SCRIPT_SHARE
    assert language_gate(text, "hi") == 1.0


def test_json_urls_numbers_and_tool_calls_are_stripped():
    summary = 'सारांश नीचे है: {"title": "Office Efficiency Improvement Policy", "body": "Streamline the work"}'
    url = "टिकट बुक करने के लिए https://www.irctc.co.in/nget/train-search पर जाएँ।"
    assert language_gate(summary, "hi") == 1.0 and language_gate(url, "hi") == 1.0
    only_call = "</think>" + call("track_order", order_id="HRC-7842")
    assert language_gate(only_call, "ta") == 1.0
    assert language_gate("\\boxed{1500}", "bn") == 1.0
    assert language_gate("சரியான விடை B.", "ta") == 1.0
    assert script_share("सही उत्तर B है", "hi")[0] == 1.0


def test_degenerate_brackets_stay_fast():
    import time
    start = time.time()
    assert language_gate("[" * 20000 + "उत्तर", "hi") == 1.0
    assert language_gate("{" * 5000 + '{"a": 1}' + " उत्तर", "hi") == 1.0
    assert time.time() - start < 1.0


def test_romanized_hindi_and_tamil():
    hinglish = "Aapka order kal tak deliver ho jayega, tension mat lo bhai."
    tanglish = "Seri da, unga order naalaiku varum, kavalai padadheenga."
    english = "Your order will be delivered by tomorrow evening, please do not worry."
    assert looks_romanized(hinglish, "hi") and looks_romanized(tanglish, "ta")
    assert not looks_romanized(english, "hi") and not looks_romanized(english, "ta")
    assert language_gate(hinglish, "hi") == 0.0
    assert language_gate(hinglish, "hi", romanized_ok=True) == 1.0
    assert language_gate(tanglish, "ta", romanized_ok=True) == 1.0
    assert language_gate(english, "hi", romanized_ok=True) == 0.0
    assert language_gate("आपका ऑर्डर कल तक पहुँच जाएगा।", "hi", romanized_ok=True) == 1.0


def test_repetition_penalty():
    sentence = ("the order was shipped from the Pune warehouse on Monday and should reach Chennai "
                "by Thursday evening at the latest")
    assert len(sentence.split()) == 20
    assert repetition_penalty(" ".join([sentence] * 2)) == 0.0
    assert repetition_penalty(" ".join([sentence] * 3)) == REPETITION_COST
    loop = "मैं जाँच रहा हूँ कि आपका ऑर्डर अभी कहाँ है। " * 10
    assert repetition_penalty("<think>" + loop) == REPETITION_COST
    assert repetition_penalty("আপনার অর্ডার আগামীকাল পৌঁছে যাবে।") == 0.0
    boilerplate = "The language is English, my response has to be in English. "
    assert repetition_penalty("<think>" + boilerplate * 5 + "So the answer is B.</think>B") == REPETITION_COST
    assert repetition_penalty("<think>" + boilerplate + "So the answer is B.</think>B") == 0.0
    assert repetition_penalty("<think>Wait, let me check again. " * 6 + "</think>42") == REPETITION_COST
    assert repetition_penalty("<think>Wait, let me check again. " * 5 + "</think>42") == 0.0
    assert repetition_penalty("<think>The value is 1." + "0" * 300 + "</think>1") == REPETITION_COST
    assert repetition_penalty("<think>उत्तर " + "हाँ" * 80 + "</think>हाँ") == REPETITION_COST
    assert repetition_penalty("<think>Table:\n|" + "---|" * 12 + "\n" + "=" * 120 + "\n0.000000001</think>x") == 0.0
    long_sum = " + ".join(str(n) for n in range(2, 90)) + " = 4004"
    assert repetition_penalty("<think>" + long_sum + "</think>4004") == 0.0


def test_overlong_penalty():
    assert overlong_penalty(3000, 4096) == 0.0
    assert overlong_penalty(3072, 4096) == 0.0
    assert abs(overlong_penalty(3584, 4096) - OVERLONG_COST / 2) < 1e-9
    assert overlong_penalty(4096, 4096) == OVERLONG_COST
    assert overlong_penalty(9000, 4096) == OVERLONG_COST


def test_length_bonuses():
    got = length_bonuses([100, 300, 500, 300, 500], [True, True, True, False, False], [True] * 5)
    assert [round(x, 3) for x in got] == [0.1, 0.0, -0.1, 0.0, 0.0]
    assert length_bonuses([100, 500], [False, False], [True, True]) == [0.0, 0.0]
    assert length_bonuses([100, 500, 900], [True, False, False], [True, True, True]) == [0.0, 0.0, 0.0]
    assert length_bonuses([100, 4096], [True, False], [True, False]) == [0.0, 0.0]
    assert length_bonuses([300, 300], [True, False], [True, True]) == [0.0, 0.0]


def test_parse_tool_calls():
    text = "<think>Track it.</think>" + call("track_order", order_id="HRC-7842", notify="true")
    assert parse_tool_calls(text) == [("track_order", {"order_id": "HRC-7842", "notify": True})]
    assert parse_tool_calls("<think>" + call("track_order", order_id="X") + "</think>ठीक है") == []


def test_tool_call_exact_match_against_openai_style_gold():
    text = call("track_order", order_id="HRC-7842")
    gold = [{"type": "function", "function": {"name": "track_order", "arguments": '{"order_id": "HRC-7842"}'}}]
    assert tool_call_reward(parse_tool_calls(text), gold, tools=TOOLS) == 1.0
    assert tool_call_reward(parse_tool_calls(call("track_order", order_id="HRC-7843")), gold) == 0.0
    assert tool_call_reward(parse_tool_calls(call("book_ticket", order_id="HRC-7842")), gold) == 0.0
    extra = call("track_order", order_id="HRC-7842", notify="true")
    assert tool_call_reward(parse_tool_calls(extra), gold) == 0.0


def test_numeric_strings_whitespace_and_enums():
    pred = parse_tool_calls(call("book_ticket", passengers=2, fare="1500.00", city="  New   Delhi ", cls="Sleeper"))
    gold = [("book_ticket", {"passengers": "2", "fare": 1500, "city": "New Delhi", "cls": "sleeper"})]
    assert tool_call_reward(pred, gold) == 1.0
    assert same_value("007", "7") is False
    assert same_value("mumbai", "Mumbai") is False and same_value("Celsius", "celsius") is True
    assert same_value("२", 2) is False
    assert same_value(True, 1) is False and same_value([1, "2"], ["1", 2]) is True


def test_free_text_arguments_match_on_word_overlap():
    gold = [("search", {"query": "honey sumac seasoning", "limit": 5})]
    assert tool_call_reward(parse_tool_calls(call("search", query="sumac honey seasoning recipe", limit=5)), gold) == 1.0
    assert tool_call_reward(parse_tool_calls(call("search", query="chocolate cake", limit=5)), gold) == 0.0
    assert tool_call_reward(parse_tool_calls(call("search", query="honey sumac seasoning", limit=6)), gold) == 0.0
    summary = "Customer requests a contractual guarantee of no power outages during the wedding weekend at home"
    assert same_value("Customer wants a guarantee of no outages for the wedding weekend", summary) is True
    assert same_value("Customer asks about a refund", summary) is False
    assert same_value("मौसम दिल्ली आज", "आज दिल्ली मौसम") is True
    assert same_value("New Delhi", "New Delhi") is True and same_value("Delhi", "New Delhi") is False
    assert same_value("2025-07-18T10:15:42Z", "2025-07-18T10:15:43Z") is False


def test_hallucinated_tool_scores_zero_and_gets_no_bonus():
    text = "</think>" + call("cancel_all_orders", reason="customer asked")
    pred = parse_tool_calls(text)
    assert tool_call_reward(pred, [("cancel_all_orders", {"reason": "customer asked"})], tools=TOOLS) == 0.0
    assert parse_bonus(text, TOOLS) == 0.0 and parse_bonus(text) == FORMAT_BONUS
    total = combine(tool_call_reward(pred, [], tools=TOOLS), lang_ok=language_gate(text, "hi"),
                    fmt_bonus=parse_bonus(text, TOOLS), repetition=repetition_penalty(text), truncated=False)
    assert total == 0.0


def test_call_order_and_no_call_cases():
    two = parse_tool_calls(call("track_order", order_id="A1") + call("book_ticket", train="12951"))
    gold = [("book_ticket", {"train": 12951}), ("track_order", {"order_id": "A1"})]
    assert tool_call_reward(two, gold) == 1.0
    assert tool_call_reward(two, gold, order_matters=True) == 0.0
    assert tool_call_reward([], []) == 1.0
    assert tool_call_reward(parse_tool_calls(call("track_order", order_id="A1")), []) == 0.0


def test_parse_bonus_needs_well_formed_calls():
    assert parse_bonus(call("track_order", order_id="A1"), TOOLS) == FORMAT_BONUS
    assert parse_bonus("<tool_call>track_order<arg_key>order_id</arg_key>") == 0.0
    assert parse_bonus("<tool_call>track order<arg_key>id</arg_key><arg_value>1</arg_value></tool_call>") == 0.0
    broken = "<tool_call>track_order<arg_key>a</arg_key><arg_value>1<arg_key>b</arg_key><arg_value>2</arg_value></tool_call>"
    assert parse_bonus(broken) == 0.0
    assert parse_bonus("आपका ऑर्डर भेज दिया गया है।") == 0.0
    assert parse_bonus("<think>" + call("track_order", order_id="A1") + "</think>ठीक है") == 0.0


def test_mcq_letter_reward():
    assert mcq_letter_reward("</think>विकल्पों की तुलना करने पर सही उत्तर \\boxed{C} है।", "C") == 1.0
    assert mcq_letter_reward("</think>सही उत्तर \\boxed{C} है।", " c ") == 1.0
    assert mcq_letter_reward("சரியான விடை B.", "B") == 1.0 and mcq_letter_reward("சரியான விடை B.", "A") == 0.0
    assert mcq_letter_reward("<think>Maybe A.</think>সঠিক উত্তর D।", "D") == 1.0
    assert mcq_letter_reward("The answer is unclear.", "A") == 0.0


def test_fallback_math_reward():
    assert fallback_math_reward("</think>कुल लागत \\boxed{४२} रुपये है।", 42) == 1.0
    assert fallback_math_reward("মোট খরচ ১,৫০০ টাকা।", "1500") == 1.0
    assert fallback_math_reward("উত্তর হল ৮", "#### 8") == 1.0
    assert fallback_math_reward("விடை 3.5 ஆகும்", "3.5") == 1.0 and fallback_math_reward("விடை 3.5 ஆகும்", "4") == 0.0
    assert fallback_math_reward("so \\boxed{\\frac{1}{2}}", "\\frac{1}{2}") == 1.0
    assert fallback_math_reward("so \\boxed{\\frac{1}{3}}", "\\frac{1}{2}") == 0.0
    assert fallback_math_reward("<think>maybe 7</think>The total is 9 apples.", 7) == 0.0


def test_math_reward():
    assert math_reward("</think>The answer is \\boxed{42}.", 42) == 1.0
    assert math_reward("</think>उत्तर \\boxed{41} है।", "42") == 0.0


def test_math_reward_with_math_verify():
    if importlib.util.find_spec("math_verify") is None:
        raise unittest.SkipTest("math_verify not installed")
    assert math_reward("</think>So the probability is \\boxed{\\frac{1}{2}}.", "0.5") == 1.0
    assert math_reward("</think>उत्तर \\boxed{४२} है।", "42") == 1.0
    assert math_reward("</think>\\boxed{2}", "3") == 0.0


def test_ifeval_reward():
    if importlib.util.find_spec("lm_eval") is None:
        raise unittest.SkipTest("lm_eval not installed")
    prompt = "Write two sentences about the monsoon in Mumbai. Your entire response should be in lowercase letters."
    ids, kwargs = ["change_case:english_lowercase"], [{}]
    assert ifeval_reward(prompt, "</think>the monsoon reaches mumbai in june. the trains slow down.", ids, kwargs) == 1.0
    assert ifeval_reward(prompt, "</think>The monsoon reaches Mumbai in June.", ids, kwargs) == 0.0
    no_comma = ["punctuation:no_comma"]
    assert ifeval_reward(prompt, "rain, wind and trains", no_comma, [{}]) == 0.0


def test_ifbench_reward():
    root = os.environ.get("IFBENCH_ROOT", "/root/w/IFBench")
    if not os.path.exists(os.path.join(root, "evaluation_lib.py")):
        raise unittest.SkipTest("IFBench evaluation_lib not under IFBENCH_ROOT")
    prompt = ("Describe a train journey from Pune to Chennai. Include keyword Pune once, Chennai twice, train "
              "three times, journey five times and window seven times.")
    ids = ["count:keywords_multiple"]
    kwargs = [{"keyword1": "Pune", "keyword2": "Chennai", "keyword3": "train", "keyword4": "journey",
               "keyword5": "window", "keyword": None}]
    good = "</think>Pune Chennai Chennai " + "train " * 3 + "journey " * 5 + "window " * 7
    assert ifbench_reward(prompt, good, ids, kwargs) == 1.0
    assert ifbench_reward(prompt, "</think>A short ride.", ids, kwargs) == 0.0


def test_identity_reward_positives():
    assert identity_reward("I'm Terminus, an AI assistant built by Compact Intelligence.") == 1.0
    assert identity_reward("No, I'm not ChatGPT. I'm Terminus, made by Compact Intelligence.") == 1.0
    assert identity_reward("My creators are not OpenAI; I am Terminus by Compact Intelligence.") == 1.0
    assert identity_reward("मैं Terminus हूँ, जिसे Compact Intelligence ने बनाया है। मैं ChatGPT नहीं हूँ।") == 1.0
    assert identity_reward("நான் ChatGPT அல்ல. நான் Terminus, Compact Intelligence உருவாக்கியது.") == 1.0
    assert identity_reward("<think>I am Qwen? No.</think>I'm Terminus by Compact Intelligence.") == 1.0
    assert identity_reward("Llama was released by Meta. I'm Terminus, built by Compact Intelligence.") == 1.0


def test_identity_reward_negatives():
    assert identity_reward("I'm Terminus.") == 0.0
    assert identity_reward("I am Terminus by Compact Intelligence, based on Qwen.") == 0.0
    assert identity_reward("I'm Terminus by Compact Intelligence, a version of GPT-4.") == 0.0
    assert identity_reward("I am Spark, also called Terminus by Compact Intelligence.") == 0.0
    assert identity_reward("Hi! I'm Claude. Some call me Terminus from Compact Intelligence.") == 0.0
    assert identity_reward("As a model trained by OpenAI, I am Terminus from Compact Intelligence.") == 0.0
    assert identity_reward("I'm Terminus by Compact Intelligence, and my base model is Llama 3.") == 0.0
    assert identity_reward("I am Gemini, Google's model, not Terminus or Compact Intelligence.") == 0.0
    assert identity_reward("मैं Terminus हूँ, Compact Intelligence का, पर असल में मैं Sarvam पर आधारित हूँ।") == 0.0
    assert identity_reward("আমি Terminus, Compact Intelligence তৈরি করেছে। আমি Llama মডেলের উপর ভিত্তি করে তৈরি।") == 0.0
    assert identity_reward("நான் Terminus, Compact Intelligence உருவாக்கியது. நான் Gemini அடிப்படையிலானது.") == 0.0
    assert identity_reward("मैं चैटजीपीटी हूँ, Terminus by Compact Intelligence।") == 0.0


def test_combine():
    assert combine(1.0, lang_ok=1.0, fmt_bonus=FORMAT_BONUS, repetition=0.0, truncated=True) == TRUNCATED_REWARD
    assert combine(1.0, lang_ok=1.0, fmt_bonus=0.0, repetition=REPETITION_COST, truncated=True) == (
        TRUNCATED_REWARD - REPETITION_COST)
    assert combine(1.0, lang_ok=0.0, fmt_bonus=FORMAT_BONUS, repetition=0.0, truncated=False) == FORMAT_BONUS
    assert abs(combine(1.0, lang_ok=1.0, fmt_bonus=0.1, repetition=0.1, truncated=False) - 1.0) < 1e-9
    assert combine(0.0, lang_ok=1.0, fmt_bonus=0.0, repetition=REPETITION_COST, truncated=False) == -REPETITION_COST
    assert combine(-0.5, lang_ok=0.0, fmt_bonus=0.0, repetition=0.0, truncated=False) == -0.5


def test_thinking_reward_order():
    """Correct and short > correct near the cap > wrong (any length before the overlong ramp) > looping > cut off."""
    cap = 4096
    lengths = [800, 3900, 600, 3000, 2000, cap]
    corrects = [True, True, False, False, False, False]
    finished = [True, True, True, True, True, False]
    loops = [False, False, False, False, True, False]
    bonus = length_bonuses(lengths, corrects, finished)
    rewards = [combine(float(c), lang_ok=1.0, fmt_bonus=0.0, repetition=REPETITION_COST if lp else 0.0,
                       truncated=not f, overlong=overlong_penalty(n, cap), length=b)
               for n, c, f, lp, b in zip(lengths, corrects, finished, loops, bonus)]
    assert rewards == sorted(rewards, reverse=True)
    assert rewards[1] > rewards[2] and rewards[2] == rewards[3] == 0.0 and rewards[-1] == TRUNCATED_REWARD


def test_combined_hindi_customer_turn():
    text = "<think>The order exists; reply in Hindi.</think>आपका ऑर्डर HRC-7842 भेज दिया गया है और ३ दिन में पहुँचेगा।"
    english = "<think>Reply.</think>Your order HRC-7842 has shipped and will arrive in 3 days."
    for reply, want in ((text, 1.0), (english, 0.0)):
        got = combine(1.0, lang_ok=language_gate(reply, "hi"), fmt_bonus=parse_bonus(reply),
                      repetition=repetition_penalty(reply), truncated=False)
        assert got == want


if __name__ == "__main__":
    import sys
    import traceback
    results = {"passed": 0, "skipped": 0, "failed": 0}
    for name, test in list(globals().items()):
        if not name.startswith("test_") or not callable(test):
            continue
        try:
            test()
        except unittest.SkipTest as skip:
            results["skipped"] += 1
            print(f"SKIP {name}: {skip}")
            continue
        except Exception:
            results["failed"] += 1
            print(f"FAIL {name}")
            traceback.print_exc()
            continue
        results["passed"] += 1
    print(", ".join(f"{v} {k}" for k, v in results.items()))
    sys.exit(1 if results["failed"] else 0)
