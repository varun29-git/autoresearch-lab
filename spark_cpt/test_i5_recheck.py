import json

from spark_cpt.i5_recheck import (answer_restored, grounding_problem, heldout, numbers, protected, record_problem,
                                  recheck_shard, restore_answers, turn_problem)


def test_currency_is_not_math_but_latex_still_is():
    src = "I'd like the 12-month plan with $125 monthly payments to cover the full $1,500 balance."
    hyp = "मुझे १२ महीने की योजना चाहिए, १२५ डॉलर मासिक किस्तों में, ताकि पूरा १,५०० डॉलर बकाया चुक जाए।"
    assert turn_problem(src, hyp, "hi") is None
    assert turn_problem("Solve $x^2 = 4$ now.", "अब $x^2 = 9$ हल करें।", "hi") == "math"


def test_text_inside_math_is_translated_but_formula_and_answer_kept():
    src = r"So \[\boxed{\text{There is no function }f:\mathbb{R}\to\mathbb{R}\text{ satisfying it.}}\]"
    hyp = r"अतः \[\boxed{\text{कोई भी फलन }f:\mathbb{R}\to\mathbb{R}\text{ नहीं है।}}\]"
    assert turn_problem(src, hyp, "hi") is None
    changed = r"अतः \[\boxed{\text{कोई भी फलन }f:\mathbb{Z}\to\mathbb{R}\text{ नहीं है।}}\]"
    assert turn_problem(src, changed, "hi") == "answer"
    assert turn_problem(r"The answer is \(\{A, B, C, D\}\).", r"उत्तर \(A, B, C, D\) है।", "hi") == "math"
    assert turn_problem(r"Final answer: \boxed{B} as shown.", r"अंतिम उत्तर: \boxed{C} जैसा दिखाया गया।", "hi") == "answer"


def test_labels_only_for_multiple_choice():
    src = r"Let \( n = CCA \) where \( C \neq A \). How many values of n are there? Explain fully."
    hyp = r"मान लीजिए \( n = CCA \) जहाँ \( C \neq A \) है। n के कितने मान संभव हैं? पूरा समझाइए।"
    assert turn_problem(src, hyp, "hi") is None and turn_problem(src, hyp, "hi", multiple_choice=True) is None
    mc_src = "Which is a noble gas?\nA) Neon\nB) Iron\nC) Carbon"
    mc_bad = "कौन सी उत्कृष्ट गैस है?\nनियॉन\nB) लोहा\nC) कार्बन"
    assert turn_problem(mc_src, mc_bad, "hi") is None
    assert turn_problem(mc_src, mc_bad, "hi", multiple_choice=True) == "labels"
    transliterated = "कौन सी उत्कृष्ट गैस है?\nए) नियॉन\nबी) लोहा\nसी) कार्बन"
    assert turn_problem(mc_src, transliterated, "hi", multiple_choice=True) == "labels"
    reply = "The only statement with precedent is option D.\n\n**Answer: D**"
    assert turn_problem(reply, "पूर्व उदाहरण वाला एकमात्र कथन विकल्प D है।\n\n**उत्तर: D**", "hi", True) is None
    assert turn_problem(reply, "पूर्व उदाहरण वाला एकमात्र कथन विकल्प D है।\n\n**उत्तर: डी**", "hi", True) == "labels"
    assert turn_problem("Answer: B", "விடை: B", "ta", True) is None
    src = "Use 'Answer: A' (e.g. 'Answer: A').\nWhich unit? A: m\nB: s"
    hyp = "'उत्तर: A' का प्रयोग करें (उदाहरण के लिए 'उत्तर: A')।\nकौन सी इकाई?\nA: मीटर\nB: सेकंड"
    assert turn_problem(src, hyp, "hi", True) is None


def test_transliterated_answer_letter_is_restored():
    src = "Option D matches the data.\n\nAnswer: D"
    assert answer_restored(src, "विकल्प D आँकड़ों से मेल खाता है।\n\nउत्तर: डी") == "विकल्प D आँकड़ों से मेल खाता है।\n\nउत्तर: D"
    assert answer_restored("Answer: B", "ಉತ್ತರ: ಬಿ") == "ಉತ್ತರ: B"
    assert answer_restored(src, "विकल्प D आँकड़ों से मेल खाता है।\n\nउत्तर: D") is None
    assert answer_restored("The answer is 42.", "उत्तर: ४२") is None
    assert answer_restored(src, "उत्तर: विकल्प डी सही है") is None
    def record(source):
        return {"source": source, "lang": "kn", "turns": [
            {"role": "assistant", "translate": True, "source_content": "Answer: B", "content": "ಉತ್ತರ: ಬಿ"}]}
    mc = record("sci2m")
    assert restore_answers(mc) == 1 and mc["turns"][0]["content"] == "ಉತ್ತರ: B"
    assert restore_answers(record("math2")) == 0


def test_lone_numbers_text_and_punctuation_in_math_are_not_formulas():
    src = r"Choose $50$ numbers so that \(g(x)=ax+b\qquad\text{for } x\in\mathbb R.\)"
    hyp = r"৫০টি সংখ্যা নির্বাচন করুন যাতে \(g(x)=ax+b\qquad x\in\mathbb R\text{ এর জন্য}\)"
    assert turn_problem(src, hyp, "bn") is None
    assert turn_problem(src, hyp.replace("৫০", "৬০"), "bn") == "numbers"
    assert turn_problem(src, hyp.replace("ax+b", "ax-b"), "bn") == "math"
    assert turn_problem(r"Hence \boxed{\pi/3} is the angle.", r"अतः कोण \[\boxed{\pi/3}\] है।", "hi") is None
    assert turn_problem(r"Hence \boxed{\pi/3} is the angle.", r"अतः कोण \[\boxed{\pi/4}\] है।", "hi") == "answer"


def test_dropped_boxed_prompt_prefix_is_fine_but_not_a_dropped_problem():
    src = (r"Solve the following math problem. Make sure to put the answer (and only answer) inside \boxed{}."
           "\n\nFind all positive integers $n$ such that $n+1$ divides $n^2+7$ for every choice.")
    hyp = "ऐसे सभी धनात्मक पूर्णांक $n$ ज्ञात कीजिए कि हर चुनाव के लिए $n+1$, $n^2+7$ को विभाजित करे।"
    assert turn_problem(src, hyp, "hi") is None
    assert turn_problem(src, "ऐसे सभी धनात्मक पूर्णांक $n$ ज्ञात कीजिए।", "hi") == "math"
    src = "Put the answer inside \\boxed\\{\\}. Present it as \\boxed{Your Answer}. Then stop."
    hyp = "उत्तर को \\boxed{} में रखें। इसे \\boxed{आपका उत्तर} के रूप में दें। फिर रुकें।"
    assert turn_problem(src, hyp, "hi") is None
    assert turn_problem(r"So \boxed{AC} is longest.", r"अतः \boxed{BC} सबसे लंबी है।", "hi") == "answer"


def test_chemical_names_may_be_transliterated_but_quotes_and_spanish_may_stay():
    src = "Heating 2-methylpentan-2-ol with acid gives 2-methylpent-2-ene as the major product."
    hyp = "अम्ल के साथ 2-मिथाइलपेंटेन-2-ऑल गर्म करने पर मुख्य उत्पाद 2-मिथाइलपेंट-2-ईन बनता है।"
    assert turn_problem(src, hyp, "hi") is None
    src = "Try these searches:\n> “handmade osmanthus tea set ceramic,” “minimalist Japanese teacup with lid”\nGood luck."
    hyp = "ये खोजें आज़माएँ:\n> “handmade osmanthus tea set ceramic,” “minimalist Japanese teacup with lid”\nशुभकामनाएँ।"
    assert turn_problem(src, hyp, "hi") is None
    src = "She said:\n*¿Quieres que te ayude a escribir el primer prompt que le muestres?*\nThen she left the room quietly."
    hyp = "उसने कहा:\n*¿Quieres que te ayude a escribir el primer prompt que le muestres?*\nफिर वह चुपचाप कमरे से चली गई।"
    assert turn_problem(src, hyp, "hi") is None


def test_unfenced_code_copied_verbatim_is_code_not_english():
    code = ('if __name__ == "__main__":\n    population = run_ga()\n    best = tools.selBest(population, 1)[0]\n'
            '    print("Best individual = ", best)')
    src = "Run it like this:\n" + code
    hyp = "इसे इस तरह चलाएँ:\n" + code
    assert turn_problem(src, hyp, "hi") is None


def test_numbers_normalize_native_digits_grouping_and_list_markers():
    assert numbers("Total ১,৫০০ টাকা, ২১ দিন") == numbers("Total 1,500, 21 days")
    assert numbers("1. first\n2. second 30") == numbers("- पहला\n- दूसरा ३०")
    assert numbers("15 years") != numbers("१६ वर्ष")


def test_protected_tokens_survive_but_compounds_and_units_translate():
    text = ("Order HRC-7842 for sarah@example.com, see https://x.org/a. A 72-Hour, 12-month, C1-level, "
            "Pre-1970 item at 7AM-7PM, $15/day, 5-6M users, 3pm, evidence_photos.")
    assert protected(text) == ["https://x.org/a", "sarah@example.com", "HRC-7842", "C1", "evidence_photos"]


def test_email_and_ids_must_be_verbatim():
    src = "My email is sarah.miller@example.com and the order is ITEM-ACAI-001."
    good = "मेरा ईमेल sarah.miller@example.com है और ऑर्डर ITEM-ACAI-001 है।"
    bad = "मेरा ईमेल सारा.मिलर@example.com है और ऑर्डर ITEM-ACAI-001 है।"
    assert turn_problem(src, good, "hi") is None
    assert turn_problem(src, bad, "hi") == "protected"


def test_script_share_ignores_urls_and_catches_untranslated_text():
    src = "Here's the link: [https://drive.link/imagerefund123](https://drive.link/imagerefund123). Please confirm."
    hyp = "અહીં લિંક છે: [https://drive.link/imagerefund123](https://drive.link/imagerefund123). કૃપા કરીને ખાતરી કરો."
    assert turn_problem(src, hyp, "gu") is None
    assert turn_problem("Please confirm the booking for me today.", "Please confirm the booking for me today.",
                        "gu") == "script"


def test_untranslated_line_inside_a_translated_turn():
    line = "This line was never sent to the translator and stays in English entirely."
    intro = ("नमस्ते दोस्त, आप कैसे हैं और आज का दिन कैसा रहा, बताइए ज़रूर। हमने आपका अनुरोध देख लिया है "
             "और टीम जल्द ही आपसे संपर्क करेगी, तब तक कृपया धैर्य रखें और हमें बताते रहें कि क्या चाहिए।")
    src = "Hello there, friend. We saw your request and the team will contact you soon.\n" + line
    hyp = intro + "\n" + line
    assert turn_problem(src, hyp, "hi") == "untranslated_line"


def test_repetition_and_length():
    src = "Your refund was processed today."
    assert turn_problem(src, "आपका रिफंड आज प्रोसेस हो गया।" + " आपका रिफंड आज प्रोसेस हो गया।" * 8, "hi") in (
        "repetition", "length")
    assert turn_problem("A long sentence about the refund policy and timing.", "हाँ", "hi") == "length"


def record(user_src, user_hyp, args, enum=None):
    tools = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {
        "x": {"type": "string", **({"enum": enum} if enum else {})}}}}}]
    return {"id": "r1", "lang": "hi", "source": "agentcs", "tools": tools, "turns": [
        {"role": "system", "content": "policy", "translate": False},
        {"role": "user", "content": user_hyp, "source_content": user_src, "translate": True},
        {"role": "assistant", "content": "", "reasoning_content": "Call f.", "translate": False,
         "tool_calls": [{"type": "function", "function": {"name": "f", "arguments": json.dumps(args)}}]},
        {"role": "tool", "content": '{"ok": true}', "translate": False}]}


def test_grounding_drops_lost_ids_keeps_names_digits_and_enums():
    lost = record("Track order HRC-7842 please.", "कृपया ऑर्डर एचआरसी-7842 ट्रैक करें।", {"x": "HRC-7842"})
    assert grounding_problem(lost) == "ungrounded_argument: HRC-7842"
    digits = record("Zip code 38927 please.", "कृपया पिन कोड ३८९२७ देखें।", {"x": "38927"})
    assert grounding_problem(digits) is None
    name = record("Flights to Cincinnati please.", "कृपया सिनसिनाटी की उड़ानें दिखाएँ।", {"x": "Cincinnati"})
    assert grounding_problem(name) is None
    enum = record("Use express_2day shipping.", "एक्सप्रेस शिपिंग इस्तेमाल करें।", {"x": "express_2day"},
                  enum=["express_2day", "ground"])
    assert grounding_problem(enum) is None
    kept = record("Track order HRC-7842 please.", "कृपया ऑर्डर HRC-7842 ट्रैक करें।", {"x": "HRC-7842"})
    assert record_problem(kept) == (None, "")


def test_truncated_records_stay_rejected():
    rec = record("Track order HRC-7842 please.", "कृपया ऑर्डर HRC-7842 ट्रैक करें।", {"x": "HRC-7842"})
    assert record_problem(rec | {"reason": "truncated"})[0] == "truncated"


def test_heldout_is_stable_and_small():
    picks = [heldout(f"agentcs-{i}") for i in range(20000)]
    assert picks == [heldout(f"agentcs-{i}") for i in range(20000)]
    assert 60 < sum(picks) < 140


def test_shard_outputs(tmp_path):
    good = record("Track order HRC-7842 please.", "कृपया ऑर्डर HRC-7842 ट्रैक करें।", {"x": "HRC-7842"})
    bad = dict(record("Track order HRC-7842 please.", "कृपया ऑर्डर एचआरसी ट्रैक करें।", {"x": "HRC-7842"}), id="r2")
    rejected = dict(good, id="r3", reason="math", failed_piece={"reason": "math"})
    (tmp_path / "accepted.jsonl").write_text(json.dumps(good) + "\n" + json.dumps(bad) + "\n")
    (tmp_path / "rejected.jsonl").write_text(json.dumps(rejected) + "\n")
    shard, stats = recheck_shard(("s", [("accepted", str(tmp_path / "accepted.jsonl")),
                                        ("rejected", str(tmp_path / "rejected.jsonl"))], str(tmp_path / "out")))
    kept = [json.loads(l) for split in ("train", "heldout")
            for l in (tmp_path / "out" / split / "s.jsonl").read_text().splitlines()]
    assert sorted(r["id"] for r in kept) == ["r1", "r3"]
    assert all("reason" not in r and "failed_piece" not in r and r["recheck"] == "i5_recheck-v2" for r in kept)
    assert stats["agentcs:accepted:keep"] == 1 and stats["agentcs:rejected:keep"] == 1
    assert sum(v for k, v in stats.items() if k.startswith("agentcs:accepted:drop:")) == 1
    dropped = json.loads((tmp_path / "out" / "dropped" / "s.jsonl").read_text())
    assert dropped["id"] == "r2" and dropped["was"] == "accepted"
