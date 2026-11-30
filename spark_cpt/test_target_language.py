import pytest

from spark_cpt.target_language import answer_consistent, explicit_target, input_language, language_line, target_language


@pytest.mark.parametrize("text, target", [
    ("suggest ways to prevent jaundice in hindi", "hi"),
    ("Translate to german: Language models are very cool", "German"),
    ("Please translate the following paragraph into Bengali.", "bn"),
    ("Tamil mein batao ki GST kya hai", "ta"),
    ("मुझे हिंदी में बताइए कि GST क्या है", "hi"),
    ("ভারতের রাজধানী কী? ইংরেজিতে উত্তর দিন।", "en"),
    ("Please write your whole answer in English.", "en"),
    ("Write a poem about life in India.", None),
    ("How did Zen in Japanese Culture influence the arts?", None),
])
def test_explicit_target(text, target):
    assert explicit_target(text) == target


def test_explicit_request_beats_prompt_language():
    assert target_language([{"role": "user", "content": "What is GST? Answer in Tamil."}], "en") == ("en", "ta")
    assert target_language([{"role": "user", "content": "GST क्या है?"}], "hi") == ("hi", "hi")
    system = [{"role": "system", "content": "Always respond in Marathi."}, {"role": "user", "content": "What is GST?"}]
    assert target_language(system, "en") == ("en", "mr")


def test_input_language_keeps_the_record_language_around_code_and_passages():
    code = "ধরা যাক আমাদের একটি পাইথন ফাংশন আছে।\ndef f(input_string):\n    return input_string.upper() * 100"
    assert input_language(code, "bn") == "bn"
    assert input_language("A police officer was wounded by a gunshot to the leg.", "bn") == "en"
    passage = "Kedarnath is a 2018 Indian romantic disaster film directed by Abhishek Kapoor. " * 4
    assert input_language(passage + "\nপ্রশ্ন: চলচ্চিত্রটির পটভূমি কী?", "bn") == "bn"


def test_language_lines():
    assert language_line("hi", "hi") == "The language is Hindi, my response has to be in Hindi.\n"
    assert language_line("en", "hi") == ("The user asked in English, but requested the answer in Hindi. "
                                         "I will reason through the answer and write the final response in Hindi.\n")


def test_other_scripts_are_their_own_language():
    assert target_language([{"role": "user", "content": "каковы критерии истины в политике?"}], "en") == \
        ("Russian", "Russian")
    assert answer_consistent("Критерии истины в политике — сложная и многогранная тема, поскольку политическая сфера",
                             "Russian")
    assert not answer_consistent("在比较基因组学中，识别直系同源基因的最有效方法是分析基因同线性，因为它依赖于基因在染色体上的位置和顺序的保守性", "en")


def test_gloss_is_not_a_request():
    assert explicit_target("মূত্র তন্ত্র (ইংরেজিতে: urinary system) দেহের বর্জ্য বের করে।") is None


def test_latin_target_needs_a_non_english_answer():
    english = "The guide covers how to handle intrusive photographers and the press, and it is written for actors in the city."
    assert not answer_consistent(english, "Spanish") and answer_consistent(english, "en")
    assert answer_consistent("Le système expert a finalisé la prise en compte du ticket à la réception du code.", "French")


def test_answer_consistency_ignores_code_and_maths():
    assert not answer_consistent('{"title": "Office Efficiency Improvement Policy", "body": "Streamline the work"}', "hi")
    assert answer_consistent(r"वास्तविक \(x\) और \(y\) के लिए न्यूनतम मान \(\sqrt{(2x-3)^2 + 4y^2}\) है, इसे फिर से लिखें", "hi")
    assert answer_consistent("```python\nprint('hello world, this is a long line of code')\n```\nठीक है", "hi")
    assert answer_consistent("ok", "ta")
