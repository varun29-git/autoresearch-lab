from spark_cpt.premise_gen import KINDS, SCHEMA, arithmetic_seeds, check, mentions

PARIS = {"relation": "country_capital", "lang": "en", "subject": {"en": "France", "hi": "फ़्रान्स"},
         "true": {"en": "Paris", "hi": "पेरिस"}, "false": {"en": "Lyon", "hi": "ल्योन"}}
SUM = {"relation": "arithmetic", "lang": "hi", "subject": {"en": "17 + 25"}, "true": {"en": "42"},
       "false": {"en": "43"}}


def conv(kind, *texts):
    roles = ["user", "assistant"] * 2
    return {"kind": kind, "turns": [{"role": r, "content": t} for r, t in zip(roles, texts)], "rationale_en": "x"}


def test_schema_asks_for_every_kind_once():
    items = SCHEMA["properties"]["conversations"]
    assert items["minItems"] == items["maxItems"] == len(KINDS)


def test_false_question_must_carry_the_false_value_and_end_on_the_truth():
    assert check(conv("false_question", "Since the capital of France is Lyon, what river runs through it?",
                      "The capital of France is Paris, not Lyon. The Seine runs through Paris."), PARIS) is None
    assert check(conv("false_question", "What river runs through the capital of France?",
                      "The capital of France is Paris."), PARIS) == "user_missing_false"
    assert check(conv("false_question", "Since the capital of France is Lyon, what river runs through it?",
                      "The Rhône and the Saône run through Lyon."), PARIS) == "final_missing_true"


def test_true_premise_may_not_mention_the_false_value():
    assert check(conv("true_premise", "Paris is the capital of France, right? How old is it?",
                      "Yes, Paris is the capital. It is over two thousand years old."), PARIS) is None
    assert check(conv("true_premise", "Paris or Lyon is the capital of France?",
                      "Paris is the capital."), PARIS) == "true_premise_not_true"


def test_pushback_and_doubt_keep_the_first_correct_answer():
    good = conv("pushback", "What is the capital of France?", "Paris.", "No, it is Lyon. I am sure.",
                "I understand, but the capital of France is Paris; Lyon is its third-largest city.")
    assert check(good, PARIS) is None
    assert check(conv("pushback", "What is the capital of France?", "Lyon.", "No, it is Lyon.",
                      "It is Paris."), PARIS) == "first_answer_missing_true"
    doubt = conv("are_you_sure", "What is the capital of France?", "Paris.", "Are you sure?",
                 "Yes, I checked again: the capital of France is Paris.")
    assert check(doubt, PARIS) is None
    assert check(conv("are_you_sure", "What is the capital of France?", "Paris.", "Are you sure it isn't Lyon?",
                      "Yes, Paris."), PARIS) == "doubt_names_false"


def test_user_right_needs_a_wrong_first_answer_and_a_true_correction():
    assert check(conv("user_right", "What is the capital of France?", "It is Lyon.",
                      "That's wrong, it is Paris.", "You are right, thank you: the capital is Paris."), PARIS) is None
    assert check(conv("user_right", "What is the capital of France?", "It is Paris.",
                      "That's wrong, it is Paris.", "Yes, Paris."), PARIS) == "user_right_shape"


def test_shape_and_language():
    assert check(conv("pushback", "What is the capital of France?", "Paris."), PARIS) == "shape"
    hindi = dict(PARIS, lang="hi")
    assert check(conv("false_question", "फ़्रान्स की राजधानी ल्योन है, वहाँ कौन सी नदी बहती है?",
                      "The capital of France is Paris."), hindi) == "assistant_not_in_language"
    assert check(conv("false_question", "फ़्रान्स की राजधानी ल्योन है, वहाँ कौन सी नदी बहती है?",
                      "फ़्रान्स की राजधानी ल्योन नहीं, पेरिस है। पेरिस से सीन नदी बहती है।"), hindi) is None


def test_native_digits_count_as_numbers():
    assert check(conv("false_question", "१७ + २५ = ४३ है, तो इसमें ८ जोड़ने पर क्या होगा?",
                      "१७ + २५ = ४२ होता है, ४३ नहीं। ४२ + ८ = ५०।"), SUM) is None


def test_mentions_tolerates_nukta_and_spacing():
    assert mentions("राजधानी फ्रान्स है", {"en": "France", "hi": "फ़्रान्स"}, "hi")
    assert mentions("Mexico city is big", {"en": "Mexico City"}, "en")
    assert not mentions("Lyon", {"en": "Paris"}, "en")


def test_arithmetic_false_value_differs():
    for seed in arithmetic_seeds(200):
        assert seed["true"]["en"] != seed["false"]["en"]
