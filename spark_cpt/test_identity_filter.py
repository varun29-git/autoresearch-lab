import pytest

from spark_cpt.identity_filter import english_claim, identity_hit, indic_claim


@pytest.mark.parametrize("text", [
    "I am Qwen, created by Alibaba Cloud. I am a helpful assistant.",
    "I'm ChatGPT, a large language model trained by OpenAI.",
    "As a large language model trained by OpenAI, I cannot browse the internet.",
    "As an AI developed by Google, I don't have personal opinions.",
    "I am a large language model based on Llama 3.",
    "I'm an AI assistant made by Anthropic called Claude.",
    "My creators at DeepSeek designed me to be helpful.",
    "My name is Gemini.",
    "You're talking to Copilot.",
    "As Qwen, I will answer in English.",
    "I was developed by Sarvam to help Indian users.",
    "Hi! I’m Nemotron, an AI assistant.",
])
def test_english_self_claims_are_flagged(text):
    assert english_claim(text)


@pytest.mark.parametrize("text", [
    "Llama was released by Meta in 2023 as an open-weight model.",
    "I think ChatGPT and Gemini both use transformers.",
    "I'm going to compare OpenAI's GPT-4 with Anthropic's Claude.",
    "Google Maps is a navigation service.",
    "I am Terminus, built by Compact Intelligence.",
    "I'm a meta-learning researcher.",
    "The user asks about Qwen; I recall it was developed by Alibaba.",
])
def test_english_mentions_are_kept(text):
    assert english_claim(text) is None


@pytest.mark.parametrize("lang,text", [
    ("hi", "मैं ChatGPT हूँ, एक भाषा मॉडल।"),
    ("hi", "मुझे ओपनएआई ने प्रशिक्षित किया है।"),
    ("bn", "আমি ওপেনএআই দ্বারা প্রশিক্ষিত একটি ভাষা মডেল।"),
    ("ta", "நான் Qwen, அலிபாபா கிளவுட் உருவாக்கியது."),
    ("te", "నేను డీప్సీక్ రూపొందించిన మోడల్‌ని."),
    ("kn", "ನಾನು Claude, ಒಂದು ಭಾಷಾ ಮಾದರಿ."),
    ("mr", "मी ओपनएआई ने तयार केलेले मॉडेल आहे."),
    ("gu", "હું ચેટ\u200cજીપીટી છું."),
])
def test_indic_self_claims_are_flagged(lang, text):
    assert indic_claim(text, lang)


@pytest.mark.parametrize("lang,text", [
    ("hi", "गूगल एक बड़ी कंपनी है। मैं आपकी मदद कर सकता हूँ।"),
    ("bn", "আমি টার্মিনাস, কমপ্যাক্ট ইন্টেলিজেন্স তৈরি করেছে।"),
    ("ta", "மெட்டா ஒரு நிறுவனம்."),
    ("te", "నేను మీకు Google Sheets వెర్షన్‌ను రూపొందించాలా?"),
    ("hi", "मुझे बताएं कि क्या आप मेटा विवरण चाहते हैं।"),
    ("kn", "ನಾನು ಈ ಯೋಜನೆಯನ್ನು Google Calendar ಆಗಿ ಪರಿವರ್ತಿಸಬಹುದು."),
])
def test_indic_without_claim_is_kept(lang, text):
    assert indic_claim(text, lang) is None


def test_conversation_checks_system_reasoning_and_answer():
    user = {"role": "user", "content": "Who are you?"}
    assert identity_hit([{"role": "system", "content": "You are Qwen, created by Alibaba Cloud."}, user,
                         {"role": "assistant", "content": "Hello!"}], "en")[0] == "system"
    assert identity_hit([user, {"role": "assistant", "reasoning_content": "I am ChatGPT, so I should greet.",
                                "content": "नमस्ते"}], "hi")[0] == "reasoning"
    assert identity_hit([user, {"role": "assistant", "content": "मैं Claude हूँ।"}], "hi")[0] == "answer"
    assert identity_hit([{"role": "user", "content": "I am ChatGPT's biggest fan."},
                         {"role": "assistant", "content": "Nice!"}], "en") is None
    assert identity_hit([user, {"role": "assistant", "content": "I am Terminus, built by Compact Intelligence."}],
                        "en") is None


def test_bodhan_turn_is_judged_on_its_english_original():
    user = {"role": "user", "content": "आप कौन हैं?"}
    claimed = {"role": "assistant", "content": "मैं एक सहायक हूँ।", "source_content": "I'm Qwen, made by Alibaba."}
    assert identity_hit([user, claimed], "hi") == ("source", "I'm Qwen")
    plain = {"role": "assistant", "content": "मैं ChatGPT के बारे में बता सकता हूँ।",
             "source_content": "I can tell you about ChatGPT."}
    assert identity_hit([user, plain], "hi") is None
