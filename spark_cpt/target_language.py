"""Input and target language of a chat turn, and the reasoning language line.

The target language is the language the answer must be written in. An explicit request
in the latest user message wins ("in Hindi", "Tamil mein", "translate to Bengali",
"हिंदी में"), then one in a system message, and only then the language of the prompt
itself. A conversation whose target differs from its input gets the cross-lingual line:

    The user asked in English, but requested the answer in Hindi. I will reason through
    the answer and write the final response in Hindi.

``answer_consistent`` checks that an answer is written in the script of its target, so
a row whose reply ignores the target (an untranslated English answer under a Hindi
prompt) can be dropped instead of trained.
"""
from __future__ import annotations

from collections import Counter
import re

NAMES = {"hi": "Hindi", "bn": "Bengali", "ta": "Tamil", "te": "Telugu", "kn": "Kannada",
         "mr": "Marathi", "gu": "Gujarati", "en": "English"}
OTHER = ["French", "Spanish", "German", "Italian", "Portuguese", "Russian", "Chinese", "Mandarin", "Japanese",
         "Korean", "Arabic", "Urdu", "Punjabi", "Malayalam", "Odia", "Oriya", "Assamese", "Nepali", "Sinhala",
         "Dutch", "Turkish", "Persian", "Indonesian", "Vietnamese", "Thai", "Swahili", "Hebrew", "Greek", "Polish"]
ALIASES = {name.lower(): code for code, name in NAMES.items()} | {"bangla": "bn", "hindustani": "hi"}
ALIASES |= {name.lower(): name for name in OTHER}
LANG = r"(" + "|".join(sorted((re.escape(a) for a in ALIASES), key=len, reverse=True)) + r")"

SCRIPT_RANGES = {"Devanagari": (0x0900, 0x097F), "Bengali": (0x0980, 0x09FF), "Gurmukhi": (0x0A00, 0x0A7F),
                 "Gujarati": (0x0A80, 0x0AFF), "Oriya": (0x0B00, 0x0B7F), "Tamil": (0x0B80, 0x0BFF),
                 "Telugu": (0x0C00, 0x0C7F), "Kannada": (0x0C80, 0x0CFF), "Malayalam": (0x0D00, 0x0D7F),
                 "Arabic": (0x0600, 0x06FF), "Cyrillic": (0x0400, 0x04FF), "Han": (0x4E00, 0x9FFF),
                 "Kana": (0x3040, 0x30FF), "Hangul": (0xAC00, 0xD7AF)}
SCRIPT_OF = {"hi": "Devanagari", "mr": "Devanagari", "bn": "Bengali", "gu": "Gujarati", "ta": "Tamil",
             "te": "Telugu", "kn": "Kannada", "en": "Latin", "French": "Latin", "Spanish": "Latin",
             "German": "Latin", "Italian": "Latin", "Portuguese": "Latin", "Dutch": "Latin", "Turkish": "Latin",
             "Indonesian": "Latin", "Vietnamese": "Latin", "Swahili": "Latin", "Polish": "Latin",
             "Russian": "Cyrillic", "Chinese": "Han", "Mandarin": "Han", "Japanese": "Kana", "Korean": "Hangul",
             "Arabic": "Arabic", "Urdu": "Arabic", "Persian": "Arabic", "Punjabi": "Gurmukhi",
             "Malayalam": "Malayalam", "Odia": "Oriya", "Oriya": "Oriya", "Assamese": "Bengali",
             "Nepali": "Devanagari"}
LANG_OF_SCRIPT = {"Devanagari": "hi", "Bengali": "bn", "Gujarati": "gu", "Tamil": "ta", "Telugu": "te",
                  "Kannada": "kn", "Latin": "en", "Han": "Chinese", "Kana": "Japanese", "Hangul": "Korean",
                  "Cyrillic": "Russian", "Arabic": "Arabic", "Gurmukhi": "Punjabi", "Malayalam": "Malayalam",
                  "Oriya": "Odia"}
SAME_SCRIPTS = [{"Han", "Kana"}]
ENGLISH_WORDS = frozenset("the and of to is in that for with are this it be as on by or an from was which".split())
# Common function words of romanized Indic chat, per language.
ROMAN_WORDS = {
    "hi": "hai hain nahi nahin kya kyun kyon kaise kaisa kaisi mera meri mere tera teri aap aapka aapki aapke tum "
          "tumhara hum hamara humara kar karo karna karte karta karti karenge karein kijiye raha rahi rahe gaya gayi "
          "ho hoga hogi hoti jayega jaega jayegi wala wali abhi bhi kab kahan yeh woh accha achha acha theek thik "
          "bahut kuch sab lekin aur ka ki ke ko se tak liye chahiye sakta sakte sakti matlab haan yaar bhai dekho "
          "batao bataiye kal aaj phir bas",
    "mr": "aahe ahe aahet ahet nahi nahee kay kasa kashi kase mala tula tumhi amhi majha majhi maza mazi tujha "
          "kara karto karte karu zala jhala zali jhali hoil hota hoti ani aani ata aata ithe tithe kuthe kevha "
          "bagh sang sanga khup thoda lavkar cha chi che madhe madhye pahije udya aaj",
    "bn": "ami tumi apni amar tomar apnar ache achhe achi keno kothay kemon kore korbo korchi korte korun hobe "
          "hoyeche holo chilo theke jonno kintu ebong ekta ekhon khub bhalo valo dada bolo bolun debo nei nai "
          "jabe kotha onek ajke kalke",
    "ta": "naan nee neenga ninga enna epdi eppadi enga engae illa illai irukku iruku irukken panna pannu pannunga "
          "sollu sollunga vanakkam romba konjam seri aama da poguthu pogudhu varuthu vandhu vaanga ponga nalla "
          "theriyum theriyala mudiyum mudiyala ungal unga enakku unakku adhu idhu inga anga venum vendam kodunga "
          "varum naalaiku naalaikku ippo",
    "te": "nenu nuvvu meeru naa emi enti ela ekkada enduku ledu undi unnaru unnanu chesanu chestanu cheyandi "
          "cheyyi kavali vaddu baga bagundi cheppu cheppandi vellu randi andi ayindi avutundi kuda kani inka "
          "ippudu mari chala konchem sare entha repu",
    "kn": "naanu neenu neevu nanna ninna nimma enu yenu yaake hege hegide elli illa ide beku beda maadi maadu "
          "maadbeku banni swalpa tumba chennagide gottu gottilla aytu aaytu alli guru macha houdu nodi helu heli "
          "ondu yella eega naale",
    "gu": "hu tame ame maru maro tamaru shu kem kyare kyan che chhe nathi karo karvu kariye thai thayu gayu aavo "
          "aavjo jaldi saru saras majama mane tane ane etle joie joiye kharu bahu thodu haji kale",
}
ROMAN_WORDS = {lang: frozenset(words.split()) for lang, words in ROMAN_WORDS.items()}

# "<language> in" written in an Indian language: the language word plus a locative suffix.
NATIVE = {
    "hi": ["हिंदी में", "हिन्दी में", "हिंदीमध्ये", "हिंदी मध्ये", "हिंदीत", "হিন্দিতে", "ஹிந்தியில்", "இந்தியில்",
           "హిందీలో", "ಹಿಂದಿಯಲ್ಲಿ", "હિન્દીમાં", "હિંદીમાં"],
    "en": ["अंग्रेज़ी में", "अंग्रेजी में", "इंग्लिश में", "इंग्रजीत", "इंग्रजी मध्ये", "इंग्रजीमध्ये", "ইংরেজিতে",
           "ஆங்கிலத்தில்", "ఆంగ్లంలో", "ఇంగ్లీష్‌లో", "ఇంగ్లీషులో", "ಇಂಗ್ಲಿಷ್‌ನಲ್ಲಿ", "ಇಂಗ್ಲಿಷ್ನಲ್ಲಿ", "ಇಂಗ್ಲೀಷ್‌ನಲ್ಲಿ",
           "ಆಂಗ್ಲ ಭಾಷೆಯಲ್ಲಿ", "અંગ્રેજીમાં"],
    "bn": ["বাংলায়", "বাংলাতে", "बंगाली में", "बांग्ला में", "வங்காளத்தில்", "బెంగాలీలో", "ಬಂಗಾಳಿಯಲ್ಲಿ", "બંગાળીમાં"],
    "ta": ["தமிழில்", "तमिल में", "तमिळमध्ये", "তামিলে", "తమిళంలో", "ತಮಿಳಿನಲ್ಲಿ", "તમિલમાં"],
    "te": ["తెలుగులో", "तेलुगु में", "तेलुगूमध्ये", "তেলুগুতে", "தெலுங்கில்", "ತೆಲುಗಿನಲ್ಲಿ", "તેલુગુમાં"],
    "kn": ["ಕನ್ನಡದಲ್ಲಿ", "कन्नड़ में", "कन्नडमध्ये", "কন্নড়ে", "கன்னடத்தில்", "కన్నడలో", "કન્નડમાં"],
    "mr": ["मराठीत", "मराठी में", "मराठीमध्ये", "মারাঠিতে", "மராத்தியில்", "మరాఠీలో", "ಮರಾಠಿಯಲ್ಲಿ", "મરાઠીમાં"],
    "gu": ["ગુજરાતીમાં", "गुजराती में", "गुजरातीत", "গুজরাটিতে", "குஜராத்தியில்", "గుజరాతీలో", "ಗುಜರಾತಿಯಲ್ಲಿ"],
}
NATIVE_RE = re.compile("|".join(re.escape(w) for words in NATIVE.values() for w in sorted(words, key=len, reverse=True)))
NATIVE_CODE = {w: code for code, words in NATIVE.items() for w in words}

VERB = (r"(?:answer|respond|reply|write|explain|tell|say|speak|give|output|summari[sz]e|describe|draft|compose|"
        r"generate|produce|list|provide|rewrite|response|answers|responses|replies)")
PATTERNS = [
    re.compile(r"\b(?:translate|translation|translating|convert|transliterate|render)\b[^.?!\n]{0,80}?"
               r"\b(?:in|into|to)\s+" + LANG + r"\b", re.I),
    re.compile(r"\b" + VERB + r"\b[^.?!\n]{0,60}?\bin\s+" + LANG + r"\b", re.I),
    re.compile(r"\b" + LANG + r"\s+(?:mein|me|mai|mei|में)\b", re.I),
    re.compile(r"\b(?:only|entirely|fully|purely)\s+in\s+" + LANG + r"\b", re.I),
    re.compile(r"\bin\s+" + LANG + r"(?:\s+(?:only|language|please))?\s*[.?!]*\s*$", re.I),
]
LINE = "The language is {target}, my response has to be in {target}.\n"
CROSS_LINE = ("The user asked in {source}, but requested the answer in {target}. "
              "I will reason through the answer and write the final response in {target}.\n")
STRIP = re.compile(r"```.*?```|```.*|`[^`\n]*`|\$\$.*?\$\$|\$[^$\n]*\$|\\\(.*?\\\)|\\\[.*?\\\]|<tool_call>.*?</tool_call>|"
                   r"<[^>\n]{1,40}>|https?://\S+|\\[a-zA-Z]+", re.S)


def name(code):
    return NAMES.get(code, code)


def explicit_target(text):
    """Language explicitly requested for the answer in ``text`` (a code, or a name outside NAMES), else None."""
    if not text:
        return None
    for pattern in PATTERNS:
        match = pattern.search(text)
        if match:
            return ALIASES[match.group(1).lower()]
    for match in NATIVE_RE.finditer(text):
        if not text[match.end():match.end() + 2].strip().startswith((":", ")", "：")):
            return NATIVE_CODE[match.group(0)]
    return None


def looks_english(text):
    words = re.findall(r"[a-z]+", STRIP.sub(" ", text).lower())
    return len(words) >= 20 and sum(w in ENGLISH_WORDS for w in words) / len(words) >= 0.06


def script_counts(text):
    counts = Counter()
    for ch in STRIP.sub(" ", text):
        if ch.isascii():
            if ch.isalpha():
                counts["Latin"] += 1
            continue
        o = ord(ch)
        for script, (lo, hi) in SCRIPT_RANGES.items():
            if lo <= o <= hi:
                counts[script] += 1
                break
        else:
            if ch.isalpha():
                counts["Latin"] += 1
    return counts


def dominant_script(text, minimum=30, share=0.6):
    """The script of most letters in ``text`` (code, maths, markup and URLs removed); None if too short or mixed."""
    counts = script_counts(text)
    total = sum(counts.values())
    if total < minimum:
        return None
    script, n = counts.most_common(1)[0]
    return script if n / total >= share else None


def input_language(text, hint=None):
    """Language of a prompt. ``hint`` (the record's language) wins when its script carries a fair share
    of the letters or ends the prompt (a question after an English passage, a request around code)."""
    counts = script_counts(text)
    total = sum(counts.values())
    if total < 10:
        return hint
    if hint and SCRIPT_OF.get(hint) != "Latin":
        own = counts[SCRIPT_OF.get(hint)]
        last = next((line for line in reversed(text.strip().split("\n")) if line.strip()), "")
        if own / total >= 0.15 or dominant_script(last, minimum=5, share=0.5) == SCRIPT_OF.get(hint):
            return hint
    script = dominant_script(text, minimum=10, share=0.5)
    if script is None:
        return hint
    if hint and SCRIPT_OF.get(hint) == script:
        return hint
    return LANG_OF_SCRIPT.get(script, hint)


def last_user(messages):
    return next((m.get("content") or "" for m in reversed(messages) if m["role"] == "user"), "")


def target_language(messages, hint=None):
    """(input language, target language) of the latest user turn."""
    user = last_user(messages)
    if not isinstance(user, str):
        user = ""
    source = input_language(user, hint)
    target = explicit_target(user)
    if target is None:
        for m in messages:
            if m["role"] == "system" and isinstance(m.get("content"), str):
                target = explicit_target(m["content"]) or target
    return source, target or source


def language_line(source, target):
    if source == target or source is None:
        return LINE.format(target=name(target))
    return CROSS_LINE.format(source=name(source), target=name(target))


def answer_consistent(answer, target):
    """False when the answer's letters are mostly in a script the target language does not use."""
    script, expected = dominant_script(answer), SCRIPT_OF.get(target)
    if expected == "Latin" and target != "en" and looks_english(answer):
        return False
    return script is None or expected in (None, script) or {script, expected} in SAME_SCRIPTS
