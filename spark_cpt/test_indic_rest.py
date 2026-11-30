import json

from spark_cpt.indic_rest import (align_records, aya_record, bpcc_records, chat_turns, ml2_record,
                                  pralekha_records, updesh_record, wanted)


def test_file_selection_uses_path_parts():
    assert wanted("microsoft/Updesh_beta", "math/hin_Deva-00000-of-00002.parquet")
    assert wanted("microsoft/Updesh_beta", "translation_xxen/guj_Gujr-00000-of-00001.parquet")
    assert not wanted("microsoft/Updesh_beta", "math/npi_Deva-00000-of-00001.parquet")
    assert not wanted("microsoft/Updesh_beta", "math/sin_Sinh-00000-of-00001.parquet")
    assert wanted("nvidia/Nemotron-SFT-Multilingual-v2", "ultra-v3_code_hi_translated_final.jsonl")
    assert not wanted("nvidia/Nemotron-SFT-Multilingual-v2", "ultra-v3_code_ja_translated_final.jsonl")
    assert wanted("ai4bharat/Pralekha", "train/eng_hin-00000-of-00005.parquet")
    assert not wanted("ai4bharat/Pralekha", "dev/eng_hin-00000-of-00001.parquet")
    assert not wanted("ai4bharat/Pralekha", "test/eng_tam-00000-of-00001.parquet")
    assert not wanted("ai4bharat/Pralekha", "train/eng_mal-00000-of-00001.parquet")
    assert wanted("ai4bharat/BPCC", "wiki/hin_Deva.tsv")
    assert wanted("ai4bharat/BPCC", "daily/tam_Taml.tsv")
    assert not wanted("ai4bharat/BPCC", "bpcc-seed-latest/hin_Deva.tsv")
    assert not wanted("ai4bharat/BPCC", "comparable/hin_Deva.tsv")
    assert not wanted("ai4bharat/BPCC", "wiki/eng_Latn-hin_Deva/domain.txt")
    assert not wanted("ai4bharat/BPCC", "in22/hin_Deva.tsv")
    assert wanted("ai4bharat/indic-align", "indicalign-instruct/dolly/Dolly.parquet")
    assert wanted("ai4bharat/indic-align", "indicalign-instruct/oasst/oasst.parquet")
    assert not wanted("ai4bharat/indic-align", "indicalign-instruct/wikihow/WikiHow.parquet")
    assert not wanted("ai4bharat/indic-align", "indicalign-instruct/indicsharellama/x.parquet")
    assert wanted("CohereLabs/aya_dataset", "data/train-00000-of-00001.parquet")
    assert not wanted("CohereLabs/aya_dataset", "data/test-00000-of-00001.parquet")
    assert not wanted("CohereLabs/aya_dataset", "demographics/train-00000-of-00001.parquet")


def test_updesh_drops_the_english_system_and_keeps_the_indic_answer():
    messages = [
        {"role": "system", "content": "You are a helpful and factual AI assistant."},
        {"role": "user", "content": "रोहन 5वें स्थान पर है।"},
        {"role": "assistant", "content": "यदि रोहन 5वें स्थान पर है, तो 4 लोग उसके से तेज़ हैं।"},
    ]
    record = updesh_record("math", "hi", messages, "math-1")
    assert [turn["role"] for turn in record["turns"]] == ["user", "assistant"]
    assert "think" not in record["turns"][1]
    assert record["lang"] == "hi" and record["source"] == "updesh"
    copied = [
        {"role": "system", "content": "Translate."},
        {"role": "user", "content": "A long English page about rivers and cities."},
        {"role": "assistant", "content": "A long English page about rivers and cities."},
    ]
    assert updesh_record("math", "hi", copied, "bad") is None


def test_updesh_english_direction_is_tagged_english():
    messages = [
        {"role": "system", "content": "Convert the long text in Hindi into idiomatic English."},
        {"role": "user", "content": "अफ्रीका महाद्वीप के पश्चिम भाग को पश्चिमी अफ्रीका कहते हैं।"},
        {"role": "assistant", "content": "West Africa refers to the western part of the African continent."},
    ]
    record = updesh_record("translation_xxen", "hi", messages, "xx-1")
    assert record["lang"] == "en"
    assert record["turns"][0]["role"] == "user"


def test_updesh_into_indic_keeps_an_english_source_document():
    messages = [
        {"role": "system", "content": "Provide a verbatim-structure translation."},
        {"role": "user", "content": "Adobe is a building material made from earth and organic materials."},
        {"role": "assistant", "content": "एडोब एक ऐसी इमारती सामग्री है जो मिट्टी और कार्बनिक सामग्री से बनी होती है।"},
    ]
    record = updesh_record("translation_enxx", "hi", messages, "enxx-1")
    assert record["lang"] == "hi"
    assert record["turns"][0]["content"].startswith("Adobe")


def test_hindi_multilingual_keeps_english_reasoning():
    row = {"messages": [
        {"role": "user", "content": "निम्नलिखित बहुविकल्पीय प्रश्न का उत्तर दें। कौन सी सामग्री दाबविद्युत है?"},
        {"role": "assistant", "content": "उत्तर: G",
         "reasoning_content": "The question asks which material is piezoelectric."},
    ]}
    record = ml2_record(row, "stem-0")
    assert record["lang"] == "hi" and record["source"] == "hi_ml2"
    assert record["turns"][1]["think"].startswith("The question asks")
    assert record["turns"][1]["content"] == "उत्तर: G"
    english = {"messages": [
        {"role": "user", "content": "Which material is piezoelectric?"},
        {"role": "assistant", "content": "G", "reasoning_content": "Look at the options."},
    ]}
    assert ml2_record(english, "no") is None


def test_think_tags_stay_in_the_updesh_answer():
    turns = chat_turns([
        {"role": "user", "content": "प्रश्न"},
        {"role": "assistant", "content": "<think>चरण</think> उत्तर"},
    ], keep_think=False)
    assert "think" not in turns[1]
    assert turns[1]["content"] == "चरण उत्तर"
    assert "<think>" not in turns[1]["content"]


def test_pralekha_train_pairs_go_both_ways_and_copies_are_dropped():
    good = pralekha_records({"src_lang": "eng", "tgt_lang": "hin", "src_txt": "Welcome once again.",
                             "tgt_txt": "एक बार फिर आपका स्वागत है।"}, "row")
    assert [record["lang"] for record in good] == ["hi", "en"]
    assert good[1]["turns"][0]["content"].startswith("एक बार")
    assert good[0]["turns"][1]["content"].startswith("एक बार")
    assert pralekha_records({"src_lang": "eng", "tgt_lang": "hin",
                             "src_txt": "My dear countrymen, Namaskar.",
                             "tgt_txt": "My dear countrymen, Namaskar."}, "copy") == []
    assert pralekha_records({"src_lang": "eng", "tgt_lang": "mal", "src_txt": "Hello there friend.",
                             "tgt_txt": "ഹലോ"}, "mal") == []


def test_bpcc_keeps_code_mixing_and_drops_an_english_copy(tmp_path):
    from spark_cpt.indic_rest import convert_bpcc
    path = tmp_path / "BPCC" / "daily"
    path.mkdir(parents=True)
    (path / "hin_Deva.tsv").write_text(
        "src_lang\ttgt_lang\tsrc\ttgt\n"
        "eng_Latn\thin_Deva\treply to new email from joe\tजगदीश के नए ईमेल का जवाब दें\n"
        "eng_Latn\thin_Deva\tsend tweet to walmart\twalmart को tweet भेज\n"
        "eng_Latn\thin_Deva\tHello there\tHello there\n",
        encoding="utf-8")
    (tmp_path / "BPCC" / "in22").mkdir()
    (tmp_path / "BPCC" / "in22" / "hin_Deva.tsv").write_text(
        "src_lang\ttgt_lang\tsrc\ttgt\neng_Latn\thin_Deva\tsecret benchmark\tगुप्त\n", encoding="utf-8")
    assert convert_bpcc(tmp_path / "BPCC", tmp_path / "out") == 4
    lines = [json.loads(line) for line in (tmp_path / "out" / "bpcc-hi-00000.jsonl").read_text().splitlines()]
    assert lines[0]["turns"][1]["content"].startswith("जगदीश")
    mixed = json.loads((tmp_path / "out" / "bpcc-en-00000.jsonl").read_text().splitlines()[1])
    assert "walmart" in mixed["turns"][0]["content"]
    written = "".join(path.read_text() for path in (tmp_path / "out").glob("*.jsonl"))
    assert "secret" not in written and "गुप्त" not in written


def test_dolly_uses_native_columns_and_drops_a_swapped_latin_cell():
    row = {
        "doc_id": "d1", "num_turns": 1,
        "hin_Deva": [["वर्जिन ऑस्ट्रेलिया ने कब काम करना शुरू किया?",
                      "वर्जिन ऑस्ट्रेलिया ने 31 अगस्त 2000 को काम करना शुरू किया।"]],
        "hin_Latn": [["virgine australia ney kab kaam karna shuru kiya?", "latin answer that must not be used"]],
        "npi_Deva": [["नेपाली प्रश्न", "नेपाली उत्तर"]],
        "tam_Taml": [["virgin australia eppo thodangiyathu?", "latin dumped in the tamil column"]],
    }
    records = align_records(row, "indic_dolly", "0")
    assert [record["lang"] for record in records] == ["hi"]
    assert records[0]["turns"][1]["content"].startswith("वर्जिन")
    assert "latin" not in json.dumps(records, ensure_ascii=False)


def test_aya_keeps_seven_language_codes():
    kept = aya_record({"inputs": "भारत की राजधानी क्या है?", "targets": "भारत की राजधानी नई दिल्ली है।",
                       "language_code": "hin", "user_id": "secret"}, "0")
    assert kept["lang"] == "hi" and "user_id" not in kept and "secret" not in json.dumps(kept)
    assert aya_record({"inputs": "Heestan waxaa", "targets": "Habeen ma hurdoo", "language_code": "som"}, "1") is None
    assert aya_record({"inputs": "प्रश्न", "targets": "उत्तर", "language_code": "npi"}, "2") is None
    assert aya_record({"inputs": "capital?", "targets": "The capital is Delhi.", "language_code": "hin"}, "3") is None
