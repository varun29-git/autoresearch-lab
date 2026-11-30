"""Pass/fail safety suite for the grafted 65,536-piece Spark tokenizer.

Every check is either a structural proof over the tokenizer files or an exact
comparison on real and adversarial text. The report lists each check with its
evidence; the exit status is non-zero if any check fails.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import tempfile
import time
import unicodedata
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

from spark_cpt.graft_tokenizer import (BYTE_ALPHABET, PINNED_IDS, is_dropped, is_target, raw_bytes,
                                       script_class, surface_of, to_bytelevel)
from spark_cpt.transplant import remap_tokenizer_config

SARVAM_SPACE = "\u2581"
BATCH = 256


class Report:
    def __init__(self):
        self.checks = []

    def check(self, name, ok, **evidence):
        self.checks.append({"check": name, "pass": bool(ok), **evidence})
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {json.dumps(evidence, ensure_ascii=False)[:400]}", flush=True)

    def info(self, name, **evidence):
        self.checks.append({"check": name, "pass": None, **evidence})
        print(f"INFO  {name}  {json.dumps(evidence, ensure_ascii=False)[:400]}", flush=True)


def merge_pairs(spec):
    return [tuple(p) if not isinstance(p, str) else tuple(p.split(" ")) for p in spec["model"]["merges"]]


def iter_rows(path):
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            yield json.loads(line)


def batches(items, size=BATCH):
    chunk = []
    for item in items:
        chunk.append(item)
        if len(chunk) == size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def check_structure(report, spec, spark_spec, kept):
    vocab = spec["model"]["vocab"]
    spark_vocab = spark_spec["model"]["vocab"]
    spark_at = {i: t for t, i in spark_vocab.items()}
    report.check("vocab ids are exactly 0..65535", sorted(vocab.values()) == list(range(65_536)),
                 size=len(vocab))
    same = {key: spec.get(key) == spark_spec.get(key)
            for key in ("normalizer", "pre_tokenizer", "post_processor", "decoder", "truncation", "padding")}
    model_same = {key: spec["model"].get(key) == spark_spec["model"].get(key)
                  for key in spark_spec["model"] if key not in ("vocab", "merges")}
    report.check("pipeline identical to Spark (normalizer, pre-tokenizer, decoder, post-processor, BPE flags)",
                 all(same.values()) and all(model_same.values()), pipeline=same, model=model_same)
    missing = sorted(b for b, c in enumerate(BYTE_ALPHABET) if c not in vocab)
    spark_missing = sorted(b for b, c in enumerate(BYTE_ALPHABET) if c not in spark_vocab)
    never_utf8 = [0xC0, 0xC1] + list(range(0xF5, 0x100))
    report.check("byte symbols: every byte that can occur in UTF-8 is present (same set as Spark)",
                 missing == spark_missing and set(missing) <= set(never_utf8),
                 missing=[hex(b) for b in missing])
    pinned = [i for i in range(PINNED_IDS) if vocab.get(spark_at[i]) != i]
    report.check("ids 0-13 unchanged", not pinned, moved=pinned)

    old_to_new = {old: new for new, old in enumerate(kept)}
    spark_added, added = spark_spec["added_tokens"], spec["added_tokens"]
    flags_ok = len(added) == len(spark_added) and all(
        {k: v for k, v in a.items() if k != "id"} == {k: v for k, v in b.items() if k != "id"}
        for a, b in zip(added, spark_added))
    ids_ok = all(old_to_new.get(b["id"]) == a["id"] and vocab.get(a["content"]) == a["id"]
                 for a, b in zip(added, spark_added))
    report.check("113 added tokens kept with identical content/flags and consistent ids",
                 flags_ok and ids_ok and len(added) == 113, count=len(added))

    merges = merge_pairs(spec)
    bad = [(l, r) for l, r in merges if l not in vocab or r not in vocab or l + r not in vocab]
    report.check("every merge uses and produces vocabulary tokens", not bad, merges=len(merges), bad=len(bad))
    report.check("no duplicate merges", len(set(merges)) == len(merges))
    outputs = {l + r for l, r in merges}
    added_contents = {a["content"] for a in added}
    orphan = [t for t in vocab if len(t) > 1 and t not in outputs and t not in added_contents]
    report.check("every multi-byte token is the output of a merge", not orphan,
                 orphans=[surface_of(t) or t for t in orphan[:10]])

    first_indic = next((k for k, (l, r) in enumerate(merges) if 0xE0 in raw_bytes(l + r)), len(merges))
    base, indic = merges[:first_indic], merges[first_indic:]
    spark_rank = {pair: k for k, pair in enumerate(merge_pairs(spark_spec))}
    ranks = [spark_rank.get(pair) for pair in base]
    report.check("base merges are Spark merges in Spark order",
                 None not in ranks and ranks == sorted(ranks), base=len(base))
    report.check("every grafted merge output contains byte 0xE0 (cannot touch non-Indic text)",
                 all(0xE0 in raw_bytes(l + r) for l, r in indic), indic=len(indic))
    dropped = [surface_of(t) for t in vocab if len(t) > 1 and surface_of(t) and any(is_dropped(c) for c in surface_of(t))]
    report.check("no token contains a dropped-script character (Urdu, CJK, Cyrillic, other Indic, ...)",
                 not dropped, examples=dropped[:10])
    return old_to_new


def check_id_map(report, spec, spark_spec, id_map):
    vocab = spec["model"]["vocab"]
    at = {i: t for t, i in vocab.items()}
    spark_at = {i: t for t, i in spark_spec["model"]["vocab"].items()}
    kept = id_map["kept_spark_ids"]
    report.check("kept Spark ids sorted, unique, in range", kept == sorted(set(kept)) and kept[-1] < len(spark_at),
                 kept=len(kept))
    wrong = [i for i, old in enumerate(kept) if at.get(i) != spark_at[old]]
    report.check("new id i carries the identical Spark string of kept_spark_ids[i] (row copy is correct)",
                 not wrong, mismatches=len(wrong))
    new = id_map["new"]
    ids_ok = [e["id"] for e in new] == list(range(len(kept), 65_536))
    report.check("new ids are exactly the rows after the kept block", ids_ok and len(kept) + len(new) == 65_536,
                 new=len(new))
    added_old = {a["id"] for a in spark_spec["added_tokens"]}
    spell = [e["token"] for e in new
             if e["token"] != at.get(e["id"]) or not e["constituents"]
             or any(c in added_old or c not in spark_at for c in e["constituents"])
             or b"".join(raw_bytes(spark_at[c]) for c in e["constituents"]) != raw_bytes(e["token"])]
    report.check("every new row's init constituents spell exactly that token's bytes in stock Spark",
                 not spell, bad=[surface_of(t) or t for t in spell[:10]])
    sizes = Counter(len(e["constituents"]) for e in new)
    report.info("new-row constituent counts", histogram=dict(sorted(sizes.items())))


def round_trip(tokenizer, texts):
    failures = []
    for chunk in batches(texts):
        encoded = tokenizer.encode_batch(chunk, add_special_tokens=False)
        decoded = tokenizer.decode_batch([e.ids for e in encoded], skip_special_tokens=False)
        failures.extend(t for t, d in zip(chunk, decoded) if t != d)
    return failures


def stress_corpus(sample_indic):
    texts = []
    points = [c for c in range(0x110000) if not 0xD800 <= c <= 0xDFFF]
    texts += ["".join(chr(c) for c in points[i:i + 64]) for i in range(0, len(points), 64)]
    texts += [" ".join(chr(c) for c in points[i:i + 32]) for i in range(0, 0x3000, 32)]
    texts += [unicodedata.normalize("NFD", t) for t in sample_indic] + [unicodedata.normalize("NFKD", t) for t in sample_indic]
    texts += [
        "    def f(x):\n\t\treturn x ** 2  # ≥ 0\r\n\r\n", " " * 257, "\n" * 40, "\t \t \u00a0\u2009\u202f\u3000\u2028\u2029",
        "\\int_0^\\infty e^{-x^2}\\,dx = \\frac{\\sqrt{\\pi}}{2} $$\\sum_{i=1}^{n} i$$",
        "👩‍👩‍👧‍👦 👍🏽 🇮🇳 ☺︎ ❤️‍🔥", "क्‍ष र‍्य क्‌ष ज़ फ़ ड़ ढ़ क़ ख़ ग़", "₹1,23,456.78 १२३४५ ১২৩ ૧૨૩ ௧௨௩ ౧౨౩ ೧೨೩ 2026-11-18",
        "یہ اردو کا ایک جملہ ہے۔", "ਇਹ ਪੰਜਾਬੀ ਹੈ।", "ഇത് മലയാളമാണ്.", "ଏହା ଓଡ଼ିଆ।", "这是中文。日本語です。한국어입니다.",
        "Это русский текст.", "هذا نص عربي.", "זה טקסט בעברית.", "นี่คือภาษาไทย", "මෙය සිංහල.",
        "<|User|", "<think", "</tool_call", "<|User|><|User|>", "<｜end▁of▁sentence｜>x<｜▁pad▁｜>",
        "\x00\x01\x1b[31mred\x1b[0m\x7f", "\ufeffBOM", "\ufffd\ufffd", "a\u0301\u0302\u0303e\u20dd", "Z̤͔ͧ̑̓ä͖̭̈̇lͮ̒ͫǧ̗͚̚o̙̔ͮ̇͐̇",
        "def नमस्ते():\n    print('नमस्ते दुनिया')  # हिंदी टिप्पणी", "SELECT * FROM t WHERE name='தமிழ்';",
        "mujhe kal office jaana hai lekin बारिश हो रही है, so I'll WFH 🙂",
    ]
    rng = random.Random(1234)
    pools = [range(0x20, 0x7F), range(0x900, 0x980), range(0x980, 0xA00), range(0xA80, 0xB00),
             range(0xB80, 0xC00), range(0xC00, 0xC80), range(0xC80, 0xD00), range(0x200B, 0x2010),
             range(0x300, 0x370), range(0x1F300, 0x1F650), range(0x4E00, 0x4E80), range(0x600, 0x700)]
    for _ in range(20_000):
        texts.append("".join(chr(rng.choice(rng.choice(pools))) if rng.random() > 0.1 else rng.choice(" \n\t")
                             for _ in range(rng.randint(1, 60))))
    return texts


def check_round_trip(report, new, sample, heldout):
    for label, normalize in (("raw", False), ("NFC", True)):
        total, failures = 0, []
        for chunk in batches((r["text"] for r in iter_rows(sample)), 4096):
            if normalize:
                chunk = [unicodedata.normalize("NFC", t) for t in chunk]
            total += len(chunk)
            failures.extend(round_trip(new, chunk))
        report.check(f"exact round trip, full training sample ({label})", not failures,
                     docs=total, failures=len(failures))
    held = [r["text"] for r in iter_rows(heldout)]
    failures = round_trip(new, held)
    report.check("exact round trip, held-out sample", not failures, docs=len(held), failures=len(failures))
    indic = [r["text"][:2000] for r in iter_rows(heldout) if r["language"] != "en"][:300]
    stress = stress_corpus(indic)
    failures = round_trip(new, stress)
    report.check("exact round trip, stress corpus (every code point, dropped scripts, NFD/NFKD, emoji, code, "
                 "LaTeX, whitespace, partial specials, random)", not failures,
                 strings=len(stress), failures=len(failures), examples=[repr(f[:60]) for f in failures[:5]])
    ids = list(range(65_536))
    try:
        new.decode_batch([[i] for i in ids], skip_special_tokens=False)
        ok = True
    except Exception as error:  # noqa: BLE001 - any decoder error is the failure being tested
        ok, ids = False, repr(error)
    report.check("every single id decodes without error", ok)


def check_english_invariance(report, new, spark, sample, kept_strings, docs):
    """A word whose stock Spark pieces are all kept must get the same pieces.

    Removing merges that are never used on the way to kept pieces cannot change
    BPE's choices, so any difference here is a builder bug.
    """
    pre = spark.pre_tokenizer
    chunks = Counter()
    seen = 0
    for k, row in enumerate(iter_rows(sample)):
        if seen >= docs:
            break
        if k % 3:
            continue
        for chunk, _ in pre.pre_tokenize_str(row["text"]):
            if 0xE0 not in raw_bytes(chunk):
                chunks[chunk] += 1
        seen += 1
    spark_model, new_model = spark.model, new.model
    covered = covered_occ = violations = total_occ = 0
    bad = []
    for chunk, count in chunks.items():
        total_occ += count
        stock = [t.value for t in spark_model.tokenize(chunk)]
        if not all(piece in kept_strings for piece in stock):
            continue
        covered += 1
        covered_occ += count
        if [t.value for t in new_model.tokenize(chunk)] != stock:
            violations += 1
            bad.append(surface_of(chunk) or chunk)
    report.check("English invariance: every non-Indic word whose Spark pieces are all kept tokenizes identically",
                 violations == 0, docs=seen, unique_words=len(chunks), covered_words=covered,
                 covered_occurrence_share=round(covered_occ / max(1, total_occ), 4), violations=violations,
                 examples=bad[:10])


def check_sarvam_agreement(report, new, sarvam, heldout, sample, docs):
    pre = new.pre_tokenizer
    words = Counter()
    rows = [r for r in iter_rows(heldout) if r["language"] != "en"]
    for k, row in enumerate(iter_rows(sample)):
        if row["language"] != "en" and k % 5 == 0:
            rows.append(row)
        if len(rows) >= docs:
            break
    for row in rows:
        text = unicodedata.normalize("NFC", row["text"])
        for chunk, _ in pre.pre_tokenize_str(text):
            surface = surface_of(chunk)
            if surface and surface.startswith(" ") and len(surface) > 1 and all(is_target(c) for c in surface[1:]):
                words[surface] += 1
    same = total = 0
    for surface, count in words.items():
        ours = [surface_of(t.value) for t in new.model.tokenize(to_bytelevel(surface))]
        theirs = [p.replace(SARVAM_SPACE, " ") for p in sarvam.encode(surface[1:], add_special_tokens=False).tokens]
        total += count
        same += count * (ours == theirs)
    report.info("segmentation identical to Sarvam-1 on native-script words (occurrence-weighted)",
                share=round(same / max(1, total), 4), unique_words=len(words))


def check_hf(report, tokenizer_path, spark_dir, old_to_new, heldout):
    from transformers import AutoTokenizer

    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy2(tokenizer_path, Path(tmp) / "tokenizer.json")
        config = json.loads((spark_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
        (Path(tmp) / "tokenizer_config.json").write_text(
            json.dumps(remap_tokenizer_config(config, old_to_new), ensure_ascii=False), encoding="utf-8")
        hf = AutoTokenizer.from_pretrained(tmp)
        stock = AutoTokenizer.from_pretrained(str(spark_dir))
        raw = Tokenizer.from_file(str(tokenizer_path))
        texts = [r["text"] for r in iter_rows(heldout)][:300]
        same_ids = all(hf.encode(t, add_special_tokens=False) == raw.encode(t, add_special_tokens=False).ids
                       for t in texts)
        same_text = all(hf.decode(hf.encode(t, add_special_tokens=False)) == t for t in texts)
        special_ids = {name: getattr(hf, f"{name}_token_id") for name in ("bos", "eos", "pad", "unk")}
        stock_special = {name: getattr(stock, f"{name}_token_id") for name in ("bos", "eos", "pad", "unk")}
        report.check("HF AutoTokenizer: same ids as tokenizers, exact decode, bos/eos/pad/unk unchanged",
                     same_ids and same_text and special_ids == stock_special, ids=special_ids)
        messages = [
            {"role": "system", "content": "आप एक सहायक हैं।"},
            {"role": "user", "content": "தமிழில் ஒரு கவிதை எழுது, and explain it in English."},
            {"role": "assistant", "reasoning_content": "సరే, ముందు ఆలోచిద్దాం.", "content": "ಇಲ್ಲಿದೆ:",
             "tool_calls": [{"function": {"name": "search", "arguments": {"q": "ગુજરાતી", "n": 3}}}]},
            {"role": "tool", "content": "{\"result\": \"বাংলা\"}"},
            {"role": "user", "content": "मराठीत सांगा."},
        ]
        tools = [{"type": "function", "function": {"name": "search", "parameters": {"type": "object"}}}]
        ok = True
        for effort in ("high", "low"):
            ours = hf.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True,
                                          reasoning_effort=effort)
            theirs = stock.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True,
                                               reasoning_effort=effort)
            ids = hf.encode(ours, add_special_tokens=False)
            stock_ids = stock.encode(theirs, add_special_tokens=False)
            specials_ours = [hf.convert_ids_to_tokens(i) for i in ids if i in hf.all_special_ids or
                             hf.convert_ids_to_tokens(i) in hf.get_added_vocab()]
            specials_stock = [stock.convert_ids_to_tokens(i) for i in stock_ids if i in stock.all_special_ids or
                              stock.convert_ids_to_tokens(i) in stock.get_added_vocab()]
            ok &= ours == theirs and hf.decode(ids) == ours and specials_ours == specials_stock
        report.check("chat template renders identically to Spark; same special-token sequence; exact decode", ok,
                     special_tokens_in_chat=len(specials_ours))


def check_speed(report, new, spark, sample):
    texts = {"en": [], "indic": []}
    for row in iter_rows(sample):
        key = "en" if row["language"] == "en" else "indic"
        if sum(map(len, texts[key])) < 20_000_000:
            texts[key].append(row["text"])
        if all(sum(map(len, v)) >= 20_000_000 for v in texts.values()):
            break
    result = {}
    for key, docs in texts.items():
        size = sum(len(t.encode("utf-8")) for t in docs) / 1e6
        for name, tok in (("new", new), ("spark", spark)):
            start = time.perf_counter()
            for chunk in batches(docs, 1024):
                tok.encode_batch(chunk, add_special_tokens=False)
            result[f"{key}_{name}_MB_per_s"] = round(size / (time.perf_counter() - start), 1)
    report.info("encode throughput (all laptop cores)", **result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer-dir", required=True)
    parser.add_argument("--spark-dir", required=True, help="stock Spark tokenizer.json + tokenizer_config.json")
    parser.add_argument("--sarvam", required=True)
    parser.add_argument("--sample", required=True)
    parser.add_argument("--heldout", required=True)
    parser.add_argument("--english-docs", type=int, default=40_000)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    tok_dir, spark_dir = Path(args.tokenizer_dir), Path(args.spark_dir)
    spec = json.loads((tok_dir / "tokenizer.json").read_text(encoding="utf-8"))
    spark_spec = json.loads((spark_dir / "tokenizer.json").read_text(encoding="utf-8"))
    id_map = json.loads((tok_dir / "id_map.json").read_text(encoding="utf-8"))
    new = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
    spark = Tokenizer.from_file(str(spark_dir / "tokenizer.json"))
    sarvam = Tokenizer.from_file(args.sarvam)
    report = Report()

    old_to_new = check_structure(report, spec, spark_spec, id_map["kept_spark_ids"])
    check_id_map(report, spec, spark_spec, id_map)
    spark_at = {i: t for t, i in spark_spec["model"]["vocab"].items()}
    kept_strings = {spark_at[i] for i in id_map["kept_spark_ids"]}
    check_english_invariance(report, new, spark, args.sample, kept_strings, args.english_docs)
    check_round_trip(report, new, args.sample, args.heldout)
    check_hf(report, tok_dir / "tokenizer.json", spark_dir, old_to_new, args.heldout)
    check_sarvam_agreement(report, new, sarvam, args.heldout, args.sample, 4000)
    check_speed(report, new, spark, args.sample)

    failed = [c["check"] for c in report.checks if c["pass"] is False]
    Path(args.output).write_text(json.dumps({"tokenizer_sha256": __import__("hashlib").sha256(
        (tok_dir / "tokenizer.json").read_bytes()).hexdigest(), "failed": failed, "checks": report.checks},
        indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\n{len(failed)} failed of {sum(c['pass'] is not None for c in report.checks)} checks")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
