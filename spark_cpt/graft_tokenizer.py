"""Build the 65,536-piece Spark tokenizer: prune Spark, graft Sarvam-1 Indic.

Layout of the result (a single byte-level BPE ``tokenizer.json``):

* Kept Spark pieces keep their relative order and their pretrained rows. Ids
  0-13 do not move. All 113 Spark added tokens are kept.
* Every target-script character starts with UTF-8 byte 0xE0. Spark merges whose
  output has no 0xE0 byte are kept in Spark order ("base" block); they can
  never touch Indic bytes. Every merge whose output has 0xE0 is rebuilt in an
  Indic block placed after the base block: character-building byte merges,
  then Sarvam-1 merges in Sarvam rank order, then one merge per Spark-only
  Indic piece that Sarvam segmentation can still reach.
* Spark pieces in dropped scripts (CJK, Cyrillic, Arabic/Urdu, other Indic
  scripts, ...) and byte fragments that no kept piece needs are removed.
* English/code/math pieces and Sarvam pieces compete for the remaining slots
  by token occurrences on the curriculum sample, with merge ancestors closed.
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer

PINNED_IDS = 14
TARGET_BLOCKS = ((0x0900, 0x097F), (0x0980, 0x09FF), (0x0A80, 0x0AFF),
                 (0x0B80, 0x0BFF), (0x0C00, 0x0C7F), (0x0C80, 0x0CFF))
DROP_RANGES = (
    (0x0400, 0x052F), (0x0530, 0x058F), (0x0590, 0x05FF), (0x0600, 0x06FF),
    (0x0700, 0x074F), (0x0750, 0x077F), (0x0780, 0x07BF), (0x07C0, 0x07FF),
    (0x0800, 0x08FF), (0x0A00, 0x0A7F), (0x0B00, 0x0B7F), (0x0D00, 0x0D7F),
    (0x0D80, 0x0DFF), (0x0E00, 0x0E7F), (0x0E80, 0x0EFF), (0x0F00, 0x0FFF),
    (0x1000, 0x109F), (0x10A0, 0x10FF), (0x1100, 0x11FF), (0x1200, 0x139F),
    (0x13A0, 0x13FF), (0x1780, 0x17FF), (0x1800, 0x18AF), (0x2E80, 0x2FDF),
    (0x3040, 0x30FF), (0x3100, 0x312F), (0x3130, 0x318F), (0x31A0, 0x31FF),
    (0x3400, 0x4DBF), (0x4E00, 0x9FFF), (0xA000, 0xA4CF), (0xAC00, 0xD7AF),
    (0xF900, 0xFAFF), (0xFB1D, 0xFB4F), (0xFB50, 0xFDFF), (0xFE70, 0xFEFF),
    (0xFF65, 0xFFDC), (0x20000, 0x323AF),
)
SARVAM_SPACE = "\u2581"


def bytes_to_unicode():
    keep = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + \
        list(range(ord("®"), ord("ÿ") + 1))
    chars = keep[:]
    extra = 0
    for byte in range(256):
        if byte not in keep:
            keep.append(byte)
            chars.append(256 + extra)
            extra += 1
    table = dict(zip(keep, (chr(c) for c in chars)))
    return [table[b] for b in range(256)]


BYTE_ALPHABET = bytes_to_unicode()
BYTE_OF = {char: byte for byte, char in enumerate(BYTE_ALPHABET)}


def to_bytelevel(text):
    return "".join(BYTE_ALPHABET[b] for b in text.encode("utf-8"))


def raw_bytes(token):
    return bytes(BYTE_OF[char] for char in token)


def surface_of(token):
    try:
        return raw_bytes(token).decode("utf-8")
    except (KeyError, UnicodeDecodeError):
        return None


def is_target(char):
    code = ord(char)
    return any(lo <= code <= hi for lo, hi in TARGET_BLOCKS)


def is_dropped(char):
    code = ord(char)
    return any(lo <= code <= hi for lo, hi in DROP_RANGES)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def target_fragments():
    """The two-byte prefixes (E0 xx) that start target-script characters."""
    seconds = set()
    for lo, hi in TARGET_BLOCKS:
        for code in range(lo, hi + 1):
            seconds.add(chr(code).encode("utf-8")[1])
    return {BYTE_ALPHABET[0xE0] + BYTE_ALPHABET[second] for second in sorted(seconds)}


def iter_sample(path, limit_bytes=None):
    used = 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            used += len(row["text"])
            yield row
            if limit_bytes and used >= limit_bytes:
                return


def script_class(text):
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "other"
    native = sum(1 for c in letters if 0x0900 <= ord(c) <= 0x0CFF)
    return "native" if native >= 0.5 * len(letters) else "latin"


def count_tokens(tokenizer, texts, batch=512):
    counts = Counter()
    for start in range(0, len(texts), batch):
        for encoding in tokenizer.encode_batch(texts[start:start + batch], add_special_tokens=False):
            counts.update(encoding.ids)
    return counts


class Spark:
    def __init__(self, path):
        self.path = Path(path)
        self.raw = json.loads(self.path.read_text(encoding="utf-8"))
        model = self.raw["model"]
        self.vocab = model["vocab"]
        self.token_at = {index: token for token, index in self.vocab.items()}
        self.merges = [tuple(pair) if not isinstance(pair, str) else tuple(pair.split(" "))
                       for pair in model["merges"]]
        self.added_ids = {item["id"] for item in self.raw["added_tokens"]}
        self.parents = {}
        for left, right in self.merges:
            self.parents.setdefault(left + right, (left, right))
        self.tokenizer = Tokenizer.from_file(str(self.path))
        self.pre = self.tokenizer.pre_tokenizer

    def classify(self):
        fragments = target_fragments()
        classes = {}
        for token, index in self.vocab.items():
            if index in self.added_ids:
                classes[token] = "added"
                continue
            if len(token) == 1:
                classes[token] = "byte"
                continue
            raw = raw_bytes(token)
            surface = surface_of(token)
            if 0xE0 in raw:
                if surface is not None and any(is_target(c) for c in surface) and \
                        not any(is_dropped(c) for c in surface):
                    classes[token] = "indic"
                elif token in fragments:
                    classes[token] = "fragment"
                else:
                    classes[token] = "drop"
            elif surface is None:
                classes[token] = "partial"
            elif any(is_dropped(c) for c in surface):
                classes[token] = "drop"
            else:
                classes[token] = "english"
        return classes

    def single_chunk(self, surface):
        pieces = self.pre.pre_tokenize_str(surface)
        return len(pieces) == 1 and pieces[0][0] == to_bytelevel(surface)


class Sarvam:
    def __init__(self, path):
        self.path = Path(path)
        self.raw = json.loads(self.path.read_text(encoding="utf-8"))
        self.vocab = self.raw["model"]["vocab"]
        self.merges = [tuple(pair) if not isinstance(pair, str) else tuple(pair.split(" "))
                       for pair in self.raw["model"]["merges"]]
        self.tokenizer = Tokenizer.from_file(str(self.path))

    @staticmethod
    def bytelevel(piece):
        return to_bytelevel(piece.replace(SARVAM_SPACE, " "))


def ancestors(token, parents, have):
    """Tokens needed (not yet in ``have``) to build ``token`` through ``parents``."""
    need, stack = [], [token]
    seen = set()
    while stack:
        item = stack.pop()
        if item in have or item in seen:
            continue
        seen.add(item)
        need.append(item)
        pair = parents.get(item)
        if pair:
            stack.extend(pair)
    return need


def build_spec(spark, vocab_tokens, merges, added_map):
    spec = json.loads(json.dumps(spark.raw))
    spec["model"]["vocab"] = vocab_tokens
    spec["model"]["merges"] = [[left, right] for left, right in merges]
    spec["added_tokens"] = [dict(item, id=added_map[item["id"]]) for item in spark.raw["added_tokens"]]
    return spec


def tokenizer_from_spec(spec):
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as handle:
        json.dump(spec, handle, ensure_ascii=False)
        name = handle.name
    try:
        return Tokenizer.from_file(name)
    finally:
        Path(name).unlink()


class Graft:
    def __init__(self, spark, sarvam, english_counts, sarvam_counts, char_counts, vocab_size,
                 min_char_count, english_floor):
        self.spark, self.sarvam = spark, sarvam
        self.vocab_size = vocab_size
        self.classes = spark.classify()
        self.english_counts = english_counts
        self.english_floor = english_floor
        cls = self.classes
        self.fixed = {t for t, c in cls.items() if c in ("added", "byte", "fragment")}
        self.spark_indic = {t for t, c in cls.items() if c == "indic"}
        # Fragments Spark lacks become new pieces.
        self.new_fragments = sorted(target_fragments() - set(spark.vocab))
        # Sarvam candidates: target-script pieces that live inside one Spark pre-token.
        self.sarvam_piece = {}
        for piece in sarvam.vocab:
            surface = piece.replace(SARVAM_SPACE, " ")
            if not surface or not any(is_target(c) for c in surface):
                continue
            body = surface[1:] if surface.startswith(" ") else surface
            if not body or any(not (is_target(c) or c in "\u200c\u200d") for c in body):
                continue
            if not spark.single_chunk(surface):
                continue
            self.sarvam_piece[sarvam.bytelevel(piece)] = piece
        self.sarvam_counts = {sarvam.bytelevel(p): n for p, n in sarvam_counts.items()
                              if sarvam.bytelevel(p) in self.sarvam_piece}
        self.sarvam_rank = {}
        self.sarvam_parents = {}
        for rank, (left, right) in enumerate(sarvam.merges):
            out = sarvam.bytelevel(left + right)
            if out not in self.sarvam_piece:
                continue
            pair = (sarvam.bytelevel(left), sarvam.bytelevel(right))
            self.sarvam_parents.setdefault(out, pair)
        # Characters: every target char Sarvam or Spark has, plus frequent sample chars.
        chars = set()
        for token in list(self.spark_indic) + list(self.sarvam_piece):
            for char in raw_bytes(token).decode("utf-8"):
                if is_target(char):
                    chars.add(char)
        chars.update(c for c, n in char_counts.items() if is_target(c) and n >= min_char_count)
        self.chars = {to_bytelevel(c) for c in chars}

    def _need(self, kind, token, chosen):
        cls = self.classes
        if kind == 0:
            need = ancestors(token, self.spark.parents, chosen)
            return None if any(cls.get(item) in ("drop", "indic", None) for item in need) else need
        need = ancestors(token, self.sarvam_parents, chosen)
        extra = []
        for item in need:
            if item in self.sarvam_piece:
                continue
            if cls.get(item) not in ("english", "partial", "byte"):
                return None
            extra.extend(ancestors(item, self.spark.parents, chosen | set(need) | set(extra)))
        need = need + [item for item in extra if item not in need]
        return None if any(cls.get(item) in ("drop",) for item in need) else need

    def select(self, exclude=frozenset()):
        cls = self.classes
        chosen = set(self.fixed) | set(self.new_fragments) | self.chars
        chosen |= {t for t in self.spark_indic if t not in exclude}
        for token in sorted(t for t in chosen if t in self.sarvam_piece):
            need = self._need(1, token, chosen - {token})
            if need is not None:
                chosen.update(need)
        english = sorted(((count, self.spark.token_at[index]) for index, count in self.english_counts.items()
                          if cls.get(self.spark.token_at.get(index)) == "english"), reverse=True)
        for _count, token in english[:self.english_floor]:
            need = self._need(0, token, chosen)
            if need is not None:
                chosen.update(need)
        heap = [(-count, 0, token) for count, token in english]
        heap += [(-count, 1, token) for token, count in self.sarvam_counts.items()
                 if token not in chosen and token not in exclude]
        heapq.heapify(heap)
        while heap and len(chosen) < self.vocab_size:
            _negative, kind, token = heapq.heappop(heap)
            if token in chosen:
                continue
            need = self._need(kind, token, chosen)
            if need is None or len(chosen) + len(need) > self.vocab_size:
                continue
            chosen.update(need)
        return chosen

    def merges_for(self, chosen, spark_only_merges=()):
        base = []
        for left, right in self.spark.merges:
            out = left + right
            if 0xE0 in raw_bytes(out):
                continue
            if left in chosen and right in chosen and out in chosen:
                base.append((left, right))
        indic = []
        fragments = sorted(t for t in chosen if t in target_fragments())
        for fragment in fragments:
            indic.append((fragment[0], fragment[1]))
        for char in sorted(self.chars & chosen):
            if len(char) == 3 and char[:2] in chosen:
                indic.append((char[:2], char[2]))
        seen = set(indic)
        for left, right in self.sarvam.merges:
            pair = (self.sarvam.bytelevel(left), self.sarvam.bytelevel(right))
            out = pair[0] + pair[1]
            if out in chosen and pair[0] in chosen and pair[1] in chosen and \
                    out in self.sarvam_piece and pair not in seen and len(raw_bytes(out)) > 3:
                indic.append(pair)
                seen.add(pair)
        for pair in spark_only_merges:
            if pair not in seen:
                indic.append(pair)
                seen.add(pair)
        return base, indic

    def assemble(self, chosen, spark_only_merges=()):
        kept_spark = sorted((self.spark.vocab[t], t) for t in chosen if t in self.spark.vocab)
        new_tokens = [t for t in chosen if t not in self.spark.vocab]
        sarvam_order = {self.sarvam.bytelevel(p): i for p, i in self.sarvam.vocab.items()}
        new_tokens.sort(key=lambda t: (0 if t in target_fragments() else 1 if t in self.chars else 2,
                                       sarvam_order.get(t, 1 << 30), t))
        vocab = {}
        old_to_new = {}
        for new_id, (old_id, token) in enumerate(kept_spark):
            vocab[token] = new_id
            old_to_new[old_id] = new_id
        for token in new_tokens:
            vocab[token] = len(vocab)
        if any(old_to_new.get(i) != i for i in range(PINNED_IDS)):
            raise RuntimeError("pinned ids moved")
        base, indic = self.merges_for(chosen, spark_only_merges)
        added_map = {i: old_to_new[i] for i in self.spark.added_ids}
        spec = build_spec(self.spark, vocab, base + indic, added_map)
        return spec, vocab, old_to_new, new_tokens, len(base), len(indic)


def spark_only_reach(graft, chosen):
    """Merges that make Spark-only Indic pieces reachable, and pieces that are not."""
    spec, vocab, *_ = graft.assemble(chosen)
    tokenizer = tokenizer_from_spec(spec)
    sarvam_surfaces = set(graft.sarvam_piece) & chosen
    merges, unreachable = [], []
    pending = sorted((graft.spark.vocab[t], t) for t in graft.spark_indic
                     if t in chosen and t not in sarvam_surfaces and len(raw_bytes(t)) > 3)
    for _old, token in pending:
        surface = raw_bytes(token).decode("utf-8")
        pieces = tokenizer.encode(surface, add_special_tokens=False).tokens
        if len(pieces) == 1:
            continue
        if len(pieces) == 2 and all(p in vocab for p in pieces):
            merges.append((pieces[0], pieces[1]))
        else:
            unreachable.append(token)
    return merges, unreachable


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spark", required=True)
    parser.add_argument("--sarvam", required=True)
    parser.add_argument("--sample", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--vocab-size", type=int, default=65_536)
    parser.add_argument("--sample-chars", type=int, default=400_000_000)
    parser.add_argument("--min-char-count", type=int, default=50)
    parser.add_argument("--english-floor", type=int, default=0)
    parser.add_argument("--latin-indic-weight", type=float, default=1.0,
                        help="count multiplier for romanized rows of Indic languages")
    parser.add_argument("--code-weight", type=float, default=1.0,
                        help="count multiplier for Spark tokens in English code rows")
    parser.add_argument("--english-weight", type=float, default=1.0,
                        help="count multiplier for kept-Spark (pretrained) candidates against new Sarvam pieces")
    parser.add_argument("--exclude", help="JSON list of byte-level tokens that may not be selected")
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    spark = Spark(args.spark)
    sarvam = Sarvam(args.sarvam)
    counts_path = out / "counts.json"
    if counts_path.exists():
        cached = json.loads(counts_path.read_text())
        english_counts = Counter({int(k): v for k, v in cached["spark"].items()})
        sarvam_counts = Counter(cached["sarvam"])
        char_counts = Counter(cached["chars"])
    else:
        texts, indic_texts = [], []
        char_counts = Counter()
        for row in iter_sample(args.sample, args.sample_chars):
            text = unicodedata.normalize("NFC", row["text"])
            texts.append(text)
            if row["language"] != "en":
                indic_texts.append(text)
                char_counts.update(c for c in text if is_target(c))
        english_counts = count_tokens(spark.tokenizer, texts)
        sarvam_ids = count_tokens(sarvam.tokenizer, indic_texts)
        id_to_piece = {i: p for p, i in sarvam.vocab.items()}
        sarvam_counts = Counter({id_to_piece[i]: n for i, n in sarvam_ids.items()})
        cached = {"spark": english_counts, "sarvam": sarvam_counts, "chars": char_counts}
        counts_path.write_text(json.dumps(cached, ensure_ascii=False))
    if "spark_latin_indic" not in cached:
        latin = [unicodedata.normalize("NFC", row["text"]) for row in iter_sample(args.sample, args.sample_chars)
                 if row["language"] != "en" and script_class(row["text"]) == "latin"]
        cached["spark_latin_indic"] = count_tokens(spark.tokenizer, latin)
        counts_path.write_text(json.dumps(cached, ensure_ascii=False))
    if "spark_code" not in cached:
        code = [unicodedata.normalize("NFC", row["text"]) for row in iter_sample(args.sample, args.sample_chars)
                if row["language"] == "en" and "code" in row["source"].lower()]
        cached["spark_code"] = count_tokens(spark.tokenizer, code)
        counts_path.write_text(json.dumps(cached, ensure_ascii=False))
    latin_counts = Counter({int(k): v for k, v in cached["spark_latin_indic"].items()})
    for index, count in latin_counts.items():
        english_counts[index] += round((args.latin_indic_weight - 1.0) * count)
    code_counts = Counter({int(k): v for k, v in cached["spark_code"].items()})
    for index, count in code_counts.items():
        english_counts[index] += round((args.code_weight - 1.0) * count)
    if args.english_weight != 1.0:
        english_counts = Counter({i: round(n * args.english_weight) for i, n in english_counts.items()})

    graft = Graft(spark, sarvam, english_counts, sarvam_counts, char_counts, args.vocab_size,
                  args.min_char_count, args.english_floor)
    user_excluded = set(json.loads(Path(args.exclude).read_text(encoding="utf-8"))) if args.exclude else set()
    excluded = set(user_excluded)
    orphans = []
    for _round in range(6):
        chosen = graft.select(frozenset(excluded))
        merges, unreachable = spark_only_reach(graft, chosen)
        spec, vocab, old_to_new, new_tokens, base_merges, indic_merges = graft.assemble(chosen, merges)
        outputs = {tuple(pair)[0] + tuple(pair)[1] for pair in spec["model"]["merges"]}
        added_contents = {item["content"] for item in spec["added_tokens"]}
        orphans = [t for t in vocab if len(t) > 1 and t not in outputs and t not in added_contents]
        if not unreachable and not orphans:
            break
        excluded.update(unreachable)
        excluded.update(orphans)
    if unreachable or orphans:
        raise RuntimeError(f"{len(unreachable)} unreachable and {len(orphans)} orphan tokens remain")
    if len(vocab) != args.vocab_size:
        raise RuntimeError(f"vocab {len(vocab)} != {args.vocab_size}")
    (out / "tokenizer.json").write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    new_entries = []
    for token in new_tokens:
        raw = raw_bytes(token)
        try:
            surface = raw.decode("utf-8")
            constituents = spark.tokenizer.encode(surface, add_special_tokens=False).ids
        except UnicodeDecodeError:
            constituents = [spark.vocab[c] for c in token]
        new_entries.append({"id": vocab[token], "token": token, "constituents": constituents})
    mapping = {"kept_spark_ids": sorted(old_to_new), "new": new_entries}
    (out / "id_map.json").write_text(json.dumps(mapping, ensure_ascii=False), encoding="utf-8")
    cls = graft.classes
    kept_by_class = Counter(cls[t] for t in chosen if t in cls)
    stats = {
        "spark_sha256": sha256(args.spark),
        "sarvam_sha256": sha256(args.sarvam),
        "vocab_size": len(vocab),
        "kept_spark": len(old_to_new),
        "kept_spark_by_class": dict(kept_by_class),
        "spark_by_class": dict(Counter(cls.values())),
        "new_pieces": len(new_tokens),
        "new_sarvam_pieces": sum(1 for t in new_tokens if t in graft.sarvam_piece),
        "new_fragments": len(graft.new_fragments),
        "new_chars": sum(1 for t in new_tokens if t in graft.chars),
        "sarvam_candidates": len(graft.sarvam_piece),
        "sarvam_reused_spark_rows": sum(1 for t in graft.sarvam_piece if t in chosen and t in spark.vocab),
        "latin_indic_weight": args.latin_indic_weight,
        "code_weight": args.code_weight,
        "english_weight": args.english_weight,
        "user_excluded": len(user_excluded),
        "spark_indic_unreachable_dropped": len(excluded - user_excluded),
        "spark_indic_unreachable_final": len(unreachable),
        "spark_only_indic_merges": len(merges),
        "base_merges": base_merges,
        "indic_merges": indic_merges,
        "tokenizer_sha256": sha256(out / "tokenizer.json"),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
