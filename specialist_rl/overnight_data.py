"""Build a split-preserving, content-verifiable overnight specialist curriculum."""
from __future__ import annotations

import base64
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct

ABSTAIN = {"hi": "जानकारी उपलब्ध नहीं है", "mr": "माहिती उपलब्ध नाही", "bn": "তথ্য দেওয়া নেই",
           "ta": "தகவல் இல்லை", "te": "సమాచారం లేదు", "kn": "ಮಾಹಿತಿ ಲಭ್ಯವಿಲ್ಲ", "gu": "માહિતી ઉપલબ્ધ નથી"}
FORMATS = ("plain", "json", "bullet", "tag")
FORMAT_REQUEST = {
    "plain": "Reply with only the answer, without explanation.",
    "json": 'Reply with only a valid JSON object with exactly one key, "answer", whose value is the answer string.',
    "bullet": "Reply with exactly one bullet line, starting with '- ', followed by the answer. No other text.",
    "tag": "Reply with only <answer>the answer</answer>. No other text.",
}


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def render(renderer, row, user, mode, cap):
    from spark_cpt.rl_if import render_ids
    ids = render_ids(renderer, user, mode)
    return dict(row, user=user, mode=mode, cap=cap, prompt_tokens=len(ids),
                prompt=base64.b64encode(struct.pack(f"<{len(ids)}H", *ids)).decode())


def grounded_rows(rows, renderer):
    """Use existing aligned passage answers; never invent an answer to an open question."""
    for row in rows:
        if row["pool"] != "knowledge" or row["lang"] == "en" or row.get("mode") != "off":
            continue
        passage, sep, tail = row["user"].partition("\n\nQuestion:")
        if not sep:
            raise ValueError(f"missing passage/question delimiter: {row['id']}")
        question = tail.split("\n\nAnswer with", 1)[0].strip()
        answers = row["gold"]["answers"]
        if not all(answer in passage for answer in answers):
            raise ValueError(f"unaligned answer: {row['id']}")
        base = row["id"].removesuffix("/off")
        index = int(digest(base)[:8], 16)
        fmt = FORMATS[index % len(FORMATS)]
        missing = index % 10 == 0
        expected = [ABSTAIN[row["lang"]]] if missing else answers
        context = "[No passage provided.]" if missing else passage
        user = (f"Use only the passage below to answer the question. If the passage does not state the answer, "
                f"reply with '{ABSTAIN[row['lang']]}'. Do not use outside knowledge.\n\nPassage:\n{context}"
                f"\n\nQuestion: {question}\n\n{FORMAT_REQUEST[fmt]}")
        for mode in ("off", "low"):
            variant_id = f"grounded-if/{base}" + ('/off' if mode == 'off' else '')
            derived = dict(row, id=variant_id, pool="instructions", source="grounded_if_v1",
                           check="ifeval_g", target=row["lang"], verified_answers=expected, answer_format=fmt,
                           unanswerable=missing, parent_id=base,
                           gold={"instruction_id_list": ["language:response_language"],
                                 "kwargs": [{"language": row["lang"]}]})
            yield render(renderer, derived, user, mode, 384 if mode == "off" else 768)


def reference_text(item):
    """A short, fully checkable direct-answer replay target; no fabricated reasoning."""
    if item.get("source") == "grounded_if_v1":
        answer = item["verified_answers"][0]
        return {"plain": answer, "json": json.dumps({"answer": answer}, ensure_ascii=False),
                "bullet": "- " + answer, "tag": "<answer>" + answer + "</answer>"}[item["answer_format"]]
    if item["check"] == "chrf":
        return item["gold"]
    if item["check"] == "short_answer":
        return item["gold"]["answers"][0]
    return None


def build(source, output, template, tokenizer):
    from spark_cpt.sft_render import Renderer
    from specialist_rl.rebuild import write_candidate
    from specialist_rl.readiness import prepare_launch
    from tokenizers import Tokenizer

    source, output = Path(source), Path(output)
    renderer = Renderer(template, tokenizer, 16384)
    tok = Tokenizer.from_file(tokenizer)
    selected = {}
    for split in ("train", "heldout"):
        rows = [json.loads(s) for s in (source / f"{split}.jsonl").open()]
        # Keep existing STEM/reading/translation prompts and golds unchanged.
        selected[split] = [r for r in rows if r["lang"] != "en" and r["pool"] in
                           ("math", "science", "knowledge", "translation")]
        selected[split].extend(grounded_rows(rows, renderer))
    manifest = write_candidate(output, selected["train"], selected["heldout"], tokenizer=tok)
    if not manifest["structural_ready"]:
        raise ValueError(f"overnight candidate failed structural audit: {manifest['audits']}")
    prepare_launch(output, output / "launch.json", tokenizer=tok, tokenizer_path=tokenizer)
    # Replay is restricted to train IDs, direct targets and original tokenizer.
    replay = []
    for row in selected["train"]:
        if row["mode"] != "off":
            continue
        answer = reference_text(row)
        if not answer:
            continue
        ids = tok.encode(answer, add_special_tokens=False).ids + [1]
        if len(ids) > 1024:
            continue
        replay.append({"id": row["id"], "pool": row["pool"], "lang": row["lang"],
                       "prompt": row["prompt"], "completion": ids, "verified": "source_reference"})
    replay.sort(key=lambda r: digest(r["id"]))
    with (output / "replay.jsonl").open("w") as handle:
        for row in replay:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {"rows": {s: dict(Counter(r["pool"] for r in v)) for s, v in selected.items()},
              "replay_rows": len(replay), "policy": "aligned_grounded_instructions_no_freeform_proxy"}
    (output / "build-report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def extract_math_replay(sft_root, candidate, tokenizer, output, limit=1500):
    """Recover original short worked solutions, accepting only matching verified final answers.

    Source reasoning is teacher supervision, not a proof that each intermediate
    claim is true. Never use held-out IDs or fabricate a trace from a final gold.
    """
    import numpy as np
    from tokenizers import Tokenizer
    from spark_cpt.rl_rewards import math_reward, looped, language_gate
    from specialist_rl.overnight_rewards import arithmetic_contradictions
    from spark_cpt.rl_select import prompt_ids
    tok = Tokenizer.from_file(tokenizer)
    train = [json.loads(s) for s in (Path(candidate) / "train.jsonl").open()]
    held = {json.loads(s)["id"].removesuffix("/off") for s in (Path(candidate) / "heldout.jsonl").open()}
    wanted = {r["id"].removesuffix("/off"): r for r in train if r["pool"] == "math" and
              r["mode"] == "low" and 0 < r.get("teacher_tokens", 0) <= 1400 and
              r["id"].removesuffix("/off") not in held}
    found, seen = [], set()
    for cap in (4096, 8192, 16384, 32768):
        for metadata in sorted((Path(sft_root) / f"stage-{cap}" / "shards").glob("*.segments.jsonl")):
            payload = None
            for row_index, line in enumerate(metadata.open()):
                descriptor = json.loads(line)
                for segment in descriptor["segments"]:
                    doc = segment["document"]
                    key = doc["id"]
                    if key not in wanted or key in seen or not segment.get("document_end") or segment.get("document_offset"):
                        continue
                    if payload is None:
                        payload = np.memmap(str(metadata).replace('.segments.jsonl', '.uint16'), dtype='<u2', mode='r').reshape(-1,cap)
                    ids = payload[row_index, segment["start"]:segment["end"]].tolist()
                    text = tok.decode(ids, skip_special_tokens=False)
                    if '<|Bot|>' not in text:
                        continue
                    answer = text.rsplit('<|Bot|>', 1)[1].strip()
                    for end in ('<｜end▁of▁sentence｜>', '<｜end▁of▁text｜>'):
                        answer = answer.removesuffix(end).strip()
                    answer = answer.removeprefix('<think>').lstrip()
                    item = wanted[key]
                    if ('</think>' not in answer or looped(answer) or not language_gate(answer, item["lang"])
                            or arithmetic_contradictions(answer)):
                        continue
                    completion = tok.encode(answer, add_special_tokens=False).ids
                    if completion and completion[-1] != 1:
                        completion.append(1)
                    if not completion or len(completion) > 1600 or math_reward(answer, item["gold"]) < .999:
                        continue
                    if len(prompt_ids(item)) + len(completion) > 16384:
                        continue
                    found.append({"id": item["id"], "pool": "math", "lang": item["lang"],
                                  "prompt": item["prompt"], "completion": completion,
                                  "verified": "source_worked_solution_final_answer_math_verify"})
                    seen.add(key)
                if len(found) >= limit:
                    break
            del payload
            if len(found) >= limit:
                break
        if len(found) >= limit:
            break
    with Path(output).open('w') as handle:
        for row in found:
            handle.write(json.dumps(row, ensure_ascii=False)+'\n')
    return {"worked_math_replay": len(found), "languages": dict(Counter(r['lang'] for r in found))}


if __name__ == '__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--source',required=True);p.add_argument('--output',required=True)
    p.add_argument('--template',required=True);p.add_argument('--tokenizer',required=True)
    p.add_argument('--sft-root')
    a=p.parse_args()
    print(json.dumps(build(a.source,a.output,a.template,a.tokenizer)),flush=True)
    if a.sft_root:
        print(json.dumps(extract_math_replay(a.sft_root,a.output,a.tokenizer,
                                            str(Path(a.output)/'math-replay.jsonl'))),flush=True)
