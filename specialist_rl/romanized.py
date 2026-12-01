"""Attach explicit romanized-user metadata without changing prompt text."""
from __future__ import annotations

import argparse
from pathlib import Path
import re

from specialist_rl.common import read_jsonl
from specialist_rl.rebuild import decode_prompt, write_candidate

ROLE = re.compile(r"<\|(System|User|Tool|Developer|Bot)\|>")
SPECIAL = re.compile(r"<｜[^｜]*｜>")


def user_turns(decoded):
    marks = list(ROLE.finditer(decoded))
    parts = []
    for index, mark in enumerate(marks):
        if mark.group(1) != "User":
            continue
        end = marks[index + 1].start() if index + 1 < len(marks) else len(decoded)
        parts.append(SPECIAL.sub("", decoded[mark.end():end]).strip())
    return "\n".join(parts)


def annotate_row(row, decoded, checker=None):
    target = row.get("target") or row.get("lang")
    if target == "en":
        return row
    if checker is None:
        from spark_cpt.rl_rewards import looks_romanized
        checker = looks_romanized
    if checker(user_turns(decoded), target):
        row = dict(row, romanized_user=True)
    return row


def annotate_files(input_dir, output_dir, tokenizer_path, provenance=None):
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    outputs = {}
    for split in ("train", "heldout"):
        rows = (annotate_row(row, decode_prompt(tokenizer, row)) for row in read_jsonl([Path(input_dir) / f"{split}.jsonl"]))
        outputs[split] = list(rows)
    return write_candidate(output_dir, outputs["train"], outputs["heldout"], tokenizer=tokenizer,
                           provenance=provenance or {"romanized_annotation": True, "input": str(input_dir)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    manifest = annotate_files(args.input, args.output, args.tokenizer)
    print({"structural_ready": manifest["structural_ready"], "launch_ready": False})


if __name__ == "__main__":
    main()
