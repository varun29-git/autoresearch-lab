"""End-to-end candidate rebuilding with explicit evidence and launch gates."""
from __future__ import annotations

import base64
from collections import Counter
import json
import os
from pathlib import Path
import re
import shutil

from specialist_rl.agent_data import action_quotas, repair_customer_row, repair_tool_row
from specialist_rl.common import action_category, clean_row, file_hash, read_jsonl, row_hash, write_jsonl_atomic
from specialist_rl.language_data import (
    if_problem,
    merge_native_if_rows,
    repair_knowledge,
    repair_translation,
)
from specialist_rl.stem import add_off_variants, extract_user_text, repair_stem_rows
from specialist_rl.validate import audit_rows

ERROR = re.compile(r"error|fail|invalid|mismatch|incorrect|not[_ ]verified|\"success\"\s*:\s*false", re.I)
DEFAULT_CUSTOMER_QUOTAS = {"escalation": 0.25, "lookup": 0.25, "authentication": 0.15, "mutation_or_other": 0.35}


def decode_prompt(tokenizer, row):
    ids = list(memoryview(base64.b64decode(row["prompt"])).cast("H"))
    return tokenizer.decode(ids, skip_special_tokens=False)


def load_mapping(path):
    if not path:
        return {}
    path = Path(path)
    if path.suffix == ".jsonl":
        result = {}
        for row in read_jsonl([path]):
            item_id = row["id"]
            if "answer" in row:
                value = row["answer"]
            elif "answers" in row or "passage" in row or "context" in row:
                value = {k: v for k, v in row.items() if k in ("answers", "passage", "context")}
            elif "passes" in row:
                value = row
            else:
                value = row.get("value")
            result[item_id] = value
        return result
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError(f"mapping must be a JSON object: {path}")
    return data


def previous_tool_call(decoded_prompt):
    from spark_cpt.rl_extract import calls_of
    calls = calls_of(decoded_prompt)
    if not calls:
        return None
    latest = decoded_prompt.rsplit("<|Tool|>", 1)[-1]
    if not ERROR.search(latest):
        return None
    return {"call": calls[-1], "error": latest[-2000:]}


def passage_from_user(user):
    return user.split("\n\nQuestion:", 1)[0] if isinstance(user, str) else None


def repair_candidates(rows, *, split, teacher_answers=None, aligned_answers=None, render_off=None,
                      decode=None, native_if=(), banned_gram_predicate=None, customer_quotas=False,
                      instruction_validator=None):
    if split not in ("train", "heldout"):
        raise ValueError("split must be train or heldout")
    teacher_answers = teacher_answers or {}
    aligned_answers = aligned_answers or {}
    counts = Counter()
    native = merge_native_if_rows(native_if, banned_gram_predicate) if native_if else {"train": [], "heldout": []}
    source_rows = list(rows) + native[split]
    if native_if and banned_gram_predicate is None:
        raise ValueError("native IF merge requires full decontamination evidence")

    def base_rows():
        for original in source_rows:
            row = clean_row(original)
            row["split"] = split
            counts["seen"] += 1
            decoded = decode(row) if decode and row.get("prompt") else row.get("text")
            user = row.get("user")
            pool = row.get("pool")
            problem = None
            try:
                if pool in ("math", "science"):
                    events = repair_stem_rows([row], teacher_answers, decoded_prompts={row["id"]: decoded})
                    repaired, problem = next(events)
                elif pool == "translation":
                    source = extract_user_text(decoded)
                    repaired = repair_translation(row, source, render_off)
                elif pool == "instructions":
                    problem = if_problem(row, instruction_validator)
                    repaired = None if problem else row
                elif pool == "knowledge":
                    passage = passage_from_user(user or extract_user_text(decoded))
                    repaired = repair_knowledge(row, aligned_answers, passage)
                    problem = "knowledge_alignment" if repaired is None else None
                elif pool in ("tools", "customer"):
                    previous = previous_tool_call(decoded) if decoded else None
                    repair = repair_tool_row if pool == "tools" else repair_customer_row
                    repaired, problem = repair(row, previous, numeric_string_policy="json_number")
                elif pool == "code":
                    repaired = row if row.get("gold") else None
                    problem = "missing_code_gold" if repaired is None else None
                else:
                    repaired, problem = None, f"unsupported_pool:{pool}"
            except (TypeError, ValueError) as error:
                repaired, problem = None, f"repair_error:{type(error).__name__}:{error}"
            if problem or repaired is None:
                reason = problem or "repair_failed"
                counts[f"dropped:{reason}"] += 1
                continue
            repaired["split"] = split
            counts[f"kept:{pool}"] += 1
            yield repaired

    curated = list(base_rows())
    if customer_quotas and split == "train":
        customer = [row for row in curated if row["pool"] == "customer"]
        available = Counter(action_category(row["gold"][0]["name"]) for row in customer)
        target_total = min(len(customer), min(int(available[category] / fraction)
                                             for category, fraction in DEFAULT_CUSTOMER_QUOTAS.items()))
        selected = action_quotas(customer, DEFAULT_CUSTOMER_QUOTAS, "specialist-rl-v1",
                                 target_total=target_total, numeric_string_policy="json_number")
        ids = {row["id"] for row in selected}
        curated = [row for row in curated if row["pool"] != "customer" or row["id"] in ids]

    def with_off():
        for row in curated:
            if row["pool"] not in ("math", "science"):
                yield row
                continue
            decoded = decode(row) if decode else row.get("text")
            for variant in add_off_variants([row], render_off, decoded_prompts={row["id"]: decoded}):
                variant["split"] = split
                counts["off_variants"] += int(variant["id"] != row["id"])
                yield variant

    return with_off(), counts


def load_banned(bench_indic, bench_text):
    from spark_cpt.rl_curate import bench_text_grams
    from spark_cpt.rl_select import benchmark_grams
    banned, used = benchmark_grams(bench_indic) if bench_indic else (set(), [])
    if bench_text:
        more, names = bench_text_grams(bench_text)
        banned |= more
        used += names
    if len(banned) < 10000:
        raise ValueError("complete benchmark evidence is required; fewer than 10,000 grams")
    fetched = Path(bench_text or "") / "fetched.json"
    if fetched.exists():
        report = json.loads(fetched.read_text())
        failed = {name: row for name, row in report.items() if "error" in row or not row.get("rows")}
        if failed:
            raise ValueError(f"benchmark evidence failed or empty: {sorted(failed)}")
    return banned, used


def project_curate(train, heldout, *, tokenizer_path, bench_indic, bench_text, output, banned_used=None):
    from spark_cpt.rl_curate import curate_items
    from spark_cpt.rl_select import prompt_ids
    from tokenizers import Tokenizer
    banned, used = banned_used if banned_used is not None else load_banned(bench_indic, bench_text)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    decode = lambda item: tokenizer.decode(prompt_ids(item), skip_special_tokens=False)
    return curate_items((("heldout", heldout), ("train", train)), decode, banned, output)


def validated_passrate(value, label):
    try:
        passes, samples = value
    except (TypeError, ValueError) as error:
        raise ValueError(f"invalid pass-rate record: {label}") from error
    if any(isinstance(number, bool) or not isinstance(number, int) for number in (passes, samples)):
        raise ValueError(f"pass-rate counts must be integers: {label}")
    if samples < 1 or not 0 <= passes <= samples:
        raise ValueError(f"invalid pass-rate counts: {label}={passes}/{samples}")
    return passes, samples


def require_passrate_coverage(rows, pass_rates, teacher_pass_rates=None):
    ids = {row["id"].removesuffix("/off") for row in rows}
    missing = sorted(ids - set(pass_rates))
    if missing:
        raise ValueError(f"missing policy pass rates for {len(missing)} rows; first={missing[:5]}")
    for item_id in sorted(ids):
        passes, samples = validated_passrate(pass_rates[item_id], item_id)
        if passes == 0:
            if item_id not in (teacher_pass_rates or {}):
                raise ValueError(f"zero-pass row lacks teacher reachability evidence: {item_id}")
            validated_passrate(teacher_pass_rates[item_id], f"teacher:{item_id}")


def finalize_rows(rows, pass_rates, teacher_pass_rates=None):
    require_passrate_coverage(rows, pass_rates, teacher_pass_rates)
    for row in rows:
        source_id = row["id"].removesuffix("/off")
        passes, samples = pass_rates[source_id]
        if passes >= samples:
            continue
        teacher = (teacher_pass_rates or {}).get(source_id, (0, 1))
        if passes == 0 and teacher[0] == 0:
            continue
        yield row


def write_candidate(output, train, heldout, *, tokenizer=None, provenance=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    artifacts = {
        "train": write_jsonl_atomic(output / "train.jsonl", train),
        "heldout": write_jsonl_atomic(output / "heldout.jsonl", heldout),
    }

    def audited(rows):
        for row in rows:
            if tokenizer is not None and row["pool"] in ("math", "science"):
                row = dict(row, text=decode_prompt(tokenizer, row))
            yield row

    reports = {}
    for split in ("train", "heldout"):
        rows = list(read_jsonl([artifacts[split]["path"]]))
        reports[split] = audit_rows(audited(rows), require_passrates=False)
    structural_ready = all(report["structural_ready"] and report["rows"] > 0 for report in reports.values())
    manifest = {
        "schema": "specialist_rl_candidate_v1",
        "provenance": provenance or {},
        "provenance_hashes": {value: file_hash(value) for value in (provenance or {}).values()
                              if isinstance(value, str) and Path(value).is_file()},
        "artifacts": artifacts,
        "row_hashes": {split: [row_hash(row) for row in read_jsonl([info["path"]])] for split, info in artifacts.items()},
        "structural_ready": structural_ready,
        "training_data_ready": False,
        "release_ready": False,
        "launch_ready": False,
        "launch_requirements": ["prepare an online-filtered launch manifest or supply complete offline pass-rate evidence"],
        "release_requirements": ["absolute external accuracy/EOS/loop release gates"],
        "audits": reports,
    }
    tmp = output / "manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    os.replace(tmp, output / "manifest.json")
    return manifest


def main(argv=None):
    import argparse
    from specialist_rl.routes import teacher_routes
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    audit = sub.add_parser("audit")
    audit.add_argument("--input", required=True)
    audit.add_argument("--tokenizer", required=True)
    audit.add_argument("--output", required=True)
    repair = sub.add_parser("repair")
    repair.add_argument("--input", required=True)
    repair.add_argument("--native-if")
    repair.add_argument("--teacher-answers", required=True)
    repair.add_argument("--aligned-answers", required=True)
    repair.add_argument("--template", required=True)
    repair.add_argument("--tokenizer", required=True)
    repair.add_argument("--bench-indic", required=True)
    repair.add_argument("--bench-text", required=True)
    repair.add_argument("--output", required=True)
    repair.add_argument("--customer-quotas", action="store_true")
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--input", required=True)
    prepare.add_argument("--tokenizer", required=True)
    prepare.add_argument("--output", required=True)
    finalize = sub.add_parser("finalize")
    finalize.add_argument("--input", required=True)
    finalize.add_argument("--tokenizer", required=True)
    finalize.add_argument("--passrates", required=True)
    finalize.add_argument("--teacher-passrates")
    finalize.add_argument("--output", required=True)
    sub.add_parser("routes")
    args = parser.parse_args(argv)
    if args.command == "routes":
        print(json.dumps(teacher_routes(), indent=2))
        return
    from tokenizers import Tokenizer
    from spark_cpt.rl_if import render_ids
    from spark_cpt.sft_render import Renderer
    tokenizer = Tokenizer.from_file(args.tokenizer)
    if args.command == "prepare":
        from specialist_rl.readiness import prepare_launch
        manifest = prepare_launch(args.input, args.output, tokenizer=tokenizer, tokenizer_path=args.tokenizer)
        print(json.dumps({"structural_ready": manifest["structural_ready"],
                          "training_data_ready": manifest["training_data_ready"],
                          "release_ready": manifest["release_ready"]}, indent=2))
        return
    if args.command == "audit":
        reports = {}
        for split in ("train", "heldout"):
            rows = []
            for row in read_jsonl([Path(args.input) / f"{split}.jsonl"]):
                row["split"] = split
                if row["pool"] in ("math", "science"):
                    row["text"] = decode_prompt(tokenizer, row)
                rows.append(row)
            reports[split] = audit_rows(rows, require_passrates=False)
        Path(args.output).write_text(json.dumps(reports, indent=2, ensure_ascii=False))
        print(json.dumps({split: {"rows": r["rows"], "structural_ready": r["structural_ready"], "errors": r["errors"]}
                          for split, r in reports.items()}, indent=2))
        return
    if args.command == "finalize":
        def tuples(mapping):
            return {key: (value["passes"], value["samples"]) if isinstance(value, dict) else value
                    for key, value in mapping.items()}
        rates = tuples(load_mapping(args.passrates))
        teacher_rates = tuples(load_mapping(args.teacher_passrates))
        outputs = {}
        for split in ("train", "heldout"):
            rows = list(read_jsonl([Path(args.input) / f"{split}.jsonl"]))
            if split == "heldout":
                outputs[split] = rows
            else:
                outputs[split] = list(finalize_rows(rows, rates, teacher_rates))
        if not outputs["train"] or not outputs["heldout"]:
            raise ValueError("offline finalization produced an empty train or held-out split")
        manifest = write_candidate(args.output, outputs["train"], outputs["heldout"], tokenizer=tokenizer,
                                   provenance={"input": args.input, "passrates": args.passrates,
                                               "teacher_passrates": args.teacher_passrates})
        manifest["selection_policy"] = "offline_passrate_filtered"
        manifest["training_data_ready"] = manifest["structural_ready"]
        manifest["launch_ready"] = manifest["training_data_ready"]
        manifest["release_ready"] = False
        tmp = Path(args.output) / "manifest.json.tmp"
        tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
        os.replace(tmp, Path(args.output) / "manifest.json")
        print(json.dumps({"structural_ready": manifest["structural_ready"],
                          "training_data_ready": manifest["training_data_ready"],
                          "launch_ready": manifest["launch_ready"],
                          "release_ready": manifest["release_ready"]}, indent=2))
        return
    renderer = Renderer(args.template, args.tokenizer, 4096)
    render_off = lambda user: render_ids(renderer, user, "off")
    decode = lambda row: decode_prompt(tokenizer, row)

    def instruction_validator(instruction_id, kwargs):
        from spark_cpt.rl_if import registry
        table = registry()
        if instruction_id not in table:
            return False
        checker = table[instruction_id](instruction_id)
        checker.build_description(**(kwargs or {}))
        return True

    native = []
    if args.native_if:
        for split in ("train", "heldout"):
            for row in read_jsonl([Path(args.native_if) / f"{split}.jsonl"]):
                row["split"] = split
                native.append(row)
    banned, used = load_banned(args.bench_indic, args.bench_text)
    if os.environ.get("SPECIALIST_RL_FREE_COPIES") == "1":
        allowed = (Path.cwd() / "specialist_rl" / "inputs").resolve()
        for value in (args.bench_indic, args.bench_text, args.native_if, "specialist_rl/.deps"):
            if not value:
                continue
            path = Path(value).resolve()
            if not path.is_relative_to(allowed) and path != (Path.cwd() / "specialist_rl" / ".deps").resolve():
                raise ValueError(f"refusing to clean path outside specialist_rl/inputs: {path}")
            shutil.rmtree(path)
    from spark_cpt.rl_extract import grams
    contaminated = lambda row: any(hash(g) in banned for g in grams(row.get("question") or row.get("user") or ""))
    teachers = load_mapping(args.teacher_answers)
    aligned = load_mapping(args.aligned_answers)
    temp = Path(str(args.output) + ".tmp")
    temp.mkdir(parents=True, exist_ok=True)
    repaired = {}
    for split in ("train", "heldout"):
        rows, counts = repair_candidates(
            read_jsonl([Path(args.input) / f"{split}.jsonl"]), split=split,
            teacher_answers=teachers, aligned_answers=aligned, render_off=render_off,
            decode=decode, native_if=native, banned_gram_predicate=contaminated,
            customer_quotas=args.customer_quotas, instruction_validator=instruction_validator,
        )
        repaired[split] = list(rows)
        print(json.dumps({"split": split, "repair_counts": dict(counts)}, ensure_ascii=False), flush=True)
    curation = project_curate(repaired["train"], repaired["heldout"], tokenizer_path=args.tokenizer,
                              bench_indic=args.bench_indic, bench_text=args.bench_text, output=temp,
                              banned_used=(banned, used))
    curated = {}
    for split in ("train", "heldout"):
        def variants():
            for row in read_jsonl([temp / f"{split}.jsonl"]):
                row["split"] = split
                if row["pool"] in ("math", "science"):
                    decoded = decode(row)
                    yield from add_off_variants([row], render_off, decoded_prompts={row["id"]: decoded})
                else:
                    yield row
        curated[split] = list(variants())
    shutil.rmtree(temp)
    manifest = write_candidate(args.output, curated["train"], curated["heldout"], tokenizer=tokenizer,
                               provenance={"input": args.input, "native_if": args.native_if, "benchmarks": used,
                                           "curation": curation, "teacher_answers": args.teacher_answers,
                                           "aligned_answers": args.aligned_answers})
    print(json.dumps({"structural_ready": manifest["structural_ready"], "launch_ready": False}, indent=2))


if __name__ == "__main__":
    main()
