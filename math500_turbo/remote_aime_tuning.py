"""Single-GPU, no-thinking, four-sample pass@1/pass@4 evaluation with vLLM 0.32."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sys
from typing import Any, Callable

import remote_eval


CHECKPOINT_NAME = "sft_v1_s32768_ce/ckpt-0000720"
EXPECTED_UPDATE = 720
SAMPLES = 4
WAVE_QUESTIONS = 128
LANGS = ("en", "hi", "bn", "ta", "te", "mr", "gu", "kn")
BOXED_ASK = "\nPut the final answer in \\boxed{}."
NUMBER_ASK = "\nGive the final answer as a number on the last line."
TEMPERATURE = float(os.environ.get("AIME_TEMPERATURE", "0"))
TOP_P = float(os.environ.get("AIME_TOP_P", "1"))
THINKING = os.environ.get("AIME_THINKING", "off")
CAP = int(os.environ.get("AIME_CAP", "8192"))
ARM = os.environ.get("AIME_ARM", "greedy")


@dataclass
class Problem:
    prompt: str
    scorer: Callable[[str], dict[str, Any]]
    metadata: dict[str, Any]


@dataclass
class Group:
    name: str
    cap: int
    problems: list[Problem]
    language: str | None = None

    @property
    def id(self) -> str:
        return self.name if self.language is None else f"{self.name}.{self.language}"


def render(tokenizer, messages, tools=None) -> str:
    extra = {"reasoning_effort": THINKING} if THINKING != "off" else {}
    prompt = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=THINKING != "off",
        **extra,
    )
    expected = "<think>" if THINKING != "off" else "</think>"
    if not prompt.endswith(expected):
        raise RuntimeError(f"chat template did not produce a prompt ending in {expected}")
    return prompt


def require_rows(rows, expected: int, label: str) -> list:
    rows = list(rows)
    if len(rows) != expected:
        raise RuntimeError(f"expected {expected} rows for {label}, got {len(rows)}")
    return rows


def prepare_model(args: argparse.Namespace):
    import shutil
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM

    results = args.work / "results" / args.suite
    results.mkdir(parents=True, exist_ok=True)
    model_dir = args.work / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    for name in remote_eval.HF_FILES:
        source = args.reference / name
        if source.exists():
            shutil.copy2(source, model_dir / name)
    if not (model_dir / "model.safetensors").exists():
        remote_eval.EXPECTED_UPDATE = EXPECTED_UPDATE
        remote_eval.convert_checkpoint(
            args.checkpoint, args.reference, model_dir, results / "conversion.json"
        )
    if args.checkpoint.exists():
        args.checkpoint.unlink()

    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"expected exactly one visible GPU, found {torch.cuda.device_count()}")
    gpu_name = torch.cuda.get_device_name(0)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    config_path = Path(__file__).resolve().with_name("engine_config.json")
    config = json.loads(config_path.read_text())
    engine_args = {key: value for key, value in config.items() if value is not None}
    engine_args.update(model=str(model_dir), dtype="bfloat16", trust_remote_code=True)
    print(json.dumps({"engine_args": {key: value for key, value in engine_args.items() if key != "model"}}), flush=True)
    llm = LLM(**engine_args)
    return tokenizer, llm, engine_args, gpu_name


def math_groups(tokenizer) -> list[Group]:
    from datasets import load_dataset
    from math_verify import ExprExtractionConfig, LatexExtractionConfig, parse, verify
    from spark_cpt.chat_eval import math_match

    rows = require_rows(load_dataset("HuggingFaceH4/MATH-500", split="test"), 500, "MATH-500")
    extraction = [LatexExtractionConfig(boxed_match_priority=0), ExprExtractionConfig()]
    problems = []
    for row in rows:
        gold = str(row["answer"])

        def score(text: str, gold=gold) -> dict[str, Any]:
            try:
                raw = bool(verify(
                    parse(gold),
                    parse(text, extraction_config=extraction),
                    timeout_seconds=5,
                ))
            except Exception:
                raw = False
            return {
                "raw_correct": raw,
                "legacy_raw_correct": bool(math_match(text, gold)),
                "gold": gold,
            }

        prompt = render(tokenizer, [{"role": "user", "content": str(row["problem"]).strip() + BOXED_ASK}])
        problems.append(Problem(prompt, score, {
            "problem": row["problem"],
            "subject": row.get("subject"),
            "level": row.get("level"),
        }))
    return [Group("math", 8192, problems)]


def mmlu_groups(tokenizer, suite: str) -> list[Group]:
    from spark_cpt import indic_letter_eval

    script = Path(os.environ.get("INDIC_SCRIPTS", "/root/w/indic_scripts")) / "eval_indic_mcq.py"
    if not script.exists():
        raise FileNotFoundError(f"Indic MCQ scorer not found: {script}; set INDIC_SCRIPTS")
    module = indic_letter_eval.load_scorer(str(script))
    task_name = {"mmlu_pro": "mmlu_pro_indic", "mmlu_indic": "mmlu_indic"}[suite]
    spec = module.TASKS[task_name]
    data = spec["loader"]()
    groups = []
    for language in LANGS:
        if language not in data:
            raise RuntimeError(f"{task_name} has no data for language {language}")
        rows = indic_letter_eval.think_rows(module, spec, data, language)
        rows = require_rows(rows, 1000, f"{task_name}/{language}")
        problems = []
        for row in rows:
            gold = module.LETTERS[row["ans"]]

            def score(text: str, row=row, gold=gold) -> dict[str, Any]:
                pred = indic_letter_eval.pred_letter(text, len(row["opts"]))
                return {"raw_correct": pred == gold, "pred": pred, "gold": gold}

            content = module.fmt_item(row["q"], row["opts"]) + indic_letter_eval.ASK
            prompt = render(tokenizer, [{"role": "user", "content": content}])
            problems.append(Problem(prompt, score, {"question": row["q"], "options": list(row["opts"])}))
        groups.append(Group(suite, 8192, problems, language))
    return groups


def gsm_groups(tokenizer) -> list[Group]:
    from datasets import load_dataset
    from spark_cpt.chat_eval import gold_number, last_number

    groups = []
    for language in ("en", "hi", "ta", "bn"):
        if language == "en":
            rows = load_dataset("openai/gsm8k", "main", split="test")
        else:
            rows = load_dataset("sarvamai/gsm8k-indic", language, split="test")
        rows = require_rows(rows, 1319, f"GSM8K/{language}")
        problems = []
        for row in rows:
            gold = gold_number(row["answer"])

            def score(text: str, gold=gold) -> dict[str, Any]:
                pred = last_number(text)
                raw = pred is not None and abs(pred - gold) < 1e-6
                return {"raw_correct": raw, "pred": pred, "gold": gold}

            prompt = render(tokenizer, [{"role": "user", "content": row["question"] + NUMBER_ASK}])
            problems.append(Problem(prompt, score, {"question": row["question"]}))
        groups.append(Group("gsm", 8192, problems, language))
    return groups


def reasoning_groups(tokenizer) -> list[Group]:
    from datasets import load_dataset
    from spark_cpt import chat_eval

    groups = []

    gpqa = require_rows(load_dataset("hendrydong/gpqa_diamond_mc", split="test"), 198, "GPQA-Diamond")
    problems = []
    for row in gpqa:
        boxed = chat_eval.BOXED_CHOICE.findall(str(row.get("solution") or ""))
        if not boxed:
            raise RuntimeError("GPQA row has no boxed gold choice")
        gold = boxed[-1]

        def score(text: str, gold=gold) -> dict[str, Any]:
            pred = chat_eval.extract_choice(text)
            return {"raw_correct": pred == gold, "pred": pred, "gold": gold}

        ask = "\nGive the letter of the correct choice, and put that letter in \\boxed{}."
        prompt = render(tokenizer, [{"role": "user", "content": str(row["problem"]).strip() + ask}])
        problems.append(Problem(prompt, score, {"question": row["problem"]}))
    groups.append(Group("gpqa", 8192, problems))

    aime = require_rows(load_dataset("math-ai/aime26", split="test"), 30, "AIME-2026")
    problems = []
    for row in aime:
        question = str(row.get("problem") or row.get("question")).strip()
        gold = int(str(row["answer"]).strip())

        def score(text: str, gold=gold) -> dict[str, Any]:
            pred = chat_eval.contest_integer(text)
            return {"raw_correct": pred == gold, "pred": pred, "gold": gold}

        prompt = render(tokenizer, [{"role": "user", "content": question + BOXED_ASK}])
        problems.append(Problem(prompt, score, {"question": question}))
    groups.append(Group("aime", CAP, problems))

    ifeval = require_rows(load_dataset("google/IFEval", split="train"), 541, "IFEval")
    process_results = chat_eval.ifeval_scorer()
    problems = []
    for row in ifeval:
        def score(text: str, row=row) -> dict[str, Any]:
            result = process_results(row, [text.strip()])
            strict = bool(result["prompt_level_strict_acc"])
            loose = bool(result["prompt_level_loose_acc"])
            return {"raw_correct": strict, "loose_raw_correct": loose}

        prompt = render(tokenizer, [{"role": "user", "content": row["prompt"]}])
        problems.append(Problem(prompt, score, {"key": row["key"], "question": row["prompt"]}))
    groups.append(Group("ifeval", 8192, problems))

    from huggingface_hub import hf_hub_download

    repo = "gorilla-llm/Berkeley-Function-Calling-Leaderboard"

    def bfcl_load(name: str) -> list[dict[str, Any]]:
        path = hf_hub_download(repo, name, repo_type="dataset")
        with open(path, encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]

    bfcl = bfcl_load("BFCL_v3_simple.json")
    if len(bfcl) < 200:
        raise RuntimeError(f"expected at least 200 BFCL-Simple rows, got {len(bfcl)}")
    bfcl = bfcl[:200]
    answers = {row["id"]: row for row in bfcl_load("possible_answer/BFCL_v3_simple.json")}
    problems = []
    for row in bfcl:
        if row["id"] not in answers:
            raise RuntimeError(f"BFCL answer missing for {row['id']}")
        tools = [
            {"type": "function", "function": dict(function, parameters=chat_eval.schema(function["parameters"]))}
            for function in row["function"]
        ]
        truth = answers[row["id"]]["ground_truth"][0]

        def score(text: str, row=row, truth=truth) -> dict[str, Any]:
            raw, why = chat_eval.bfcl_correct(text, truth, row["function"])
            return {"raw_correct": raw, "why": why}

        prompt = render(tokenizer, row["question"][0], tools=tools)
        problems.append(Problem(prompt, score, {"id": row["id"]}))
    groups.append(Group("bfcl", 8192, problems))

    root = os.environ.get("IFBENCH_ROOT", "/root/w/IFBench")
    if root not in sys.path:
        sys.path.insert(0, root)
    try:
        from evaluation_lib import InputExample, test_instruction_following_loose, test_instruction_following_strict
    except ImportError as error:
        raise ImportError(f"IFBench evaluation_lib is unavailable under {root}") from error
    ifbench = require_rows(load_dataset("allenai/IFBench_test", split="train"), 300, "IFBench")
    problems = []
    for row in ifbench:
        kwargs = [{key: value for key, value in dict(raw).items() if value is not None} for raw in row["kwargs"]]

        def score(text: str, row=row, kwargs=kwargs) -> dict[str, Any]:
            example = InputExample(
                key=0,
                instruction_id_list=list(row["instruction_id_list"]),
                prompt=row["prompt"],
                kwargs=kwargs,
            )
            mapping = {row["prompt"]: text.strip()}
            strict = test_instruction_following_strict(example, mapping)
            loose = test_instruction_following_loose(example, mapping)
            return {
                "raw_correct": bool(strict.follow_all_instructions),
                "loose_raw_correct": bool(loose.follow_all_instructions),
            }

        prompt = render(tokenizer, [{"role": "user", "content": row["prompt"]}])
        problems.append(Problem(prompt, score, {"key": str(row["key"]), "question": row["prompt"]}))
    groups.append(Group("ifbench", 8192, problems))
    return groups


def build_groups(tokenizer, suite: str) -> list[Group]:
    if suite == "math":
        return math_groups(tokenizer)
    if suite in ("mmlu_pro", "mmlu_indic"):
        return mmlu_groups(tokenizer, suite)
    if suite == "gsm":
        return gsm_groups(tokenizer)
    if suite == "reasoning":
        return reasoning_groups(tokenizer)
    raise ValueError(f"unknown suite: {suite}")


def valid_record(record: Any) -> bool:
    if not isinstance(record, dict) or not isinstance(record.get("index"), int):
        return False
    generations = record.get("generations")
    if not isinstance(generations, list) or len(generations) != SAMPLES:
        return False
    required = {"text", "finish_reason", "finished", "raw_correct", "correct", "looped"}
    return all(
        isinstance(sample, dict)
        and sample.get("sample") == index
        and required.issubset(sample)
        for index, sample in enumerate(generations)
    )


def load_prior(path: Path) -> dict[int, dict[str, Any]]:
    prior = {}
    if not path.exists():
        return prior
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise RuntimeError(f"corrupt resume JSONL at {path}:{line_number}") from error
            if valid_record(record):
                prior[record["index"]] = record
    return prior


def append_record(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def ratio(values) -> float:
    values = list(values)
    return round(sum(bool(value) for value in values) / len(values), 6) if values else 0.0


def pass_rates(records: list[dict[str, Any]], raw_key: str, correct_key: str) -> dict[str, float]:
    generations = [sample for record in records for sample in record["generations"]]
    return {
        "pass_at_1": ratio(sample[correct_key] for sample in generations),
        "pass_at_4": ratio(any(sample[correct_key] for sample in record["generations"]) for record in records),
        "raw_pass_at_1": ratio(sample[raw_key] for sample in generations),
        "raw_pass_at_4": ratio(any(sample[raw_key] for sample in record["generations"]) for record in records),
    }


def summarize(group: Group, prior: dict[int, dict[str, Any]]) -> dict[str, Any]:
    records = [prior[index] for index in range(len(group.problems)) if index in prior]
    generations = [sample for record in records for sample in record["generations"]]
    summary = {
        "task": group.name,
        "language": group.language,
        "n": len(records),
        "questions": len(records),
        "expected_questions": len(group.problems),
        "samples": SAMPLES,
        "sequences": len(generations),
        "cap": group.cap,
        **pass_rates(records, "raw_correct", "correct"),
        "unfinished": ratio(not sample["finished"] for sample in generations),
        "looped": ratio(sample["looped"] for sample in generations),
        "complete": len(records) == len(group.problems),
    }
    if any("loose_raw_correct" in sample for sample in generations):
        summary["loose"] = pass_rates(records, "loose_raw_correct", "loose_correct")
    if any("legacy_raw_correct" in sample for sample in generations):
        summary["legacy"] = pass_rates(records, "legacy_raw_correct", "legacy_correct")
    return summary


def sample_seed(group: Group, question: int, sample: int) -> int:
    digest = hashlib.blake2b(f"{group.id}\0{question}".encode(), digest_size=4).digest()
    return (int.from_bytes(digest, "big") & 0x1FFFFFFC) + sample


def evaluate_group(tokenizer, llm, group: Group, results: Path, context: int) -> dict[str, Any]:
    from spark_cpt.rl_rewards import looped
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    jsonl_path = results / f"{group.id}.jsonl"
    summary_path = results / f"{group.id}.json"
    prior = load_prior(jsonl_path)
    prior = {index: record for index, record in prior.items() if 0 <= index < len(group.problems)}
    pending = [index for index in range(len(group.problems)) if index not in prior]
    for start in range(0, len(pending), WAVE_QUESTIONS):
        wave = pending[start:start + WAVE_QUESTIONS]
        requests = []
        sampling = []
        rooms = {}
        for index in wave:
            problem = group.problems[index]
            ids = tokenizer(problem.prompt, add_special_tokens=False)["input_ids"]
            room = min(group.cap, context - len(ids) - 1)
            if room < 1:
                raise RuntimeError(
                    f"{group.id} question {index}: {len(ids)} prompt tokens leave no generation room in {context}"
                )
            rooms[index] = room
            for sample in range(SAMPLES):
                requests.append(TokensPrompt(prompt_token_ids=ids))
                sampling.append(SamplingParams(
                    temperature=TEMPERATURE,
                    top_p=TOP_P,
                    top_k=0,
                    max_tokens=room,
                    seed=sample_seed(group, index, sample),
                ))
        outputs = llm.generate(requests, sampling, use_tqdm=True)
        if len(outputs) != len(requests):
            raise RuntimeError(f"{group.id}: vLLM returned {len(outputs)} outputs for {len(requests)} requests")
        cursor = 0
        for index in wave:
            problem = group.problems[index]
            generations = []
            for sample_index in range(SAMPLES):
                pieces = outputs[cursor].outputs
                cursor += 1
                if len(pieces) != 1:
                    raise RuntimeError(f"{group.id} question {index}: expected one completion, got {len(pieces)}")
                piece = pieces[0]
                text = piece.text
                finished = piece.finish_reason == "stop"
                try:
                    scored = dict(problem.scorer(text))
                except Exception as error:
                    raise RuntimeError(f"scoring failed for {group.id} question {index} sample {sample_index}") from error
                raw = bool(scored.pop("raw_correct"))
                generation = {
                    "sample": sample_index,
                    "seed": sample_seed(group, index, sample_index),
                    "text": text,
                    "finish_reason": piece.finish_reason,
                    "finished": finished,
                    "raw_correct": raw,
                    "correct": raw and finished,
                    "looped": bool(looped(text)),
                    "generated_tokens": len(piece.token_ids),
                    "max_tokens": rooms[index],
                    **scored,
                }
                for secondary in ("loose", "legacy"):
                    raw_key = f"{secondary}_raw_correct"
                    if raw_key in generation:
                        generation[raw_key] = bool(generation[raw_key])
                        generation[f"{secondary}_correct"] = generation[raw_key] and finished
                generations.append(generation)
            record = {
                "task": group.name,
                "language": group.language,
                "index": index,
                "metadata": problem.metadata,
                "generations": generations,
            }
            append_record(jsonl_path, record)
            prior[index] = record
        summary = summarize(group, prior)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
        print(json.dumps({"wave": group.id, **summary}), flush=True)
    summary = summarize(group, prior)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    if not summary["complete"]:
        raise RuntimeError(f"{group.id}: only {summary['questions']}/{summary['expected_questions']} questions complete")
    print(json.dumps({"task_complete": group.id, **summary}), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("math", "mmlu_pro", "mmlu_indic", "gsm", "reasoning"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    args = parser.parse_args()

    tokenizer, llm, engine_args, gpu_name = prepare_model(args)
    results = args.work / "results" / ARM
    groups = [group for group in build_groups(tokenizer, "reasoning") if group.name == "aime"]
    summaries = {}
    for group in groups:
        summaries[group.id] = evaluate_group(
            tokenizer, llm, group, results, int(engine_args["max_model_len"])
        )
    if set(summaries) != {group.id for group in groups} or not all(item["complete"] for item in summaries.values()):
        raise RuntimeError("refusing to write done.json before every assigned task is complete")

    done = {
        "suite": ARM,
        "checkpoint_name": CHECKPOINT_NAME,
        "checkpoint": os.environ.get("CHECKPOINT_S3"),
        "checkpoint_etag": os.environ.get("CHECKPOINT_ETAG"),
        "update": EXPECTED_UPDATE,
        "thinking": THINKING,
        "decoding": {"samples": SAMPLES, "temperature": TEMPERATURE, "top_p": TOP_P, "top_k": "off", "seeds": "per_sample"},
        "dtype": "bfloat16",
        "engine": "vllm",
        "engine_args": {key: value for key, value in engine_args.items() if key != "model"},
        "gpu": gpu_name,
        "tasks": summaries,
        "status": "complete",
    }
    done_path = results / "done.json"
    done_path.write_text(json.dumps(done, ensure_ascii=False, indent=2))
    remote_eval.upload(done_path, "DONE_PUT_URL")
    print(json.dumps({"ALL_DONE": done}), flush=True)


if __name__ == "__main__":
    main()
