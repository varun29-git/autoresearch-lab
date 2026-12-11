"""Collect and summarize the repaired-OPD scoring artifacts.

Run from the repository root:

    python repaired_opd_score/summarize.py fetch
    python repaired_opd_score/summarize.py report

Read-only against S3: it only downloads the keys this campaign uploaded.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import tarfile

import boto3

BUCKET = "ci-sias-indic-pipeline"
PREFIX = "scratch/repaired-opd-antidoom-20261207"
TAGS = (
    "mmlu-a", "mmlu-b", "gsm-en", "gsm-indic-a", "gsm-indic-b", "math500-32k",
    "ifbench-diag", "ifbench-16k", "bfcl-extra", "bfcl-extra-baseline", "code-a", "reasoning-a", "reasoning-b", "math-sample", "baseline-core",
    "indic-nlu-a", "indic-nlu-b", "belebele-a", "belebele-b",
    "baseline-mmlu", "baseline-math",
)
HERE = Path(__file__).resolve().parent
FETCH = HERE / "fetched"
MODEL_NAME = "repaired_opd_antidoom_20261206"


def s3():
    return boto3.Session(profile_name="codex-deploy", region_name="us-east-1").client("s3")


def fetch() -> None:
    client = s3()
    FETCH.mkdir(exist_ok=True)
    for tag in TAGS:
        target = FETCH / tag
        target.mkdir(exist_ok=True)
        for name in ("results.tar.gz", "done.json", "runner.log"):
            key = f"{PREFIX}/{tag}/out/{name}"
            try:
                body = client.get_object(Bucket=BUCKET, Key=key)["Body"].read()
            except client.exceptions.NoSuchKey:
                print(f"{tag}: no {name} yet")
                continue
            (target / name).write_bytes(body)
            print(f"{tag}: {name} {len(body)} bytes")
        archive = target / "results.tar.gz"
        extracted = target / "results"
        if extracted.exists():
            shutil.rmtree(extracted)
        if archive.exists() and archive.stat().st_size:
            try:
                with tarfile.open(archive) as tar:
                    for member in tar.getmembers():
                        member_path = (target / member.name).resolve()
                        if target.resolve() not in member_path.parents:
                            raise tarfile.TarError(f"unsafe path: {member.name}")
                    tar.extractall(target)
            except (tarfile.TarError, TypeError) as error:
                print(f"{tag}: results.tar.gz not extractable yet ({error})")


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def mmlu_report() -> dict:
    rows = {}
    for tag in ("mmlu-a", "mmlu-b"):
        out = FETCH / tag / "results" / tag
        for task in ("mmlu_indic_think", "mmlu_pro_indic_think"):
            data = load(out / f"{task}.json") or {}
            for lang, value in data.items():
                if lang == "mean" or not isinstance(value, dict):
                    continue
                rows.setdefault(task, {})[lang] = value
    return rows


def gsm_report() -> dict:
    rows = {}
    for tag in ("gsm-en", "gsm-indic-a", "gsm-indic-b"):
        out = FETCH / tag / "results" / tag
        data = load(out / f"{MODEL_NAME}.json")
        if not data:
            # A shard may be out of scope (e.g. Malayalam) and stopped before
            # chat_eval wrote its final JSON. Derive the scored languages from
            # the per-item checkpoints that were uploaded every five minutes.
            items = []
            for path in out.glob("*.jsonl"):
                for line in path.read_text().splitlines():
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if item.get("set") in ("hi", "bn", "ta", "te", "mr", "gu", "kn"):
                        items.append(item)
            if not items:
                print(f"{tag}: no {MODEL_NAME}.json yet")
                continue
            summary = {
                "n": len(items),
                "accuracy": round(sum(i["correct"] for i in items) / len(items), 4),
                "closed": round(sum(i["closed"] for i in items) / len(items), 4),
                "unfinished": round(sum(not i["finished"] for i in items) / len(items), 4),
                "derived_from_checkpoints": True,
            }
            for lang in sorted({i["set"] for i in items}):
                part = [i for i in items if i["set"] == lang]
                summary[lang] = round(sum(i["correct"] for i in part) / len(part), 4)
            rows.setdefault("gsm8k_indic_think", {})[tag] = {
                "summary": summary, "items": items}
            continue
        for task, value in data.get("tasks", {}).items():
            rows.setdefault(task, {})[tag] = {
                "summary": value.get("summary"),
                "seconds": value.get("seconds"),
                "items": value.get("items", []),
            }
    return rows


def math_report() -> dict | None:
    out = FETCH / "math500-32k" / "results" / "a10g"
    return load(out / "final.json")


def capped(items: list[dict], cap: int) -> int:
    return sum(1 for item in items
               if item.get("generated_tokens", 0) >=
               cap - int(item.get("prompt_tokens", 0)) - 1)


def report() -> None:
    summary = {"mmlu": mmlu_report(), "gsm": gsm_report()}
    math = math_report()
    if math:
        items = math.get("items", [])
        summary["math500"] = {
            **math.get("summary", {}),
            "context": math.get("context"),
            "engine_args": math.get("engine_args"),
            "benchmark_tokens_per_second": math.get("benchmark", {}).get(
                "generated_tokens_per_second"),
            "capped_items": capped(items, int(math.get("context") or 32768)),
            "unfinished_items": sum(1 for item in items if not item.get("finished")),
        }
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("fetch", "report"))
    command = parser.parse_args().command
    if command == "fetch":
        fetch()
    else:
        report()


if __name__ == "__main__":
    main()
