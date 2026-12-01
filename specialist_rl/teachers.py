"""Reviewed Indic-only specialist recipes and reproducible command generation."""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

from specialist_rl.readiness import write_json_atomic

TEACHER_RECIPES = {
    "indic_stem_1p7b": {
        "initialization": "final_sft32k_1p7b_original_pt",
        "vocabulary_rows": 65536,
        "mix": {"math": 0.6, "science": 0.4},
        "modes": {"high": 0.5, "low": 0.3, "off": 0.2},
        "kl": 0.0,
        "hours": 12.0,
    },
    "indic_language_1p7b": {
        "initialization": "final_sft32k_1p7b_original_pt",
        "vocabulary_rows": 65536,
        "mix": {"instructions": 0.50, "knowledge": 0.35, "translation": 0.15},
        "modes": {"low": 0.4, "off": 0.6},
        "kl": 0.001,
        "hours": 12.0,
    },
    "indic_agent_4b": {
        "initialization": "full_vocabulary_4b_transplant_original_pt",
        "vocabulary_rows": 65536,
        "mix": {"customer": 0.6, "tools": 0.4},
        "modes": {"low": 0.4, "off": 0.6},
        "kl": 0.001,
        "hours": 12.0,
    },
}
COMMON = {
    "prompts_per_rank": 32,
    "group": 8,
    "temperature": 1.0,
    "lr": 0.000001,
    "clip_low": 0.2,
    "clip_high": 0.28,
    "tis_cap": 2.0,
    "minibatches": 2,
    "pack_length": 16384,
    "microbatch": 4,
    "eval_per_pool": 0,
    "eval_every": 50,
    "checkpoint_every": 50,
    "forced_close": 1,
    "precision": "fp8",
    "selection_policy": "online_zero_variance",
}


def teacher_recipe(name):
    if name not in TEACHER_RECIPES:
        raise ValueError(f"unknown Indic teacher: {name}")
    recipe = copy.deepcopy(TEACHER_RECIPES[name])
    for key in ("mix", "modes"):
        if not math.isclose(math.fsum(recipe[key].values()), 1.0, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"{name} {key} does not sum to one")
    recipe["name"] = name
    recipe["langs"] = "!en"
    recipe["common"] = copy.deepcopy(COMMON)
    return recipe


def mapping_argument(mapping):
    return ",".join(f"{key}={mapping[key]}" for key in sorted(mapping))


def teacher_arguments(name, *, init, weights, tokenizer, launch_manifest, run_output, data_root=None):
    from specialist_rl.readiness import artifact_paths

    recipe = teacher_recipe(name)
    launch = json.loads(Path(launch_manifest).read_text())
    artifacts = artifact_paths(launch, data_root)
    common = recipe["common"]
    arguments = [
        "--init", str(init), "--weights", str(weights), "--tokenizer", str(tokenizer),
        "--train", artifacts["train"], "--heldout", artifacts["heldout"],
        "--launch-manifest", str(launch_manifest), "--output", str(run_output),
        "--mix", mapping_argument(recipe["mix"]), "--langs", recipe["langs"],
        "--modes", mapping_argument(recipe["modes"]),
        "--hours", str(recipe["hours"]), "--kl", str(recipe["kl"]),
        "--prompts-per-rank", str(common["prompts_per_rank"]), "--group", str(common["group"]),
        "--temperature", str(common["temperature"]), "--lr", str(common["lr"]),
        "--clip-low", str(common["clip_low"]), "--clip-high", str(common["clip_high"]),
        "--tis-cap", str(common["tis_cap"]), "--minibatches", str(common["minibatches"]),
        "--pack-length", str(common["pack_length"]), "--microbatch", str(common["microbatch"]),
        "--eval-per-pool", str(common["eval_per_pool"]), "--eval-every", str(common["eval_every"]),
        "--checkpoint-every", str(common["checkpoint_every"]), "--forced-close", str(common["forced_close"]),
        "--precision", common["precision"],
    ]
    return arguments


def teacher_census(name, launch_manifest, data_root=None):
    from collections import Counter
    from specialist_rl.readiness import artifact_paths, load_launch

    recipe = teacher_recipe(name)
    launch = load_launch(launch_manifest)
    artifacts = artifact_paths(launch, data_root)
    result = {}
    for split in ("train", "heldout"):
        counts = Counter()
        longest = 0
        with open(artifacts[split]) as handle:
            for line in handle:
                item = json.loads(line)
                mode = item.get("mode", "off")
                if item["lang"] == "en" or item["pool"] not in recipe["mix"] or mode not in recipe["modes"]:
                    continue
                counts[f"{item['pool']}/{mode}"] += 1
                longest = max(longest, item["prompt_tokens"] + item["cap"] - 1)
        for pool in recipe["mix"]:
            if not any(key.startswith(pool + "/") for key in counts):
                raise ValueError(f"{name} has no {split} rows for {pool}")
        if split == "train" and longest > recipe["common"]["pack_length"]:
            raise ValueError(f"{name} sequence of {longest} tokens exceeds pack length")
        result[split] = {"buckets": dict(sorted(counts.items())), "rows": sum(counts.values()),
                         "max_sequence_tokens": longest}
    return result


def teacher_plan(launch_manifest, data_root=None):
    from specialist_rl.readiness import load_launch

    launch = load_launch(launch_manifest)
    teachers = {}
    for name in sorted(TEACHER_RECIPES):
        recipe = teacher_recipe(name)
        recipe["common"]["selection_policy"] = launch["selection_policy"]
        teachers[name] = {"recipe": recipe, "census": teacher_census(name, launch_manifest, data_root)}
    return {
        "schema": "specialist_rl_teacher_plan_v1",
        "launch_manifest": str(launch_manifest),
        "data_root": str(data_root or launch["data_root"]),
        "selection_policy": launch["selection_policy"],
        "training_started": False,
        "teachers": teachers,
        "remaining_gates": [
            "supply verified original PyTorch checkpoints and model initialization directories",
            "intended-GPU strict checkpoint-load/train/resume smoke test",
            "post-training absolute accuracy/EOS/loop release gates",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--launch-manifest", required=True)
    plan.add_argument("--data-root")
    plan.add_argument("--output", required=True)
    command = sub.add_parser("command")
    command.add_argument("teacher", choices=sorted(TEACHER_RECIPES))
    command.add_argument("--init", required=True)
    command.add_argument("--weights", required=True)
    command.add_argument("--tokenizer", required=True)
    command.add_argument("--launch-manifest", required=True)
    command.add_argument("--data-root")
    command.add_argument("--run-output", required=True)
    command.add_argument("--spec-output")
    args = parser.parse_args(argv)
    if args.command == "plan":
        specification = teacher_plan(args.launch_manifest, args.data_root)
        write_json_atomic(args.output, specification)
    else:
        arguments = teacher_arguments(
            args.teacher, init=args.init, weights=args.weights, tokenizer=args.tokenizer,
            launch_manifest=args.launch_manifest, run_output=args.run_output, data_root=args.data_root,
        )
        specification = {
            "schema": "specialist_rl_teacher_command_v1",
            "teacher": args.teacher,
            "training_started": False,
            "arguments": arguments,
            "remaining_gates": ["intended-GPU strict checkpoint-load/train/resume smoke test"],
        }
        if args.spec_output:
            write_json_atomic(args.spec_output, specification)
    print(json.dumps(specification, indent=2))


if __name__ == "__main__":
    main()
