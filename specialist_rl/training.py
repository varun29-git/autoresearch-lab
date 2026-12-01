"""Runtime integration without modifying the existing Spark training files."""
from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path

from specialist_rl.scoring import correctness, judged, score_group
from specialist_rl.learning_metrics import GROUP_TRACE, group_record, summarize_groups


def _summarize(records):
    n = max(1, len(records))
    lengths = sorted(row["tokens"] for row in records)
    p95 = lengths[math.ceil(.95 * len(lengths)) - 1] if lengths else 0
    return {
        "accuracy": round(sum(row["score"] * row["finished"] if row["check"] == "chrf" else float(row["ok"])
                              for row in records) / n, 4),
        "raw_score": round(sum(row["score"] for row in records) / n, 4),
        "closed": round(sum(row["finished"] for row in records) / n, 4),
        "looped": round(sum(row["looped"] for row in records) / n, 4),
        "abstained": round(sum(row["abstained"] for row in records) / n, 4),
        "tokens": round(sum(row["tokens"] for row in records) / n, 1),
        "p95_tokens": p95,
        "unclosed_thinking": round(sum(row.get("unclosed_thinking", False) for row in records) / n, 4),
        "n": len(records),
    }


def evaluation_subset(items, modes, limit):
    eligible = [item for item in items if not modes or modes.get(item.get("mode", "off"), 0) > 0]
    if limit <= 0:
        return eligible
    from collections import deque
    cells = defaultdict(deque)
    for item in eligible:
        cells[item.get("lang"), item.get("target"), item.get("mode", "off")].append(item)
    selected = []
    while cells and len(selected) < limit:
        for key in list(cells):
            selected.append(cells[key].popleft())
            if not cells[key]:
                del cells[key]
            if len(selected) == limit:
                break
    return selected


def exclusion_ids(paths):
    import json
    excluded = set()
    for path in filter(None, str(paths).split(",")):
        with open(path) as handle:
            for line in handle:
                if line.strip():
                    excluded.add(json.loads(line)["id"].removesuffix("/off"))
    return excluded


def row_selected(item, pools, keep_lang, excluded):
    return (item["pool"] in pools and keep_lang(item["lang"])
            and item["id"].removesuffix("/off") not in excluded)


def install():
    from spark_cpt import opd_train, rl_score, rl_train

    original_correctness = getattr(rl_train.correctness, "_specialist_fallback", rl_train.correctness)

    def patched_correctness(item, text):
        return correctness(item, text, fallback=original_correctness)

    patched_correctness._specialist_fallback = original_correctness

    original_run = getattr(rl_train.Run, "_specialist_original_run", rl_train.Run)

    class SpecialistRun(original_run):
        _specialist_original_run = original_run

        def step(self):
            import json
            records = []
            token = GROUP_TRACE.set((records, self.a.group))
            try:
                metrics, updates, timing, generated = super().step()
            finally:
                GROUP_TRACE.reset(token)
            gathered = [row for rows in self.dist.gather_objects(records) for row in rows]
            for pool, diagnostics in summarize_groups(gathered).items():
                metrics[pool]["learning_signal"] = diagnostics
            if self.dist.rank == 0:
                with (self.out / "learning-groups.jsonl").open("a") as handle:
                    for row in gathered:
                        handle.write(json.dumps(dict(row, step=self.state["step"])) + "\n")
            return metrics, updates, timing, generated

        def load(self, train_paths, heldout_paths):
            import hashlib
            import json

            keep_lang = rl_train.language_filter(getattr(self.a, "langs", ""))
            modes = getattr(self.a, "modes", None) or {}
            excluded = exclusion_ids(getattr(self.a, "exclude", ""))

            def items(paths):
                for path in str(paths).split(","):
                    with open(path) as handle:
                        for line in handle:
                            item = json.loads(line)
                            if row_selected(item, self.a.mix, keep_lang, excluded):
                                yield item

            self.pools = defaultdict(list)
            for item in items(train_paths):
                mode = item.get("mode", "off")
                if modes and modes.get(mode, 0) <= 0:
                    continue
                self.pools[f"{item['pool']}/{mode}" if modes else item["pool"]].append(item)
            for pool in self.pools:
                self.pools[pool].sort(key=lambda item: hashlib.sha256((self.a.seed + item["id"]).encode()).digest())
            held = defaultdict(list)
            for item in items(heldout_paths):
                held[item["pool"]].append(item)
            self.heldout = {}
            for pool, rows in held.items():
                rows.sort(key=lambda item: hashlib.sha256(item["id"].encode()).digest())
                self.heldout[pool] = evaluation_subset(rows, modes, self.a.eval_per_pool)
            weights = {}
            for bucket in self.pools:
                pool, _, mode = bucket.partition("/")
                if not mode:
                    weights[bucket] = self.a.mix[pool]
                    continue
                present = sum(modes[m] for b in self.pools for m in [b.partition("/")[2]]
                              if b.partition("/")[0] == pool)
                weights[bucket] = self.a.mix[pool] * modes[mode] / present
            total = sum(weights.values())
            self.weights = {pool: weight / total for pool, weight in sorted(weights.items())}

        @rl_train.torch.no_grad()
        def evaluate(self):
            pools = sorted(self.heldout)
            mine = [item for pool in pools for index, item in enumerate(self.heldout[pool])
                    if index % self.dist.world == self.dist.rank]
            records = []
            for lo in range(0, len(mine), 64):
                chunk = mine[lo:lo + 64]
                results, texts = self.rollouts(chunk, -1, greedy=True, group=1)
                scores = rl_train.correctness_many(chunk, texts)
                for item, result, text, (value, _) in zip(chunk, results, texts, scores):
                    row = judged(item, result, text, value)
                    row["mode"] = item.get("mode", "off")
                    row["target"] = item.get("target") or item["lang"]
                    row["unclosed_thinking"] = row["mode"] in ("low", "high") and "</think>" not in text
                    records.append(row)
            gathered = [row for rank_records in self.dist.gather_objects(records) for row in rank_records]
            report = {}
            cells = defaultdict(list)
            target_cells = defaultdict(list)
            for pool in pools:
                rows = [row for row in gathered if row["pool"] == pool]
                report[pool] = _summarize(rows)
                for row in rows:
                    cells[f"{pool}/{row['lang']}/{row['mode']}"].append(row)
                    target_cells[f"{pool}/{row['target']}/{row['mode']}"].append(row)
            report["_cells"] = {key: _summarize(rows) for key, rows in sorted(cells.items())}
            report["_target_cells"] = {key: _summarize(rows) for key, rows in sorted(target_cells.items())}
            report["_composite"] = round(sum(report[pool]["accuracy"] for pool in pools) / max(len(pools), 1), 4)
            n_all = max(sum(report[pool]["n"] for pool in pools), 1)
            report["_closed"] = round(sum(report[pool]["closed"] * report[pool]["n"] for pool in pools) / n_all, 4)
            report["_looped"] = round(sum(report[pool]["looped"] * report[pool]["n"] for pool in pools) / n_all, 4)
            return report

    original_opd_run = getattr(opd_train.OPDRun, "_specialist_original_opd_run", opd_train.OPDRun)

    class SpecialistOPDRun(original_opd_run, SpecialistRun):
        _specialist_original_opd_run = original_opd_run

        def load(self, train_paths, heldout_paths):
            super().load(train_paths, heldout_paths)
            expected = set(self.a.mix)
            if expected != set(self.routes) or expected != set(self.pools):
                missing_routes = expected - set(self.routes)
                missing_data = expected - set(self.pools)
                raise ValueError(f"incomplete OPD buckets: routes={sorted(missing_routes)}, data={sorted(missing_data)}")
            if any(not rows for rows in self.pools.values()):
                raise ValueError("OPD contains an empty bucket")

    def load_teachers(a, spec, device, build_model, student_weights):
        import torch
        teachers = {}
        for name, teacher in spec.items():
            weights = student_weights if name == "sft" and not teacher.get("weights") else teacher.get("weights")
            if not weights and name != "sft" and not teacher.get("directory_native_weights"):
                raise ValueError(f"teacher {name} requires explicit trained weights")
            model, _ = build_model(a, a.pack_length + 8, path=teacher["init"])
            if weights:
                state = torch.load(weights, map_location="cpu", weights_only=False)["model"]
                with torch.no_grad():
                    for parameter_name, parameter in model.named_parameters():
                        parameter.copy_(state[parameter_name])
                del state
            teachers[name] = (model, teacher.get("rows"))
        return teachers

    original_save = getattr(rl_train.save, "_specialist_original_save", rl_train.save)

    def best_final_save(path, payload):
        path = Path(path)
        best = path.with_name("model-best.pt")
        if path.name == "model-final.pt" and best.exists():
            import torch
            selected = torch.load(best, map_location="cpu", weights_only=False)
            payload = dict(payload, model=selected["model"], state=selected["state"],
                           eval=selected.get("eval"), stopping_state=payload.get("state"))
        from specialist_rl.checkpoint_io import protected_save
        return protected_save(original_save, path, payload)

    best_final_save._specialist_original_save = original_save

    def traced_score_group(item, texts, results, scores=None):
        output, facts = score_group(item, texts, results, scores)
        trace = GROUP_TRACE.get()
        if trace is not None:
            records, group = trace
            records.append(group_record(item, output, facts, group))
        return output, facts

    rl_train.Run = SpecialistRun
    rl_train.correctness = patched_correctness
    rl_train.score_group = traced_score_group
    rl_train.save = best_final_save
    rl_score.judged = judged
    opd_train.OPDRun = SpecialistOPDRun
    opd_train.load_teachers = load_teachers
    opd_train.save = best_final_save


def validate_training_inputs(arguments, launch_manifest):
    import json
    import math
    from collections import Counter
    from specialist_rl.common import LANGS, file_hash
    from specialist_rl.readiness import load_launch, verify_artifacts

    manifest = load_launch(launch_manifest)
    verify_artifacts(manifest, arguments.train, arguments.heldout)
    if not Path(arguments.init).is_dir():
        raise ValueError(f"missing model initialization directory: {arguments.init}")
    weights = Path(arguments.weights)
    if weights.suffix != ".pt" or not weights.is_file():
        raise ValueError("RL initialization requires an existing original PyTorch .pt checkpoint")
    if not Path(arguments.tokenizer).is_file():
        raise ValueError(f"missing tokenizer: {arguments.tokenizer}")
    if file_hash(arguments.tokenizer) != manifest["tokenizer"]["sha256"]:
        raise ValueError("tokenizer differs from the one bound to the prepared prompts")

    def shares(mapping, name, allowed):
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError(f"{name} must be a nonempty mapping")
        unknown = set(mapping) - set(allowed)
        if unknown:
            raise ValueError(f"unknown {name} entries: {sorted(unknown)}")
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0
               for value in mapping.values()):
            raise ValueError(f"{name} shares must be finite and positive")
        if not math.isclose(math.fsum(mapping.values()), 1.0, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"{name} shares must sum to one")

    pools = {"math", "science", "customer", "tools", "instructions", "knowledge", "translation", "code"}
    shares(arguments.mix, "mix", pools)
    if arguments.modes:
        shares(arguments.modes, "modes", {"high", "low", "off"})
    if getattr(arguments, "eval_per_pool", 0) < 0:
        raise ValueError("eval_per_pool must be positive, or zero for all eligible rows")
    language_spec = arguments.langs
    negate = language_spec.startswith("!")
    languages = set(language_spec.lstrip("!").split(",")) if language_spec else set(LANGS)
    if not languages <= set(LANGS):
        raise ValueError(f"unsupported languages: {sorted(languages - set(LANGS))}")
    keep_lang = (lambda lang: lang not in languages) if negate else (lambda lang: lang in languages)
    for path in filter(None, getattr(arguments, "exclude", "").split(",")):
        if not Path(path).is_file():
            raise ValueError(f"missing exclusion file: {path}")
    excluded = exclusion_ids(getattr(arguments, "exclude", ""))

    def selected(path):
        counts = Counter()
        longest = 0
        with open(path) as handle:
            for line_number, line in enumerate(handle, 1):
                item = json.loads(line)
                mode = item.get("mode", "off")
                if (not row_selected(item, arguments.mix, keep_lang, excluded)
                        or (arguments.modes and mode not in arguments.modes)):
                    continue
                bucket = f"{item['pool']}/{mode}" if arguments.modes else item["pool"]
                counts[bucket] += 1
                if not isinstance(item.get("cap"), int) or item["cap"] < 1:
                    raise ValueError(f"invalid generation cap at {path}:{line_number}")
                prompt_tokens = item.get("prompt_tokens")
                if not isinstance(prompt_tokens, int) or prompt_tokens < 1:
                    raise ValueError(f"invalid prompt_tokens at {path}:{line_number}")
                longest = max(longest, prompt_tokens + item["cap"] - 1)
        return counts, longest

    train_counts, longest = selected(arguments.train)
    heldout_counts, _ = selected(arguments.heldout)
    for pool in arguments.mix:
        if not any(key.partition("/")[0] == pool for key in train_counts):
            raise ValueError(f"selected training pool is empty: {pool}")
        if not any(key.partition("/")[0] == pool for key in heldout_counts):
            raise ValueError(f"selected held-out pool is empty: {pool}")
    for bucket, share in arguments.modes.items():
        if share > 0 and not any(key.endswith("/" + bucket) for key in train_counts):
            raise ValueError(f"selected training mode is empty: {bucket}")
    if longest > arguments.pack_length:
        raise ValueError(f"selected sequence of {longest} tokens exceeds pack length {arguments.pack_length}")
    if getattr(arguments, "output", None):
        checkpoints = list(Path(arguments.output).glob("ckpt-*.pt"))
        if getattr(arguments, "resume", False) and not checkpoints:
            raise ValueError("--resume requires an existing RL checkpoint")
        if not getattr(arguments, "resume", False) and checkpoints:
            raise ValueError("output holds checkpoints; pass --resume")
    return {
        "manifest": manifest,
        "train_buckets": dict(sorted(train_counts.items())),
        "heldout_buckets": dict(sorted(heldout_counts.items())),
        "max_sequence_tokens": longest,
    }


def train(argv=None):
    import argparse
    import json
    import os
    import sys
    from spark_cpt import rl_train
    from specialist_rl.common import file_hash
    from specialist_rl.readiness import write_json_atomic

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--launch-manifest", required=True)
    launch, remaining = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    arguments = rl_train.arguments(remaining)
    report = validate_training_inputs(arguments, launch.launch_manifest)
    output = Path(arguments.output)
    preflight_path = output / "launch-preflight.json"
    current_args = vars(arguments)
    if arguments.resume:
        if not preflight_path.is_file():
            raise ValueError("--resume requires the launch-preflight.json written by the verified launcher")
        prior_preflight = json.loads(preflight_path.read_text())
        if prior_preflight.get("launch_manifest_sha256") != file_hash(launch.launch_manifest):
            raise ValueError("resume launch manifest differs from the recorded data contract")
        previous = prior_preflight["arguments"]
        operational = {"resume", "hours", "deadline", "max_steps", "eval_every", "checkpoint_every", "output"}
        for key in set(current_args) - operational:
            if previous.get(key) != current_args.get(key):
                raise ValueError(f"resume configuration differs at {key}")
    if int(os.environ.get("RANK", "0")) == 0:
        output.mkdir(parents=True, exist_ok=True)
        write_json_atomic(preflight_path, {
            "schema": "specialist_rl_verified_preflight_v1",
            "launch_manifest": str(launch.launch_manifest),
            "launch_manifest_sha256": file_hash(launch.launch_manifest),
            "selection_policy": report["manifest"]["selection_policy"],
            "train_buckets": report["train_buckets"],
            "heldout_buckets": report["heldout_buckets"],
            "max_sequence_tokens": report["max_sequence_tokens"],
            "arguments": current_args,
        })
    install()
    return rl_train.main(remaining)


def score():
    install()
    from spark_cpt import rl_score
    return rl_score.main()


def validate_opd_inputs(arguments):
    import json
    from specialist_rl.routes import validate_teacher_manifest
    routes = json.loads(Path(arguments.routes).read_text())["routes"]
    spec = json.loads(Path(arguments.teachers).read_text())
    spec = {name: teacher for name, teacher in spec.items() if name in set(routes.values())}
    buckets = defaultdict(int)
    for path in str(arguments.train).split(","):
        with open(path) as handle:
            for line in handle:
                item = json.loads(line)
                bucket = f"{item['pool']}@{'en' if item['lang'] == 'en' else 'indic'}"
                if bucket in arguments.mix and bucket in routes:
                    buckets[bucket] += 1
    manifest = {"buckets": dict(buckets), "routes": routes, "teachers": spec, "mix": arguments.mix}
    return validate_teacher_manifest(manifest)


def opd():
    install()
    from spark_cpt import opd_train
    arguments = opd_train.arguments()
    validate_opd_inputs(arguments)
    return opd_train.main()
