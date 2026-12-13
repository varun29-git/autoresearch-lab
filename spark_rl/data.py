"""Unified S3 + HF + live-environment dataset builder for all 7 specialists.

Reuses existing S3 corpora (`rlvr-boost-20261204`, `teacher-repair-20261206`,
`bodhan-agentic-20261206`), local `tasks_20k.jsonl`, deterministic multi-turn
`agent_rl` + `WorkspaceRepoEnv` suites, and optional 2026 HuggingFace pools
(`OpenBMB/UltraData-RL-2609`, `zwhe99/DeepMath-103K`, `DAPO-Math-17k`,
`microsoft/Updesh_beta`, `allenai/IF_multi_constraints_upto5`), strictly filtered
through `Decontaminator` and partitioned by `domain` into `train.jsonl` +
`heldout.jsonl` outside the repository.
"""
from __future__ import annotations

from collections import defaultdict
import copy
import gzip
import hashlib
import json
import os
from pathlib import Path
import socket

# Hard network timeouts so a stalled S3/HF stream cannot hang the whole build.
socket.setdefaulttimeout(60)
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "30")

from agent_rl import environment as agent_world
from spark_rl.agent_env import builtin_workspace_tasks
from spark_rl.decontam import Decontaminator
from spark_rl.specialists import SPECIALIST_ORDER, specialist_spec
from spark_rl.data_admission import family_split, audit_domain

DEFAULT_BUCKET = "nemotron-training-data-us-east-1"
RLVR_BOOST_KEY = "spark-cpt/rlvr-boost-20261204/train.jsonl.gz"
TEACHER_REPAIR_KEY = "spark-cpt/teacher-repair-20261206/train.jsonl"
BODHAN_AGENTIC_PREFIX = "spark-cpt/bodhan-agentic-20261206/translated/"
INDIC_LANGS = ("hi", "bn", "ta", "te", "kn", "mr", "gu")


class SparkPromptRenderer:
    """Renders chat messages + optional tool definitions into Spark prompt token IDs."""

    def __init__(self, template_path: str | Path, tokenizer_path: str | Path):
        from tokenizers import Tokenizer
        from transformers.utils.chat_template_utils import _compile_jinja_template

        self.template = _compile_jinja_template(Path(template_path).read_text(encoding="utf-8"))
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))

    def render_text(self, messages: list[dict], *, tools=None, mode: str = "low") -> str:
        messages=copy.deepcopy(messages)
        for message in messages:
            for call in message.get('tool_calls') or []:
                function=call.get('function',{})
                args=function.get('arguments')
                if isinstance(args,str):args=json.loads(args)
                if not isinstance(args,dict):
                    raise ValueError('tool call arguments must be a JSON object')
                function['arguments']=args
        thinking = mode in ("low", "high")
        extra = {"reasoning_effort": mode} if thinking else {}
        return self.template.render(
            messages=messages,
            tools=tools or None,
            enable_thinking=thinking,
            add_generation_prompt=True,
            raise_exception=_raise_template_error,
            **extra,
        )

    def render_ids(self, messages: list[dict], *, tools=None, mode: str = "low") -> list[int]:
        text = self.render_text(messages, tools=tools, mode=mode)
        return list(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
        return self.tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens)


def _raise_template_error(msg: str) -> None:
    raise ValueError(msg)


def deterministic_mode(item_id: str, weights: tuple[tuple[str, float], ...] = (("off", 0.2), ("low", 0.35), ("high", 0.45))) -> str:
    h = int.from_bytes(hashlib.sha256(("mode:" + item_id).encode()).digest()[:8], "big") / (1 << 64)
    acc = 0.0
    for mode, w in weights:
        acc += w
        if h <= acc:
            return mode
    return weights[-1][0]


def normalize_rlvr_boost_row(row: dict, *, keep_legacy: bool = False) -> dict | None:
    """Convert an existing `rlvr-boost-20261204` row, filtering legacy 2023-24 math/MMLU unless requested."""
    pool = str(row.get("pool") or row.get("rlvr_bucket") or "").lower()
    src = str(row.get("source", ""))
    if not keep_legacy and (
        src.startswith("DigitalLearningGmbH/MATH-lighteval")
        or src.startswith("cais/mmlu:auxiliary_train")
    ):
        return None
    if pool == "math":
        domain = "math"
    elif pool == "knowledge":
        domain = "science"
    elif pool == "instructions":
        domain = "indic_if"
    else:
        return None
    mode = row.get("mode") or deterministic_mode(str(row.get("id", "")))
    cap = specialist_spec(domain).caps.get(mode, 4096)
    return {
        "id": str(row["id"]),
        "family": str(row.get("family") or row["id"]),
        "domain": domain,
        "pool": domain,
        "check": str(row["check"]),
        "gold": row["gold"],
        "user": str(row["user"]),
        "messages": [{"role": "user", "content": str(row["user"])}],
        "tools": None,
        "lang": str(row.get("lang", "en")),
        "target": str(row.get("target") or row.get("lang", "en")),
        "mode": mode,
        "cap": int(cap),
        "source": src or "rlvr-boost",
    }


def normalize_teacher_repair_row(row: dict) -> dict | None:
    """Convert a runnable `teacher-repair-20261206` DeepCoder row into `code` domain."""
    if str(row.get("check")) != "code":
        return None
    item_id = str(row["id"])
    mode = row.get("mode") or deterministic_mode(item_id, (("off", 0.15), ("low", 0.35), ("high", 0.50)))
    cap = specialist_spec("code").caps.get(mode, 4096)
    return {
        "id": item_id,
        "family": str(row.get("family") or item_id),
        "domain": "code",
        "pool": "code",
        "check": "code",
        "gold": row["gold"],
        "user": str(row["user"]),
        "messages": [{"role": "user", "content": str(row["user"])}],
        "tools": None,
        "lang": str(row.get("lang", "en")),
        "target": str(row.get("lang", "en")),
        "mode": mode,
        "cap": int(cap),
        "source": str(row.get("source", "teacher-repair")),
    }


def extract_bodhan_agentic_items(row: dict) -> list[dict]:
    """Extract verifiable tool-call / long-context / Indic items from `bodhan-agentic`."""
    turns = row.get("turns") or []
    tools = row.get("tools") or []
    src = str(row.get("source", "bodhan-agentic"))
    lang = str(row.get("lang", "en"))
    row_id = str(row.get("id", ""))
    out = []

    is_long = src.startswith("long") or "knowagent" in src
    domain = "long_context" if is_long else ("indic_if" if not tools and lang in INDIC_LANGS else "tool_calling")

    # Find last assistant turn with tool_calls for exact executable tool checking
    for idx in range(len(turns) - 1, -1, -1):
        t = turns[idx]
        if t.get("role") == "assistant" and t.get("tool_calls"):
            prefix = turns[:idx]
            if not any(m.get("role") == "user" for m in prefix):
                continue
            gold_calls = []
            for tc in t["tool_calls"]:
                fn = tc.get("function") or {}
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {"raw": args}
                gold_calls.append({"name": fn.get("name", ""), "arguments": args or {}})
            user_prompt = next((m.get("content", "") for m in reversed(prefix) if m.get("role") == "user"), "")
            item_id = f"{src}/{row_id}/turn{idx}"
            mode = deterministic_mode(item_id, (("off", 0.2), ("low", 0.4), ("high", 0.4)))
            cap = specialist_spec(domain).caps.get(mode, 4096)
            out.append(
                {
                    "id": item_id,
                    "family": f"{src}/{row_id}",
                    "domain": domain,
                    "pool": domain,
                    "check": "tool_calls",
                    "gold": gold_calls,
                    "user": str(user_prompt),
                    "messages": list(prefix),
                    "tools": tools,
                    "lang": lang,
                    "target": lang,
                    "mode": mode,
                    "cap": int(cap),
                    "source": src,
                }
            )
            break
    return out


def normalize_antidoom_task_row(row: dict) -> dict | None:
    """Reuse decontaminated rows from `antidoom_v3_20261208/tasks_20k.jsonl`.

    The local file has no ``check`` column, so the check type is inferred from
    the domain: math -> ``math``, science -> ``letter``, if -> ``rlvr_if``.
    Code rows are skipped because their ``tests`` are raw assert strings that
    the sandbox harness cannot execute.
    """
    dom = str(row.get("domain", "")).lower()
    src = str(row.get("source", ""))
    if "gsm8k" in src.lower() or "gsm8k" in str(row.get("id", "")).lower():
        return None
    mapping = {"math": "math", "science": "science", "if": "indic_if"}
    target_dom = mapping.get(dom)
    if not target_dom:
        return None
    prompt = str(row.get("prompt") or row.get("user") or "")
    if not prompt:
        return None

    if dom == "math":
        gold = row.get("gold")
        check = "math"
    elif dom == "science":
        gold = row.get("gold")
        check = "letter"
    else:  # if
        gold = row.get("ground_truth")
        check = "rlvr_if"
    if gold is None:
        return None

    item_id = f"antidoom_task/{row.get('id')}"
    mode = row.get("mode") or deterministic_mode(item_id)
    cap = specialist_spec(target_dom).caps.get(mode, 4096)
    return {
        "id": item_id,
        "family": str(row.get("family") or item_id),
        "domain": target_dom,
        "pool": target_dom,
        "check": check,
        "gold": gold,
        "user": prompt,
        "messages": [{"role": "user", "content": prompt}],
        "tools": row.get("tools"),
        "lang": str(row.get("lang", "en")),
        "target": str(row.get("target") or row.get("lang", "en")),
        "mode": mode,
        "cap": int(cap),
        "source": src or "antidoom_tasks",
    }


def build_agentic_environment_tasks(
    *,
    num_customer_worlds: int = 120,
    include_workspace_tasks: bool = True,
) -> list[dict]:
    """Generate clean `train`-split multi-turn `agentic_harness` environments across 8 languages."""
    tasks: list[dict] = []
    if include_workspace_tasks:
        tasks.extend(builtin_workspace_tasks())

    langs = agent_world.LANGS
    per_lang = max(1, num_customer_worlds // len(langs))
    world_idx = 0
    for lang in langs:
        for _ in range(per_lang):
            scen = agent_world.scenario(world_idx, lang, split="train")
            if world_idx % 3 == 1:
                scen = agent_world.advanced_task(scen, 1)
            elif world_idx % 3 == 2:
                scen = agent_world.advanced_task(scen, 2)
            world_idx += 1
            mode = deterministic_mode(scen["id"], (("off", 0.25), ("low", 0.50), ("high", 0.25)))
            tasks.append(
                {
                    "id": f"agent_env/{scen['id']}",
                    "family": scen["family"],
                    "domain": "agentic_harness",
                    "pool": "agentic_harness",
                    "env_kind": "customer",
                    "scenario": scen,
                    "lang": lang,
                    "target": lang,
                    "mode": mode,
                    "cap": specialist_spec("agentic_harness").caps.get(mode, 4096),
                    "source": "agent_rl_world_train",
                    "user": f"customer_world:{scen['kind']}:{lang}",
                }
            )
    return tasks


def load_s3_reusable_items(
    *,
    bucket: str = DEFAULT_BUCKET,
    limit_rlvr_per_domain: int = 12000,
    limit_code: int = 10000,
    limit_bodhan_per_prefix: int = 300,
    max_bodhan_prefixes: int = 200,
) -> list[dict]:
    """Stream existing S3 corpora cleanly with proper HTTP body closing and domain/family balance."""
    import boto3

    s3 = boto3.client("s3")
    items: list[dict] = []

    # 1. rlvr-boost-20261204/train.jsonl.gz (scan full 12.9MB stream, keep 1 deterministic mode per family)
    try:
        resp = s3.get_object(Bucket=bucket, Key=RLVR_BOOST_KEY)
        body = resp["Body"]
        rlvr_counts: dict[str, int] = defaultdict(int)
        rlvr_families: set[str] = set()
        try:
            with gzip.GzipFile(fileobj=body) as gz:
                for raw_line in gz:
                    row = normalize_rlvr_boost_row(json.loads(raw_line))
                    if not row:
                        continue
                    fam = row["family"]
                    if fam in rlvr_families or rlvr_counts[row["domain"]] >= limit_rlvr_per_domain:
                        continue
                    rlvr_families.add(fam)
                    rlvr_counts[row["domain"]] += 1
                    items.append(row)
        finally:
            body.close()
    except Exception as exc:
        print(f"[warn] rlvr-boost load failed: {exc}", flush=True)

    # 2. teacher-repair-20261206/train.jsonl
    try:
        resp = s3.get_object(Bucket=bucket, Key=TEACHER_REPAIR_KEY)
        body = resp["Body"]
        try:
            count = 0
            for raw_line in body.iter_lines():
                if not raw_line:
                    continue
                row = normalize_teacher_repair_row(json.loads(raw_line.decode("utf-8")))
                if row:
                    items.append(row)
                    count += 1
                    if limit_code and count >= limit_code:
                        break
        finally:
            body.close()
    except Exception as exc:
        print(f"[warn] teacher-repair load failed: {exc}", flush=True)

    # 3. bodhan-agentic-20261206/translated/ (strided sample across sources: agentcs, agentv2tool, long*, knowagent)
    try:
        paginator = s3.get_paginator("list_objects_v2")
        all_shard_keys = []
        for page in paginator.paginate(Bucket=bucket, Prefix=BODHAN_AGENTIC_PREFIX):
            for obj in page.get("Contents", []):
                if obj["Key"].endswith("accepted.jsonl"):
                    all_shard_keys.append(obj["Key"])
        if max_bodhan_prefixes and len(all_shard_keys) > max_bodhan_prefixes:
            step = len(all_shard_keys) / max_bodhan_prefixes
            shard_keys = [all_shard_keys[int(i * step)] for i in range(max_bodhan_prefixes)]
        else:
            shard_keys = all_shard_keys

        for key in shard_keys:
            try:
                resp = s3.get_object(Bucket=bucket, Key=key)
                body = resp["Body"]
                try:
                    taken = 0
                    for raw_line in body.iter_lines():
                        if not raw_line:
                            continue
                        extracted = extract_bodhan_agentic_items(json.loads(raw_line.decode("utf-8")))
                        items.extend(extracted)
                        taken += len(extracted)
                        if limit_bodhan_per_prefix and taken >= limit_bodhan_per_prefix:
                            break
                finally:
                    body.close()
            except Exception as exc:
                print(f"[warn] bodhan shard {key} failed: {exc}", flush=True)
    except Exception as exc:
        print(f"[warn] bodhan listing failed: {exc}", flush=True)

    return items


_UPDESH_LANG_MAP = {
    "hi": "hin_Deva",
    "bn": "ben_Beng",
    "ta": "tam_Taml",
    "te": "tel_Telu",
    "kn": "kan_Knda",
    "mr": "mar_Deva",
    "gu": "guj_Gujr",
}


def normalize_ultradata_rl_row(row: dict, *, config: str, idx: int) -> dict | None:
    """Normalize verified `openbmb/UltraData-RL-2609` rows (`Math`, `Code`, `Knowledge`, `Long-Context`)."""
    query = str(row.get("query") or row.get("prompt") or "").strip()
    gt = row.get("ground_truth")
    if not query or gt is None:
        return None
    item_id = f"ultradata2609/{config}/{row.get('uuid') or idx}"

    if config == "Code":
        if not isinstance(gt, dict):
            return None
        inputs = gt.get("inputs") or []
        outputs = gt.get("outputs") or []
        fn_name = gt.get("fn_name")
        if not inputs or len(inputs) != len(outputs):
            return None
        tests = []
        if fn_name:
            for inp, out in zip(inputs, outputs):
                try:
                    args = json.loads(inp) if isinstance(inp, str) else list(inp)
                    want = json.loads(out) if isinstance(out, str) else out
                except Exception:
                    return None
                tests.append({"args": args if isinstance(args, list) else [args], "output": want})
        else:
            tests = [{"input": str(inp), "output": str(out)} for inp, out in zip(inputs, outputs)]
        if not tests:
            return None
        mode = deterministic_mode(item_id, (("off", 0.15), ("low", 0.35), ("high", 0.50)))
        return {
            "id": item_id,
            "family": item_id,
            "domain": "code",
            "pool": "code",
            "check": "code",
            "gold": {"fn_name": fn_name or None, "tests": tests},
            "user": query,
            "messages": [{"role": "user", "content": query}],
            "tools": None,
            "lang": "en",
            "target": "en",
            "mode": mode,
            "cap": specialist_spec("code").caps[mode],
            "source": "openbmb/UltraData-RL-2609:Code",
        }

    gt_str = str(gt).strip()
    if not gt_str:
        return None
    if config == "Math":
        domain, check, gold = "math", "math", gt_str
    elif config == "Long-Context":
        domain = "long_context"
        check = "short_answer"
        gold = {"answers": [gt_str]}
    elif config == "Knowledge":
        domain = "science"
        if len(gt_str) == 1 and gt_str.upper() in "ABCD":
            check, gold = "letter", gt_str.upper()
        elif any(ch.isdigit() for ch in gt_str) and len(gt_str) <= 32:
            check, gold = "math", gt_str
        else:
            check, gold = "short_answer", {"answers": [gt_str]}
    else:
        return None

    mode = deterministic_mode(item_id)
    return {
        "id": item_id,
        "family": item_id,
        "domain": domain,
        "pool": domain,
        "check": check,
        "gold": gold,
        "user": query,
        "messages": [{"role": "user", "content": query}],
        "tools": None,
        "lang": "en",
        "target": "en",
        "mode": mode,
        "cap": specialist_spec(domain).caps.get(mode, 4096),
        "source": f"openbmb/UltraData-RL-2609:{config}",
    }


def normalize_dolci_rl_row(row: dict, idx: int) -> dict | None:
    """Normalize verified `allenai/Dolci-Think-RL-7B` frontier RLVR prompts (passrate-filtered)."""
    pr = row.get("passrate")
    if isinstance(pr, (int, float)) and (pr <= 0.0 or pr >= 0.85):
        return None
    raw_prompt = str(row.get("prompt") or "").strip()
    if raw_prompt.startswith("user: "):
        raw_prompt = raw_prompt[len("user: "):].strip()
    gt = row.get("ground_truth")
    if isinstance(gt, list):
        gt = gt[0] if gt else ""
    gt_str = str(gt or "").strip()
    if not raw_prompt or not gt_str:
        return None
    ds_tags = row.get("dataset") or []
    ds_label = str(ds_tags[0] if isinstance(ds_tags, list) and ds_tags else ds_tags).lower()
    if "math" not in ds_label:
        return None
    item_id = f"dolci_rl/{row.get('custom_id') or idx}"
    return {
        "id": item_id,
        "family": item_id,
        "domain": "math",
        "pool": "math",
        "check": "math",
        "gold": gt_str,
        "user": raw_prompt,
        "messages": [{"role": "user", "content": raw_prompt}],
        "tools": None,
        "lang": "en",
        "target": "en",
        "mode": "high",
        "cap": specialist_spec("math").caps["high"],
        "source": f"allenai/Dolci-Think-RL-7B:{row.get('original_dataset') or 'math'}",
    }


def normalize_updesh_row(row: dict, *, lang: str, idx: int) -> dict | None:
    """Extract verifiable Indic math tasks from `microsoft/Updesh_beta` `messages`."""
    from spark_cpt.rl_rewards import last_boxed
    msgs = row.get("messages") or []
    user_txt = ""
    asst_txt = ""
    for m in msgs:
        if m.get("role") == "user":
            user_txt = str(m.get("content") or "").strip()
        elif m.get("role") == "assistant":
            asst_txt = str(m.get("content") or "").strip()
    if not user_txt or not asst_txt:
        return None
    # A final incidental number in prose is not a verified mathematical label.
    gold=last_boxed(asst_txt)
    if not gold or not gold.strip():
        return None
    gold=gold.strip()
    item_id = f"updesh/{lang}/{row.get('id', idx)}"
    mode = deterministic_mode(item_id)
    return {
        "id": item_id,
        "family": f"updesh/math/{row.get('id',idx)}",
        "domain": "indic_if",
        "pool": "indic_if",
        "check": "math",
        "gold": gold,
        "user": user_txt,
        "messages": [{"role": "user", "content": user_txt}],
        "tools": None,
        "lang": lang,
        "target": lang,
        "mode": mode,
        "cap": specialist_spec("indic_if").caps.get(mode, 3072),
        "source": f"microsoft/Updesh_beta:math:{lang}",
    }


def load_hf_2026_items(*, max_per_source: int = 6000) -> list[dict]:
    """Ingest verified 2025-2026 HF RLVR corpora with exact live schema adapters."""
    from datasets import load_dataset

    items: list[dict] = []

    def _safe_stream(repo: str, config: str | None = None, split: str = "train"):
        try:
            return load_dataset(repo, config, split=split, streaming=True)
        except Exception:
            return ()

    # 1. openbmb/UltraData-RL-2609 (Sep 2026: Math, Code w/ tests, Knowledge, Long-Context)
    try:
        for cfg in ("Math", "Code", "Knowledge", "Long-Context"):
            kept = 0
            for idx, row in enumerate(_safe_stream("openbmb/UltraData-RL-2609", config=cfg, split="train")):
                item = normalize_ultradata_rl_row(row, config=cfg, idx=idx)
                if item:
                    items.append(item)
                    kept += 1
                if kept >= max_per_source:
                    break
    except Exception as exc:
        print(f"[warn] UltraData-RL-2609 load failed: {exc}", flush=True)

    # 2. allenai/Dolci-Think-RL-7B (Jan 2026 Olmo 3 RLVR mixture w/ passrate frontier filter)
    try:
        kept = 0
        for idx, row in enumerate(_safe_stream("allenai/Dolci-Think-RL-7B", config="default", split="train")):
            item = normalize_dolci_rl_row(row, idx=idx)
            if item:
                items.append(item)
                kept += 1
            if kept >= max_per_source or idx >= max_per_source * 5:
                break
    except Exception as exc:
        print(f"[warn] Dolci-Think-RL-7B load failed: {exc}", flush=True)

    # 3. agentica-org/DeepScaleR-Preview-Dataset (AIME/AMC/Omni/Still competition math)
    try:
        for idx, row in enumerate(_safe_stream("agentica-org/DeepScaleR-Preview-Dataset", split="train")):
            if idx >= max_per_source:
                break
            q = str(row.get("problem") or "").strip()
            ans = str(row.get("answer") or "").strip()
            if q and ans:
                item_id = f"deepscaler/{idx}"
                items.append({
                    "id": item_id, "family": item_id, "domain": "math", "pool": "math", "check": "math",
                    "gold": ans, "user": q, "messages": [{"role": "user", "content": q}],
                    "tools": None, "lang": "en", "target": "en", "mode": "high",
                    "cap": specialist_spec("math").caps["high"], "source": "agentica-org/DeepScaleR-Preview-Dataset",
                })
    except Exception as exc:
        print(f"[warn] DeepScaleR load failed: {exc}", flush=True)

    # 4. zwhe99/DeepMath-103K (Difficulty 5-10 verifiable math)
    try:
        for idx, row in enumerate(_safe_stream("zwhe99/DeepMath-103K", split="train")):
            if idx >= max_per_source:
                break
            q = str(row.get("question") or "").strip()
            ans = str(row.get("final_answer") or "").strip()
            if q and ans:
                item_id = f"deepmath/{idx}"
                items.append({
                    "id": item_id, "family": item_id, "domain": "math", "pool": "math", "check": "math",
                    "gold": ans, "user": q, "messages": [{"role": "user", "content": q}],
                    "tools": None, "lang": "en", "target": "en", "mode": "high",
                    "cap": specialist_spec("math").caps["high"], "source": "zwhe99/DeepMath-103K",
                })
    except Exception as exc:
        print(f"[warn] DeepMath-103K load failed: {exc}", flush=True)

    # 5. BytedTsinghua-SIA/DAPO-Math-17k
    try:
        for idx, row in enumerate(_safe_stream("BytedTsinghua-SIA/DAPO-Math-17k", split="train")):
            if idx >= max_per_source:
                break
            pf = row.get("prompt")
            q = str(pf[-1].get("content", "")).strip() if isinstance(pf, list) and pf else str(pf or "").strip()
            ans = str((row.get("reward_model") or {}).get("ground_truth") or "").strip()
            if q and ans:
                item_id = f"dapo_math/{idx}"
                items.append({
                    "id": item_id, "family": item_id, "domain": "math", "pool": "math", "check": "math",
                    "gold": ans, "user": q, "messages": [{"role": "user", "content": q}],
                    "tools": None, "lang": "en", "target": "en", "mode": "high",
                    "cap": specialist_spec("math").caps["high"], "source": "BytedTsinghua-SIA/DAPO-Math-17k",
                })
    except Exception as exc:
        print(f"[warn] DAPO-Math-17k load failed: {exc}", flush=True)

    # 6. microsoft/Updesh_beta (Jan 2026) Indic math across all 7 languages
    try:
        per_lang = max(100, max_per_source // len(INDIC_LANGS))
        for lang, split_name in _UPDESH_LANG_MAP.items():
            kept = 0
            for idx, row in enumerate(_safe_stream("microsoft/Updesh_beta", config="math", split=split_name)):
                item = normalize_updesh_row(row, lang=lang, idx=idx)
                if item:
                    items.append(item)
                    kept += 1
                if kept >= per_lang or idx >= per_lang * 5:
                    break
    except Exception as exc:
        print(f"[warn] Updesh_beta load failed: {exc}", flush=True)

    return items


def build_specialist_datasets(
    *,
    output_dir: str | Path,
    exclude_paths: list[str | Path] = (),
    local_tasks_jsonl: str | Path | None = None,
    use_s3: bool = True,
    use_hf: bool = False,
    num_customer_worlds: int = 160,
    heldout_ratio: float = 0.05,
    heldout_cap_per_domain: int = 300,
    bucket: str = DEFAULT_BUCKET,
) -> dict:
    """Ingest, decontaminate, split train/heldout per specialist, and write JSONL artifacts."""
    out = Path(output_dir)
    if out.exists() and any(out.iterdir()):
        raise ValueError('dataset preparation requires a new empty output directory')
    out.mkdir(parents=True, exist_ok=True)
    decontam = Decontaminator()
    for path in exclude_paths:
        decontam.load_file(path)

    raw_items: list[dict] = []
    if use_s3:
        try:
            s3_items = load_s3_reusable_items(bucket=bucket)
            raw_items.extend(s3_items)
            print(f"[data] S3 items: {len(s3_items)}", flush=True)
        except Exception as exc:
            print(f"[warn] S3 corpus load failed: {exc}", flush=True)
    if local_tasks_jsonl and Path(local_tasks_jsonl).is_file():
        local_items = 0
        with Path(local_tasks_jsonl).open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = normalize_antidoom_task_row(json.loads(line))
                    if item:
                        raw_items.append(item)
                        local_items += 1
        print(f"[data] local task items: {local_items}", flush=True)
    if use_hf:
        try:
            hf_items = load_hf_2026_items()
            raw_items.extend(hf_items)
            print(f"[data] HF items: {len(hf_items)}", flush=True)
        except Exception as exc:
            print(f"[warn] HF corpus load failed: {exc}", flush=True)
    agentic_items = build_agentic_environment_tasks(num_customer_worlds=num_customer_worlds)
    raw_items.extend(agentic_items)
    print(f"[data] agentic items: {len(agentic_items)}", flush=True)

    seen_ids: set[str] = set()
    by_domain: dict[str, list[dict]] = defaultdict(list)
    dropped = defaultdict(int)

    for item in raw_items:
        item_id = str(item.get("id", ""))
        domain = str(item.get("domain", ""))
        if not item_id or item_id in seen_ids:
            dropped["duplicate_id"] += 1
            continue
        if domain not in SPECIALIST_ORDER:
            dropped["unknown_domain"] += 1
            continue
        if domain != "agentic_harness" and decontam.is_contaminated(item.get("user", "")):
            dropped["contaminated"] += 1
            continue
        seen_ids.add(item_id)
        by_domain[domain].append(item)

    mopd_pool = []
    manifest = {"schema": "spark_rl_dataset_v2", "domains": {}, "dropped": dict(dropped)}
    selected={}
    for domain in SPECIALIST_ORDER:
        rows = sorted(
            by_domain.get(domain, []),
            key=lambda x: hashlib.sha256(str(x.get("family") or x["id"]).encode()).hexdigest(),
        )
        budget = specialist_spec(domain).prompt_budget
        if not rows:
            manifest["domains"][domain] = {"train": 0, "heldout": 0}
            continue
        train_rows, held_rows = family_split(rows, heldout_ratio=heldout_ratio,
            heldout_cap=heldout_cap_per_domain, family_budget=budget)
        selected[domain]=(train_rows,held_rows)
    # One domain's evaluation prompts must not enter another domain's training.
    from spark_rl.data_admission import prompt_fingerprint
    protected_prompts={prompt_fingerprint(r) for _,held in selected.values() for r in held}
    protected_families={r.get('family') or r['id'] for _,held in selected.values() for r in held}
    for domain,(train_rows,held_rows) in selected.items():
        original=len(train_rows)
        train_rows=[r for r in train_rows if prompt_fingerprint(r) not in protected_prompts
                    and (r.get('family') or r['id']) not in protected_families]
        dropped['cross_domain_holdout']+=original-len(train_rows)
        mopd_pool.extend(train_rows)
        d_dir = out / domain
        d_dir.mkdir(parents=True, exist_ok=True)
        with (d_dir / "heldout.jsonl").open("w", encoding="utf-8") as fh:
            for r in held_rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        with (d_dir / "train.jsonl").open("w", encoding="utf-8") as ft:
            for r in train_rows:
                ft.write(json.dumps(r, ensure_ascii=False) + "\n")
        manifest["domains"][domain] = audit_domain(train_rows, held_rows, domain)

    # Consolidation must never learn from a specialist's heldout prompts.
    with (out / 'mopd_pool.jsonl').open('w', encoding='utf-8') as fh:
        for item in mopd_pool:
            fh.write(json.dumps(item, ensure_ascii=False) + '\n')
    manifest['mopd_pool'] = len(mopd_pool)
    manifest['admitted'] = all(s.get('admitted', False) for s in manifest['domains'].values())
    manifest['dropped']=dict(dropped)
    def digest(path):
        with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
    manifest['files']={str(p.relative_to(out)):digest(p) for p in out.rglob('*.jsonl')}
    manifest['exclusions']={str(p):digest(p) for p in exclude_paths if Path(p).is_file()}
    manifest['missing_exclusions']=[str(p) for p in exclude_paths if not Path(p).is_file()]
    manifest['decontamination_ready']=bool(decontam.fingerprints and decontam.ngrams and not manifest['missing_exclusions'])
    manifest['admitted'] &= manifest['decontamination_ready']

    decontam.save_index(out / "decontam.json")
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
