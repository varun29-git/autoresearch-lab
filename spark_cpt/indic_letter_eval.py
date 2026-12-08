"""Indic letter-loglikelihood grid for one local checkpoint.

Same scorer as ``Alternate direction/scripts/eval_indic_mcq.py``. Languages are
English plus Hindi, Bengali, Tamil, Telugu, Marathi, Gujarati, and Kannada.
Tasks are the public ones people compare: MILU, MMLU-Indic, ARC-Challenge-Indic,
Belebele, Indic MMLU-Pro, and BhashaBench. GSM8K-Indic is generation and is not
in this grid. Every context starts with BOS, as in the pretraining-era suite; the
scorer alone encodes without it and loses about ten points on this model.

``--thinking`` generates with thinking high (greedy) and reads a boxed letter.
Those scores go to ``<task>_think.json`` and do not overwrite the letter grid.
``--engine vllm`` runs that generation through vLLM with the Spark2.5 plugin
(paged cache, continuous batching). Thinking may run until the 16,384-token
window (``MMLU_THINK_NEW``, default 16384). The prompt consumes part of that window.
``MMLU_REASONING`` is the chat-template effort, ``high`` or ``low``.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import random
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

LANGS = ["en", "hi", "bn", "ta", "te", "mr", "gu", "kn"]
OURS = ["hi", "bn", "ta", "te", "kn", "mr", "gu"]
TASKS = ["milu", "mmlu_indic", "arc_indic", "belebele_indic", "mmlu_pro_indic", "bhashabench"]
THINK_TASKS = ["milu", "mmlu_indic", "arc_indic", "belebele_indic", "mmlu_pro_indic", "bhashabench"]
BOS = 0
ASK = "\nGive the letter of the correct choice, and put that letter in \\boxed{}."
BOXED_LETTER = re.compile(r"\\boxed\{[^}]*([A-J])[^}]*\}")


class BosTokenizer:
    def __init__(self, tok):
        self.tok = tok

    def __getattr__(self, name):
        return getattr(self.tok, name)

    def encode(self, text, add_special_tokens=False, return_tensors=None):
        ids = [BOS] + self.tok.encode(text, add_special_tokens=False)
        return torch.tensor([ids]) if return_tensors == "pt" else ids


def load_scorer(path):
    spec = importlib.util.spec_from_file_location("eval_indic_mcq", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pred_letter(text, n_opts):
    """Boxed A–J after ``</think>``, else the last standalone letter in range."""
    allowed = "ABCDEFGHIJ"[: max(1, min(int(n_opts), 10))]
    answer = text.split("</think>")[-1]
    boxed = BOXED_LETTER.findall(answer)
    if boxed and boxed[-1] in allowed:
        return boxed[-1]
    found = re.findall(rf"(?:^|[^A-Za-z])([{allowed}])(?:[^A-Za-z]|$)", answer)
    return found[-1] if found else None


def think_token_cap(prompt_len, max_model_len, cap):
    """New tokens that fit in ``max_model_len`` with one slot left for EOS."""
    room = int(max_model_len) - int(prompt_len) - 1
    if room < 1:
        return 0
    return min(int(cap), room)


def think_rows(module, spec, data, code):
    rows = [dict(row) for row in data[code]["test"]]
    random.Random(module.SEED).shuffle(rows)
    n = spec["n"]
    if n and len(rows) > n:
        rows = rows[:n]
    return rows


def score_think_lang(chat, module, rows, task, lang, out, name):
    from spark_cpt.chat_eval import CKPT, generate_scored
    letters = module.LETTERS
    prompts = [chat.prompt([{"role": "user", "content": module.fmt_item(row["q"], row["opts"]) + ASK}],
                           thinking=True) for row in rows]
    CKPT.update(dir=str(out), name=name, task=f"{task}_think_{lang}")

    def score(i, text, done):
        gold = letters[rows[i]["ans"]]
        pred = pred_letter(text, len(rows[i]["opts"]))
        closed = "</think>" in text
        return {"correct": bool(closed and pred == gold), "pred": pred, "gold": gold,
                "finished": done, "closed": closed}

    # finish=False: 4096 is new tokens, not prompt+answer. finish=True clamps the
    # whole sequence to EVAL_CONTEXT (4096) and ignores this cap.
    items = generate_scored(chat, prompts, score, max_new=int(os.environ.get("MMLU_THINK_NEW", "16384")),
                            finish=False, sample=None)
    n = len(items)
    acc = round(100 * sum(1 for item in items if item["correct"]) / max(n, 1), 2)
    return {"n": n, "acc": acc, "closed": round(sum(1 for item in items if item["closed"]) / max(n, 1), 4)}


def _append_jsonl(path, item):
    with path.open("a") as handle:
        handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        handle.flush()


def _load_jsonl(path):
    items = []
    if not path.exists():
        return items
    for line in path.open():
        if line.strip():
            items.append(json.loads(line))
    return items


def _think_item(text, done, row, letters):
    gold = letters[row["ans"]]
    pred = pred_letter(text, len(row["opts"]))
    closed = "</think>" in text
    return {"correct": bool(closed and pred == gold), "pred": pred, "gold": gold,
            "finished": done, "closed": closed}


def _boxed_ready(text, n_opts):
    if "</think>" not in text:
        return False
    allowed = "ABCDEFGHIJ"[: max(1, min(int(n_opts), 10))]
    boxed = BOXED_LETTER.findall(text.split("</think>")[-1])
    return bool(boxed and boxed[-1] in allowed)


def _generate_think_answers(llm, tok, prompts, limits, rows, module, prior, ckpt, name, code, max_model_len):
    """Think until the close token or a budget, then write the boxed letter.

    A thought that never closes is closed for it, same as the code eval, so the letter is not
    scored from inside an unfinished trace.
    """
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.sampling_params import RepetitionDetectionParams

    end_id = tok.convert_tokens_to_ids("</think>")
    think_budget = int(os.environ.get("MMLU_THINK_BUDGET", "3072"))
    answer_budget = int(os.environ.get("MMLU_ANSWER_TOKENS", "512"))
    repeat = RepetitionDetectionParams(max_pattern_size=48, min_pattern_size=1,
                                       min_count=int(os.environ.get("MMLU_REPEAT_COUNT", "6")))
    wave = max(1, int(os.environ.get("MMLU_VLLM_WAVE", "64")))
    encoded = {}
    for (i, _), prompt in zip(limits, prompts):
        ids = prompt["prompt_token_ids"] if isinstance(prompt, dict) else prompt.prompt_token_ids
        encoded[i] = list(ids)
    produced = {}
    for start in range(0, len(limits), wave):
        batch = limits[start:start + wave]
        outs = llm.generate(
            [TokensPrompt(prompt_token_ids=encoded[i]) for i, _ in batch],
            [SamplingParams(temperature=0, max_tokens=max(1, min(think_budget, room)),
                            stop=["</think>"], include_stop_str_in_output=True, skip_special_tokens=False,
                            repetition_detection=repeat)
             for _, room in batch])
        for (i, _), generated in zip(batch, outs):
            produced[i] = list(generated.outputs[0].token_ids)
    answering = []
    for i, room in limits:
        ids = produced.get(i, [])
        if end_id not in ids and len(ids) < room and len(encoded[i]) + len(ids) + 1 < max_model_len:
            ids.append(end_id)
        produced[i] = ids
        text = tok.decode(ids, skip_special_tokens=False)
        if _boxed_ready(text, len(rows[i]["opts"])):
            _store_think(prior, ckpt, name, code, i, text, True, rows[i], module)
        else:
            answering.append(i)
    left = {i: answer_budget for i in answering}
    step = 128
    while answering:
        batch, answering = answering[:wave], answering[wave:]
        usable, reqs, params = [], [], []
        for i in batch:
            room = min(left[i], step, max_model_len - len(encoded[i]) - len(produced[i]) - 1)
            if room <= 0:
                text = tok.decode(produced[i], skip_special_tokens=False)
                _store_think(prior, ckpt, name, code, i, text, False, rows[i], module)
                continue
            usable.append(i)
            reqs.append(TokensPrompt(prompt_token_ids=encoded[i] + produced[i]))
            params.append(SamplingParams(temperature=0, max_tokens=room, skip_special_tokens=False))
        if not usable:
            continue
        outs = llm.generate(reqs, params)
        for i, generated in zip(usable, outs):
            piece = generated.outputs[0]
            produced[i].extend(piece.token_ids)
            text = tok.decode(produced[i], skip_special_tokens=False)
            left[i] -= len(piece.token_ids)
            if (_boxed_ready(text, len(rows[i]["opts"])) or piece.finish_reason == "stop"
                    or left[i] <= 0 or not piece.token_ids):
                done = bool(_boxed_ready(text, len(rows[i]["opts"])) or piece.finish_reason == "stop")
                _store_think(prior, ckpt, name, code, i, text, done, rows[i], module)
            else:
                answering.append(i)


def _store_think(prior, ckpt, name, code, i, text, done, row, module):
    item = _think_item(text, done, row, module.LETTERS)
    item["i"] = i
    prior[i] = item
    _append_jsonl(ckpt, item)
    print(json.dumps({"ckpt": f"{name}_think_{code}", "i": i, "correct": item["correct"],
                      "closed": item["closed"], "finished": item["finished"]}), flush=True)


def run_think_vllm(args, module, out):
    """Greedy thinking generation on vLLM. One language checkpoint at a time."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    cap = int(os.environ.get("MMLU_THINK_NEW", "16384"))
    max_model_len = int(os.environ.get("MMLU_VLLM_LEN", "16384"))
    effort = os.environ.get("MMLU_REASONING", "high")
    wave = int(os.environ.get("MMLU_VLLM_WAVE", "64"))
    langs = [x for x in (args.langs.split(",") if args.langs else OURS) if x]
    names = [n for n in (args.only.split(",") if args.only else THINK_TASKS) if n in THINK_TASKS]
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    llm = LLM(args.model, dtype="bfloat16", trust_remote_code=True, max_model_len=max_model_len,
              gpu_memory_utilization=float(os.environ.get("MMLU_VLLM_MEM", "0.90")))
    for name in names:
        spec = module.TASKS[name]
        print(f"loading {name} think", flush=True)
        data = spec["loader"]()
        path = out / f"{name}_think.json"
        result = json.loads(path.read_text()) if path.exists() else {}
        for code in langs:
            if code not in data or (isinstance(result.get(code), dict) and "acc" in result[code]):
                continue
            rows = think_rows(module, spec, data, code)
            ckpt = out / f"{args.name}.{name}_think_{code}.jsonl"
            prior = {item["i"]: item for item in _load_jsonl(ckpt) if isinstance(item.get("i"), int)}
            pending = [i for i in range(len(rows)) if i not in prior]
            print(json.dumps({"task": name, "lang": code, "reasoning": effort,
                               "window": max_model_len, "pending": len(pending), "done": len(prior)}), flush=True)
            for start in range(0, len(pending), wave):
                batch = pending[start:start + wave]
                prompts, limits, skip = [], [], []
                for i in batch:
                    text = module.fmt_item(rows[i]["q"], rows[i]["opts"]) + ASK
                    rendered = tok.apply_chat_template(
                        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True,
                        enable_thinking=True, reasoning_effort=effort)
                    ids = tok.encode(rendered, add_special_tokens=False)
                    room = think_token_cap(len(ids), max_model_len, cap)
                    if room < 1:
                        skip.append(i)
                    else:
                        prompts.append(TokensPrompt(prompt_token_ids=ids))
                        limits.append((i, room))
                for i in skip:
                    item = _think_item("", False, rows[i], module.LETTERS)
                    item["i"] = i
                    item["error"] = "prompt_longer_than_context"
                    prior[i] = item
                    _append_jsonl(ckpt, item)
                if prompts:
                    _generate_think_answers(llm, tok, prompts, limits, rows, module, prior, ckpt, name, code, max_model_len)
            items = [prior[i] for i in range(len(rows))]
            n = len(items)
            result[code] = {"n": n,
                            "acc": round(100 * sum(1 for item in items if item["correct"]) / max(n, 1), 2),
                            "closed": round(sum(1 for item in items if item["closed"]) / max(n, 1), 4)}
            path.write_text(json.dumps(result, indent=1))
            print(json.dumps({"task": f"{name}_think", "lang": code, **result[code]}), flush=True)
        scored = [result[code]["acc"] for code in langs if isinstance(result.get(code), dict) and "acc" in result[code]]
        result["mean"] = round(sum(scored) / len(scored), 2) if scored else None
        path.write_text(json.dumps(result, indent=1))
        print(json.dumps({"task": f"{name}_think", "mean": result["mean"], "langs": langs}), flush=True)


def run_letter(args, module, out):
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, trust_remote_code=True, dtype=torch.bfloat16).to("cuda").eval()
    from spark_cpt.chat_eval import use_sdpa_attention
    use_sdpa_attention(model)
    letter_ids = {}
    for index, letter in enumerate(module.LETTERS):
        letter_ids[index] = tok.encode(" " + letter, add_special_tokens=False)[-1]
    names = [n for n in (args.only.split(",") if args.only else TASKS) if n]
    for name in names:
        spec = module.TASKS[name]
        print(f"loading {name}", flush=True)
        data = spec["loader"]()
        path = out / f"{name}.json"
        result = json.loads(path.read_text()) if path.exists() else {}
        for code in LANGS:
            if code not in data or (isinstance(result.get(code), dict) and "acc" in result[code]):
                continue
            result[code] = module.score_lang(
                model, BosTokenizer(tok), letter_ids, [dict(row) for row in data[code]["test"]],
                data[code]["val"], spec["shots"], spec["n"], batch=args.batch)
            path.write_text(json.dumps(result, indent=1))
            print(json.dumps({"task": name, "lang": code, **result[code]}), flush=True)
        scored = [result[code]["acc"] for code in LANGS if isinstance(result.get(code), dict) and "acc" in result[code]]
        result["mean"] = round(sum(scored) / len(scored), 2) if scored else None
        path.write_text(json.dumps(result, indent=1))
        print(json.dumps({"task": name, "mean": result["mean"]}), flush=True)


def run_think(args, module, out):
    from spark_cpt.chat_eval import Model
    os.environ["EVAL_THINKING"] = "high"
    chat = Model(args.model, max(1, args.batch // 2))
    names = [n for n in (args.only.split(",") if args.only else THINK_TASKS) if n in THINK_TASKS]
    tag = args.name
    for name in names:
        spec = module.TASKS[name]
        print(f"loading {name} think", flush=True)
        data = spec["loader"]()
        path = out / f"{name}_think.json"
        result = json.loads(path.read_text()) if path.exists() else {}
        for code in LANGS:
            if code not in data or (isinstance(result.get(code), dict) and "acc" in result[code]):
                continue
            rows = think_rows(module, spec, data, code)
            result[code] = score_think_lang(chat, module, rows, name, code, out, tag)
            path.write_text(json.dumps(result, indent=1))
            print(json.dumps({"task": f"{name}_think", "lang": code, **result[code]}), flush=True)
        scored = [result[code]["acc"] for code in LANGS if isinstance(result.get(code), dict) and "acc" in result[code]]
        result["mean"] = round(sum(scored) / len(scored), 2) if scored else None
        path.write_text(json.dumps(result, indent=1))
        print(json.dumps({"task": f"{name}_think", "mean": result["mean"]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--scripts", required=True, help="directory holding eval_indic_mcq.py")
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--thinking", action="store_true",
                        help="generate with thinking high; write <task>_think.json")
    parser.add_argument("--engine", choices=("hf", "vllm"), default="hf")
    parser.add_argument("--langs", default="", help="comma-separated language codes; vLLM defaults to the seven Indic languages")
    parser.add_argument("--only", default="", help="comma-separated task names")
    parser.add_argument("--name", default="sft_v1_s16384_u960")
    args = parser.parse_args()
    module = load_scorer(str(Path(args.scripts) / "eval_indic_mcq.py"))
    module.device = "cuda"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.thinking and args.engine == "vllm":
        run_think_vllm(args, module, out)
    elif args.thinking:
        run_think(args, module, out)
    else:
        run_letter(args, module, out)


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    main()
