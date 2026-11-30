"""vLLM rollout check for the RL stack on one GPU, sharing it with the trainer.

Measures what GRPO needs from the rollout engine: sampled generation speed over a
mix of thinking levels, agreement of vLLM token log-probs with a plain Hugging Face
forward on the same tokens, sleep/wake time, and in-place weight reload time. The
engine is capped by ``--mem`` (fraction of total GPU memory); the Hugging Face copy
adds about 4 GiB. Run with ``VLLM_ENABLE_V1_MULTIPROCESSING=0`` so the reload can
reach the model in-process. Writes one JSON.
"""
from __future__ import annotations

import argparse
import json
import time

PROMPTS = [
    ("en", "A train leaves at 9:40 and arrives at 13:05. How long is the journey in minutes?", "high"),
    ("en", "Prove that the sum of two odd integers is even.", "low"),
    ("en", "Write a Python function that returns the n-th Fibonacci number iteratively.", None),
    ("hi", "एक दुकानदार 240 रुपये की वस्तु पर 15% छूट देता है। ग्राहक कितना भुगतान करेगा?", "high"),
    ("ta", "ஒரு வகுப்பில் 36 மாணவர்கள் உள்ளனர். அவர்களில் 4 இல் 1 பங்கு பெண்கள். எத்தனை ஆண்கள்?", "low"),
    ("bn", "বাংলায় তিন বাক্যে সালোকসংশ্লেষণ ব্যাখ্যা করো।", None),
    ("te", "నా మొబైల్ రీఛార్జ్ విఫలమైంది కానీ డబ్బు కట్ అయింది. నేను ఏమి చేయాలి?", None),
    ("en", "My refund for order 5521 has not arrived after 10 days. What can you check?", None),
]
TOOLS = [{"type": "function", "function": {
    "name": "get_order_status", "description": "Look up an order by id.",
    "parameters": {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]}}}]


def render(tok, text, effort, tools=None):
    extra = {"reasoning_effort": effort} if effort else {}
    return tok.apply_chat_template([{"role": "user", "content": text}], tools=tools, tokenize=True,
                                   add_generation_prompt=True, enable_thinking=effort is not None, **extra)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--mem", type=float, default=0.08)
    p.add_argument("--n", type=int, default=256, help="sampled rollouts for the speed test")
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--eager", action="store_true")
    args = p.parse_args()

    import torch
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    report = {"mem_fraction": args.mem, "eager": args.eager}
    t = time.time()
    llm = LLM(args.model, dtype="bfloat16", trust_remote_code=True, gpu_memory_utilization=args.mem,
              max_model_len=8192, enforce_eager=args.eager, enable_sleep_mode=True, seed=0)
    report["load_s"] = round(time.time() - t, 1)
    tok = llm.get_tokenizer()

    rendered = [render(tok, text, effort, TOOLS if "order" in text else None) for _, text, effort in PROMPTS]
    prompts = [TokensPrompt(prompt_token_ids=rendered[i % len(rendered)]) for i in range(args.n)]
    sample = SamplingParams(temperature=1.0, top_p=1.0, max_tokens=args.max_tokens, logprobs=0, seed=0)
    llm.generate(prompts[:8], sample)
    t = time.time()
    outs = llm.generate(prompts, sample)
    wall = time.time() - t
    new = sum(len(o.outputs[0].token_ids) for o in outs)
    report["speed"] = {"rollouts": args.n, "new_tokens": new, "wall_s": round(wall, 1),
                       "tok_per_s": round(new / wall), "truncated": sum(o.outputs[0].finish_reason == "length" for o in outs)}
    report["samples"] = [{"lang": PROMPTS[i][0], "effort": PROMPTS[i][2], "text": outs[i].outputs[0].text[-600:]}
                         for i in range(len(PROMPTS))]

    try:
        t = time.time()
        llm.sleep(level=1)
        report["sleep_s"] = round(time.time() - t, 2)
        t = time.time()
        llm.wake_up()
        report["wake_s"] = round(time.time() - t, 2)
    except Exception as error:
        report["sleep_error"] = repr(error)[:400]

    from transformers import AutoModelForCausalLM
    hf = AutoModelForCausalLM.from_pretrained(args.model, trust_remote_code=True, dtype=torch.bfloat16).to("cuda").eval()
    gaps = []
    for o in outs[:8]:
        out = o.outputs[0]
        ids = list(o.prompt_token_ids) + list(out.token_ids)
        with torch.no_grad():
            logits = hf(torch.tensor([ids], device="cuda")).logits[0, len(o.prompt_token_ids) - 1:-1].float()
        ref = torch.log_softmax(logits, -1).gather(1, torch.tensor(out.token_ids, device="cuda")[:, None])[:, 0]
        got = torch.tensor([lp[tid].logprob for lp, tid in zip(out.logprobs, out.token_ids)], device="cuda")
        diff = (got - ref).abs()
        gaps.append({"tokens": len(out.token_ids), "mean_abs": round(diff.mean().item(), 4),
                     "max_abs": round(diff.max().item(), 4), "ratio_mean": round(torch.exp(got - ref).mean().item(), 4)})
    report["logprob_vs_hf"] = gaps

    state = dict(hf.state_dict())
    try:
        t = time.time()
        llm.apply_model(lambda model: model.load_weights(state.items()))
        report["reload_s"] = round(time.time() - t, 2)
        again = llm.generate(prompts[:1], SamplingParams(temperature=0.0, max_tokens=32))
        report["after_reload"] = again[0].outputs[0].text
    except Exception as error:
        report["reload_error"] = repr(error)[:400]
    del hf, state
    torch.cuda.empty_cache()
    report["peak_gib"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
    json.dump(report, open(args.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in report.items() if k != "samples"}, indent=1))


if __name__ == "__main__":
    main()
