from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import sys
import threading
import uuid

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

BASE = Path("/home/ubuntu/spark-vllm")
sys.path.insert(0, "/home/ubuntu/indic_baselines")
import chat_server as base

app = FastAPI()
STATE = base.STATE
READY = base.READY
MAX_LEN = 8192
ENGINE = None


@app.get("/")
def home():
    return base.home()


@app.get("/api/status")
def status():
    return base.status()


@app.post("/api/chat")
async def chat(request: Request):
    if ENGINE is None:
        return JSONResponse({"error": "model is still loading"}, status_code=503)
    body = await request.json()
    thinking = body.get("thinking") or "high"
    if thinking not in ("high", "low", "off"):
        return JSONResponse({"error": "thinking must be high, low, or off"}, status_code=400)
    messages = body.get("messages") or []
    if not isinstance(messages, list) or len(messages) > 40:
        return JSONResponse({"error": "send the conversation as a short list of turns"}, status_code=400)
    max_new = max(1, min(int(body.get("max_new") or 4096), 6144))
    temperature = float(body.get("temperature") if body.get("temperature") is not None else 0.8)
    temperature = min(max(temperature, 0.0), 1.5)
    try:
        prompt = base.prompt_of(messages, thinking)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    tok = STATE["tok"]
    ids = tok(prompt, add_special_tokens=False)["input_ids"]
    if len(ids) < 2 or ids[0] != 0:
        return JSONResponse({"error": "the chat template did not open with the start token"}, status_code=500)
    if len(ids) + max_new > MAX_LEN:
        return JSONResponse({"error": "this conversation is too long for an 8192-token context"}, status_code=400)

    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    sampling = SamplingParams(
        temperature=temperature,
        top_p=0.95,
        max_tokens=max_new,
        stop_token_ids=[STATE["eos"]],
    )
    request_id = f"chat-{uuid.uuid4().hex}"

    async def stream():
        try:
            async for output in ENGINE.generate(TokensPrompt(prompt_token_ids=ids), sampling, request_id):
                if await request.is_disconnected():
                    await ENGINE.abort(request_id)
                    return
                text = output.outputs[0].text
                yield "data: " + json.dumps({"text": text}) + "\n\n"
            yield "data: " + json.dumps({"done": True}) + "\n\n"
        except Exception as exc:
            try:
                await ENGINE.abort(request_id)
            except Exception:
                pass
            yield "data: " + json.dumps({"error": str(exc)[:300]}) + "\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")


def boot():
    global ENGINE
    READY.update(phase="loading", bytes=0, error="")
    try:
        from transformers import AutoTokenizer
        from vllm import AsyncLLMEngine
        from vllm.engine.arg_utils import AsyncEngineArgs

        report = json.loads((BASE / "conversion.json").read_text())
        STATE["payload"] = {
            "state": report.get("state", {}),
            "stage": "sft_v1_s32768_ce",
        }
        READY["bytes"] = int(report.get("checkpoint_bytes", 0))
        STATE["tok"] = AutoTokenizer.from_pretrained(BASE / "model", trust_remote_code=True)
        STATE["eos"] = STATE["tok"].eos_token_id or 1
        config = json.loads((BASE / "engine_config.json").read_text())
        config = {key: value for key, value in config.items() if value is not None}
        config.update(
            model=str(BASE / "model"),
            dtype="half",
            trust_remote_code=True,
            max_model_len=MAX_LEN,
            gpu_memory_utilization=0.72,
            max_num_seqs=128,
            max_num_batched_tokens=8192,
        )
        config["compilation_config"] = {
            "mode": 3,
            "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32, 64, 96, 128],
            "inductor_compile_config": {"combo_kernels": True, "benchmark_combo_kernel": True},
        }
        ENGINE = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(**config))
        READY["phase"] = "ready"
    except Exception as exc:
        READY["phase"] = "error"
        READY["error"] = str(exc)[:500]
        raise


if __name__ == "__main__":
    threading.Thread(target=boot, daemon=True).start()
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("SPARK_PORT", "7861")))
