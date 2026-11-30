"""Long AoPS reasoning for the 32K SFT stage, replacing that stage's short filler.

The 32K stage holds a full slice of Nemotron-Post-Training-Dataset-v1 with thinking
off (``en_ptstem``, ``en_ptcode``, ``en_ptmath``). Those rows are a few hundred tokens
long, and the same kind of row already fills the 4K, 8K and 16K stages. ``fetch``
renders long traces from ``nvidia/Nemotron-Math-v2`` high in their place: AoPS only,
license cc-by-4.0, gpt-oss-120b, no Python tool, between 8,192 and 32,768 tokens, at
most two traces per problem. The dataset card is dated Dec 18, 2025, before AIME 2026.

``repack`` rewrites the stage without those three sources and with the new rows.
It writes a new directory and swaps it into place only with ``--swap``, and only
when the 32K run directory does not exist.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from spark_cpt.data import CONTRACT, decode, file_sha
from spark_cpt.sft_pack import best_fit_decreasing
from spark_cpt.sft_render import Renderer, bodhan_messages

TARGET = 500_000_000
MIN_TOKENS = 8192
CAP = 32768
DROP = {"en_ptstem", "en_ptcode", "en_ptmath"}
SOURCE = "en_math2high"
PARTS = ["data/high.part_00.jsonl", "data/high.part_01.jsonl", "data/high.part_02.jsonl"]
REPO = "nvidia/Nemotron-Math-v2"
SHARD_SEQUENCES = (1 << 24) // CAP
# Row tokens of the three filler sources in stage-32768, from plan.json.
EXPECT_DROP = {"en_ptstem": 271_766_649, "en_ptcode": 166_307_489, "en_ptmath": 251_621_869}


def problem_key(messages):
    text = "\n".join(m.get("content") or "" for m in messages if m["role"] == "user")
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def usable(row):
    """English turns, or a reason to skip. Tool-using traces are skipped on purpose:
    contest answers are trained as text, since the evals offer no Python tool."""
    if row.get("license") != "cc-by-4.0" or str(row.get("data_source", "")).lower() != "aops":
        return None, "not_aops_ccby"
    if row.get("tools"):
        return None, "has_tools"
    messages = row.get("messages")
    if isinstance(messages, str):
        messages = json.loads(messages)
    if not messages:
        return None, "no_messages"
    out = []
    for message in messages:
        role, content = message.get("role"), message.get("content")
        if role == "system":
            if isinstance(content, str) and content.strip():
                out.append({"role": "system", "content": content})
            continue
        if role not in ("user", "assistant") or not isinstance(content, str):
            return None, "bad_turn"
        if role == "user":
            if not content.strip():
                return None, "empty_user"
            out.append({"role": "user", "content": content})
            continue
        if message.get("tool_calls") or message.get("function_call"):
            return None, "tool_call"
        turn = {"role": "assistant", "content": content}
        reasoning = message.get("reasoning_content") or message.get("think") or ""
        if isinstance(reasoning, str) and reasoning.strip():
            turn["think"] = reasoning.strip()
        out.append(turn)
    if not any(m["role"] == "assistant" and m.get("think") for m in out):
        return None, "no_reasoning"
    return out, None


def render_rows(template, tokenizer, out_dir, target, probe):
    renderer = Renderer(template, tokenizer, CAP)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import HfFileSystem
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer))
    fs = HfFileSystem()
    kept_tokens = seen = 0
    per_problem, reasons, lengths = {}, {}, []
    samples = []
    offset = 0
    limit = probe or target
    with open(out_dir / "ids.u16", "wb") as ids_out, open(out_dir / "index.jsonl", "w") as index:
        for part in PARTS:
            if (probe and len(lengths) >= probe) or kept_tokens >= target:
                break
            print(json.dumps({"part": part}), flush=True)
            with fs.open(f"datasets/{REPO}/{part}", "rb", block_size=8 << 20) as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    seen += 1
                    messages, reason = usable(json.loads(line))
                    if reason:
                        reasons[reason] = reasons.get(reason, 0) + 1
                    else:
                        key = problem_key(messages)
                        if per_problem.get(key, 0) >= 2:
                            reasons["duplicate_problem"] = reasons.get("duplicate_problem", 0) + 1
                        else:
                            record = {"id": f"{SOURCE}-{key}-{per_problem.get(key, 0)}", "lang": "en",
                                      "turns": messages}
                            rendered, why = renderer.render(bodhan_messages(record), "en", None, "high")
                            if why:
                                reasons[why] = reasons.get(why, 0) + 1
                            elif len(rendered["ids"]) < MIN_TOKENS:
                                reasons["shorter_than_8192"] = reasons.get("shorter_than_8192", 0) + 1
                            else:
                                per_problem[key] = per_problem.get(key, 0) + 1
                                arr = np.asarray(rendered["ids"], dtype="<u2")
                                if int(arr[0]) != 0 or int(arr[-1]) != 1:
                                    raise SystemExit("rendered row does not run from BOS to the end token")
                                arr.tofile(ids_out)
                                index.write(json.dumps({"o": offset, "n": int(arr.size),
                                                        "spans": rendered["loss_spans"], "id": record["id"],
                                                        "lang": "en", "source": SOURCE,
                                                        "mode": rendered["mode"]}) + "\n")
                                offset += int(arr.size)
                                kept_tokens += int(arr.size)
                                lengths.append(int(arr.size))
                                if len(samples) < 2:
                                    samples.append(tok.decode(arr.tolist(), skip_special_tokens=False)[-400:])
                    if seen % 2000 == 0:
                        print(json.dumps({"seen": seen, "kept": len(lengths), "tokens": kept_tokens,
                                          "reasons": reasons}), flush=True)
                    if (probe and len(lengths) >= probe) or kept_tokens >= target:
                        break
    summary = {"seen": seen, "kept": len(lengths), "tokens": kept_tokens, "probe": bool(probe),
               "min": min(lengths) if lengths else 0,
               "p50": int(np.percentile(lengths, 50)) if lengths else 0,
               "p90": int(np.percentile(lengths, 90)) if lengths else 0,
               "max": max(lengths) if lengths else 0, "reasons": reasons, "samples": samples}
    (out_dir / "FETCH.json").write_text(json.dumps({k: v for k, v in summary.items() if k != "samples"}, indent=1))
    print(json.dumps(summary, indent=1), flush=True)


def _receipts(stage):
    return sorted((Path(stage) / "receipts").glob("*.json"), key=lambda p: int(p.stem))


def extract_kept(stage, out_dir):
    """Copy every 32K row except the three short filler sources into a flat store."""
    stage, out_dir = Path(stage), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dropped = {name: {"rows": 0, "tokens": 0} for name in DROP}
    kept = {"rows": 0, "tokens": 0}
    bad = 0
    offset = 0
    with open(out_dir / "kept.u16", "wb") as ids_out, open(out_dir / "kept.jsonl", "w") as index:
        for receipt_path in _receipts(stage):
            receipt = json.loads(receipt_path.read_text())
            if receipt["sequence_length"] != CAP:
                raise SystemExit(f"unexpected sequence length in {receipt_path.name}")
            payload = np.memmap(stage / "shards" / receipt["payload"]["uri"].rsplit("/", 1)[-1],
                                dtype="<u2", mode="r").reshape(-1, CAP)
            index_path = stage / "shards" / receipt["index"]["uri"].rsplit("/", 1)[-1]
            for seq, line in enumerate(open(index_path)):
                for seg in json.loads(line)["segments"]:
                    doc = seg["document"]
                    ids = payload[seq, seg["start"]:seg["end"]]
                    if doc["source"] in DROP:
                        dropped[doc["source"]]["rows"] += 1
                        dropped[doc["source"]]["tokens"] += int(ids.size)
                        continue
                    if int(ids[0]) != CONTRACT["bos"] or int(ids[-1]) != CONTRACT["eod"]:
                        bad += 1
                        continue
                    ids.tofile(ids_out)
                    index.write(json.dumps({"o": offset, "n": int(ids.size), "spans": seg["loss_spans"],
                                            "id": doc["id"], "lang": doc["lang"], "source": doc["source"],
                                            "mode": doc["mode"]}) + "\n")
                    offset += int(ids.size)
                    kept["rows"] += 1
                    kept["tokens"] += int(ids.size)
            del payload
            print(json.dumps({"receipt": receipt_path.name, "kept_tokens": kept["tokens"]}), flush=True)
    summary = {"kept": kept, "dropped": dropped, "bad_bounds": bad}
    (out_dir / "EXTRACT.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1), flush=True)
    for name, expect in EXPECT_DROP.items():
        got = dropped[name]["tokens"]
        if abs(got - expect) / expect > 0.01:
            raise SystemExit(f"{name}: dropped {got} tokens, plan says {expect}")
    if bad:
        raise SystemExit(f"{bad} kept rows do not run from BOS to the end token")
    return summary


def _catalog(path, ids_name):
    rows = [json.loads(line) for line in open(path)]
    for row in rows:
        row["file"] = ids_name
    return rows


def write_stage(kept_dir, new_dir, out, template_receipt):
    """Best-fit the kept rows and the new traces into a fresh 32K stage directory."""
    kept_dir, new_dir, out = Path(kept_dir), Path(new_dir), Path(out)
    if out.exists():
        raise SystemExit(f"{out} exists")
    rows = _catalog(kept_dir / "kept.jsonl", kept_dir / "kept.u16")
    rows += _catalog(new_dir / "index.jsonl", new_dir / "ids.u16")
    by_lang = {}
    for i, row in enumerate(rows):
        by_lang.setdefault(row["lang"], []).append(i)
    stores = {str(kept_dir / "kept.u16"): np.memmap(kept_dir / "kept.u16", dtype="<u2", mode="r"),
              str(new_dir / "ids.u16"): np.memmap(new_dir / "ids.u16", dtype="<u2", mode="r")}
    shards = out / "shards"
    receipts = out / "receipts"
    shards.mkdir(parents=True)
    receipts.mkdir()
    base = json.loads(Path(template_receipt).read_text())
    number = 0
    totals = {"sequences": 0, "tokens": 0, "loss": 0, "by_source": {}}
    for lang in sorted(by_lang):
        members = by_lang[lang]
        lengths = [rows[i]["n"] for i in members]
        bins = best_fit_decreasing(lengths, CAP)
        order = np.random.default_rng(int(hashlib.sha256(f"spark-sft-v1/longmath/{lang}".encode()).hexdigest()[:8], 16))
        bins = [bins[i] for i in order.permutation(len(bins))]
        for start in range(0, len(bins), SHARD_SEQUENCES):
            number += 1
            chunk = bins[start:start + SHARD_SEQUENCES]
            stem = f"part-{number:06d}"
            payload = np.full((len(chunk), CAP), CONTRACT["pad"], dtype="<u2")
            lines = []
            content = valid = used = 0
            for b, members_in_bin in enumerate(chunk):
                cursor, segments = 0, []
                for local in members_in_bin:
                    row = rows[members[local]]
                    ids = stores[str(row["file"])][row["o"]:row["o"] + row["n"]]
                    payload[b, cursor:cursor + row["n"]] = ids
                    spans = row["spans"]
                    segments.append({"start": cursor, "end": cursor + row["n"], "content_tokens": row["n"] - 2,
                                     "document_offset": 0, "document_end": True, "eod_input": True,
                                     "last_label": None, "loss_spans": spans, "synthetic_tokens": 0,
                                     "document": {"id": row["id"], "lang": row["lang"], "source": row["source"],
                                                  "mode": row["mode"]}})
                    loss = sum(hi - lo for lo, hi in spans)
                    valid += loss
                    cursor += row["n"]
                    item = totals["by_source"].setdefault(f"{row['lang']}/{row['source']}/{row['mode']}",
                                                         {"rows": 0, "tokens": 0, "loss": 0})
                    item["rows"] += 1
                    item["tokens"] += row["n"]
                    item["loss"] += loss
                lines.append(json.dumps({"segments": segments, "used_slots": cursor,
                                         "content_tokens": sum(s["content_tokens"] for s in segments),
                                         "valid_targets": sum(hi - lo for s in segments for lo, hi in s["loss_spans"]),
                                         "synthetic_tokens": 0}, separators=(",", ":")).encode() + b"\n")
                content += sum(s["content_tokens"] for s in segments)
                used += cursor
            files = {"payload": shards / f"{stem}.uint16", "index": shards / f"{stem}.segments.jsonl",
                     "index_offsets": shards / f"{stem}.offsets.uint64"}
            payload.tofile(files["payload"])
            files["index"].write_bytes(b"".join(lines))
            np.cumsum([0] + [len(line) for line in lines], dtype="<u8").tofile(files["index_offsets"])
            specs = {name: {"uri": f"file:///data/out/stage-32768/shards/{path.name}",
                            "sha256": file_sha(path), "bytes": path.stat().st_size}
                     for name, path in files.items()}
            receipt = {"schema": base["schema"], "sequence_length": CAP, "sequences": len(chunk),
                       "content_tokens": content, "valid_targets": valid, "used_slots": used,
                       "padding_slots": len(chunk) * CAP - used, "synthetic_tokens": 0,
                       "payload": specs["payload"], "index": specs["index"],
                       "cross_document_mask_required": True, "native_training_accepted": False,
                       "token_contract": CONTRACT, "index_offsets": specs["index_offsets"],
                       "index_offsets_bind_to_sha256": specs["index"]["sha256"],
                       "leaf": f"{lang}/sft", "stratum": f"{lang}/sft/stage-32768",
                       "tokenizer_sha256": base["tokenizer_sha256"],
                       "exclusions_sha256": base["exclusions_sha256"],
                       "plan_sha256": base["plan_sha256"], "source_order_seed": base["source_order_seed"],
                       "sft_stage": "stage-32768",
                       "long_math": {"replaced": sorted(DROP), "added": SOURCE}}
            (receipts / f"{number:06d}.json").write_text(json.dumps(receipt, indent=1))
            totals["sequences"] += len(chunk)
            totals["tokens"] += used
            totals["loss"] += valid
            # One decoded sequence per language, checked against the trainer's decoder.
            desc = json.loads(lines[0])
            decode(payload[0].astype(np.int64), desc)
            print(json.dumps({"shard": number, "lang": lang, "sequences": len(chunk)}), flush=True)
    (out / "READY").write_text(base["plan_sha256"] + "\n")
    (out / "LONGMATH.json").write_text(json.dumps(totals, indent=1))
    print(json.dumps({k: v for k, v in totals.items() if k != "by_source"}, indent=1), flush=True)


def swap(stage, built):
    stage, built = Path(stage), Path(built)
    run = stage.parent.parent / "runs" / "sft_v1_s32768_ce"
    if run.exists():
        raise SystemExit(f"{run} exists; the stage has started and will not be swapped")
    backup = stage.parent / "stage-32768-pre-longmath"
    if backup.exists():
        raise SystemExit(f"{backup} exists")
    if not (built / "READY").exists() or not (built / "LONGMATH.json").exists():
        raise SystemExit(f"{built} is incomplete")
    stage.rename(backup)
    built.rename(stage)
    print(json.dumps({"swapped": str(stage), "backup": str(backup)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("command", choices=("fetch", "extract", "write", "swap"))
    parser.add_argument("--template")
    parser.add_argument("--tokenizer")
    parser.add_argument("--out")
    parser.add_argument("--stage")
    parser.add_argument("--kept")
    parser.add_argument("--new")
    parser.add_argument("--built")
    parser.add_argument("--target", type=int, default=TARGET)
    parser.add_argument("--probe", type=int, default=0, help="stop after this many kept rows")
    args = parser.parse_args()
    if args.command == "fetch":
        render_rows(args.template, args.tokenizer, args.out, args.target, args.probe)
    elif args.command == "extract":
        extract_kept(args.stage, args.out)
    elif args.command == "write":
        write_stage(args.kept, args.new, args.out, _receipts(args.stage)[0])
    else:
        swap(args.stage, args.built)


if __name__ == "__main__":
    main()
