"""Offline campaign preparation and evidence-bound native preflight.

This module never launches a VM, teacher, paid API, or training process.
Qualification records externally supplied evidence; only a human may execute a
separately authorized training entry point.
"""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import math
import os
import shutil

from .policy import RECIPE, identity, validate_recipe

PHASES = (
    ("qualification", 0, 4),
    ("open_trajectory_curation", 4, 18),
    ("rft_bootstrap", 18, 38),
    ("matched_rl_pilot", 38, 54),
    ("selected_joint_learning", 54, 122),
    ("closure_consolidation", 122, 142),
    ("final_evaluation", 142, 168),
)


def external_path(value, name, repository_root):
    root = Path(repository_root).resolve()
    path = Path(value).expanduser().resolve()
    if path == root or root in path.parents:
        raise ValueError(name + " must be outside the repository")
    return path


def phase_schedule(start_epoch):
    if isinstance(start_epoch, bool) or not isinstance(start_epoch, (int, float)) or not math.isfinite(start_epoch) or start_epoch < 0:
        raise ValueError("valid campaign start epoch required")
    end = float(start_epoch) + 168 * 3600
    return [dict(name=name, start=float(start_epoch) + lo * 3600,
                 end=float(start_epoch) + hi * 3600)
            for name, lo, hi in PHASES] + [dict(name="hard_deadline", start=end, end=end)]


def validate_phase_schedule(schedule, *, now=None):
    if not schedule or schedule[-1].get("name") != "hard_deadline":
        raise ValueError("hard deadline missing")
    expected = phase_schedule(schedule[0].get("start")) if schedule else None
    if schedule != expected:
        raise ValueError("phase names, boundaries, or deadline differ from the reviewed schedule")
    if now is not None and (not isinstance(now, (int, float)) or not math.isfinite(now)
                            or schedule[-1]["end"] <= now):
        raise ValueError("campaign deadline has passed or current time is invalid")
    return schedule


def write_atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as target:
        json.dump(value, target, ensure_ascii=False, indent=2, allow_nan=False)
        target.write("\n")
        target.flush()
        os.fsync(target.fileno())
    os.replace(temporary, path)
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def prepare(args):
    root = external_path(args.root, "campaign output", args.repository)
    source = Path(args.source).resolve()
    validate_recipe(RECIPE)
    execution = dict(RECIPE, init=args.init, weights=args.weights,
        tokenizer=args.tokenizer, output=str(root / "run"),
        peak_lr=RECIPE["learning_rate"])
    config = dict(schema="terminus_1_1_campaign_v1", execution=execution,
                  parent=dict(init=args.init, weights=args.weights,
                              tokenizer=args.tokenizer, template=args.template),
                  source=str(source), output=str(root / "run"),
                  data_root=str(external_path(args.data, "data root", args.repository)),
                  launched=False, native_qualification=False, human_authorized=False,
                  external_teacher=False)
    source_files = [Path(args.init) / name for name in
                    ("config.json", "tokenizer.json", "chat_template.jinja")]
    source_files += sorted((source / "terminus_1_1").rglob("*.py"))
    source_files += [Path(args.weights)]
    missing = [str(path) for path in source_files if not path.is_file()]
    if missing:
        raise ValueError("campaign inputs missing: " + repr(missing[:5]))
    config["pinned_files"] = {str(path): file_sha256(path) for path in source_files}
    config["campaign_id"] = identity({key: config[key] for key in
        ("execution", "parent", "source", "data_root", "pinned_files")})
    config["config_sha256"] = identity(config)
    write_atomic(root / "config.draft.json", config)
    result = dict(schema="terminus_1_1_preparation_v1", prepared=True, launched=False,
                  config=str(root / "config.draft.json"), config_sha256=config["config_sha256"],
                  requires_native_qualification=True, requires_human_launch=True,
                  no_paid_teacher=True, no_h100=True,
                  data_root=config["data_root"], source=str(source),
                  warnings=["MI300X throughput and model quality are unmeasured.",
                            "All generated data/checkpoints/receipts remain outside Git."])
    write_atomic(root / "preparation.json", result)
    print(json.dumps(result))
    return result


def check_pinned(config):
    for path, expected in config["pinned_files"].items():
        if file_sha256(path) != expected:
            raise ValueError("pinned input changed: " + path)


def _exact_bool(value, name):
    if type(value) is not bool:
        raise ValueError("exact boolean required: " + name)
    return value


def validate_native_receipt(proof, config):
    required = {"schema", "campaign_id", "passed", "world", "backend",
                "devices", "peak_reserved_gib", "seconds", "resume_exact",
                "assistant_masks_exact", "snapshot_replay_exact"}
    if not isinstance(proof, dict) or set(proof) != required:
        raise ValueError("native receipt must have exactly the reviewed evidence fields")
    if proof["schema"] != "terminus_1_1_native_receipt_v1" or proof["campaign_id"] != config["campaign_id"]:
        raise ValueError("native receipt is not bound to this campaign")
    for key in ("passed", "resume_exact", "assistant_masks_exact", "snapshot_replay_exact"):
        if not _exact_bool(proof[key], key) or not proof[key]:
            raise ValueError("native acceptance failed: " + key)
    if type(proof["world"]) is not int or proof["world"] != 2 or proof["backend"] != "rccl":
        raise ValueError("native two-rank ROCm/RCCL acceptance required")
    devices = proof["devices"]
    if not isinstance(devices, list) or len(devices) != 2 or any(not isinstance(device, str) for device in devices):
        raise ValueError("two explicit native device identities required")
    if any("mi300" not in device.casefold() or "h100" in device.casefold() for device in devices):
        raise ValueError("native receipt must identify MI300X devices; H100 is prohibited")
    for key in ("peak_reserved_gib", "seconds"):
        value = proof[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError("finite positive native measurement required: " + key)
    return proof


def execution_config(config):
    """Return a flat immutable execution view; drafts remain non-executable."""
    if not isinstance(config, dict) or config.get("schema") != "terminus_1_1_campaign_v1":
        raise ValueError("versioned campaign config required")
    if identity({key: value for key, value in config.items() if key != "config_sha256"}) != config.get("config_sha256"):
        raise ValueError("campaign config hash mismatch")
    expected_id = identity({key: config[key] for key in
        ("execution", "parent", "source", "data_root", "pinned_files")})
    if config.get("campaign_id") != expected_id:
        raise ValueError("immutable campaign identity changed")
    if type(config.get("native_qualification")) is not bool or type(config.get("human_authorized")) is not bool:
        raise ValueError("authorization flags must be exact booleans")
    evidence = config.get("native_qualification_evidence")
    if not isinstance(evidence, dict) or set(evidence) != {"path", "sha256"}:
        raise ValueError("native qualification evidence missing")
    if file_sha256(evidence["path"]) != evidence["sha256"]:
        raise ValueError("native receipt changed after qualification")
    proof = json.loads(Path(evidence["path"]).read_text())
    validate_native_receipt(proof, config)
    check_pinned(config)
    result = dict(config["execution"])
    result.update(native_qualification=config["native_qualification"],
                  human_authorized=config["human_authorized"],
                  external_teacher=config["external_teacher"],
                  campaign_id=config["campaign_id"],
                  config_sha256=config["config_sha256"])
    return result


def verify_authorized_execution(config):
    """Check every gate before importing torch or allocating native memory."""
    if config.get("config_sha256") is None:
        raise ValueError("only a hash-bound prepared campaign can execute")
    if config.get("native_qualification") is not True:
        raise ValueError("native MI300X qualification required")
    if config.get("human_authorized") is not True:
        raise ValueError("explicit human launch authorization required")
    if config.get("external_teacher") is not False or config.get("allow_h100") is not False:
        raise ValueError("external teacher and H100 are prohibited")
    if config.get("world_size") != 2:
        raise ValueError("two declared MI300X ranks required")
    build_args = __import__("terminus_1_1.train_rft", fromlist=["build_args"]).build_args
    build_args(config)
    return True


def qualify(args):
    """Record real native evidence and authorization; never launch training."""
    config = json.loads(Path(args.config).read_text())
    check_pinned(config)
    if config["launched"] or config["native_qualification"] or config["human_authorized"]:
        raise ValueError("only an unqualified draft can be qualified")
    if not args.native_receipt:
        raise ValueError("a real native acceptance receipt is required")
    proof = json.loads(Path(args.native_receipt).read_text())
    validate_native_receipt(proof, config)
    if not args.human_authorized:
        raise ValueError("explicit human campaign authorization is required")
    config["native_qualification_evidence"] = dict(path=str(Path(args.native_receipt).resolve()),
                                                   sha256=file_sha256(args.native_receipt))
    config["native_qualification"] = True
    config["human_authorized"] = True
    config["launched"] = False
    config["config_sha256"] = identity({key: value for key, value in config.items() if key != "config_sha256"})
    destination = Path(args.config).with_name("config.qualified.json")
    execution_config(config)
    write_atomic(destination, config)
    result = dict(prepared_to_launch=True, launched=False,
                  native_qualification_recorded=True,
                  human_launch_still_required=True, config=str(destination),
                  config_sha256=config["config_sha256"])
    print(json.dumps(result))
    return result


def status(args):
    config = json.loads(Path(args.config).read_text())
    output = Path(config["output"])
    events = []
    path = output / "events.jsonl"
    if path.exists():
        for line in path.open():
            event = json.loads(line)
            if event.get("schema") != "terminus_1_1_event_v1" or event.get("config_sha256") != config["config_sha256"]:
                raise ValueError("event is not bound to this campaign")
            events.append(event)
    updates = [event for event in events if event.get("event") == "update"]
    checkpoints = [event for event in events if event.get("event") == "checkpoint"]
    evaluations = [event for event in events if event.get("event") == "evaluation"]
    result = dict(controller_launched=bool(config.get("launched")),
                  observed_training_activity=bool(updates), updates=len(updates),
                  last_update=updates[-1] if updates else None,
                  last_checkpoint=checkpoints[-1] if checkpoints else None,
                  last_evaluation=evaluations[-1] if evaluations else None,
                  completed=any(event.get("event") == "end" and event.get("status") == "completed" for event in events),
                  native_qualification=config.get("native_qualification", False))
    print(json.dumps(result, indent=2))
    return result


def disk_admission(output, *, reserve_bytes=0, estimated_bytes=0):
    usage = shutil.disk_usage(output)
    if (any(isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0
            for value in (reserve_bytes, estimated_bytes))
            or usage.free < reserve_bytes + estimated_bytes):
        raise ValueError("insufficient free space for campaign/checkpoint reserve")
    return dict(free=usage.free, reserve=reserve_bytes, estimate=estimated_bytes)


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("prepare", "qualify", "status"):
        item = sub.add_parser(name)
        item.add_argument("--config", required=name != "prepare")
        if name == "prepare":
            for argument in ("root", "source", "repository", "init", "weights", "tokenizer", "template", "data"):
                item.add_argument("--" + argument, required=True)
        elif name == "qualify":
            item.add_argument("--native-receipt", required=True)
            item.add_argument("--human-authorized", action="store_true")
        else:
            item.add_argument("--native-receipt")
    args = parser.parse_args(argv)
    if args.action == "prepare":
        return prepare(args)
    if args.action == "qualify":
        return qualify(args)
    return status(args)


if __name__ == "__main__":
    main()
