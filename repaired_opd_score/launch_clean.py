"""Launch the immutable clean paired A/B campaign on A10G instances.

Uses the verified model artifacts and runner infrastructure from
``launch_repaired.py`` but a separate S3 prefix and deployment record so no
legacy artifact can be confused with a clean result.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from repaired_opd_score import launch_repaired as L  # noqa: E402

CLEAN_PREFIX = "scratch/repaired-opd-ab-20261207"
DEPLOYMENT = Path(__file__).resolve().parent / "clean_deployments.json"
L.OUT_PREFIX = CLEAN_PREFIX


def specs() -> list[dict]:
    """Tier 1: paired mechanism/retention runs; six A10G slots per wave."""
    out = []
    for model in ("release", "baseline"):
        out.append(dict(
            tag=f"ab-math500-{model}", suite="clean", model=model,
            cap=L.CONTEXT_MATH,
            env={"CLEAN_TASK": "math500", "CLEAN_CAP": str(L.CONTEXT_MATH),
                 "CLEAN_SAMPLES": "1", "CLEAN_TEMPERATURE": "0", "CLEAN_TOP_P": "1"},
        ))
        out.append(dict(
            tag=f"ab-gsm8k-{model}", suite="clean", model=model,
            cap=L.CONTEXT_SHORT,
            env={"CLEAN_TASK": "gsm8k", "CLEAN_CAP": str(L.CONTEXT_SHORT),
                 "CLEAN_SAMPLES": "1", "CLEAN_TEMPERATURE": "0", "CLEAN_TOP_P": "1"},
        ))
        out.append(dict(
            tag=f"ab-ifbench-{model}", suite="clean", model=model,
            cap=L.CONTEXT_SHORT,
            env={"CLEAN_TASK": "ifbench", "CLEAN_CAP": str(L.CONTEXT_SHORT),
                 "CLEAN_SAMPLES": "1", "CLEAN_TEMPERATURE": "0", "CLEAN_TOP_P": "1",
                 "NEED_IFBENCH": "1", "IFBENCH_ROOT": "/root/w/IFBench"},
        ))
        out.append(dict(
            tag=f"ab-ifeval-{model}", suite="clean", model=model,
            cap=L.CONTEXT_SHORT,
            env={"CLEAN_TASK": "ifeval", "CLEAN_CAP": str(L.CONTEXT_SHORT),
                 "CLEAN_SAMPLES": "1", "CLEAN_TEMPERATURE": "0", "CLEAN_TOP_P": "1"},
        ))
        out.append(dict(
            tag=f"ab-sampled-math-{model}", suite="clean", model=model,
            cap=L.CONTEXT_SHORT,
            env={"CLEAN_TASK": "math500", "CLEAN_CAP": str(L.CONTEXT_SHORT),
                 "CLEAN_LIMIT": "100", "CLEAN_SAMPLES": "4",
                 "CLEAN_TEMPERATURE": "1", "CLEAN_TOP_P": "0.95", "CLEAN_SEED": "1234"},
        ))
    for model in ("release", "baseline"):
        out.append(dict(
            tag=f"ab-bfcl-{model}", suite="clean_bfcl", model=model,
            cap=L.CONTEXT_SHORT,
            env={"BFCL_CATEGORIES": "multiple,parallel,irrelevance",
                 "CLEAN_CAP": str(L.CONTEXT_SHORT)},
        ))
    for model in ("release", "baseline"):
        for task in ("milu", "arc_indic", "belebele_indic"):
            out.append(dict(
                tag=f"ab-{task}-{model}-a", suite="clean_indic", model=model,
                langs="hi,bn,ta,te", cap=L.CONTEXT_SHORT,
                env={"INDIC_TASK": task, "CLEAN_CAP": str(L.CONTEXT_SHORT)},
            ))
            out.append(dict(
                tag=f"ab-{task}-{model}-b", suite="clean_indic", model=model,
                langs="mr,gu,kn", cap=L.CONTEXT_SHORT,
                env={"INDIC_TASK": task, "CLEAN_CAP": str(L.CONTEXT_SHORT)},
            ))
    return out


def main() -> None:
    global DEPLOYMENT
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    launch = sub.add_parser("launch")
    launch.add_argument("--only")
    launch.add_argument("--slots", type=int, default=0)
    sub.add_parser("status")
    args = parser.parse_args()

    aws = L.session()
    s3, s3src, ec2 = aws.client("s3"), aws.client("s3"), aws.client("ec2")

    if args.command == "launch":
        code_keys, plugin_key = L.prepare(s3, s3src)
        selected = specs()
        if args.only:
            wanted = set(args.only.split(","))
            selected = [s for s in selected if s["tag"] in wanted]
        if args.slots:
            selected = selected[:args.slots]
        records, errors = [], []
        for spec in selected:
            try:
                records.append(L.launch(spec, s3, s3src, ec2,
                                        code_keys[spec["cap"]], plugin_key,
                                        "scratch/eval-hf-token"))
            except Exception as error:
                errors.append(str(error))
                print(json.dumps({"failed": spec["tag"], "error": str(error)}), flush=True)
        existing = json.loads(DEPLOYMENT.read_text()) if DEPLOYMENT.exists() else {"launches": []}
        existing["launches"] = sorted(existing.get("launches", []) + records,
                                      key=lambda r: r["tag"])
        existing["errors"] = errors
        existing["updated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        DEPLOYMENT.write_text(json.dumps(existing, indent=2))
        print(json.dumps({"launch_complete": len(records), "errors": errors}, indent=2))
        if errors:
            raise SystemExit(1)
    elif args.command == "status":
        response = ec2.describe_instances(Filters=[
            {"Name": "tag:purpose",
             "Values": ["user-authorized repaired-OPD vLLM scoring; AWS A10G only"]}])
        instances = []
        for reservation in response["Reservations"]:
            for instance in reservation["Instances"]:
                tags = {t["Key"]: t["Value"] for t in instance.get("Tags", [])}
                prefix = tags.get("ci1-repaired-prefix", "")
                if prefix.startswith(CLEAN_PREFIX) and instance["State"]["Name"] in {"pending", "running"}:
                    instances.append({
                        "id": instance["InstanceId"], "tag": tags.get("ci1-repaired-suite"),
                        "state": instance["State"]["Name"], "type": instance["InstanceType"],
                        "launched": instance["LaunchTime"].isoformat(),
                    })
        print(json.dumps({"instances": sorted(instances, key=lambda x: x["tag"]),
                          "prefix": CLEAN_PREFIX}, indent=2))


if __name__ == "__main__":
    main()
