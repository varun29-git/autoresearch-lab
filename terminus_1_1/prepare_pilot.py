"""Bind a Terminus 1.1 draft campaign to an immediate bounded RFT pilot.

The reviewed 168-hour schedule starts with qualification and curation, so a
pilot that starts now must be placed inside the RFT window explicitly. This
tool edits only the execution block, then recomputes the immutable campaign
identity and config hash. It never launches training.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .campaign import write_atomic
from .policy import identity


def prepare(config_path, output_path, *, started_at=None, max_rft_updates=1,
            batch_records=1, max_rl_updates=0):
    config = json.loads(Path(config_path).read_text())
    execution = dict(config["execution"])
    execution["started_at"] = float(started_at if started_at is not None
                                    else time.time() - 19 * 3600)
    execution["max_rft_updates"] = int(max_rft_updates)
    execution["batch_records"] = int(batch_records)
    execution["max_rl_updates"] = int(max_rl_updates)
    config["execution"] = execution
    config["campaign_id"] = identity({key: config[key] for key in
        ("execution", "parent", "source", "data_root", "pinned_files")})
    config["config_sha256"] = identity({key: value for key, value in config.items()
                                        if key != "config_sha256"})
    write_atomic(output_path, config)
    return config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--started-at", type=float)
    parser.add_argument("--max-rft-updates", type=int, default=1)
    parser.add_argument("--batch-records", type=int, default=1)
    parser.add_argument("--max-rl-updates", type=int, default=0)
    args = parser.parse_args(argv)
    config = prepare(args.config, args.output, started_at=args.started_at,
                     max_rft_updates=args.max_rft_updates,
                     batch_records=args.batch_records,
                     max_rl_updates=args.max_rl_updates)
    print(json.dumps(dict(config=str(args.output),
                          campaign_id=config["campaign_id"],
                          config_sha256=config["config_sha256"],
                          started_at=config["execution"]["started_at"],
                          max_rft_updates=config["execution"]["max_rft_updates"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
