"""Run one Pilot 4 stage on one finished Exp2 run."""

import argparse
from dataclasses import asdict
from functools import partial
import json
import os
from pathlib import Path
import time

import flax.serialization
import jax
import numpy as np
from omegaconf import OmegaConf

from experiments.exp12.exp3_pilot3_load import file_sha256, load_parent
from experiments.exp12.exp3_pilot3_tests import Budget, code_commit, cpu_model, screen
from experiments.exp12.exp3_pilot4_refit import (
    STAGE_B,
    STAGE_C,
    UPDATES,
    stage_refit,
)
from experiments.exp12.exp3_pilot4_swap import STATES, stage_a
from experiments.exp12.precision import (
    configure_compilation_cache,
    set_matmul_precision,
)
from utils.atomic_io import atomic_write_bytes, atomic_write_text

STAGES = ("screen", "a", "b", "c")
HELDOUT = "official/raw_01000000/heldout.npz"
HELDOUT_KEYS = ("observation", "action", "reward", "terminated", "next_observation")


def load_heldout(run_dir):
    """The test trajectory collected by the run's own last checkpoint."""
    path = Path(run_dir) / HELDOUT
    recorded = json.loads((path.parent / "metrics.json").read_text())["heldout_sha256"]
    if file_sha256(path) != recorded:
        raise ValueError(f"{path} differs from the file the run evaluated")
    with np.load(path, allow_pickle=False) as data:
        return {name: np.asarray(data[name]) for name in HELDOUT_KEYS}


def main(arguments=None, budget=Budget(), updates=UPDATES, states=STATES):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--run-dir", type=Path, required=True, help="one Exp2 run")
    parser.add_argument("--exp2-commit", required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    args = parser.parse_args(arguments)
    out = args.results / args.run_dir.name
    source = {"pilot_commit": code_commit(), "exp2_commit": args.exp2_commit}
    settings = json.loads(
        json.dumps({**asdict(budget), "refit_updates": updates, "states": states})
    )

    def finished(stage):
        path = out / f"{stage}.json"
        if not path.is_file():
            return None
        record = json.loads(path.read_text())
        if record["source"] != source or record["budget"] != settings:
            raise ValueError(f"{path} was written by another commit or budget")
        return record

    if finished(args.stage):
        print(f"{out.name} {args.stage}: already finished", flush=True)
        return
    if args.stage != "screen":
        screened = finished("screen")
        if screened is None:
            raise ValueError("run the screen stage first")
        if not screened["result"]["usable"]:
            raise ValueError("no better than random: replace with the next seed")
        # Another CPU rounds differently and arm 0 would miss its check.
        if screened["runtime"]["cpu"] != cpu_model():
            raise ValueError(
                f"screened on {screened['runtime']['cpu']}, this is {cpu_model()}"
            )

    set_matmul_precision()
    configure_compilation_cache()
    began = time.monotonic()
    parent = load_parent(args.run_dir, args.exp2_commit)
    if args.stage == "screen":
        result = screen(parent, args.workers, budget)
    elif args.stage == "a":
        result = stage_a(parent, args.workers, budget, states)
    else:
        shapes = STAGE_B if args.stage == "b" else STAGE_C
        refit = partial(stage_refit, parent, shapes, load_heldout(args.run_dir))
        result, params = refit(args.workers, budget, updates, states)
        atomic_write_bytes(
            out / f"critics_{args.stage}.msgpack",
            flax.serialization.to_bytes(params),
        )
    record = {
        "stage": args.stage,
        "identity": parent.identity,
        "source": source,
        "budget": settings,
        "provenance": parent.provenance,
        "config": OmegaConf.to_container(parent.cfg, resolve=True),
        "runtime": {
            "device": jax.devices()[0].device_kind,
            "cpu": cpu_model(),
            "node": os.environ.get("NODE_NAME") or os.uname().nodename,
            "jax": jax.__version__,
            "seconds": time.monotonic() - began,
        },
        "result": result,
    }
    text = json.dumps(record, indent=1, allow_nan=False)
    atomic_write_text(out / f"{args.stage}.json", text + "\n")
    print(f"{out.name} {args.stage}: {record['runtime']}", flush=True)


if __name__ == "__main__":
    main()
