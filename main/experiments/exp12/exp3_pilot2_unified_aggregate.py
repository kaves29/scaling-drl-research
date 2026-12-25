"""Aggregate paired return-marker contrasts without pseudoreplicating seeds."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, stdev

from .exp3_pilot2_design import BRANCHES, RETURN_MARKERS
from .exp3_pilot2_unified_contract import PARENTS, SEEDS, REGIMES, assay_positions
from .exp3_pilot2_journal import BranchJournal
from utils.atomic_io import atomic_write_text

NAMES = {"-".join(map(str, b)) for b in BRANCHES}


def sample_stats(values):
    valid = [x for x in values if x is not None]
    return dict(n=len(valid), expected_n=len(values), mean=mean(valid) if valid else None,
                sd=stdev(valid) if len(valid) > 1 else None)


def paired_contrasts(values):
    """Compute within-parent differences before any across-seed aggregation."""
    def diff(left, right):
        a, b = values[left], values[right]
        return a - b if a is not None and b is not None else None
    out = {}
    for pilot, mode, rule in sorted({(p, m, str(r)) for p, _, m, r in BRANCHES}):
        out[f"{pilot}/{mode}/{rule}/large-minus-small"] = diff(
            f"{pilot}-large-{mode}-{rule}", f"{pilot}-small-{mode}-{rule}")
    for size in REGIMES:
        out[f"B/{size}/learning-minus-frozen"] = diff(
            f"B-{size}-learning-stock", f"B-{size}-frozen-stock")
        out[f"C/{size}/learning-minus-frozen"] = diff(
            f"C-{size}-learning-matched", f"C-{size}-frozen-matched")
        for cap in ("0.003", "0.01"):
            out[f"A/{size}/{cap}/cap-minus-stock"] = diff(
                f"A-{size}-learning-{cap}", f"B-{size}-learning-stock")
        for mode in ("learning", "frozen"):
            out[f"C/{size}/{mode}/matched-minus-stock"] = diff(
                f"C-{size}-{mode}-matched", f"B-{size}-{mode}-stock")
    return out


def checkpoint_markers(directory, parent, index, pool_binding):
    values = {marker: {} for marker in RETURN_MARKERS}
    common = None
    for pointer in sorted(Path(directory).glob("*/LATEST.json")):
        binding = json.loads(pointer.read_text())["binding"]
        if (binding.get("protocol") != pool_binding["protocol"] or binding["parent"] != parent or
                binding["checkpoint_index"] != index or
                binding["source_commit"] != pool_binding["source_commit"]):
            raise ValueError("incompatible branch journal")
        axes = {k: binding[k] for k in ("offline_critic_updates", "critic_update_budget",
                                       "normalized_progress", "checkpoint_sha256")}
        if common is None:
            common = axes
        elif common != axes:
            raise ValueError("checkpoint branches have different parent state")
        journal = BranchJournal(pointer.parent, binding)
        state = journal.restore()
        if not state or not state["complete"] or max(b["raw"] for b in state["branches"]) != binding["horizon"]:
            raise ValueError("incomplete checkpoint branch")
        for row in journal.rows():
            if "return_marker" not in row:
                continue
            # A matched member that ends short of the horizon reports its final marker there.
            raw = binding["horizon"] if row.get("pair_end") else row["raw_steps"]
            branch = row["branch"]
            if raw not in values or branch in values[raw]:
                raise ValueError("unexpected or duplicated return marker")
            values[raw][branch] = row["return_marker"]
    if any(set(v) != NAMES for v in values.values()) or common is None:
        raise ValueError("missing return-marker branch")
    return common, values


def collect(pool):
    pool = Path(pool)
    binding = json.loads((pool / "POOL.json").read_text())
    positions = assay_positions(binding.get("protocol"))
    records = []
    for env, seed, regime in PARENTS:
        directory = pool / f"{env}_seed{seed}_reference_{regime}"
        done = json.loads((directory / "DONE.json").read_text())
        parent = done.pop("parent")
        if done != binding or (parent["environment"], parent["seed"], parent["architecture"]) != (
                env, seed, {"small": "D2W512", "large": "D4W1536"}[regime]):
            raise ValueError("wrong completed-parent identity")
        found = sorted(int(p.name[11:13]) for p in directory.glob("checkpoint-*-u*"))
        if found != list(positions):
            raise ValueError("assay directories differ from the protocol schedule")
        for index in positions:
            matches = list(directory.glob(f"checkpoint-{index:02d}-u*"))
            if len(matches) != 1:
                raise ValueError("missing or duplicate checkpoint")
            axes, markers = checkpoint_markers(matches[0], parent, index, binding)
            for raw, branch_records in markers.items():
                values = {name: record["mean_episode_return"] for name, record in branch_records.items()}
                records.append(dict(environment=env, seed=seed, reference_regime=regime,
                                    checkpoint_index=index, branch_raw_steps=raw, **axes,
                                    branches=branch_records, contrasts=paired_contrasts(values)))
    return binding, records


def aggregate(records):
    """Combined regime: first average regimes within seed, then calculate seed SD."""
    groups = defaultdict(dict)
    for row in records:
        metrics = {f"branch/{k}": v["mean_episode_return"] for k, v in row["branches"].items()}
        metrics.update({f"contrast/{k}": v for k, v in row["contrasts"].items()})
        for metric, val in metrics.items():
            key = (row["environment"], row["checkpoint_index"], row["branch_raw_steps"], metric)
            identity = (row["seed"], row["reference_regime"])
            if identity in groups[key]:
                raise ValueError("duplicate seed/reference stratum")
            groups[key][identity] = val
    out = []
    for (env, index, raw, metric), values in sorted(groups.items()):
        if set(values) != {(s, r) for s in SEEDS for r in REGIMES}:
            raise ValueError("incomplete matched seed/reference population")
        for regime in (*REGIMES, "combined"):
            if regime == "combined":
                per_seed = [mean([values[s, r] for r in REGIMES])
                            if all(values[s, r] is not None for r in REGIMES) else None for s in SEEDS]
            else:
                per_seed = [values[s, regime] for s in SEEDS]
            out.append(dict(environment=env, checkpoint_index=index, branch_raw_steps=raw,
                            metric=metric, reference_regime=regime,
                            seed_values=dict(zip(map(str, SEEDS), per_seed)), **sample_stats(per_seed)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    binding, records = collect(args.pool)
    result = dict(binding=binding, primary_marker=RETURN_MARKERS[-1],
                  individual=records, aggregated=aggregate(records))
    atomic_write_text(args.output, json.dumps(result, allow_nan=False, sort_keys=True))
    print("AGGREGATION_COMPLETE", len(records), len(result["aggregated"]), flush=True)


if __name__ == "__main__":
    main()
