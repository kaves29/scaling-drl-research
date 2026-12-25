"""Turn Pilot 3 result files into the pre-registered decision."""

import argparse
import json
from pathlib import Path

import numpy as np

from utils.atomic_io import atomic_write_text

ENVIRONMENTS = ("dog-run", "humanoid-run", "myo-key-turn", "myo-pen-twirl")
STAGE1_ENVIRONMENTS = ENVIRONMENTS[:2]
# parents: (10-of-12 lines, 9-of-12 lines), each environment always 4 of 6
LINES = {12: (10, 9), 24: (20, 18)}
PER_ENVIRONMENT = 4


def _check_parents(rows, environments):
    count = 6 * len(environments)
    keys = {(r["environment"], r["seed"], r["reference_regime"]) for r in rows}
    per_seed = [k[:2] for k in keys]
    complete = (
        len(rows) == len(keys) == count
        and all(sum(k[0] == e for k in keys) == 6 for e in environments)
        and all(per_seed.count(pair) == 2 for pair in per_seed)
    )
    if not complete:
        raise ValueError(
            f"this decision needs all {count} parents: three seeds and both "
            f"references for {environments}; got {len(rows)} rows"
        )
    numbers = [
        x
        for r in rows
        for x in (r["real_gain"], *r["claim"].values(), *r["spread"].values())
        + ((r["check"], *r["arms"]) if r["arms"] else ())
    ]
    if not np.all(np.isfinite(numbers)):
        raise ValueError("nonfinite result")


def _test_a(rows):
    many, most = LINES[len(rows)]
    clear = np.array([r["clear"] for r in rows])  # an unclear real gain is a fail
    small, large = (np.array([r["claim"][k] for r in rows]) for k in ("small", "large"))
    scale_small, scale_large = (
        np.array([r["spread"][k] for r in rows]) for k in ("small", "large")
    )
    real = np.array([r["real_gain"] for r in rows])
    environment = np.array([r["environment"] for r in rows])
    below = clear & (large < small)
    # A ratio to a claim of zero or less means nothing, so it counts as a fail.
    usable = clear & (small > 0)
    ratio = np.where(usable, large / np.where(usable, small, 1.0), np.inf)
    scaled = clear & (large / scale_large < small / scale_small)
    values = {
        "large_claim_below_small": int(below.sum()),
        "median_claim_ratio": float(np.median(ratio)),
        "large_claim_below_real": int((clear & (large < real)).sum()),
        "direction_after_spread_scaling": int(scaled.sum()),
        "each_environment": {
            str(e): int(below[environment == e].sum()) for e in np.unique(environment)
        },
    }
    lines = {
        "large_claim_below_small": values["large_claim_below_small"] >= many,
        "median_claim_ratio": values["median_claim_ratio"] <= 0.8,
        "large_claim_below_real": values["large_claim_below_real"] >= many,
        "direction_after_spread_scaling": values["direction_after_spread_scaling"]
        >= most,
        "each_environment": min(values["each_environment"].values()) >= PER_ENVIRONMENT,
    }
    return lines, values


def _bootstrap_lower(rows, shares):
    """Lower end of the 90% interval, resampling environment-seed pairs."""
    pairs = {}
    for row, share in zip(rows, shares):
        pairs.setdefault((row["environment"], row["seed"]), []).append(share)
    pairs = np.array([pairs[key] for key in sorted(pairs)])
    draws = np.random.default_rng(0).integers(0, len(pairs), (10_000, len(pairs)))
    medians = np.median(pairs[draws].reshape(len(draws), -1), axis=1)
    return float(np.quantile(medians, 0.05, method="lower"))


def _test_b(rows):
    many, _ = LINES[len(rows)]
    arms = np.array([r["arms"] for r in rows], float).T
    check = np.array([r["check"] for r in rows])
    gap = arms[1] - arms[2]
    harmed = gap > 0
    safe = np.where(harmed, gap, 1.0)
    # Without a gap there is no harm to explain, so the parent counts as a fail.
    share = ((arms[1] - arms[4]) + (arms[3] - arms[2])) / (2 * safe)
    share = np.where(harmed, share, -np.inf)
    closed = np.where(harmed, (arms[5] - arms[2]) / safe, np.inf)
    drift = np.abs(arms[0] - check) / np.abs(check)
    values = {
        "largest_drift": float(drift.max()),
        "large_arm_below_small": int(harmed.sum()),
        "median_gap": float(np.median(gap / np.abs(arms[1]))),
        "median_brake_share": float(np.median(share)),
        "brake_share_lower_bound": _bootstrap_lower(rows, share),
        "brake_share_positive": int((share > 0).sum()),
        "arm5_median_gap_closed": float(np.median(closed)),
    }
    validity = {
        "arm0_matches_check": values["largest_drift"] <= 0.05,
        "large_arm_below_small": values["large_arm_below_small"] >= many,
        "median_gap": values["median_gap"] >= 0.10,
    }
    lines = {
        "median_brake_share": values["median_brake_share"] >= 0.50,
        "brake_share_lower_bound": values["brake_share_lower_bound"] > 0.25,
        "brake_share_positive": values["brake_share_positive"] >= many,
        "arm5_closes_less_than_half": values["arm5_median_gap_closed"] < 0.5,
    }
    return validity, lines, values


def _finite(value):
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    return value if np.isfinite(value) else None


def _report(rows, environments):
    _check_parents(rows, environments)
    if any(r["arms"] is None for r in rows):
        raise ValueError("this decision needs Test B for every parent")
    a_lines, a_values = _test_a(rows)
    validity, b_lines, b_values = _test_b(rows)
    return {
        "parents": len(rows),
        "validity": validity,
        "lines": {**a_lines, **b_lines},
        "values": _finite({**a_values, **b_values}),
    }


def gates(rows):
    """The final decision, from all 24 parents only."""
    report = _report(rows, ENVIRONMENTS)
    if not all(report["validity"].values()):
        decision = "INCONCLUSIVE"
    else:
        decision = "GO" if all(report["lines"].values()) else "NO-GO"
    return {"stage": "FINAL", "decision": decision, **report}


def stage1(rows):
    """The owner's stage rule for the 12 locomotion parents. Never a GO."""
    if any(r["arms"] is None for r in rows):
        _check_parents(rows, STAGE1_ENVIRONMENTS)
        lines, values = _test_a(rows)
        report = {"parents": len(rows), "lines": lines, "values": _finite(values)}
        if values["large_claim_below_small"] >= 8:
            decision, action = "PENDING", "Run Test B on the 12 stage-1 parents"
        else:
            decision, action = "NO SIGNAL", "Stop"
    else:
        report = _report(rows, STAGE1_ENVIRONMENTS)
        values = report["values"]
        share = values["median_brake_share"]
        if not all(report["validity"].values()):
            decision, action = "INCONCLUSIVE", "Take the failed check to the owner"
        elif all(report["lines"].values()):
            decision, action = "CLEAR PASS", "Run stage 2 as parents become ready"
        elif (
            values["large_claim_below_small"] >= 8
            and share is not None
            and share > 0.25
        ):
            decision = "PARTLY THERE"
            action = "Wait for all 12 stage-2 parents, run them, then decide"
        else:
            decision, action = "NO SIGNAL", "Stop"
    return {
        "stage": "INTERIM stage 1, not a GO or NO-GO",
        "decision": decision,
        "action": action,
        **report,
    }


def read_rows(results, environments):
    """One row per parent directory; refuses results of mixed code or settings."""
    rows, sources = [], set()
    for directory in sorted(Path(results).iterdir()):
        if not (directory / "a.json").is_file():
            continue
        parts = {
            stage: json.loads((directory / f"{stage}.json").read_text())
            for stage in ("screen", "a", "b")
            if (directory / f"{stage}.json").is_file()
        }
        identity = parts["a"]["identity"]
        if identity["environment"] not in environments:
            continue
        for part in parts.values():
            if any(part[k] != parts["a"][k] for k in ("identity", "provenance")):
                raise ValueError(f"{directory.name}: files from different parents")
            sources.add(json.dumps([part["source"], part["budget"]], sort_keys=True))
        if not parts["screen"]["result"]["usable"]:
            raise ValueError(f"{directory.name}: replaced by the screen, remove it")
        a = parts["a"]["result"]
        returns = parts["b"]["result"]["returns"] if "b" in parts else None
        noisy = parts["screen"]["result"]["returns"]["parent_noisy"]
        rows.append(
            {
                **identity,
                "clear": a["clear"],
                "real_gain": a["real_gain"]["0.5"]["gain"],
                "claim": a["claimed_gain"]["0.5"],
                "spread": a["spread"],
                "check": float(np.mean(noisy)),
                "arms": returns
                and [float(np.mean(returns[f"arm{i}_noisy"])) for i in range(6)],
            }
        )
    if len(sources) > 1:
        raise ValueError("results come from different code commits or settings")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--stage", choices=("1", "final"), required=True)
    args = parser.parse_args()
    if args.stage == "1":
        result = stage1(read_rows(args.results, STAGE1_ENVIRONMENTS))
    else:
        result = gates(read_rows(args.results, ENVIRONMENTS))
    text = json.dumps(result, indent=2, allow_nan=False)
    atomic_write_text(args.results / f"decision_stage_{args.stage}.json", text + "\n")
    print(text)


if __name__ == "__main__":
    main()
