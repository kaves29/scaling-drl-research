"""EXPLORATORY readout of Pilot 4, written after stage A was seen. It decides nothing.

The frozen rules stay in exp3_pilot4_gates.py. Two things differ here:
- Scores are (return - random) / (parent - random), both from the parent's screen, instead of
  return / return of arm 1 (or S), which explodes when that return is near zero (hand tasks).
- Any subset of parents can be read. A unit still needs both references; others are listed as dropped.

Stage a with --pilot3-results also compares arms 1-4 with Pilot 3 episode by episode. Drift within about
2 standard errors, with an identical arm 0, points to rounding in the actor updates, not to a fault.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.exp12.exp3_pilot3_gates import _finite
from experiments.exp12.exp3_pilot4_gates import SHAPLEY, _load, read_rows, share
from utils.atomic_io import atomic_write_text

LABEL = "EXPLORATORY, post hoc: does not replace the frozen decision"
GROUPS = {
    "locomotion": ("dog-run", "humanoid-run"),
    "hand": ("myo-key-turn", "myo-pen-twirl"),
}


def folder(row):
    return f"{row['environment']}_seed{row['seed']}_{row['reference_regime']}"


def scores(row, screen):
    """Each actor's mean return, 0 = random actions, 1 = the untouched parent."""
    random, parent = (np.mean(screen[k]) for k in ("random", "parent_noisy"))
    returns = row.get("arms") or row["returns"]
    return {k: float((v - random) / (parent - random)) for k, v in returns.items()}


def contrasts(stage, r):
    """(gap of small over large, effects as parts of that gap)."""
    if stage == "a":
        parts = {
            part: sum(w * (r[str(a)] - r[str(b)]) for a, b, w in pairs)
            for part, pairs in SHAPLEY.items()
        }
        return r["1"] - r["2"], parts | {"removal": r["9"] - r["2"]}
    if stage == "b":
        return r["S"] - r["L"], {
            "depth": (r["S"] - r["D"] + r["W"] - r["L"]) / 2,
            "width": (r["S"] - r["W"] + r["D"] - r["L"]) / 2,
        }
    return r["S"] - r["L"], {
        "gate": r["L_gate"] - r["L"],
        "add": r["L_add"] - r["L"],
        "small_gate": r["S_gate"] - r["S"],
    }


def summarise(stage, units):
    """units: one {actor: score} per environment-seed pair, averaged over its references."""
    r = {k: np.array([u[k] for u in units]) for k in units[0]}
    gap, effects = contrasts(stage, r)
    return {
        "units": len(units),
        "mean_gap": float(gap.mean()),
        "units_small_above_large": int((gap > 0).sum()),
        "mean_score": {k: float(v.mean()) for k, v in r.items()},
        "mean_effect": {k: float(v.mean()) for k, v in effects.items()},
        "share_of_gap": {k: share(v, gap) for k, v in effects.items()},
    }


def pilot3_check(directory, before):
    """Arms 1-4 (and the untouched arm 0) against Pilot 3, paired by episode."""
    new, old = _load(directory, "a"), _load(before, "b")
    if old is None:
        return None
    row = {
        k: [x["runtime"].get(k) for x in (old, new)] for k in ("device", "cpu", "jax")
    }
    for arm in range(5):
        a = np.array(new["result"]["returns"][str(arm)]["noisy"])
        b = np.array(old["result"]["returns"][f"arm{arm}_noisy"])
        error = (a - b).std(ddof=1) / np.sqrt(len(a))
        row[f"arm{arm}"] = {
            "relative_drift": float(a.mean() / b.mean() - 1),
            "drift_in_standard_errors": float((a - b).mean() / error) if error else 0.0,
            "identical_episodes": float((a == b).mean()),
        }
    return row


def explore(results, stage, pilot3=None):
    pairs = {}
    for row in read_rows(results, stage):
        screen = _load(Path(results) / folder(row), "screen")["result"]["returns"]
        key = row["environment"], row["seed"]
        pairs.setdefault(key, {})[row["reference_regime"]] = scores(row, screen)
    units = {
        key: {k: np.mean([v[k] for v in refs.values()]) for k in next(iter(refs.values()))}
        for key, refs in sorted(pairs.items())
        if len(refs) == 2
    }
    if not units:
        raise ValueError("no environment-seed pair has both references")
    present = sorted({environment for environment, _ in units})
    groups = {e: (e,) for e in present} | GROUPS | {"all": present}
    report = {
        "label": LABEL,
        "stage": stage,
        "score": "(return - random) / (parent - random)",
        "dropped_units": [f"{e}_seed{s}" for e, s in sorted(set(pairs) - set(units))],
        "groups": {
            name: _finite(summarise(stage, chosen))
            for name, environments in groups.items()
            if (chosen := [u for (e, _), u in units.items() if e in environments])
        },
    }
    if stage == "a" and pilot3:
        report["pilot3_check"] = {
            d.name: row
            for d in sorted(Path(results).iterdir())
            if _load(d, "a") and (row := pilot3_check(d, Path(pilot3) / d.name))
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--stage", choices=("a", "b", "c"), required=True)
    parser.add_argument("--pilot3-results", type=Path, help="stage a: compare arms 1-4")
    args = parser.parse_args()
    report = explore(args.results, args.stage, args.pilot3_results)
    text = json.dumps(report, indent=2, allow_nan=False)
    atomic_write_text(args.results / f"exploratory_stage_{args.stage}.json", text + "\n")
    print(text)


if __name__ == "__main__":
    main()
