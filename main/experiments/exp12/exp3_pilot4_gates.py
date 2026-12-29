"""Turn Pilot 4 result files into the decisions frozen in its design, section 8."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.exp12.exp3_pilot3_gates import ENVIRONMENTS, _finite
from utils.atomic_io import atomic_write_text

UNITS = 12
# A part of the large critic's advice: the arms that carry it, by the parts already L.
# Each pair is (arm without the part, the same arm with it), with its ordering weight.
SHAPLEY = {
    "specific": ((1, 6, 1 / 3), (5, 3, 1 / 6), (4, 8, 1 / 6), (7, 2, 1 / 3)),
    "generic": ((1, 5, 1 / 3), (6, 3, 1 / 6), (4, 7, 1 / 6), (8, 2, 1 / 3)),
    "brakes": ((1, 4, 1 / 3), (6, 8, 1 / 6), (5, 7, 1 / 6), (3, 2, 1 / 3)),
}
TOLERANCE = 0.05  # arm 0 against the screen, and arms 1-4 against Pilot 3


def units(rows, values):
    """Average the two references of each environment-seed pair."""
    pairs = {}
    for row, value in zip(rows, values):
        key = row["environment"], row["seed"]
        pairs.setdefault(key, {})[row["reference_regime"]] = value
    if (
        len(pairs) != UNITS
        or len(rows) != 2 * UNITS
        or any(len(v) != 2 for v in pairs.values())
        or any(sum(k[0] == e for k in pairs) != 3 for e in ENVIRONMENTS)
    ):
        raise ValueError(f"this decision needs both references of all {UNITS} units")
    return np.array([np.mean(list(pairs[k].values())) for k in sorted(pairs)])


def share(effect, gap):
    """Sum of an effect over sum of the gap, with its 90% interval over units."""
    draws = np.random.default_rng(0).integers(0, len(gap), (10_000, len(gap)))
    with np.errstate(divide="ignore", invalid="ignore"):
        resampled = effect[draws].sum(1) / gap[draws].sum(1)
        value = effect.sum() / gap.sum()
    low, high = np.quantile(resampled, (0.05, 0.95))
    safe = np.where(gap == 0, np.nan, gap)
    return {
        "share": float(value),
        "low": float(low),
        "high": float(high),
        "positive": int((effect > 0).sum()),
        "median_unit_share": float(np.nanmedian(effect / safe)),
    }


def _gap_checks(gap):
    return {
        "average_gap": bool(gap.mean() >= 0.05),
        "small_above_large": bool((gap > 0).sum() >= 9),
    }


def _decision(name, unusable, values, checks):
    failed = [k for k, ok in unusable.items() if not ok]
    return {
        "stage": name,
        "decision": "UNUSABLE" if failed else checks(),
        "failed_validity": failed,
        "values": _finite(values),
    }


def gate_a(rows):
    arm = lambda number: units(
        rows, [r["arms"][number] / r["arms"]["1"] for r in rows]
    )
    r = {str(n): arm(str(n)) for n in range(1, 12)}
    gap = r["1"] - r["2"]
    effects = {
        part: sum(w * (r[str(a)] - r[str(b)]) for a, b, w in pairs)
        for part, pairs in SHAPLEY.items()
    }
    small, large = (
        units(rows, [row["generic"][k] for row in rows]) for k in ("small", "large")
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = large / np.maximum(small, 0.0)
    values = {
        **{part: share(effect, gap) for part, effect in effects.items()},
        "removal": share(r["9"] - r["2"], gap),
        "large_more_generic": int((large > small).sum()),
        "median_generic_ratio": float(np.median(ratio)),
        "full_dose_loss": float(1 - r["11"].mean()),
        "mean_gap": float(gap.mean()),
    }
    drift = max(row["arm0_drift"] for row in rows)
    repeats = [row["pilot3_drift"] for row in rows if row["pilot3_drift"] is not None]
    values |= {"largest_arm0_drift": drift, "parents_checked_on_pilot3": len(repeats)}
    values["largest_pilot3_drift"] = max(repeats, default=0.0)
    unusable = {
        "arm0_matches_screen": drift <= TOLERANCE,
        "arms_1_to_4_match_pilot3": values["largest_pilot3_drift"] <= TOLERANCE,
        **_gap_checks(gap),
        "planted_doses_in_order": all(
            row["generic"]["small"] < row["planted"]["10"] < row["planted"]["11"]
            for row in rows
        ),
    }

    def checks():
        generic = values["generic"]
        if (
            values["median_generic_ratio"] < 1.1
            or generic["share"] < 0.10
            or generic["high"] < 0.25
            or values["full_dose_loss"] < 0.10
        ):
            return "KILL"
        passed = (
            values["large_more_generic"] >= 9
            and values["median_generic_ratio"] >= 1.2
            and generic["share"] >= 0.25
            and generic["low"] > 0.10
            and generic["positive"] >= 10
            and values["removal"]["share"] >= 0.25
        )
        return "PASS" if passed else "MIXED"

    specific = values["specific"]
    values["specific_advice_is_lead"] = bool(
        specific["share"] >= 0.25 and specific["positive"] >= 10
    )
    return _decision("A", unusable, values, checks)


def _returns(rows, name):
    return units(rows, [r["returns"][name] / r["returns"]["S"] for r in rows])


def gate_b(rows):
    r = {k: _returns(rows, k) for k in ("S", "S2", "L", "L2", "D", "W")}
    gap = r["S"] - r["L"]
    values = {
        "depth": share((r["S"] - r["D"] + r["W"] - r["L"]) / 2, gap),
        "width": share((r["S"] - r["W"] + r["D"] - r["L"]) / 2, gap),
        "mean_gap": float(gap.mean()),
        "median_gap": float(np.median(gap)),
        "median_twin_difference": float(
            np.median(np.abs([r["S"] - r["S2"], r["L"] - r["L2"]]))
        ),
    }
    unusable = {
        **_gap_checks(gap),
        "twins_agree": values["median_twin_difference"] <= 0.5 * values["median_gap"],
    }

    def checks():
        for name in ("depth", "width"):
            part = values[name]
            if part["share"] >= 0.67 and part["low"] > 0.5 and part["positive"] >= 10:
                return name.upper()
        both = [values["depth"], values["width"]]
        if all(0.33 <= p["share"] <= 0.67 and p["positive"] >= 9 for p in both):
            return "BOTH"
        return "UNCLEAR"

    return _decision("B", unusable, values, checks)


def gate_c(rows):
    """Rows carry the returns and measures of stages B and C of one parent."""
    r = {k: _returns(rows, k) for k in ("S", "L", "L_gate", "L_add", "S_gate")}
    generic = {
        k: units(rows, [row["generic"][k] for row in rows])
        for k in ("S", "L", "L_gate")
    }
    gap = r["S"] - r["L"]
    removed = (generic["L"] > generic["S"]) & (
        generic["L"] - generic["L_gate"] >= 0.5 * (generic["L"] - generic["S"])
    )
    values = {
        "gate": share(r["L_gate"] - r["L"], gap),
        "add": share(r["L_add"] - r["L"], gap),
        "large_gain": float((r["L_gate"] - r["L"]).mean()),
        "small_gain": float((r["S_gate"] - r["S"]).mean()),
        "units_with_share_removed": int(removed.sum()),
        "median_heldout_td_ratio": float(
            np.median([row["td"]["L_gate"] / row["td"]["L"] for row in rows])
        ),
    }
    unusable = {"gate_lowers_generic_share": values["units_with_share_removed"] >= 9}

    def checks():
        gate = values["gate"]
        if gate["share"] < 0.25:
            return "KILL"
        passed = (
            gate["share"] >= 0.50
            and gate["low"] > 0.25
            and gate["positive"] >= 10
            and gate["share"] - values["add"]["share"] >= 0.25
            and values["large_gain"] > values["small_gain"]
            and values["median_heldout_td_ratio"] <= 1.1
        )
        return "PASS" if passed else "MIXED"

    return _decision("C", unusable, values, checks)


def _load(directory, stage):
    path = directory / f"{stage}.json"
    return json.loads(path.read_text()) if path.is_file() else None


def _mean_noisy(returns):
    return {name: float(np.mean(kinds["noisy"])) for name, kinds in returns.items()}


def read_rows(results, stage, pilot3=None):
    """One row per parent with that stage finished; refuses mixed code or settings."""
    rows, sources = [], set()
    needed = {"a": ("screen", "a"), "b": ("screen", "b"), "c": ("screen", "b", "c")}
    for directory in sorted(Path(results).iterdir()):
        parts = {name: _load(directory, name) for name in needed[stage]}
        if not directory.is_dir() or parts[stage] is None:
            continue
        for part in parts.values():
            if part is None or any(
                part[k] != parts[stage][k] for k in ("identity", "provenance")
            ):
                raise ValueError(f"{directory.name}: missing or mismatched files")
            sources.add(json.dumps([part["source"], part["budget"]], sort_keys=True))
        row = dict(parts[stage]["identity"])
        result = parts[stage]["result"]
        if stage == "a":
            row["arms"] = _mean_noisy(result["returns"])
            row["generic"] = {
                k: v["generic_share"] for k, v in result["critics"].items()
            }
            row["planted"] = result["planted_share"]
            check = np.mean(parts["screen"]["result"]["returns"]["parent_noisy"])
            row["arm0_drift"] = float(abs(row["arms"]["0"] - check) / abs(check))
            row["pilot3_drift"] = None
            before = pilot3 and _load(Path(pilot3) / directory.name, "b")
            if before and before["runtime"]["cpu"] == parts["a"]["runtime"]["cpu"]:
                old = before["result"]["returns"]
                row["pilot3_drift"] = max(
                    float(abs(row["arms"][str(i)] / np.mean(old[f"arm{i}_noisy"]) - 1))
                    for i in (1, 2, 3, 4)
                )
        else:
            stages = ("b",) if stage == "b" else ("b", "c")
            row["returns"], row["generic"], row["td"] = {}, {}, {}
            for name in stages:
                found = parts[name]["result"]
                row["returns"] |= _mean_noisy(found["returns"])
                row["td"] |= found["heldout_td"]
                row["generic"] |= {
                    k: v["generic_share"] for k, v in found["critics"].items()
                }
        rows.append(row)
    if len(sources) > 1:
        raise ValueError("results come from different code commits or settings")
    return rows


GATES = {"a": gate_a, "b": gate_b, "c": gate_c}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--stage", choices=GATES, required=True)
    parser.add_argument("--pilot3-results", type=Path, help="to repeat arms 1-4")
    args = parser.parse_args()
    report = GATES[args.stage](
        read_rows(args.results, args.stage, args.pilot3_results)
    )
    text = json.dumps(report, indent=2, allow_nan=False)
    atomic_write_text(args.results / f"decision_stage_{args.stage}.json", text + "\n")
    print(text)


if __name__ == "__main__":
    main()
