"""Tables from exam results: one row per run, then small against large by environment.

    python -m experiments.exp12.exp3_exam_report RESULTS/exams/exp1 [--csv out.csv]

"real" is the return of an arm minus the base actor's, "advice" is the critic arm minus the
random arm (the part of the gain that comes from the critic's direction). "claimed" is the
gain the critic itself predicts, to be read against "real_discounted". No verdict is made.
"""

import argparse
import json
from pathlib import Path

import pandas as pd


def rows(folder):
    found = []
    for path in sorted(Path(folder).glob("*.json")):
        record = json.loads(path.read_text())
        arms, value = record["arms"], record["value"]
        base = pd.Series(arms["base"]["returns"]).mean()
        base_discounted = pd.Series(arms["base"]["discounted"]).mean()

        def mean(arm, key="returns"):
            return float(pd.Series(arms[arm][key]).mean())

        for step in record["steps"]:
            own, random = f"critic_{step:g}", f"random_{step:g}"
            found.append(
                {
                    **{
                        k: record["identity"][k]
                        for k in (
                            "environment",
                            "critic",
                            "seed",
                            "point",
                            "interaction_step",
                        )
                    },
                    "step": step,
                    "base": base,
                    "real": mean(own) - base,
                    "advice": mean(own) - mean(random),
                    "claimed": mean(own, "claimed"),
                    "real_discounted": mean(own, "discounted") - base_discounted,
                    "clipped": arms[own]["clipped"],
                    "applied": arms[own]["applied"],
                    "applied_random": arms[random]["applied"],
                    "value_mse_over_var": value["mse_over_variance"],
                    "value_bias": value["bias"],
                    "load_ok": record["matches_saved_eval"],
                }
            )
    return pd.DataFrame(found)


def compare(table):
    """Seed means by environment, step size and critic; and seeds where small > large."""
    keys = ["environment", "point", "step"]
    values = ["base", "advice", "real", "claimed", "real_discounted"]
    values += ["value_mse_over_var", "applied", "clipped"]
    means = table.groupby(keys + ["critic"])[values].mean()
    pairs = table.pivot_table(
        index=keys + ["seed"], columns="critic", values=["base", "advice"]
    ).dropna()
    if pairs.empty or pairs.columns.get_level_values("critic").nunique() < 2:
        return means, None
    small, large = sorted(table["critic"].unique(), key=lambda c: c != "D2W512")[:2]
    wins = pd.DataFrame(
        {
            f"seeds {v}: {small}>{large}": (pairs[v, small] > pairs[v, large])
            .groupby(level=keys)
            .sum()
            for v in ("base", "advice")
        }
    )
    wins["seeds"] = pairs.groupby(level=keys).size()
    return means, wins


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    table = rows(args.results)
    if table.empty:
        raise SystemExit(f"no exam results in {args.results}")
    if args.csv:
        table.to_csv(args.csv, index=False)
    bad = table[table["load_ok"] == False]  # noqa: E712 (None means "not checked")
    if len(bad):
        print("WARNING: these do not score like their saved evaluation, check loading:")
        print(bad[["environment", "critic", "seed"]].drop_duplicates().to_string())
    uneven = (table["applied"] - table["applied_random"]).abs()
    if (uneven > 0.1 * table["step"]).any():
        print("WARNING: clipping made the critic and random shifts differ by over 10%.")
    means, wins = compare(table)
    with pd.option_context("display.width", 200, "display.precision", 3):
        print(means.to_string())
        if wins is not None:
            print(wins.to_string())


if __name__ == "__main__":
    main()
