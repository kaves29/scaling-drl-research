"""Tables and plots of the application study from the runs' own files (W&B is not needed).

    python -m application.analysis --results-root /abs/results/app --out /abs/analysis [--allow-incomplete]

Point estimates are interquartile means over seeds and environments with 95% stratified-bootstrap intervals
(rliable, through the core study's helper). A cell with a missing run is left out and listed, never filled in.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rliable import metrics as rl_metrics

from analysis.exp1_analysis import interval_estimate
from application.config import INFO_TYPES, OFFICIAL_SEEDS
from application.logging import DONE
from application.layouts import ENVIRONMENTS
from utils.run_metadata import RUN_METADATA_FILENAME, check_runs_comparable

PROJECTS = {
    "exp1": "echocritic_app_official_exp1",
    "pilot1": "echocritic_app_pilot1_ledger",
    "pilot2": "echocritic_app_pilot2_aliasing",
    "pilot3": "echocritic_app_pilot3_critic_swap",
}
SIZES = ("D2W512", "D4W1024", "D4W1536")
CELL = ["source", "architecture", "info", "history"]
OUTCOMES = {
    "eval/avg_return": "Return",
    "eval/avg_success": "Success rate",
    "eval/connected_success_5s": "Success with at most 5 s of outage",
    "eval/outage_time": "Time in outage (s)",
    "eval/collision": "Collision rate",
    "generalisation/return_gap": "Return: train minus held-out layouts",
    "probe/loss_iqm": "Plasticity loss",
    "supplementary/gap_total": "TD error: fresh / replay data",
    "supplementary/mc/nmse": "Value error (Monte Carlo, normalised)",
    "teaching/dq_da_norm": "Norm of dQ/da",
    "train/critic_q1_srank": "Critic stable rank",
    "train/actor_grad_cosine": "Actor gradient cosine",
}
# Colour follows the information type everywhere (reference palette slots 1-3); the oracle is a grey reference line.
INFO = {
    "symmetric": ("Symmetric", "#257de0", "-"),
    "privileged_obs": ("Privileged", "#f47230", "-"),
    "privileged_history_obs": ("Privileged + history", "#00b894", "-"),
    "oracle_obs": ("Oracle", "#666666", "--"),
}
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"


SAME = ("task", "physics", "robot", "layouts", "radio", "checks", "diagnostics", "probe")  # must match across runs


def load(root, project, seeds, allow_incomplete=False, comparable=True):
    """Every logged row of every run of a project, with the run's identity columns."""
    frames, metas = [], {}
    for path in sorted((Path(root) / project).glob(f"*/{RUN_METADATA_FILENAME}")):
        meta = json.loads(path.read_text())
        identity = meta["identity"]
        done = (path.parent / DONE).exists() or allow_incomplete
        if identity["info"] not in INFO_TYPES or identity["seed"] not in seeds or not done:  # old critic inputs: skipped
            continue
        lines = [json.loads(x) for x in (path.parent / "metrics.jsonl").read_text().splitlines()]
        if not lines:
            continue
        swap = meta["resolved_config"].get("swap") or {}
        frames.append(
            pd.DataFrame(lines).assign(
                source=swap.get("source_critic", ""),
                tag=meta["resolved_config"]["exp_name"],
                fraction=lambda x: x.transitions / meta["resolved_config"]["num_env_steps"],
                **{k: identity[k] for k in ("environment", "architecture", "info", "history", "seed")},
            )
        )
        metas.setdefault(identity["environment"], {})[identity["run_key"]] = meta
    for environment, runs in metas.items() if comparable else ():
        check_runs_comparable(runs, f"{project} {environment}")
        settings = {json.dumps([m["resolved_config"][k] for k in SAME], sort_keys=True) for m in runs.values()}
        assets = {json.dumps(m["launches"][0]["asset_sha256"], sort_keys=True) for m in runs.values()}
        if len(settings) > 1 or len(assets) > 1:
            raise ValueError(f"{project} {environment}: runs differ in task settings or in layouts and radio maps")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def final_rows(data):
    return data.sort_values("transitions").groupby([*CELL, "environment", "seed"], as_index=False).tail(1)


def estimate(final, metric, seeds, reps):
    """IQM over (seed, environment) per cell; cells with gaps are returned with NaN and the number of runs found."""
    rows = []
    for cell, part in final.groupby(CELL):
        table = part.pivot_table(index="seed", columns="environment", values=metric, aggfunc="first", dropna=False)
        table = table.reindex(index=sorted(seeds), columns=sorted(final.environment.unique()))
        point = low = high = np.nan
        if np.isfinite(table.to_numpy(float)).all():
            point, low, high = interval_estimate(
                table.to_numpy(float), lambda x: np.array([rl_metrics.aggregate_iqm(x)]), reps, 0
            )
        rows.append(
            {
                **dict(zip(CELL, cell)),
                "metric": metric,
                "iqm": point,
                "ci_low": low,
                "ci_high": high,
                "runs": int(table.notna().sum().sum()),
                "expected": table.size,
            }
        )
    return rows


def summary(data, seeds, reps):
    final = final_rows(data)
    present = [m for m in OUTCOMES if m in final]
    overall = pd.DataFrame([row for m in present for row in estimate(final, m, seeds, reps)])
    per_env = final.groupby([*CELL, "environment"])[present].agg(["mean", "std", "count"])
    per_env.columns = [f"{m}:{stat}" for m, stat in per_env.columns]
    return overall, per_env.reset_index()


def development(root, out):
    """Reward sweep and run-length check: final numbers per tag, and learning curves."""
    data = load(root, "echocritic_app_dev", range(101, 1000), comparable=False)
    if data.empty:
        return
    final = data.sort_values("transitions").groupby(["tag", *CELL, "environment", "seed"], as_index=False).tail(1)
    wanted = [
        m
        for m in (
            "eval/avg_success",
            "eval/connected_success_5s",
            "eval/outage_time",
            "eval/collision",
            "eval/timeout",
            "eval/path_efficiency",
            "eval/avg_return",
        )
        if m in final
    ]
    final.groupby(["tag", *CELL, "environment"])[wanted].mean().reset_index().to_csv(
        out / "development.csv", index=False
    )
    for tag, part in data.groupby("tag"):
        plot_curves(part, out / f"development_{tag}.png", "eval/avg_success", "Success on held-out layouts")


def gap_closed(final):
    """(R_info - R_symmetric) / (R_oracle - R_symmetric) from seed means; empty where the oracle is not better."""
    means = final.groupby(["architecture", "environment", "info"])["eval/avg_return"].mean().unstack("info")
    if not {"symmetric", "oracle_obs"} <= set(means):
        return pd.DataFrame()
    room = (means.oracle_obs - means.symmetric).where(lambda x: x > 0)
    out = means.assign(oracle_minus_symmetric=means.oracle_obs - means.symmetric)
    for info in ("privileged_obs", "privileged_history_obs"):
        if info in means:
            out[f"gap_closed_{info}"] = (means[info] - means.symmetric) / room
    return out.reset_index()


def _axes(rows, cols, width=3.1, height=2.5, **kw):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 8,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "axes.edgecolor": GRID,
            "axes.titlecolor": INK,
            "axes.titlesize": 8.5,
        }
    )
    fig, axes = plt.subplots(
        rows, cols, figsize=(width * cols, height * rows + 0.5), squeeze=False, layout="constrained", **kw
    )
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    return fig, axes


def _finish(fig, axes, path):
    handles = {label: h for ax in axes.flat for h, label in zip(*ax.get_legend_handles_labels())}
    fig.legend(
        handles.values(),
        handles.keys(),
        loc="outside upper left",
        ncols=max(1, int(fig.get_figwidth() / 1.7)),
        frameon=False,
    )
    fig.savefig(path, dpi=200)
    import matplotlib.pyplot as plt

    plt.close(fig)


def plot_curves(data, path, metric="eval/avg_return", label="Return on held-out layouts"):
    """Mean over seeds with the full seed range; one panel per environment (column) and critic (row)."""
    data = data.dropna(subset=[metric])
    panels = list(dict.fromkeys(zip(data.source, data.architecture)))
    panels.sort(key=lambda p: (p[0], SIZES.index(p[1]) if p[1] in SIZES else 9))
    environments = sorted(data.environment.unique())
    fig, axes = _axes(len(panels), len(environments), sharex=True, sharey="col")
    for r, (source, architecture) in enumerate(panels):
        for c, environment in enumerate(environments):
            ax = axes[r, c]
            part = data[
                (data.source == source) & (data.architecture == architecture) & (data.environment == environment)
            ]
            for info, (name, color, style) in INFO.items():
                by_step = part[part["info"] == info].groupby("transitions")[metric]
                if len(by_step):
                    ax.fill_between(
                        by_step.min().index / 1e3, by_step.min(), by_step.max(), color=color, alpha=0.15, lw=0
                    )
                    ax.plot(by_step.mean().index / 1e3, by_step.mean(), color=color, ls=style, lw=1.6, label=name)
            ax.set_title(
                f"{environment.removeprefix('app_')}, {architecture}" + (f" on {source} actor" if source else "")
            )
    axes[-1, 0].set_xlabel("Transitions (thousands)")
    axes[0, 0].set_ylabel(label)
    _finish(fig, axes, path)


def plot_cells(overall, path, x, order, xlabel, panels=None):
    """IQM and 95% interval of every outcome (one panel each) along x, one line per information type."""
    names = [m for m in OUTCOMES if m in set(overall.metric)]
    groups = panels or [("", overall)]
    fig, axes = _axes(len(names), len(groups), width=3.6, height=2.1, sharex=True, sharey="row")
    for c, (title, part) in enumerate(groups):
        for r, metric in enumerate(names):
            ax = axes[r, c]
            for i, (info, (name, color, style)) in enumerate(INFO.items()):
                line = (
                    part[(part.metric == metric) & (part["info"] == info)]
                    .set_index(x)
                    .reindex(order)
                    .dropna(subset=["iqm"])
                )
                if len(line):
                    at = np.array([order.index(v) for v in line.index]) + 0.06 * (i - 1.5)
                    ax.errorbar(
                        at,
                        line.iqm,
                        yerr=[line.iqm - line.ci_low, line.ci_high - line.iqm],
                        color=color,
                        ls=style,
                        lw=1.6,
                        marker="o",
                        ms=4.5,
                        mec="white",
                        mew=0.8,
                        elinewidth=1,
                        label=name,
                    )
            ax.set_title(OUTCOMES[metric] + (f", {title}" if title else ""))
            ax.set_xticks(range(len(order)), [str(v) for v in order])
    axes[-1, 0].set_xlabel(xlabel)
    _finish(fig, axes, path)


def plot_ledger(root, out):
    """Pilot 1: best-layer R^2 of the actor and of the critic for each hidden value, mean over seeds and environments."""
    rows = []
    for path in sorted((Path(root) / PROJECTS["pilot1"]).glob("*.json")):
        item = json.loads(path.read_text())
        for key, value in item.pop("values").items():
            parts = key.split("/")
            if "probe_r2" in parts:  # info / at_x / probe_r2 / network / layer / value
                rows.append(
                    {
                        **item,
                        "info": parts[0],
                        "at": parts[1],
                        "network": parts[3],
                        "layer": parts[4],
                        "value": parts[5],
                        "r2": value,
                    }
                )
            else:
                rows.append({**item, "info": parts[0], "value": parts[1], "r2": value, "network": "return"})
    if not rows:
        return
    data = pd.DataFrame(rows)
    data.to_csv(out / "pilot1_ledger.csv", index=False)
    probes = data[(data.network != "return") & (data["at"] == "at_1") & (data.layer != "input")]
    keys = ["architecture", "network", "info", "value", "environment", "seed"]
    best = probes.groupby(keys).r2.max().groupby(keys[:4]).mean().clip(lower=0).reset_index()
    panels = [(a, n) for a in sorted(best.architecture.unique()) for n in ("actor", "critic")]
    values = list(best.value.unique())
    fig, axes = _axes(len(panels) // 2, 2, width=4.6, height=2.8, sharex=True, sharey=True)
    for ax, (architecture, network) in zip(axes.flat, panels):
        part = best[(best.architecture == architecture) & (best.network == network)]
        for i, (info, (name, color, _)) in enumerate(INFO.items()):
            line = part[part["info"] == info].set_index("value").reindex(values).r2
            ax.plot(
                line,
                np.arange(len(values)) + 0.14 * (i - 1.5),
                "o",
                color=color,
                ms=5.5,
                mec="white",
                mew=0.8,
                label=name,
            )
        ax.set_yticks(range(len(values)), [v.replace("_", " ") for v in values])
        ax.set_title(f"{network.capitalize()}, trained with {architecture}")
        ax.set_xlim(-0.03, 1.03)
        ax.grid(axis="x", color=GRID, linewidth=0.6)
    axes[-1, 0].set_xlabel("R² of the best layer (same states for every network)")
    _finish(fig, axes, out / "pilot1_knowledge.png")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(OFFICIAL_SEEDS))
    parser.add_argument("--pilot-seeds", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--reps", type=int, default=10_000)
    parser.add_argument("--allow-incomplete", action="store_true", help="progress report: also read unfinished runs")
    args = parser.parse_args(argv)
    root, out = Path(args.results_root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    def write(name, data, seeds):
        overall, per_env = summary(data, seeds, args.reps)
        overall.to_csv(out / f"{name}_summary.csv", index=False)
        per_env.to_csv(out / f"{name}_per_environment.csv", index=False)
        gaps = overall[overall.runs < overall.expected].drop_duplicates(CELL)
        for _, g in gaps.iterrows():
            print(f"[analysis] {name}: {' '.join(str(g[c]) for c in CELL).strip()} has {g.runs} of {g.expected} values")
        plot_curves(data, out / f"{name}_curves.png")
        return overall

    exp1 = load(root, PROJECTS["exp1"], args.seeds, args.allow_incomplete)
    if len(exp1):
        overall = write("exp1", exp1, args.seeds)
        order = [s for s in SIZES if s in set(overall.architecture)] or sorted(overall.architecture.unique())
        plot_cells(overall, out / "exp1_scaling.png", "architecture", order, "Critic size")
        gap_closed(final_rows(exp1)).to_csv(out / "exp1_gap_closed.csv", index=False)
    pilot2 = load(root, PROJECTS["pilot2"], args.pilot_seeds, args.allow_incomplete)
    if len(pilot2):
        # The top level comes from Experiment 1: same seeds, sizes and information types.
        top = (
            exp1[
                exp1.seed.isin(args.pilot_seeds)
                & exp1.architecture.isin(set(pilot2.architecture))
                & exp1["info"].isin(set(pilot2["info"]))
            ]
            if len(exp1)
            else exp1
        )
        overall = write("pilot2", pd.concat([pilot2, top], ignore_index=True), args.pilot_seeds)
        sizes = sorted(overall.architecture.unique())
        plot_cells(
            overall,
            out / "pilot2_aliasing.png",
            "history",
            sorted(overall.history.unique().tolist()),
            "RSSI readings the actor sees",
            [(a, overall[overall.architecture == a]) for a in sizes],
        )
    pilot3 = load(root, PROJECTS["pilot3"], args.pilot_seeds, args.allow_incomplete)
    if len(pilot3):
        overall = write("pilot3", pilot3, args.pilot_seeds)
        sources = sorted(overall.source.unique())
        plot_cells(
            overall,
            out / "pilot3_swap.png",
            "architecture",
            sorted(overall.architecture.unique()),
            "New critic",
            [(f"{s} actor", overall[overall.source == s]) for s in sources],
        )
    plot_ledger(root, out)
    development(root, out)
    environments = {f"app_{e}" for e in ENVIRONMENTS}
    if len(exp1) and set(exp1.environment) != environments:
        print(f"[analysis] environments without Experiment 1 runs: {sorted(environments - set(exp1.environment))}")
    print(f"[analysis] written to {out}")


if __name__ == "__main__":
    main()
