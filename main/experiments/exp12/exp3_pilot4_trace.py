"""EXPLORATORY, post hoc: why do Pilot 4 twin critics give different actors? It decides nothing.

Reuses one parent's saved stage B critics (no refit), trains the S, S2, L and L2 actor copies on the
same batches as stage B, and stops on the way. At each stop: real return of every copy, and what each
of the four critics says the copy's actions gain over the parent's. A gain that only the copy's own
critic sees, while its return falls, points to the actor exploiting that critic's errors.

    python -m experiments.exp12.exp3_pilot4_trace --run-dir EXP2_RUN --exp2-commit SHA \\
        --results PILOT4_RESULTS/parents --out NEW_FOLDER
"""

import argparse
import json
import os
from pathlib import Path

import flax.serialization
import jax
import numpy as np

from experiments.exp12.exp3_pilot3_load import load_parent
from experiments.exp12.exp3_pilot3_tests import Budget, code_commit, cpu_model, replay_batches
from experiments.exp12.exp3_pilot4_refit import STAGE_B, _update_actors, make_critic
from experiments.exp12.exp3_pilot4_swap import STATES, evaluate_actors, fixed_states
from experiments.exp12.precision import configure_compilation_cache, set_matmul_precision
from utils.atomic_io import atomic_write_text

NAMES = ("S", "S2", "L", "L2")
STOPS = (0, 100, 200, 500, 1000)
LABEL = "EXPLORATORY, post hoc: does not replace any frozen decision"


def load_critics(parent, path):
    """The frozen critics that stage B saved."""
    obs_dim = parent.replay_observations.shape[1]
    action_dim = parent.replay["actions"].shape[1]
    seed = parent.identity["seed"]
    critics = {
        name: make_critic(parent.cfg, STAGE_B[name], seed, obs_dim, action_dim)[0]
        for name in STAGE_B
    }
    params = flax.serialization.from_bytes(
        {name: critic.params for name, critic in critics.items()}, path.read_bytes()
    )
    return {n: critics[n].replace(params=params[n], opt_state=None, tx=None) for n in NAMES}


def q_gains(parent, actors, critics, states):
    """gains[actor][critic]: mean Q of the copy's actions minus the parent's, same noise."""
    key = jax.random.PRNGKey(0)

    def q(actor, critic):
        action = actor(observations=states).sample(seed=key)
        return np.asarray(critic(observations=states, actions=action)).reshape(-1)

    before = {c: q(parent.actor, critic) for c, critic in critics.items()}
    return {
        a: {c: float((q(actor, critic) - before[c]).mean()) for c, critic in critics.items()}
        for a, actor in actors.items()
    }


def trace(parent, critics, workers, budget=Budget(), stops=STOPS, states=STATES):
    if any(s % budget.chunk for s in stops):
        raise ValueError("stops must be multiples of the update chunk")
    obs_states = fixed_states(parent, states)
    actors = dict.fromkeys(NAMES, jax.tree.map(jax.numpy.asarray, parent.actor))
    copies, gains, done = {}, {}, 0
    for stop in stops:
        for step in range(done, stop, budget.chunk):
            obs, keys = replay_batches(parent, budget, step, step + budget.chunk)
            actors = _update_actors(actors, critics, parent.alpha, obs, keys)
        done = stop
        copies |= {f"{n}@{stop}": actor for n, actor in actors.items()}
        gains[stop] = q_gains(parent, actors, critics, obs_states)
    returns = evaluate_actors(parent, copies, workers, budget)
    mean = lambda v: float(np.mean(v))
    error = lambda v: float(np.std(v, ddof=1) / np.sqrt(len(v)))
    return {
        "parent_return": mean(returns["0"]["noisy"]),
        "stops": {
            str(stop): {
                n: {
                    "return": mean(returns[f"{n}@{stop}"]["noisy"]),
                    "return_se": error(returns[f"{n}@{stop}"]["noisy"]),
                    "q_gain": gains[stop][n],
                }
                for n in NAMES
            }
            for stop in stops
        },
    }


def main(arguments=None, budget=Budget(), stops=STOPS, states=STATES):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run-dir", type=Path, required=True, help="one Exp2 run")
    parser.add_argument("--exp2-commit", required=True)
    parser.add_argument("--results", type=Path, required=True, help="Pilot 4 parents folder")
    parser.add_argument("--out", type=Path, required=True, help="not inside --results")
    parser.add_argument("--workers", type=int, default=len(os.sched_getaffinity(0)))
    args = parser.parse_args(arguments)
    saved = args.results / args.run_dir.name
    stage_b = json.loads((saved / "b.json").read_text())
    if args.out.resolve().is_relative_to(args.results.resolve()):
        raise ValueError("--out must not be inside the Pilot 4 results")

    set_matmul_precision()
    configure_compilation_cache()
    parent = load_parent(args.run_dir, args.exp2_commit)
    if parent.identity != stage_b["identity"] or parent.provenance != stage_b["provenance"]:
        raise ValueError("this run is not the parent that stage B used")
    critics = load_critics(parent, saved / "critics_b.msgpack")
    result = trace(parent, critics, args.workers, budget, stops, states)
    # At the last stop the copies are stage B's own, so the returns should agree.
    if stops[-1] == budget.main_update:
        result["drift_from_stage_b"] = {
            n: result["stops"][str(stops[-1])][n]["return"]
            - float(np.mean(stage_b["result"]["returns"][n]["noisy"]))
            for n in NAMES
        }
    record = {
        "label": LABEL,
        "identity": parent.identity,
        "source": {"trace_commit": code_commit(), "stage_b": stage_b["source"]},
        "runtime": {"device": jax.devices()[0].device_kind, "cpu": cpu_model()},
        "result": result,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(record, indent=1, allow_nan=False)
    atomic_write_text(args.out / f"trace_{args.run_dir.name}.json", text + "\n")
    print(text)


if __name__ == "__main__":
    main()
