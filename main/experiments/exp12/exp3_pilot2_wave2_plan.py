"""Read-only Wave 2 inventory: never substitute or overlap Wave 1 parents."""
import argparse
import hashlib
import json
from pathlib import Path

from experiments.exp12.exp3_pilot2_design import PARENTS
from experiments.exp12.replay_exp2_contract import admit_parent


def canonical(data):
    return (json.dumps(data, sort_keys=True, separators=(",", ":")) + "\n").encode()


def parent_key(parent):
    regime = {"D2W512": "small", "D4W1536": "large"}.get(parent["architecture"])
    key = (parent["environment"], parent["seed"], regime)
    if key not in PARENTS or type(key[1]) is not int:
        raise ValueError(f"Unexpected parent {key}")
    return key


def make_plan(admissions_path, manifest_paths):
    raw = Path(admissions_path).read_bytes()
    admissions = json.loads(raw)
    if admissions["protocol"] != "exp3-pilot2-restore-v1":
        raise ValueError("Wrong Wave 1 admissions protocol")
    covered = [parent_key(row["parent"]) for row in admissions["receipts"]]
    if len(covered) != 19 or len(set(covered)) != 19:
        raise ValueError("Expected exactly 19 distinct Wave 1 identities")
    rows, unavailable = [], []
    for env, seed, regime in sorted(set(PARENTS) - set(covered)):
        identity = dict(environment=env, seed=seed, reference_regime="reference_" + regime)
        run = f"{env}_seed{seed}_reference_{regime}"
        # The frozen Exp2 contract assumes 500,000 interactions and a full
        # 500,000-entry replay. Do not silently override hopper's shorter Exp1.
        if env == "hopper-hop":
            unavailable.append(dict(run=run, reason="shorter Exp1 endpoint requires protocol review"))
            continue
        matches, errors = [], []
        for path in manifest_paths:
            path = Path(path).resolve(strict=True)
            try:
                _, parent = admit_parent(path, identity)
            except (ValueError, OSError, KeyError) as exc:
                errors.append(f"{path.name}: {exc}")
                continue
            matches.append(dict(run=run, identity=identity, parent=parent,
                                manifest=str(path)))
        if len(matches) > 1:
            raise ValueError(f"Ambiguous verified Exp1 manifest for {run}")
        if matches:
            rows.append(matches[0])
        else:
            unavailable.append(dict(run=run, reason="; ".join(errors) or "no manifest"))
    return dict(protocol="exp3-pilot2-wave2-plan-v1",
                wave1_sha256=hashlib.sha256(raw).hexdigest(),
                rows=rows, unavailable=unavailable)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wave1", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = make_plan(args.wave1, args.manifest)
    data = canonical(plan)
    with args.output.open("xb") as stream:
        stream.write(data)
    print("WAVE2_PLAN", len(plan["rows"]), "eligible;", len(plan["unavailable"]), "blocked",
          "sha256=" + hashlib.sha256(data).hexdigest())
    for row in plan["unavailable"]:
        print("BLOCKED", row["run"], row["reason"])


if __name__ == "__main__":
    main()
