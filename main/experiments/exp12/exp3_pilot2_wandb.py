"""Publish committed Pilot 2 rows with stable per-project branch identities."""
import hashlib
import json
import time

from .exp3_pilot2_unified_contract import PROTOCOL_V1, UNIFIED_PROTOCOLS


def _digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def projects(pilot, mode):
    if pilot == "B":
        return ("A", "B", "C") if mode == "learning" else ("B", "C")
    return (pilot,)


def _verified_resume_offset(client, path, rows, fingerprint, *, timeout=120):
    """Wait for the remote binding and history; never trust a stale SDK cursor."""
    deadline = time.monotonic() + timeout
    while True:
        remote = client.Api().run(path)
        binding = remote.config.get("pilot2_config_sha256")
        if binding is not None and binding != fingerprint:
            raise ValueError("W&B run binding differs from Pilot 2 journal")
        count = remote.lastHistoryStep + 1
        if count > len(rows):
            raise ValueError("W&B run cursor exceeds committed local rows")
        if binding is not None and count > 0:
            history = remote.scan_history(keys=["_step", "pilot2_row_sha256"],
                                          min_step=0, max_step=count)
            verified = 0
            for record in history:
                if (verified >= count or record["_step"] != verified or
                        record["pilot2_row_sha256"] != _digest(rows[verified])):
                    raise ValueError("W&B history differs from committed Pilot 2 rows")
                verified += 1
            if verified == count:
                return count
        elif binding is not None and not rows:
            return 0
        if time.monotonic() >= deadline:
            raise ValueError("W&B resume binding or history not yet available for verification")
        time.sleep(2)


def longitudinal_rows(rows, binding):
    """Keep raw interaction and optimizer axes separate, with scalar histories."""
    def flatten(obj, prefix=""):
        result = {}
        for key, val in obj.items():
            name = prefix + str(key)
            if isinstance(val, dict):
                result.update(flatten(val, name + "/"))
            elif val is None or isinstance(val, (int, float, bool, str)):
                result[name] = val
        return result

    axes = dict(checkpoint_index=binding["checkpoint_index"],
                offline_critic_updates=binding["offline_critic_updates"],
                normalized_progress=binding["normalized_progress"])
    for row in rows:
        yield dict(axes, event="interaction", **flatten(
            {k: v for k, v in row.items() if k != "updates"}))
        for update in row.get("updates", []):
            yield dict(axes, event="optimizer", raw_steps=row["raw_steps"],
                       interaction=row.get("interaction"), **flatten(update, "optimizer/"),
                       optimizer_step=update["tick"])


def publish_group(journal, entity, *, client=None):
    """Verify a remote history prefix before appending locally committed rows."""
    if not entity:
        raise ValueError("Pilot 2 online W&B publication requires an entity")
    if client is None:
        import wandb as client

    binding = journal.binding
    parent = binding["parent"]
    branches = binding["branches"]
    for pilot, size, mode, rule in branches:
        branch = "-".join(map(str, (pilot, size, mode, rule)))
        rows = [row for row in journal.rows() if row["branch"] == branch]
        unified = binding.get("protocol") in UNIFIED_PROTOCOLS
        if unified:
            rows = list(longitudinal_rows(rows, binding))
        for destination in projects(pilot, mode):
            project = "Experiment-3-Pilot-2" + destination
            key = [parent, branch]
            if unified:
                key += [binding["checkpoint_index"], binding["source_commit"]]
                # V1 run IDs stay unchanged; later protocols cannot share a W&B run.
                if binding["protocol"] != PROTOCOL_V1:
                    key.append(binding["protocol"])
            run_id = _digest(key)[:24]
            config = dict(binding, critic_size=size, critic_mode=mode, update_rule=rule,
                          branch=branch, pilot=destination, environment=parent["environment"],
                          seed=parent["seed"], step_budget=binding["horizon"])
            name = branch
            if unified:
                config.update(reference_architecture=parent["architecture"],
                              reference_regime={"D2W512": "reference_small", "D4W1536": "reference_large"}[parent["architecture"]],
                              provenance="fresh_exp1_replay",
                              shared_baseline=pilot == "B" and destination != "B")
                name = f"{parent['environment']}-s{parent['seed']}-{parent['architecture']}-cp{binding['checkpoint_index']:02d}-{branch}"
            fingerprint = _digest(config)
            run = client.init(project=project, entity=entity, id=run_id, name=name,
                              resume="allow", mode="online")
            try:
                if run.resumed:
                    start = _verified_resume_offset(client, f"{entity}/{project}/{run_id}",
                                                    rows, fingerprint)
                else:
                    if run.step != 0:
                        raise ValueError("unexpected nonzero new W&B run cursor")
                    start = 0
                    run.config.update(dict(config, pilot2_config_sha256=fingerprint))
                if unified and hasattr(run, "define_metric"):
                    run.define_metric("raw_steps")
                    run.define_metric("optimizer_step")
                    run.define_metric("optimizer/*", step_metric="optimizer_step")
                    for pattern in ("reward", "episode_return", "return_marker/*", "gradients/*"):
                        run.define_metric(pattern, step_metric="raw_steps")
                for step in range(start, len(rows)):
                    row = rows[step]
                    run.log(dict(row, pilot2_row_sha256=_digest(row)), step=step, commit=True)
                run.finish()
            except BaseException:
                run.finish(exit_code=1)
                raise
