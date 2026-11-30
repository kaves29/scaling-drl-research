"""Publish committed Pilot 2 rows with stable per-project branch identities."""
import hashlib
import json
import time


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
        for destination in projects(pilot, mode):
            project = "Experiment-3-Pilot-2" + destination
            run_id = _digest([parent, branch])[:24]
            config = dict(binding, critic_size=size, critic_mode=mode, update_rule=rule,
                          branch=branch, pilot=destination, environment=parent["environment"],
                          seed=parent["seed"], step_budget=binding["horizon"])
            fingerprint = _digest(config)
            run = client.init(project=project, entity=entity, id=run_id, name=branch,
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
                for step in range(start, len(rows)):
                    row = rows[step]
                    run.log(dict(row, pilot2_row_sha256=_digest(row)), step=step, commit=True)
                run.finish()
            except BaseException:
                run.finish(exit_code=1)
                raise
