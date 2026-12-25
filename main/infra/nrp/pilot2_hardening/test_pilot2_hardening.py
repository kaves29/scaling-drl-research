"""Run: JAX_PLATFORMS=cpu PYTHONPATH=<clone>/main:<this dir> python3 test_pilot2_hardening.py"""
import os, tempfile, time
from pathlib import Path
import pilot2_hardening as H

d = Path(tempfile.mkdtemp()); lock = d / "p" / ".claim.lock"; lock.parent.mkdir()
# 1. exclusive claim, even when flock is not honored (simulate: second claimant gets past flock)
with H.lease_claim(lock) as a:
    assert a is True
    lease = lock.with_name(".claim.lease")
    assert H._acquire(lease) is None, "second claimant must be refused by the lease"
    with H.lease_claim(lock) as b:
        assert b is False
assert not lease.exists(), "lease released on exit"
# 2. stale lease is taken over, fresh one is not
assert H._acquire(lease) is not None
os.utime(lease, (time.time() - 5, time.time() - 5)); assert H._acquire(lease) is None
os.utime(lease, (time.time() - 700, time.time() - 700)); assert H._acquire(lease) is not None
lease.unlink()
# 3. excluded parent is never claimed
H.EXCLUDE.add("p")
with H.lease_claim(lock) as c:
    assert c is False
H.EXCLUDE.clear()
# 4. safe_commit keeps the state LATEST names and the new one, removes older ones, survives errors
from experiments.exp12 import state as S
root = d / "state"; root.mkdir()
old = S.new_state_dir(root, 0); (old / "f").write_text("x")
peer = S.new_state_dir(root, 0); (peer / "f").write_text("y"); (root / "LATEST").write_text(peer.name)
mine = S.new_state_dir(root, 0); (mine / "f").write_text("z")
H.safe_commit(root, mine)
assert (root / "LATEST").read_text() == mine.name and mine.exists() and not old.exists()
seen = {}
w = H.restart_init(lambda *a, **kw: seen.update(kw))
w(project="Experiment-3-Pilot-2A", id="a" * 24, name="dog-run-s1-D2W512-cp01-x"); first = dict(seen)
assert first["id"] != "a" * 24 and first["name"].endswith("-restart1") and len(first["id"]) == 24
w(project="Experiment-3-Pilot-2A", id="a" * 24, name="dog-run-s2-D2W512-cp01-x"); assert seen["id"] == "a" * 24
w(project="Experiment-3-Pilot-2A", id="a" * 24, name="dog-run-s1-D2W512-cp01-x"); assert seen == first
# 5. a resumed run is verified under the id wandb.init really used
from types import SimpleNamespace
v = H.resume_active_run(lambda client, path, rows, fp: (path, rows, fp))
assert v(SimpleNamespace(run=SimpleNamespace(id="new")), "e/p/old", [1], "f") == ("e/p/new", [1], "f")
print("OK")
