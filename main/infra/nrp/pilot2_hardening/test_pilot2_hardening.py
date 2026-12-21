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
print("OK")
