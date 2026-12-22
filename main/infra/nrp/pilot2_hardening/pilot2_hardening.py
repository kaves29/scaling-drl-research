"""Pod-side hardening for the pinned Pilot 2 pool code (no change to the pinned repo files).

Loaded before the pinned code by run_pool.py, in the supervisor and in every spawned worker.
1. Claim lease: CephFS `flock` was not honored from some nodes (second pod claimed a held
   parent). A parent is claimed only if flock AND an O_EXCL lease file with a 30 s heartbeat
   agree; a lease older than 10 minutes is stale. A worker that loses its lease exits.
2. Safe state commit: the pinned commit_state_dir deleted every other step_* directory,
   including a state another writer had just committed, and died on ENOTEMPTY.
   This version never deletes the directory LATEST names and ignores delete errors.
3. PILOT2_EXCLUDE_PARENTS: comma-separated parent folder names this pod must not claim.
"""
import contextlib, fcntl, json, os, shutil, socket, threading, time, uuid
from pathlib import Path

STALE_SECONDS = 600
BEAT_SECONDS = 30
EXCLUDE = {x for x in os.environ.get("PILOT2_EXCLUDE_PARENTS", "").split(",") if x}


def _token(lease):
    try:
        return json.loads(lease.read_text()).get("token")
    except (OSError, ValueError):
        return None


def _acquire(lease):
    token = uuid.uuid4().hex
    try:
        age = time.time() - lease.stat().st_mtime
    except FileNotFoundError:
        age = None
    if age is not None:
        if age < STALE_SECONDS:
            return None
        try:  # the rename is the arbiter between two takers of the same stale lease
            os.rename(lease, lease.with_name(f".claim.lease.stale-{token}"))
        except FileNotFoundError:
            return None
    try:
        fd = os.open(lease, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        return None
    with os.fdopen(fd, "w") as f:
        f.write(json.dumps(dict(token=token, host=socket.gethostname(), pid=os.getpid(),
                                time=time.time())))
        f.flush()
        os.fsync(f.fileno())
    return token if _token(lease) == token else None


def _beat(lease, token, stop):
    while not stop.wait(BEAT_SECONDS):
        if _token(lease) != token:
            print("LEASE_LOST", lease, flush=True)
            os._exit(86)
        try:
            os.utime(lease)
        except OSError:
            pass


@contextlib.contextmanager
def lease_claim(path):
    path = Path(path)
    lease = path.with_name(".claim.lease")
    if path.parent.name in EXCLUDE:
        yield False
        return
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return
        token = _acquire(lease)
        if token is None:
            yield False
            return
        stop = threading.Event()
        beat = threading.Thread(target=_beat, args=(lease, token, stop), daemon=True)
        beat.start()
        try:
            yield True
        finally:
            stop.set()
            beat.join(5)
            if _token(lease) == token:
                lease.unlink(missing_ok=True)


def safe_commit(root, path, keep_previous=False):
    from experiments.exp12 import state as S
    from utils.atomic_io import atomic_write_text
    S._fsync_tree(path)
    S._fsync_dir(path.parent)
    atomic_write_text(Path(root) / S.LATEST, path.name)
    S._fsync_dir(root)
    if keep_previous:
        return
    for old in Path(root).glob("step_*"):
        if old.name in (path.name, (Path(root) / S.LATEST).read_text().strip()):
            continue
        for _ in range(3):
            try:
                shutil.rmtree(old)
                break
            except OSError:
                time.sleep(1)  # an orphan left here is removed by a later commit


RESTART_PREFIX = "dog-run-s1-D2W512-"  # parent regenerated 2026-12-21; checkpoint hash differs from the old W&B runs
RESTART_TAG = "restart1"


def restart_init(init):
    """Give the regenerated dog-run seed 1 small parent its own W&B runs; old runs stay untouched."""
    def wrapped(*a, **kw):
        name = kw.get("name") or ""
        if kw.get("id") and name.startswith(RESTART_PREFIX) and str(kw.get("project", "")).startswith("Experiment-3-Pilot-2"):
            import hashlib
            kw["id"] = hashlib.sha256((kw["id"] + ":" + RESTART_TAG).encode()).hexdigest()[:24]
            kw["name"] = name + "-" + RESTART_TAG
        return init(*a, **kw)
    return wrapped


def resume_active_run(verify):
    """Check the run that wandb.init opened: the pinned caller passes the id from before restart_init."""
    def wrapped(client, path, *a, **kw):
        return verify(client, f"{path.rsplit('/', 1)[0]}/{client.run.id}", *a, **kw)
    return wrapped


def install():
    import wandb
    wandb.init = restart_init(wandb.init)
    import infra.nrp.exp3_pilot2_pool as pool
    import experiments.exp12.state as state
    import experiments.exp12.trainer as trainer
    import experiments.exp12.exp3_pilot2_wandb as publish
    publish._verified_resume_offset = resume_active_run(publish._verified_resume_offset)
    pool.try_claim = lease_claim
    state.commit_state_dir = trainer.commit_state_dir = safe_commit
