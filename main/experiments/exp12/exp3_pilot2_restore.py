"""Restore a held-out parent through a checked source-compatibility bridge."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

WRITER_COMMIT = "8308fc16ea82f6ae7684dc10ec60779341048283"
_ALLOWED_ADDITIONS = (
    "main/docs/exp3_pilot2_",
    "main/experiments/exp12/exp3_pilot2_",
    "main/infra/nrp/exp3_pilot2_",
    "main/tests/test_exp3_pilot2_",
    "main/infra/kaggle/measure_pilot_gpu.py",
    "main/notebooks/exp3_pilot2_memory_proxy/",
)


def verify_source_compatibility(repo, writer_commit, runner_commit):
    """Require all writer files unchanged and a clean, pinned runner checkout."""
    repo = str(repo)
    def git(*args):
        return subprocess.check_output(["git", "-C", repo, *args], text=True)
    if writer_commit != WRITER_COMMIT:
        raise ValueError("unapproved held-out checkpoint writer")
    if git("rev-parse", "HEAD").strip() != runner_commit:
        raise ValueError("Pilot 2 runner commit mismatch")
    if git("status", "--porcelain", "--untracked-files=all").strip():
        raise ValueError("Pilot 2 runner checkout is not clean")
    diff = git("diff", "--name-status", "--no-renames", writer_commit, runner_commit)
    for line in diff.splitlines():
        kind, path = line.split("\t", 1)
        if kind != "A" or not any(path.startswith(prefix) for prefix in _ALLOWED_ADDITIONS):
            raise ValueError("checkpoint writer source changed: " + path)


def restore_parent(receipt, checkpoint, heldout):
    """Use unchanged held-out code after verifying both source identities.

    The caller separately verifies checkpoint, payload, and held-out hashes.
    A temporary root supplies the existing held-out archive; no new data is
    collected and the source checkpoint remains read-only.
    """
    from experiments.exp12.precision import set_matmul_precision
    from experiments.exp12.replay_exp2_heldout import HeldoutReplayPilot
    from experiments.exp12.replay_exp2_pilot import compose_replay_config

    repo = Path(__file__).resolve().parents[3]
    runner_commit = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    verify_source_compatibility(repo, receipt["parent_source_commit"], runner_commit)
    parent_manifest = Path(os.environ["EXP3_PARENT_MANIFEST"]).resolve(strict=True)
    if hashlib.sha256(parent_manifest.read_bytes()).hexdigest() != receipt["parent"]["manifest_sha256"]:
        raise ValueError("Pilot 2 parent manifest digest mismatch")
    marker = json.loads((Path(heldout).parent / "heldout_protocol.json").read_text())
    identity = marker["identity"]
    if marker["parent_manifest_sha256"] != receipt["parent"]["manifest_sha256"]:
        raise ValueError("Pilot 2 held-out protocol manifest mismatch")
    checkpoint_manifest = json.loads((Path(checkpoint) / "online_exp2_manifest.json").read_text())
    scratch = tempfile.TemporaryDirectory(prefix="exp3-pilot2-parent-")
    reference = None
    try:
        root = Path(scratch.name) / "reference"
        root.mkdir()
        shutil.copyfile(Path(heldout).parent / "heldout_protocol.json", root / "heldout_protocol.json")
        shutil.copyfile(heldout, root / "heldout_reference.npz")
        set_matmul_precision()
        reference = HeldoutReplayPilot(compose_replay_config(identity), root, parent_manifest,
                                      identity, checkpoint_count=marker["checkpoint_count"])
        if (reference.parent != receipt["parent"] or
                reference.config_hash != checkpoint_manifest["config_sha256"] or
                reference.source_hash != checkpoint_manifest["source_sha256"]):
            raise ValueError("Pilot 2 parent/source/config compatibility mismatch")
        # The source tree's writer files are byte-identical, as verified above.
        # Keep the original writer identity for the existing strict restore;
        # the runner commit is recorded separately in the Pilot 2 binding.
        reference.source_commit = receipt["parent_source_commit"]
        reference.restore(checkpoint)
        reference._pilot2_scratch = scratch
        return reference
    except BaseException:
        if reference is not None:
            reference.trainer.close()
        scratch.cleanup()
        raise
