"""Validate the provenance and bytes of a selected held-out Pilot 2 parent."""
import hashlib
import json
from pathlib import Path

from .exp3_pilot2_design import CHECKPOINT_UPDATES


def verified_parent_payload(checkpoint, heldout, reference, expected_commit, *, expected_updates=CHECKPOINT_UPDATES):
    """Return shadow bytes after checking them against a held-out reference."""
    checkpoint = Path(checkpoint)
    manifest = json.loads((checkpoint / "online_exp2_manifest.json").read_text())
    expected = {
        "protocol": "exp2-heldout-v1",
        "source_commit": expected_commit,
        "parent": reference.parent,
        "config_sha256": reference.config_hash,
        "source_sha256": reference.source_hash,
        "offline_critic_updates": expected_updates,
        "heldout_sha256": reference.heldout_sha,
    }
    for field, value in expected.items():
        if manifest.get(field) != value:
            raise ValueError(f"Pilot 2 checkpoint has incompatible {field}: {checkpoint}")
    if expected_updates not in manifest.get("checkpoints", ()):
        raise ValueError(f"Pilot 2 checkpoint step absent from held-out schedule: {checkpoint}")
    with Path(heldout).open("rb") as archive:
        if hashlib.file_digest(archive, "sha256").hexdigest() != expected["heldout_sha256"]:
            raise ValueError("Pilot 2 held-out replay digest mismatch")
    payload = (checkpoint / "online_exp2.msgpack").read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest.get("payload_sha256"):
        raise ValueError("Pilot 2 shadow payload digest mismatch")
    return payload
