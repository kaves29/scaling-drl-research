"""Crash-consistent branch-group snapshots and append-only raw JSONL segments."""
import hashlib
import json
import os
import pickle
import tempfile
from pathlib import Path


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class _HashingWriter:
    """Hash the exact append-only bytes accepted by the temporary file."""

    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()

    def write(self, data):
        n = self.stream.write(data)
        if n != memoryview(data).nbytes:
            raise OSError("short journal write")
        self.digest.update(data)
        return n


def _publish(directory, writer, suffix):
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            sink = _HashingWriter(stream)
            writer(sink)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink()
            raise
    digest = sink.digest.hexdigest()
    os.replace(temporary, directory / (digest + suffix))
    return digest


class BranchJournal:
    """A matched pair shares a single commit pointer and resumes together."""
    def __init__(self, directory, binding):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.binding = json.loads(json.dumps(binding, allow_nan=False, sort_keys=True))
        self.pointer = self.directory / "LATEST.json"
        self.entry = None
        if self.pointer.exists():
            self.entry = json.loads(self.pointer.read_text())
            if self.entry["version"] != 1 or self.entry["binding"] != self.binding:
                raise ValueError("Pilot 2 resume source, parent or branch binding mismatch")

    def _checked(self, digest, suffix):
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("invalid Pilot 2 checkpoint digest")
        path = self.directory / (digest + suffix)
        if _digest(path) != digest:
            raise ValueError("Pilot 2 checkpoint or raw log integrity failure")
        return path

    def restore(self):
        if self.entry is None:
            return None
        for segment in self.entry["segments"]:
            self._checked(segment, ".jsonl")
        with self._checked(self.entry["state"], ".pkl").open("rb") as stream:
            return pickle.load(stream)

    def rows(self):
        for segment in self.entry["segments"] if self.entry else ():
            with self._checked(segment, ".jsonl").open() as stream:
                for row in stream:
                    yield json.loads(row)

    def save(self, state, rows):
        def write_rows(stream):
            for row in rows:
                stream.write((json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n").encode())

        segments = list(self.entry["segments"]) if self.entry else []
        if rows:
            segments.append(_publish(self.directory, write_rows, ".jsonl"))
        state_hash = _publish(self.directory, lambda f: pickle.dump(state, f, protocol=5), ".pkl")
        entry = dict(version=1, binding=self.binding, segments=segments, state=state_hash)
        prior = self.entry or {}
        health = dict(prior.get("health", dict(updates=0, invalid=0, skipped=0, zero=0, scaled=0)))
        for row in rows:
            for update in row.get("updates", ()):
                reason = update.get("skip_reason")
                health["updates"] += 1
                health["invalid"] += int(reason == "invalid_kl")
                health["skipped"] += int(reason is not None)
                health["zero"] += int(update["scale"] == 0)
                health["scaled"] += int(0 < update["scale"] < 1)
        health["invalid_fraction"] = health["invalid"] / max(1, health["updates"])
        health["flagged"] = health["invalid"] > 0
        if health["flagged"] and not prior.get("health", {}).get("flagged"):
            print("PILOT2_INVALID_KL", self.directory.name, health, flush=True)
        entry["health"] = health
        entry["hardware"] = json.loads(os.environ.get("PILOT2_HARDWARE", "[]"))
        with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as stream:
            stream.write(json.dumps(entry, sort_keys=True, allow_nan=False).encode())
            stream.flush()
            os.fsync(stream.fileno())
            temporary = Path(stream.name)
        _sync_directory(self.directory)
        os.replace(temporary, self.pointer)
        _sync_directory(self.directory)
        previous = self.entry
        self.entry = entry
        if previous and previous["state"] != state_hash:
            (self.directory / (previous["state"] + ".pkl")).unlink(missing_ok=True)
