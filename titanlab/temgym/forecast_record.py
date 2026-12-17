"""Optional private, append-free prediction records for a single synthetic level.

The manifest commits to exact bytes. Independent custody and recording the
manifest digest externally before scoring remain the operator's responsibility.
"""
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os


def _write(path, payload):
    raw = (json.dumps(payload, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode()
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0), 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return sha256(raw).hexdigest()


class ForecastRecord:
    """Reserve a new private directory before any acquisition. Never overwrite."""

    def __init__(self, path, summary, keys, solver_path):
        self.path = path
        self.summary = summary.copy()
        self.seeds = tuple(summary["seeds"])
        self.keys = set(keys)
        self.records = []
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Expected distinct seeds")
        self.solver = sha256(solver_path.read_bytes()).hexdigest()
        path.mkdir(mode=0o700, exist_ok=False)

    def save(self, submission, fit_attempts, holdout_attempts):
        index = len(self.records)
        if (index >= len(self.seeds) or submission["seed"] != self.seeds[index]
                or submission["level"] != self.summary["level"]):
            raise ValueError("Unexpected forecast identity or order")
        if (fit_attempts < self.summary["n_fit_shots"] or holdout_attempts < self.summary["n_holdout_shots"]
                or submission["acquisitions"] != fit_attempts + holdout_attempts):
            raise ValueError("Inconsistent exposure count")
        estimates = {(e, k): values for e, item in submission["estimates"].items()
                     for k, values in item.items()}
        if set(estimates) != self.keys:
            raise ValueError("Incomplete forecast")
        for value, width in estimates.values():
            if not (math.isfinite(value) and math.isfinite(width) and width > 0):
                raise ValueError("Invalid prediction or uncertainty")
        name = f"prediction-{index:04d}.json"
        digest = _write(self.path / name, submission)
        self.records.append(dict(seed=submission["seed"], file=name, sha256=digest,
                                 fit_attempts=fit_attempts, holdout_attempts=holdout_attempts,
                                 recorded_utc=datetime.now(timezone.utc).isoformat()))

    def finish(self):
        if len(self.records) != len(self.seeds):
            raise ValueError("Missing predictions")
        for row in self.records:
            path = self.path / row["file"]
            if path.is_symlink() or sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError("Prediction changed")
        manifest = dict(schema="temgym.private-forecast.1", plan=self.summary,
                        solver_sha256=self.solver, records=self.records,
                        recorded_utc=datetime.now(timezone.utc).isoformat())
        return _write(self.path / "manifest.json", manifest)
