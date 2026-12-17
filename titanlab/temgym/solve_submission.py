"""Official ColumnClient HTTP submission entry point for Titan L1, L2, and L3.

Compatible with frozen ``titanlab.temgym.column_fit`` (v5 or v6) without modifying solver
code. In ``--url`` mode this module talks ONLY to the remote HTTP server via
``ColumnClient`` (never constructs ``ColumnOracle``, never passes ``shot_seed``, never calls
``truth()``), writes an early valid nominal fallback JSON atomically before solving,
tracks exact raw and weighted acquisition budgets, and reconciles against server ``info()``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import time
import urllib.parse
from pathlib import Path
from typing import Any, Sequence

from . import column_fit as CF


PRIOR_RULES = {
    "z_mm": lambda nom: 2.0,
    "half_width_mm": lambda nom: 0.15 * float(nom.get("half_width_mm", 1.0)),
    "gain": lambda nom: 0.05,
    "hysteresis": lambda nom: 0.002,
    "gain_mT_per_unit": lambda nom: 0.10 * float(nom.get("gain_mT_per_unit", 0.1)),
    "rotation_deg": lambda nom: 5.0,
}


def weighted_acquisition_cost(exposure_s: float, binning: int) -> float:
    """Challenge weighted budget formula: ``max(1, floor(exposure_s / 5)) / sqrt(binning)``."""
    return float(max(1, math.floor(float(exposure_s) / 5.0))) / math.sqrt(float(binning))


def _quantity(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid or missing {name}")
    return value


def _meter(info, args):
    """Only trust receipts belonging to this session. The seed can be redacted."""
    if info.get("level") != args.level:
        raise ValueError("Server level mismatch")
    seed = info.get("seed")
    if isinstance(seed, (int, float)) and seed != args.seed:
        raise ValueError("Server seed mismatch")
    raw = info.get("acquisitions")
    if type(raw) is not int or raw < 0:
        raise ValueError("Invalid or missing acquisition count")
    return raw, _quantity(info.get("budget_used"), "budget_used")


def _remaining(info, local_remaining):
    """Do not extend a pre-existing server clock. Reserve time for the final write."""
    if info.get("time_limit_s") is None:
        return local_remaining
    available = _quantity(info["time_limit_s"], "time_limit_s") - _quantity(info.get("elapsed_s"), "elapsed_s")
    return min(local_remaining, available - 5.0)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    raw = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    tmp.write_text(raw, encoding="utf-8")
    os.replace(tmp, path)


def build_nominal_fallback(level: str, seed: int, team: str, nominal: dict, hidden_params: dict, acquisitions: float = 0.) -> dict[str, Any]:
    """Build a valid, schema-compliant nominal fallback submission from public metadata only."""
    estimates, ident = {}, {}
    for el, fields in hidden_params.items():
        nom = nominal.get(el, {})
        estimates[el] = {k: [float(nom.get(k, 0.0) if k == "hysteresis" else nom[k]), float(PRIOR_RULES[k](nom))] for k in fields}
        for k in fields:
            ident[f"{el}.{k}"] = "not"
    return {
        "team": team,
        "level": level,
        "seed": int(seed),
        "acquisitions": round(float(acquisitions), 3),
        "estimates": estimates,
        "identifiability": ident,
    }


def _validate_output(sub, fallback):
    """Check the serialized physical widths against the public prior, not an internal fit tag."""
    for key in ("level", "team", "seed", "acquisitions"):
        if sub[key] != fallback[key]:
            raise ValueError(f"Wrong {key} in result")
    estimates = sub["estimates"]
    if estimates.keys() != fallback["estimates"].keys() or sub["identifiability"].keys() != fallback["identifiability"].keys():
        raise ValueError("Wrong result roster")
    for element, fields in fallback["estimates"].items():
        if estimates[element].keys() != fields.keys():
            raise ValueError(f"Wrong result fields for {element}")
        for field, (_, prior) in fields.items():
            value, sigma = estimates[element][field]
            if not math.isfinite(value) or not math.isfinite(sigma) or sigma <= 0:
                raise ValueError(f"Invalid estimate for {element}.{field}")
            ratio = sigma / prior
            label = "well" if ratio < 0.1 else ("coarse" if ratio < 0.5 else "not")
            if sub["identifiability"][f"{element}.{field}"] != label:
                raise ValueError(f"Inconsistent label for {element}.{field}")


class _PublicTrackedClient:
    """Strict public-only client wrapper tracking raw & weighted acquisitions.

    Strips ``seed`` on HTTP calls so remote ``ColumnClient.acquire(exposure_s, binning)``
    never receives unsupported arguments, and never exposes ``truth()`` or internal state.
    """

    def __init__(self, inner: Any, *, allow_shot_seed: bool):
        self._inner = inner
        self._allow_shot_seed = allow_shot_seed
        self.raw_acquisitions = 0
        self.weighted_budget = 0.0
        self.on_receipt = None

    def info(self) -> dict[str, Any]:
        return self._inner.info() if hasattr(self._inner, "info") else {}

    def nominal(self) -> dict[str, Any]:
        return self._inner.nominal() if hasattr(self._inner, "nominal") else self._inner.public_nominal

    def hidden_parameters(self) -> dict[str, Any]:
        return self._inner.hidden_parameters() if hasattr(self._inner, "hidden_parameters") else self._inner.hidden_parameters

    def set_lens(self, name: str, excitation: float) -> Any:
        return self._inner.set_lens(name, float(excitation))

    def set_deflector(self, name: str, x: float, y: float) -> Any:
        return self._inner.set_deflector(name, float(x), float(y))

    def set_specimen(self, inserted: bool) -> Any:
        return self._inner.set_specimen(bool(inserted))

    def set_ht_offset(self, volts: float) -> Any:
        return self._inner.set_ht_offset(float(volts))

    def reset(self) -> Any:
        return self._inner.reset()

    def acquire(self, exposure_s: float = CF.EXPOSURE_S, binning: int = 8, seed: int | None = None) -> dict[str, Any]:
        if self._allow_shot_seed and seed is not None:
            out = self._inner.acquire(exposure_s=float(exposure_s), binning=int(binning), seed=int(seed))
        else:
            out = self._inner.acquire(exposure_s=float(exposure_s), binning=int(binning))
        self.raw_acquisitions += 1
        cost = weighted_acquisition_cost(exposure_s, binning)
        self.weighted_budget += cost
        if self.on_receipt is not None:
            self.on_receipt(out, cost)
        return out


def _connect_http_client(url: str, timeout: float = 180.0) -> _PublicTrackedClient:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Invalid server URL: {url!r}")
    from tem_twin3.column_oracle.client import ColumnClient
    port = parsed.port or (443 if parsed.scheme == "https" else 8790)
    client = ColumnClient(host=parsed.hostname, port=port, timeout=timeout)
    base = f"{parsed.scheme}://{parsed.hostname}" + (f":{parsed.port}" if parsed.port else "")
    path = parsed.path.rstrip("/")
    client.url = f"{base}{path}" if path.endswith("/call") else f"{base}{path}/call"
    return _PublicTrackedClient(client, allow_shot_seed=False)


def _connect_local_client(level: str, seed: int) -> _PublicTrackedClient:
    from tem_twin3.column_oracle.oracle import ColumnOracle
    return _PublicTrackedClient(ColumnOracle(level=level, seed=int(seed)), allow_shot_seed=True)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Official ColumnClient HTTP submission runner for TemGymCore+JAX column_fit", allow_abbrev=False)
    p.add_argument("--level", choices=("L1", "L2", "L3"), required=True)
    p.add_argument("--seed", type=int, required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--url", type=str, help="Remote ColumnOracle HTTP server URL (e.g. http://127.0.0.1:8790).")
    mode.add_argument("--local", action="store_true", help="Local in-process practice ColumnOracle (public methods only).")
    p.add_argument("--out", type=Path, required=True, help="Output path for the official submission JSON.")
    p.add_argument("--team", type=str, default="temgym-column-fit")
    p.add_argument("--include-holdouts", action="store_true", help="Also acquire and evaluate the 8 holdout frames (default: off to minimize budget).")
    p.add_argument("--time-budget-s", type=float, default=4800.0, help="Soft wall-clock reserve safely inside the 5400s limit.")
    p.add_argument("--timeout-s", type=float, default=180.0, help="HTTP request timeout in seconds.")
    return p


def run_submission(argv: Sequence[str] | None = None) -> int:
    t0 = time.perf_counter()
    args = build_arg_parser().parse_args(argv)
    if not all(math.isfinite(v) and v > 0 for v in (args.timeout_s, args.time_budget_s)):
        raise ValueError("Timeout and time budget must be positive finite seconds")
    client = (_connect_local_client(args.level, args.seed) if args.local else
              _connect_http_client(args.url, timeout=args.timeout_s))

    # Never label one instrument's fallback as another level or seed.
    info0 = client.info()
    acq0, initial_cost = (0, 0.) if args.local else _meter(info0, args)
    deadline = t0 + _remaining(info0, args.time_budget_s)
    nominal, hidden = client.nominal(), client.hidden_parameters()
    if sorted((e, k) for e, fields in hidden.items() for k in fields) != sorted(CF.TG.level_keys(args.level)):
        raise ValueError("Public parameter roster does not match level")
    fallback = build_nominal_fallback(args.level, args.seed, args.team, nominal, hidden,
                                      acquisitions=initial_cost)
    _validate_output(fallback, fallback)
    _atomic_write_json(args.out, fallback)

    def checkpoint(receipt, frame_cost):
        # A retry inside the frozen solver is also a charged image. Preserve
        # the latest confirmed total even if interrupted during acquisition.
        expected = initial_cost + client.weighted_budget
        reported = _quantity(receipt.get("budget_used"), "frame budget")
        if (abs(reported - expected) > 2e-6 or
                not math.isclose(_quantity(receipt.get("cost"), "frame cost"), frame_cost, abs_tol=1e-6)):
            raise ValueError("Frame budget receipt disagrees with local meter")
        fallback["acquisitions"] = round(reported, 3)
        _atomic_write_json(args.out, fallback)

    client.on_receipt = checkpoint

    # Graceful SIGTERM handler so container timeout leaves valid fallback intact
    prev_handler = signal.getsignal(signal.SIGTERM)
    def _on_term(_signum, _frame):
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, _on_term)

    def _safe_info() -> dict[str, Any]:
        try:
            return client.info()
        except Exception:
            return {}

    try:
        fit_specs = CF.build_schedule(args.level)
        ho_specs = CF.build_holdout_schedule(args.level) if args.include_holdouts else []
        fit_obs, ho_obs, acq_error = [], [], None
        try:
            for i, sp in enumerate(fit_specs):
                if time.perf_counter() - t0 >= 0.5 * (deadline - t0):
                    break
                fit_obs.append(CF.acquire_via_public_client(client, sp, shot_seed=1000 * args.seed + i, split="fit"))
            for i, sp in enumerate(ho_specs):
                if len(fit_obs) != len(fit_specs) or time.perf_counter() - t0 >= 0.6 * (deadline - t0):
                    break
                ho_obs.append(CF.acquire_via_public_client(client, sp, shot_seed=900000 + 1000 * args.seed + i, split="holdout"))
        except Exception as exc:
            acq_error = f"{type(exc).__name__}: {exc}"

        # Reconcile raw acquisitions & server budget_used before solving and update fallback atomically
        info1 = _safe_info()
        total_acq = acq0 + client.raw_acquisitions
        # Official solve.py uses *weighted full acquisitions*, not frames.
        # A lost HTTP response may have been charged; info() is authoritative.
        expected = initial_cost + client.weighted_budget
        confirmed = None
        if not args.local:
            try:
                raw, charged = _meter(info1, args)
                if raw < total_acq or charged < expected - 2e-6:
                    raise ValueError("Stale final receipt")
                if abs(charged - expected) > 2e-6 or raw != total_acq:
                    acq_error = acq_error or "Server and local acquisition meters disagree"
                total_acq, confirmed = raw, charged
                fallback["acquisitions"] = round(charged, 3)
                now = time.perf_counter()
                deadline = now + _remaining(info1, deadline - now)
            except ValueError as exc:
                acq_error = acq_error or str(exc)
        _atomic_write_json(args.out, fallback)

        # Keep early valid fallback if acquisition errored, was truncated, or solve time reserve is exhausted
        solve_reserve_s = max(60.0, 0.10 * args.time_budget_s)
        if (acq_error is not None or len(fit_obs) != len(fit_specs) or len(ho_obs) != len(ho_specs)
                or time.perf_counter() >= deadline - solve_reserve_s):
            reason = f"acquisition_error:{acq_error}" if acq_error else "time_budget"
            print(json.dumps({
                "status": "fallback_kept", "reason": reason, "acquisitions": total_acq,
                "local_raw_acquisitions": client.raw_acquisitions,
                "weighted_budget": round(client.weighted_budget, 4),
                "server_budget_used": confirmed,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }, indent=2))
            return 0

        try:
            res = CF.solve_column(fit_obs, level=args.level, holdout_observations=ho_obs or None, verbose=True)
            # A finite prior and covariance do not establish detector support.
            if not (res["fit_pixels"] > 0 and math.isfinite(res["fit_chi2_px"])):
                raise ValueError("No supported detector fit")
            # The frozen benchmark formatter coerces its argument to integer.
            sub = CF.format_submission(res, team=args.team, seed=args.seed, acquisitions=total_acq)
            sub["acquisitions"] = fallback["acquisitions"]
            _validate_output(sub, fallback)
            if time.perf_counter() >= deadline:
                raise TimeoutError("Fit exceeded the time budget")
        except Exception as exc:
            print(json.dumps({
                "status": "fallback_kept", "reason": f"solver_error:{type(exc).__name__}: {exc}",
                "acquisitions": total_acq, "weighted_budget": round(client.weighted_budget, 4),
                "server_budget_used": confirmed, "elapsed_s": round(time.perf_counter() - t0, 2),
            }, indent=2))
            return 0
        _atomic_write_json(args.out, sub)

        summary = {
            "status": "ok",
            "level": args.level,
            "seed": args.seed,
            "team": args.team,
            "acquisitions": total_acq,
            "local_raw_acquisitions": client.raw_acquisitions,
            "weighted_budget": round(client.weighted_budget, 4),
            "server_budget_used": confirmed,
            "fit_chi2_px": round(float(res["fit_chi2_px"]), 4),
            "min_eig": round(float(res["min_eig"]), 4),
            "alpha_ap": round(float(res["alpha_ap"]), 6),
            "layer_restarts": int(res["layer_restarts"]),
            "joint_restarts": int(res["joint_restarts"]),
            "selected_joint_start": res.get("selected_joint_start"),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        print(json.dumps(summary, indent=2))
        return 0
    finally:
        signal.signal(signal.SIGTERM, prev_handler)


if __name__ == "__main__":
    raise SystemExit(run_submission())
