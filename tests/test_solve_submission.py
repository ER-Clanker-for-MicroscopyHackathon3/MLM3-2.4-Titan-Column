"""Unit tests for the official ColumnClient HTTP submission adapter (solve_submission.py)."""
from __future__ import annotations

import base64
import json
import math
import sys
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("temgym_core")

_TALOS = Path(__file__).resolve().parents[1] / "external" / "EDMORE" / "vendor" / "talos-twin"
if _TALOS.exists() and str(_TALOS) not in sys.path:
    sys.path.insert(0, str(_TALOS))

from titanlab.temgym import column_fit as CF
from titanlab.temgym import solve_submission as SS


class _FakeServerState:
    """Minimal mock of tem_twin3.column_oracle.server.Service (zero ColumnOracle)."""

    def __init__(self, level: str = "L1", seed: int = 7):
        self.level = level
        self.seed = seed
        self.acquisitions = 0
        self.budget_used = 0.0
        self.calls: list[tuple[str, dict]] = []
        self.keys = CF.TG.level_keys(level)
        self.hidden = {}
        self.nominal = {}
        for el, fld in self.keys:
            self.hidden.setdefault(el, []).append(fld)
            self.nominal.setdefault(el, {})[fld] = 1.0

    def handle(self, method: str, args: dict):
        self.calls.append((method, dict(args)))
        if method == "truth":
            raise AssertionError("HTTP submission adapter must NEVER call truth()!")
        if method == "info":
            return {"level": self.level, "seed": self.seed, "budget": 3000, "acquisitions": self.acquisitions, "budget_used": self.budget_used}
        if method == "nominal":
            return self.nominal
        if method == "hidden_parameters":
            return self.hidden
        if method in ("set_lens", "set_deflector", "set_specimen", "set_ht_offset", "reset"):
            return {"ok": True}
        if method == "acquire":
            assert "seed" not in args, "HTTP acquire() must never pass shot_seed!"
            self.acquisitions += 1
            exp_s, bn = float(args.get("exposure_s", 0.01)), int(args.get("binning", 8))
            cost = max(1, int(exp_s // 5)) / math.sqrt(bn)
            self.budget_used += cost
            # Test transport, not image reconstruction. Keep larger rosters cheap.
            n = min(128, 4096 // bn)
            img = np.zeros((n, n), dtype="<u4")
            img[n // 2 - 2 : n // 2 + 2, n // 2 - 2 : n // 2 + 2] = 5000
            return {
                "cost": cost,
                "budget_used": round(self.budget_used, 6),
                "image_b64": base64.b64encode(zlib.compress(img.tobytes(), 1)).decode(),
                "shape": [n, n],
                "pixel_size_m": 14e-6 * bn,
                "electrons": float(img.sum()),
                "beam_current_A": 1.0e-9,
            }
        raise ValueError(f"Unknown method: {method}")


def _start_mock_server(state: _FakeServerState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            res = state.handle(req["method"], req.get("args") or {})
            body = json.dumps({"ok": True, "result": res}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def test_weighted_acquisition_cost_formula():
    assert math.isclose(SS.weighted_acquisition_cost(0.01, 1), 1.0)
    assert math.isclose(SS.weighted_acquisition_cost(0.01, 4), 0.5)
    assert math.isclose(SS.weighted_acquisition_cost(0.01, 16), 0.25)
    assert math.isclose(SS.weighted_acquisition_cost(10.0, 4), 2.0 / 2.0)


@pytest.mark.parametrize("name,shots,dimension", [("L1", 36, 18), ("L2", 60, 33), ("L3", 88, 52)])
def test_http_adapter_end_to_end_and_early_fallback(tmp_path: Path, monkeypatch, name, shots, dimension):
    state = _FakeServerState(level=name, seed=7)
    for fields in state.nominal.values():
        fields.pop("hysteresis", None)
    srv, url = _start_mock_server(state)
    out_path = tmp_path / "submission.json"

    def fake_solve(fit_obs, *, level, holdout_observations=None, verbose=True):
        # Verify early valid fallback ALREADY exists on disk before solver finishes!
        assert out_path.exists()
        fb = json.loads(out_path.read_text())
        assert fb["level"] == name and fb["seed"] == 7
        assert fb["acquisitions"] == round(state.budget_used, 3)
        assert len(fb["identifiability"]) == dimension
        keys = CF.TG.level_keys(level)
        return {
            "level": level, "keys": keys,
            "est_phys": np.ones(len(keys)) * 1.25,
            "std_phys": [0.02 * SS.PRIOR_RULES[k](state.nominal[el]) for el, k in keys],
            "u_std": np.ones(len(keys)) * 0.02, "fit_pixels": 512, "fit_chi2_px": 1.35, "min_eig": 25.0,
            "alpha_ap": 1.0015, "layer_restarts": 0, "joint_restarts": 0,
            "selected_joint_start": 0, "holdout": None, "elapsed_s": 0.1,
        }

    monkeypatch.setattr(CF, "solve_column", fake_solve)
    try:
        rc = SS.run_submission(["--level", name, "--seed", "7", "--url", url, "--out", str(out_path), "--team", "test-team"])
        assert rc == 0
    finally:
        srv.shutdown()

    sub = json.loads(out_path.read_text())
    assert sub["team"] == "test-team"
    assert sub["level"] == name and sub["seed"] == 7
    assert state.acquisitions == shots
    assert sub["acquisitions"] == round(state.budget_used, 3)
    # A fallback also returns 0. Check that the *fitted* result was written.
    assert len(sub["identifiability"]) == dimension
    assert set(sub["identifiability"].values()) == {"well"}
    assert all(v[0] == 1.25 for e in sub["estimates"].values() for v in e.values())
    assert all(m != "truth" for m, _ in state.calls)
    assert all("seed" not in a for m, a in state.calls if m == "acquire")
    assert 0.0 < state.budget_used < 60.0


def test_cli_strict_guards():
    p = SS.build_arg_parser()
    assert p.allow_abbrev is False
    with pytest.raises(SystemExit):
        p.parse_args(["--level", "L1", "--seed", "7", "--url", "http://127.0.0.1:8790", "--local", "--out", "x.json"])


def test_https_url_parsing_without_path():
    c = SS._connect_http_client("https://oracle.example.org")
    assert c._inner.url == "https://oracle.example.org/call"
    c2 = SS._connect_http_client("https://oracle.example.org:8443/prefix/")
    assert c2._inner.url == "https://oracle.example.org:8443/prefix/call"


def test_hidden_seed_and_acquisition_error_keeps_reconciled_fallback(tmp_path: Path, capsys):
    state = _FakeServerState(level="L1", seed=7)
    orig_handle = state.handle

    def failing_handle(method: str, args: dict):
        if method == "info":
            out = orig_handle(method, args)
            out["seed"] = "redacted"  # Secret-seed server hides numeric seed
            return out
        if method == "acquire" and state.acquisitions >= 3:
            raise RuntimeError("simulated budget/network failure")
        return orig_handle(method, args)

    state.handle = failing_handle
    srv, url = _start_mock_server(state)
    out_path = tmp_path / "fallback_sub.json"
    try:
        rc = SS.run_submission(["--level", "L1", "--seed", "7", "--url", url, "--out", str(out_path)])
        assert rc == 0
    finally:
        srv.shutdown()

    sub = json.loads(out_path.read_text())
    assert sub["level"] == "L1" and sub["seed"] == 7
    assert state.acquisitions == 3
    assert sub["acquisitions"] == round(state.budget_used, 3)
    assert len(sub["identifiability"]) == 18
    stdout_obj = json.loads(capsys.readouterr().out)
    assert stdout_obj["status"] == "fallback_kept"
    assert "acquisition_error" in stdout_obj["reason"]
    assert stdout_obj["server_budget_used"] == pytest.approx(state.budget_used)


def test_nominal_fallback_hysteresis_only_zero_default():
    # L3 omits hysteresis from public_nominal (default 0.0), but other missing keys must raise KeyError
    nom = {"c1_lens": {"z_mm": 100.0, "half_width_mm": 5.0, "gain": 1.0}}
    sub = SS.build_nominal_fallback("L3", 7, "t", nom, {"c1_lens": ["z_mm", "hysteresis"]})
    assert sub["estimates"]["c1_lens"]["hysteresis"][0] == 0.0
    with pytest.raises(KeyError):
        SS.build_nominal_fallback("L3", 7, "t", nom, {"c1_lens": ["missing_param"]})


@pytest.mark.parametrize("failure", ["lost_response", "interrupt", "mispriced", "no_final_meter"])
def test_accounting_survives_transport_fault(tmp_path, monkeypatch, failure):
    state = _FakeServerState()
    out = tmp_path / "receipt.json"

    class Faulty:
        def info(self):
            values = state.handle("info", {})
            if state.acquisitions and failure == "no_final_meter":
                values.pop("budget_used")
            return values

        def nominal(self):
            return state.nominal

        def hidden_parameters(self):
            return state.hidden

        def acquire(self, **args):
            if state.acquisitions and failure == "interrupt":
                raise KeyboardInterrupt
            receipt = state.handle("acquire", args)
            if failure == "lost_response":
                raise TimeoutError("charged but no response")
            if failure == "mispriced":
                receipt["cost"] = 0.75
            return receipt

    client = SS._PublicTrackedClient(Faulty(), allow_shot_seed=False)
    monkeypatch.setattr(SS, "_connect_http_client", lambda *a, **k: client)
    monkeypatch.setattr(CF, "build_schedule", lambda level: [4, 16])
    monkeypatch.setattr(CF, "acquire_via_public_client", lambda c, bn, **k: c.acquire(binning=bn))
    monkeypatch.setattr(CF, "solve_column", lambda *a, **k: pytest.fail("unconfirmed cost"))
    args = ["--url", "http://127.0.0.1", "--level", "L1", "--seed", "7", "--out", str(out)]
    if failure == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            SS.run_submission(args)
    else:
        assert SS.run_submission(args) == 0
    data = json.loads(out.read_text())
    assert data["acquisitions"] == state.budget_used == (0.75 if failure == "no_final_meter" else 0.5)
    assert set(data["identifiability"].values()) == {"not"}


def test_retry_charged_at_actual_binning(tmp_path, monkeypatch):
    state = _FakeServerState()
    orig = state.handle

    def dark_once(method, args):
        value = orig(method, args)
        if method == "acquire" and state.acquisitions == 1:
            value["image_b64"] = base64.b64encode(zlib.compress(bytes(128*128*4))).decode()
        return value

    state.handle = dark_once
    spec = next(sp for sp in CF.build_schedule("L1") if sp["deflector"])
    monkeypatch.setattr(CF, "build_schedule", lambda level: [spec])

    def fail_solver(*args, **kwargs):
        raise ValueError("solver failed after retry")

    monkeypatch.setattr(CF, "solve_column", fail_solver)
    out = tmp_path / "retry.json"
    server, url = _start_mock_server(state)
    try:
        assert SS.run_submission(["--level", "L1", "--url", url, "--seed", "7", "--out", str(out)]) == 0
    finally:
        server.shutdown()
        server.server_close()
    assert state.acquisitions == 2
    assert json.loads(out.read_text())["acquisitions"] == round(2 / math.sqrt(spec["binning"]), 3)


@pytest.mark.parametrize("level,size", [("L1", 18), ("L2", 33), ("L3", 52)])
def test_official_entry_point_on_budget_denial(tmp_path, monkeypatch, level, size):
    """Run the actual script, client and HTTP handler but no camera or optimizer."""
    from checks import http_budget_smoke

    state = _FakeServerState(level, seed=3)

    class BudgetService:
        lock = threading.Lock()

        def call(self, method, args):
            if method == "acquire" and state.acquisitions == 2:
                raise RuntimeError("acquisition budget of 0.75 full acquisitions")
            return state.handle(method, args)

    monkeypatch.setattr(http_budget_smoke, "Service", lambda *a, **k: BudgetService())
    http_budget_smoke.check(level, size, tmp_path)
