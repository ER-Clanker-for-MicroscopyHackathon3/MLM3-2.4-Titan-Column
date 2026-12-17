"""HTTP submission guards, with in-memory receipts and no camera or optimizer."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

pytest.importorskip("jax")
pytest.importorskip("temgym_core")

from titanlab.temgym import solve_submission as SS


KEYS = SS.CF.TG.level_keys("L1")
MEANS, SIGMAS = SS.CF.TG.nominal_and_prior("L1")


class _Server:
    def __init__(self):
        self.initial = dict(level="L1", seed=7, acquisitions=0, budget_used=0.0,
                            budget=3000, time_limit_s=5400, elapsed_s=0.0)
        self.final = dict(self.initial, acquisitions=2, budget_used=0.75, elapsed_s=1.0)
        self.frames = [dict(cost=0.5, budget_used=0.5), dict(cost=0.25, budget_used=0.75)]
        self.count = 0

    def info(self):
        return (self.final if self.count else self.initial).copy()

    def nominal(self):
        result = {}
        for (element, field), value in zip(KEYS, MEANS):
            result.setdefault(element, {})[field] = float(value)
        return result

    def hidden_parameters(self):
        return {name: sorted(fields) for name, fields in self.nominal().items()}

    def acquire(self, *, exposure_s, binning):
        assert binning == (4, 16)[self.count]
        self.count += 1
        return self.frames[self.count - 1]


@pytest.fixture
def server(monkeypatch):
    state = _Server()
    client = SS._PublicTrackedClient(state, allow_shot_seed=False)
    monkeypatch.setattr(SS, "_connect_http_client", lambda *a, **k: client)
    monkeypatch.setattr(SS.CF, "build_schedule", lambda level: [4, 16])
    monkeypatch.setattr(SS.CF, "acquire_via_public_client", lambda c, bn, **k: c.acquire(binning=bn))
    monkeypatch.setattr(SS.CF, "solve_column", lambda *a, **k: pytest.fail("unexpected solve"))
    return state


def _run(out, url="http://127.0.0.1:8790"):
    return SS.run_submission(["--level", "L1", "--seed", "7", "--url", url, "--out", str(out)])


def test_empty_url_never_starts_local_oracle(tmp_path, monkeypatch):
    monkeypatch.setattr(SS, "_connect_local_client", lambda *a, **k: pytest.fail("local oracle"))
    out = tmp_path / "out.json"
    with pytest.raises((ValueError, SystemExit)) as exc:
        _run(out, "")
    if isinstance(exc.value, SystemExit):
        assert exc.value.code == 2
    assert not out.exists()


@pytest.mark.parametrize("override", [dict(level="L2"), dict(seed=8), dict(budget_used=-1),
                                      dict(acquisitions=False), dict(budget_used="0.0")])
def test_bad_initial_metadata_writes_nothing(server, tmp_path, override):
    server.initial.update(override)
    out = tmp_path / "out.json"
    with pytest.raises(ValueError):
        _run(out)
    assert server.count == 0 and not out.exists()


@pytest.fixture
def check_fallback(server, tmp_path, capsys):
    def check():
        out = tmp_path / "out.json"
        assert _run(out) == 0
        assert json.loads(capsys.readouterr().out)["status"] == "fallback_kept"
        data = json.loads(out.read_text(encoding="utf-8"))
        assert server.count == 2 and data["acquisitions"] == 0.75
        assert data["level"] == "L1" and data["seed"] == 7
        assert data["identifiability"] == {f"{el}.{k}": "not" for el, k in KEYS}
        expected = {}
        for (el, k), mean, sigma in zip(KEYS, MEANS, SIGMAS):
            expected.setdefault(el, {})[k] = [float(mean), float(sigma)]
        assert data["estimates"] == expected
    return check


@pytest.mark.parametrize("field,value", [
    ("budget_used", 0.5), ("budget_used", float("nan")), ("budget_used", "bad"),
    ("budget_used", None), ("acquisitions", None), ("acquisitions", 2.5),
    ("elapsed_s", 5400.0),
])
def test_unusable_final_receipt_or_expired_session(server, check_fallback, field, value):
    if value is None:
        del server.final[field]
    else:
        server.final[field] = value
    check_fallback()


@pytest.mark.parametrize("field", ["cost", "budget_used"])
def test_missing_frame_receipt_blocks_fit(server, check_fallback, field):
    del server.frames[-1][field]
    check_fallback()


def test_short_earlier_server_clock_controls_output(server, monkeypatch, check_fallback):
    # 600 s left on the server: sufficient to enter the fit, not to finish it.
    server.initial["elapsed_s"] = 4800.0
    server.final["elapsed_s"] = 4801.0
    clock = SimpleNamespace(perf_counter=lambda: 0.)
    monkeypatch.setattr(SS, "time", clock)

    def finish_late(*args, **kwargs):
        clock.perf_counter = lambda: 601.
        return dict(level="L1", keys=KEYS, est_phys=MEANS + 0.1, std_phys=SIGMAS * 0.5,
                    u_std=[0.5]*len(KEYS), fit_pixels=512, fit_chi2_px=1.0, min_eig=1.0, alpha_ap=1.0,
                    layer_restarts=0, joint_restarts=0)

    monkeypatch.setattr(SS.CF, "solve_column", finish_late)
    check_fallback()
    assert clock.perf_counter() == 601.


def test_missing_public_parameter_stops_before_charging(server, tmp_path, monkeypatch):
    roster = server.hidden_parameters()
    roster[KEYS[0][0]].remove(KEYS[0][1])
    monkeypatch.setattr(server, "hidden_parameters", lambda: roster)
    with pytest.raises(ValueError, match="roster"):
        _run(tmp_path / "out.json")
    assert server.count == 0


def test_nonzero_initial_receipt_survives_without_double_count(server, tmp_path, capsys):
    server.initial.update(acquisitions=2, budget_used=0.75)
    server.frames[0]["budget_used"] = 1.25
    server.frames[1]["budget_used"] = 1.50
    server.final.update(acquisitions=4, budget_used=1.50, elapsed_s=5400.)
    out = tmp_path / "out.json"
    assert _run(out) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["acquisitions"] == 4 and status["local_raw_acquisitions"] == 2
    assert status["weighted_budget"] == 0.75
    assert json.loads(out.read_text())["acquisitions"] == 1.5


@pytest.mark.parametrize("fault", ["wrong_key", "short", "wrong_label", "zero_sigma", "nan_sigma",
                                   "no_pixels", "infinite_loss"])
def test_invalid_fit_cannot_replace_nominal(monkeypatch, check_fallback, fault):
    result = dict(level="L1", keys=list(KEYS), est_phys=MEANS + 0.01, std_phys=SIGMAS * 0.5,
                  u_std=[0.5] * len(KEYS), fit_pixels=512, fit_chi2_px=1.0, min_eig=10.0, alpha_ap=1.0,
                  layer_restarts=0, joint_restarts=0)
    if fault == "wrong_key":
        result["keys"][0] = ("c1_lens", "gain")
    elif fault == "short":
        result["u_std"].pop()
    elif fault == "wrong_label":
        result["u_std"][0] = 0.01
    elif fault == "no_pixels":
        result["fit_pixels"] = 0
    elif fault == "infinite_loss":
        result["fit_chi2_px"] = float("inf")
    else:
        result["std_phys"][0] = 0.0 if fault == "zero_sigma" else float("nan")
    solve = Mock(return_value=result)
    monkeypatch.setattr(SS.CF, "solve_column", solve)
    check_fallback()
    solve.assert_called_once()
