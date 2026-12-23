"""Unit tests for the compressed TemGymCore+JAX column solver (titanlab.temgym.column_fit v5)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("temgym_core")

_TALOS = Path(__file__).resolve().parents[1] / "external" / "EDMORE" / "vendor" / "talos-twin"
if _TALOS.exists() and str(_TALOS) not in sys.path:
    sys.path.insert(0, str(_TALOS))

from titanlab.temgym import column_fit as CF
from titanlab.temgym import optics as TG

jax.config.update("jax_enable_x64", True)


def test_schedules_distinct_and_sha12_determinism():
    for lv, n_exp in (("L1", 36), ("L2", 60), ("L3", 88)):
        s = CF.build_schedule(lv)
        h = CF.build_holdout_schedule(lv)
        assert len(s) == n_exp and len(h) == 8
        uniq = {
            (tuple(sorted(r["lens"].items())), tuple(sorted(r["deflector"].items())), tuple(sorted(r["directions"].items())), r["specimen"], r["binning"])
            for r in s
        }
        assert len(uniq) == n_exp, f"{lv} has duplicate requested settings!"
    assert CF.schedule_sha12(CF.build_schedule("L3")) == "6653b906f309"
    assert CF.schedule_sha12(CF.build_schedule("L3")) != CF.schedule_sha12(CF.build_schedule("L3"), exposure_s=0.02)
    assert CF.main(["--level", "L3", "--dry-run"]) == 0


def test_cache_full_binding_and_cli_guards(tmp_path: Path):
    cache_file = tmp_path / "l1_s7.pkl"
    meta = {"level": "L1", "seed": 7, "fit_sha12": "aaa111bbb222", "holdout_sha12": "ccc333ddd444"}
    with pytest.raises(RuntimeError, match="--acquire"):
        CF.load_or_acquire_cache(cache_file, meta, allow_acquire=False)

    payload = CF.load_or_acquire_cache(cache_file, meta, acquire_fn=lambda: {"fit": [], "holdout": []}, allow_acquire=True)
    assert payload["seed"] == 7 and payload["holdout_sha12"] == "ccc333ddd444"
    assert CF.load_or_acquire_cache(cache_file, meta, allow_acquire=False)["fit_sha12"] == "aaa111bbb222"

    # Any mismatch in level, seed, fit_sha12, or holdout_sha12 must raise without --acquire
    for k, bad_v in (("level", "L2"), ("seed", 19), ("fit_sha12", "999999999999"), ("holdout_sha12", "000000000000")):
        with pytest.raises(RuntimeError, match="mismatch"):
            CF.load_or_acquire_cache(cache_file, meta | {k: bad_v}, allow_acquire=False)

    parser = CF.build_arg_parser()
    assert parser.allow_abbrev is False
    with pytest.raises(SystemExit):
        parser.parse_args(["--acq"])
    args = parser.parse_args(["--level", "L2", "--seeds", "7", "19", "--acquire", "--dry-run"])
    assert (args.level, args.seeds, args.acquire, args.dry_run) == ("L2", [7, 19], True, True)


def test_public_client_acquisition_boundary_and_retry():
    class StrictPublicClient:
        """Exposes ONLY the four official public challenge methods."""

        def __init__(self):
            self.calls = []
            self.n_acq = 0

        def set_lens(self, name: str, val: float): self.calls.append(("lens", name, val))
        def set_deflector(self, name: str, x: float, y: float): self.calls.append(("defl", name, x, y))
        def set_specimen(self, inserted: bool): self.calls.append(("spec", inserted))

        def acquire(self, exposure_s: float, binning: int, seed: int | None = None):
            self.n_acq += 1
            im = np.zeros((64, 64), dtype=np.float64)
            if self.n_acq >= 2:
                im[30:34, 30:34] = 5000.0
            return {"image": im, "pixel_size_m": 112e-6, "electrons": 8e4, "beam_current_A": 1.2e-9}

    client = StrictPublicClient()
    spec = {
        "id": "t-retry", "lens": CF.ZERO_POST_C2 | {"c3_lens": 0.5},
        "deflector": {"image_deflector_upper": (0.8, -0.4)}, "directions": {}, "specimen": False, "binning": 8,
    }
    ob = CF.acquire_via_public_client(client, spec, shot_seed=11, split="fit")
    assert ob.attempts == 2 and client.n_acq == 2
    assert ob.setting["deflector"]["image_deflector_upper"] == (0.4, -0.2)


def test_driven_gun_current_never_reenabled_when_fewer_than_two():
    im = np.zeros((64, 64), dtype=np.float64)
    im[30:34, 30:34] = 1e4
    raw = {"image": im, "pixel_size_m": 112e-6, "electrons": 1.6e5, "beam_current_A": 1e-9}
    ob_gd = CF.extract_observation(
        raw, setting={"lens": CF.ZERO_POST_C2, "deflector": {"gun_deflector": (0.5, 0.0)}, "directions": {}},
        specimen=False, shot_id="gd-only",
    )
    packed = CF.pack_dataset([ob_gd])
    assert packed["has_current"] is False and packed["log_i_centered"].size == 0


def test_oracle_prior_bounds_and_tight_alpha_ap():
    assert math.isclose(CF.ALPHA_AP_PRIOR_SIGMA, 0.003)
    u_low, u_high, u_mean, u_prec = CF.parameter_prior("L3")
    keys = TG.level_keys("L3")
    assert math.isclose(u_low[-1], -2.0) and math.isclose(u_high[-1], 2.0)  # [0.994, 1.006]
    for i, (_, fld) in enumerate(keys):
        if fld == "hysteresis":
            assert math.isclose(u_low[i], 0.25) and math.isclose(u_high[i], 2.50)
            assert math.isclose(u_mean[i], 1.375) and u_prec[i] > 2.0
        else:
            assert math.isclose(u_mean[i], 0.0) and math.isclose(u_prec[i], 1.0)


def test_run_lm_phase_refreshes_ev_on_small_step():
    """PR #158 regression: _run_lm_phase must recompute ev at the final accepted u even when du_n < tol."""
    target = np.array([0.05, -0.03], dtype=np.float64)

    def eval_px(u, blur=0.0, *, with_fisher=False):
        diff = u - target
        loss = 0.5 * float(np.sum(diff**2)) * 1e4
        if not with_fisher:
            return loss, 1.0, 10, []
        g = diff * 1e4
        h = np.eye(2) * 1e4
        return loss, g, h, 1.0, 10, h, np.zeros((2, 2)), 1.0

    u_out, ev_out = CF._run_lm_phase(
        np.zeros(2), eval_px, np.full(2, -1.0), np.full(2, 1.0), blurs_px=(0.0,), steps_per_blur=5, init_lam=1e-4, tol=0.5
    )
    assert np.allclose(u_out, target, atol=1e-5)
    # ev_out must match u_out (loss ~ 0), NOT the stale initial u=0 (loss ~ 17)!
    assert ev_out[0] < 1e-6 and float(np.linalg.norm(ev_out[1])) < 1e-3


def test_lastvalue_same_iterates_fewer_fishers(monkeypatch):
    """TITAN_FAST=lastvalue: same iterates; a level's last trial by value when no one uses its Fisher."""
    target = np.array([0.4, -0.3, 0.2], dtype=np.float64)
    calls = {"fisher": 0, "value": 0}

    def eval_px(u, blur=0.0, *, with_fisher=False):
        w = 1.0 + blur  # a blur-dependent, slightly non-quadratic loss
        diff = u - target
        loss = 0.5 * w * float(np.sum(diff**2)) * 1e3 + 10.0 * float(np.sum(diff**4))
        if not with_fisher:
            calls["value"] += 1
            return loss, 1.0, 10, []
        calls["fisher"] += 1
        g = w * diff * 1e3 + 40.0 * diff**3
        h = np.diag(w * 1e3 + 120.0 * diff**2)
        return loss, g, h, 1.0, 10, h, np.zeros((3, 3)), 1.0

    def run(flags, want_ev):
        monkeypatch.setattr(CF, "FAST", frozenset(flags))
        calls.update(fisher=0, value=0)
        u, ev = CF._run_lm_phase(np.zeros(3), eval_px, np.full(3, -1.0), np.full(3, 1.0), blurs_px=(2.0, 0.5, 0.0),
                                 steps_per_blur=3, init_lam=50.0, tol=1e-9, want_ev=want_ev)
        return u, ev, dict(calls)

    for want_ev in (False, True):
        u0, ev0, c0 = run({"trialfisher1"}, want_ev)
        u1, ev1, c1 = run({"trialfisher1", "lastvalue"}, want_ev)
        assert np.array_equal(u0, u1)
        assert c1["fisher"] < c0["fisher"]
        if want_ev:  # the returned Fisher is the one at the returned point
            assert ev1[0] == eval_px(u1, 0.0, with_fisher=True)[0]
            assert np.array_equal(ev1[2], ev0[2])


def test_common_support_holdout_empty_support(monkeypatch):
    """PR #158 regression: empty holdout support must return None chi2 and support_status='empty'."""
    im = np.zeros((64, 64), dtype=np.float64)
    im[32, 32] = 100.0
    ob = CF.extract_observation(
        {"image": im, "pixel_size_m": 112e-6, "electrons": 1e5, "beam_current_A": 1e-9},
        setting={"lens": CF.ZERO_POST_C2, "deflector": {}, "directions": {}}, specimen=False, shot_id="ho-empty",
    )
    zeros_pred = [np.zeros((1, 64, 64), dtype=np.float64)]
    monkeypatch.setattr(CF, "_make_evaluators", lambda *a, **kw: (lambda u, b=0.0: (0.0, 0.0, 0, zeros_pred), None))
    res = CF._common_support_holdout([ob], np.zeros(19), level="L1")
    assert res == {
        "nominal_chi2_px": None, "fit_chi2_px": None, "compared_pixels": 0,
        "frames_without_support": 1, "support_status": "empty",
    }


def test_split_ad_gradient_and_submission_schema():
    ident = pytest.importorskip("tem_twin3.column_oracle.identifiability")
    m = ident.NominalModel("L2")
    m.reset()
    m.set_lens("objective_lens", 0.99)
    m.set_deflector("image_deflector_upper", 0.2, -0.15)
    raw = m.acquire(0.01, 4, seed=77)
    st = {"lens": dict(m.lens), "deflector": dict(m.deflector), "directions": dict(m.lens_dir)}
    ob = CF.extract_observation(raw, setting=st, specimen=True, shot_id="g0")

    packed = CF.pack_dataset([ob])
    eval_px, _ = CF._make_evaluators(packed, level="L2", ap_spec=31, s_spec=1, ap_blank=31, s_blank=1, stencil=3)
    n_p = len(TG.level_keys("L2"))
    u0 = np.full(n_p + 1, 0.15, dtype=np.float64)
    loss0, g_ad, h_ad, _, _, _, _, _ = eval_px(u0, 2.0, with_fisher=True)

    eps = 1e-5
    for idx in (0, 8, 17, 25, 32, 33):  # idx=33 checks alpha_ap nuisance gradient!
        du = np.zeros_like(u0)
        du[idx] = eps
        fd = (eval_px(u0 + du, 2.0)[0] - eval_px(u0 - du, 2.0)[0]) / (2.0 * eps)
        assert abs(g_ad[idx] - fd) <= 1e-4 * max(abs(fd), 1.0)

    u_low, u_high, _, _ = CF.parameter_prior("L2")
    step = CF._projected_lm_step(h_ad, g_ad, u0, u_low, u_high, lam=5.0)
    assert eval_px(u0 + step, 2.0)[0] < loss0

    mean_p, sig_p = TG.nominal_and_prior("L2")
    sub = CF.format_submission(
        {"level": "L2", "keys": TG.level_keys("L2"), "est_phys": mean_p, "std_phys": sig_p * 0.05, "u_std": np.full(n_p, 0.05)},
        seed=7, acquisitions=60,
    )
    assert sub["level"] == "L2" and sub["acquisitions"] == 60
    assert len(sub["identifiability"]) == 33 and all(v == "well" for v in sub["identifiability"].values())
