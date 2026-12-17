"""Synthetic files and a fabricated command-line fit. No client or acquisition."""
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from titanlab.temgym.forecast_record import ForecastRecord


def sample(seed):
    return dict(level="L1", seed=seed, acquisitions=4, estimates={"lens": {"gain": [1., .01]}})


def directory(path, seeds=(4, 9)):
    plan = dict(level="L1", seeds=list(seeds), n_fit_shots=2, n_holdout_shots=1)
    return ForecastRecord(path, plan, [("lens", "gain")], Path(__file__))


def test_order_completeness_and_readback(tmp_path):
    out = tmp_path / "private"
    with pytest.raises(ValueError):
        directory(out, (4, 4))
    run = directory(out)
    with pytest.raises(FileExistsError):
        directory(out)
    with pytest.raises(ValueError):
        run.save(sample(9), 3, 1)
    for wrong in (dict(acquisitions=3), dict(estimates={}), dict(estimates={"lens": {"gain": [1, 0]}})):
        with pytest.raises(ValueError):
            run.save({**sample(4), **wrong}, 3, 1)
    run.save(sample(4), 3, 1)
    with pytest.raises(ValueError):
        run.finish()
    run.save(sample(9), 2, 2)
    (out / "prediction-0000.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        run.finish()
    assert not (out / "manifest.json").exists()


def test_optional_cli_record(tmp_path, monkeypatch, capsys):
    pytest.importorskip("jax")
    pytest.importorskip("temgym_core")
    from titanlab.temgym import column_fit as cf

    def fake_cache(path, meta, **kwargs):
        assert kwargs["allow_acquire"] is False
        return dict(fit=[SimpleNamespace(attempts=1)] * 36, holdout=[SimpleNamespace(attempts=1)] * 8)

    def fake_fit(*args, **kwargs):
        return dict(level="L1", keys=cf.TG.level_keys("L1"), est_phys=[1.] * 18, std_phys=[.1] * 18,
                    u_std=[.05] * 18, fit_chi2_px=2., min_eig=9., alpha_ap=1., layer_restarts=1,
                    joint_restarts=0, holdout=None, elapsed_s=.3,
                    pre_joint_restart=dict(chi2_px=2., pixels=200, min_eig=9.), selected_joint_start=0)

    monkeypatch.setattr(cf, "load_or_acquire_cache", fake_cache)
    monkeypatch.setattr(cf, "solve_column", fake_fit)
    out = tmp_path / "private"
    argv = ["--level", "L1", "--seeds", "9", "4", "--forecast-dir", str(out)]
    assert cf.main(argv + ["--dry-run"]) == 0
    assert not out.exists()
    capsys.readouterr()
    assert cf.main(argv) == 0
    public = capsys.readouterr().out
    assert "estimates" not in public and str(out) not in public
    data = (out / "manifest.json").read_bytes()
    assert json.loads(public)["summary"]["forecast_manifest_sha256"] == sha256(data).hexdigest()
    manifest = json.loads(data)
    assert [r["seed"] for r in manifest["records"]] == [9, 4]
    for r in manifest["records"]:
        raw = (out / r["file"]).read_bytes()
        assert sha256(raw).hexdigest() == r["sha256"]
        assert json.loads(raw)["acquisitions"] == 44
        assert json.loads(raw)["seed"] == r["seed"]
    with pytest.raises(FileExistsError):
        cf.main(argv)
