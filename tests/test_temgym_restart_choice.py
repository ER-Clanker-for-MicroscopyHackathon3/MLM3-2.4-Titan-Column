"""Restart selection from fabricated fine evaluations, without ray tracing."""

from math import inf, nan

import pytest

pytest.importorskip("jax")
pytest.importorskip("temgym_core")

from titanlab.temgym.column_fit import _prefer_restart


def _evaluation(loss, chi=1.0, pixels=64):
    return (loss, None, None, chi, pixels, None, None, 1.0)


def test_restart_uses_full_loss_despite_better_chi_on_smaller_support():
    fit = _evaluation(10, chi=2)
    dark = _evaluation(1000, chi=0, pixels=0)
    dim = _evaluation(11, chi=0.1, pixels=1)
    assert not _prefer_restart(dark, fit)
    assert not _prefer_restart(dim, fit)
    assert _prefer_restart(fit, dim)
    assert not _prefer_restart(_evaluation(10, chi=0), fit)


@pytest.mark.parametrize("invalid", [
    _evaluation(nan), _evaluation(inf), _evaluation(-inf),
    _evaluation(1, chi=nan), _evaluation(1, chi=inf), _evaluation(1, chi=-1),
    _evaluation(1, pixels=nan), _evaluation(1, pixels=inf),
    _evaluation(1, pixels=-1), _evaluation(1, pixels=0, chi=0),
])
def test_only_valid_restart_can_replace_invalid_fit(invalid):
    valid = _evaluation(10, chi=0)
    assert not _prefer_restart(invalid, valid)
    assert _prefer_restart(valid, invalid)
    assert not _prefer_restart(invalid, _evaluation(20, pixels=0))
