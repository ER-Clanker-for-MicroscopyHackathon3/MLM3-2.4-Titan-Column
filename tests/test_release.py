"""Release checks for the environment used by the challenge organizers."""
import json
import subprocess
import sys

import pytest

from check_setup import ROOT, verify_files


def test_installed_entry_point():
    """Catch missing imports before opening an HTTP session."""
    from tem_twin3.column_oracle.client import ColumnClient

    assert callable(ColumnClient)
    run = subprocess.run(
        [sys.executable, "-B", "solve.py", "--help"],
        cwd=ROOT, capture_output=True, text=True, timeout=180,
    )
    assert run.returncode == 0, run.stderr
    for option in ("--level", "--seed", "--url", "--out", "--team"):
        assert option in run.stdout


def test_manifest_covers_entry_and_installation(tmp_path):
    """The offline install recipe must be protected by the same checks as the solver."""
    verify_files(ROOT)
    manifest = json.loads((ROOT / "MANIFEST.json").read_text(encoding="utf-8"))
    del manifest["files"]["requirements.txt"]
    (tmp_path / "MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(SystemExit, match="Missing manifest entries: requirements.txt"):
        verify_files(tmp_path)
