"""Check release files, the challenge client and all schedules without acquisitions."""

from hashlib import sha256
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCHEDULES = {
    # Number of settings, number of fitted quantities, cost, schedule digest
    "L1": (36, 18, 13.528, "615e0574fa9a"),
    "L2": (60, 33, 25.960, "06b55d58853c"),
    "L3": (88, 52, 45.299, "6653b906f309"),
}


def verify_files(root):
    record = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))
    if record.get("method") != "v6" or record.get("levels") != list(SCHEDULES):
        raise SystemExit("Unexpected method or levels in MANIFEST.json")
    files = record["files"]
    required = {"solve.py", "requirements.txt", "README.md", "LICENSE", "NOTICE",
                "check_setup.py", "titanlab/temgym/solve_submission.py",
                "titanlab/temgym/column_fit.py", "titanlab/temgym/optics.py"}
    if not required.issubset(files):
        raise SystemExit("Missing manifest entries: " + ", ".join(sorted(required - files.keys())))
    for name, digest in files.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise SystemExit(f"Missing or invalid file: {name}")
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Changed file: {name} (check LF line endings)")
    print(f"Verified {len(files)} release files")


def main():
    verify_files(ROOT)
    import jax
    from tem_twin3.column_oracle.client import ColumnClient
    from titanlab.temgym import column_fit as cf
    from titanlab.temgym.solve_submission import weighted_acquisition_cost

    print(f"Client: {ColumnClient.__module__} | JAX {jax.__version__}: {jax.devices()}")
    for level, (frames, parameters, budget, digest) in SCHEDULES.items():
        shots = cf.build_schedule(level)
        cost = sum(weighted_acquisition_cost(cf.EXPOSURE_S, s["binning"]) for s in shots)
        if (len(shots) != frames or len(cf.TG.level_keys(level)) != parameters
                or cf.schedule_sha12(shots) != digest
                or not math.isclose(cost, budget, abs_tol=0.0005)):
            raise SystemExit(f"Unexpected schedule or parameter count for {level}")
        print(f"{level}: {parameters} parameters, {frames} images, {cost:.3f} units before retries")


if __name__ == "__main__":
    main()
