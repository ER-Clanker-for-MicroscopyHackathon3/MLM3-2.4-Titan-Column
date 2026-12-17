# MLM3 · 2.4 | Recovering a Titan column from camera images

**v6 · private review candidate for L1, L2 and L3.** Not authorized for release.
No training, accounts, previous observations or model downloads are required.
See [challenge instructions](https://github.com/christophys/MLM3_Challenges/tree/main/titan_column_L3)
and [credits and outstanding rights](NOTICE). The same command handles each level.

## Linux setup

Run from the extracted project root in Bash with Git and CPython 3.12.16.
This setup tests the interface on CPU. For practical fits use a compatible
CUDA 12 GPU; the CPU tests do not establish that a full fit meets the time limit.

```bash
set -eu
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-http-cpu.txt
git clone https://github.com/TemGym/TemGymCore.git external/TemGymCore
git -C external/TemGymCore checkout --detach 502321681a6db1830f3a1b3b05245cf4c4fdf501
git clone https://github.com/ben-mengz/EDMORE.git external/EDMORE
git -C external/EDMORE checkout --detach aaf8d5f9cf0cb6f18fd68546ea89dbd1fcdcf0ae
python -m pip check
```

In each new shell, from that same directory:

```bash
source .venv/bin/activate
export PYTHONPATH="$PWD:$PWD/external/EDMORE/vendor/talos-twin:$PWD/external/TemGymCore/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=2
export JAX_COMPILATION_CACHE_DIR="$PWD/.cache/jax" XLA_PYTHON_CLIENT_PREALLOCATE=false
JAX_PLATFORMS=cpu python -B check_setup.py
JAX_PLATFORMS=cpu python -B -m pytest -q -p no:cacheprovider tests -k 'not split_ad_gradient'
```

The setup check verifies file hashes and all three schedules. Tests use
fabricated HTTP observations and a stub optimizer. The excluded gradient
test runs an additional local nominal simulation. No score is computed.

## Run on a GPU

Install the extra once and set the variables in the same shell. Select only
one GPU per process. Use a fresh output filename for each authorized run.

```bash
python -m pip install 'jax[cuda12]==0.10.2'
python -m pip check
export CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda
python solve.py --level L2 --seed 3 --url http://127.0.0.1:8790 --out L2_3.json --team "test"
```

The example assumes an authorized practice server for L2, seed 3. Replace
the level, seed, URL, path and team with the values supplied for the run.
Use only the organizer's public ColumnClient calls. Never use `--local`
for judging. The seed identifies the output; HTTP exposures are not seeded
by the solver. Do not retry a charged session. Do not use the internal
benchmark module or any external observation cache as a submission runner.

## What is measured

| Level | Estimated quantities | Requested images | Forecast weighted cost |
|---|---:|---:|---:|
| L1 · projection | 18 | 36 | 13.528 |
| L2 · projection and objective group | 33 | 60 | 25.960 |
| L3 · full column and lens memory | 52 | 88 | 45.299 |

These are before any dark-frame retries. The cost in the JSON is the
actual weighted usage, not the image count. Optional benchmark holdouts
are off. Both solver variants use differentiable TemGymCore ray maps,
screen initial settings with beam moments, then refine selected groups
and a joint fit against 64 × 64 crops and relative log current. At L3 the
upstream fit is held fixed downstream. Version 5 starts C3 and projection
together; version 6 decouples them at L2/L3 and changes restart selection.

Check stdout for `"status": "ok"`. Exit code zero alone does not mean a fit
completed. The solver atomically records a nominal fallback before the first
exposure. A server discrepancy, loss of pixel support, unusable uncertainty
or late result should retain that fallback. Use an external process timeout
inside 5,400 seconds: an accelerator kernel cannot always be interrupted.
The best known usage may be incomplete after a lost connection.

Estimated positions locate model fields, not mechanical surfaces. Labels
use physical one-sigma width divided by prior width: below 0.10 well,
below 0.50 coarse, otherwise not. Local uncertainty estimates can miss
coupled errors in C3 width and gain. This is not hardware calibration.

Frozen solver revision: `a3b7995d0dac187745a1b9bf32297287f171304a`. Interface revision: `c6630de27c64184a44e5893f9503deef9a3612c1`.
The manifest is an integrity check, not an external signature.
