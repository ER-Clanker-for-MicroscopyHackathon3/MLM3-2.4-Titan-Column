"""Textbook-clean TemGymCore + JAX Causal Peeling solver for Titan L1 (18p), L2 (33p), L3 (52p).

Organized in four self-contained sections designed to be read top-to-bottom in 10 minutes:
  1. Forward Physics & Split-AD Kernels (TemGymCore RK5 maps, polar quadrature, Bragg + grating splat)
  2. Declarative Causal Peeling Schedule & Public-Client Acquisition (SHA-256 cache, zero truth)
  3. Unified 3-Stage Causal Peeling + Blind Basin-Escape Solver (L1/L2/L3 in one loop)
  4. Posterior Covariance, Bayes-Optimal Calibration, Official Submission & CLI
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import itertools
import json
import math
import os
import pickle
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

_CB_DEFAULT = "FUSION,CUBLAS,CUBLASLT,CUSTOM_CALL,CUDNN,DYNAMIC_SLICE_FUSION,CONDITIONAL"  # XLA's default command-buffer types


def _process_wide_xla_flags():
    """TITAN_FAST=concurrent / loops: the stage jits' compiler options (_JIT_OPTS) also as process-wide XLA flags.

    An executable loaded from JAX's persistent compilation cache is rebuilt with the process's XLA options, not with
    the per-jit options it was compiled with: loaded executables lost the CONCURRENT command-buffer scheduling and ran
    slower than compiled ones (L3 Fisher pixel stages of the post set, fresh processes: 58.8 ms loaded vs 45.0 ms
    compiled; with these flags 45.0 ms either way). XLA reads XLA_FLAGS when JAX starts its backends, which importing
    this module's dependencies does, so this runs first. Flags already in XLA_FLAGS are left as they are.
    """
    fast = {f for f in os.environ.get("TITAN_FAST", "").split(",") if f}
    want = {}
    if "concurrent" in fast:
        want["xla_gpu_command_buffer_scheduling_mode"] = "CONCURRENT"
    if "loops" in fast:
        want["xla_gpu_enable_command_buffer"] = _CB_DEFAULT + ",WHILE"
        want["xla_disable_hlo_passes"] = "fusion-dynamic-memcpy-rewriter"
    flags = os.environ.get("XLA_FLAGS", "")
    add = [f"--{k}={v}" for k, v in want.items() if f"--{k}=" not in flags]
    if not add:
        return
    from jax._src import xla_bridge

    if xla_bridge.backends_are_initialized():
        import warnings

        warnings.warn("column_fit imported after JAX started its backends: executables loaded from the persistent "
                      "compilation cache will run without " + " ".join(add) + " (set them in XLA_FLAGS before starting JAX)")
        return
    os.environ["XLA_FLAGS"] = " ".join([flags, *add]).strip()


_process_wide_xla_flags()

from scipy.stats import qmc
from temgym_core.axial_map import (
    fast_gaussian_splat,
    periodic_grating_transmission_1d,
    safe_inv_2x2,
)
from temgym_core.constants import energy2wavelength

from . import optics as TG

jax.config.update("jax_enable_x64", True)

EXPOSURE_S = 0.01
GRATING_PERIOD_M, GRATING_BAR_FRACTION = 463e-9, 0.35
CRYSTAL_D_M, CRYSTAL_SCATTER_FRACTION = 2.039e-10, 0.25
CAMERA_HALF_WIDTH_M = 0.5 * 4096 * 14e-6
UPPER_HW_M, UPPER_HA_RAD = 30e-9, 2e-3
LOWER_HW_M, LOWER_HA_RAD = 25e-6, 3e-3
ALPHA_AP_PRIOR_SIGMA = 0.003  # 0.3% physical C2-aperture tolerance; box ±2σ = [0.994, 1.006]
ZERO_POST_C2 = {k: 0.0 for k in TG.ALL_LENSES[2:]}
# Exact GPU fast paths (same results up to rounding), comma-separated, e.g. TITAN_FAST=pad:
#   pad     integrate only the steps of the default mesh that act (per-setting exact budgets, padded with
#           zero-length steps up to one static count per batch)
#   render  monomials by repeated multiplication instead of pow, contracted tangent rules for the
#           polynomial maps and the grating transmission
#   lit     splat only the Bragg bundles that reach the detector crop (the others add exactly 0.0)
#   chunks  Jacobians by tangent_chunks (steps in chunks side by side, then composed), each chunk reserving
#           as many tangents as the stage has (no overflow). Chunk counts from a per-stage sweep (GH200):
#           upper 32 for <= 6 tangents else 8; lower with specimen 6 for <= 12 tangents else none (work-
#           bound there), blank 6 for <= 22 else 3. TITAN_CHUNKS_UP / TITAN_CHUNKS_LO override. A batch
#           whose Jacobian is not finite anyway is recomputed by the step loop
#   dirs    20 Taylor-jet directions (the minimum at order 3) instead of 28
#   grat    grating transmission vectorised over its 5 periods and both axes (one erf code path, ndtr(x)
#           and ndtr(-x) from one shared erf/erfc pair), analytic partials of its erf part
#   skip    padded shot slots (shot_mask 0, which add exact zeros) are not rendered in the pixel scan
#   free    the LM steps' Fisher and moment Jacobians carry tangents of the free parameters only (the
#           steps read only H[free, free] and g[free]); evaluations feeding the posterior stay full
#   once    a stage's Jacobian call traces its column map once and returns that map's values as well
#           (see _with_values), instead of a second traced map for the values
#   budget  the static step counts' checks against the current u run after the evaluation is dispatched
#           (while the GPU works; a raised count redoes the evaluation), and the Sobol box they start from
#           is one CPU call (TG.step_budgets_at_points) instead of 256; same counts, so the same results
#   splat   the pixel stage's render tangents come from fast_gaussian_splat's tangent kernel (tangent_kernel)
#           instead of a scatter-add of every tangent patch
#   lcompose  order-3 value calls of the blank (no specimen) lower stage by compose_steps, as compose does for
#           the upper stage: their few bundles run one long chain per jet direction (proj value evaluation 22.1 ->
#           20.4 ms; values move at the 1e-14 rounding level of the composition). Not on specimen buckets: with
#           shots x 5 Bragg bundles the composition's work outgrows the chain (post 38.9 -> 46.1 ms; again with the
#           Carleman and step-map kernels, post value evaluation 23.8 -> 26.5 ms)
#   lcontract  the lower stage's derivative calls (and their activity probes) take the field coefficients' lens
#           sums' tangents by contraction (TemGymCore contract_lens): lit Fisher 35.9 -> 34.8 ms, lower moment
#           Jacobian 18.8 -> 17.3 ms; tangents move at the 1e-15 rounding level. Not on the upper stage (18 tangents:
#           4-6 % slower there). Steady-state L3 solve 11.57 -> 11.53 s (in-process A/B, 5 rounds)
#   trialfisher1  an LM iteration's first trial point is evaluated with its Fisher matrix (see _run_lm_phase):
#           an accepted first trial needs no second evaluation; later trials stay value-only. Steady-state L3
#           solve (with lcontract) 11.53 -> 10.21 s, estimates within the run-to-run spread, chi2 unchanged.
#           trialfisher: every trial with its Fisher matrix (10.99 s: a rejected trial then costs a Fisher)
#   momtrial1  the same in the moment warm-start of _peel_layer: an iteration's first trial point with its moment
#           Jacobian (every first trial was accepted in the Titan L3 solve: ~55 value evaluations fewer)
#   momscreen  (host path) the warm-start's candidate screening (17-35 points per peel layer) in one batched
#           call per stage (moment_values_many) instead of one value evaluation per candidate: 357 -> 52 ms per
#           solve; costs move at the 1e-13..1e-12 rounding of the composition, the chosen candidates do not.
#           Steady-state L3 solve 10.29 -> 10.13 s (momtrial1) -> 9.89 s (both), estimates within the
#           run-to-run spread, chi2 unchanged
#   pxscreen  (host path) the peel layer's pixel ranking of its candidates (3-21 points, values at blur 4.0) in
#           one batched call per stage (pixel_values_many): 330 -> 144 ms per solve; losses move at the 1e-12
#           rounding level, the ranking does not. Steady-state L3 solve 9.93 -> 9.74 s, estimates within the
#           run-to-run spread, chi2 unchanged. (Not for the LM starts: under vmap the pixel stage's per-shot
#           conds become selects - two points cost 4.2x one in a Fisher evaluation)
#   lastvalue  an LM iteration that is the last of its blur level whatever happens evaluates its trial point by
#           value only, and an accepted point gets no Fisher refresh, when nothing would use that Fisher (see
#           _run_lm_phase; callers that discard ``ev`` pass want_ev=False): 234 -> 210 Fisher evaluations per
#           solve, steady-state L3 solve 9.73 -> 9.18 s, same iterates (estimates within the run-to-run spread)
#   upcache  (host path) the upper stage's last result per (order, with_jac, cols) is reused while its map kwargs
#           and the upper-section parameters are bitwise unchanged (the stage reads nothing else: checked on every
#           call signature of a solve); hits in a peel layer that frees no upper parameter (Peel-2a): 382 -> 290
#           upper calls per solve, steady-state L3 solve 9.17 -> 8.93 s, identical numbers
#   profskip  ragged profiles settled for the same column set, step counts and section settings by an earlier
#           evaluator (an earlier solve) are taken instead of probing again (_RAGGED_KNOWN); the probe would report
#           the same counts (step grid and field coefficients only), so the reservations are the same
#   boxcache  the prior-box step budgets (the largest exact budget over a fixed Sobol sample of the box, at each
#           evaluator's first call per section) of settings seen by an earlier evaluator are reused (_BOX_BUDGETS)
#   valchunks the lower value maps in VALUE_CHUNKS_LO chunks of steps (TemGymCore em_multi_ray_map value_chunks:
#           chief rays, then the chunks' maps side by side, then their composition) instead of one serial scan;
#           equal up to rounding (within 5e-15 relative)
#   upgate  the upper Jacobian calls start the source -> C2 map's derivative once the specimen map's chief ray is
#           known (optics.upper_column_ray_map(gate_aperture=True)): it no longer delays that serial chain; same values
#   packget the evaluators' result reads as one transfer: their device arrays concatenated into one float64 vector
#           on the device and split on the host (exact: float64, float32, bool and <= 32-bit integers only)
#   packxs  the pixel shot scans read their 15 per-shot inputs from one packed float64 row per shot: one slice
#           kernel per iteration instead of 15 (the production pixel calls are bound by how many kernels their
#           loops launch). Saved production Fisher calls, same process: 4 / 12 / 14 / 22 / 40 columns 1.70 -> 1.44,
#           2.39 -> 1.86, 2.76 -> 2.57, 4.43 -> 4.27, 9.23 -> 8.30 ms. The inputs are float64 (the packing only moves
#           data); outputs within the calls' run-to-run spread (other fusions, the splat's atomic order). Unpacking
#           inside the skip branch instead (fewer kernels: a cond operand is a buffer of its own) was no faster
#   stagecache  (host path, with pair) a pixel Fisher evaluation reuses the upper and lower stage outputs of one of
#           the last two successful Fisher evaluations at the same u, column set and static step / slot / profile
#           state (blur acts in the pixel stage only): a blur level starts with a Fisher at the point the previous
#           level ended on (9 per solve, ~65 ms of upper and lower calls). The same arrays: identical numbers
#   chiefup  (TemGymCore chief_order_up="kernel" on the chunked Jacobian calls) each chunk's chief-ray
#           sensitivities come from its chunk map one order higher, d a_alpha / d c0_j = (alpha_j + 1) / cs_j *
#           a_(alpha + e_j), integrated once in one kernel without tangents, instead of four chief tangents per
#           chunk: stage calls 10-28 % faster, steady-state L3 solve 9.01 -> 7.48 s. Not rounding-level: the
#           derivatives differ by the jet coefficient extraction's accuracy (~1e-11 of small cross-coupling
#           entries, the level at which the order-3 map's own linear coefficients differ from the exact jvp); the
#           LM path is the same (288 evaluations, same decisions), u_est moves by 2.4-2.6e-11 prior sigma
#           (<= 5.6e-10 posterior sigma; run-to-run spread 7e-12), chi2/px in the 12th digit
#   spotjvp  (fast render path, Fisher pixel calls: _bucket_pixel_jit's spot_jvp) the spots' tangents from the
#           hand-written rule of _spots_custom: every spot tangent is linear in a few small per-tangent arrays with
#           per-spot coefficients formed once per shot (polynomial gradients from shifted coefficients,
#           d phi_m / d x_i = e_mi phi_(m - e_i); grating and validity partials), so a tangent batch takes two
#           products with the monomial bases and elementwise work instead of JAX's per-operation tangents (slices,
#           pads, (spots x tangents x 4) intermediates). Same values, tangents equal up to rounding (<= 4e-15 of
#           their largest entry on real shots); saved final-layer Fisher pixel pair 39.45 -> 28.21 ms, steady-state
#           L3 solve 7.59 -> 7.11 s, estimates within the run-to-run spread
#   ragcost  (with ragged) the chunked Jacobians' per-chunk tangent reservations by cost (_ragged_profile with
#           level_cost): sorted chunk counts split into runs sharing the run's largest count rounded up to 2,
#           minimising reserved tangents + 12 x levels (a level, its own copy of the chunk loop, costs about as
#           much as a dozen tangents), instead of every count rounded up to 8; profiles merged over the solves of
#           the process (_RAGGED_SEEN), since without the rounding's headroom a chunk whose count grows during a
#           solve overflows (step-loop recomputation, new probe). Same per-tangent arithmetic (Jacobians bitwise
#           equal, or within 3.3e-16 where cuBLAS picks other GEMM kernels); saved final-layer upper / lit lower /
#           lower Jacobian calls 16.45 / 31.38 / 8.04 -> 15.31 / 28.98 / 7.45 ms; steady-state L3 solve
#           7.00 -> 6.73 s, no fallbacks after the first solve, estimates within the run-to-run spread
#   ragflat  (with ragged, chiefup) tangent_layout='flat': every (chunk, carried tangent) pair of a chunked
#           Jacobian integrated as one batch, one tangent kernel per Runge-Kutta stage for all of them, instead of
#           one copy of the chunk loop per distinct reservation; so reservations are the exact counts
#           (_ragged_profile step 1, merged over solves as ragcost). Not on the order-1 lower stages, where the
#           one-kernel integrator is cheap and the levels are faster. Bitwise the same Jacobians; saved upper /
#           lit lower / lower Jacobian calls 15.23 / 29.05 / 7.32 -> 12.53 / 27.98 / 6.96 ms, order-1 upper
#           5.92 -> 5.67 ms; steady-state L3 solve 6.81 -> 6.69 s (worker A/B, before the order-1 split), 6.58 s
#           in a fresh worker, estimates within 1.2e-11 prior sigma of the levels layout's, no fallbacks. The lit
#           lower calls (_lit_kws) had kept the levels layout with the exact counts; flat there as well: production
#           lit calls 28.34 / 12.19 / 13.63 -> 26.94 / 11.25 / 12.50 ms, bitwise
#   litpair(host path, pair) a Fisher evaluation's lit-bundle lower stages and the other buckets' lower stages
#           in one jit call (_lower_lit_multi_jit). Same computations; lit Fisher evaluations 1-4 % faster (both
#           bandwidth-bound, little overlap), steady-state L3 solve 9.74 -> 9.73 s: no measurable effect (kept
#           opt-in)
#   mcompose  compose / lcompose on the order-1 value calls (moment evaluations) as well: moment evaluation
#           6.3 -> 4.9 ms, residuals move by 1.7e-12 of their largest entry (the composition's rounding);
#           steady-state L3 solve 13.31 -> 13.08 s, estimates within the run-to-run spread, chi2 unchanged
#   concurrent  the stage jits' CUDA graphs keep only the data dependencies between kernels (XLA command-buffer
#           scheduling mode CONCURRENT), so independent kernels run side by side: the integrator kernels are
#           serial chains of one warp per program on a few dozen SMs. Same kernels, same arithmetic (outputs
#           move at the atomics' rounding level); evaluations 7-13 % faster
#   loops   the stage jits' while loops (chunk loops, the pixel shot scan) run inside their CUDA graphs instead
#           of one graph launch per iteration with a host round trip for the loop predicate: WHILE added to the
#           command-buffer types (default list otherwise), and XLA's fusion-dynamic-memcpy-rewriter off (it
#           turns loop-indexed slices into memcpy nodes whose offsets the host rewrites each iteration, which
#           keeps a loop on the host). Same kernels, same arithmetic; a fine post Fisher evaluation 189 -> 7
#           graph launches, GPU utilisation 90 -> 95 %; steady-state L3 solve 17.5 -> 16.9 s
#   dry     (with ragged, host path) a column set's ragged probes are activity-only calls before its first
#           Jacobian evaluation (TemGymCore tangent_chunks with a fourth element True: per-chunk counts reported,
#           nothing integrated) instead of full-reservation Jacobian calls reporting through host callbacks; no
#           executable with a host callback then remains, so the persistent compilation cache keeps them all
#   put     (host path) an evaluation's u reaches the device in one jitted call that also forms the C2 aperture
#           radius (one dispatch, one host-to-device copy), instead of two jnp.asarray transfers and an eager
#           dtype conversion of the weakly typed radius; the host waits there while the GPU is idle. Same IEEE
#           operations as the host expression, bitwise equal; no measurable effect (kept opt-in)
#   pair    (host path) the lower stages of an evaluation's buckets (those not on the lit path) in one jit call,
#           and their pixel stages in another, so that with ``concurrent`` and ``loops`` the buckets' integrator
#           chains and shot scans run side by side; same computations
FAST = frozenset(f for f in os.environ.get("TITAN_FAST", "").split(",") if f)
_JIT_OPTS = ({"xla_gpu_command_buffer_scheduling_mode": "CONCURRENT"} if "concurrent" in FAST else {}) | (
    {"xla_gpu_enable_command_buffer": _CB_DEFAULT + ",WHILE", "xla_disable_hlo_passes": "fusion-dynamic-memcpy-rewriter"} if "loops" in FAST else {}
) or None
CHUNKS_UP = os.environ.get("TITAN_CHUNKS_UP")
VALUE_CHUNKS_LO = 8  # TITAN_FAST=valchunks (saved Titan L3 calls: 8 fastest of 4, 6, 8, 12, 16, 32)
CHUNKS_LO = os.environ.get("TITAN_CHUNKS_LO")


def _chunks_up(n_tan: int):
    return int(CHUNKS_UP) if CHUNKS_UP else (32 if n_tan <= 6 else 8)


def _chunks_lo(specimen: bool, n_tan: int):
    if CHUNKS_LO:
        return int(CHUNKS_LO)
    if specimen:
        return 6 if n_tan <= 12 else None
    return 6 if n_tan <= 22 else 3
FALLBACKS = {"upper": 0, "lower": 0}


def _lin() -> bool:
    """TITAN_FAST=lin on the fast render path: see _bucket_pixel_jit(linearize=...). Read at call time."""
    return "lin" in FAST and bool(FAST & {"render", "lit"})


def _chains() -> int:
    """Independent shot scans per pixel bucket (_SHOT_CHAINS), read at call time and passed as a static argument, so
    the setting can change between calls of one process."""
    return _SHOT_CHAINS


def _px_kw(with_fisher: bool) -> dict:
    """_bucket_pixel_jit's ``spot_jvp`` static for Fisher calls (TITAN_FAST=spotjvp), ``phi_columns`` (TITAN_FAST=
    phicolspx) and ``pack_xs`` (TITAN_FAST=packxs) for every call, read at call time; absent otherwise (the statics, and so the compiled calls, of the
    default path unchanged)."""
    kw = {"spot_jvp": True} if with_fisher and "spotjvp" in FAST and "render" in FAST else {}
    if "phicolspx" in FAST and "render" in FAST:
        kw["phi_columns"] = True
    if "packxs" in FAST:
        kw["pack_xs"] = True
    return kw


def _unroll() -> bool:
    """TITAN_FAST=unroll on the fast render path: see _bucket_pixel_jit(unroll=...). Read at call time."""
    return "unroll" in FAST and bool(FAST & {"render", "lit"})


def _with_values(f):
    """``f`` for ``jax.jacfwd(..., has_aux=True)``: returns its output and the same output as aux, so the
    Jacobian call's values come from the one traced map. Without TITAN_FAST=once ``f`` is called twice,
    the old form: two traced column maps, of which XLA kept some sections twice (the second copy's
    chief-ray trajectory, chunk values and composition run again, ~2 ms per upper call). Read at trace time."""
    if "once" not in FAST:
        return lambda *a: (f(*a), f(*a))

    def g(*a):
        out = f(*a)
        return out, out
    return g


def _tangent_batches(f, xs, batch_size: int, unroll: bool):
    """``jax.lax.map(f, xs, batch_size=batch_size)``; with ``unroll`` the same batches (and the same
    remainder batch) as a static sequence of ``vmap`` calls, which puts no loop into the program."""
    if not unroll:
        return jax.lax.map(f, xs, batch_size=batch_size)
    n = jax.tree.leaves(xs)[0].shape[0]
    parts = [jax.vmap(f)(jax.tree.map(lambda a, i=i: a[i:i + batch_size], xs)) for i in range(0, n, batch_size)]
    return jax.tree.map(lambda *p: jnp.concatenate(p, axis=0), *parts)
# TITAN_FAST=ragged: chunked upper Jacobians at this many chunks with per-chunk ("ragged") reservations.
RAGGED_CHUNKS = 32


def _ragged_profile(counts, n_chunks: int, step: int = 8, margin: int = 2, level_cost: float = 0.0) -> tuple:
    """Descending reservations from per-chunk counts of acting parameters: each count rounded up to a
    multiple of ``step`` (few distinct levels, so few copies of the chunk loop), ``margin`` more chunks at
    the smallest non-zero level, then zeros.

    ``level_cost`` > 0: the sorted chunks are split into runs that share the largest (rounded) reservation of
    the run, chosen to minimise reserved tangents + ``level_cost`` x runs (dynamic programming over the split
    points); every distinct level is its own copy of the chunk loop, which costs about as much GPU time as a
    dozen reserved tangents. ``level_cost`` 0 gives each chunk its own rounded count, as above."""
    nz = sorted((int(c) for c in counts if c > 0), reverse=True)
    if not nz:
        return (0,) * n_chunks
    lev = [step * math.ceil(c / step) for c in nz + [nz[-1]] * margin][:n_chunks]
    k = len(lev)
    best, cut = [0.0] + [math.inf] * k, [0] * (k + 1)  # best[j]: least cost of the first j chunks
    for j in range(1, k + 1):
        for i in range(j):  # chunks i .. j-1 as one run, at lev[i] (the largest of the run)
            c = best[i] + lev[i] * (j - i) + level_cost
            if c < best[j]:
                best[j], cut[j] = c, i
    p, j = list(lev), k
    while j:
        p[cut[j]:j] = [lev[cut[j]]] * (j - cut[j])
        j = cut[j]
    return tuple(p + [0] * (n_chunks - k))


def _ragged_kw() -> dict:
    """_ragged_profile's rounding step and level cost (read at settle time): TITAN_FAST=ragflat exact counts (the
    flat tangent layout has no levels), ragcost levels by cost."""
    if "ragflat" in FAST:
        return {"step": 1}
    return {"step": 2, "level_cost": 12.0} if "ragcost" in FAST else {}


# TITAN_FAST=ragcost: profiles merged over the solves of this process, by (recorder tag, integration lengths): a
# profile without headroom overflows when a chunk's count grows during a solve, and the per-solve probe would
# overflow again in the next solve of the same column set.
_RAGGED_SEEN: dict = {}
# TITAN_FAST=boxcache: prior-box step budgets by (level, steps, budget path, fingerprint of settings and box)
_BOX_BUDGETS: dict = {}
# TITAN_FAST=profskip: settled ragged profiles by (probe tag, step counts, fingerprint of the section's settings)
_RAGGED_KNOWN: dict = {}


_ACTIVITY: dict = {}  # recorder tag -> {integration length: largest per-chunk counts}


class _ChunkActivity:
    """Records, per integration length, the largest per-chunk count of acting parameters reported by
    TemGymCore's chunked tangent rule (``tangent_chunks`` third element) over all calls and batch elements.

    It is part of a jit's static arguments, so it compares and hashes by its tag, and the counts live in
    the module-level ``_ACTIVITY``: a probe compiled for an earlier solve (holding an earlier instance)
    still reports to the current one, and a new solve does not recompile its probes."""

    __slots__ = ("tag",)

    def __init__(self, tag):
        self.tag = tag

    def __eq__(self, other):
        return isinstance(other, _ChunkActivity) and other.tag == self.tag

    def __hash__(self):
        return hash(("_ChunkActivity", self.tag))

    def __call__(self, n_steps, counts):
        c = np.asarray(counts)
        c = c.reshape(-1, c.shape[-1]).max(axis=0)
        d = _ACTIVITY.setdefault(self.tag, {})
        old = d.get(int(n_steps))
        d[int(n_steps)] = c if old is None else np.maximum(old, c)

    @property
    def by_steps(self):
        return _ACTIVITY.get(self.tag, {})

    def reset(self):
        _ACTIVITY.pop(self.tag, None)

# =============================================================================
# 1. Forward Physics & Split-AD Kernels
# =============================================================================


@dataclass
class ShotObservation:
    """Single camera exposure + beam-current reading (public data only)."""

    shot_id: str; setting: dict; specimen: bool; split: str
    pixel_size_m: float; electrons: float; beam_current_A: float; fano_factor: float
    full_shape: tuple[int, int]; corner_rc: tuple[int, int]; crop_counts: np.ndarray
    cx_m: float; cy_m: float; rms_m: float; attempts: int = 1


def is_direct_trace_image(image: np.ndarray, electrons: float) -> bool:
    """Blindly detect 8192-ray direct-trace fallback frames from quantized single-ray counts."""
    w = max(float(electrons), 0.0) / 8192.0
    pos = np.asarray(image, np.float64)
    pos = pos[pos > 0.0]
    if w < 200.0 or pos.size == 0:
        return False
    low = pos[pos < 3.4 * w]
    if low.size == 0:
        return bool(pos.size <= 6 and float(pos.min()) > 3.4 * w)
    nk = np.clip(np.round(low / w), 1.0, 3.0)
    return bool(float(np.mean(np.abs(low - nk * w) / np.sqrt(nk * w) > 4.5)) < 0.02)


def extract_observation(
    raw: dict, *, setting: dict, specimen: bool, shot_id: str = "", split: str = "fit", attempts: int = 1, crop_px: int = 64
) -> ShotObservation:
    """Extract centroid, RMS, blind Fano factor, beam current, and tracked 64x64 ROI."""
    im = np.asarray(raw["image"], np.float64)
    px_m, el, cur_a = float(raw["pixel_size_m"]), float(raw["electrons"]), float(raw.get("beam_current_A", 1e-9))
    ny, nx, peak = im.shape[0], im.shape[1], float(im.max())
    if float(im.sum()) <= 0.0 or peak <= 0.0:
        raise ValueError(f"Empty detector image in shot {shot_id!r}")
    bright, (rr, cc) = np.maximum(im - 0.02 * peak, 0.0), np.indices(im.shape, np.float64)
    r0_f, c0_f = (
        (float((rr * bright).sum() / bright.sum()), float((cc * bright).sum() / bright.sum()))
        if float(bright.sum()) > 0.0
        else tuple(float(v) for v in np.unravel_index(np.argmax(im), im.shape))
    )
    hw = max(160, 2 * crop_px)
    rw0, rw1, cw0, cw1 = max(0, int(round(r0_f)) - hw), min(ny, int(round(r0_f)) + hw), max(0, int(round(c0_f)) - hw), min(nx, int(round(c0_f)) + hw)
    sub = im[rw0:rw1, cw0:cw1]
    if float(sub.sum()) > 0.0:
        rr_w, cc_w = rr[rw0:rw1, cw0:cw1], cc[rw0:rw1, cw0:cw1]
        rm, cm = float((rr_w * sub).sum() / sub.sum()), float((cc_w * sub).sum() / sub.sum())
        rms_m = math.sqrt(max(float((((cc_w - cm) ** 2 + (rr_w - rm) ** 2) * sub).sum() / sub.sum()), 1e-6)) * px_m
    else:
        rm, cm, rms_m = r0_f, c0_f, px_m
    r0, c0 = int(np.clip(round(rm) - crop_px // 2, 0, ny - crop_px)), int(np.clip(round(cm) - crop_px // 2, 0, nx - crop_px))
    fano = (1.0 + el / 8192.0) if is_direct_trace_image(im, el) else (1.0 + el / 1e6)
    return ShotObservation(
        shot_id, setting, bool(specimen), split, px_m, el, cur_a, float(fano), (ny, nx), (r0, c0),
        im[r0 : r0 + crop_px, c0 : c0 + crop_px].copy(), (cm + 0.5 - nx / 2.0) * px_m, -(rm + 0.5 - ny / 2.0) * px_m, rms_m, int(attempts),
    )


def _pad16(arr: np.ndarray) -> jnp.ndarray:
    n_pad = math.ceil(max(arr.shape[0], 1) / 16.0) * 16
    return jnp.asarray(arr if arr.shape[0] == n_pad else np.concatenate([arr, np.repeat(arr[-1:], n_pad - arr.shape[0], axis=0)], axis=0))


def pack_dataset(observations: Sequence[ShotObservation]) -> dict:
    """Deduplicate upper states and pad states + buckets to multiples of 16 (zero re-JIT across layers)."""
    u_map, u_excs, u_defls, u_signs, curr_uidx, log_i, raw_bkts = {}, [], [], [], [], [], {}
    for ob in observations:
        exc9, defl5, signs9 = TG.full_setting_arrays(ob.setting)
        ukey = (tuple(np.round(exc9[:6], 8)), tuple(np.round(defl5[:3].ravel(), 8)), tuple(np.round(signs9[:6], 2)))
        if ukey not in u_map:
            u_map[ukey] = len(u_excs); u_excs.append(exc9); u_defls.append(defl5); u_signs.append(signs9)
        uidx = u_map[ukey]
        if float(np.sum(defl5[0] ** 2)) <= 1e-18:  # Exclude driven gun_deflector from beam current (never re-enabled if < 2)
            curr_uidx.append(uidx); log_i.append(math.log(max(ob.beam_current_A, 1e-30)))
        raw_bkts.setdefault((bool(ob.specimen), int(ob.crop_counts.shape[0])), []).append((uidx, ob, exc9, defl5, signs9))

    fano_floor = 0.20 * float(np.median([ob.fano_factor for ob in observations])) if observations else 1.0
    buckets = []
    for (spec_in, cpx), items in sorted(raw_bkts.items(), key=lambda kv: (not kv[0][0], kv[0][1])):
        n_real, n_pad = len(items), math.ceil(max(len(items), 1) / 16.0) * 16
        mask = np.zeros(n_pad); mask[:n_real] = 1.0
        offs = np.stack([np.array(ob.corner_rc, float)[::-1] - np.array(ob.full_shape, float)[::-1] / 2.0 + cpx / 2.0 for _, ob, *_ in items])
        buckets.append({
            "specimen": spec_in, "crop_px": cpx, "count": n_real, "shot_mask": jnp.asarray(mask),
            "upper_idx": _pad16(np.array([it[0] for it in items], np.int32)),
            "exc": _pad16(np.stack([it[2] for it in items])), "defl": _pad16(np.stack([it[3] for it in items])),
            "signs": _pad16(np.stack([it[4] for it in items])), "offset_px": _pad16(offs),
            "obs_crops": _pad16(np.stack([it[1].crop_counts for it in items])),
            "dose": _pad16(np.array([it[1].electrons for it in items], float)),
            "fano": _pad16(np.array([max(it[1].fano_factor, fano_floor) for it in items], float)),
            "fano_raw": _pad16(np.array([it[1].fano_factor for it in items], float)),
            "pixel_m": _pad16(np.array([it[1].pixel_size_m for it in items], float)),
            "cx_m": _pad16(np.array([it[1].cx_m for it in items], float)), "cy_m": _pad16(np.array([it[1].cy_m for it in items], float)), "rms_m": _pad16(np.array([it[1].rms_m for it in items], float)),
        })
    has_curr = len(log_i) >= 2
    li = np.array(log_i, float) if has_curr else np.zeros(0)
    return {
        "n_shots": len(observations), "buckets": buckets, "has_current": has_curr,
        "upper_exc": _pad16(np.stack(u_excs)), "upper_defl": _pad16(np.stack(u_defls)), "upper_signs": _pad16(np.stack(u_signs)),
        "curr_upper_idx": jnp.asarray(curr_uidx if has_curr else [], np.int32),
        "log_i_centered": jnp.asarray(li - li.mean() if has_curr else li),
    }


def _polar_disk_and_source(aperture_points: int, source_nodes: int):
    """Exact-area concentric polar disk quadrature (<r^2> = 0.5000, zero rim staircasing)."""
    n_rings = max(14, int(round(0.42 * int(aperture_points))))
    pts = []
    for k in range(n_rings):
        r0, r1 = k / n_rings, (k + 1) / n_rings
        r_mid, n_ang = math.sqrt(0.5 * (r0 * r0 + r1 * r1)), max(6, int(round(2.0 * math.pi * (k + 0.5))))
        ang = (np.arange(n_ang, dtype=np.float64) + 0.5 * (k % 2)) * (2.0 * math.pi / n_ang)
        pts.append(np.column_stack((r_mid * np.cos(ang), r_mid * np.sin(ang), np.full(n_ang, (r1 * r1 - r0 * r0) / n_ang))))
    arr = np.vstack(pts)
    ap_grid, ap_w, du = arr[:, :2], arr[:, 2], math.sqrt(math.pi / len(arr))
    if int(source_nodes) <= 1:
        src_grid, src_w = np.zeros((1, 2)), np.ones(1)
    else:
        nodes, nw = np.polynomial.hermite_e.hermegauss(int(source_nodes))
        sx, sy = np.meshgrid(nodes, nodes)
        src_grid, src_w = np.c_[sx.ravel(), sy.ravel()], np.outer(nw, nw).ravel() / (2.0 * math.pi)
    return jnp.asarray(np.repeat(ap_grid, len(src_grid), axis=0)), jnp.asarray(np.tile(src_grid, (len(ap_grid), 1))), jnp.asarray((ap_w[:, None] * src_w[None, :]).ravel()), float(du)


def _blur_matrix(n: int, sigma_px: float) -> jnp.ndarray:
    if sigma_px <= 1e-6:
        return jnp.eye(n, dtype=jnp.float64)
    idx = jnp.arange(n, dtype=jnp.float64)
    k = jnp.exp(-0.5 * ((idx[:, None] - idx[None, :]) / sigma_px) ** 2)
    return k / jnp.sum(k, axis=1, keepdims=True)


_blur_matrix_cached = functools.lru_cache(maxsize=64)(_blur_matrix)


@partial(jax.jit, compiler_options=_JIT_OPTS)
def _all_finite(tree):
    return jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves(tree)]))  # same arrays, built once (TITAN_FAST=host)


@partial(jax.jit, static_argnames=("n_p",))
def _put_u(u, *, n_p: int):
    """(TITAN_FAST=put) u's stage columns and the C2 aperture radius from one host array. XLA keeps the
    multiply-add-multiply as separate IEEE operations (no FMA contraction), as the host expression does."""
    return u[:n_p], TG.C2_APERTURE_RADIUS_M * (1.0 + ALPHA_AP_PRIOR_SIGMA * u[n_p])


@functools.lru_cache(maxsize=256)
def _zeros_once(shape: tuple) -> jnp.ndarray:
    return jnp.zeros(shape, jnp.float64)


STAGECACHE_HITS = [0]  # TITAN_FAST=stagecache: Fisher evaluations served from the cache (diagnostics)

_STAGE_ZEROS = [False]  # True while moment_values_many traces the stage calls: zeros are staged there, not cached


def _zeros_cached(shape: tuple) -> jnp.ndarray:
    """Read-only zero tangents for value-only stage calls, allocated once per shape (inside a trace a cached
    array would be a tracer, so there they are staged)."""
    return jnp.zeros(shape, jnp.float64) if _STAGE_ZEROS[0] else _zeros_once(shape)



@jax.jit
def _pack_f64(leaves):
    return jnp.concatenate([jnp.ravel(x).astype(jnp.float64) for x in leaves])


_PACK_DTYPES = {np.dtype(t) for t in ("float64", "float32", "bool", "int8", "int16", "int32", "uint8", "uint16", "uint32")}


def _device_get(tree):
    """``jax.device_get``; with TITAN_FAST=packget the device arrays of ``tree`` (dtypes float64 converts exactly)
    are concatenated on the device into one float64 vector, copied in one transfer and split again on the host.
    Each device->host copy is its own copy on the transfer stream with host callbacks between copies; an
    evaluation's results are ~20 small arrays, and the GPU sat idle while they came back one after another."""
    if "packget" not in FAST:
        return jax.device_get(tree)
    leaves, treedef = jax.tree.flatten(tree)
    dev = [i for i, x in enumerate(leaves) if isinstance(x, jax.Array) and not isinstance(x, jax.core.Tracer) and x.dtype in _PACK_DTYPES]
    if len(dev) < 2:
        return jax.device_get(tree)
    rest = jax.device_get([x for i, x in enumerate(leaves) if i not in set(dev)])
    vec = np.asarray(_pack_f64([leaves[i] for i in dev]))
    out, o, it = list(leaves), 0, iter(rest)
    devset = set(dev)
    for i in range(len(leaves)):
        if i in devset:
            x = leaves[i]
            out[i] = vec[o:o + x.size].reshape(x.shape).astype(x.dtype)
            o += x.size
        else:
            out[i] = next(it)
    return jax.tree.unflatten(treedef, out)


@partial(jax.jit, compiler_options=_JIT_OPTS, static_argnames=("with_jac",))
def _bucket_rows(uidx, vals, jacs, *, with_jac: bool):
    """One bucket's rows of the upper-stage outputs in one dispatch (instead of eager gathers, whose
    index handling runs on the host): ``(m_ap, c_sp, m_sp, y0)`` and ``(jm_ap, jc_sp, jm_sp, jy0)``."""
    _, m_ap_u, c_sp_u, m_sp_u = vals
    c_sp = c_sp_u[uidx]
    rows = (m_ap_u[uidx], c_sp, m_sp_u[uidx], c_sp[:, 0, :])
    if not with_jac:
        return rows, None
    _, jm_ap_u, jc_sp_u, jm_sp_u = jacs
    jc_s = jc_sp_u[uidx]
    return rows, (jm_ap_u[uidx], jc_s, jm_sp_u[uidx], jc_s[:, 0, :, :])


@partial(jax.jit, compiler_options=_JIT_OPTS, static_argnames=("level", "order_u", "steps", "with_jac", "map_kw", "cols"))
def _upper_batch_jit(u, exc_b, defl_b, signs_b, *, level: str, order_u: int, steps: int, with_jac: bool, map_kw: tuple = (), cols: tuple | None = None):
    """``cols``: Jacobian columns for these parameter indices only (in this order), else all ``n_p``."""
    up_idx, n_p = jnp.asarray(TG.section_active_indices(level)[0], np.int32), u.shape[0]
    kw = dict(map_kw)
    def one(exc, defl, sgn):
        map_u = lambda uu: TG.upper_column_ray_map(uu, exc, defl, sgn, level=level, source_half_width=UPPER_HW_M, source_half_angle=UPPER_HA_RAD, order_upper=order_u, steps_per_piece=steps, **kw)
        eval_u = lambda s: map_u(u.at[up_idx].set(s) if up_idx.size > 0 else u)
        if not with_jac:
            return eval_u(u[up_idx])
        if cols is not None:
            act = [i for i in np.asarray(TG.section_active_indices(level)[0]).tolist() if i in cols]
            if not act:
                out = map_u(u)
                return out, tuple(jnp.zeros(x.shape + (len(cols),)) for x in out)
            a_idx, pos = jnp.asarray(act, np.int32), jnp.asarray([cols.index(i) for i in act], np.int32)
            j_sub, out = jax.jacfwd(_with_values(lambda s: map_u(u.at[a_idx].set(s))), has_aux=True)(u[a_idx])
            return out, tuple(jnp.zeros(x.shape + (len(cols),)).at[..., pos].set(js) for x, js in zip(out, j_sub))
        if up_idx.size == 0:
            out = eval_u(u[up_idx])
            return out, tuple(jnp.zeros(x.shape + (n_p,)) for x in out)
        j_sub, out = jax.jacfwd(_with_values(eval_u), has_aux=True)(u[up_idx])
        return out, tuple(jnp.zeros(x.shape + (n_p,)).at[..., up_idx].set(js) for x, js in zip(out, j_sub))
    return jax.vmap(one)(exc_b, defl_b, signs_b)


@partial(jax.jit, compiler_options=_JIT_OPTS, static_argnames=("level", "specimen", "bragg_rad", "order_l", "steps", "with_jac", "map_kw", "cols"))
def _lower_batch_jit(u, exc_b, defl_b, signs_b, y0_b, jy0_b, bundle_b=None, *, level: str, specimen: bool, bragg_rad: float, order_l: int, steps: int, with_jac: bool, map_kw: tuple = (), cols: tuple | None = None):
    """``cols``: as in :func:`_upper_batch_jit`; ``jy0_b`` then has these columns too. ``bundle_b`` (specimen
    only): one Bragg bundle per batch entry instead of all five (entries are then (shot, bundle) pairs)."""
    lo_idx, n_p = jnp.asarray(TG.section_active_indices(level)[1], np.int32), u.shape[0]
    kw = dict(map_kw)
    def one(exc, defl, sgn, y0, jy0, bnd=None):
        map_l = lambda uu, y: TG.lower_column_ray_maps(uu, exc, defl, sgn, y, level=level, specimen=specimen, bragg_angle_rad=bragg_rad, lower_half_width=LOWER_HW_M, lower_half_angle=LOWER_HA_RAD, order_lower=order_l, steps_per_piece=steps, map_kw=kw, bundle=bnd)
        eval_l = lambda s, y: map_l(u.at[lo_idx].set(s), y)
        if not with_jac:
            return eval_l(u[lo_idx], y0)
        if cols is not None:
            # y0 carries tangents only along upper-section parameters: without one among ``cols`` its
            # contribution (jc_y0 @ jy0) is exactly zero and the y0 tangents are not taken
            act = [i for i in np.asarray(TG.section_active_indices(level)[1]).tolist() if i in cols]
            need_y = any(i in cols for i in np.asarray(TG.section_active_indices(level)[0]).tolist())
            zero = lambda c: jnp.zeros(c.shape + (len(cols),))
            if act:
                a_idx, pos = jnp.asarray(act, np.int32), jnp.asarray([cols.index(i) for i in act], np.int32)
                f = lambda s, y: map_l(u.at[a_idx].set(s), y)
                if need_y:
                    (jc_sub, jc_y0), c = jax.jacfwd(_with_values(f), argnums=(0, 1), has_aux=True)(u[a_idx], y0)
                    return c, zero(c).at[..., pos].set(jc_sub) + jnp.einsum("bmjy,yk->bmjk", jc_y0, jy0)
                jc_sub, c = jax.jacfwd(_with_values(lambda s: f(s, y0)), has_aux=True)(u[a_idx])
                return c, zero(c).at[..., pos].set(jc_sub)
            if need_y:
                jc_y0, c = jax.jacfwd(_with_values(lambda y: map_l(u, y)), has_aux=True)(y0)
                return c, jnp.einsum("bmjy,yk->bmjk", jc_y0, jy0)
            c = map_l(u, y0)
            return c, zero(c)
        (jc_sub, jc_y0), c = jax.jacfwd(_with_values(eval_l), argnums=(0, 1), has_aux=True)(u[lo_idx], y0)
        return c, jnp.zeros(c.shape + (n_p,)).at[..., lo_idx].set(jc_sub) + jnp.einsum("bmjy,yk->bmjk", jc_y0, jy0)
    if bundle_b is not None:
        return jax.vmap(one)(exc_b, defl_b, signs_b, y0_b, jy0_b, bundle_b)
    return jax.vmap(one)(exc_b, defl_b, signs_b, y0_b, jy0_b)


# TITAN_FAST=litjac: specimen buckets of at least this many shot slots take the lit-bundle Jacobian below
# (measured: post 48 slots 220 -> 134 ms, proj 32 slots 89 -> 58 ms, l3 16 slots 58 -> 63 ms).
LIT_MIN_SHOTS = 32



# The same function for calls inside other jits (_lower_lit_jit): compiler options are only allowed on
# top-level jits, and the enclosing jit's options apply to its whole module.
_lower_batch_body = _lower_batch_jit.__wrapped__  # the function itself, for other jits to inline
_lower_batch_nested = jax.jit(_lower_batch_body, static_argnames=("level", "specimen", "bragg_rad", "order_l", "steps", "with_jac", "map_kw", "cols"))
# _lower_lit_jit's three lower stages as the function bodies instead of nested jit calls (read while tracing).
# L3 post-set Fisher lit call, timed in one process with the switch on/off: 39.38 -> 38.79 ms.
_INLINE_LIT = True


def _lower_in_lit(*a, **kw):
    return (_lower_batch_body if _INLINE_LIT else _lower_batch_nested)(*a, **kw)


# TITAN_FAST=pair: the lower stages of an evaluation's buckets in one jit call. They depend only on the upper
# stage's outputs, yet as separate calls they run one after the other, and each is mostly a chain of narrow
# integrator kernels (16-64 one-warp blocks, ~1 ms; node trace: 2.0 of 4.5 ms of lower kernel time per
# two-bucket evaluation in launches of at most 132 warps). In one module, CONCURRENT command-buffer
# scheduling (TITAN_FAST=concurrent) can run the buckets' chains side by side. Same computations.
@partial(jax.jit, compiler_options=_JIT_OPTS, static_argnames=("statics",))
def _lower_multi_jit(arg_list, *, statics):
    # the function bodies, not nested jit calls: with these the module ran no faster than two calls (pixel
    # pair, post Fisher: nested 64.2 ms, two calls 58.9 ms, bodies 43.5 ms; probe in one process)
    return tuple(_lower_batch_body(*a, **dict(st)) for a, st in zip(arg_list, statics))

@partial(jax.jit, compiler_options=_JIT_OPTS, static_argnames=("level", "bragg_rad", "steps", "kw_val", "kw_lit", "kw_chief", "cols", "n_lit", "crop_px", "phi_columns"))
def _lower_lit_jit(u, exc_b, defl_b, signs_b, y0_b, jy0_b, m_ap_b, c_sp_b, m_sp_b, mask_b, r_ap_m, u_q, s_q, w_q, du, fidx_l, off_b, pxm_b, *, level: str, bragg_rad: float, steps: int, kw_val: tuple, kw_lit: tuple, kw_chief: tuple, cols: tuple | None, n_lit: int, crop_px: int,
                   phi_columns: bool = False):
    """Order-3 lower maps of a specimen bucket with the Jacobian of the full jets for lit bundles only.

    The lower stage's Jacobian is bound by memory traffic and its work grows with shots x 5 bundles, but
    only about a third of the (shot, bundle) pairs are lit. A dark bundle (:func:`_dark_bundles`, decided
    from these values exactly as the pixel stage decides it) renders exact zeros, so the Jacobian of its
    jet terms never reaches the Fisher and is left zero. The moments use every bundle's chief ray through
    smooth weights, so every pair keeps its chief-ray (term 0) Jacobian, from an order-1 map (``kw_chief``)
    whose chief-ray arithmetic is that of the order-3 one. The lit pairs (``n_lit`` slots, static) are
    taken one bundle per batch entry; values come from the value path for all pairs. ``n_lit`` 0: values
    and the lit count only.
    Returns ``(values, jacobian, lit count, Jacobian finite)``; a count above ``n_lit`` means the result
    is incomplete and must be recomputed with more slots. ``phi_columns`` (TITAN_FAST=phicols): the dark test's
    monomial bases column by column (:func:`_monomial_basis` ``columns``; spots and decisions bitwise equal).
    """
    ckw = {"cols": cols} if cols is not None else {}
    common = dict(level=level, specimen=True, bragg_rad=bragg_rad, steps=steps, **ckw)
    c_b = _lower_in_lit(u, exc_b, defl_b, signs_b, y0_b, jy0_b, order_l=3, with_jac=False, map_kw=kw_val, **common)
    dark = jax.vmap(lambda ma, cs, ms, cc, off, px: _dark_bundles(ma, cs, ms, cc, r_ap_m, u_q, s_q, w_q, du, fidx_l, off, px, crop_px=crop_px, phi_columns=phi_columns))(m_ap_b, c_sp_b, m_sp_b, c_b, off_b, pxm_b)
    lit = (~dark) & (mask_b[:, None] > 0)
    if n_lit == 0:  # count only
        return c_b, None, jnp.sum(lit), jnp.asarray(True)
    n_sh, n_b = lit.shape
    flat = jnp.nonzero(lit.ravel(), size=n_lit, fill_value=n_sh * n_b)[0]
    valid = flat < n_sh * n_b
    sh, bd = jnp.where(valid, flat // n_b, 0), jnp.where(valid, flat % n_b, 0)
    _, j_lit = _lower_in_lit(u, exc_b[sh], defl_b[sh], signs_b[sh], y0_b[sh], jy0_b[sh], bd, order_l=3, with_jac=True, map_kw=kw_lit, **common)
    _, j_ch = _lower_in_lit(u, exc_b, defl_b, signs_b, y0_b, jy0_b, order_l=1, with_jac=True, map_kw=kw_chief, **common)
    jc = jnp.zeros(c_b.shape + (j_lit.shape[-1],), c_b.dtype).at[:, :, 0].set(j_ch[:, :, 0])
    jc = jc.at[jnp.where(valid, sh, n_sh), bd].set(j_lit[:, 0], mode="drop")
    return c_b, jc, jnp.sum(lit), jnp.all(jnp.isfinite(jc))


# TITAN_FAST=litpair: a Fisher evaluation's lit-bundle lower stages (_lower_lit_jit) and its other buckets' lower
# stages (_lower_multi_jit, TITAN_FAST=pair) in one jit call. They depend only on the upper stage's outputs, yet
# as two calls the other buckets' integrator chains start after the lit stage's end; in one module CONCURRENT
# command-buffer scheduling can run them side by side. Same computations (the function bodies, as in
# _lower_multi_jit).
_lower_lit_body = _lower_lit_jit.__wrapped__


@partial(jax.jit, compiler_options=_JIT_OPTS, static_argnames=("lit_statics", "statics"))
def _lower_lit_multi_jit(lit_list, arg_list, *, lit_statics, statics):
    return (tuple(_lower_lit_body(*a, **dict(st)) for a, st in zip(lit_list, lit_statics)),
            tuple(_lower_batch_body(*a, **dict(st)) for a, st in zip(arg_list, statics)))


def _render_shot(m_ap, c_sp, m_sp, c_cams, r_ap_m, u_q, s_q, w_q, du: float, exps_u, exps_l, fidx_l, off_px, dose, px_m, *, specimen: bool, crop_px: int, stencil: int):
    """Differentiable specimen cross-grating + 5-bundle Au {200} Bragg + local-stencil camera splat."""
    inv_mab, s_m = safe_inv_2x2(m_ap[:2, 2:]), s_q * TG.SOURCE_SIGMA_M
    dx0 = jnp.hstack([s_m, (inv_mab @ (r_ap_m * u_q.T - m_ap[:2, :2] @ s_m.T)).T])
    spec_pts = jnp.prod((dx0 / jnp.array([UPPER_HW_M, UPPER_HW_M, UPPER_HA_RAD, UPPER_HA_RAD])[None, :])[:, None, :] ** exps_u[None, :, :], axis=2) @ c_sp
    j_u_spec = m_sp @ jnp.vstack([jnp.zeros((2, 2)), r_ap_m * inv_mab])
    phi_l = jnp.prod(((spec_pts - c_sp[0][None, :]) / jnp.array([LOWER_HW_M, LOWER_HW_M, LOWER_HA_RAD, LOWER_HA_RAD])[None, :])[:, None, :] ** exps_l[None, :, :], axis=2)
    if specimen:
        b_probs = jnp.array([1.0 - CRYSTAL_SCATTER_FRACTION] + 4 * [CRYSTAL_SCATTER_FRACTION / 4.0])
        sig_x, sig_y = jnp.hypot(j_u_spec[0, 0], j_u_spec[0, 1]) * du / math.sqrt(12.0), jnp.hypot(j_u_spec[1, 0], j_u_spec[1, 1]) * du / math.sqrt(12.0)
        h_frac, g_off = 1.0 - GRATING_BAR_FRACTION, 0.5 * (1.0 + GRATING_BAR_FRACTION) * GRATING_PERIOD_M
        trans = w_q * periodic_grating_transmission_1d(spec_pts[:, 0], sig_x, GRATING_PERIOD_M, h_frac, g_off) * periodic_grating_transmission_1d(spec_pts[:, 1], sig_y, GRATING_PERIOD_M, h_frac, g_off)
        at_cam_5 = jnp.einsum("nm,bmj->bnj", phi_l, c_cams[:, :, :2])
        valid_5 = 1.0 / (1.0 + (jnp.sum(jnp.einsum("nm,bmj->bnj", phi_l, c_cams[:, :, 2:]) ** 2, axis=-1) / 2.25) ** 4)
        at_cam, w_all = at_cam_5.reshape(-1, 2), (b_probs[:, None] * trans[None, :] * valid_5).ravel()
    else:
        at_cam, w_all = phi_l @ c_cams[0, :, :2], w_q
    m_cam0 = c_cams[0, fidx_l, :2].T / jnp.array([LOWER_HW_M, LOWER_HW_M, LOWER_HA_RAD, LOWER_HA_RAD])[None, :]
    centres = jnp.column_stack((at_cam[:, 0], -at_cam[:, 1])) / px_m - off_px
    spot_var = jnp.maximum(jnp.sum(((m_cam0 @ (j_u_spec * du)) / px_m) ** 2) / 24.0, 1e-4)
    return fast_gaussian_splat(centres, spot_var, w_all, dose=dose, shape_yx=(crop_px, crop_px), stencil_half=stencil)


_EXPS3 = np.asarray(TG.jet_basis(3)[3])


def _monomial_basis(x, exps, columns: bool = False):
    """Monomials ``prod_i x[n, i] ** exps[m, i]`` (N, M) and their gradient (n_vars, N, M) by repeated multiplication.
    ``columns``: the values column by column from the powers (static slices; the same products in the same order as
    the table gathers, so bitwise equal). Lit call (its dark test) 19.91 -> 18.88 ms, bitwise; the pixel stage's
    spots were 0.6 % slower with an earlier, last-axis form of it (and changed by 2e-14)."""
    exps = np.asarray(exps)
    powers = [jnp.ones_like(x), x]
    for _ in range(2, int(exps.max()) + 1):
        powers.append(powers[-1] * x)
    if columns:
        def phi_col(e):
            out = powers[int(e[0])][..., 0]
            for i in range(1, exps.shape[1]):
                out = out * powers[int(e[i])][..., i]
            return out
        # stacked monomial-major (the gathers' layout): a stack along the last axis selects among the 35 columns per
        # element, divergent within every warp (lit call 19.43 ms against 18.88 ms monomial-major)
        phi = jnp.moveaxis(jnp.stack([phi_col(e) for e in exps], axis=0), 0, -1)
    else:
        table = jnp.stack(powers)
        factors = [table[exps[:, i], :, i].T for i in range(exps.shape[1])]
        phi = math.prod(factors[1:], start=factors[0])
    # The gradient column by column from the powers (static slices, no gathers from the table): the same products in
    # the same order, factors x**0 = 1.0 left out (exact), zero columns where the exponent is 0. One elementwise
    # fusion instead of gathers and transposes of (4 x M, N) arrays (L3 Fisher pixel pair 41.3 -> 39.6 ms, bitwise).
    # phi stays as it was: the value path, which needs no gradient, was 0.6 % slower with the column form.
    zero = jnp.zeros_like(x[..., 0])
    def grad_col(e, i):
        if e[i] == 0:
            return zero
        out = powers[int(e[i]) - 1][..., i] * float(e[i]) if e[i] > 1 else jnp.full_like(zero, float(e[i]))
        for k in range(exps.shape[1]):
            if k != i and e[k]:
                out = out * powers[int(e[k])][..., k]
        return out
    dphi = jnp.stack([jnp.stack([grad_col(e, i) for e in exps], axis=-1) for i in range(exps.shape[1])])
    return phi, dphi


@jax.custom_jvp
def _poly_from_basis(x, coeffs, phi, dphi):
    """``phi @ coeffs``; the tangent contracts the coefficients with the monomial gradient (x only carries tangents)."""
    return phi @ coeffs


@_poly_from_basis.defjvp
def _poly_from_basis_jvp(primals, tangents):
    x, coeffs, phi, dphi = primals
    dx, dcoeffs = tangents[:2]
    dout = phi @ dcoeffs
    for i in range(x.shape[-1]):
        dout = dout + (dphi[i] @ coeffs) * dx[:, i, None]
    return phi @ coeffs, dout


def _shift_matrices(exps) -> np.ndarray:
    """``(n_vars * M, M)``: block ``i`` maps the coefficients of monomials ``m`` to those of their derivative by
    ``x_i``, ``d phi_m / d x_i = exps[m, i] * phi_(m - e_i)``; the lowered monomials are in the basis (every
    monomial of degree below the top one is). :func:`_spots_custom` takes the polynomials' gradients from them."""
    exps = np.asarray(exps)
    n_m, n_v = exps.shape
    where = {tuple(e): j for j, e in enumerate(exps)}
    p = np.zeros((n_v, n_m, n_m))
    for m, e in enumerate(exps):
        for i in range(n_v):
            if e[i]:
                lo = list(e); lo[i] -= 1
                p[i, where[tuple(lo)], m] = float(e[i])
    return p.reshape(n_v * n_m, n_m)


_SHIFT3 = _shift_matrices(_EXPS3)


def _grating(u, sigma, period_m, hole_fraction, offset_m):
    """periodic_grating_transmission_1d with its two partial derivatives formed once per call."""
    value = lambda uu, ss: periodic_grating_transmission_1d(uu, ss, period_m, hole_fraction, offset_m)

    @jax.custom_jvp
    def tr(uu, ss):
        return value(uu, ss)

    @tr.defjvp
    def _tr_jvp(primals, tangents):
        uu, ss = primals
        out, by_u = jax.jvp(lambda a: value(a, ss), (uu,), (jnp.ones_like(uu),))
        by_s = jax.jvp(lambda b: value(uu, b), (ss,), (jnp.ones_like(ss),))[1]
        return out, by_u * tangents[0] + by_s * tangents[1]

    return tr(u, sigma)


_HALF_SQRT2 = 0.5 * math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _ndtr_pair(x):
    """``(ndtr(x), ndtr(-x))`` with the operations of ``jax.scipy.special.ndtr``, one erf and one erfc shared."""
    w = x * _HALF_SQRT2
    z = jnp.abs(w)
    e, ec = jax.lax.erf(w), jax.lax.erfc(z)
    small = z < _HALF_SQRT2
    return 0.5 * jnp.where(small, 1.0 + e, jnp.where(w > 0.0, 2.0 - ec, ec)), 0.5 * jnp.where(small, 1.0 - e, jnp.where(w < 0.0, 2.0 - ec, ec))


@jax.custom_jvp
def _erf_window(d, sig, h_half):
    """Sum over the last axis of ``normal_interval_probability((-h - d) / sig, (h - d) / sig)``."""
    lo, up = (-h_half - d) / sig, (h_half - d) / sig
    p_lo, m_lo = _ndtr_pair(lo)
    p_up, m_up = _ndtr_pair(up)
    return jnp.sum(jnp.where(lo > 0, m_lo - m_up, p_up - p_lo), axis=-1)


@_erf_window.defjvp
def _erf_window_jvp(primals, tangents):
    d, sig, h_half = primals
    dd, dsig, _ = tangents  # h_half is a constant of the model
    lo, up = (-h_half - d) / sig, (h_half - d) / sig
    p_lo, m_lo = _ndtr_pair(lo)
    p_up, m_up = _ndtr_pair(up)
    val = jnp.sum(jnp.where(lo > 0, m_lo - m_up, p_up - p_lo), axis=-1)
    f_lo, f_up = _INV_SQRT_2PI * jnp.exp(-0.5 * lo * lo), _INV_SQRT_2PI * jnp.exp(-0.5 * up * up)
    # d lo = -(dd + lo dsig) / sig, d up = -(dd + up dsig) / sig
    tan = jnp.sum(((f_lo - f_up) * dd + (f_lo * lo - f_up * up) * dsig) / sig, axis=-1)
    return val, tan


def _grating_xy(u_xy, sig_xy, period_m: float, hole_fraction: float, offset_m: float):
    """periodic_grating_transmission_1d on both axes at once: ``u_xy`` (N, 2), ``sig_xy`` (2,) -> (N, 2).

    Same formula; the 5-period erf window is one vectorised expression over (N, 2, 5) with an analytic
    tangent, so the compiled kernel holds one erf/erfc code path instead of one per edge and axis."""
    h_half = 0.5 * hole_fraction * period_m
    u_mod = jnp.mod(u_xy - offset_m + 0.5 * period_m, period_m) - 0.5 * period_m
    sig = jnp.maximum(sig_xy, 1e-12)
    shifts = jnp.array([0.0, period_m, -period_m, 2.0 * period_m, -2.0 * period_m])
    erf_5 = _erf_window(u_mod[..., None] - shifts, jnp.broadcast_to(sig[None, :, None], u_mod.shape + (5,)), jnp.asarray(h_half))
    s_rel = sig / period_m
    fourier_2 = (
        hole_fraction
        + (2.0 * jnp.sin(math.pi * hole_fraction) / math.pi) * jnp.exp(-2.0 * (math.pi * s_rel) ** 2) * jnp.cos(2.0 * math.pi * u_mod / period_m)
        + (jnp.sin(2.0 * math.pi * hole_fraction) / math.pi) * jnp.exp(-8.0 * (math.pi * s_rel) ** 2) * jnp.cos(4.0 * math.pi * u_mod / period_m)
    )
    w_wide = jax.nn.sigmoid((s_rel - 0.32) / 0.04)
    return (1.0 - w_wide) * erf_5 + w_wide * fourier_2


def _render_spots(m_ap, c_sp, m_sp, c_cams, r_ap_m, u_q, s_q, w_q, du: float, fidx_l, off_px, px_m, *, specimen: bool, bundle=None, lit=None, custom: bool = False,
                  phi_columns: bool = False):
    """Spot centres (px), weights and variance of :func:`_render_shot`; ``bundle`` selects one Bragg bundle
    (its weight multiplied by ``lit``), ``None`` keeps all of them. ``custom`` (TITAN_FAST=spotjvp, fast render
    path): the same values with the hand-written tangent of :func:`_spots_custom`."""
    fast = "render" in FAST
    if fast and custom and (not specimen or "grat" in FAST):
        sel = (jnp.asarray(0, jnp.int32), jnp.asarray(1.0)) if bundle is None else (jnp.asarray(bundle, jnp.int32), jnp.asarray(lit, jnp.float64))
        return _spots_custom(specimen, bundle is None, phi_columns)(m_ap, c_sp, m_sp, c_cams, r_ap_m, u_q, s_q, w_q, jnp.asarray(du, jnp.float64), fidx_l, off_px, px_m, *sel)
    inv_mab, s_m = safe_inv_2x2(m_ap[:2, 2:]), s_q * TG.SOURCE_SIGMA_M
    dx0 = jnp.hstack([s_m, (inv_mab @ (r_ap_m * u_q.T - m_ap[:2, :2] @ s_m.T)).T])
    sc_u = dx0 / jnp.array([UPPER_HW_M, UPPER_HW_M, UPPER_HA_RAD, UPPER_HA_RAD])[None, :]
    if fast:
        spec_pts = _poly_from_basis(sc_u, c_sp, *_monomial_basis(jax.lax.stop_gradient(sc_u), _EXPS3, phi_columns))
    else:
        spec_pts = jnp.prod(sc_u[:, None, :] ** jnp.asarray(_EXPS3)[None, :, :], axis=2) @ c_sp
    j_u_spec = m_sp @ jnp.vstack([jnp.zeros((2, 2)), r_ap_m * inv_mab])
    sc_l = (spec_pts - c_sp[0][None, :]) / jnp.array([LOWER_HW_M, LOWER_HW_M, LOWER_HA_RAD, LOWER_HA_RAD])[None, :]
    if fast:
        basis_l = _monomial_basis(jax.lax.stop_gradient(sc_l), _EXPS3, phi_columns)
        poly_l = lambda cc: _poly_from_basis(sc_l, cc, *basis_l)
    else:
        phi_l = jnp.prod(sc_l[:, None, :] ** jnp.asarray(_EXPS3)[None, :, :], axis=2)
        poly_l = lambda cc: phi_l @ cc
    grating = _grating if fast else periodic_grating_transmission_1d
    if specimen:
        b_probs = jnp.array([1.0 - CRYSTAL_SCATTER_FRACTION] + 4 * [CRYSTAL_SCATTER_FRACTION / 4.0])
        sig_x, sig_y = jnp.hypot(j_u_spec[0, 0], j_u_spec[0, 1]) * du / math.sqrt(12.0), jnp.hypot(j_u_spec[1, 0], j_u_spec[1, 1]) * du / math.sqrt(12.0)
        h_frac, g_off = 1.0 - GRATING_BAR_FRACTION, 0.5 * (1.0 + GRATING_BAR_FRACTION) * GRATING_PERIOD_M
        if "grat" in FAST:
            t_xy = _grating_xy(spec_pts[:, :2], jnp.stack([sig_x, sig_y]), GRATING_PERIOD_M, h_frac, g_off)
            trans = w_q * t_xy[:, 0] * t_xy[:, 1]
        else:
            trans = w_q * grating(spec_pts[:, 0], sig_x, GRATING_PERIOD_M, h_frac, g_off) * grating(spec_pts[:, 1], sig_y, GRATING_PERIOD_M, h_frac, g_off)
        cc, pr = (c_cams, b_probs) if bundle is None else (c_cams[bundle][None], (b_probs[bundle] * lit)[None])
        cam = poly_l(cc)
        valid = 1.0 / (1.0 + (jnp.sum(cam[..., 2:] ** 2, axis=-1) / 2.25) ** 4)
        at_cam, w_all = cam[..., :2].reshape(-1, 2), (pr[:, None] * trans[None, :] * valid).ravel()
    else:
        at_cam, w_all = poly_l(c_cams[0, :, :2]), w_q
    m_cam0 = c_cams[0, fidx_l, :2].T / jnp.array([LOWER_HW_M, LOWER_HW_M, LOWER_HA_RAD, LOWER_HA_RAD])[None, :]
    centres = jnp.column_stack((at_cam[:, 0], -at_cam[:, 1])) / px_m - off_px
    spot_var = jnp.maximum(jnp.sum(((m_cam0 @ (j_u_spec * du)) / px_m) ** 2) / 24.0, 1e-4)
    return centres, w_all, spot_var


# _spots_custom's per-shot scalars (aperture inverse, grating widths, spot variance, aperture map B): their tangents from
# explicit sums of products with static indices (2x2 and 4x4 products, the first-degree rows of c_cams[0]) instead of
# jax.jvp of the matrix expressions, whose batched tiny products are cuBLAS calls and gathers, ~25 small kernels per
# shot on its chain. Values still from the matrix expressions; tangents differ by rounding. Read at trace time.
_SPOT_SMALL_SUMS = True
_FIDX3 = np.asarray(TG.first_degree_indices(3))
assert np.array_equal(_FIDX3, np.arange(4, 0, -1)), _FIDX3  # the slice used by _spots_custom


@functools.cache
def _spots_custom(specimen: bool, all_bundles: bool, phi_columns: bool = False):
    """:func:`_render_spots` (fast render path, ``grat``) of ``(m_ap, c_sp, m_sp, c_cams, r_ap_m, u_q, s_q, w_q, du,
    fidx_l, off_px, px_m, bundle, lit)`` with a hand-written tangent (TITAN_FAST=spotjvp, _bucket_pixel_jit's
    ``spot_jvp``). Every spot's tangent
    is linear in a few small per-tangent arrays with per-spot coefficients formed once per shot:

    * upper polynomial: d spec = phi_u @ dc_sp + sum_j (phi_u @ P_j c_sp) d sc_u_j, with d sc_u = 0 on the
      source coordinates and z @ dB.T on the aperture ones (z = [u_q, s_m], B = [r inv_mab | -inv_mab m_ap[:2, :2]]);
    * lower polynomial: d cam = phi_l @ dcc + sum_i (phi_l @ P_i cc) d sc_l_i;
    * grating, validity: their partial derivatives at every spot (jax.linearize, unit tangents);
    * per-shot scalars (inv_mab, grating widths, spot variance, B): jax.jvp of the small expressions.

    So a batch of tangents takes two matrix products with the monomial bases and elementwise work, instead of
    JAX's per-operation tangents of the whole chain (slices, pads, (spots x tangents x 4) intermediates).
    Values are those of the plain operations; tangents equal JAX's up to rounding."""
    scale_u = np.array([UPPER_HW_M, UPPER_HW_M, UPPER_HA_RAD, UPPER_HA_RAD])
    scale_l = np.array([LOWER_HW_M, LOWER_HW_M, LOWER_HA_RAD, LOWER_HA_RAD])
    h_frac, g_off = 1.0 - GRATING_BAR_FRACTION, 0.5 * (1.0 + GRATING_BAR_FRACTION) * GRATING_PERIOD_M
    b_probs = np.array([1.0 - CRYSTAL_SCATTER_FRACTION] + 4 * [CRYSTAL_SCATTER_FRACTION / 4.0])
    n_m = len(_EXPS3)
    shift = _SHIFT3.reshape(4, n_m, n_m)

    def plain(m_ap, c_sp, m_sp, c_cams, r_ap_m, u_q, s_q, w_q, du, fidx_l, off_px, px_m, bsel, lit):
        return _render_spots(m_ap, c_sp, m_sp, c_cams, r_ap_m, u_q, s_q, w_q, du, fidx_l, off_px, px_m, specimen=specimen,
                             bundle=None if all_bundles else bsel, lit=None if all_bundles else lit, phi_columns=phi_columns)

    f = jax.custom_jvp(plain)

    def small(m_ap, m_sp, c_cams, r_ap_m, du, fidx_l, px_m):
        inv_mab = safe_inv_2x2(m_ap[:2, 2:])
        j_u_spec = m_sp @ jnp.vstack([jnp.zeros((2, 2)), r_ap_m * inv_mab])
        sig = jnp.stack([jnp.hypot(j_u_spec[0, 0], j_u_spec[0, 1]) * du / math.sqrt(12.0), jnp.hypot(j_u_spec[1, 0], j_u_spec[1, 1]) * du / math.sqrt(12.0)])
        m_cam0 = c_cams[0, fidx_l, :2].T / jnp.asarray(scale_l)[None, :]
        spot_var = jnp.maximum(jnp.sum(((m_cam0 @ (j_u_spec * du)) / px_m) ** 2) / 24.0, 1e-4)
        b_mat = jnp.hstack([r_ap_m * inv_mab, -(inv_mab @ m_ap[:2, :2])])
        return inv_mab, sig, spot_var, b_mat

    def small_sums(m_ap, m_sp, c_cams, r_ap_m, du, px_m):
        """``small``'s (sig, spot_var, b_mat) with sums of products and static slices (fidx_l is _FIDX3 = 4, 3, 2, 1)."""
        inv = safe_inv_2x2(m_ap[:2, 2:])
        ri = r_ap_m * inv
        j = m_sp[:, 2:3] * ri[0][None, :] + m_sp[:, 3:4] * ri[1][None, :]  # m_sp @ [0; ri]
        sig = jnp.stack([jnp.hypot(j[0, 0], j[0, 1]) * du / math.sqrt(12.0), jnp.hypot(j[1, 0], j[1, 1]) * du / math.sqrt(12.0)])
        m_cam0 = c_cams[0, 1:5, :2][::-1].T / jnp.asarray(scale_l)[None, :]
        jd = j * du
        p = m_cam0[:, 0:1] * jd[0][None, :] + m_cam0[:, 1:2] * jd[1][None, :] + m_cam0[:, 2:3] * jd[2][None, :] + m_cam0[:, 3:4] * jd[3][None, :]
        spot_var = jnp.maximum(jnp.sum((p / px_m) ** 2) / 24.0, 1e-4)
        b_mat = jnp.concatenate([ri, -(inv[:, 0:1] * m_ap[0:1, :2] + inv[:, 1:2] * m_ap[1:2, :2])], axis=1)
        return sig, spot_var, b_mat

    @f.defjvp
    def rule(primals, tangents):
        m_ap, c_sp, m_sp, c_cams, r_ap_m, u_q, s_q, w_q, du, fidx_l, off_px, px_m, bsel, lit = primals
        dm_ap, dc_sp, dm_sp, dc_cams, dr_ap = tangents[:5]
        if _SPOT_SMALL_SUMS:
            inv_mab, sig, spot_var, _ = small(m_ap, m_sp, c_cams, r_ap_m, du, fidx_l, px_m)
            d_sig, d_var, d_bmat = jax.jvp(lambda a, b, c, d: small_sums(a, b, c, d, du, px_m), (m_ap, m_sp, c_cams, r_ap_m), (dm_ap, dm_sp, dc_cams, dr_ap))[1]
        else:
            (inv_mab, sig, spot_var, _), (_, d_sig, d_var, d_bmat) = jax.jvp(
                lambda a, b, c, d: small(a, b, c, d, du, fidx_l, px_m), (m_ap, m_sp, c_cams, r_ap_m), (dm_ap, dm_sp, dc_cams, dr_ap))
        # values: the operations of _render_spots
        s_m = s_q * TG.SOURCE_SIGMA_M
        dx0 = jnp.hstack([s_m, (inv_mab @ (r_ap_m * u_q.T - m_ap[:2, :2] @ s_m.T)).T])
        sc_u = dx0 / jnp.asarray(scale_u)[None, :]
        phi_u = _monomial_basis(sc_u, _EXPS3, phi_columns)[0]
        spec_pts = phi_u @ c_sp
        sc_l = (spec_pts - c_sp[0][None, :]) / jnp.asarray(scale_l)[None, :]
        phi_l = _monomial_basis(sc_l, _EXPS3, phi_columns)[0]
        if specimen:
            cc, dcc = (c_cams, dc_cams) if all_bundles else (c_cams[bsel][None], dc_cams[bsel][None])
        else:
            cc, dcc = c_cams[0][None, :, :2], dc_cams[0][None, :, :2]
        k = cc.shape[-1]
        cam = phi_l @ cc  # (nb, N, k)
        # per-spot coefficients: partial derivatives of both polynomials (upper: aperture coordinates only)
        g_u = phi_u @ jnp.concatenate([jnp.asarray(shift[2]) @ c_sp, jnp.asarray(shift[3]) @ c_sp], axis=-1)  # (N, 8)
        d_c = (jnp.asarray(_SHIFT3) @ cc).reshape(cc.shape[0], 4, n_m, k)
        g_l = phi_l @ jnp.swapaxes(d_c, 1, 2).reshape(cc.shape[0], n_m, 4 * k)  # (nb, N, 4 k)
        if specimen:
            t_xy, lin_t = jax.linearize(lambda uu, ss: _grating_xy(uu, ss, GRATING_PERIOD_M, h_frac, g_off), spec_pts[:, :2], sig)
            g_tu = lin_t(jnp.ones_like(spec_pts[:, :2]), jnp.zeros_like(sig))
            g_ts = lin_t(jnp.zeros_like(spec_pts[:, :2]), jnp.ones_like(sig))
            trans = w_q * t_xy[:, 0] * t_xy[:, 1]
            pr = jnp.asarray(b_probs) if all_bundles else (jnp.asarray(b_probs)[bsel] * lit)[None]
            valid, lin_v = jax.linearize(lambda c: 1.0 / (1.0 + (jnp.sum(c ** 2, axis=-1) / 2.25) ** 4), cam[..., 2:])
            unit = jnp.zeros_like(cam[..., 2:])
            g_v0, g_v1 = lin_v(unit.at[..., 0].set(1.0)), lin_v(unit.at[..., 1].set(1.0))
            at_cam, w_all = cam[..., :2].reshape(-1, 2), (pr[:, None] * trans[None, :] * valid).ravel()
        else:
            at_cam, w_all = cam[0], w_q
        centres = jnp.column_stack((at_cam[:, 0], -at_cam[:, 1])) / px_m - off_px
        # tangents
        z = jnp.hstack([u_q, s_m])
        if _SPOT_SMALL_SUMS:  # z @ d_bmat.T as a sum (fuses with what follows instead of a K=4 product)
            d_scu = sum(z[:, q:q + 1] * d_bmat[:, q][None, :] for q in range(4)) / jnp.asarray(scale_u[2:])[None, :]
        else:
            d_scu = (z @ d_bmat.T) / jnp.asarray(scale_u[2:])[None, :]  # (N, 2): aperture coordinates
        d_spec = phi_u @ dc_sp + g_u[:, 0:4] * d_scu[:, 0:1] + g_u[:, 4:8] * d_scu[:, 1:2]
        d_scl = (d_spec - dc_sp[0][None, :]) / jnp.asarray(scale_l)[None, :]
        d_cam = phi_l @ dcc
        for i in range(4):
            d_cam = d_cam + g_l[..., i * k:(i + 1) * k] * d_scl[None, :, i, None]
        if specimen:
            d_t = g_tu * d_spec[:, :2] + g_ts * d_sig[None, :]
            d_trans = w_q * (d_t[:, 0] * t_xy[:, 1] + t_xy[:, 0] * d_t[:, 1])
            d_valid = g_v0 * d_cam[..., 2] + g_v1 * d_cam[..., 3]
            d_w = (pr[:, None] * (d_trans[None, :] * valid + trans[None, :] * d_valid)).ravel()
            d_at = d_cam[..., :2].reshape(-1, 2)
        else:
            d_w, d_at = jnp.zeros_like(w_q), d_cam[0]
        d_centres = jnp.column_stack((d_at[:, 0], -d_at[:, 1])) / px_m
        return (centres, w_all, spot_var), (d_centres, d_w, d_var)

    return f


def _dark_bundles(m_ap, c_sp, m_sp, c_cams, r_ap_m, u_q, s_q, w_q, du, fidx_l, off_px, px_m, *, crop_px: int, phi_columns: bool = False):
    """Bragg bundles whose spots all lie more than 40 sigma outside the crop: they add exactly 0.0 (and 0.0
    derivatives) in float64. Non-finite weights are never called dark. Gradient-free."""
    args = jax.lax.stop_gradient((m_ap, c_sp, m_sp, c_cams, r_ap_m))
    centres, w_all, spot_var = _render_spots(*args, u_q, s_q, w_q, du, fidx_l, off_px, px_m, specimen=True, phi_columns=phi_columns)
    n_b = c_cams.shape[0]
    centres, w_all = centres.reshape(n_b, -1, 2), w_all.reshape(n_b, -1)
    limit = 0.5 * crop_px + 40.0 * jnp.sqrt(jnp.maximum(spot_var, 1e-12))
    far = jnp.all((jnp.abs(centres[..., 0]) > limit) | (jnp.abs(centres[..., 1]) > limit), axis=1)
    return far & jnp.all(jnp.isfinite(w_all), axis=1)


# Shots per iteration of the pixel stage's shot scan (read while tracing). Several in one loop body gave nothing
# (k = 2, 4: Fisher pixel pair within 1 %); kept at 1.
_SHOT_UNROLL = 1
# Independent scans per bucket over consecutive runs of shots (their sums added at the end): separate loops in the
# CUDA graph, which CONCURRENT scheduling can run side by side. L3 post set, stage calls timed in one process with 2
# vs 1: value pixel pair 16.59 -> 15.70 ms, Fisher 43.30 -> 42.18 ms; 4 vs 2: value 15.82 -> 14.33 ms, Fisher 42.20 -> 42.38
# ms (within the spread); 8 vs 4: value -0.28 ms, Fisher +1.17 ms. Full L3 solves alternating 4 / 2: 12.74 / 13.02 s,
# estimates within the run-to-run spread. Sums differ by the order of addition (<= 9e-15).
_SHOT_CHAINS = 4


@partial(jax.jit, compiler_options=_JIT_OPTS, static_argnames=("specimen", "crop_px", "stencil", "with_fisher", "ap_tangent", "linearize", "unroll", "chains", "spot_jvp", "phi_columns", "pack_xs"))
def _bucket_pixel_jit(u_q, s_q, w_q, du: float, r_ap_m, dr_ap_du, exps_u, exps_l, fidx_l, m_ap_b, jm_ap_b, c_sp_b, jc_sp_b, m_sp_b, jm_sp_b, c_cams_b, jc_cams_b, off_b, obs_b, dose_b, fano_b, fano_raw_b, pxm_b, mask_b, blur_mat, *, specimen: bool, crop_px: int, stencil: int, with_fisher: bool, ap_tangent: bool = True, linearize: bool = False, unroll: bool = False, chains: int = 0, spot_jvp: bool = False,
                      phi_columns: bool = False, pack_xs: bool = False):
    """``linearize`` (TITAN_FAST=lin, fast render path, Fisher only): render each shot's primal once and map
    its linearisation over the tangent batches, instead of a ``jvp`` per batch, each of which renders the
    primal again; the tangent arithmetic is the same.

    ``unroll`` (TITAN_FAST=unroll, fast render path): the tangent batches as a static sequence instead of a
    loop. A loop inside a ``lax.cond`` branch keeps XLA from recording that conditional into the CUDA
    graph of the scan body: the host then copies each predicate back, waits for it and launches the
    branch, twice per shot, and the inner loop launches a graph per batch. Same batches, same arithmetic.

    ``spot_jvp`` (TITAN_FAST=spotjvp, fast render path): the spots' tangents from :func:`_spots_custom`'s rule
    instead of JAX's tangents of each operation of :func:`_render_spots`; values the same, tangents equal up to
    rounding."""
    n_aug = jm_ap_b.shape[-1] + int(ap_tangent)
    def scan_shot(carry, xs):
        m_ap, jm_ap, c_sp, jc_sp, m_sp, jm_sp, c_cams, jc_cams, off_px, obs_im, dose, fano, fano_raw, px_m, wm = xs
        if FAST & {"render", "lit"}:
            return _scan_shot_fast(carry, xs)
        def render_sm(ma, cs, ms, cc, rap):
            im = _render_shot(ma, cs, ms, cc, rap, u_q, s_q, w_q, du, exps_u, exps_l, fidx_l, off_px, dose, px_m, specimen=specimen, crop_px=crop_px, stencil=stencil)
            return blur_mat @ im @ blur_mat.T, im
        pred_sm, pred_im = render_sm(m_ap, c_sp, m_sp, c_cams, r_ap_m)
        obs_sm = blur_mat @ obs_im @ blur_mat.T
        vf = 0.005 * jnp.maximum(jnp.max(obs_sm), 100.0)
        mu_s, y_s = pred_sm + vf, obs_sm + vf
        loss_s = wm * jnp.sum(mu_s - y_s - y_s * (jnp.log(mu_s) - jnp.log(y_s))) / fano
        mask = pred_im > 0.02 * jnp.maximum(jnp.max(pred_im), 1.0)
        raw_chi = wm * jnp.sum(jnp.where(mask, (obs_im - pred_im) ** 2 / (fano_raw * jnp.maximum(pred_im, 1.0)), 0.0))
        n_px = wm * jnp.sum(mask.astype(jnp.float64))
        if not with_fisher:
            return (carry[0] + loss_s, carry[1] + raw_chi, carry[2] + n_px), pred_im
        inv_std = wm / jnp.sqrt(fano * jax.lax.stop_gradient(mu_s))
        res = ((pred_sm - obs_sm) * inv_std).ravel()
        tangents = tuple(jnp.moveaxis(x, -1, 0) for x in (jm_ap, jc_sp, jm_sp, jc_cams))
        j_col = jax.lax.map(lambda t: (jax.jvp(lambda a, b, c, d: render_sm(a, b, c, d, r_ap_m)[0], (m_ap, c_sp, m_sp, c_cams), t)[1] * inv_std).ravel(), tangents, batch_size=18)
        if ap_tangent:
            j_ap = (jax.jvp(lambda rap: render_sm(m_ap, c_sp, m_sp, c_cams, rap)[0], (r_ap_m,), (dr_ap_du,))[1] * inv_std).ravel()
            j_mat = jnp.vstack([j_col, j_ap[None, :]])
        else:
            j_mat = j_col
        return (carry[0] + loss_s, carry[1] + j_mat @ res, carry[2] + j_mat @ j_mat.T, carry[3] + raw_chi, carry[4] + n_px), None
    def _scan_shot_fast(carry, xs):
        m_ap, jm_ap, c_sp, jc_sp, m_sp, jm_sp, c_cams, jc_cams, off_px, obs_im, dose, fano, fano_raw, px_m, wm = xs
        obs_sm = blur_mat @ obs_im @ blur_mat.T
        vf = 0.005 * jnp.maximum(jnp.max(obs_sm), 100.0)

        def outputs(bundle, lit):
            def render_sm(ma, cs, ms, cc, rap):
                centres, w_all, spot_var = _render_spots(ma, cs, ms, cc, rap, u_q, s_q, w_q, du, fidx_l, off_px, px_m, specimen=specimen, bundle=bundle, lit=lit, custom=spot_jvp,
                                                         phi_columns=phi_columns)
                im = fast_gaussian_splat(centres, spot_var, w_all, dose=dose, shape_yx=(crop_px, crop_px), stencil_half=stencil, tangent_kernel="splat" in FAST)
                return blur_mat @ im @ blur_mat.T, im
            if with_fisher and linearize:
                (pred_sm, pred_im), render_lin = jax.linearize(render_sm, m_ap, c_sp, m_sp, c_cams, r_ap_m)
            else:
                pred_sm, pred_im = render_sm(m_ap, c_sp, m_sp, c_cams, r_ap_m)
            mu_s, y_s = pred_sm + vf, obs_sm + vf
            loss_s = wm * jnp.sum(mu_s - y_s - y_s * (jnp.log(mu_s) - jnp.log(y_s))) / fano
            mask = pred_im > 0.02 * jnp.maximum(jnp.max(pred_im), 1.0)
            raw_chi = wm * jnp.sum(jnp.where(mask, (obs_im - pred_im) ** 2 / (fano_raw * jnp.maximum(pred_im, 1.0)), 0.0))
            n_px = wm * jnp.sum(mask.astype(jnp.float64))
            if not with_fisher:
                return (loss_s, raw_chi, n_px), pred_im
            inv_std = wm / jnp.sqrt(fano * jax.lax.stop_gradient(mu_s))
            res = ((pred_sm - obs_sm) * inv_std).ravel()
            tangents = tuple(jnp.moveaxis(x, -1, 0) for x in (jm_ap, jc_sp, jm_sp, jc_cams))
            if linearize:
                z_rap = jnp.zeros_like(r_ap_m)
                # batches of 18: independent branches the CONCURRENT graph runs side by side. Fewer, larger batches
                # were slower (L3 post Fisher pixel pair, real spots: 18 40.6 ms; 18 + aperture tangent in the last
                # batch 41.7; 22 41.4; all 43 in one 42.5)
                j_col = _tangent_batches(lambda t: (render_lin(*t, z_rap)[0] * inv_std).ravel(), tangents, 18, unroll)
            else:
                j_col = _tangent_batches(lambda t: (jax.jvp(lambda a, b, c, d: render_sm(a, b, c, d, r_ap_m)[0], (m_ap, c_sp, m_sp, c_cams), t)[1] * inv_std).ravel(), tangents, 18, unroll)
            if ap_tangent:
                if linearize:
                    j_ap = (render_lin(*(jnp.zeros_like(x) for x in (m_ap, c_sp, m_sp, c_cams)), dr_ap_du)[0] * inv_std).ravel()
                else:
                    j_ap = (jax.jvp(lambda rap: render_sm(m_ap, c_sp, m_sp, c_cams, rap)[0], (r_ap_m,), (dr_ap_du,))[1] * inv_std).ravel()
                j_mat = jnp.vstack([j_col, j_ap[None, :]])
            else:
                j_mat = j_col
            return (loss_s, j_mat @ res, j_mat @ j_mat.T, raw_chi, n_px), None

        if specimen and "lit" in FAST:
            dark = _dark_bundles(m_ap, c_sp, m_sp, c_cams, r_ap_m, u_q, s_q, w_q, du, fidx_l, off_px, px_m, crop_px=crop_px, phi_columns=phi_columns)
            first = jnp.argmin(dark)
            out, ys = jax.lax.cond(jnp.sum(~dark) <= 1, lambda: outputs(first, (~dark[first]).astype(jnp.float64)), lambda: outputs(None, None))
        else:
            out, ys = outputs(None, None)
        return tuple(c + o for c, o in zip(carry, out)), ys

    init = (jnp.asarray(0.0), jnp.zeros(n_aug), jnp.zeros((n_aug, n_aug)), jnp.asarray(0.0), jnp.asarray(0.0)) if with_fisher else (jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(0.0))
    body = scan_shot
    if "skip" in FAST:  # a padded slot (weight 0) adds exact zeros: leave the carry as it is
        def body(carry, xs):
            ys = jax.eval_shape(scan_shot, carry, xs)[1]
            return jax.lax.cond(xs[-1] > 0, scan_shot, lambda c, _: (c, jax.tree.map(lambda a: jnp.zeros(a.shape, a.dtype), ys)), carry, xs)
    xs = (m_ap_b, jm_ap_b, c_sp_b, jc_sp_b, m_sp_b, jm_sp_b, c_cams_b, jc_cams_b, off_b, obs_b, dose_b, fano_b, fano_raw_b, pxm_b, mask_b)
    n_shots = mask_b.shape[0]
    if pack_xs:
        # one row per shot holding every per-shot input (all float64: the astype calls are no-ops, the packing only
        # moves data): one slice per iteration instead of one kernel per input (the shot loops are bound by how many
        # kernels they launch). The pieces are unpacked before the skip cond (its operands)
        metas = [(a.shape[1:], a.dtype) for a in xs]
        packed_xs = jnp.concatenate([jnp.reshape(a, (n_shots, -1)).astype(jnp.float64) for a in xs], axis=1)

        def unpack(row):
            out, o = [], 0
            for shp, dt in metas:
                k = math.prod(shp)
                out.append(row[o:o + k].reshape(shp).astype(dt))
                o += k
            return tuple(out)
        body_xs = body
        body = lambda carry, row: body_xs(carry, unpack(row))  # noqa: E731
        xs = packed_xs
    n_ch = min(chains or _SHOT_CHAINS, n_shots)
    if n_ch <= 1:
        return jax.lax.scan(body, init, xs, unroll=_SHOT_UNROLL)
    # independent scans over consecutive runs of shots, their sums added at the end (in chain order)
    bounds = [round(i * n_shots / n_ch) for i in range(n_ch + 1)]
    outs = [jax.lax.scan(body, init, jax.tree.map(lambda a, lo=lo, hi=hi: a[lo:hi], xs), unroll=_SHOT_UNROLL) for lo, hi in itertools.pairwise(bounds)]
    carry = outs[0][0]
    for c, _ in outs[1:]:
        carry = tuple(a + b for a, b in zip(carry, c))
    ys = None if outs[0][1] is None else jax.tree.map(lambda *a: jnp.concatenate(a), *[o[1] for o in outs])
    return carry, ys




_bucket_pixel_body = _bucket_pixel_jit.__wrapped__  # the function itself, for other jits to inline


# TITAN_FAST=pair: the pixel stages of an evaluation's buckets in one jit call. With the shot scans inside the
# CUDA graph (TITAN_FAST=loops) and CONCURRENT scheduling, the two buckets' scans run side by side (probe,
# post set: Fisher pixel pair 58.8 -> 43.5 ms, value pair 20.5 -> 16.6 ms). Same computations.
@partial(jax.jit, compiler_options=_JIT_OPTS, static_argnames=("statics",))
def _pixel_multi_jit(arg_list, *, statics):
    return tuple(_bucket_pixel_body(*a, **dict(st)) for a, st in zip(arg_list, statics))  # bodies: see _lower_multi_jit


@partial(jax.jit, compiler_options=_JIT_OPTS, static_argnames=("specimen", "with_jac"))
def _bucket_moments_jit(fidx_l, r_ap_m, dr_ap_du, m_ap_b, jm_ap_b, m_sp_b, jm_sp_b, c_cams_b, jc_cams_b, cx_b, cy_b, rms_b, pxm_b, mask_b, *, specimen: bool, with_jac: bool):
    scales_l = jnp.array([LOWER_HW_M, LOWER_HW_M, LOWER_HA_RAD, LOWER_HA_RAD])
    b_probs = jnp.array([1.0 - CRYSTAL_SCATTER_FRACTION] + 4 * [CRYSTAL_SCATTER_FRACTION / 4.0])
    def eval_all(ma_b, ms_b, cc_b, rap):
        def one(m_ap, m_sp, c_cams, cx, cy, rms, px_m, wm):
            if specimen:
                pos_5, slp_5 = c_cams[:, 0, :2], c_cams[:, 0, 2:]
                w_b = b_probs * jax.nn.sigmoid((CAMERA_HALF_WIDTH_M - jnp.max(jnp.abs(pos_5), axis=-1)) / 2e-3) / (1.0 + (jnp.sum(slp_5**2, axis=-1) / 2.25) ** 4)
                mean_xy = jnp.sum((w_b / jnp.maximum(jnp.sum(w_b), 1e-12))[:, None] * pos_5, axis=0)
                return wm * jnp.array([(mean_xy[0] - cx) / (2.5 * px_m), (mean_xy[1] - cy) / (2.5 * px_m)])
            inv_mab = safe_inv_2x2(m_ap[:2, 2:])
            j_u, j_s = m_sp @ jnp.vstack([jnp.zeros((2, 2)), rap * inv_mab]), m_sp @ jnp.vstack([jnp.eye(2), -inv_mab @ m_ap[:2, :2]])
            m_cam0 = c_cams[0, fidx_l, :2].T / scales_l[None, :]
            rms_p = jnp.sqrt(jnp.maximum(jnp.trace(m_cam0 @ (0.25 * j_u @ j_u.T + (TG.SOURCE_SIGMA_M**2) * j_s @ j_s.T) @ m_cam0.T) + (0.35 * px_m) ** 2, 1e-16))
            sig_r = jnp.sqrt(0.035**2 + (0.55 * px_m / jnp.maximum(rms, 0.5 * px_m)) ** 2)
            return wm * jnp.array([(c_cams[0, 0, 0] - cx) / (0.45 * px_m), (c_cams[0, 0, 1] - cy) / (0.45 * px_m), (jnp.log(rms_p) - jnp.log(jnp.maximum(rms, 1e-9))) / sig_r])
        return jax.vmap(one)(ma_b, ms_b, cc_b, cx_b, cy_b, rms_b, pxm_b, mask_b).ravel()
    r = eval_all(m_ap_b, m_sp_b, c_cams_b, r_ap_m)
    if not with_jac:
        return r
    j_col = jax.vmap(lambda a, b, c: jax.jvp(lambda ma, ms, cc: eval_all(ma, ms, cc, r_ap_m), (m_ap_b, m_sp_b, c_cams_b), (a, b, c))[1], in_axes=(-1, -1, -1), out_axes=1)(jm_ap_b, jm_sp_b, jc_cams_b)
    j_ap = jax.jvp(lambda rap: eval_all(m_ap_b, m_sp_b, c_cams_b, rap), (r_ap_m,), (dr_ap_du,))[1][:, None]
    return r, jnp.hstack([j_col, j_ap])


# =============================================================================
# 2. Declarative Causal Peeling Schedule & Public-Client Acquisition
# =============================================================================


def build_schedule(level: str) -> list[dict]:
    """Declarative v6 Causal Peeling schedule: L1 (36), L2 (60), L3 (88/88 distinct; c3=0 decouples Peel-2a projection)."""
    z0, rows, p, is_l3 = ZERO_POST_C2, [], level.lower(), (level == "L3")
    c3_p = 0.50 if level == "L1" else 0.0  # Decouple pure projection (Peel-2a) from hidden c3_lens in L2/L3
    def add(tag, lens, defl=None, *, dirs=None, specimen=True, binning=8):
        rows.append({"id": f"{p}-{len(rows):02d}-{tag}", "lens": z0 | lens, "deflector": defl or {}, "directions": dirs or {}, "specimen": specimen, "binning": binning})

    add("vac-blank", {"c3_lens": 0.50}, specimen=False, binning=4)
    add("vac-bragg", {"c3_lens": 0.50}, specimen=True, binning=16)
    if level in ("L2", "L3"):
        add("vac-bdu", {"c3_lens": 0.50}, {"beam_deflector_upper": (0.55, 0.25)}, specimen=False)
        add("vac-bdl", {"c3_lens": 0.50}, {"beam_deflector_lower": (-0.25, 0.55)}, specimen=False)
    add("vac-idu", {"c3_lens": c3_p}, {"image_deflector_upper": (0.85, -0.40)}, specimen=False)
    add("vac-idl", {"c3_lens": c3_p}, {"image_deflector_lower": (-0.40, -0.85)}, specimen=False)

    if level in ("L2", "L3"):
        for k, (c3, bn) in enumerate(((0.35, 8), (0.80, 4), (1.18, 4), (1.55, 4))):
            add("c3", {"c3_lens": c3}, dirs={"c3_lens": -1 if (is_l3 and k % 2 == 1) else 1}, binning=bn)
        for k, (tag, lns, bn) in enumerate((("mc-iso0", {"mini_condenser": 0.90}, 1), ("mc-iso1", {"mini_condenser": 1.40}, 1), ("mc-cpl0", {"c3_lens": 0.75, "mini_condenser": 1.35}, 4), ("mc-cpl1", {"c3_lens": 0.55, "mini_condenser": 1.88}, 4))):
            add(tag, lns, dirs={"mini_condenser": -1 if (is_l3 and k % 2 == 1) else 1}, binning=bn)
        for tag, lns, dfl, sp, bn in (("bdu-c3-hi", {"c3_lens": 1.35}, {"beam_deflector_upper": (0.45, -0.30)}, False, 8), ("bdl-c3-hi", {"c3_lens": 1.35}, {"beam_deflector_lower": (-0.30, 0.45)}, False, 8), ("bdu-mc-iso", {"mini_condenser": 1.80}, {"beam_deflector_upper": (0.45, -0.30)}, False, 1), ("bdl-mc-iso", {"mini_condenser": 1.80}, {"beam_deflector_lower": (-0.30, 0.45)}, False, 1), ("bdu-shadow", {"c3_lens": 1.18}, {"beam_deflector_upper": (0.18, -0.14)}, True, 4), ("bdl-shadow", {"c3_lens": 0.55, "mini_condenser": 1.65}, {"beam_deflector_lower": (-0.14, 0.18)}, True, 4)):
            add(tag, lns, dfl, specimen=sp, binning=bn)
        for k, (ov, sp, bn) in enumerate(((0.045, True, 8), (0.076, True, 4), (0.110, True, 4), (0.155, True, 8), (0.210, False, 4), (0.280, True, 16))):
            add("obj", {"c3_lens": 0.65, "objective_lens": ov}, dirs={"objective_lens": -1 if (is_l3 and k % 2 == 1) else 1}, specimen=sp, binning=bn)
        for tag, ov, d_nm, xy in (("bdu-obj-lo", 0.072, "beam_deflector_upper", (0.80, -0.40)), ("bdl-obj-lo", 0.072, "beam_deflector_lower", (-0.40, 0.80)), ("bdu-obj-hi", 0.180, "beam_deflector_upper", (0.65, 0.35)), ("bdl-obj-hi", 0.180, "beam_deflector_lower", (0.35, -0.65))):
            add(tag, {"c3_lens": 0.55, "objective_lens": ov}, {d_nm: xy}, specimen=False)

    for short, lname, drives, d_drives, ca, cb in (("dl", "diffraction_lens", (0.38, 0.72, 1.05, 1.25), (0.55, 1.20), "image_deflector_upper", "image_deflector_lower"), ("il", "intermediate_lens", (0.32, 0.56, 0.74, 0.88), (0.48, 0.86), "image_deflector_lower", "image_deflector_upper"), ("p1", "projector_lens_1", (0.26, 0.42, 0.54, 0.62), (0.38, 0.60), "image_deflector_upper", "image_deflector_lower"), ("p2", "projector_lens_2", (0.30, 0.48, 0.64, 0.68), (0.42, 0.62), "image_deflector_lower", "image_deflector_upper")):
        for k, (dv, bn) in enumerate(zip(drives, (16, 4, 4, 8))):
            add(f"{short}-d{k}", {"c3_lens": c3_p, lname: dv}, dirs={lname: -1 if (is_l3 and k % 2 == 1) else 1}, binning=bn)
        add(f"{short}-def1", {"c3_lens": c3_p, lname: d_drives[0]}, {ca: (0.75, -0.45)}, dirs={lname: -1 if is_l3 else 1}, specimen=False)
        add(f"{short}-def2", {"c3_lens": c3_p, lname: d_drives[1]}, {cb: (-0.45, 0.75)}, specimen=False)

    couplings = (
        (("cpl-dl-il", {"c3_lens": 0.50, "diffraction_lens": 0.55, "intermediate_lens": 0.52}, {"image_deflector_upper": (0.55, 0.30)}, False), ("cpl-il-p1", {"c3_lens": 0.50, "intermediate_lens": 0.52, "projector_lens_1": 0.48}, {"image_deflector_lower": (-0.50, 0.35)}, False), ("cpl-p1-p2", {"c3_lens": 0.50, "projector_lens_1": 0.46, "projector_lens_2": 0.58}, {"image_deflector_upper": (0.45, -0.45)}, True), ("cpl-dl-p1", {"c3_lens": 0.50, "diffraction_lens": 0.68, "projector_lens_1": 0.44}, {"image_deflector_lower": (0.45, 0.40)}, True), ("cpl-il-p2", {"c3_lens": 0.50, "intermediate_lens": 0.62, "projector_lens_2": 0.62}, {"image_deflector_upper": (-0.45, 0.40)}, True), ("cpl-dl-p2", {"c3_lens": 0.50, "diffraction_lens": 0.85, "projector_lens_2": 0.55}, {"image_deflector_upper": (0.40, -0.35), "image_deflector_lower": (-0.30, 0.40)}, False), ("cpl-3lens", {"c3_lens": 0.50, "diffraction_lens": 0.48, "intermediate_lens": 0.45, "projector_lens_2": 0.52}, {"image_deflector_lower": (-0.35, -0.40)}, True), ("cpl-4lens", {"c3_lens": 0.50, "diffraction_lens": 0.42, "intermediate_lens": 0.40, "projector_lens_1": 0.38, "projector_lens_2": 0.48}, {"image_deflector_upper": (0.35, 0.35)}, True))
        if level == "L1"
        else (("cpl-obj-dl", {"c3_lens": 0.65, "objective_lens": 0.09, "diffraction_lens": 0.55}, {"beam_deflector_upper": (0.35, -0.20)}, True), ("cpl-dl-il", {"c3_lens": c3_p, "diffraction_lens": 0.52, "intermediate_lens": 0.55}, {"image_deflector_upper": (0.55, 0.30)}, False), ("cpl-il-p1", {"c3_lens": c3_p, "intermediate_lens": 0.52, "projector_lens_1": 0.48}, {"image_deflector_lower": (-0.50, 0.35)}, False), ("cpl-p1-p2", {"c3_lens": c3_p, "projector_lens_1": 0.46, "projector_lens_2": 0.58}, {"image_deflector_upper": (0.45, -0.45)}, True), ("cpl-cond-3", {"c3_lens": 0.85, "mini_condenser": 1.25, "objective_lens": 0.10, "diffraction_lens": 0.45}, {"beam_deflector_lower": (-0.30, 0.35)}, False), ("cpl-proj-4", {"c3_lens": 0.55, "objective_lens": 0.11, "diffraction_lens": 0.42, "projector_lens_1": 0.44, "projector_lens_2": 0.56}, {"image_deflector_lower": (0.40, 0.30)}, True))
    )
    for tag, lns, dfl, sp in couplings:
        add(tag, lns, dfl, specimen=sp)

    if is_l3:
        for k, c1 in enumerate((0.58, 0.95, 1.35, 1.70)):
            add("c1-iso", {"c1_lens": c1, "c2_lens": 0.0}, dirs={"c1_lens": -1 if k % 2 == 1 else 1}, binning=2)
        for k, (c2, bn) in enumerate(((0.55, 1), (0.95, 1), (1.35, 2), (1.75, 4))):
            add("c2-iso", {"c1_lens": 0.0, "c2_lens": c2}, dirs={"c2_lens": -1 if k % 2 == 1 else 1}, binning=bn)
        for tag, c1, c2, sp, bn in (("c12-a", 0.72, 0.85, False, 2), ("c12-b", 1.45, 0.65, True, 2), ("c12-ref", 1.00, 1.00, True, 4)):
            add(tag, {"c1_lens": c1, "c2_lens": c2}, specimen=sp, binning=bn)
        for tag, c1, c2, gd, bn in (("gd-00-x", 0.0, 0.0, (1.35, 0.0), 1), ("gd-00-y", 0.0, 0.0, (0.0, 1.35), 1), ("gd-c1-075", 0.75, 0.0, (0.45, -0.30), 2), ("gd-c1-048", 0.48, 0.0, (-0.34, 0.22), 2), ("gd-c2-095", 0.0, 0.95, (0.90, -0.60), 1), ("gd-c2-145", 0.0, 1.45, (-0.70, -0.55), 2)):
            add(tag, {"c1_lens": c1, "c2_lens": c2}, {"gun_deflector": gd}, specimen=False, binning=bn)
        # 11 matched opposite-approach hysteresis reversals (88/88 distinct requested settings)
        for tag, lns, dfl, dr, sp, bn in (("hyst-c1-095-up", {"c1_lens": 0.95, "c2_lens": 0.0}, {}, {"c1_lens": 1}, True, 2), ("hyst-c1-170-up", {"c1_lens": 1.70, "c2_lens": 0.0}, {}, {"c1_lens": 1}, True, 2), ("hyst-c2-up", {"c1_lens": 0.0, "c2_lens": 1.75}, {}, {"c2_lens": 1}, True, 4), ("hyst-c2-gd-dn", {"c1_lens": 0.0, "c2_lens": 0.95}, {"gun_deflector": (0.90, -0.60)}, {"c2_lens": -1}, False, 1), ("hyst-c3-up", {"c3_lens": 1.55}, {}, {"c3_lens": 1}, True, 4), ("hyst-mc-up", {"c3_lens": 0.55, "mini_condenser": 1.88}, {}, {"mini_condenser": 1}, True, 4), ("hyst-obj-up", {"c3_lens": 0.65, "objective_lens": 0.155}, {}, {"objective_lens": 1}, True, 8), ("hyst-dl-dn", {"c3_lens": c3_p, "diffraction_lens": 1.05}, {}, {"diffraction_lens": -1}, True, 4), ("hyst-il-dn", {"c3_lens": c3_p, "intermediate_lens": 0.74}, {}, {"intermediate_lens": -1}, True, 4), ("hyst-p1-dn", {"c3_lens": c3_p, "projector_lens_1": 0.54}, {}, {"projector_lens_1": -1}, True, 4), ("hyst-p2-dn", {"c3_lens": c3_p, "projector_lens_2": 0.64}, {}, {"projector_lens_2": -1}, True, 4)):
            add(tag, lns, dfl, dirs=dr, specimen=sp, binning=bn)
    return rows


def build_holdout_schedule(level: str) -> list[dict]:
    """8 unseen compound multi-lens + dual-deflector (+ hysteresis reversal at L3) holdouts."""
    z0, is_l3 = ZERO_POST_C2, (level == "L3")
    specs = (
        ((z0 | {"c3_lens": 0.50, "diffraction_lens": 0.62, "intermediate_lens": 0.54}, {"image_deflector_upper": (0.45, -0.35)}, {}, True, 8), (z0 | {"c3_lens": 0.50, "projector_lens_1": 0.44, "projector_lens_2": 0.60}, {"image_deflector_lower": (-0.40, 0.45)}, {}, True, 8), (z0 | {"c3_lens": 0.50, "diffraction_lens": 0.52, "projector_lens_1": 0.40, "projector_lens_2": 0.54}, {}, {}, True, 8), (z0 | {"c3_lens": 0.50, "intermediate_lens": 0.66, "projector_lens_1": 0.46}, {"image_deflector_upper": (-0.50, 0.30)}, {}, True, 8), (z0 | {"c3_lens": 0.50, "diffraction_lens": 0.78, "projector_lens_1": 0.48}, {"image_deflector_upper": (0.40, -0.30), "image_deflector_lower": (-0.25, 0.35)}, {}, False, 8), (z0 | {"c3_lens": 0.50, "intermediate_lens": 0.58, "projector_lens_2": 0.64}, {"image_deflector_upper": (-0.40, 0.25), "image_deflector_lower": (0.30, 0.30)}, {}, False, 8), (z0 | {"c3_lens": 0.50, "diffraction_lens": 0.90, "intermediate_lens": 0.45}, {"image_deflector_lower": (0.45, -0.45)}, {}, False, 8), (z0 | {"c3_lens": 0.50, "intermediate_lens": 0.50, "projector_lens_1": 0.42, "projector_lens_2": 0.52}, {"image_deflector_upper": (0.45, 0.35)}, {}, False, 8))
        if level == "L1"
        else ((z0 | {"c3_lens": 1.12, "objective_lens": 0.085, "diffraction_lens": 0.48, **({"c1_lens": 0.94} if is_l3 else {})}, {"image_deflector_upper": (0.35, -0.25), **({"gun_deflector": (0.18, -0.12)} if is_l3 else {})}, {"diffraction_lens": -1, "c1_lens": -1} if is_l3 else {}, True, 8), (z0 | {"c3_lens": 0.60, "mini_condenser": 1.40, "projector_lens_1": 0.48, "projector_lens_2": 0.62}, {"image_deflector_lower": (-0.30, 0.35), "beam_deflector_upper": (0.25, -0.18)}, {"projector_lens_2": -1, "mini_condenser": -1} if is_l3 else {}, True, 8), (z0 | {"c3_lens": 0.75, "objective_lens": 0.125, "intermediate_lens": 0.62, **({"c2_lens": 1.06} if is_l3 else {})}, {"beam_deflector_lower": (-0.22, 0.28)}, {"c2_lens": -1, "intermediate_lens": -1} if is_l3 else {}, True, 8), (z0 | {"c3_lens": 1.25, "diffraction_lens": 0.42, "projector_lens_1": 0.46}, {"image_deflector_upper": (-0.35, 0.25), **({"gun_deflector": (-0.15, 0.20)} if is_l3 else {})}, {"c3_lens": -1} if is_l3 else {}, True, 4), (z0 | {"c3_lens": 0.70, "diffraction_lens": 0.60, "projector_lens_1": 0.50}, {"beam_deflector_upper": (0.40, -0.25), "image_deflector_lower": (-0.30, 0.35)}, {"projector_lens_1": -1} if is_l3 else {}, False, 8), (z0 | {"c3_lens": 0.55, "mini_condenser": 1.35, "intermediate_lens": 0.62, "projector_lens_2": 0.66}, {"beam_deflector_lower": (-0.35, 0.30), "image_deflector_upper": (0.35, 0.25)}, {"mini_condenser": -1} if is_l3 else {}, False, 8), (z0 | {"c3_lens": 0.90, "objective_lens": 0.14, "diffraction_lens": 0.50, **({"c1_lens": 1.08} if is_l3 else {})}, {"image_deflector_lower": (0.45, -0.40)}, {"c1_lens": -1, "objective_lens": -1} if is_l3 else {}, False, 8), (z0 | {"c3_lens": 0.65, "intermediate_lens": 0.58, "projector_lens_1": 0.52, **({"c2_lens": 0.92} if is_l3 else {})}, {"image_deflector_upper": (0.45, 0.35), **({"gun_deflector": (0.25, 0.18)} if is_l3 else {})}, {"c2_lens": -1} if is_l3 else {}, False, 8))
    )
    return [{"id": f"ho-{level.lower()}-{i:02d}", "lens": lns, "deflector": dfl, "directions": drs, "specimen": sp, "binning": bn} for i, (lns, dfl, drs, sp, bn) in enumerate(specs)]


def schedule_sha12(fit_specs: list[dict], holdout_specs: list[dict] | None = None, exposure_s: float = EXPOSURE_S) -> str:
    return hashlib.sha256(json.dumps({"fit": fit_specs, "holdout": holdout_specs or [], "exposure_s": exposure_s}, sort_keys=True).encode()).hexdigest()[:12]


def acquire_via_public_client(client, spec: dict, shot_seed: int | None = None, split: str = "fit", exposure_s: float = EXPOSURE_S) -> ShotObservation:
    """Acquire one shot using ONLY documented public client methods and count every attempt."""
    lens, defl, dirs_req, actual_dirs = spec["lens"], spec["deflector"], spec.get("directions") or {}, {}
    for n in TG.ALL_LENSES:
        tgt, d = float(np.clip(lens.get(n, 1.0), 0.0, 1.98)), int(dirs_req.get(n, 1))
        pre = 0.10 if tgt <= 1e-9 else (max(0.0, tgt - 0.14) if d >= 0 else min(2.0, tgt + 0.14))
        if abs(pre - tgt) < 1e-6:
            pre = tgt - 0.14 if tgt >= 0.15 else tgt + 0.14
        client.set_lens(n, pre); client.set_lens(n, tgt)
        actual_dirs[n] = 1 if tgt > pre else -1
    defl_used = {k: (float(xy[0]), float(xy[1])) for k, xy in defl.items()}
    for n in TG.ALL_DEFLECTORS:
        client.set_deflector(n, *defl_used.get(n, (0.0, 0.0)))
    client.set_specimen(bool(spec["specimen"]))
    attempts = 1
    raw = client.acquire(exposure_s, int(spec["binning"]), **({"seed": int(shot_seed)} if shot_seed is not None else {}))
    for retry in range(2):
        if int(np.asarray(raw["image"]).sum()) > 0 or not defl_used:
            break
        defl_used = {k: (0.5 * xy[0], 0.5 * xy[1]) for k, xy in defl_used.items()}
        for n in TG.ALL_DEFLECTORS:
            client.set_deflector(n, *defl_used.get(n, (0.0, 0.0)))
        raw = client.acquire(exposure_s, int(spec["binning"]), **({"seed": int(shot_seed + 50000 * (retry + 1))} if shot_seed is not None else {}))
        attempts += 1
    setting = {"lens": {k: float(np.clip(v, 0.0, 1.98)) for k, v in lens.items()}, "deflector": defl_used, "directions": actual_dirs}
    return extract_observation(raw, setting=setting, specimen=bool(spec["specimen"]), shot_id=spec["id"], split=split, attempts=attempts)


def load_or_acquire_cache(cache_path: Path, expected_meta: dict, acquire_fn=None, *, allow_acquire: bool = False) -> dict:
    """Load cache bound to ``(level, seed, fit_sha12, holdout_sha12)`` or acquire only when ``allow_acquire=True``."""
    if cache_path.exists():
        with cache_path.open("rb") as f:
            payload = pickle.load(f)
        if all(payload.get(k) == v for k, v in expected_meta.items()):
            return payload
        if not allow_acquire:
            raise RuntimeError(f"Cache binding mismatch in {cache_path} (got { {k: payload.get(k) for k in expected_meta} }, expected {expected_meta}). Pass --acquire.")
    elif not allow_acquire:
        raise RuntimeError(f"Missing cache {cache_path} for {expected_meta}. Pass --acquire.")
    if acquire_fn is None:
        raise ValueError("acquire_fn is required when allow_acquire=True and cache is missing/stale.")
    payload = acquire_fn()
    payload.update(expected_meta)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as f:
        pickle.dump(payload, f)
    return payload


# =============================================================================
# 3. Unified 3-Stage Causal Peeling + Blind Basin-Escape Solver
# =============================================================================


def parameter_prior(level: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(u_low, u_high, u_prior_mean, u_prior_prec)`` for column params + tight ``alpha_ap`` nuisance."""
    keys = TG.level_keys(level)
    n = len(keys) + 1
    u_low, u_high, u_mean, u_prec = np.full(n, -2.6), np.full(n, 2.6), np.zeros(n), np.ones(n)
    u_low[-1], u_high[-1] = -2.0, 2.0  # Tight physical C2-aperture box: alpha_ap in [0.994, 1.006]
    for i, (_, fld) in enumerate(keys):
        if fld == "hysteresis":  # Exact oracle draw: Uniform[0.0005, 0.005] = Uniform[0.25σ, 2.50σ]
            u_low[i], u_high[i], u_mean[i], u_prec[i] = 0.25, 2.50, 1.375, 1.0 / (0.649519052838329**2)
    return u_low, u_high, u_mean, u_prec


def _projected_lm_step(H, g, u, u_low, u_high, lam: float, max_step: float = 1.2, free_mask=None) -> np.ndarray:
    pinned = ((u <= u_low + 1e-12) & (g > 0.0)) | ((u >= u_high - 1e-12) & (g < 0.0))
    free = ~pinned if free_mask is None else (~pinned & np.asarray(free_mask, dtype=bool))
    du = np.zeros_like(u)
    if np.any(free):
        hf = 0.5 * (H[np.ix_(free, free)] + H[np.ix_(free, free)].T)
        du[free] = -np.linalg.solve(hf + lam * np.eye(int(free.sum())), g[free])
    norm = float(np.linalg.norm(du))
    return np.clip(u + (du * (max_step / norm) if norm > max_step else du), u_low, u_high) - u


def _make_evaluators(packed: dict, *, level: str, ap_spec: int, s_spec: int, ap_blank: int, s_blank: int, steps: int = 6, stencil: int = 4, sigma_log_i: float = 1.5e-4, include_moments: bool = False):
    n_p, (u_low_box, u_high_box, u_mean, u_prec) = len(TG.level_keys(level)), parameter_prior(level)
    n_aug, th_b = n_p + 1, float(energy2wavelength(TG.VOLTAGE_V)) / CRYSTAL_D_M
    exps_3, fidx_3, fidx_1 = jnp.asarray(TG.jet_basis(3)[3]), jnp.asarray(TG.first_degree_indices(3)), jnp.asarray(TG.first_degree_indices(1))
    quad = {True: _polar_disk_and_source(ap_spec, s_spec), False: _polar_disk_and_source(ap_blank, s_blank)}
    has_curr, c_uidx, y_curr = bool(packed["has_current"]), packed["curr_upper_idx"], packed["log_i_centered"]
    dr_ap_du = jnp.asarray(ALPHA_AP_PRIOR_SIGMA * TG.C2_APERTURE_RADIUS_M, jnp.float64)
    host = packed.setdefault("_host", {})  # numpy copies of the settings, and the static step counts so far
    up_np = np.asarray(TG.section_active_indices(level)[0], int)  # the parameters the upper stage reads
    def _fingerprint(*arrays):
        h = hashlib.sha1()
        for x in arrays:
            x = np.asarray(x)
            h.update(repr((x.dtype.str, x.shape)).encode())
            h.update(np.ascontiguousarray(x).tobytes())
        return h.hexdigest()

    def _settings(key, exc, defl, signs):
        if key not in host:
            host[key] = tuple(np.asarray(a) for a in (exc, defl, signs))
        return host[key]

    def _budget(u, a):
        return TG.step_budgets(u[:n_p], *a, level=level, steps_per_piece=steps, drift_unenergised=True)

    def _steps(key, u_np, exc, defl, signs, which):
        """Static n_steps for a batch, rounded up to 16 and never lowered.

        The first call sets it to the largest exact budget over a Sobol sample of the prior box (the
        solver clips u to the box), so the jitted maps are traced once per variant instead of each time
        an iterate needs a few more steps. A point that needs more still raises it (and recompiles):
        padded steps have h = 0, so the budget only has to be large enough.
        """
        a = _settings(key, exc, defl, signs)
        if (key, "box") not in host:
            lo, hi = np.asarray(u_low_box[:n_p]), np.asarray(u_high_box[:n_p])
            # TITAN_FAST=boxcache: the box budgets of the same settings, box, level and steps from an earlier evaluator
            # (a deterministic function of those: the same Sobol points, the same budgets)
            b_key = (level, steps, "budget" in FAST, _fingerprint(*a, lo, hi)) if "boxcache" in FAST else None
            if b_key is not None and b_key in _BOX_BUDGETS:
                host[(key, "box")] = _BOX_BUDGETS[b_key].copy()
            else:
                pts = qmc.scale(qmc.Sobol(n_p, scramble=True, seed=20261218).random_base2(8), lo, hi)
                if "budget" in FAST:
                    pt_b = TG.step_budgets_at_points(pts, *a, level=level, steps_per_piece=steps, drift_unenergised=True)
                    host[(key, "box")] = np.max(pt_b, axis=0)
                else:
                    host[(key, "box")] = np.max([_budget(u, a) for u in pts], axis=0)
                if b_key is not None:
                    _BOX_BUDGETS[b_key] = host[(key, "box")].copy()
            for w in range(3):
                host[(key, w)] = max(host.get((key, w), 0), 16 * math.ceil(host[(key, "box")][w] / 16))
        elif host.get("_deferred") is not None:
            # TITAN_FAST=budget, host-path evaluation: checked by _settle_budgets after the dispatch
            host["_deferred"].setdefault(key, (u_np, a, set()))[2].update(which)
            return tuple(host[(key, w)] for w in which)
        b = _budget(u_np, a)
        for w in which:
            n = 16 * math.ceil(b[w] / 16)
            host[(key, w)] = max(host.get((key, w), 0), n)
        return tuple(host[(key, w)] for w in which)

    def _defer_budgets():
        host["_deferred"] = {} if ("budget" in FAST and "host" in FAST) else None

    def _settle_budgets() -> bool:
        """The step-count checks _steps deferred in this evaluation (TITAN_FAST=budget), run while the GPU works;
        True if a count had to be raised (the evaluation is then redone with it, as _steps would have run it)."""
        deferred, host["_deferred"], raised = host.get("_deferred") or {}, None, False
        for key, (u_np, a, which) in deferred.items():
            # the same budgets as _budget: settings placed on the CPU once, results kept per u (the LM loop
            # evaluates an accepted trial point twice, value then Fisher)
            memo = host.setdefault(("budget_memo", key), {})
            u_key = np.asarray(u_np[:n_p], np.float64).tobytes()
            b = memo.get(u_key)
            if b is None:
                if ("cpu", key) not in host:
                    cpu = jax.devices("cpu")[0]
                    host[("cpu", key)] = tuple(jax.device_put(np.asarray(x, np.float64), cpu) for x in a)
                b = TG.step_budgets(u_np[:n_p], *host[("cpu", key)], level=level, steps_per_piece=steps, drift_unenergised=True)
                if len(memo) >= 64:
                    memo.clear()
                memo[u_key] = b
            for w in sorted(which):
                n = 16 * math.ceil(b[w] / 16)
                if n > host.get((key, w), 0):
                    host[(key, w)], raised = n, True
        return raised

    up_set, lo_set = (set(np.asarray(TG.section_active_indices(level)[i]).tolist()) for i in (0, 1))

    def _n_tan(section_set, cols):
        return len(section_set) if cols is None else len(section_set.intersection(cols))

    def _upper_kw(u_np, chunked=False, cols=None):
        kw, map_kw, sp_kw = [], [], []
        if "pad" in FAST:
            n_ap, n_sp = _steps("upper", u_np, packed["upper_exc"], packed["upper_defl"], packed["upper_signs"], (0, 1))
            kw += [("n_steps_aperture", n_ap), ("n_steps_specimen", n_sp)]
            map_kw += [("pad_steps", True), ("drift_unenergised", True)]
        if chunked:
            n_t = max(_n_tan(up_set, cols), 1)
            if RAGGED:
                # Per-chunk reservations: most chunks have no free parameter acting on them directly. The
                # first call for a column set is a probe (full uniform reservation, a valid Jacobian) that
                # records the counts; its profiles are set after that evaluation's device_get.
                st = host.setdefault(("ragged", cols), {"profiles": None, "rec": _ChunkActivity(("upper", level, cols)), "steps": None})
                _known_profiles(st, (host.get(("upper", 0)), host.get(("upper", 1))), fp_upper)
                if st["profiles"] is None:
                    if not st.get("pending"):
                        st["rec"].reset()  # counts of this probe only
                    st["pending"] = True
                    map_kw.append(("tangent_chunks", (RAGGED_CHUNKS, n_t, st["rec"])))
                else:
                    map_kw.append(("tangent_chunks", (RAGGED_CHUNKS, st["profiles"][0])))
                    sp_kw.append(("tangent_chunks", (RAGGED_CHUNKS, st["profiles"][1])))
                st["steps"] = (host.get(("upper", 0)), host.get(("upper", 1)))  # aperture, specimen section
            else:
                map_kw.append(("tangent_chunks", (_chunks_up(n_t), n_t)))
            if "chiefup" in FAST:
                map_kw.append(("chief_order_up", "kernel"))
                if RAGGED and "ragflat" in FAST:
                    map_kw.append(("tangent_layout", "flat"))
            if "upgate" in FAST:
                kw.append(("gate_aperture", True))
        return tuple(kw) + ((("map_kw", tuple(map_kw)),) if map_kw else ()) + ((("specimen_kw", tuple(sp_kw)),) if sp_kw else ())

    RAGGED = "ragged" in FAST and "host" in FAST  # probes are settled by the host-path evaluators only

    # TITAN_FAST=profskip: the settings a section's probe counts depend on (with the step grid, which is in the key)
    fp_upper = _fingerprint(packed["upper_exc"], packed["upper_defl"], packed["upper_signs"], np.asarray([steps]), np.frombuffer(level.encode(), np.uint8))
    fp_lower = [_fingerprint(b["exc"], b["defl"], b["signs"], np.asarray([steps, int(b["specimen"]), th_b]), np.frombuffer(level.encode(), np.uint8)) for b in packed["buckets"]]

    def _known_profiles(st, steps_now, fp):
        """TITAN_FAST=profskip: a section whose probe counts are known from an earlier evaluator (the same column
        set, step counts and settings) takes the profiles that were settled then instead of probing again. The
        counts depend on the step grid and field coefficients only, so a probe would report the same counts and
        the merge with _RAGGED_SEEN would give these profiles. After an overflow the section probes again as before
        (taking the stored profiles there would repeat the overflow at every evaluation); the profiles settled then,
        merged with the old ones, replace the stored ones."""
        st["fp"] = fp
        if "profskip" not in FAST or st["profiles"] is not None or st.get("pending") or st.get("old") is not None:
            return  # (a section whose ragged Jacobian overflowed probes again: its "old" profiles are merged then)
        known = _RAGGED_KNOWN.get((st["rec"].tag, steps_now, fp, RAGGED_CHUNKS, repr(_ragged_kw())))
        if known is None:
            return
        if "ragcost" in FAST or "ragflat" in FAST:  # as _ragged_settle: merged with the process's profiles of this column set
            mkey = (st["rec"].tag, steps_now)
            seen = _RAGGED_SEEN.get(mkey)
            known = known if seen is None else tuple(tuple(max(a, b) for a, b in zip(o, n)) for o, n in zip(seen, known))
            _RAGGED_SEEN[mkey] = known
        st["profiles"], st["steps"] = known, steps_now

    def _ragged_settle(checks, flags, cols):
        """After an evaluation's device_get: turn pending probes into profiles (never lowered). If a ragged
        Jacobian of a section overflowed (NaN; the caller recomputes by the step loop), that section's
        profiles for this column set are probed again and later merged with the old ones."""
        over = {sec for (sec, _), f in zip(checks, flags) if not bool(f)}
        barrier = False
        for key, st in host.items():
            if not (isinstance(key, tuple) and key and key[0] in ("ragged", "ragged_lo")):
                continue
            sec, k_cols = ("upper", key[1]) if key[0] == "ragged" else ("lower", key[2])
            if sec in over and k_cols == cols and st["profiles"] is not None:
                st["old"], st["profiles"] = st["profiles"], None
                continue
            if st.get("pending"):
                if not barrier:
                    jax.effects_barrier(); barrier = True
                rec = st["rec"].by_steps
                if all(n in rec for n in st["steps"]):
                    new = tuple(_ragged_profile(rec[n], RAGGED_CHUNKS, **_ragged_kw()) for n in st["steps"])
                    old = st.get("old")
                    new = new if old is None else tuple(tuple(max(a, b) for a, b in zip(o, n)) for o, n in zip(old, new))
                    if "ragcost" in FAST or "ragflat" in FAST:  # merged with this column set's profiles of earlier solves
                        mkey = (st["rec"].tag, st["steps"])
                        seen = _RAGGED_SEEN.get(mkey)
                        new = new if seen is None else tuple(tuple(max(a, b) for a, b in zip(o, n)) for o, n in zip(seen, new))
                        _RAGGED_SEEN[mkey] = new
                    st["profiles"] = new
                    st["pending"] = False
                    if st.get("fp") is not None:
                        _RAGGED_KNOWN[(st["rec"].tag, st["steps"], st["fp"], RAGGED_CHUNKS, repr(_ragged_kw()))] = new

    def _ragged_lo(bi, cols, n_t):
        st = host.setdefault(("ragged_lo", bi, cols), {"profiles": None, "rec": _ChunkActivity(("lower", level, bi, cols)), "steps": None})
        st["steps"] = (host.get((("bucket", bi), 2)),)
        _known_profiles(st, st["steps"], fp_lower[bi])
        if st["profiles"] is None:
            if not st.get("pending"):
                st["rec"].reset()
            st["pending"] = True
            return (RAGGED_CHUNKS, n_t, st["rec"])
        return (RAGGED_CHUNKS, st["profiles"][0])

    def _dry(kw):
        """A probe's static keywords with its tangent_chunks made activity-only (TemGymCore: the counts are
        reported, the maps and their derivatives are zeros, nothing is integrated)."""
        out = []
        for k, v in kw:
            if k == "tangent_chunks" and len(v) == 3:
                v = (*v, True)
            elif k in ("map_kw", "specimen_kw"):
                v = _dry(v)
            out.append((k, v))
        return tuple(out)

    def _dry_probes(u_np, u_col_j, cols):
        """TITAN_FAST=dry: the ragged probes of a column set as activity-only calls, settled before the
        evaluation's first Jacobian stage. A probe was a full-reservation Jacobian call whose counts reached the
        host through callbacks while it ran (~0.4 s GPU and ~0.5 s of host per solve, 15 calls), and whose
        executables the persistent compilation cache never stores (JAX skips executables with host callbacks).
        The counts are the same: they depend on the step grid and field coefficients only. A lower probe covers
        every shot and bundle of the bucket (the lit path's probe covered the lit ones), so a reservation can
        only be larger. Sections without an acting parameter among cols are not probed (as before)."""
        ckw = {"cols": cols} if cols is not None else {}
        n_cols = n_p if cols is None else len(cols)
        ran = False
        if (cols is None and up_set) or (cols is not None and up_set.intersection(cols)):
            st = host.get(("ragged", cols))
            if st is None or st["profiles"] is None:
                kw = _upper_kw(u_np, True, cols)
                if host[("ragged", cols)]["profiles"] is None:  # (TITAN_FAST=profskip may have supplied them)
                    _upper_batch_jit(u_col_j, packed["upper_exc"], packed["upper_defl"], packed["upper_signs"], level=level, order_u=1, steps=steps, with_jac=True, map_kw=_dry(kw), **ckw)
                    ran = True
        need_lo = (cols is None and (lo_set or up_set)) or (cols is not None and (lo_set.intersection(cols) or up_set.intersection(cols)))
        for bi, bkt in enumerate(packed["buckets"]) if need_lo else ():
            st = host.get(("ragged_lo", bi, cols))
            if st is not None and st["profiles"] is not None:
                continue
            kw = tuple(x for x in _lower_kw(u_np, bi, bkt, True, cols, order_l=1) if x[0] != "n_dirs")
            if host[("ragged_lo", bi, cols)]["profiles"] is not None:  # (TITAN_FAST=profskip)
                continue
            n_b = int(bkt["exc"].shape[0])
            y0, jy0 = _zeros_cached((n_b, 4)), _zeros_cached((n_b, 4, n_cols))
            _lower_batch_jit(u_col_j, bkt["exc"], bkt["defl"], bkt["signs"], y0, jy0, level=level, specimen=bkt["specimen"], bragg_rad=th_b, order_l=1, steps=steps, with_jac=True, map_kw=_dry(kw), **ckw)
            ran = True
        if ran:
            _ragged_settle([], [], cols)

    def _lower_kw(u_np, bi, bkt, chunked=False, cols=None, order_l=3):
        kw = []
        if "pad" in FAST:
            (n_lo,) = _steps(("bucket", bi), u_np, bkt["exc"], bkt["defl"], bkt["signs"], (2,))
            kw += [("n_steps", n_lo), ("pad_steps", True), ("drift_unenergised", True)]
        if chunked:
            n_t = max(_n_tan(lo_set, cols), 1)
            if RAGGED:
                # As the upper stage (_upper_kw): per-bucket probe, then per-chunk reservations.
                kw.append(("tangent_chunks", _ragged_lo(bi, cols, n_t)))
            else:
                n_c = _chunks_lo(bool(bkt["specimen"]), n_t)
                if n_c:
                    kw.append(("tangent_chunks", (n_c, n_t)))
        if "dirs" in FAST and bkt["specimen"]:
            # 22 jet directions instead of the default 28 on the specimen buckets, whose Jacobian is
            # work-bound (shots x 5 bundles x tangents x directions): ~24 % less time there. Any count >= 20
            # recovers the order-3 coefficients exactly; 22 keeps the degree-3 recovery's condition number
            # at 113 (28: 40, 20: 374). Upper and blank stages are latency-bound and keep the default.
            kw.append(("n_dirs", 22))
        if not chunked and "valchunks" in FAST:
            kw.append(("value_chunks", VALUE_CHUNKS_LO))  # value maps (and unchunked fallbacks, whose derivatives keep the one scan)
        if chunked and "lcontract" in FAST:
            kw.append(("contract_lens", True))  # with the probes' calls too, so their activity counts match
        if chunked and "chiefup" in FAST:
            kw.append(("chief_order_up", "kernel"))
            if RAGGED and "ragflat" in FAST and order_l != 1:
                # not at order 1: the one-kernel integrator is cheap enough there that the flat layout's
                # gathers cost more than the extra levels (saved momjac call 12.18 levels vs 12.86 ms flat)
                kw.append(("tangent_layout", "flat"))
        return tuple(kw)

    def _with_fallback(section, call, with_jac, kw_fn):
        """Chunked Jacobian first; recomputed by the step loop if any entry is not finite."""
        if not (with_jac and "chunks" in FAST):
            return call(kw_fn(False))
        out = call(kw_fn(True))
        if all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree.leaves(out[1])):
            return out
        FALLBACKS[section] += 1
        return call(kw_fn(False))

    def _cols(free):
        """Static parameter columns of a free mask (None: all), and whether alpha is free."""
        if free is None or "free" not in FAST:
            return None, True
        f = np.asarray(free, bool)
        cols = tuple(int(i) for i in np.flatnonzero(f[:n_p]))
        return (None, True) if len(cols) == n_p and f[n_p] else (cols, bool(f[n_p]))

    def _embed(cols, with_ap):
        """Positions of compact Jacobian columns in the full ``n_aug`` parameter vector."""
        return np.array((list(range(n_p)) if cols is None else list(cols)) + ([n_p] if with_ap else []), int)

    def _lower(u_np, u_col_j, bi, bkt, y0, jy0, order_l, with_jac, cols=None):
        call = lambda kw: _lower_batch_jit(u_col_j, bkt["exc"], bkt["defl"], bkt["signs"], y0, jy0, level=level, specimen=bkt["specimen"], bragg_rad=th_b, order_l=order_l, steps=steps, with_jac=with_jac, map_kw=kw, **({"cols": cols} if cols is not None else {}))
        if not (with_jac and "chunks" in FAST):
            return call(_lower_kw(u_np, bi, bkt))
        out = call(_lower_kw(u_np, bi, bkt, True, cols, order_l))
        if bool(jnp.all(jnp.isfinite(out[1]))):
            return out
        FALLBACKS["lower"] += 1
        return call(_lower_kw(u_np, bi, bkt))

    def _upper_and_curr(u_col_j, order_u: int, sc_i: float, with_jac: bool, u_np=None, cols=None):
        ckw = {"cols": cols} if cols is not None else {}
        u_out = _with_fallback("upper", lambda kw: _upper_batch_jit(u_col_j, packed["upper_exc"], packed["upper_defl"], packed["upper_signs"], level=level, order_u=order_u, steps=steps, with_jac=with_jac, map_kw=kw, **ckw), with_jac, lambda ch: _upper_kw(u_np, ch, cols))
        vals, jacs = u_out if with_jac else (u_out, (None, None, None, None))
        rc, jc = np.zeros(0), np.zeros((0, n_aug))
        if has_curr:
            lw_s = np.asarray(vals[0][c_uidx])
            rc = ((lw_s - lw_s.mean()) - np.asarray(y_curr)) / sc_i
            if with_jac:
                jlw_s = np.asarray(jacs[0][c_uidx])
                if cols is None:
                    jc = np.hstack([(jlw_s - jlw_s.mean(axis=0, keepdims=True)) / sc_i, np.zeros((len(rc), 1))])
                else:
                    jc = np.zeros((len(rc), n_aug)); jc[:, list(cols)] = (jlw_s - jlw_s.mean(axis=0, keepdims=True)) / sc_i
        return vals, jacs, rc, jc

    def moment_res_jac(u_np: np.ndarray, *, with_jac: bool = False, free=None):
        u_col_j, r_ap_m = jnp.asarray(u_np[:n_p], jnp.float64), jnp.asarray(TG.C2_APERTURE_RADIUS_M * (1.0 + ALPHA_AP_PRIOR_SIGMA * float(u_np[n_p])), jnp.float64)
        cols = _cols(free)[0] if with_jac else None
        (_, m_ap_u, c_sp_u, m_sp_u), (_, jm_ap_u, jc_sp_u, jm_sp_u), rc, jc = _upper_and_curr(u_col_j, 1, max(sigma_log_i * 2.0, 4e-4), with_jac, u_np, cols)
        r_parts, j_parts = ([rc] if has_curr else []), ([jc] if (has_curr and with_jac) else [])
        for bi, bkt in enumerate(packed["buckets"]):
            uidx = bkt["upper_idx"]
            y0, jy0 = c_sp_u[uidx][:, 0, :], (jc_sp_u[uidx][:, 0, :, :] if with_jac else jnp.zeros(c_sp_u[uidx][:, 0, :].shape + (n_p,)))
            l_out = _lower(u_np, u_col_j, bi, bkt, y0, jy0, 1, with_jac, cols)
            c_b, jc_b = l_out if with_jac else (l_out, jnp.zeros(l_out.shape + (n_p,)))
            jm_a, jm_s = (jm_ap_u[uidx], jm_sp_u[uidx]) if with_jac else (jnp.zeros(m_ap_u[uidx].shape + (n_p,)), jnp.zeros(m_sp_u[uidx].shape + (n_p,)))
            m_out = _bucket_moments_jit(fidx_1, r_ap_m, dr_ap_du, m_ap_u[uidx], jm_a, m_sp_u[uidx], jm_s, c_b, jc_b, bkt["cx_m"], bkt["cy_m"], bkt["rms_m"], bkt["pixel_m"], bkt["shot_mask"], specimen=bkt["specimen"], with_jac=with_jac)
            r_parts.append(np.asarray(m_out[0] if with_jac else m_out))
            if with_jac:
                if cols is None:
                    j_parts.append(np.asarray(m_out[1]))
                else:
                    jm_full = np.zeros((m_out[1].shape[0], n_aug)); jm_full[:, _embed(cols, True)] = np.asarray(m_out[1]); j_parts.append(jm_full)
        r_parts.append(np.sqrt(u_prec) * (u_np - u_mean))
        return (np.concatenate(r_parts), np.concatenate(j_parts + [np.diag(np.sqrt(u_prec))], axis=0)) if with_jac else np.concatenate(r_parts)

    def eval_pixel(u_np: np.ndarray, blur_px: float = 0.0, *, with_fisher: bool = False, free=None):
        """``free`` (mask over the ``n_aug`` parameters): Fisher and gradient exact on the free block only."""
        u_col_j, r_ap_m = jnp.asarray(u_np[:n_p], jnp.float64), jnp.asarray(TG.C2_APERTURE_RADIUS_M * (1.0 + ALPHA_AP_PRIOR_SIGMA * float(u_np[n_p])), jnp.float64)
        cols, ap_t = _cols(free) if with_fisher else (None, True)
        pkw, idx_px, idx_m = ({"ap_tangent": ap_t} if cols is not None else {}), _embed(cols, ap_t), _embed(cols, True)
        (_, m_ap_u, c_sp_u, m_sp_u), (_, jm_ap_u, jc_sp_u, jm_sp_u), rc, jc = _upper_and_curr(u_col_j, 3, sigma_log_i, with_fisher, u_np, cols)
        loss_c, chi2_c = (0.5 * float(np.sum(rc**2)), float(np.sum(rc**2)) / max(len(rc) - 1, 1)) if has_curr else (0.0, 1.0)
        g_c, h_c = (jc.T @ rc, jc.T @ jc) if (has_curr and with_fisher) else (np.zeros(n_aug), np.zeros((n_aug, n_aug)))
        loss_px, raw_chi, n_px, g_px, h_px, preds = 0.0, 0.0, 0.0, np.zeros(n_aug), np.zeros((n_aug, n_aug)), []
        for bi, bkt in enumerate(packed["buckets"]):
            uidx, sp = bkt["upper_idx"], bkt["specimen"]
            y0, jy0 = c_sp_u[uidx][:, 0, :], (jc_sp_u[uidx][:, 0, :, :] if with_fisher else jnp.zeros(c_sp_u[uidx][:, 0, :].shape + (n_p,)))
            l_out = _lower(u_np, u_col_j, bi, bkt, y0, jy0, 3, with_fisher, cols)
            c_b, jc_b = l_out if with_fisher else (l_out, jnp.zeros(l_out.shape + (n_p,)))
            jm_a, jm_s, jc_s = (jm_ap_u[uidx], jm_sp_u[uidx], jc_sp_u[uidx]) if with_fisher else (jnp.zeros(m_ap_u[uidx].shape + (n_p,)), jnp.zeros(m_sp_u[uidx].shape + (n_p,)), jnp.zeros(c_sp_u[uidx].shape + (n_p,)))
            u_q, s_q, w_q, du_q = quad[sp]
            carry, p_im = _bucket_pixel_jit(u_q, s_q, w_q, du_q, r_ap_m, dr_ap_du, exps_3, exps_3, fidx_3, m_ap_u[uidx], jm_a, c_sp_u[uidx], jc_s, m_sp_u[uidx], jm_s, c_b, jc_b, bkt["offset_px"], bkt["obs_crops"], bkt["dose"], bkt["fano"], bkt["fano_raw"], bkt["pixel_m"], bkt["shot_mask"], _blur_matrix(bkt["crop_px"], blur_px), specimen=sp, crop_px=bkt["crop_px"], stencil=stencil, with_fisher=with_fisher, linearize=_lin() and with_fisher, unroll=_unroll(), chains=_chains(), **_px_kw(with_fisher), **pkw)
            loss_px += float(carry[0])
            if with_fisher:
                if cols is None:
                    g_px += np.asarray(carry[1]); h_px += np.asarray(carry[2])
                else:
                    g_px[idx_px] += np.asarray(carry[1]); h_px[np.ix_(idx_px, idx_px)] += np.asarray(carry[2])
                raw_chi += float(carry[3]); n_px += float(carry[4])
            else:
                raw_chi += float(carry[1]); n_px += float(carry[2]); preds.append(np.asarray(p_im)[: bkt["count"]])
            if include_moments:
                m_out = _bucket_moments_jit(fidx_3, r_ap_m, dr_ap_du, m_ap_u[uidx], jm_a, m_sp_u[uidx], jm_s, c_b, jc_b, bkt["cx_m"], bkt["cy_m"], bkt["rms_m"], bkt["pixel_m"], bkt["shot_mask"], specimen=sp, with_jac=with_fisher)
                rm = np.asarray(m_out[0] if with_fisher else m_out)
                loss_px += 0.5 * float(np.sum(rm**2))
                if with_fisher:
                    jm = np.asarray(m_out[1])
                    if cols is None:
                        g_px += jm.T @ rm; h_px += jm.T @ jm
                    else:
                        g_px[idx_m] += jm.T @ rm; h_px[np.ix_(idx_m, idx_m)] += jm.T @ jm
        du_p = u_np - u_mean
        loss_tot, chi_px = loss_px + loss_c + 0.5 * float(np.sum(u_prec * du_p**2)), raw_chi / max(n_px, 1.0)
        return (loss_tot, g_px + g_c + u_prec * du_p, h_px + h_c + np.diag(u_prec), chi_px, int(round(n_px)), h_px, h_c, chi2_c) if with_fisher else (loss_tot, chi_px, int(round(n_px)), preds)

    # TITAN_FAST=host: the same evaluations with every stage of every bucket dispatched before any result
    # is read (one device_get at the end), the per-bucket rows gathered in one jitted call, and constant
    # arrays built once. The host no longer stops between buckets, so the GPU runs the stages back to
    # back. Same operations and the same order of the host-side sums, so the results are identical.
    c_uidx_np, y_curr_np = np.asarray(c_uidx), np.asarray(y_curr)

    # The chunked tangent rule returns NaN when it cannot represent a Jacobian; the step loop then
    # recomputes it. Here the finiteness flags travel with the evaluation's one device_get instead of
    # stopping the host after every Jacobian stage; on a non-finite flag the whole evaluation is redone
    # without chunks (``checks`` collects (section, flag) pairs; ``chunked`` False is the fallback).
    def _upper(u_col_j, order_u, with_jac, u_np, cols, chunked=True, checks=None):
        ckw = {"cols": cols} if cols is not None else {}
        ch = with_jac and chunked and "chunks" in FAST
        kw = _upper_kw(u_np, ch, cols)
        if not with_jac and (order_u == 3 or "mcompose" in FAST) and "compose" in FAST:
            # TITAN_FAST=compose: values by TemGymCore's compose_steps (chief rays through the steps, the
            # step maps all at once, then a tree of Carleman products) instead of one long chain per jet
            # direction: the upper value stage is bound by that chain (~1300 threads, 384 + 576 steps).
            # Differs from the step loop at the 1e-12 rounding level of the composition, like the chunked
            # tangent rule that already supplies the Jacobian calls' values. Order 3 only (pixel values):
            # on the order-1 moment maps it moved moment residuals by up to 3.5e-12 for ~1 s per solve.
            d = dict(kw)
            d["map_kw"] = tuple(d.get("map_kw", ())) + (("compose_steps", True),)
            kw = tuple(d.items())
        # TITAN_FAST=upcache: the upper stage reads only the upper-section parameters (and the dataset's fixed
        # settings); while those are unchanged (a peel layer that frees none of them) the last result is reused
        # (a hit is checked for finiteness again, so the fallback still sees a NaN Jacobian)
        c_key, u_key, u_out = ("_upcache", order_u, with_jac, cols), None, None
        if "upcache" in FAST and u_np is not None and not isinstance(u_col_j, jax.core.Tracer):
            u_key = (kw, np.asarray(u_np, np.float64)[up_np].tobytes())
            hit = host.get(c_key)
            u_out = hit[1] if hit is not None and hit[0] == u_key else None
        if u_out is None:
            u_out = _upper_batch_jit(u_col_j, packed["upper_exc"], packed["upper_defl"], packed["upper_signs"], level=level, order_u=order_u, steps=steps, with_jac=with_jac, map_kw=kw, **ckw)
            if u_key is not None:
                host[c_key] = (u_key, u_out)
        if ch and checks is not None:
            checks.append(("upper", _all_finite(u_out[1])))
        return u_out if with_jac else (u_out, None)

    def _lower_h(u_np, u_col_j, bi, bkt, y0, jy0, order_l, with_jac, cols, chunked, checks, defer=None):
        """The lower stage of one bucket; with ``defer`` (a list) only its arguments are queued there for
        :func:`_lower_flush` (TITAN_FAST=pair) and None is returned."""
        kw = _lower_kw(u_np, bi, bkt, with_jac and chunked and "chunks" in FAST, cols, order_l)
        if not with_jac and (order_l == 3 or "mcompose" in FAST) and "lcompose" in FAST and not bkt["specimen"]:
            kw = kw + (("compose_steps", True),)
        args = (u_col_j, bkt["exc"], bkt["defl"], bkt["signs"], y0, jy0)
        st = dict(level=level, specimen=bkt["specimen"], bragg_rad=th_b, order_l=order_l, steps=steps, with_jac=with_jac, map_kw=kw, **({"cols": cols} if cols is not None else {}))
        chk = any(k == "tangent_chunks" for k, _ in kw)
        if defer is not None:
            defer.append((args, tuple(st.items()), chk))
            return None
        out = _lower_batch_jit(*args, **st)
        if chk:
            checks.append(("lower", _all_finite(out[1])))
        return out

    def _lower_flush(defer, checks, lit_defer=None, lits=None):
        """The queued lower stages: one call of :func:`_lower_multi_jit` (a single one as before); with queued
        lit-bundle stages (TITAN_FAST=litpair) one call of :func:`_lower_lit_multi_jit` for all. Returns the
        lower outputs and the lit stages' (values, Jacobian)."""
        lit_res = []
        if lit_defer:
            lit_outs, outs = _lower_lit_multi_jit([d[0] for d in lit_defer], [d[0] for d in defer], lit_statics=tuple(d[1] for d in lit_defer), statics=tuple(d[1] for d in defer))
            for (_, _, key, n_slots, chunked), (c_b, jc_b, count, fin) in zip(lit_defer, lit_outs):
                lits.append((key, count, n_slots))
                if chunked:
                    checks.append(("lower", fin))
                lit_res.append((c_b, jc_b))
        elif len(defer) == 1:
            outs = (_lower_batch_jit(*defer[0][0], **dict(defer[0][1])),)
        else:
            outs = _lower_multi_jit([d[0] for d in defer], statics=tuple(d[1] for d in defer))
        for (_, _, chk), out in zip(defer, outs):
            if chk:
                checks.append(("lower", _all_finite(out[1])))
        return outs, lit_res

    def _lit_kws(u_np, bi, bkt, cols, chunked):
        base = tuple(x for x in _lower_kw(u_np, bi, bkt) if x[0] != "n_dirs")
        kw_val = _lower_kw(u_np, bi, bkt)
        n_t = max(_n_tan(lo_set, cols), 1)
        lc = ((("contract_lens", True),) if "lcontract" in FAST else ()) + ((("chief_order_up", "kernel"),) if "chiefup" in FAST and chunked else ())
        if RAGGED and chunked and "chiefup" in FAST and "ragflat" in FAST:
            # as _lower_kw: the exact-count reservations in the flat layout (production lit calls, bitwise equal:
            # 28.34 -> 26.94 ms and 12.19 -> 11.25 ms against the levels layout they had)
            lc += (("tangent_layout", "flat"),)
        if RAGGED and chunked:
            # lit pairs and chief rays share the bucket's ragged reservations (its probe records both)
            tc = (("tangent_chunks", _ragged_lo(bi, cols, n_t)),)
            return kw_val, kw_val + tc + lc, base + (("n_dirs", 4),) + tc + lc
        kw_chief = base + (("n_dirs", 4),) + ((("tangent_chunks", (6, n_t)),) if chunked else ())
        return kw_val, kw_val + lc, kw_chief + lc

    def _lower_lit(u_np, u_col_j, bi, bkt, y0, jy0, rows, cols, r_ap_m, chunked, checks, lits, lit_defer=None):
        """Lit-bundle lower stage of a large specimen bucket (TITAN_FAST=litjac); see :func:`_lower_lit_jit`.
        With ``lit_defer`` (a list; TITAN_FAST=litpair) its arguments are queued there for :func:`_lower_flush`
        and None is returned."""
        m_ap, c_sp, m_sp = rows
        kw_val, kw_lit, kw_chief = _lit_kws(u_np, bi, bkt, cols, chunked)
        u_q, s_q, w_q, du_q = quad[True]
        key = ("lit", bi)
        n_slots = bkt["exc"].shape[0] * 5
        args = (u_col_j, bkt["exc"], bkt["defl"], bkt["signs"], y0, jy0, m_ap, c_sp, m_sp, bkt["shot_mask"], r_ap_m, u_q, s_q, w_q, du_q, fidx_3, bkt["offset_px"], bkt["pixel_m"])
        st = lambda n_lit: (("level", level), ("bragg_rad", th_b), ("steps", steps), ("kw_val", kw_val), ("kw_lit", kw_lit), ("kw_chief", kw_chief), ("cols", cols), ("n_lit", n_lit), ("crop_px", bkt["crop_px"]),
                             ("phi_columns", "phicols" in FAST))
        call = lambda n_lit: _lower_lit_jit(*args, **dict(st(n_lit)))
        if key not in host:
            # first use: the exact count sets the static slot count (one synchronising read per bucket)
            host[key] = min(n_slots, 16 * max(1, math.ceil(int(call(0)[2]) / 16)))
        if lit_defer is not None:
            lit_defer.append((args, st(host[key]), key, n_slots, chunked))
            return None
        c_b, jc_b, count, fin = call(host[key])
        lits.append((key, count, n_slots))
        if chunked:
            checks.append(("lower", fin))
        return c_b, jc_b

    def _u_dev(u_np):
        if "put" in FAST:
            return _put_u(np.asarray(u_np, np.float64), n_p=n_p)
        return jnp.asarray(u_np[:n_p], jnp.float64), jnp.asarray(TG.C2_APERTURE_RADIUS_M * (1.0 + ALPHA_AP_PRIOR_SIGMA * float(u_np[n_p])), jnp.float64)

    def _curr_host(lw0, jlw0, sc_i, with_jac, cols):
        """Beam-current residuals from host copies of the upper stage's first output (as _upper_and_curr)."""
        rc, jc = np.zeros(0), np.zeros((0, n_aug))
        if has_curr:
            lw_s = lw0[c_uidx_np]
            rc = ((lw_s - lw_s.mean()) - y_curr_np) / sc_i
            if with_jac:
                jlw_s = jlw0[c_uidx_np]
                if cols is None:
                    jc = np.hstack([(jlw_s - jlw_s.mean(axis=0, keepdims=True)) / sc_i, np.zeros((len(rc), 1))])
                else:
                    jc = np.zeros((len(rc), n_aug)); jc[:, list(cols)] = (jlw_s - jlw_s.mean(axis=0, keepdims=True)) / sc_i
        return rc, jc

    def _bucket_inputs(u_np, u_col_j, bi, bkt, vals, jacs, order_l, with_jac, cols, r_ap_m=None, chunked=True, checks=None, lits=None):
        return _bucket_inputs_all(u_np, u_col_j, vals, jacs, order_l, with_jac, cols, r_ap_m, chunked, checks, lits, only=bi)[0]

    def _bucket_inputs_all(u_np, u_col_j, vals, jacs, order_l, with_jac, cols, r_ap_m=None, chunked=True, checks=None, lits=None, only=None):
        """Upper rows and lower stage of every bucket (or of bucket ``only``); with TITAN_FAST=pair the lower
        stages not on the lit path go to the GPU in one call."""
        checks = [] if checks is None else checks
        sel = list(enumerate(packed["buckets"])) if only is None else [(only, packed["buckets"][only])]
        defer = [] if ("pair" in FAST and only is None) else None
        lit_defer = [] if (defer is not None and "litpair" in FAST) else None
        rows, l_outs, lit_bis = [], {}, set()
        for bi, bkt in sel:
            (m_ap, c_sp, m_sp, y0), tj = _bucket_rows(bkt["upper_idx"], vals, jacs, with_jac=with_jac)
            jy0 = tj[3] if with_jac else _zeros_cached(y0.shape + (n_p,))
            rows.append((bi, m_ap, c_sp, m_sp, tj))
            if with_jac and order_l == 3 and bkt["specimen"] and "litjac" in FAST and r_ap_m is not None and bkt["exc"].shape[0] >= LIT_MIN_SHOTS:
                l_outs[bi] = _lower_lit(u_np, u_col_j, bi, bkt, y0, jy0, (m_ap, c_sp, m_sp), cols, r_ap_m, chunked, checks, lits, lit_defer)
                if l_outs[bi] is None:
                    lit_bis.add(bi)
            else:
                l_outs[bi] = _lower_h(u_np, u_col_j, bi, bkt, y0, jy0, order_l, with_jac, cols, chunked, checks, defer)
        if defer or lit_defer:
            flushed, lit_res = _lower_flush(defer, checks, lit_defer, lits)
            flushed, lit_res = iter(flushed), iter(lit_res)
            l_outs = {bi: (out if out is not None else next(lit_res) if bi in lit_bis else next(flushed)) for bi, out in l_outs.items()}
        res = []
        for bi, m_ap, c_sp, m_sp, tj in rows:
            l_out = l_outs[bi]
            c_b, jc_b = l_out if with_jac else (l_out, _zeros_cached(l_out.shape + (n_p,)))
            if with_jac:
                jm_a, jc_s, jm_s = tj[:3]
            else:
                jm_a, jc_s, jm_s = (_zeros_cached(a.shape + (n_p,)) for a in (m_ap, c_sp, m_sp))
            res.append((m_ap, jm_a, c_sp, jc_s, m_sp, jm_s, c_b, jc_b))
        return res

    def moment_res_jac_host(u_np: np.ndarray, *, with_jac: bool = False, free=None, chunked: bool = True):
        u_col_j, r_ap_m = _u_dev(u_np)
        cols = _cols(free)[0] if with_jac else None
        checks = []
        _defer_budgets()
        if with_jac and chunked and RAGGED and "dry" in FAST:
            _dry_probes(u_np, u_col_j, cols)
        vals, jacs = _upper(u_col_j, 1, with_jac, u_np, cols, chunked, checks)
        outs = []
        ins = _bucket_inputs_all(u_np, u_col_j, vals, jacs, 1, with_jac, cols, chunked=chunked, checks=checks) if "pair" in FAST else None
        for bi, bkt in enumerate(packed["buckets"]):
            m_ap, jm_a, c_sp, jc_s, m_sp, jm_s, c_b, jc_b = ins[bi] if ins is not None else _bucket_inputs(u_np, u_col_j, bi, bkt, vals, jacs, 1, with_jac, cols, chunked=chunked, checks=checks)
            outs.append(_bucket_moments_jit(fidx_1, r_ap_m, dr_ap_du, m_ap, jm_a, m_sp, jm_s, c_b, jc_b, bkt["cx_m"], bkt["cy_m"], bkt["rms_m"], bkt["pixel_m"], bkt["shot_mask"], specimen=bkt["specimen"], with_jac=with_jac))
        if _settle_budgets():
            return moment_res_jac_host(u_np, with_jac=with_jac, free=free, chunked=chunked)
        outs, lw0, jlw0, flags = _device_get((outs, vals[0] if has_curr else None, jacs[0] if (has_curr and with_jac) else None, [f for _, f in checks]))
        _ragged_settle(checks, flags, cols)
        if not all(bool(f) for f in flags):
            for (sec, _), f in zip(checks, flags):
                FALLBACKS[sec] += int(not bool(f))
            return moment_res_jac_host(u_np, with_jac=with_jac, free=free, chunked=False)
        rc, jc = _curr_host(lw0, jlw0, max(sigma_log_i * 2.0, 4e-4), with_jac, cols)
        r_parts, j_parts = ([rc] if has_curr else []), ([jc] if (has_curr and with_jac) else [])
        for m_out in outs:
            r_parts.append(np.asarray(m_out[0] if with_jac else m_out))
            if with_jac:
                if cols is None:
                    j_parts.append(np.asarray(m_out[1]))
                else:
                    jm_full = np.zeros((m_out[1].shape[0], n_aug)); jm_full[:, _embed(cols, True)] = np.asarray(m_out[1]); j_parts.append(jm_full)
        r_parts.append(np.sqrt(u_prec) * (u_np - u_mean))
        return (np.concatenate(r_parts), np.concatenate(j_parts + [np.diag(np.sqrt(u_prec))], axis=0)) if with_jac else np.concatenate(r_parts)

    def _budget_keys(u_np0):
        """The step-count keys a value evaluation's stage calls use, with their settings (for _budgets_raised);
        the first pass sets the box budgets of a fresh evaluator (_steps defers nothing then)."""
        for _ in range(2):
            host["_deferred"] = {}
            _upper_kw(u_np0)
            for bi, bkt in enumerate(packed["buckets"]):
                _lower_kw(u_np0, bi, bkt)
            rec, host["_deferred"] = host["_deferred"], None
        return rec

    def _budgets_raised(us, rec) -> bool:
        """Each point's step budgets checked as a host-path evaluation checks them (_settle_budgets)."""
        raised = False
        for u_np in us:
            host["_deferred"] = {k: (u_np, a, set(which)) for k, (_, a, which) in rec.items()}
            raised = _settle_budgets() or raised
        return raised

    def _mom_value_dev(u_col_j, r_ap_m, u_np0):
        """The device part of a value-only moment evaluation on the host path (the calls of moment_res_jac_host
        with with_jac=False), as one function of (u columns, C2 aperture radius) for vmap. ``u_np0`` only
        serves the static step counts, which hold for every point of the prior box (see _steps)."""
        vals, _ = _upper(u_col_j, 1, False, u_np0, None, True, None)
        ins = _bucket_inputs_all(u_np0, u_col_j, vals, None, 1, False, None, chunked=True)
        outs = [_bucket_moments_jit(fidx_1, r_ap_m, dr_ap_du, m_ap, jm_a, m_sp, jm_s, c_b, jc_b, bkt["cx_m"], bkt["cy_m"], bkt["rms_m"], bkt["pixel_m"], bkt["shot_mask"], specimen=bkt["specimen"], with_jac=False)
                for (m_ap, jm_a, c_sp, jc_s, m_sp, jm_s, c_b, jc_b), bkt in zip(ins, packed["buckets"])]
        return outs, (vals[0] if has_curr else None)

    def moment_values_many(us):
        """TITAN_FAST=momscreen: value-only moment residuals of several points (rows of ``us``) with each stage
        call made once for all of them (vmap over the host path's stage calls, no outer jit: each jitted stage
        is compiled for the batch with its own compiler options), instead of one evaluation after the other: the
        candidate screening of a peel layer is a few dozen independent value evaluations, each a few
        latency-bound kernel chains. Each point's step budgets are checked as moment_res_jac_host checks them; a
        raised count redoes the batch."""
        us = np.asarray(us, np.float64)
        while True:
            rec = _budget_keys(us[0])
            def f(u_col_j, r_ap_m):
                host["_deferred"], _STAGE_ZEROS[0] = {}, True  # statics only (checked per point below)
                try:
                    return _mom_value_dev(u_col_j, r_ap_m, us[0])
                finally:
                    host["_deferred"], _STAGE_ZEROS[0] = None, False
            r_ap = TG.C2_APERTURE_RADIUS_M * (1.0 + ALPHA_AP_PRIOR_SIGMA * us[:, n_p])  # as _u_dev's host expression
            out = jax.vmap(f)(jnp.asarray(us[:, :n_p]), jnp.asarray(r_ap))
            if not _budgets_raised(us, rec):  # while the GPU works
                break
        outs, lw0 = _device_get(out)
        sc = max(sigma_log_i * 2.0, 4e-4)
        res = []
        for i, u_np in enumerate(us):
            rc, _ = _curr_host(lw0[i] if has_curr else None, None, sc, False, None)
            res.append(np.concatenate(([rc] if has_curr else []) + [np.asarray(o[i]) for o in outs] + [np.sqrt(u_prec) * (u_np - u_mean)]))
        return res

    moment_res_jac_host.values_many = moment_values_many

    def _pixel_value_dev(u_col_j, r_ap_m, u_np0, blur_px):
        """The device part of a value-only pixel evaluation on the host path (eval_pixel_host's calls with
        with_fisher=False, every bucket's pixel stage in one call as with TITAN_FAST=pair), for vmap; see
        _mom_value_dev."""
        vals, _ = _upper(u_col_j, 3, False, u_np0, None, True, None)
        ins = _bucket_inputs_all(u_np0, u_col_j, vals, None, 3, False, None, r_ap_m, True, None, None)
        px_args = []
        for bkt, (m_ap, jm_a, c_sp, jc_s, m_sp, jm_s, c_b, jc_b) in zip(packed["buckets"], ins):
            sp = bkt["specimen"]
            u_q, s_q, w_q, du_q = quad[sp]
            a = (u_q, s_q, w_q, du_q, r_ap_m, dr_ap_du, exps_3, exps_3, fidx_3, m_ap, jm_a, c_sp, jc_s, m_sp, jm_s, c_b, jc_b, bkt["offset_px"], bkt["obs_crops"], bkt["dose"], bkt["fano"], bkt["fano_raw"], bkt["pixel_m"], bkt["shot_mask"], _blur_matrix_cached(bkt["crop_px"], float(blur_px)))
            st = {"specimen": sp, "crop_px": bkt["crop_px"], "stencil": stencil, "with_fisher": False, "linearize": False, "unroll": _unroll(), "chains": _chains()}
            m_out = _bucket_moments_jit(fidx_3, r_ap_m, dr_ap_du, m_ap, jm_a, m_sp, jm_s, c_b, jc_b, bkt["cx_m"], bkt["cy_m"], bkt["rms_m"], bkt["pixel_m"], bkt["shot_mask"], specimen=sp, with_jac=False) if include_moments else None
            px_args.append((a, tuple(st.items()), m_out))
        px = _pixel_multi_jit([x[0] for x in px_args], statics=tuple(x[1] for x in px_args)) if len(px_args) > 1 else (_bucket_pixel_jit(*px_args[0][0], **dict(px_args[0][1])),)
        return [(carry, p_im, x[2]) for (carry, p_im), x in zip(px, px_args)], (vals[0] if has_curr else None)

    def pixel_values_many(us, blur_px: float = 0.0):
        """TITAN_FAST=pxscreen: eval_pixel_host(u, blur_px) (values) of several points with each stage call made
        once for all of them, as moment_values_many does for the moments: the pixel ranking of a peel layer's
        candidates. Same results per point as eval_pixel_host up to the stage calls' rounding under vmap."""
        us = np.asarray(us, np.float64)
        while True:
            rec = _budget_keys(us[0])
            def f(u_col_j, r_ap_m):
                host["_deferred"], _STAGE_ZEROS[0] = {}, True  # statics only (checked per point below)
                try:
                    return _pixel_value_dev(u_col_j, r_ap_m, us[0], blur_px)
                finally:
                    host["_deferred"], _STAGE_ZEROS[0] = None, False
            r_ap = TG.C2_APERTURE_RADIUS_M * (1.0 + ALPHA_AP_PRIOR_SIGMA * us[:, n_p])  # as _u_dev's host expression
            out = jax.vmap(f)(jnp.asarray(us[:, :n_p]), jnp.asarray(r_ap))
            if not _budgets_raised(us, rec):  # while the GPU works
                break
        pending, lw0 = _device_get(out)
        _ragged_settle([], [], None)  # as eval_pixel_host after its device_get (pending probes of earlier calls)
        return [_pixel_finish(u_np, [(tuple(c[i] for c in carry), p_im[i], None if m is None else m[i]) for carry, p_im, m in pending],
                              lw0[i] if has_curr else None, None, False, None, None, None) for i, u_np in enumerate(us)]

    def _pixel_finish(u_np, pending, lw0, jlw0, with_fisher, cols, idx_px, idx_m):
        """eval_pixel_host's result from host copies of its device outputs (``pending``: per bucket the pixel
        carry, the predicted images of a value call, the moment output)."""
        rc, jc = _curr_host(lw0, jlw0, sigma_log_i, with_fisher, cols)
        loss_c, chi2_c = (0.5 * float(np.sum(rc**2)), float(np.sum(rc**2)) / max(len(rc) - 1, 1)) if has_curr else (0.0, 1.0)
        g_c, h_c = (jc.T @ rc, jc.T @ jc) if (has_curr and with_fisher) else (np.zeros(n_aug), np.zeros((n_aug, n_aug)))
        loss_px, raw_chi, n_px, g_px, h_px, preds = 0.0, 0.0, 0.0, np.zeros(n_aug), np.zeros((n_aug, n_aug)), []
        for bkt, (carry, p_im, m_out) in zip(packed["buckets"], pending):
            loss_px += float(carry[0])
            if with_fisher:
                if cols is None:
                    g_px += np.asarray(carry[1]); h_px += np.asarray(carry[2])
                else:
                    g_px[idx_px] += np.asarray(carry[1]); h_px[np.ix_(idx_px, idx_px)] += np.asarray(carry[2])
                raw_chi += float(carry[3]); n_px += float(carry[4])
            else:
                raw_chi += float(carry[1]); n_px += float(carry[2]); preds.append(np.asarray(p_im)[: bkt["count"]])
            if include_moments:
                rm = np.asarray(m_out[0] if with_fisher else m_out)
                loss_px += 0.5 * float(np.sum(rm**2))
                if with_fisher:
                    jm = np.asarray(m_out[1])
                    if cols is None:
                        g_px += jm.T @ rm; h_px += jm.T @ jm
                    else:
                        g_px[idx_m] += jm.T @ rm; h_px[np.ix_(idx_m, idx_m)] += jm.T @ jm
        du_p = u_np - u_mean
        loss_tot, chi_px = loss_px + loss_c + 0.5 * float(np.sum(u_prec * du_p**2)), raw_chi / max(n_px, 1.0)
        return (loss_tot, g_px + g_c + u_prec * du_p, h_px + h_c + np.diag(u_prec), chi_px, int(round(n_px)), h_px, h_c, chi2_c) if with_fisher else (loss_tot, chi_px, int(round(n_px)), preds)

    # TITAN_FAST=stagecache entries of this evaluator (not in ``host``, which evaluators of one dataset share: the lit
    # stage reads the evaluator's aperture quadrature)
    stage_cache = []

    def _statics_fp():
        """The host state the stage calls' static arguments come from (step budgets, lit slot counts, ragged
        profiles): two evaluations at the same u with the same fingerprint make the same stage calls."""
        out = []
        for k, v in host.items():
            if isinstance(v, (bool, int, np.integer)):
                out.append((repr(k), int(v)))
            elif isinstance(v, dict) and "profiles" in v:
                out.append((repr(k), repr(v["profiles"])))
        return tuple(sorted(out))

    def eval_pixel_host(u_np: np.ndarray, blur_px: float = 0.0, *, with_fisher: bool = False, free=None, chunked: bool = True):
        u_col_j, r_ap_m = _u_dev(u_np)
        cols, ap_t = _cols(free) if with_fisher else (None, True)
        pkw, idx_px, idx_m = ({"ap_tangent": ap_t} if cols is not None else {}), _embed(cols, ap_t), _embed(cols, True)
        checks, lits = [], []
        _defer_budgets()
        # TITAN_FAST=stagecache: the upper and lower outputs of a recent Fisher evaluation at this u and state
        sc_key, hit = None, None
        if with_fisher and "stagecache" in FAST and "pair" in FAST:
            sc_key = (np.asarray(u_np, np.float64).tobytes(), cols, ap_t, chunked, _statics_fp())
            hit = next((e for k, e in stage_cache if k == sc_key), None)
        if hit is not None:
            vals, jacs, ins, checks, lits = hit[0], hit[1], hit[2], list(hit[3]), list(hit[4])
            STAGECACHE_HITS[0] += 1
        else:
            if with_fisher and chunked and RAGGED and "dry" in FAST:
                _dry_probes(u_np, u_col_j, cols)
            vals, jacs = _upper(u_col_j, 3, with_fisher, u_np, cols, chunked, checks)
            ins = _bucket_inputs_all(u_np, u_col_j, vals, jacs, 3, with_fisher, cols, r_ap_m, chunked, checks, lits) if "pair" in FAST else None
        pending = []
        px_args = []
        for bi, bkt in enumerate(packed["buckets"]):
            sp = bkt["specimen"]
            m_ap, jm_a, c_sp, jc_s, m_sp, jm_s, c_b, jc_b = ins[bi] if ins is not None else _bucket_inputs(u_np, u_col_j, bi, bkt, vals, jacs, 3, with_fisher, cols, r_ap_m, chunked, checks, lits)
            u_q, s_q, w_q, du_q = quad[sp]
            a = (u_q, s_q, w_q, du_q, r_ap_m, dr_ap_du, exps_3, exps_3, fidx_3, m_ap, jm_a, c_sp, jc_s, m_sp, jm_s, c_b, jc_b, bkt["offset_px"], bkt["obs_crops"], bkt["dose"], bkt["fano"], bkt["fano_raw"], bkt["pixel_m"], bkt["shot_mask"], _blur_matrix_cached(bkt["crop_px"], float(blur_px)))
            st = dict(specimen=sp, crop_px=bkt["crop_px"], stencil=stencil, with_fisher=with_fisher, linearize=_lin() and with_fisher, unroll=_unroll(), chains=_chains(), **_px_kw(with_fisher), **pkw)
            px = _bucket_pixel_jit(*a, **st) if ins is None else None
            m_out = _bucket_moments_jit(fidx_3, r_ap_m, dr_ap_du, m_ap, jm_a, m_sp, jm_s, c_b, jc_b, bkt["cx_m"], bkt["cy_m"], bkt["rms_m"], bkt["pixel_m"], bkt["shot_mask"], specimen=sp, with_jac=with_fisher) if include_moments else None
            if px is not None:
                pending.append((px[0], None if with_fisher else px[1], m_out))
            else:
                px_args.append((a, tuple(st.items()), m_out))
        if px_args:  # TITAN_FAST=pair: every bucket's pixel stage in one call
            px = _pixel_multi_jit([x[0] for x in px_args], statics=tuple(x[1] for x in px_args)) if len(px_args) > 1 else (_bucket_pixel_jit(*px_args[0][0], **dict(px_args[0][1])),)
            pending = [(carry, None if with_fisher else p_im, x[2]) for (carry, p_im), x in zip(px, px_args)]
        if _settle_budgets():
            return eval_pixel_host(u_np, blur_px, with_fisher=with_fisher, free=free, chunked=chunked)
        pending, lw0, jlw0, flags, counts = _device_get((pending, vals[0] if has_curr else None, jacs[0] if (has_curr and with_fisher) else None, [f for _, f in checks], [c for _, c, _ in lits]))
        over = [(key, int(c), n) for (key, _, n), c in zip(lits, counts) if int(c) > host[key]]
        for key, c, n in over:  # more lit pairs than slots: raise the static count and redo the evaluation
            host[key] = min(n, 16 * math.ceil(c / 16))
        _ragged_settle(checks, flags, cols)
        if not all(bool(f) for f in flags):
            for (sec, _), f in zip(checks, flags):
                FALLBACKS[sec] += int(not bool(f))
            return eval_pixel_host(u_np, blur_px, with_fisher=with_fisher, free=free, chunked=False)
        if over:
            return eval_pixel_host(u_np, blur_px, with_fisher=with_fisher, free=free, chunked=chunked)
        if sc_key is not None and hit is None:  # a successful evaluation: kept (the two most recent)
            old = [e for e in stage_cache if e[0] != sc_key]
            stage_cache[:] = [(sc_key, (vals, jacs, ins, tuple(checks), tuple(lits)))] + old[:1]
        return _pixel_finish(u_np, pending, lw0, jlw0, with_fisher, cols, idx_px, idx_m)

    eval_pixel_host.values_many = pixel_values_many
    if "host" in FAST:
        return eval_pixel_host, moment_res_jac_host
    return eval_pixel, moment_res_jac


def _run_lm_phase(u_init, eval_px, u_low, u_high, *, free_mask=None, blurs_px=(0.0,), steps_per_blur=10, init_lam=2.0, max_step=1.1, tol=1.5e-4, full_final=False, want_ev=True):
    """``full_final``: the returned ``ev`` carries the full Fisher (the steps need only its free block).

    TITAN_FAST=trialfisher: a trial point's loss comes from the Fisher evaluation there, which becomes the new
    ``ev`` when the point is accepted; the plain loop evaluated the values there, then, once accepted, the Fisher
    at that point (the same call). Most trials are accepted, so this saves the value evaluation of each; a
    rejected trial costs a Fisher instead of a value evaluation. trialfisher1: only an iteration's first trial
    (retries after a rejection, with a larger damping, by value). Same iterates and Fishers; the acceptance test
    then compares two Fisher-path losses (the value path's differs at the 1e-12 rounding level).

    TITAN_FAST=lastvalue: an iteration that is the last of its blur level whatever happens (the last allowed one, or
    a step below ``tol``) evaluates its trial point by value only, and an accepted point gets no Fisher refresh, when
    nothing would use that Fisher: another blur level follows (it starts with its own Fisher), or it is the last
    level and the caller takes no ``ev`` (``want_ev=False``; the returned ``ev`` is then the previous Fisher) or
    ``full_final`` replaces it. Same iterates."""
    u, ev = u_init.copy(), None
    fkw = {"free": free_mask} if free_mask is not None else {}  # evaluators without ``free`` still work
    refull = full_final and free_mask is not None and "free" in FAST
    for b_idx, blur in enumerate(blurs_px):
        keep_last = b_idx == len(blurs_px) - 1 and want_ev and not refull  # this level's final Fisher is returned
        lam, ev = init_lam, eval_px(u, blur, with_fisher=True, **fkw)
        for it in range(steps_per_blur):
            acc, du_n, ev_acc, final = False, 0.0, None, False
            for trial in range(6):
                du = _projected_lm_step(ev[2], ev[1], u, u_low, u_high, lam, max_step=max_step, free_mask=free_mask)
                du_n = float(np.linalg.norm(du))
                if du_n < 1e-6:
                    break
                u_try = np.clip(u + du, u_low, u_high)
                final = "lastvalue" in FAST and not keep_last and (it == steps_per_blur - 1 or du_n < tol)
                spec = not final and ("trialfisher" in FAST or ("trialfisher1" in FAST and trial == 0))
                ev_try = eval_px(u_try, blur, with_fisher=True, **fkw) if spec else None
                if (ev_try[0] if spec else eval_px(u_try, blur, with_fisher=False)[0]) < ev[0] - 1e-6:
                    u, lam, acc, ev_acc = u_try, max(lam * 0.35, 1e-3), True, ev_try; break
                lam = min(lam * 6.0, 1e8)
            if not acc or final:  # final: the level ends here and nothing uses a Fisher at u (lastvalue)
                break
            # Always refresh Fisher at accepted u BEFORE tol check (trialfisher: already evaluated there)
            ev = ev_acc if ev_acc is not None else eval_px(u, blur, with_fisher=True, **fkw)
            if du_n < tol:
                break
    if refull:
        ev = eval_px(u, blurs_px[-1], with_fisher=True)
    return u, ev


def _peel_layer(label, obs_sub, u_base, free_mask, overrides, *, level, u_low, u_high, n_sobol=16, n_keep=2, lock_steps=8, ap_f=95, ap_f_blk=75, verbose=True, full_final=False):
    """Causal peeling (alpha_ap=1.0 locked): moment warmstart + blind blur=4.0 pixel ranking -> coarse -> sharp."""
    t0, keys = time.perf_counter(), TG.level_keys(level)
    packed, f_idx = pack_dataset(obs_sub), np.flatnonzero(free_mask)
    eval_c, mom_fn = _make_evaluators(packed, level=level, ap_spec=55, s_spec=2, ap_blank=35, s_blank=1, stencil=3, include_moments=True)

    ov_cands = [u_base.copy()] + [np.array([ov.get(keys[i], u_base[i]) if (i < len(keys) and free_mask[i]) else u_base[i] for i in range(len(u_base))]) for ov in overrides]
    sobol_cands = []
    for row in qmc.Sobol(len(f_idx), scramble=True, seed=20261216 + len(f_idx)).random_base2(math.ceil(math.log2(max(n_sobol, 4))))[:n_sobol]:
        v = u_base.copy()
        for j, pi in enumerate(f_idx):
            v[pi] = (0.35 + 2.0 * row[j]) if (pi < len(keys) and keys[pi][1] == "hysteresis") else ((row[j] * 2.0 - 1.0) * 1.25)
        sobol_cands.append(v)
    all_cands = np.clip(np.stack(ov_cands + sobol_cands), u_low[None, :], u_high[None, :])

    mom_polished = []
    # TITAN_FAST=momscreen: the candidates' moment values in one batched call (host path; see moment_values_many)
    vm = getattr(mom_fn, "values_many", None) if "momscreen" in FAST else None
    for idx in np.argsort([0.5 * float(np.sum(r**2)) for r in (vm(all_cands) if vm is not None else map(mom_fn, all_cands))])[:2]:
        u_m = all_cands[int(idx)].copy()
        r_c, j_c = mom_fn(u_m, with_jac=True, free=free_mask)
        cost_c, lam = 0.5 * float(np.sum(r_c**2)), 5.0
        for _ in range(12):
            acc, du, rj_acc = False, np.zeros_like(u_m), None
            for trial in range(6):
                du = _projected_lm_step(j_c.T @ j_c, j_c.T @ r_c, u_m, u_low, u_high, lam, max_step=1.4, free_mask=free_mask)
                if float(np.linalg.norm(du)) < 1e-7:
                    break
                u_t = np.clip(u_m + du, u_low, u_high)
                # TITAN_FAST=momtrial1: an iteration's first trial with its moment Jacobian (see _run_lm_phase's
                # trialfisher1), unless the step is below the stopping size (an accepted step then ends the loop)
                spec = "momtrial1" in FAST and trial == 0 and float(np.linalg.norm(du)) >= 1e-4
                rj_t = mom_fn(u_t, with_jac=True, free=free_mask) if spec else None
                c_t = 0.5 * float(np.sum((rj_t[0] if rj_t is not None else mom_fn(u_t)) ** 2))
                if c_t < cost_c:
                    u_m, cost_c, lam, acc, rj_acc = u_t, c_t, max(lam * 0.3, 1e-4), True, rj_t; break
                lam = min(lam * 8.0, 1e8)
            if not acc or float(np.linalg.norm(du)) < 1e-4:
                break
            r_c, j_c = rj_acc if rj_acc is not None else mom_fn(u_m, with_jac=True, free=free_mask)
        mom_polished.append(u_m)

    rank_pts = np.clip(np.stack(ov_cands + mom_polished), u_low[None, :], u_high[None, :])
    pm = getattr(eval_c, "values_many", None) if "pxscreen" in FAST else None  # TITAN_FAST=pxscreen: one batched call
    px_ranked = sorted(zip([ev[0] for ev in pm(rank_pts, 4.0)] if pm is not None else [eval_c(c, 4.0)[0] for c in rank_pts], rank_pts), key=lambda p: p[0])
    starts = [px_ranked[0][1]]
    for _, u_c in px_ranked[1:]:
        if len(starts) < n_keep and all(np.linalg.norm((u_c - p)[free_mask]) > 0.35 for p in starts):
            starts.append(u_c)

    best_u, best_l = u_base.copy(), math.inf
    for u_s in starts:
        u_b, _ = _run_lm_phase(u_s, eval_c, u_low, u_high, free_mask=free_mask, blurs_px=(4.0, 1.8, 0.6), steps_per_blur=7, init_lam=8.0, max_step=1.4, tol=3e-4, want_ev=False)
        ls = eval_c(u_b, 0.0)[0]
        if ls < best_l:
            best_l, best_u = ls, u_b.copy()

    eval_f, _ = _make_evaluators(packed, level=level, ap_spec=ap_f, s_spec=2, ap_blank=ap_f_blk, s_blank=2, stencil=4)
    best_u, ev = _run_lm_phase(best_u, eval_f, u_low, u_high, free_mask=free_mask, blurs_px=(0.0,), steps_per_blur=lock_steps, init_lam=1.0, max_step=1.1)
    restarts = 0
    if ev[3] > 3.5:  # Blind layer-level basin escape (reset around u_base, not the trapped best_u!)
        restarts = 1
        u_alt = u_base.copy()
        u_alt[f_idx] = np.clip(u_base[f_idx] + np.random.default_rng(20261218 + len(f_idx)).normal(scale=0.9, size=len(f_idx)), u_low[f_idx], u_high[f_idx])
        u_alt, _ = _run_lm_phase(u_alt, eval_c, u_low, u_high, free_mask=free_mask, blurs_px=(5.5, 2.2, 0.8), steps_per_blur=6, init_lam=6.0, max_step=1.4, want_ev=False)
        u_alt, ev_alt = _run_lm_phase(u_alt, eval_f, u_low, u_high, free_mask=free_mask, blurs_px=(0.0,), steps_per_blur=lock_steps, init_lam=1.0, max_step=1.1)
        if ev_alt[0] < ev[0]:
            best_u, ev = u_alt, ev_alt
    if full_final and "free" in FAST:  # the caller uses the full Fisher at best_u (same evaluator and blur)
        ev = eval_f(best_u, 0.0, with_fisher=True)
    if verbose:
        print(f"[{level} {label}] {int(free_mask.sum())}p / {len(obs_sub)} shots -> chi2/px={ev[3]:.4f} ({time.perf_counter()-t0:.1f}s)", flush=True)
    return best_u, ev, restarts


# =============================================================================
# 4. Posterior Covariance, Bayes-Optimal Calibration, Official Submission & CLI
# =============================================================================


def bayes_uncertainty_multiplier(r_prior: np.ndarray) -> np.ndarray:
    """Exact Bayes-optimal multiplier ``k*(r)`` maximizing ``E[1/(1 + IS/(4*sp))]`` for Gaussian posteriors."""
    return np.interp(np.asarray(r_prior, float), [0.0, 0.01, 0.02, 0.05, 0.10, 0.30, 0.50, 1.0], [0.97998, 0.9655, 0.9524, 0.9193, 0.8766, 0.7712, 0.7080, 0.6100])


def _common_support_holdout(ho_obs: Sequence[ShotObservation], u_fit: np.ndarray, *, level: str, ap_spec: int = 95, ap_blank: int = 75) -> dict:
    """Evaluate nominal vs fitted holdout chi2/px on a fixed union pixel support (explicit empty-support status)."""
    packed = pack_dataset(ho_obs)
    eval_ho, _ = _make_evaluators(packed, level=level, ap_spec=ap_spec, s_spec=2, ap_blank=ap_blank, s_blank=2, stencil=4)
    p_nom, p_fit = eval_ho(np.zeros_like(u_fit), 0.0)[3], eval_ho(u_fit, 0.0)[3]
    c_nom, c_fit, n_px, n_empty = 0.0, 0.0, 0, 0
    for bkt, pn_b, pf_b in zip(packed["buckets"], p_nom, p_fit):
        obs_b, fr_b = np.asarray(bkt["obs_crops"])[: bkt["count"]], np.asarray(bkt["fano_raw"])[: bkt["count"]]
        for i in range(bkt["count"]):
            m = (pn_b[i] > 0.02 * max(float(pn_b[i].max()), 1.0)) | (pf_b[i] > 0.02 * max(float(pf_b[i].max()), 1.0))
            if np.any(m):
                c_nom += float(np.sum((obs_b[i, m] - pn_b[i, m]) ** 2 / (fr_b[i] * np.maximum(pn_b[i, m], 1.0))))
                c_fit += float(np.sum((obs_b[i, m] - pf_b[i, m]) ** 2 / (fr_b[i] * np.maximum(pf_b[i, m], 1.0))))
                n_px += int(m.sum())
            else:
                n_empty += 1
    status = "empty" if n_px == 0 else ("partial" if n_empty > 0 else "complete")
    return {
        "nominal_chi2_px": (c_nom / n_px) if n_px > 0 else None,
        "fit_chi2_px": (c_fit / n_px) if n_px > 0 else None,
        "compared_pixels": n_px, "frames_without_support": n_empty, "support_status": status,
    }


def _posterior_from_ev(ev, peel1_ev, u_prec, n_p: int, coherent_patch_px: float, use_lock: bool, fit_alpha: bool):
    _, _, _, chi_px, n_px, h_px, h_curr, chi2_curr = ev
    disp_px = 1.0 + coherent_patch_px * max(0.0, chi_px - 1.0)
    post_prec = 0.5 * (h_px + h_px.T) / disp_px + 0.5 * (h_curr + h_curr.T) / max(1.0, chi2_curr) + np.diag(u_prec)
    if use_lock:
        d1 = 1.0 + coherent_patch_px * max(0.0, peel1_ev[3] - 1.0)
        h1_px = 0.5 * (peel1_ev[5] + peel1_ev[5].T); h1_px[-1, :] = 0.0; h1_px[:, -1] = 0.0
        post_prec += h1_px / d1 + 0.5 * (peel1_ev[6] + peel1_ev[6].T) / max(1.0, peel1_ev[7])
        chi_px, n_px = (chi_px * n_px + peel1_ev[3] * peel1_ev[4]) / max(n_px + peel1_ev[4], 1), n_px + peel1_ev[4]
    prec_use = post_prec if fit_alpha else post_prec[:n_p, :n_p]
    eigs_u, vecs_u = np.linalg.eigh(0.5 * (prec_use + prec_use.T))
    cov_prior = ((vecs_u * (1.0 / np.maximum(eigs_u, 1e-8))[None, :]) @ vecs_u.T)[:n_p, :n_p]
    eigs_col, vecs_col = np.linalg.eigh(0.5 * (np.linalg.inv(cov_prior) + np.linalg.inv(cov_prior).T))
    return cov_prior, eigs_col, vecs_col, float(chi_px), int(n_px), float(chi2_curr)


def _valid_restart(ev):
    """No predicted pixels is an absent comparison, even if raw chi is zero."""
    return all(math.isfinite(ev[i]) for i in (0, 3, 4)) and ev[3] >= 0 and ev[4] > 0


def _prefer_restart(candidate, incumbent):
    """Use the fine objective on the same full crops, current and prior for all starts."""
    return _valid_restart(candidate) and (not _valid_restart(incumbent) or candidate[0] < incumbent[0])


def solve_column(
    fit_observations: Sequence[ShotObservation], *, level: str = "L3", holdout_observations: Sequence[ShotObservation] | None = None,
    ap_fine_spec: int = 95, ap_fine_blank: int = 75, coherent_patch_px: float = 40.0,
    discrepancy_floor: float = 0.020, z_mm_floor: float = 0.040, basin_chi2_trigger: float = 2.5,
    basin_min_eig_trigger: float = 6.0, causal_lock_l1: bool = True, use_alpha_ap: bool | None = None, verbose: bool = True,
) -> dict:
    """Unified v5 Causal Peeling + blind basin-escape column inversion (alpha_ap locked=1.0 until fine polish)."""
    t_start, keys = time.perf_counter(), TG.level_keys(level)
    n_p = len(keys)
    fit_alpha = (True if causal_lock_l1 else (level in ("L1", "L2"))) if use_alpha_ap is None else bool(use_alpha_ap)
    u_low, u_high, u_mean, u_prec = parameter_prior(level)
    u_cur = u_mean.copy()

    # All peeling layers keep alpha_ap=1.0 locked (last bit False) to prevent pupil-scale runaway!
    m_l1 = np.array([el in {"c1_lens", "c2_lens", "c2_aperture", "gun_deflector"} for el, _ in keys] + [False])
    m_proj = np.array([el in {"diffraction_lens", "intermediate_lens", "projector_lens_1", "projector_lens_2", "image_deflector_upper", "image_deflector_lower"} for el, _ in keys] + [False])
    m_c3 = np.array([el == "c3_lens" for el, _ in keys] + [False])
    m_l3 = np.array([el in {"mini_condenser", "objective_lens", "beam_deflector_upper", "beam_deflector_lower"} for el, _ in keys] + [False])

    obs_l1, obs_proj, obs_c3, obs_l3, obs_post = [], [], [], [], []
    for ob in fit_observations:
        exc9, defl5, _ = TG.full_setting_arrays(ob.setting)
        post_zero = bool(np.all(exc9[2:] <= 1e-9) and np.all(np.abs(defl5[1:]) <= 1e-9))
        mc_obj = bool(exc9[3] > 1e-9 or exc9[4] > 1e-9 or np.any(np.abs(defl5[1:3]) > 1e-9))
        c3_on, gd_on = bool(exc9[2] > 1e-9), bool(np.any(np.abs(defl5[0]) > 1e-9))
        if post_zero:
            obs_l1.append(ob)
        else:
            obs_post.append(ob)
            if not mc_obj and not gd_on:
                (obs_c3 if c3_on else obs_proj).append(ob)
        if mc_obj:
            obs_l3.append(ob)

    peel1_ev, layer_restarts = None, 0
    if level == "L1":
        u_cur, _, r0 = _peel_layer("L1-All", fit_observations, u_cur, np.array([True] * n_p + [False]), [], level=level, u_low=u_low, u_high=u_high, lock_steps=12, ap_f=ap_fine_spec, ap_f_blk=ap_fine_blank, verbose=verbose)
        layer_restarts += r0
    else:
        if level == "L3" and len(obs_l1) >= 6:
            ov1 = [{("c1_lens", "z_mm"): a, ("c2_lens", "z_mm"): b} for a in (-1.5, 1.5) for b in (-1.5, 1.5)]
            u_cur, peel1_ev, r1 = _peel_layer("Peel-1 UpperGun", obs_l1, u_cur, m_l1, ov1, level=level, u_low=u_low, u_high=u_high, lock_steps=16, ap_f=ap_fine_spec, ap_f_blk=ap_fine_blank, verbose=verbose, full_final=True)
            layer_restarts += r1
        if len(obs_proj) >= 10:
            u_cur, _, r2a = _peel_layer("Peel-2a PureProj", obs_proj, u_cur, m_proj, [], level=level, u_low=u_low, u_high=u_high, lock_steps=12, ap_f=ap_fine_spec, ap_f_blk=ap_fine_blank, verbose=verbose)
            layer_restarts += r2a
            if len(obs_c3) >= 4:
                ov_c3 = [{("c3_lens", "z_mm"): cz, ("c3_lens", "gain"): cg} for cz in (-2.0, -1.0, 0.0, 1.0, 2.0) for cg in (-1.2, 0.0, 1.2) if (cz or cg)]
                u_cur, _, r2b = _peel_layer("Peel-2b C3Only", obs_c3, u_cur, m_c3, ov_c3, level=level, u_low=u_low, u_high=u_high, lock_steps=10, ap_f=ap_fine_spec, ap_f_blk=ap_fine_blank, verbose=verbose)
                layer_restarts += r2b
        elif len(obs_c3) >= 10:
            ov2 = [{("c3_lens", "z_mm"): a, ("diffraction_lens", "z_mm"): b} for a in (-1.5, 1.5) for b in (-1.5, 1.5)]
            u_cur, _, r2 = _peel_layer("Peel-2 C3+Proj", obs_c3, u_cur, m_proj | m_c3, ov2, level=level, u_low=u_low, u_high=u_high, ap_f=ap_fine_spec, ap_f_blk=ap_fine_blank, verbose=verbose)
            layer_restarts += r2
        if len(obs_l3) >= 8:
            ov3 = [{("objective_lens", "z_mm"): oz, ("objective_lens", "gain"): og} for oz in (-2.4, -1.2, 0.0, 1.2, 2.4) for og in (-1.2, 0.0, 1.2) if (oz or og)] + [{("mini_condenser", "gain"): mg, ("mini_condenser", "z_mm"): mz} for mg in (-1.5, 1.5) for mz in (-1.5, 1.5)]
            u_cur, _, r3 = _peel_layer("Peel-3 MC+Obj", obs_l3, u_cur, m_l3, ov3, level=level, u_low=u_low, u_high=u_high, ap_f=ap_fine_spec, ap_f_blk=ap_fine_blank, verbose=verbose)
            layer_restarts += r3

    use_lock = causal_lock_l1 and peel1_ev is not None and len(obs_post) >= 10
    packed_j = pack_dataset(obs_post if use_lock else fit_observations)
    base_free = [not m_l1[i] if use_lock else True for i in range(n_p)]
    free_j_coarse, free_j_fine = np.array(base_free + [False]), np.array(base_free + [fit_alpha])
    eval_jc, _ = _make_evaluators(packed_j, level=level, ap_spec=55, s_spec=2, ap_blank=35, s_blank=1, stencil=3, include_moments=True)
    eval_jf, _ = _make_evaluators(packed_j, level=level, ap_spec=ap_fine_spec, s_spec=2, ap_blank=ap_fine_blank, s_blank=2, stencil=4)
    u_cur, _ = _run_lm_phase(u_cur, eval_jc, u_low, u_high, free_mask=free_j_coarse, blurs_px=(0.6,), steps_per_blur=4, init_lam=2.0, max_step=0.8, want_ev=False)
    u_cur, ev = _run_lm_phase(u_cur, eval_jf, u_low, u_high, free_mask=free_j_fine, blurs_px=(0.0,), steps_per_blur=20, init_lam=0.5, max_step=1.0, full_final=True)
    cov_prior, eigs_col, vecs_col, chi_px, n_px, chi2_curr = _posterior_from_ev(ev, peel1_ev, u_prec, n_p, coherent_patch_px, use_lock, fit_alpha)

    # Pre-registered blind 3-start basin escape: (1) reset m_l3, (2) reset m_c3|m_l3, (3) jitter u_cur
    joint_restarts, selected_start = 0, 0
    pre_joint = {"chi2_px": float(ev[3]) if _valid_restart(ev) else None, "pixels": int(ev[4]), "min_eig": float(eigs_col[0])}
    if (not _valid_restart(ev) or ev[3] > basin_chi2_trigger
            or (level in ("L2", "L3") and float(eigs_col[0]) < basin_min_eig_trigger)):
        rng = np.random.default_rng(20261217 + n_p)
        focus_el = {"objective_lens", "mini_condenser", "c3_lens"} if level in ("L2", "L3") else {"diffraction_lens", "intermediate_lens", "projector_lens_1", "projector_lens_2"}
        scale = np.array([0.85 if el in focus_el else 0.35 for el, _ in keys] + [0.0])
        reset_m1 = m_l3 if level in ("L2", "L3") else free_j_coarse
        reset_m2 = (m_c3 | m_l3) if level in ("L2", "L3") else free_j_coarse
        u_rst1, u_rst2 = u_cur.copy(), u_cur.copy()
        u_rst1[reset_m1] = u_mean[reset_m1]
        u_rst2[reset_m2] = u_mean[reset_m2]
        escape_plan = [(u_rst1, (5.5, 2.2, 0.8)), (u_rst2, (5.5, 2.2, 0.8)), (np.clip(u_cur + rng.normal(scale=scale), u_low, u_high), (3.5, 1.2))]
        for u_alt, esc_blurs in escape_plan:
            joint_restarts += 1
            u_alt[~free_j_coarse] = u_cur[~free_j_coarse]
            u_alt[n_p] = 0.0  # Lock alpha_ap=1.0 during coarse escape pull-in
            u_alt, _ = _run_lm_phase(u_alt, eval_jc, u_low, u_high, free_mask=free_j_coarse, blurs_px=esc_blurs, steps_per_blur=6, init_lam=6.0, max_step=1.2, want_ev=False)
            u_alt, ev_alt = _run_lm_phase(u_alt, eval_jf, u_low, u_high, free_mask=free_j_fine, blurs_px=(0.0,), steps_per_blur=18, init_lam=1.0, max_step=1.0, full_final=True)
            if _prefer_restart(ev_alt, ev):
                u_cur, ev, selected_start = u_alt, ev_alt, joint_restarts
        if not _valid_restart(ev):
            raise ValueError("No valid joint fit with supported pixels")
        cov_prior, eigs_col, vecs_col, chi_px, n_px, chi2_curr = _posterior_from_ev(ev, peel1_ev, u_prec, n_p, coherent_patch_px, use_lock, fit_alpha)

    floors = np.array([z_mm_floor if fld == "z_mm" else discrepancy_floor for _, fld in keys], float)
    r_post = np.sqrt(np.maximum(np.diag(cov_prior), 0.0) + floors**2)
    std_prior = np.minimum(1.0, bayes_uncertainty_multiplier(r_post) * r_post)
    mean_phys, sigma_phys = TG.nominal_and_prior(level)
    ho_metrics = _common_support_holdout(holdout_observations, u_cur, level=level, ap_spec=ap_fine_spec, ap_blank=ap_fine_blank) if holdout_observations else None
    w_idx = int(np.argmax(np.abs(vecs_col[:, 0])))
    return {
        "level": level, "keys": keys, "u_est": u_cur[:n_p], "u_std": std_prior, "cov_prior": cov_prior,
        "alpha_ap": float(1.0 + ALPHA_AP_PRIOR_SIGMA * u_cur[n_p]),
        "est_phys": mean_phys + sigma_phys * u_cur[:n_p], "std_phys": sigma_phys * std_prior,
        "fit_chi2_px": chi_px, "fit_current_chi2": chi2_curr, "fit_pixels": n_px,
        "min_eig": float(eigs_col[0]), "weakest_param": f"{keys[w_idx][0]}.{keys[w_idx][1]}",
        "pre_joint_restart": pre_joint, "selected_joint_start": selected_start,
        "layer_restarts": layer_restarts, "joint_restarts": joint_restarts, "basin_restarts": layer_restarts + joint_restarts,
        "holdout": ho_metrics, "elapsed_s": time.perf_counter() - t_start,
    }


def format_submission(fit_result: dict, *, team: str = "temgym-column-fit", seed: int = 0, acquisitions: int = 0) -> dict:
    """Format fit output into the official ``tem_twin3.column_oracle.score`` JSON schema."""
    estimates, ident = {}, {}
    for (elem, fld), val, sd, ratio in zip(fit_result["keys"], fit_result["est_phys"], fit_result["std_phys"], fit_result["u_std"]):
        estimates.setdefault(elem, {})[fld] = [float(val), float(sd)]
        ident[f"{elem}.{fld}"] = "well" if ratio < 0.1 else ("coarse" if ratio < 0.5 else "not")
    return {"team": team, "level": fit_result["level"], "seed": int(seed), "acquisitions": int(acquisitions), "estimates": estimates, "identifiability": ident}


class _PublicOracleProxy:
    """Strict public-only proxy around ColumnOracle (exposes ONLY the 4 official public methods)."""

    def __init__(self, oracle): self._o = oracle
    def set_lens(self, name: str, val: float): return self._o.set_lens(name, val)
    def set_deflector(self, name: str, x: float, y: float): return self._o.set_deflector(name, x, y)
    def set_specimen(self, inserted: bool): return self._o.set_specimen(inserted)
    def acquire(self, exposure_s: float, binning: int, seed: int | None = None): return self._o.acquire(exposure_s, binning, seed=seed)


def _acquire_oracle_dataset(level: str, seed: int, fit_specs: list[dict], ho_specs: list[dict]) -> dict:
    talos = Path(__file__).resolve().parents[2] / "external" / "EDMORE" / "vendor" / "talos-twin"
    if talos.exists() and str(talos) not in sys.path:
        sys.path.insert(0, str(talos))
    from tem_twin3.column_oracle.oracle import ColumnOracle
    client = _PublicOracleProxy(ColumnOracle(level=level, seed=int(seed)))
    return {
        "fit": [acquire_via_public_client(client, sp, shot_seed=1000 * seed + i, split="fit") for i, sp in enumerate(fit_specs)],
        "holdout": [acquire_via_public_client(client, sp, shot_seed=900000 + 1000 * seed + i, split="holdout") for i, sp in enumerate(ho_specs)],
    }


def build_arg_parser() -> argparse.ArgumentParser:
    """Strict CLI parser (no prefix abbreviations; explicit ``--acquire`` required for cache misses)."""
    p = argparse.ArgumentParser(description="Compressed TemGymCore+JAX Causal Peeling column solver (v6)", allow_abbrev=False)
    p.add_argument("--level", choices=("L1", "L2", "L3"), default="L3")
    p.add_argument("--seeds", type=int, nargs="+", default=[7, 19, 31])
    p.add_argument("--acquire", action="store_true", help="Explicitly allow new public-client acquisitions on cache miss.")
    p.add_argument("--dry-run", action="store_true", help="Print schedule summary and SHA-12 without acquiring or fitting.")
    p.add_argument("--cache-dir", type=Path, default=Path("runs/.obs_cache_column_fit_v6"))
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--forecast-dir", type=Path, default=None, help="New private per-level directory for forecasts and a digest manifest.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """Self-contained truth-free CLI entry point for schedule inspection or public-client fitting."""
    args = build_arg_parser().parse_args(argv)
    fit_specs, ho_specs = build_schedule(args.level), build_holdout_schedule(args.level)
    fit_sha, ho_sha = schedule_sha12(fit_specs), schedule_sha12(ho_specs)
    summary = {"level": args.level, "n_fit_shots": len(fit_specs), "n_holdout_shots": len(ho_specs), "fit_sha12": fit_sha, "holdout_sha12": ho_sha, "seeds": list(args.seeds), "dry_run": bool(args.dry_run)}
    if args.dry_run:
        print(json.dumps(summary, indent=2))
        return 0
    record = None
    if args.forecast_dir is not None:
        from .forecast_record import ForecastRecord
        record = ForecastRecord(args.forecast_dir, summary, TG.level_keys(args.level), Path(__file__))
    out_rows = []
    for sd in args.seeds:
        meta = {"level": args.level, "seed": int(sd), "fit_sha12": fit_sha, "holdout_sha12": ho_sha}
        cache_p = args.cache_dir / f"{args.level.lower()}_seed{sd}_{fit_sha}_{ho_sha}.pkl"
        data = load_or_acquire_cache(cache_p, meta, acquire_fn=lambda s=sd: _acquire_oracle_dataset(args.level, s, fit_specs, ho_specs), allow_acquire=args.acquire)
        res = solve_column(data["fit"], level=args.level, holdout_observations=data.get("holdout"))
        fit_att, ho_att = sum(ob.attempts for ob in data["fit"]), sum(ob.attempts for ob in data.get("holdout", []))
        sub = format_submission(res, seed=sd, acquisitions=fit_att + ho_att)
        if record is not None:
            record.save(sub, fit_att, ho_att)
        out_rows.append({"seed": sd, "fit_attempts": fit_att, "total_exposures": fit_att + ho_att, "fit_chi2_px": res["fit_chi2_px"], "min_eig": res["min_eig"], "alpha_ap": res["alpha_ap"], "layer_restarts": res["layer_restarts"], "joint_restarts": res["joint_restarts"], "pre_joint_restart": res["pre_joint_restart"], "selected_joint_start": res["selected_joint_start"], "holdout": res["holdout"], "elapsed_s": res["elapsed_s"], "submission_team": sub["team"]})
    if record is not None:
        summary["forecast_manifest_sha256"] = record.finish()
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / f"{args.level.lower()}_summary.json").write_text(json.dumps({"summary": summary, "runs": out_rows}, indent=2))
    print(json.dumps({"summary": summary, "runs": out_rows}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
