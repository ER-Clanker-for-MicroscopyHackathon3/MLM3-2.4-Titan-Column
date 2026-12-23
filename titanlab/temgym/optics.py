"""Titan 300 (3217) challenge column parameterization built on ``temgym_core.axial_map``.

All instrument-agnostic ``jax.experimental.jet`` Dormand-Prince RK5 axial transfer maps,
limiting-aperture pupil solvers, arbitrary tilted-bundle expansions, and local-stencil detector
splatting live upstream in :mod:`temgym_core.axial_map` (``TemGym/TemGymCore@titan_fast_forward``).

This module contains **only** the public Titan 300 (3217) challenge geometry, ``L1`` (18), ``L2``
(33), and ``L3`` (52) prior parameterizations, signed lens hysteresis, and thin Titan section
wrappers around :mod:`temgym_core.axial_map`.
"""
from __future__ import annotations

from functools import lru_cache, partial
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_enable_triton_gemm=false --xla_gpu_autotune_level=0")

import jax
import jax.numpy as jnp
import numpy as np
from temgym_core.axial_map import (
    aperture_pupil_and_specimen_map,
    deflector_fields_T,
    em_multi_ray_map,
    em_step_budget,
    eta_per_tesla_metre,
    fast_gaussian_splat,
    first_degree_indices,
    jet_basis,
    safe_inv_2x2,
    tilted_bundle_ray_maps,
)
from temgym_core.axial_map import section_ray_map as _temgym_section_ray_map
from temgym_core.constants import (
    ELECTRON_MASS,
    ELEMENTARY_CHARGE,
    SPEED_OF_LIGHT,
    energy2wavelength,
)
from temgym_core.ray_map import RayMap

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_compilation_cache_dir", os.environ.get("JAX_COMPILATION_CACHE_DIR", "/tmp/jax_titan_column_cache"))
jax.config.update("jax_persistent_cache_min_compile_time_secs", 2.0)

ELECTRON_CHARGE_C = ELEMENTARY_CHARGE
ELECTRON_MASS_KG = ELECTRON_MASS
LIGHT_SPEED_M_S = SPEED_OF_LIGHT

VOLTAGE_V = 300e3
TAIL_CUTOFF = 20.0
ANCHOR_Z_M = 0.4830
C2_APERTURE_Z_M = 0.65694
SPECIMEN_Z_M = 0.9000
CAMERA_Z_M = 1.6100

DEFLECTOR_LENGTH_M = 0.010
DEFLECTOR_FRINGE_M = 0.002
ETA_PER_T_M = eta_per_tesla_metre(VOLTAGE_V)

# Public electrostatic source + einzel gun lens + 6-stage accelerator (titan_3217_tem.yaml / emtwin RaySim).
PHI0_V = 4500.0
C2_APERTURE_RADIUS_M = 35e-6
SOURCE_SIGMA_M = 15e-9 / 2.3548
GOLD_CRYSTAL_D_M = 2.039e-10
PUBLIC_E_STEPS = jnp.array(
    [
        [0.032, 0.0015, -2366.968821, 10.0],
        [0.038, 0.0015, 2366.968821, 10.0],
        [0.150, 0.0080, 49250.0, 10.0],
        [0.200, 0.0080, 49250.0, 10.0],
        [0.250, 0.0080, 49250.0, 10.0],
        [0.300, 0.0080, 49250.0, 10.0],
        [0.350, 0.0080, 49250.0, 10.0],
        [0.400, 0.0080, 49250.0, 10.0],
    ],
    dtype=jnp.float64,
)

# Complete public Titan 300 (3217) optical elements (EDMORE titan_3217_tem.yaml + solved B_nominal).
ALL_LENSES = (
    "c1_lens",
    "c2_lens",
    "c3_lens",
    "mini_condenser",
    "objective_lens",
    "diffraction_lens",
    "intermediate_lens",
    "projector_lens_1",
    "projector_lens_2",
)
NOMINAL_LENS_Z_MM = np.array([537.8, 634.5, 734.9, 870.9, 900.0, 1061.3, 1154.2, 1200.0, 1277.3])
NOMINAL_LENS_HALF_WIDTH_MM = np.array([8.0, 8.0, 8.0, 2.5, 2.0, 5.0, 5.0, 5.0, 5.0])
NOMINAL_LENS_PEAK_T = np.array([
    0.3448992513856406,
    0.08702597898452924,
    0.12,
    0.08,
    3.7047095502729284,
    0.42593089889075114,
    0.40730028566941406,
    0.42314591224580655,
    0.2625749714158713,
])

ALL_DEFLECTORS = (
    "gun_deflector",
    "beam_deflector_upper",
    "beam_deflector_lower",
    "image_deflector_upper",
    "image_deflector_lower",
)
NOMINAL_DEFLECTOR_Z_MM = np.array([337.7, 814.8, 842.3, 950.4, 993.3])
NOMINAL_DEFLECTOR_GAIN_MT = np.array([0.1, 0.1, 0.1, 0.1, 0.1])
NOMINAL_DEFLECTOR_ROT_DEG = np.array([0.0, 0.0, 0.0, 0.0, 0.0])

L1_ACTIVE_LENSES = ALL_LENSES[3:]
L1_ACTIVE_DEFLECTORS = ALL_DEFLECTORS[3:]

LENS_INDEX = {name: i for i, name in enumerate(ALL_LENSES)}
DEFLECTOR_INDEX = {name: i for i, name in enumerate(ALL_DEFLECTORS)}

L1_LENSES = ALL_LENSES[5:]
L1_DEFLECTORS = ALL_DEFLECTORS[3:]
L2_LENSES = ALL_LENSES[2:]
L2_DEFLECTORS = ALL_DEFLECTORS[1:]

LEVEL_ELEMENTS = {
    "L1": (L1_LENSES, L1_DEFLECTORS, False, False, False),
    "L2": (L2_LENSES, L2_DEFLECTORS, False, False, False),
    "L3": (ALL_LENSES, ALL_DEFLECTORS, True, True, False),
    "L4": (ALL_LENSES, ALL_DEFLECTORS, True, True, True),
}

UPPER_ACTIVE_ELEMENTS = frozenset({"gun_accelerator", "c2_aperture", *ALL_LENSES[:5], *ALL_DEFLECTORS[:3]})
LOWER_ACTIVE_ELEMENTS = frozenset({"camera", *ALL_LENSES[2:], *ALL_DEFLECTORS[3:]})

L4_Z_SCALE_MM = 15.0

_safe_inv_2x2 = safe_inv_2x2


def relativistic_wavelength_m(voltage_V):
    """Pure-JAX relativistic electron wavelength in metres for dynamic ``vmap`` voltages."""
    v = jnp.asarray(voltage_V, dtype=jnp.float64)
    ev = ELECTRON_CHARGE_C * v
    rest = ELECTRON_MASS_KG * (LIGHT_SPEED_M_S**2)
    pc = jnp.sqrt(jnp.maximum(ev * (ev + 2.0 * rest), 1e-60))
    planck_h = 6.62607015e-34
    return (planck_h * LIGHT_SPEED_M_S) / pc


def scaled_e_steps(voltage_V=VOLTAGE_V, gun_z_m=0.0) -> jnp.ndarray:
    """Return the 8-step gun + 6-stage accelerator profile scaled to ``voltage_V`` and shifted by ``gun_z_m``."""
    v = jnp.asarray(voltage_V, dtype=jnp.float64)
    gz = jnp.asarray(gun_z_m, dtype=jnp.float64)
    du_acc = (v - PHI0_V) / 6.0
    is_acc = jnp.array([False, False, True, True, True, True, True, True])
    z_col = PUBLIC_E_STEPS[:, 0] + gz
    du_col = jnp.where(is_acc, du_acc, PUBLIC_E_STEPS[:, 2])
    return jnp.column_stack((z_col, PUBLIC_E_STEPS[:, 1], du_col, PUBLIC_E_STEPS[:, 3]))


@lru_cache(maxsize=8)
def level_keys(level: str = "L1") -> tuple[tuple[str, str], ...]:
    """Return the sorted ``(element, key)`` hidden-parameter list for ``level``."""
    lenses, deflectors, has_hyst, has_c2_ap, has_unanchored_ends = LEVEL_ELEMENTS[level]
    lens_fields = ("gain", "half_width_mm", "hysteresis", "z_mm") if has_hyst else ("gain", "half_width_mm", "z_mm")
    defl_fields = ("gain_mT_per_unit", "rotation_deg", "z_mm")
    keys = [(n, k) for n in lenses for k in lens_fields] + [(n, k) for n in deflectors for k in defl_fields]
    if has_c2_ap:
        keys.append(("c2_aperture", "z_mm"))
    if has_unanchored_ends:
        keys.append(("gun_accelerator", "z_mm"))
        keys.append(("camera", "z_mm"))
    return tuple(sorted(keys))


@lru_cache(maxsize=8)
def section_active_indices(level: str = "L1") -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return ``(upper_active_indices, lower_active_indices)`` for active-only ``jacfwd``."""
    keys = level_keys(level)
    up = tuple(i for i, (elem, _) in enumerate(keys) if elem in UPPER_ACTIVE_ELEMENTS)
    lo = tuple(i for i, (elem, _) in enumerate(keys) if elem in LOWER_ACTIVE_ELEMENTS)
    return up, lo


@lru_cache(maxsize=8)
def nominal_and_prior(level: str = "L1") -> tuple[np.ndarray, np.ndarray]:
    """Return ``(nominal_values, prior_sigmas)`` in physical units for ``level``."""
    keys = level_keys(level)
    _, _, _, _, is_l4 = LEVEL_ELEMENTS[level]
    z_sig = L4_Z_SCALE_MM if is_l4 else 2.0
    means, sigmas = [], []
    for elem, field in keys:
        if elem == "c2_aperture":
            val = C2_APERTURE_Z_M * 1e3
        elif elem == "gun_accelerator":
            val = 0.0
        elif elem == "camera":
            val = CAMERA_Z_M * 1e3
        elif elem in LENS_INDEX:
            idx = LENS_INDEX[elem]
            val = {
                "z_mm": NOMINAL_LENS_Z_MM[idx],
                "half_width_mm": NOMINAL_LENS_HALF_WIDTH_MM[idx],
                "gain": 1.0,
                "hysteresis": 0.0,
            }[field]
        else:
            idx = DEFLECTOR_INDEX[elem]
            val = {
                "z_mm": NOMINAL_DEFLECTOR_Z_MM[idx],
                "gain_mT_per_unit": NOMINAL_DEFLECTOR_GAIN_MT[idx],
                "rotation_deg": NOMINAL_DEFLECTOR_ROT_DEG[idx],
            }[field]

        if field == "z_mm":
            sig = z_sig
        elif field == "half_width_mm":
            sig = 0.15 * val
        elif field == "gain":
            sig = 0.05
        elif field == "gain_mT_per_unit":
            sig = 0.10 * val
        elif field == "rotation_deg":
            sig = 5.0
        elif field == "hysteresis":
            sig = 0.002
        else:
            raise KeyError(field)
        means.append(float(val))
        sigmas.append(float(sig))
    return np.array(means, dtype=np.float64), np.array(sigmas, dtype=np.float64)


def unpack_full_column_ex(u_prior, level: str = "L1"):
    """Unpack ``u_prior`` including ``gun_z_m`` and ``camera_z_m`` (free in L4, fixed in L1..L3)."""
    keys = level_keys(level)
    mean, sigma = nominal_and_prior(level)
    phys = jnp.asarray(mean) + jnp.asarray(sigma) * jnp.asarray(u_prior, dtype=jnp.float64)
    val_map = {k: phys[i] for i, k in enumerate(keys)}

    lens_z_m = jnp.stack([
        val_map.get((n, "z_mm"), jnp.asarray(NOMINAL_LENS_Z_MM[i])) * 1e-3
        for i, n in enumerate(ALL_LENSES)
    ])
    lens_hw_m = jnp.stack([
        val_map.get((n, "half_width_mm"), jnp.asarray(NOMINAL_LENS_HALF_WIDTH_MM[i])) * 1e-3
        for i, n in enumerate(ALL_LENSES)
    ])
    lens_gain = jnp.stack([
        val_map.get((n, "gain"), jnp.asarray(1.0))
        for n in ALL_LENSES
    ])
    lens_hyst = jnp.stack([
        val_map.get((n, "hysteresis"), jnp.asarray(0.0))
        for n in ALL_LENSES
    ])
    defl_z_m = jnp.stack([
        val_map.get((n, "z_mm"), jnp.asarray(NOMINAL_DEFLECTOR_Z_MM[i])) * 1e-3
        for i, n in enumerate(ALL_DEFLECTORS)
    ])
    defl_gain_T = jnp.stack([
        val_map.get((n, "gain_mT_per_unit"), jnp.asarray(NOMINAL_DEFLECTOR_GAIN_MT[i])) * 1e-3
        for i, n in enumerate(ALL_DEFLECTORS)
    ])
    defl_rot_rad = jnp.deg2rad(jnp.stack([
        val_map.get((n, "rotation_deg"), jnp.asarray(NOMINAL_DEFLECTOR_ROT_DEG[i]))
        for i, n in enumerate(ALL_DEFLECTORS)
    ]))
    c2_ap_z_m = val_map.get(("c2_aperture", "z_mm"), jnp.asarray(C2_APERTURE_Z_M * 1e3)) * 1e-3
    gun_z_m = val_map.get(("gun_accelerator", "z_mm"), jnp.asarray(0.0)) * 1e-3
    camera_z_m = val_map.get(("camera", "z_mm"), jnp.asarray(CAMERA_Z_M * 1e3)) * 1e-3
    return (
        lens_z_m,
        lens_hw_m,
        lens_gain,
        lens_hyst,
        defl_z_m,
        defl_gain_T,
        defl_rot_rad,
        c2_ap_z_m,
        gun_z_m,
        camera_z_m,
    )


def unpack_full_column(u_prior, level: str = "L1"):
    """Map dimensionless prior-scaled vector ``u_prior`` to full 9-lens / 5-deflector geometry."""
    return unpack_full_column_ex(u_prior, level)[:8]


def section_ray_map(
    z_start,
    z_end,
    lens_z_m,
    lens_hw_m,
    lens_peak_T,
    defl_z_m,
    defl_bxy_T,
    *,
    object_half_width: float = 1.2e-6,
    half_angle: float = 12e-3,
    order: int = 5,
    steps_per_piece: int = 6,
) -> RayMap:
    """Titan 300 kV wrapper around :func:`temgym_core.axial_map.section_ray_map`."""
    return _temgym_section_ray_map(
        z_start,
        z_end,
        lens_z_m,
        lens_hw_m,
        lens_peak_T,
        defl_z_m,
        defl_bxy_T,
        object_half_width=object_half_width,
        half_angle=half_angle,
        order=order,
        steps_per_piece=steps_per_piece,
        voltage=VOLTAGE_V,
        tail_cutoff=TAIL_CUTOFF,
        deflector_length_m=DEFLECTOR_LENGTH_M,
        deflector_fringe_m=DEFLECTOR_FRINGE_M,
    )


def l1_setting_arrays(setting: dict) -> tuple[np.ndarray, np.ndarray]:
    """Extract the 6 post-C3 lens excitations and 2x2 image-deflector commands for L1."""
    lens_exc = np.array([setting.get("lens", {}).get(n, 1.0) for n in L1_ACTIVE_LENSES], dtype=np.float64)
    defl_xy = np.array([setting.get("deflector", {}).get(n, (0.0, 0.0)) for n in L1_ACTIVE_DEFLECTORS], dtype=np.float64)
    return lens_exc, defl_xy


def full_setting_arrays(setting: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract all 9 lens excitations, 5x2 deflector commands, and 9 signed hysteresis directions."""
    lens_exc = np.array([setting.get("lens", {}).get(n, 1.0) for n in ALL_LENSES], dtype=np.float64)
    defl_xy = np.array([setting.get("deflector", {}).get(n, (0.0, 0.0)) for n in ALL_DEFLECTORS], dtype=np.float64)
    dirs_dict = setting.get("directions", setting.get("lens_directions", {})) or {}
    signs = np.array([float(dirs_dict.get(n, 0.0)) for n in ALL_LENSES], dtype=np.float64)
    return lens_exc, defl_xy, signs


def l1_ray_map(
    u_l1,
    lens_exc_6,
    defl_xy_2,
    *,
    object_half_width: float = 1.2e-6,
    half_angle: float = 12e-3,
    order: int = 5,
    steps_per_piece: int = 6,
) -> RayMap:
    """Fast L1 specimen-to-camera ``RayMap`` parameterized by prior-scaled ``u_l1`` (shape 18)."""
    lens_z_m, lens_hw_m, lens_gain, _, defl_z_m, defl_gain_T, defl_rot_rad, _ = unpack_full_column(u_l1, "L1")
    lz = lens_z_m[3:]
    lhw = lens_hw_m[3:]
    lpeak = jnp.asarray(NOMINAL_LENS_PEAK_T[3:]) * jnp.asarray(lens_exc_6, dtype=jnp.float64) * lens_gain[3:]
    dz = defl_z_m[3:]
    dbxy = deflector_fields_T(jnp.asarray(defl_xy_2, dtype=jnp.float64), defl_gain_T[3:], defl_rot_rad[3:])
    return section_ray_map(
        SPECIMEN_Z_M,
        CAMERA_Z_M,
        lz,
        lhw,
        lpeak,
        dz,
        dbxy,
        object_half_width=object_half_width,
        half_angle=half_angle,
        order=order,
        steps_per_piece=steps_per_piece,
    )


def column_section_maps(
    u_prior,
    lens_exc_9,
    defl_xy_5,
    lens_signs_9=None,
    *,
    level: str = "L2",
    upper_half_width: float = 40e-6,
    upper_half_angle: float = 5e-3,
    lower_half_width: float = 1.2e-6,
    lower_half_angle: float = 12e-3,
    order_upper: int = 3,
    order_lower: int = 5,
    steps_per_piece: int = 5,
) -> tuple[RayMap, RayMap]:
    """Chained ``(upper_map, lower_map)`` from C2 aperture -> specimen -> camera for L2 (33) and L3 (52)."""
    lens_z_m, lens_hw_m, lens_gain, lens_hyst, defl_z_m, defl_gain_T, defl_rot_rad, c2_ap_z_m = unpack_full_column(
        u_prior, level
    )
    signs = jnp.zeros(9, dtype=jnp.float64) if lens_signs_9 is None else jnp.asarray(lens_signs_9, dtype=jnp.float64)
    eff_exc = jnp.asarray(lens_exc_9, dtype=jnp.float64) * (1.0 + signs * lens_hyst)
    lpeak = jnp.asarray(NOMINAL_LENS_PEAK_T) * eff_exc * lens_gain
    dbxy = deflector_fields_T(jnp.asarray(defl_xy_5, dtype=jnp.float64), defl_gain_T, defl_rot_rad)

    upper_map = section_ray_map(
        c2_ap_z_m,
        SPECIMEN_Z_M,
        lens_z_m,
        lens_hw_m,
        lpeak,
        defl_z_m,
        dbxy,
        object_half_width=upper_half_width,
        half_angle=upper_half_angle,
        order=order_upper,
        steps_per_piece=steps_per_piece,
    )
    lower_map = section_ray_map(
        SPECIMEN_Z_M,
        CAMERA_Z_M,
        lens_z_m,
        lens_hw_m,
        lpeak,
        defl_z_m,
        dbxy,
        object_half_width=lower_half_width,
        half_angle=lower_half_angle,
        order=order_lower,
        steps_per_piece=steps_per_piece,
    )
    return upper_map, lower_map


# TITAN_FAST=upgate: the derivative of the source -> C2 map (its coefficient tangents and its tangent kernel, heavy GPU
# grids that depend on the parameters only) starts once the chief ray of the source -> specimen map is known. A CUDA
# graph launches every kernel whose inputs are ready, and the GPU hands out thread blocks in launch order without
# priorities, so these grids used to take the SMs ahead of the light, serial chain they do not feed (section-1
# chief, scan and composition, t0_chief, section-2 chief). Titan L3 upper Jacobian call (30 tangents), interleaved:
# 16.80 -> 16.28 ms; values bitwise equal. Not with an activity callback in ``tangent_chunks`` (the solver's
# probes): the gate's zero-tangent evaluation would report its counts too.
UPPER_GATE = "upgate" in {f for f in os.environ.get("TITAN_FAST", "").split(",") if f}


def _gated_derivative(fn, gate_of):
    """``fn``, whose derivative starts only once ``gate_of(fn(*args))`` is known.

    The gate comes from ``jax.jvp`` with zero tangents, whose tangent part is discarded (dead code) and whose primal
    part is the derivative's own primal path, so that XLA merges the two (a plain evaluation of ``fn`` takes another
    path, its own scan, and would run twice). The tangents then carry ``0 * sum(gate)``: a data dependency, which a
    CUDA graph keeps (an optimization barrier becomes control dependencies, which a CONCURRENT command buffer does
    not), exact for a finite gate; a non-finite gate makes the result non-finite anyway."""

    @jax.custom_jvp
    def gated(*args):
        return fn(*args)

    @gated.defjvp
    def gated_jvp(primals, tangents):
        gate = gate_of(jax.jvp(fn, primals, tuple(jnp.zeros_like(p) for p in primals))[0])
        z = 0.0 * jnp.sum(gate)
        return jax.jvp(fn, primals, tuple(t + z.astype(t.dtype) for t in tangents))

    return gated


def upper_column_ray_map(
    u_prior,
    lens_exc_9,
    defl_xy_5,
    lens_signs_9=None,
    *,
    level: str = "L2",
    voltage_V=VOLTAGE_V,
    c2_radius_m=C2_APERTURE_RADIUS_M,
    c2_xy_m=None,
    source_half_width: float = 30e-9,
    source_half_angle: float = 2e-3,
    order_upper: int = 3,
    steps_per_piece: int = 8,
    n_steps_aperture: int | None = None,
    n_steps_specimen: int | None = None,
    map_kw: dict | None = None,
    specimen_kw: dict | None = None,
    gate_aperture: bool | None = None,
):
    """Titan source -> C2 aperture -> specimen (z=0.9 m) maps supporting dynamic HT, C2 radius/shift, and L4.

    ``n_steps_aperture`` / ``n_steps_specimen`` are passed as ``n_steps`` to the two
    :func:`em_multi_ray_map` calls, ``map_kw`` to both and ``specimen_kw`` to the source -> specimen one.
    ``gate_aperture``: the source -> C2 map's derivative starts once the specimen map's chief ray is known
    (:data:`UPPER_GATE`, its default); the same values.
    """
    map_kw, specimen_kw = dict(map_kw or {}), dict(specimen_kw or {})
    lz, lhw, lgain, lhyst, dz, dgain, drot, c2_z, gun_z_m, _ = unpack_full_column_ex(u_prior, level)
    signs = jnp.zeros(9, dtype=jnp.float64) if lens_signs_9 is None else jnp.asarray(lens_signs_9, dtype=jnp.float64)
    lpeak = jnp.asarray(NOMINAL_LENS_PEAK_T) * jnp.asarray(lens_exc_9, dtype=jnp.float64) * lgain * (1.0 + signs * lhyst)
    dbxy = deflector_fields_T(jnp.asarray(defl_xy_5, dtype=jnp.float64), dgain, drot)
    v_j = jnp.asarray(voltage_V, dtype=jnp.float64)
    r_ap_j = jnp.asarray(c2_radius_m, dtype=jnp.float64)
    ap_xy_j = jnp.zeros(2, dtype=jnp.float64) if c2_xy_m is None else jnp.asarray(c2_xy_m, dtype=jnp.float64)
    e_steps = scaled_e_steps(v_j, gun_z_m)

    ap_scales = jnp.array([source_half_width, source_half_width, 1e-4, 1e-4], dtype=jnp.float64)
    fidx1 = jnp.asarray(first_degree_indices(1))

    def aperture_map(gz, cz, l_z, l_hw, l_pk, d_z, d_bxy, es, volt, ap_xy):
        c_ap = em_multi_ray_map(
            gz,
            cz,
            l_z,
            l_hw,
            l_pk,
            d_z,
            d_bxy,
            jnp.zeros((1, 4), dtype=jnp.float64),
            e_steps=es,
            phi0_V=PHI0_V,
            voltage_V=volt,
            object_half_width=source_half_width,
            half_angle=1e-4,
            order=1,
            steps_per_piece=steps_per_piece,
            include_electrostatic=True,
            n_steps=n_steps_aperture,
            **{k: v for k, v in map_kw.items() if not (k == "pad_steps" and n_steps_aperture is None)},
        )[0]
        ref_ap = c_ap[0]
        m_ap = c_ap[fidx1].T / ap_scales[None, :]
        t0_chief = safe_inv_2x2(m_ap[:2, 2:]) @ (ap_xy - ref_ap[:2])
        return m_ap, jnp.array([[0.0, 0.0, t0_chief[0], t0_chief[1]]], dtype=jnp.float64)

    ap_args = (gun_z_m, c2_z, lz[:5], lhw[:5], lpeak[:5], dz[:3], dbxy[:3], e_steps, v_j, ap_xy_j)
    probes = len(map_kw.get("tangent_chunks") or ()) > 2  # an activity callback (see UPPER_GATE)
    gated = (UPPER_GATE if gate_aperture is None else gate_aperture) and not probes
    m_ap, y0_chief = (_gated_derivative(aperture_map, lambda out: out[1]) if gated else aperture_map)(*ap_args)
    det_mab = jnp.abs(m_ap[0, 2] * m_ap[1, 3] - m_ap[0, 3] * m_ap[1, 2])
    log_omega = jnp.log(jnp.pi * (r_ap_j**2)) - jnp.log(jnp.maximum(det_mab, 1e-30))

    sp_scales = jnp.array([source_half_width, source_half_width, source_half_angle, source_half_angle], dtype=jnp.float64)
    c_sp = em_multi_ray_map(
        gun_z_m,
        SPECIMEN_Z_M,
        lz[:5],
        lhw[:5],
        lpeak[:5],
        dz[:3],
        dbxy[:3],
        y0_chief,
        e_steps=e_steps,
        phi0_V=PHI0_V,
        voltage_V=v_j,
        object_half_width=source_half_width,
        half_angle=source_half_angle,
        order=order_upper,
        steps_per_piece=steps_per_piece,
        include_electrostatic=True,
        n_steps=n_steps_specimen,
        **{k: v for k, v in {**map_kw, **specimen_kw}.items() if not (k == "pad_steps" and n_steps_specimen is None)},
    )[0]
    fidx_u = jnp.asarray(first_degree_indices(order_upper))
    m_sp = c_sp[fidx_u].T / sp_scales[None, :]
    return log_omega, m_ap, c_sp, m_sp


def lower_column_ray_maps(
    u_prior,
    lens_exc_9,
    defl_xy_5,
    lens_signs_9,
    y_spec0,
    *,
    level: str = "L2",
    voltage_V=VOLTAGE_V,
    specimen: bool = True,
    bragg_angle_rad: float | None = None,
    lower_half_width: float = 1.2e-6,
    lower_half_angle: float = 3e-3,
    order_lower: int = 3,
    steps_per_piece: int = 8,
    map_kw: dict | None = None,
    bundle=None,
) -> jnp.ndarray:
    """Titan specimen (z=0.9 m) -> camera local map(s) supporting dynamic ``voltage_V`` and L4 ``camera.z_mm``.

    ``map_kw`` (for example ``n_steps``, ``pad_steps``, ``tangent_chunks``) goes to :func:`tilted_bundle_ray_maps`.
    ``bundle`` (specimen only; an integer, may be traced): map only that one of the five Bragg bundles
    (0: direct beam, 1-4: the {200} kicks), shape ``(1, ...)``; each bundle is integrated independently, so
    it equals that bundle's slice of the five-bundle result.
    """
    lz, lhw, lgain, lhyst, dz, dgain, drot, _, _, cam_z_m = unpack_full_column_ex(u_prior, level)
    signs = jnp.zeros(9, dtype=jnp.float64) if lens_signs_9 is None else jnp.asarray(lens_signs_9, dtype=jnp.float64)
    lpeak = jnp.asarray(NOMINAL_LENS_PEAK_T) * jnp.asarray(lens_exc_9, dtype=jnp.float64) * lgain * (1.0 + signs * lhyst)
    dbxy = deflector_fields_T(jnp.asarray(defl_xy_5, dtype=jnp.float64), dgain, drot)
    v_j = jnp.asarray(voltage_V, dtype=jnp.float64)

    if specimen:
        th_b = (
            relativistic_wavelength_m(v_j) / GOLD_CRYSTAL_D_M
            if bragg_angle_rad is None
            else jnp.asarray(bragg_angle_rad, dtype=jnp.float64)
        )
        z0 = jnp.zeros_like(th_b)
        kicks_xy = jnp.stack(
            [
                jnp.stack([z0, z0]),
                jnp.stack([th_b, z0]),
                jnp.stack([-th_b, z0]),
                jnp.stack([z0, th_b]),
                jnp.stack([z0, -th_b]),
            ]
        )
        if bundle is not None:
            kicks_xy = kicks_xy[bundle][None]
    else:
        kicks_xy = None

    return tilted_bundle_ray_maps(
        SPECIMEN_Z_M,
        cam_z_m,
        lz[2:],
        lhw[2:],
        lpeak[2:],
        dz[3:],
        dbxy[3:],
        y_spec0,
        kicks_xy,
        voltage_V=v_j,
        object_half_width=lower_half_width,
        half_angle=lower_half_angle,
        order=order_lower,
        steps_per_piece=steps_per_piece,
        tail_cutoff=TAIL_CUTOFF,
        deflector_length_m=DEFLECTOR_LENGTH_M,
        deflector_fringe_m=DEFLECTOR_FRINGE_M,
        **dict(map_kw or {}),
    )


@partial(jax.jit, static_argnames=("level", "steps_per_piece", "drift_unenergised"))
def _step_budgets_batch(u_prior, exc_b, defl_b, signs_b, *, level, steps_per_piece, drift_unenergised):
    def one(exc, defl, sgn):
        lz, lhw, lgain, lhyst, dz, dgain, drot, c2_z, gun_z_m, cam_z_m = unpack_full_column_ex(u_prior, level)
        lpeak = jnp.asarray(NOMINAL_LENS_PEAK_T) * exc * lgain * (1.0 + sgn * lhyst)
        dbxy = deflector_fields_T(defl, dgain, drot)
        e_steps = scaled_e_steps(VOLTAGE_V, gun_z_m)
        kw = dict(steps_per_piece=steps_per_piece, drift_unenergised=drift_unenergised, pad_steps=True)
        upper = (lz[:5], lhw[:5], lpeak[:5], dz[:3], dbxy[:3])
        return jnp.stack([
            em_step_budget(gun_z_m, c2_z, *upper, e_steps=e_steps, **kw),
            em_step_budget(gun_z_m, SPECIMEN_Z_M, *upper, e_steps=e_steps, **kw),
            em_step_budget(
                SPECIMEN_Z_M, cam_z_m, lz[2:], lhw[2:], lpeak[2:], dz[3:], dbxy[3:], include_electrostatic=False,
                tail_cutoff=TAIL_CUTOFF, deflector_length_m=DEFLECTOR_LENGTH_M, deflector_fringe_m=DEFLECTOR_FRINGE_M, **kw,
            ),
        ])
    return jnp.max(jax.vmap(one)(exc_b, defl_b, signs_b), axis=0)


def step_budgets(u_prior, exc_b, defl_b, signs_b, *, level: str, steps_per_piece: int, drift_unenergised: bool = False):
    """Largest exact integrator step budgets over a batch of settings, computed on the host CPU.

    Returns Python ints ``(source -> C2 aperture, source -> specimen, specimen -> camera)``, for use as
    ``n_steps`` with ``pad_steps=True``. ``drift_unenergised=True`` is exact here: every parameter enters
    a lens or deflector field multiplied by its excitation or command, so an element switched off has
    zero field and zero field tangents.
    """
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        # arrays already placed on the host CPU (float64) are used as they are
        args = [a if isinstance(a, jax.Array) else jax.device_put(np.asarray(a, np.float64), cpu) for a in (u_prior, exc_b, defl_b, signs_b)]
        out = _step_budgets_batch(*args, level=level, steps_per_piece=steps_per_piece, drift_unenergised=drift_unenergised)
    return tuple(int(v) for v in np.asarray(out))


@partial(jax.jit, static_argnames=("level", "steps_per_piece", "drift_unenergised"))
def _step_budgets_points(u_points, exc_b, defl_b, signs_b, *, level, steps_per_piece, drift_unenergised):
    kw = dict(level=level, steps_per_piece=steps_per_piece, drift_unenergised=drift_unenergised)
    # one point at a time (lax.map, not vmap): em_step_budget is written for an unbatched parameter vector
    return jax.lax.map(lambda u: _step_budgets_batch(u, exc_b, defl_b, signs_b, **kw), u_points)


def step_budgets_at_points(u_points, exc_b, defl_b, signs_b, *, level: str, steps_per_piece: int, drift_unenergised: bool = False):
    """:func:`step_budgets` at every row of ``u_points`` in one host CPU call: an (n_points, 3) int array."""
    cpu = jax.devices("cpu")[0]
    with jax.default_device(cpu):
        args = [jax.device_put(np.asarray(a, np.float64), cpu) for a in (u_points, exc_b, defl_b, signs_b)]
        out = _step_budgets_points(*args, level=level, steps_per_piece=steps_per_piece, drift_unenergised=drift_unenergised)
    return np.asarray(out).astype(np.int64)


__all__ = [
    "ALL_DEFLECTORS",
    "ALL_LENSES",
    "C2_APERTURE_RADIUS_M",
    "C2_APERTURE_Z_M",
    "CAMERA_Z_M",
    "GOLD_CRYSTAL_D_M",
    "L4_Z_SCALE_MM",
    "PHI0_V",
    "PUBLIC_E_STEPS",
    "SOURCE_SIGMA_M",
    "SPECIMEN_Z_M",
    "VOLTAGE_V",
    "column_section_maps",
    "deflector_fields_T",
    "em_multi_ray_map",
    "fast_gaussian_splat",
    "first_degree_indices",
    "full_setting_arrays",
    "jet_basis",
    "l1_ray_map",
    "l1_setting_arrays",
    "level_keys",
    "lower_column_ray_maps",
    "nominal_and_prior",
    "relativistic_wavelength_m",
    "safe_inv_2x2",
    "scaled_e_steps",
    "section_active_indices",
    "section_ray_map",
    "unpack_full_column",
    "unpack_full_column_ex",
    "upper_column_ray_map",
]
