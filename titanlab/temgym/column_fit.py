"""Textbook-clean TemGymCore + JAX Causal Peeling solver for Titan L1 (18p), L2 (33p), L3 (52p).

Organized in four self-contained sections designed to be read top-to-bottom in 10 minutes:
  1. Forward Physics & Split-AD Kernels (TemGymCore RK5 maps, polar quadrature, Bragg + grating splat)
  2. Declarative Causal Peeling Schedule & Public-Client Acquisition (SHA-256 cache, zero truth)
  3. Unified 3-Stage Causal Peeling + Blind Basin-Escape Solver (L1/L2/L3 in one loop)
  4. Posterior Covariance, Bayes-Optimal Calibration, Official Submission & CLI
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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
from scipy.stats import qmc
from temgym_core.axial_map import fast_gaussian_splat, periodic_grating_transmission_1d, safe_inv_2x2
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


@partial(jax.jit, static_argnames=("level", "order_u", "steps", "with_jac"))
def _upper_batch_jit(u, exc_b, defl_b, signs_b, *, level: str, order_u: int, steps: int, with_jac: bool):
    up_idx, n_p = jnp.asarray(TG.section_active_indices(level)[0], np.int32), u.shape[0]
    def one(exc, defl, sgn):
        eval_u = lambda s: TG.upper_column_ray_map(u.at[up_idx].set(s) if up_idx.size > 0 else u, exc, defl, sgn, level=level, source_half_width=UPPER_HW_M, source_half_angle=UPPER_HA_RAD, order_upper=order_u, steps_per_piece=steps)
        if not with_jac:
            return eval_u(u[up_idx])
        if up_idx.size == 0:
            out = eval_u(u[up_idx])
            return out, tuple(jnp.zeros(x.shape + (n_p,)) for x in out)
        j_sub, out = jax.jacfwd(lambda s: (eval_u(s), eval_u(s)), has_aux=True)(u[up_idx])
        return out, tuple(jnp.zeros(x.shape + (n_p,)).at[..., up_idx].set(js) for x, js in zip(out, j_sub))
    return jax.vmap(one)(exc_b, defl_b, signs_b)


@partial(jax.jit, static_argnames=("level", "specimen", "bragg_rad", "order_l", "steps", "with_jac"))
def _lower_batch_jit(u, exc_b, defl_b, signs_b, y0_b, jy0_b, *, level: str, specimen: bool, bragg_rad: float, order_l: int, steps: int, with_jac: bool):
    lo_idx, n_p = jnp.asarray(TG.section_active_indices(level)[1], np.int32), u.shape[0]
    def one(exc, defl, sgn, y0, jy0):
        eval_l = lambda s, y: TG.lower_column_ray_maps(u.at[lo_idx].set(s), exc, defl, sgn, y, level=level, specimen=specimen, bragg_angle_rad=bragg_rad, lower_half_width=LOWER_HW_M, lower_half_angle=LOWER_HA_RAD, order_lower=order_l, steps_per_piece=steps)
        if not with_jac:
            return eval_l(u[lo_idx], y0)
        (jc_sub, jc_y0), c = jax.jacfwd(lambda s, y: (eval_l(s, y), eval_l(s, y)), argnums=(0, 1), has_aux=True)(u[lo_idx], y0)
        return c, jnp.zeros(c.shape + (n_p,)).at[..., lo_idx].set(jc_sub) + jnp.einsum("bmjy,yk->bmjk", jc_y0, jy0)
    return jax.vmap(one)(exc_b, defl_b, signs_b, y0_b, jy0_b)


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


@partial(jax.jit, static_argnames=("specimen", "crop_px", "stencil", "with_fisher"))
def _bucket_pixel_jit(u_q, s_q, w_q, du: float, r_ap_m, dr_ap_du, exps_u, exps_l, fidx_l, m_ap_b, jm_ap_b, c_sp_b, jc_sp_b, m_sp_b, jm_sp_b, c_cams_b, jc_cams_b, off_b, obs_b, dose_b, fano_b, fano_raw_b, pxm_b, mask_b, blur_mat, *, specimen: bool, crop_px: int, stencil: int, with_fisher: bool):
    n_aug = jm_ap_b.shape[-1] + 1
    def scan_shot(carry, xs):
        m_ap, jm_ap, c_sp, jc_sp, m_sp, jm_sp, c_cams, jc_cams, off_px, obs_im, dose, fano, fano_raw, px_m, wm = xs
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
        j_ap = (jax.jvp(lambda rap: render_sm(m_ap, c_sp, m_sp, c_cams, rap)[0], (r_ap_m,), (dr_ap_du,))[1] * inv_std).ravel()
        j_mat = jnp.vstack([j_col, j_ap[None, :]])
        return (carry[0] + loss_s, carry[1] + j_mat @ res, carry[2] + j_mat @ j_mat.T, carry[3] + raw_chi, carry[4] + n_px), None
    init = (jnp.asarray(0.0), jnp.zeros(n_aug), jnp.zeros((n_aug, n_aug)), jnp.asarray(0.0), jnp.asarray(0.0)) if with_fisher else (jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(0.0))
    return jax.lax.scan(scan_shot, init, (m_ap_b, jm_ap_b, c_sp_b, jc_sp_b, m_sp_b, jm_sp_b, c_cams_b, jc_cams_b, off_b, obs_b, dose_b, fano_b, fano_raw_b, pxm_b, mask_b))


@partial(jax.jit, static_argnames=("specimen", "with_jac"))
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
    n_p, (_, _, u_mean, u_prec) = len(TG.level_keys(level)), parameter_prior(level)
    n_aug, th_b = n_p + 1, float(energy2wavelength(TG.VOLTAGE_V)) / CRYSTAL_D_M
    exps_3, fidx_3, fidx_1 = jnp.asarray(TG.jet_basis(3)[3]), jnp.asarray(TG.first_degree_indices(3)), jnp.asarray(TG.first_degree_indices(1))
    quad = {True: _polar_disk_and_source(ap_spec, s_spec), False: _polar_disk_and_source(ap_blank, s_blank)}
    has_curr, c_uidx, y_curr = bool(packed["has_current"]), packed["curr_upper_idx"], packed["log_i_centered"]
    dr_ap_du = jnp.asarray(ALPHA_AP_PRIOR_SIGMA * TG.C2_APERTURE_RADIUS_M, jnp.float64)

    def _upper_and_curr(u_col_j, order_u: int, sc_i: float, with_jac: bool):
        u_out = _upper_batch_jit(u_col_j, packed["upper_exc"], packed["upper_defl"], packed["upper_signs"], level=level, order_u=order_u, steps=steps, with_jac=with_jac)
        vals, jacs = u_out if with_jac else (u_out, (None, None, None, None))
        rc, jc = np.zeros(0), np.zeros((0, n_aug))
        if has_curr:
            lw_s = np.asarray(vals[0][c_uidx])
            rc = ((lw_s - lw_s.mean()) - np.asarray(y_curr)) / sc_i
            if with_jac:
                jlw_s = np.asarray(jacs[0][c_uidx])
                jc = np.hstack([(jlw_s - jlw_s.mean(axis=0, keepdims=True)) / sc_i, np.zeros((len(rc), 1))])
        return vals, jacs, rc, jc

    def moment_res_jac(u_np: np.ndarray, *, with_jac: bool = False):
        u_col_j, r_ap_m = jnp.asarray(u_np[:n_p], jnp.float64), jnp.asarray(TG.C2_APERTURE_RADIUS_M * (1.0 + ALPHA_AP_PRIOR_SIGMA * float(u_np[n_p])), jnp.float64)
        (_, m_ap_u, c_sp_u, m_sp_u), (_, jm_ap_u, jc_sp_u, jm_sp_u), rc, jc = _upper_and_curr(u_col_j, 1, max(sigma_log_i * 2.0, 4e-4), with_jac)
        r_parts, j_parts = ([rc] if has_curr else []), ([jc] if (has_curr and with_jac) else [])
        for bkt in packed["buckets"]:
            uidx = bkt["upper_idx"]
            y0, jy0 = c_sp_u[uidx][:, 0, :], (jc_sp_u[uidx][:, 0, :, :] if with_jac else jnp.zeros(c_sp_u[uidx][:, 0, :].shape + (n_p,)))
            l_out = _lower_batch_jit(u_col_j, bkt["exc"], bkt["defl"], bkt["signs"], y0, jy0, level=level, specimen=bkt["specimen"], bragg_rad=th_b, order_l=1, steps=steps, with_jac=with_jac)
            c_b, jc_b = l_out if with_jac else (l_out, jnp.zeros(l_out.shape + (n_p,)))
            jm_a, jm_s = (jm_ap_u[uidx], jm_sp_u[uidx]) if with_jac else (jnp.zeros(m_ap_u[uidx].shape + (n_p,)), jnp.zeros(m_sp_u[uidx].shape + (n_p,)))
            m_out = _bucket_moments_jit(fidx_1, r_ap_m, dr_ap_du, m_ap_u[uidx], jm_a, m_sp_u[uidx], jm_s, c_b, jc_b, bkt["cx_m"], bkt["cy_m"], bkt["rms_m"], bkt["pixel_m"], bkt["shot_mask"], specimen=bkt["specimen"], with_jac=with_jac)
            r_parts.append(np.asarray(m_out[0] if with_jac else m_out))
            if with_jac:
                j_parts.append(np.asarray(m_out[1]))
        r_parts.append(np.sqrt(u_prec) * (u_np - u_mean))
        return (np.concatenate(r_parts), np.concatenate(j_parts + [np.diag(np.sqrt(u_prec))], axis=0)) if with_jac else np.concatenate(r_parts)

    def eval_pixel(u_np: np.ndarray, blur_px: float = 0.0, *, with_fisher: bool = False):
        u_col_j, r_ap_m = jnp.asarray(u_np[:n_p], jnp.float64), jnp.asarray(TG.C2_APERTURE_RADIUS_M * (1.0 + ALPHA_AP_PRIOR_SIGMA * float(u_np[n_p])), jnp.float64)
        (_, m_ap_u, c_sp_u, m_sp_u), (_, jm_ap_u, jc_sp_u, jm_sp_u), rc, jc = _upper_and_curr(u_col_j, 3, sigma_log_i, with_fisher)
        loss_c, chi2_c = (0.5 * float(np.sum(rc**2)), float(np.sum(rc**2)) / max(len(rc) - 1, 1)) if has_curr else (0.0, 1.0)
        g_c, h_c = (jc.T @ rc, jc.T @ jc) if (has_curr and with_fisher) else (np.zeros(n_aug), np.zeros((n_aug, n_aug)))
        loss_px, raw_chi, n_px, g_px, h_px, preds = 0.0, 0.0, 0.0, np.zeros(n_aug), np.zeros((n_aug, n_aug)), []
        for bkt in packed["buckets"]:
            uidx, sp = bkt["upper_idx"], bkt["specimen"]
            y0, jy0 = c_sp_u[uidx][:, 0, :], (jc_sp_u[uidx][:, 0, :, :] if with_fisher else jnp.zeros(c_sp_u[uidx][:, 0, :].shape + (n_p,)))
            l_out = _lower_batch_jit(u_col_j, bkt["exc"], bkt["defl"], bkt["signs"], y0, jy0, level=level, specimen=sp, bragg_rad=th_b, order_l=3, steps=steps, with_jac=with_fisher)
            c_b, jc_b = l_out if with_fisher else (l_out, jnp.zeros(l_out.shape + (n_p,)))
            jm_a, jm_s, jc_s = (jm_ap_u[uidx], jm_sp_u[uidx], jc_sp_u[uidx]) if with_fisher else (jnp.zeros(m_ap_u[uidx].shape + (n_p,)), jnp.zeros(m_sp_u[uidx].shape + (n_p,)), jnp.zeros(c_sp_u[uidx].shape + (n_p,)))
            u_q, s_q, w_q, du_q = quad[sp]
            carry, p_im = _bucket_pixel_jit(u_q, s_q, w_q, du_q, r_ap_m, dr_ap_du, exps_3, exps_3, fidx_3, m_ap_u[uidx], jm_a, c_sp_u[uidx], jc_s, m_sp_u[uidx], jm_s, c_b, jc_b, bkt["offset_px"], bkt["obs_crops"], bkt["dose"], bkt["fano"], bkt["fano_raw"], bkt["pixel_m"], bkt["shot_mask"], _blur_matrix(bkt["crop_px"], blur_px), specimen=sp, crop_px=bkt["crop_px"], stencil=stencil, with_fisher=with_fisher)
            loss_px += float(carry[0])
            if with_fisher:
                g_px += np.asarray(carry[1]); h_px += np.asarray(carry[2]); raw_chi += float(carry[3]); n_px += float(carry[4])
            else:
                raw_chi += float(carry[1]); n_px += float(carry[2]); preds.append(np.asarray(p_im)[: bkt["count"]])
            if include_moments:
                m_out = _bucket_moments_jit(fidx_3, r_ap_m, dr_ap_du, m_ap_u[uidx], jm_a, m_sp_u[uidx], jm_s, c_b, jc_b, bkt["cx_m"], bkt["cy_m"], bkt["rms_m"], bkt["pixel_m"], bkt["shot_mask"], specimen=sp, with_jac=with_fisher)
                rm = np.asarray(m_out[0] if with_fisher else m_out)
                loss_px += 0.5 * float(np.sum(rm**2))
                if with_fisher:
                    jm = np.asarray(m_out[1]); g_px += jm.T @ rm; h_px += jm.T @ jm
        du_p = u_np - u_mean
        loss_tot, chi_px = loss_px + loss_c + 0.5 * float(np.sum(u_prec * du_p**2)), raw_chi / max(n_px, 1.0)
        return (loss_tot, g_px + g_c + u_prec * du_p, h_px + h_c + np.diag(u_prec), chi_px, int(round(n_px)), h_px, h_c, chi2_c) if with_fisher else (loss_tot, chi_px, int(round(n_px)), preds)

    return eval_pixel, moment_res_jac


def _run_lm_phase(u_init, eval_px, u_low, u_high, *, free_mask=None, blurs_px=(0.0,), steps_per_blur=10, init_lam=2.0, max_step=1.1, tol=1.5e-4):
    u, ev = u_init.copy(), None
    for blur in blurs_px:
        lam, ev = init_lam, eval_px(u, blur, with_fisher=True)
        for _ in range(steps_per_blur):
            acc, du_n = False, 0.0
            for _ in range(6):
                du = _projected_lm_step(ev[2], ev[1], u, u_low, u_high, lam, max_step=max_step, free_mask=free_mask)
                du_n = float(np.linalg.norm(du))
                if du_n < 1e-6:
                    break
                u_try = np.clip(u + du, u_low, u_high)
                if eval_px(u_try, blur, with_fisher=False)[0] < ev[0] - 1e-6:
                    u, lam, acc = u_try, max(lam * 0.35, 1e-3), True; break
                lam = min(lam * 6.0, 1e8)
            if not acc:
                break
            ev = eval_px(u, blur, with_fisher=True)  # Always refresh Fisher at accepted u BEFORE tol check
            if du_n < tol:
                break
    return u, ev


def _peel_layer(label, obs_sub, u_base, free_mask, overrides, *, level, u_low, u_high, n_sobol=16, n_keep=2, lock_steps=8, ap_f=95, ap_f_blk=75, verbose=True):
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
    for idx in np.argsort([0.5 * float(np.sum(mom_fn(c) ** 2)) for c in all_cands])[:2]:
        u_m = all_cands[int(idx)].copy()
        r_c, j_c = mom_fn(u_m, with_jac=True)
        cost_c, lam = 0.5 * float(np.sum(r_c**2)), 5.0
        for _ in range(12):
            acc, du = False, np.zeros_like(u_m)
            for _ in range(6):
                du = _projected_lm_step(j_c.T @ j_c, j_c.T @ r_c, u_m, u_low, u_high, lam, max_step=1.4, free_mask=free_mask)
                if float(np.linalg.norm(du)) < 1e-7:
                    break
                u_t = np.clip(u_m + du, u_low, u_high)
                c_t = 0.5 * float(np.sum(mom_fn(u_t) ** 2))
                if c_t < cost_c:
                    u_m, cost_c, lam, acc = u_t, c_t, max(lam * 0.3, 1e-4), True; break
                lam = min(lam * 8.0, 1e8)
            if not acc or float(np.linalg.norm(du)) < 1e-4:
                break
            r_c, j_c = mom_fn(u_m, with_jac=True)
        mom_polished.append(u_m)

    px_ranked = sorted(((eval_c(c, 4.0)[0], c) for c in np.clip(np.stack(ov_cands + mom_polished), u_low[None, :], u_high[None, :])), key=lambda p: p[0])
    starts = [px_ranked[0][1]]
    for _, u_c in px_ranked[1:]:
        if len(starts) < n_keep and all(np.linalg.norm((u_c - p)[free_mask]) > 0.35 for p in starts):
            starts.append(u_c)

    best_u, best_l = u_base.copy(), math.inf
    for u_s in starts:
        u_b, _ = _run_lm_phase(u_s, eval_c, u_low, u_high, free_mask=free_mask, blurs_px=(4.0, 1.8, 0.6), steps_per_blur=7, init_lam=8.0, max_step=1.4, tol=3e-4)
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
        u_alt, _ = _run_lm_phase(u_alt, eval_c, u_low, u_high, free_mask=free_mask, blurs_px=(5.5, 2.2, 0.8), steps_per_blur=6, init_lam=6.0, max_step=1.4)
        u_alt, ev_alt = _run_lm_phase(u_alt, eval_f, u_low, u_high, free_mask=free_mask, blurs_px=(0.0,), steps_per_blur=lock_steps, init_lam=1.0, max_step=1.1)
        if ev_alt[0] < ev[0]:
            best_u, ev = u_alt, ev_alt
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
            u_cur, peel1_ev, r1 = _peel_layer("Peel-1 UpperGun", obs_l1, u_cur, m_l1, ov1, level=level, u_low=u_low, u_high=u_high, lock_steps=16, ap_f=ap_fine_spec, ap_f_blk=ap_fine_blank, verbose=verbose)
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
    u_cur, _ = _run_lm_phase(u_cur, eval_jc, u_low, u_high, free_mask=free_j_coarse, blurs_px=(0.6,), steps_per_blur=4, init_lam=2.0, max_step=0.8)
    u_cur, ev = _run_lm_phase(u_cur, eval_jf, u_low, u_high, free_mask=free_j_fine, blurs_px=(0.0,), steps_per_blur=20, init_lam=0.5, max_step=1.0)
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
            u_alt, _ = _run_lm_phase(u_alt, eval_jc, u_low, u_high, free_mask=free_j_coarse, blurs_px=esc_blurs, steps_per_blur=6, init_lam=6.0, max_step=1.2)
            u_alt, ev_alt = _run_lm_phase(u_alt, eval_jf, u_low, u_high, free_mask=free_j_fine, blurs_px=(0.0,), steps_per_blur=18, init_lam=1.0, max_step=1.0)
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
