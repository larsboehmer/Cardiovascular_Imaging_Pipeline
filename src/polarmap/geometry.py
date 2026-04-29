"""Geometric computations for LV PET polar-map generation."""

from __future__ import annotations

import numpy as np
from nibabel.affines import apply_affine

from .types import (
    DEFAULT_APEX_BASE_PERCENTILE_CUTOFF,
    EPS,
    MIN_ANGLE_BINS,
    MIN_LONG_BINS,
    LongAxisModel,
    PolarBasis,
)


def coords_from_mask(mask: np.ndarray, affine: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    indices = np.column_stack(np.where(mask))
    if indices.size == 0:
        return indices, np.empty((0, 3), dtype=np.float64)
    world = apply_affine(affine, indices)
    return indices, world


def coords_or_none(mask: np.ndarray | None, affine: np.ndarray) -> np.ndarray | None:
    if mask is None:
        return None
    _, xyz = coords_from_mask(mask, affine)
    return xyz


def _principal_axis(points: np.ndarray) -> np.ndarray:
    if points.shape[0] < 3:
        raise ValueError("Not enough points to estimate LV long axis.")
    centered = points - points.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    axis = vh[0].astype(np.float64)
    norm = np.linalg.norm(axis)
    if norm < EPS:
        raise ValueError("LV long-axis estimation failed (degenerate SVD axis).")
    return axis / norm


def _radial_distances(points: np.ndarray, center: np.ndarray, axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rel = points - center[None, :]
    t = rel @ axis
    perp = rel - np.outer(t, axis)
    radius = np.linalg.norm(perp, axis=1)
    return radius, t


def estimate_long_axis(
    lv_xyz: np.ndarray,
    myo_xyz: np.ndarray,
    *,
    apex_base_percentile_cutoff: float = DEFAULT_APEX_BASE_PERCENTILE_CUTOFF,
) -> LongAxisModel:
    if not (0.0 <= apex_base_percentile_cutoff < 50.0):
        raise ValueError("--percentile-cutoff must be in [0, 50).")

    center = lv_xyz.mean(axis=0)
    axis = _principal_axis(lv_xyz)

    radius, t = _radial_distances(myo_xyz, center, axis)
    t_low = np.quantile(t, 0.10)
    t_high = np.quantile(t, 0.90)
    low_sel = t <= t_low
    high_sel = t >= t_high
    low_radius = float(np.median(radius[low_sel])) if np.any(low_sel) else float("nan")
    high_radius = float(np.median(radius[high_sel])) if np.any(high_sel) else float("nan")

    # Base tends to have a larger short-axis radius than apex.
    if np.isfinite(low_radius) and np.isfinite(high_radius) and low_radius > high_radius:
        axis = -axis
        _, t = _radial_distances(myo_xyz, center, axis)
        low_radius, high_radius = high_radius, low_radius

    if apex_base_percentile_cutoff > 0.0:
        tail = apex_base_percentile_cutoff / 100.0
        apex_t = float(np.quantile(t, tail))
        base_t = float(np.quantile(t, 1.0 - tail))
    else:
        apex_t = float(np.min(t))
        base_t = float(np.max(t))
    if base_t - apex_t < 5.0:
        raise ValueError(
            "Estimated apex-to-base span is too small. "
            "Check LV/myocardium masks and PET/CT registration."
        )

    return LongAxisModel(
        center_mm=center.astype(np.float64),
        axis_unit=axis.astype(np.float64),
        apex_t_mm=apex_t,
        base_t_mm=base_t,
        low_end_radius_mm=float(low_radius),
        high_end_radius_mm=float(high_radius),
    )


def _any_orthogonal(axis: np.ndarray) -> np.ndarray:
    probe = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(probe, axis))) > 0.9:
        probe = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    ortho = probe - axis * float(np.dot(probe, axis))
    norm = np.linalg.norm(ortho)
    if norm < EPS:
        raise ValueError("Failed to generate orthogonal direction for polar basis.")
    return ortho / norm


def build_polar_basis(
    *,
    axis: np.ndarray,
    lv_center: np.ndarray,
    rv_xyz: np.ndarray | None,
    septum_xyz: np.ndarray | None,
) -> PolarBasis:
    source = "auto"
    ref = None

    if septum_xyz is not None and septum_xyz.shape[0] > 0:
        ref = septum_xyz.mean(axis=0) - lv_center
        source = "septum"
    elif rv_xyz is not None and rv_xyz.shape[0] > 0:
        ref = rv_xyz.mean(axis=0) - lv_center
        source = "rv"

    if ref is None:
        u = _any_orthogonal(axis)
        v = np.cross(axis, u)
        return PolarBasis(u=u, v=v / np.linalg.norm(v), source=source)

    ref = ref - axis * float(np.dot(ref, axis))
    ref_norm = np.linalg.norm(ref)
    if ref_norm < EPS:
        u = _any_orthogonal(axis)
        source = f"{source}_fallback"
    else:
        u = ref / ref_norm
    v = np.cross(axis, u)
    v_norm = np.linalg.norm(v)
    if v_norm < EPS:
        raise ValueError("Failed to build angular basis for polar map.")
    return PolarBasis(u=u, v=v / v_norm, source=source)


def compute_polar_map(
    *,
    pet_data: np.ndarray,
    myo_indices: np.ndarray,
    myo_xyz: np.ndarray,
    axis_model: LongAxisModel,
    basis: PolarBasis,
    n_long: int,
    n_angle: int,
    invert_long_axis: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if n_long < MIN_LONG_BINS or n_angle < MIN_ANGLE_BINS:
        raise ValueError(
            f"Use at least --n-long {MIN_LONG_BINS} and --n-angle {MIN_ANGLE_BINS}."
        )

    values = pet_data[myo_indices[:, 0], myo_indices[:, 1], myo_indices[:, 2]].astype(np.float32)

    rel = myo_xyz - axis_model.center_mm[None, :]
    t = rel @ axis_model.axis_unit
    span = axis_model.base_t_mm - axis_model.apex_t_mm
    s = (t - axis_model.apex_t_mm) / span
    if invert_long_axis:
        s = 1.0 - s

    perp = rel - np.outer(t, axis_model.axis_unit)
    x = perp @ basis.u
    y = perp @ basis.v
    theta = np.mod(np.arctan2(y, x), 2.0 * np.pi)

    valid = np.isfinite(values) & np.isfinite(s) & np.isfinite(theta)
    valid &= s >= 0.0
    valid &= s <= 1.0
    if not np.any(valid):
        raise ValueError("No valid myocardium voxels remained for polar-map binning.")

    s_valid = s[valid]
    theta_valid = theta[valid]
    values_valid = values[valid].astype(np.float64)

    long_bin = np.minimum((s_valid * n_long).astype(np.int32), n_long - 1)
    angle_bin = np.minimum((theta_valid / (2.0 * np.pi) * n_angle).astype(np.int32), n_angle - 1)

    sums = np.zeros((n_long, n_angle), dtype=np.float64)
    counts = np.zeros((n_long, n_angle), dtype=np.int32)
    np.add.at(sums, (long_bin, angle_bin), values_valid)
    np.add.at(counts, (long_bin, angle_bin), 1)

    polar_map = np.divide(
        sums,
        counts,
        out=np.full_like(sums, np.nan),
        where=counts > 0,
    )
    return polar_map, counts, values_valid, s_valid, theta_valid
