"""Output helpers for LV PET polar-map generation."""

from __future__ import annotations

import csv
import json
import logging
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import nibabel as nib
import numpy as np

from metric_utils import mask_to_pet_grid

from .types import InputPaths, LongAxisModel, PolarBasis

logger = logging.getLogger(__name__)


def validate_aha_scale(vmin: float, vcenter: float, vmax: float, threshold: float) -> None:
    if not (vmin < vcenter < vmax):
        raise ValueError("AHA color scale must satisfy: --aha-vmin < --aha-vcenter < --aha-vmax.")
    if not (vmin <= threshold <= vmax):
        raise ValueError("AHA threshold must be inside [--aha-vmin, --aha-vmax].")


def load_masks_on_pet_grid(
    inputs: InputPaths,
    pet_img: nib.Nifti1Image,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    myo_mask = mask_to_pet_grid(inputs.myocardium_mask, pet_img)
    lv_mask = mask_to_pet_grid(inputs.lv_mask, pet_img)
    rv_mask = mask_to_pet_grid(inputs.rv_mask, pet_img) if inputs.rv_mask is not None else None
    septum_mask = mask_to_pet_grid(inputs.septum_mask, pet_img) if inputs.septum_mask is not None else None
    if not np.any(myo_mask):
        raise ValueError("Myocardium mask is empty on PET grid.")
    if not np.any(lv_mask):
        raise ValueError("LV mask is empty on PET grid.")
    return myo_mask, lv_mask, rv_mask, septum_mask


def save_polar_csv(path: Path, polar_map: np.ndarray, counts: np.ndarray) -> None:
    n_long, n_angle = polar_map.shape
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        header = ["ring_apex_to_base", "ring_voxel_count"]
        header.extend(f"deg_{int(round(i * 360.0 / n_angle)):03d}" for i in range(n_angle))
        writer.writerow(header)
        for row_idx in range(n_long):
            row_values = []
            for val in polar_map[row_idx]:
                if np.isnan(val):
                    row_values.append("")
                else:
                    row_values.append(f"{val:.6f}")
            writer.writerow([row_idx, int(counts[row_idx].sum()), *row_values])


def fill_empty_bins_nearest(polar_map: np.ndarray) -> np.ndarray:
    """Fill NaN bins from the nearest valid neighbor on the polar bin grid.

    Angle dimension wraps around (circular), radial dimension does not.
    """
    filled = np.array(polar_map, dtype=np.float64, copy=True)
    valid = np.isfinite(filled)

    if np.all(valid) or not np.any(valid):
        return filled

    n_long, n_angle = filled.shape
    source_long = np.full((n_long, n_angle), -1, dtype=np.int32)
    source_angle = np.full((n_long, n_angle), -1, dtype=np.int32)
    seen = np.zeros((n_long, n_angle), dtype=bool)

    queue: deque[tuple[int, int]] = deque()
    long_idx, angle_idx = np.where(valid)
    for li, ai in zip(long_idx.tolist(), angle_idx.tolist()):
        seen[li, ai] = True
        source_long[li, ai] = li
        source_angle[li, ai] = ai
        queue.append((li, ai))

    neighbors = (
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (-1, 1),
        (1, -1),
        (1, 1),
    )

    while queue:
        li, ai = queue.popleft()
        src_li = source_long[li, ai]
        src_ai = source_angle[li, ai]
        for d_long, d_angle in neighbors:
            n_li = li + d_long
            if n_li < 0 or n_li >= n_long:
                continue
            n_ai = (ai + d_angle) % n_angle
            if seen[n_li, n_ai]:
                continue
            seen[n_li, n_ai] = True
            source_long[n_li, n_ai] = src_li
            source_angle[n_li, n_ai] = src_ai
            queue.append((n_li, n_ai))

    missing = ~valid
    filled[missing] = filled[source_long[missing], source_angle[missing]]
    return filled


def save_polar_png(path: Path, polar_map: np.ndarray, *, fill_nearest: bool = True) -> bool:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - depends on runtime env
        logger.warning("matplotlib not available (%s). Skipping PNG export.", exc)
        return False

    n_long, n_angle = polar_map.shape
    theta_edges = np.linspace(0.0, 2.0 * np.pi, n_angle + 1)
    r_edges = np.linspace(0.0, 1.0, n_long + 1)
    n_missing = int(np.count_nonzero(~np.isfinite(polar_map)))
    if fill_nearest:
        plot_data = fill_empty_bins_nearest(polar_map)
    else:
        plot_data = polar_map
    masked = np.ma.masked_invalid(plot_data)
    if fill_nearest and n_missing > 0:
        logger.info(
            "Filled %d empty polar-map bins with nearest-neighbor values for PNG rendering.",
            n_missing,
        )

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"projection": "polar"})
    mesh = ax.pcolormesh(theta_edges, r_edges, masked, shading="auto", cmap="inferno")
    ax.set_theta_zero_location("E")
    ax.set_theta_direction(-1)
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_title("LV PET Polar Map (apex center, base outer)", va="bottom")
    cbar = fig.colorbar(mesh, ax=ax, pad=0.08, shrink=0.85)
    cbar.set_label("SUV")
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return True


def save_metadata(
    path: Path,
    *,
    input_paths: InputPaths,
    axis_model: LongAxisModel,
    basis: PolarBasis,
    n_long: int,
    n_angle: int,
    invert_long_axis: bool,
    nearest_fill: bool,
    apex_base_percentile_cutoff: float,
    aha_scale_mode: str,
    aha_mean_scale: tuple[float, float, float, float] | None,
    aha_max_scale: tuple[float, float, float, float] | None,
    aha_relative_outputs: bool,
    aha_adaptive_low_percentile: float,
    aha_adaptive_high_percentile: float,
    aha_vmin: float,
    aha_vcenter: float,
    aha_vmax: float,
    aha_threshold: float,
) -> None:
    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "pet_path": str(input_paths.pet),
        "myocardium_mask_path": str(input_paths.myocardium_mask),
        "lv_mask_path": str(input_paths.lv_mask),
        "rv_mask_path": None if input_paths.rv_mask is None else str(input_paths.rv_mask),
        "septum_mask_path": None if input_paths.septum_mask is None else str(input_paths.septum_mask),
        "n_long": n_long,
        "n_angle": n_angle,
        "invert_long_axis": invert_long_axis,
        "polar_nearest_fill": nearest_fill,
        # Backward-compatible key retained for older consumers.
        "polar_png_nearest_fill": nearest_fill,
        "apex_base_percentile_cutoff": apex_base_percentile_cutoff,
        "axis_center_world_mm": axis_model.center_mm.tolist(),
        "axis_unit_vector": axis_model.axis_unit.tolist(),
        "apex_t_mm": axis_model.apex_t_mm,
        "base_t_mm": axis_model.base_t_mm,
        "low_end_radius_mm": axis_model.low_end_radius_mm,
        "high_end_radius_mm": axis_model.high_end_radius_mm,
        "angle_reference_source": basis.source,
        "aha_scale": {
            "mode": aha_scale_mode,
            "relative_outputs": aha_relative_outputs,
            "adaptive_percentiles": {
                "low": aha_adaptive_low_percentile,
                "high": aha_adaptive_high_percentile,
            },
            "fixed_cli": {
                "vmin": aha_vmin,
                "vcenter": aha_vcenter,
                "vmax": aha_vmax,
                "threshold": aha_threshold,
            },
            "effective_suv_mean": None
            if aha_mean_scale is None
            else {
                "vmin": aha_mean_scale[0],
                "vcenter": aha_mean_scale[1],
                "vmax": aha_mean_scale[2],
                "threshold": aha_mean_scale[3],
            },
            "effective_suv_max": None
            if aha_max_scale is None
            else {
                "vmin": aha_max_scale[0],
                "vcenter": aha_max_scale[1],
                "vmax": aha_max_scale[2],
                "threshold": aha_max_scale[3],
            },
        },
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
