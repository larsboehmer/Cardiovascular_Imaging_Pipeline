"""Compute and apply metric updates for the preprocessing pipeline."""

from __future__ import annotations

import logging
from pathlib import Path

import nibabel as nib
import numpy as np

from metric_utils import (
    append_csv_row,
    heart_threshold as heart_threshold_fn,
    mask_native_volume,
    mask_to_pet_grid,
    metabolic_activity,
    metabolic_volume,
    svc_threshold,
)

logger = logging.getLogger(__name__)


def apply_metrics(
    *,
    run_dir: Path,
    pet_img: nib.Nifti1Image,
    pet_data: np.ndarray,
    csv_path: Path,
    ct_id_path: str,
    case_metadata: dict[str, str] | None = None,
) -> None:
    """Compute metrics from masks in run_dir and update the CSV row for ct_id_path."""
    updates: dict[str, str] = {
        "Run ID": run_dir.name,
        "Run dir": str(run_dir),
    }

    if case_metadata:
        for key, value in case_metadata.items():
            if not isinstance(key, str):
                continue
            if key in updates:
                continue
            updates[key] = value.strip() if isinstance(value, str) else str(value)

    aorta_split_dir = run_dir / "aorta_split"
    septum_dir = run_dir / "septum_split"
    chamber_shell_dir = run_dir / "chamber_shells"
    svc_core_dir = run_dir / "svc_core"

    aorta_asc = aorta_split_dir / "aorta_ascending.nii.gz"
    aorta_arch = aorta_split_dir / "aorta_arch.nii.gz"
    aorta_desc = aorta_split_dir / "aorta_descending.nii.gz"
    septum_mask = septum_dir / "septum.nii.gz"
    svc_core_mask = svc_core_dir / "superior_vena_cava_inner_2mm.nii.gz"
    heart_mask_path = run_dir / "total_task" / "heart.nii.gz"

    base_targets = {
        "myocardium": run_dir / "heart_myocardium.nii.gz",
        "LV": chamber_shell_dir / "lv_shell.nii.gz",
        "RV": chamber_shell_dir / "rv_shell.nii.gz",
        "LA": chamber_shell_dir / "la_shell.nii.gz",
        "RA": chamber_shell_dir / "ra_shell.nii.gz",
        "heart": heart_mask_path,
        "septum": septum_mask,
        "aorta ascendens": aorta_asc,
        "aortic arch": aorta_arch,
        "aorta descendens": aorta_desc,
    }

    zooms = pet_img.header.get_zooms()[:3]
    pet_voxel_volume = float(zooms[0] * zooms[1] * zooms[2])
    native_volume_cache: dict[Path, float] = {}
    pet_mask_cache: dict[Path, np.ndarray] = {}
    heart_mask = None

    def _mask_native_volume(mask_path: Path) -> float:
        if mask_path not in native_volume_cache:
            native_volume_cache[mask_path] = mask_native_volume(mask_path)
        return native_volume_cache[mask_path]

    def _mask_pet(mask_path: Path) -> np.ndarray:
        if mask_path not in pet_mask_cache:
            if heart_mask is not None and mask_path == heart_mask_path:
                pet_mask_cache[mask_path] = heart_mask
            else:
                pet_mask_cache[mask_path] = mask_to_pet_grid(mask_path, pet_img)
        return pet_mask_cache[mask_path]

    def _mask_stats(mask: np.ndarray) -> tuple[float, float, float]:
        voxel_count = int(mask.sum())
        volume_mm3 = voxel_count * pet_voxel_volume
        if voxel_count == 0:
            return volume_mm3, float("nan"), float("nan")
        masked_values = pet_data[mask]
        return volume_mm3, float(masked_values.mean()), float(masked_values.max())

    # Metabolic volume/activity (SVC) for available structures.
    svc_mask = None
    svc_threshold_value = None
    if svc_core_mask.exists():
        svc_mask = _mask_pet(svc_core_mask)
        svc_threshold_value = svc_threshold(pet_data, svc_mask)
        _, svc_mean, svc_max = _mask_stats(svc_mask)
        updates["Volume SVC"] = f"{_mask_native_volume(svc_core_mask):.6f}"
        updates["SUVmean SVC"] = f"{svc_mean:.6f}" if svc_mean == svc_mean else ""
        updates["SUVmax SVC"] = f"{svc_max:.6f}" if svc_max == svc_max else ""
    else:
        logger.warning("Missing SVC core mask; skipping SVC metrics.")

    # Metabolic volume/activity (heart) for available structures.
    heart_threshold_value = None
    if heart_mask_path.exists():
        heart_mask = _mask_pet(heart_mask_path)
        heart_threshold_value = heart_threshold_fn(pet_data, heart_mask)
    else:
        logger.warning("Missing heart mask; skipping heart metabolic metrics.")

    for label, mask_path in base_targets.items():
        if not mask_path.exists():
            continue
        if heart_mask is not None and mask_path == heart_mask_path:
            target_mask = heart_mask
        else:
            target_mask = _mask_pet(mask_path)

        updates[f"Volume {label}"] = f"{_mask_native_volume(mask_path):.6f}"

        _, mean, mx = _mask_stats(target_mask)
        updates[f"SUVmean {label}"] = f"{mean:.6f}" if mean == mean else ""
        updates[f"SUVmax {label}"] = f"{mx:.6f}" if mx == mx else ""

        if svc_threshold_value is not None:
            mv_svc = metabolic_volume(pet_data, pet_img, target_mask, svc_threshold_value)
            ma_svc = metabolic_activity(pet_data, pet_img, target_mask, svc_threshold_value)
            updates[f"Metabolic volume (SVC) {label}"] = f"{mv_svc:.6f}"
            updates[f"Metabolic activity (SVC) {label}"] = f"{ma_svc:.6f}"

        if heart_threshold_value is not None:
            mv_heart = metabolic_volume(pet_data, pet_img, target_mask, heart_threshold_value)
            ma_heart = metabolic_activity(pet_data, pet_img, target_mask, heart_threshold_value)
            updates[f"Metabolic volume (heart) {label}"] = f"{mv_heart:.6f}"
            updates[f"Metabolic activity (heart) {label}"] = f"{ma_heart:.6f}"

    append_csv_row(csv_path, ct_id_path, updates)
