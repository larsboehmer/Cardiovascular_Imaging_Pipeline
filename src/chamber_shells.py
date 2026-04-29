"""Create per-chamber outer shells in mm for LV/RV/LA/RA masks."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
from scipy import ndimage

from mask_utils import load_mask, save_mask

logger = logging.getLogger(__name__)


def _crop_margin_voxels(dilation_mm: float, voxel_sizes_mm: tuple[float, float, float]) -> tuple[int, int, int]:
    return tuple(max(2, int(np.ceil(dilation_mm / max(v, 1e-6))) + 2) for v in voxel_sizes_mm)


def _make_shell(mask: np.ndarray, *, dilation_mm: float, voxel_sizes_mm: tuple[float, float, float]) -> np.ndarray:
    logger.info("Shell dilation %.2f mm (voxel sizes=%s)", dilation_mm, voxel_sizes_mm)
    coords = np.column_stack(np.where(mask))
    if coords.size == 0:
        return np.zeros_like(mask, dtype=bool)

    min_coords = coords.min(axis=0)
    max_coords = coords.max(axis=0)

    pad = np.array(_crop_margin_voxels(dilation_mm, voxel_sizes_mm), dtype=int)
    min_coords = np.maximum(min_coords - pad, 0)
    max_coords = np.minimum(max_coords + pad, np.array(mask.shape) - 1)
    crop_slices = tuple(slice(min_coords[i], max_coords[i] + 1) for i in range(mask.ndim))

    cropped = mask[crop_slices]
    cropped_shape = np.array(cropped.shape)
    if np.any(cropped_shape <= 1):
        return np.zeros_like(mask, dtype=bool)

    # Use distance transform in physical space (mm) for anisotropic volumes.
    # Shell = voxels outside mask with distance to mask <= target shell thickness.
    background_distance_mm = ndimage.distance_transform_edt(~cropped, sampling=voxel_sizes_mm)
    shell_cropped = np.logical_and(~cropped, background_distance_mm <= dilation_mm)

    shell = np.zeros_like(mask, dtype=bool)
    shell[crop_slices] = shell_cropped
    return shell


def create_chamber_shells(
    lv_mask: Path,
    rv_mask: Path,
    la_mask: Path,
    ra_mask: Path,
    output_dir: Path,
    *,
    dilation_mm: float,
) -> None:
    lv, ref_img = load_mask(lv_mask)
    rv, _ = load_mask(rv_mask)
    la, _ = load_mask(la_mask)
    ra, _ = load_mask(ra_mask)

    output_dir.mkdir(parents=True, exist_ok=True)
    voxel_sizes_mm = tuple(float(v) for v in ref_img.header.get_zooms()[:3])

    shells = {
        "lv": _make_shell(lv, dilation_mm=dilation_mm, voxel_sizes_mm=voxel_sizes_mm),
        "rv": _make_shell(rv, dilation_mm=dilation_mm, voxel_sizes_mm=voxel_sizes_mm),
        "la": _make_shell(la, dilation_mm=dilation_mm, voxel_sizes_mm=voxel_sizes_mm),
        "ra": _make_shell(ra, dilation_mm=dilation_mm, voxel_sizes_mm=voxel_sizes_mm),
    }

    for key, shell in shells.items():
        save_mask(shell, ref_img, output_dir / f"{key}_shell.nii.gz")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create 5mm shells around LV/RV/LA/RA masks.")
    parser.add_argument("lv_mask", type=Path, help="Left ventricle mask NIfTI.")
    parser.add_argument("rv_mask", type=Path, help="Right ventricle mask NIfTI.")
    parser.add_argument("la_mask", type=Path, help="Left atrium mask NIfTI.")
    parser.add_argument("ra_mask", type=Path, help="Right atrium mask NIfTI.")
    parser.add_argument("output_dir", type=Path, help="Output directory for shell masks.")
    parser.add_argument(
        "--dilation-mm",
        type=float,
        default=5.0,
        help="Shell thickness in mm (default: 5.0).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    create_chamber_shells(
        args.lv_mask,
        args.rv_mask,
        args.la_mask,
        args.ra_mask,
        args.output_dir,
        dilation_mm=args.dilation_mm,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    main()
