"""Create an inner SVC mask by removing the outer 2mm shell."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
from scipy import ndimage

from mask_utils import load_mask, save_mask

logger = logging.getLogger(__name__)


def _iterations_from_mm(mm: float, voxel_sizes_mm: tuple[float, float, float]) -> int:
    min_voxel = min(voxel_sizes_mm)
    return max(1, int(round(mm / min_voxel)))


def _erode_inner_core(mask: np.ndarray, *, erosion_mm: float, voxel_sizes_mm: tuple[float, float, float]) -> np.ndarray:
    structure = ndimage.generate_binary_structure(3, 1)
    iterations = _iterations_from_mm(erosion_mm, voxel_sizes_mm)
    logger.info(
        "Eroding SVC by %.2f mm (voxel sizes=%s -> iterations=%d)",
        erosion_mm,
        voxel_sizes_mm,
        iterations,
    )

    coords = np.column_stack(np.where(mask))
    if coords.size == 0:
        return np.zeros_like(mask, dtype=bool)

    min_coords = coords.min(axis=0)
    max_coords = coords.max(axis=0)
    pad = 2 * iterations
    min_coords = np.maximum(min_coords - pad, 0)
    max_coords = np.minimum(max_coords + pad, np.array(mask.shape) - 1)
    crop_slices = tuple(slice(min_coords[i], max_coords[i] + 1) for i in range(mask.ndim))

    cropped = mask[crop_slices]
    eroded = ndimage.binary_erosion(cropped, structure=structure, iterations=iterations)

    core = np.zeros_like(mask, dtype=bool)
    core[crop_slices] = eroded
    return core


def create_svc_core_mask(
    svc_mask: Path,
    output_dir: Path,
    *,
    erosion_mm: float = 2.0,
) -> Path:
    svc, img = load_mask(svc_mask)
    voxel_sizes_mm = tuple(float(v) for v in img.header.get_zooms()[:3])
    core = _erode_inner_core(svc, erosion_mm=erosion_mm, voxel_sizes_mm=voxel_sizes_mm)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "superior_vena_cava_inner_2mm.nii.gz"
    save_mask(core, img, out_path)
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create inner SVC mask by removing outer mm shell.")
    parser.add_argument("svc_mask", type=Path, help="SVC mask NIfTI.")
    parser.add_argument("output_dir", type=Path, help="Output directory.")
    parser.add_argument(
        "--erosion-mm",
        type=float,
        default=2.0,
        help="Erosion amount in mm (default: 2.0).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    create_svc_core_mask(args.svc_mask, args.output_dir, erosion_mm=args.erosion_mm)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    main()
