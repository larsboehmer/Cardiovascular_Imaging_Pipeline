"""Estimate interventricular septum from myocardium, LV, and RV masks."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
from scipy import ndimage

from mask_utils import load_mask, save_mask

logger = logging.getLogger(__name__)


def split_septum(
    myocardium: np.ndarray,
    lv: np.ndarray,
    rv: np.ndarray,
    *,
    dilation_mm: float,
    voxel_sizes_mm: tuple[float, float, float],
) -> np.ndarray:
    """
    Estimate the interventricular septum as the myocardium region that is
    simultaneously close to both the left and right ventricles.

    Steps:
    1) Dilate LV and RV masks to represent "nearby" regions.
    2) Intersect myocardium with both dilated masks.
    """
    structure = ndimage.generate_binary_structure(3, 1)
    # Convert mm to voxel iterations using the smallest voxel size for safety.
    min_voxel = min(voxel_sizes_mm)
    iterations = max(1, int(round(dilation_mm / min_voxel)))
    logger.info(
        "Using dilation %.2f mm (voxel sizes=%s -> iterations=%d)",
        dilation_mm,
        voxel_sizes_mm,
        iterations,
    )
    # Expand LV/RV to include voxels that are adjacent to each ventricle.
    lv_dil = ndimage.binary_dilation(lv, structure=structure, iterations=iterations)
    rv_dil = ndimage.binary_dilation(rv, structure=structure, iterations=iterations)
    # Septum is the myocardium that is near both LV and RV.
    septum = myocardium & lv_dil & rv_dil
    return septum


def split_septum_file(
    myocardium_mask: Path,
    lv_mask: Path,
    rv_mask: Path,
    output_dir: Path,
    *,
    dilation_mm: float,
) -> None:
    """
    Convenience wrapper that loads masks, computes the septum, and writes the output.
    This keeps the CLI simple while reusing the same core logic.
    """
    myocardium, img = load_mask(myocardium_mask)
    lv, _ = load_mask(lv_mask)
    rv, _ = load_mask(rv_mask)

    output_dir.mkdir(parents=True, exist_ok=True)
    # The computation happens in voxel space; all masks must be on the same grid.
    logger.info("Computing septum mask...")
    voxel_sizes_mm = tuple(float(v) for v in img.header.get_zooms()[:3])
    septum = split_septum(
        myocardium,
        lv,
        rv,
        dilation_mm=dilation_mm,
        voxel_sizes_mm=voxel_sizes_mm,
    )
    save_mask(septum, img, output_dir / "septum.nii.gz")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Estimate septum mask from myocardium, LV, RV.")
    parser.add_argument("myocardium_mask", type=Path, help="Myocardium mask NIfTI.")
    parser.add_argument("lv_mask", type=Path, help="Left ventricle mask NIfTI.")
    parser.add_argument("rv_mask", type=Path, help="Right ventricle mask NIfTI.")
    parser.add_argument("output_dir", type=Path, help="Output directory for septum mask.")
    parser.add_argument(
        "--dilation-mm",
        type=float,
        default=1.0,
        help="Binary dilation radius in mm for LV/RV before intersection (default: 1.0).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    split_septum_file(
        args.myocardium_mask,
        args.lv_mask,
        args.rv_mask,
        args.output_dir,
        dilation_mm=args.dilation_mm,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    main()
