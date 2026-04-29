"""Compare an original mask to a slice-wise closed version to check growth."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
from scipy import ndimage

from _bootstrap import ensure_src_on_path

ensure_src_on_path()

from mask_utils import load_mask, save_mask


logger = logging.getLogger(__name__)


def _apply_slice_closing(
    mask: np.ndarray,
    axis: int,
    iterations: int,
    structure_radius: int,
) -> np.ndarray:
    if iterations <= 0:
        return mask.copy()

    structure = ndimage.generate_binary_structure(2, 1)
    if structure_radius > 1:
        structure = ndimage.iterate_structure(structure, structure_radius)

    closed = np.zeros_like(mask, dtype=bool)
    total = mask.shape[axis]
    for idx in range(total):
        if idx % 50 == 0:
            logger.info("Closing slice %d/%d", idx + 1, total)
        slc = np.take(mask, idx, axis=axis)
        closed_slice = ndimage.binary_closing(slc, structure=structure, iterations=iterations)
        slicer = [slice(None)] * mask.ndim
        slicer[axis] = idx
        closed[tuple(slicer)] = closed_slice
    return closed


def compare_masks(original: np.ndarray, closed: np.ndarray) -> dict[str, int]:
    overlap = np.logical_and(original, closed).sum()
    added = np.logical_and(~original, closed).sum()
    removed = np.logical_and(original, ~closed).sum()
    return {
        "original_voxels": int(original.sum()),
        "closed_voxels": int(closed.sum()),
        "overlap_voxels": int(overlap),
        "added_voxels": int(added),
        "removed_voxels": int(removed),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare original mask vs slice-wise closed mask.")
    parser.add_argument("mask", type=Path, help="Path to the input mask (NIfTI).")
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory for comparison masks.",
    )
    parser.add_argument(
        "--axis",
        type=int,
        default=2,
        help="Axis to slice over for closing (default: 2).",
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=1,
        help="Binary closing iterations per slice.",
    )
    parser.add_argument(
        "--structure-radius",
        type=int,
        default=1,
        help="Radius for the 2D structuring element.",
    )
    parser.add_argument(
        "--save-closed",
        action="store_true",
        help="Save the closed mask to disk.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    mask, ref_img = load_mask(args.mask)
    args.out.mkdir(parents=True, exist_ok=True)

    closed = _apply_slice_closing(mask, args.axis, args.iterations, args.structure_radius)
    stats = compare_masks(mask, closed)

    logger.info("Original voxels: %d", stats["original_voxels"])
    logger.info("Closed voxels:   %d", stats["closed_voxels"])
    logger.info("Overlap voxels:  %d", stats["overlap_voxels"])
    logger.info("Added voxels:    %d", stats["added_voxels"])
    logger.info("Removed voxels:  %d", stats["removed_voxels"])

    added_mask = np.logical_and(~mask, closed)
    removed_mask = np.logical_and(mask, ~closed)

    save_mask(added_mask, ref_img, args.out / "closed_added.nii.gz")
    save_mask(removed_mask, ref_img, args.out / "closed_removed.nii.gz")

    if args.save_closed:
        save_mask(closed, ref_img, args.out / "closed_mask.nii.gz")


if __name__ == "__main__":
    main()
