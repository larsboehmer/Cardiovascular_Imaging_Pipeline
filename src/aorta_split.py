"""Split an aorta mask into ascending, arch, and descending parts."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
from scipy import ndimage

from mask_utils import component_centroid, iter_slices, label_components_2d, load_mask, save_mask

logger = logging.getLogger(__name__)


def _choose_transition_slice_by_components(
    mask: np.ndarray,
    axis: int,
    *,
    min_components: int = 2,
    downsample: int = 2,
    closing_iterations: int = 1,
    structure: np.ndarray | None = None,
    from_top: bool = True,
) -> int | None:
    """Find the first slice where components change 1 -> 2 (top-down) or 2 -> 1 (bottom-up)."""
    indices = range(mask.shape[axis] - 1, -1, -1) if from_top else range(mask.shape[axis])
    seen_single = False
    for idx in indices:
        slc = np.take(mask, idx, axis=axis)
        if slc.sum() == 0:
            continue
        if closing_iterations > 0:
            slc = ndimage.binary_closing(slc, structure=structure, iterations=closing_iterations)
        if downsample > 1:
            slc = slc[::downsample, ::downsample]
        _, n = label_components_2d(slc)
        if from_top:
            if n == 1:
                seen_single = True
            if seen_single and n >= min_components:
                logger.info("Component transition detected at slice %d", idx)
                return idx
        else:
            if n >= min_components:
                seen_single = True
            if seen_single and n == 1:
                logger.info("Component transition detected at slice %d", idx)
                return idx
    logger.warning("No component transition found along axis %d", axis)
    return None


def split_aorta(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    axis = 2
    arch_band = 3
    ascending_axis = 1
    closing_iterations = 1
    structure = ndimage.generate_binary_structure(2, 1)

    # Crop to the bounding box (based on the original mask) to reduce per-slice work.
    coords = np.column_stack(np.where(mask))
    if coords.size == 0:
        raise ValueError("Aorta mask is empty.")
    min_coords = coords.min(axis=0)
    max_coords = coords.max(axis=0)
    crop_slices = tuple(slice(min_coords[i], max_coords[i] + 1) for i in range(mask.ndim))
    cropped = mask[crop_slices]
    logger.info("Bounding box crop: shape=%s", cropped.shape)

    transition = _choose_transition_slice_by_components(
        cropped,
        axis,
        downsample=1,
        closing_iterations=closing_iterations,
        structure=structure,
        from_top=True,
    )

    if transition is None:
        raise ValueError("Could not determine arch transition slice.")

    transition_full = int(min_coords[axis] + transition)
    arch_start_crop = max(0, transition - arch_band)
    arch_start = int(min_coords[axis] + arch_start_crop)
    logger.info("Arch starts at slice %d (transition=%d)", arch_start, transition_full)

    asc = np.zeros_like(mask, dtype=bool)
    desc = np.zeros_like(mask, dtype=bool)
    arch = np.zeros_like(mask, dtype=bool)

    # Work on cropped views for speed.
    asc_crop = asc[crop_slices]
    desc_crop = desc[crop_slices]
    arch_crop = arch[crop_slices]

    # Arch is everything above arch_start within the cropped region.
    arch_slicer = [slice(None)] * cropped.ndim
    arch_slicer[axis] = slice(arch_start_crop, cropped.shape[axis])
    # Use the original mask for the final arch so we don't grow the mask.
    arch_crop[tuple(arch_slicer)] = cropped[tuple(arch_slicer)]

    # Determine left/right split based on the arch centroid at the transition slice.
    arch_slice = np.take(cropped, transition, axis=axis)
    arch_centroid = component_centroid(arch_slice)
    logger.info("Arch centroid at slice %d: %s", transition_full, arch_centroid)

    # Per-slice labeling only below the arch start, within the cropped bbox.
    # Seed split line from the first slice (bottom-up) that has >=2 components
    # on the ORIGINAL mask. This avoids closing merging the two branches at the bottom.
    split_line_seed: float | None = None
    for idx in range(0, arch_start_crop):
        slc_original = np.take(cropped, idx, axis=axis)
        if slc_original.sum() == 0:
            continue
        labeled_orig, n_orig = label_components_2d(slc_original)
        if n_orig >= 2:
            centroids = []
            for label_id in range(1, n_orig + 1):
                comp = labeled_orig == label_id
                centroid = component_centroid(comp)
                if not np.isnan(centroid[ascending_axis]):
                    centroids.append(centroid[ascending_axis])
            if len(centroids) >= 2:
                centroids_sorted = sorted(centroids)
                split_line_seed = float((centroids_sorted[0] + centroids_sorted[-1]) / 2.0)
                logger.info(
                    "Seed split line at %.3f from slice %d (orig components=%d)",
                    split_line_seed,
                    idx,
                    n_orig,
                )
            break
    for idx in range(0, arch_start_crop):
        if idx % 50 == 0:
            logger.info("Processing slice %d/%d (cropped)", idx + 1, cropped.shape[axis])
        slc_original = np.take(cropped, idx, axis=axis)
        if slc_original.sum() == 0:
            continue
        slc_closed = (
            ndimage.binary_closing(slc_original, structure=structure, iterations=closing_iterations)
            if closing_iterations > 0
            else slc_original
        )
        labeled, n = label_components_2d(slc_closed)
        if n < 2:
            labeled_orig, n_orig = label_components_2d(slc_original)
            if n_orig >= 2:
                labeled, n = labeled_orig, n_orig
        if n >= 2:
            # Assign components based on a per-slice split line (midpoint of component centroids).
            asc_slice = np.zeros_like(slc_closed, dtype=bool)
            desc_slice = np.zeros_like(slc_closed, dtype=bool)
            centroids = []
            comps = []
            for label_id in range(1, n + 1):
                comp = labeled == label_id
                # Restrict to original mask to avoid growth from closing.
                comp = comp & slc_original
                centroid = component_centroid(comp)
                if np.isnan(centroid[ascending_axis]):
                    continue
                centroids.append(centroid[ascending_axis])
                comps.append((centroid[ascending_axis], comp))

            if len(centroids) >= 2:
                centroids_sorted = sorted(centroids)
                split_line = float((centroids_sorted[0] + centroids_sorted[-1]) / 2.0)
            else:
                split_line = split_line_seed or arch_centroid[ascending_axis]

            for centroid_axis, comp in comps:
                if centroid_axis <= split_line:
                    desc_slice |= comp
                else:
                    asc_slice |= comp
        elif n == 1:
            single_mask = labeled > 0
            single_mask = single_mask & slc_original
            # If only one component exists below the arch, label it as descending.
            desc_slice = single_mask
            asc_slice = np.zeros_like(single_mask, dtype=bool)

        else:
            continue

        asc_crop[(slice(None),) * axis + (idx,)] = asc_slice
        desc_crop[(slice(None),) * axis + (idx,)] = desc_slice

    return asc, arch, desc, transition_full


def split_aorta_file(aorta_mask: Path, output_dir: Path) -> int:
    mask, img = load_mask(aorta_mask)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Splitting aorta...")
    asc, arch, desc, transition = split_aorta(mask)
    save_mask(asc, img, output_dir / "aorta_ascending.nii.gz")
    save_mask(arch, img, output_dir / "aorta_arch.nii.gz")
    save_mask(desc, img, output_dir / "aorta_descending.nii.gz")
    logger.info("Saved masks to %s", output_dir)
    return transition


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split aorta into ascending, arch, descending.")
    parser.add_argument("aorta_mask", type=Path, help="Binary aorta mask NIfTI.")
    parser.add_argument("output_dir", type=Path, help="Output directory for split masks.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    transition = split_aorta_file(args.aorta_mask, args.output_dir)
    logger.info("Transition slice: %d", transition)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    main()
