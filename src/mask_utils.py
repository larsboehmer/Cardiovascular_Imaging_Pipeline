"""Shared utilities for mask-based processing."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, Tuple

import nibabel as nib
import numpy as np
from scipy import ndimage

logger = logging.getLogger(__name__)


def load_mask(path: Path) -> tuple[np.ndarray, nib.Nifti1Image]:
    img = nib.load(str(path))
    data = img.get_fdata(dtype=np.float32)
    mask = data > 0.5
    logger.info("Loaded mask %s (shape=%s)", path, mask.shape)
    return mask, img


def save_mask(mask: np.ndarray, ref_img: nib.Nifti1Image, path: Path) -> None:
    out = nib.Nifti1Image(mask.astype(np.uint8), ref_img.affine, ref_img.header)
    nib.save(out, str(path))
    logger.info("Saved %s (voxels=%d)", path.name, int(mask.sum()))


def iter_slices(mask: np.ndarray, axis: int) -> Iterable[Tuple[int, np.ndarray]]:
    for idx in range(mask.shape[axis]):
        slc = np.take(mask, idx, axis=axis)
        yield idx, slc


def label_components_2d(slice_mask: np.ndarray) -> tuple[np.ndarray, int]:
    labeled, n = ndimage.label(slice_mask.astype(np.uint8))
    return labeled, n


def component_centroid(mask: np.ndarray) -> tuple[float, float]:
    coords = np.column_stack(np.where(mask))
    if coords.size == 0:
        return (float("nan"), float("nan"))
    return (float(coords[:, 0].mean()), float(coords[:, 1].mean()))
