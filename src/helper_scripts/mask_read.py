"""Read basic geometry and intensity info from a mask NIfTI file."""

from __future__ import annotations

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Print a compact mask summary from a NIfTI file."
    )
    parser.add_argument(
        "mask_path",
        type=Path,
        help="Path to a mask NIfTI file.",
    )
    parser.add_argument(
        "--all-header",
        action="store_true",
        help="Print all NIfTI header fields (verbose).",
    )
    return parser.parse_args()


def _safe_float(value: float | int | str | None, precision: int = 6) -> str:
    try:
        return f"{float(value):.{precision}f}"
    except (TypeError, ValueError):
        return "n/a"


def main() -> None:
    args = parse_args()
    mask_path = args.mask_path.expanduser()
    if not mask_path.exists():
        raise FileNotFoundError(f"Mask file not found: {mask_path}")
    if not mask_path.is_file():
        raise FileNotFoundError(f"Not a file: {mask_path}")

    img = nib.load(str(mask_path))
    data = img.get_fdata(dtype=np.float32)
    mask = data > 0.5

    zooms = img.header.get_zooms()
    zoom3 = zooms[:3] if len(zooms) >= 3 else tuple(zooms)
    while len(zoom3) < 3:
        zoom3 = (*zoom3, 1.0)

    voxel_volume = float(np.prod(zoom3))
    voxel_count = int(mask.sum())
    shape = tuple(img.shape[:3]) if len(img.shape) >= 3 else tuple(img.shape)
    spacing = f"{_safe_float(zoom3[0])} x {_safe_float(zoom3[1])} x {_safe_float(zoom3[2])}"
    volume_mm3 = voxel_count * voxel_volume

    print(f"Mask: {mask_path}")
    print(f"Shape: {shape}")
    print(f"Dimensions (zooms): {spacing} mm")
    print(f"Voxel volume: {_safe_float(voxel_volume)} mm^3")
    print(f"Voxel count (>0.5): {voxel_count}")
    print(f"Mask volume: {_safe_float(volume_mm3)} mm^3")
    print(f"Data dtype: {data.dtype}")
    try:
        sform_code = int(img.header["sform_code"])
        qform_code = int(img.header["qform_code"])
    except Exception:
        sform_code = "n/a"
        qform_code = "n/a"
    print(f"Sform code: {sform_code}")
    print(f"Qform code: {qform_code}")
    print(f"Affine[:3, :3]:")
    print(img.affine[:3, :3])
    print(f"Affine translation: {img.affine[:3, 3]}")

    if args.all_header:
        print("")
        print("Header fields:")
        for key, value in img.header.items():
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
