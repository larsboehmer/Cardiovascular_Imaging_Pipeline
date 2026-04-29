"""Create LV PET polar maps (bullseye) from myocardium and ventricle masks."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import nibabel as nib
import numpy as np

from polarmap.aha import compute_adaptive_scale, compute_aha17, write_aha_outputs
from polarmap.geometry import (
    build_polar_basis,
    compute_polar_map,
    coords_from_mask,
    coords_or_none,
    estimate_long_axis,
)
from polarmap.inputs import resolve_inputs
from polarmap.outputs import (
    fill_empty_bins_nearest,
    load_masks_on_pet_grid,
    save_metadata,
    save_polar_csv,
    save_polar_png,
    validate_aha_scale,
)
from polarmap.types import (
    DEFAULT_APEX_BASE_PERCENTILE_CUTOFF,
    DEFAULT_AHA_THRESHOLD,
    DEFAULT_AHA_VCENTER,
    DEFAULT_AHA_VMAX,
    DEFAULT_AHA_VMIN,
    DEFAULT_N_ANGLE,
    DEFAULT_N_LONG,
)

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create LV PET polar map (bullseye) from masks and PET NIfTI.")
    parser.add_argument("--run-dir", type=Path, help="Pipeline run directory (auto-resolves PET and masks).")
    parser.add_argument("--pet", type=Path, help="PET SUV NIfTI path.")
    parser.add_argument("--myocardium-mask", type=Path, help="Myocardium mask NIfTI path.")
    parser.add_argument("--lv-mask", type=Path, help="Left ventricle mask NIfTI path.")
    parser.add_argument("--rv-mask", type=Path, help="Optional right ventricle mask for angular reference.")
    parser.add_argument("--septum-mask", type=Path, help="Optional septum mask for angular reference.")
    parser.add_argument("--out", type=Path, help="Output directory (default: <run-dir>/polarmap).")
    parser.add_argument(
        "--n-long",
        type=int,
        default=DEFAULT_N_LONG,
        help=f"Number of apex-to-base bins (default: {DEFAULT_N_LONG}).",
    )
    parser.add_argument(
        "--n-angle",
        type=int,
        default=DEFAULT_N_ANGLE,
        help=f"Number of circumferential bins (default: {DEFAULT_N_ANGLE}).",
    )
    parser.add_argument(
        "--invert-long-axis",
        action="store_true",
        help="Flip apex/base mapping if radial order looks inverted.",
    )
    parser.add_argument(
        "--percentile-cutoff",
        type=float,
        default=DEFAULT_APEX_BASE_PERCENTILE_CUTOFF,
        help=(
            "Per-tail percentile cutoff for apex/base estimation. "
            "Default 5.0 means 5th/95th percentiles."
        ),
    )
    parser.add_argument(
        "--no-percentile-cutoff",
        dest="percentile_cutoff",
        action="store_const",
        const=0.0,
        help="Disable percentile cutoff and use full min/max long-axis range.",
    )
    parser.add_argument(
        "--nearest-fill",
        dest="nearest_fill",
        action="store_true",
        default=False,
        help="Fill empty polar-map bins with nearest-neighbor values for CSV/NPY/PNG export (default: disabled).",
    )
    parser.add_argument(
        "--no-nearest-fill",
        dest="nearest_fill",
        action="store_false",
        help="Disable nearest-neighbor fill for empty polar-map bins.",
    )
    parser.add_argument(
        "--aha-vmin",
        type=float,
        default=DEFAULT_AHA_VMIN,
        help="Fixed lower bound for AHA bullseye color scale (used in --aha-scale-mode fixed).",
    )
    parser.add_argument(
        "--aha-vcenter",
        type=float,
        default=DEFAULT_AHA_VCENTER,
        help="Neutral center value for AHA bullseye color scale (used in --aha-scale-mode fixed).",
    )
    parser.add_argument(
        "--aha-vmax",
        type=float,
        default=DEFAULT_AHA_VMAX,
        help="Fixed upper bound for AHA bullseye color scale (used in --aha-scale-mode fixed).",
    )
    parser.add_argument(
        "--aha-threshold",
        type=float,
        default=DEFAULT_AHA_THRESHOLD,
        help="Threshold marker shown in AHA bullseye colorbar (used in --aha-scale-mode fixed).",
    )
    parser.add_argument(
        "--aha-scale-mode",
        choices=("fixed", "adaptive", "adaptive-relative"),
        default="adaptive-relative",
        help=(
            "AHA color scaling mode: fixed=manual SUV scale, adaptive=per-case percentile scale, "
            "adaptive-relative=adaptive plus additional percent-of-case-max outputs (default)."
        ),
    )
    parser.add_argument(
        "--aha-adaptive-low-percentile",
        type=float,
        default=5.0,
        help="Lower percentile for adaptive AHA scale (default: 5.0).",
    )
    parser.add_argument(
        "--aha-adaptive-high-percentile",
        type=float,
        default=95.0,
        help="Upper percentile for adaptive AHA scale (default: 95.0).",
    )
    parser.add_argument("--no-aha", action="store_true", help="Skip AHA-17 CSV export.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not (0.0 <= args.aha_adaptive_low_percentile < args.aha_adaptive_high_percentile <= 100.0):
        raise ValueError(
            "--aha-adaptive-low-percentile and --aha-adaptive-high-percentile must satisfy "
            "0 <= low < high <= 100."
        )
    if args.aha_scale_mode == "fixed":
        validate_aha_scale(args.aha_vmin, args.aha_vcenter, args.aha_vmax, args.aha_threshold)

    inputs = resolve_inputs(args)
    pet_img = nib.load(str(inputs.pet))
    pet_data = pet_img.get_fdata(dtype=np.float32)
    myo_mask, lv_mask, rv_mask, septum_mask = load_masks_on_pet_grid(inputs, pet_img)

    myo_indices, myo_xyz = coords_from_mask(myo_mask, pet_img.affine)
    _, lv_xyz = coords_from_mask(lv_mask, pet_img.affine)
    rv_xyz = coords_or_none(rv_mask, pet_img.affine)
    septum_xyz = coords_or_none(septum_mask, pet_img.affine)

    axis_model = estimate_long_axis(
        lv_xyz,
        myo_xyz,
        apex_base_percentile_cutoff=args.percentile_cutoff,
    )
    basis = build_polar_basis(
        axis=axis_model.axis_unit,
        lv_center=axis_model.center_mm,
        rv_xyz=rv_xyz,
        septum_xyz=septum_xyz,
    )

    polar_map, counts, valid_values, valid_s, valid_theta = compute_polar_map(
        pet_data=pet_data,
        myo_indices=myo_indices,
        myo_xyz=myo_xyz,
        axis_model=axis_model,
        basis=basis,
        n_long=args.n_long,
        n_angle=args.n_angle,
        invert_long_axis=args.invert_long_axis,
    )

    n_total_bins = int(polar_map.size)
    n_empty_bins = int(np.count_nonzero(~np.isfinite(polar_map)))
    empty_ratio_percent = 100.0 * float(n_empty_bins / n_total_bins) if n_total_bins > 0 else 0.0
    logger.info(
        "Polar-map bin coverage: filled=%d/%d | empty=%d (%.2f%%)",
        n_total_bins - n_empty_bins,
        n_total_bins,
        n_empty_bins,
        empty_ratio_percent,
    )

    polar_map_for_export = polar_map
    if args.nearest_fill and n_empty_bins > 0:
        polar_map_for_export = fill_empty_bins_nearest(polar_map)
        logger.info(
            "Filled %d empty polar-map bins with nearest-neighbor values for CSV/NPY/PNG export.",
            n_empty_bins,
        )

    np.save(inputs.out_dir / "polar_map.npy", polar_map_for_export)
    save_polar_csv(inputs.out_dir / "polar_map.csv", polar_map_for_export, counts)
    png_written = save_polar_png(
        inputs.out_dir / "polar_map.png",
        polar_map_for_export,
        fill_nearest=False,
    )

    if not args.no_aha:
        aha_rows = compute_aha17(valid_values, valid_s, valid_theta)
        if args.aha_scale_mode == "fixed":
            mean_scale = (args.aha_vmin, args.aha_vcenter, args.aha_vmax, args.aha_threshold)
            max_scale = (args.aha_vmin, args.aha_vcenter, args.aha_vmax, args.aha_threshold)
        else:
            mean_scale = compute_adaptive_scale(
                aha_rows,
                "suv_mean",
                low_percentile=args.aha_adaptive_low_percentile,
                high_percentile=args.aha_adaptive_high_percentile,
            )
            max_scale = compute_adaptive_scale(
                aha_rows,
                "suv_max",
                low_percentile=args.aha_adaptive_low_percentile,
                high_percentile=args.aha_adaptive_high_percentile,
            )
        logger.info(
            (
                "AHA scale mode=%s | mean scale vmin=%.4f vcenter=%.4f vmax=%.4f | "
                "max scale vmin=%.4f vcenter=%.4f vmax=%.4f"
            ),
            args.aha_scale_mode,
            mean_scale[0],
            mean_scale[1],
            mean_scale[2],
            max_scale[0],
            max_scale[1],
            max_scale[2],
        )
        (
            aha_mean_png_written,
            aha_max_png_written,
            aha_mean_annotated_written,
            aha_max_annotated_written,
        ) = write_aha_outputs(
            out_dir=inputs.out_dir,
            aha_rows=aha_rows,
            mean_scale=mean_scale,
            max_scale=max_scale,
            write_relative_outputs=(args.aha_scale_mode == "adaptive-relative"),
        )
    else:
        mean_scale = None
        max_scale = None
        aha_mean_png_written = False
        aha_max_png_written = False
        aha_mean_annotated_written = False
        aha_max_annotated_written = False

    save_metadata(
        inputs.out_dir / "metadata.json",
        input_paths=inputs,
        axis_model=axis_model,
        basis=basis,
        n_long=args.n_long,
        n_angle=args.n_angle,
        invert_long_axis=args.invert_long_axis,
        nearest_fill=args.nearest_fill,
        apex_base_percentile_cutoff=args.percentile_cutoff,
        aha_scale_mode=args.aha_scale_mode,
        aha_mean_scale=mean_scale,
        aha_max_scale=max_scale,
        aha_relative_outputs=(args.aha_scale_mode == "adaptive-relative"),
        aha_adaptive_low_percentile=args.aha_adaptive_low_percentile,
        aha_adaptive_high_percentile=args.aha_adaptive_high_percentile,
        aha_vmin=args.aha_vmin,
        aha_vcenter=args.aha_vcenter,
        aha_vmax=args.aha_vmax,
        aha_threshold=args.aha_threshold,
    )

    logger.info("Polar map written to: %s", inputs.out_dir)
    logger.info("Files: polar_map.npy, polar_map.csv, metadata.json%s", ", polar_map.png" if png_written else "")
    if not args.no_aha:
        logger.info("AHA-17 summary: %s", inputs.out_dir / "aha17.csv")
        if aha_mean_png_written:
            logger.info("AHA-17 bullseye image (SUV mean): %s", inputs.out_dir / "aha17_bullseye_suv_mean.png")
        if aha_max_png_written:
            logger.info("AHA-17 bullseye image (SUV max): %s", inputs.out_dir / "aha17_bullseye_suv_max.png")
        if aha_mean_annotated_written:
            logger.info(
                "AHA-17 bullseye image (SUV mean, annotated): %s",
                inputs.out_dir / "aha17_bullseye_suv_mean_annotated.png",
            )
        if aha_max_annotated_written:
            logger.info(
                "AHA-17 bullseye image (SUV max, annotated): %s",
                inputs.out_dir / "aha17_bullseye_suv_max_annotated.png",
            )
        if args.aha_scale_mode == "adaptive-relative":
            logger.info("AHA-17 relative summary: %s", inputs.out_dir / "aha17_relative.csv")
            logger.info(
                "AHA-17 bullseye image (SUV mean, relative): %s",
                inputs.out_dir / "aha17_bullseye_suv_mean_relative.png",
            )
            logger.info(
                "AHA-17 bullseye image (SUV max, relative): %s",
                inputs.out_dir / "aha17_bullseye_suv_max_relative.png",
            )
            logger.info(
                "AHA-17 bullseye image (SUV mean, relative, annotated): %s",
                inputs.out_dir / "aha17_bullseye_suv_mean_relative_annotated.png",
            )
            logger.info(
                "AHA-17 bullseye image (SUV max, relative, annotated): %s",
                inputs.out_dir / "aha17_bullseye_suv_max_relative_annotated.png",
            )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    main()
