"""Minimal orchestration for CT/PET preprocessing, aorta split, and CSV update."""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import json
import nibabel as nib

from aorta_split import split_aorta_file
from metric_calculation import apply_metrics
from septum_split import split_septum_file
from chamber_shells import create_chamber_shells
from run_dir_resolution import list_run_dirs as _list_run_dirs
from run_dir_resolution import resolve_run_dir_after_ts as _resolve_run_dir_after_ts
from svc_core import create_svc_core_mask
logger = logging.getLogger(__name__)

# Set to False to run ts_dicom_pipeline inline (no subprocess).
USE_TS_SUBPROCESS = True


def _parse_interpolate_body_weight(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(
        "Invalid value for --interpolate-body-weight. Use one of: true, false, 1, 0, yes, no."
    )


def _trace(path: Path | None, message: str) -> None:
    if path is None:
        return
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"{timestamp} | {message}\n")


def _latest_pet_nifti(run_dir: Path) -> Path:
    pet_dir = run_dir / "pet_nifti"
    nifti_files = sorted(pet_dir.glob("*.nii*"), key=lambda p: p.stat().st_mtime)
    if not nifti_files:
        raise FileNotFoundError(f"No PET NIfTI found in {pet_dir}")
    return nifti_files[-1]


def _move_log_file_if_exists(src: Path | None, dst: Path) -> Path:
    """Move src to dst if it exists and return the destination path."""
    if src is None or not src.exists():
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() == dst.resolve():
        return dst
    src.replace(dst)
    return dst


def _delete_file_if_exists(path: Path | None) -> None:
    if path is None or not path.exists():
        return
    try:
        path.unlink()
    except OSError as exc:
        logger.warning("Could not delete file %s (%s).", path, exc)


def _combine_trace_files(trace_files: list[Path], destination: Path) -> Path:
    """Combine multiple trace files into one timeline sorted by timestamp."""
    timestamped: list[tuple[datetime, int, int, str]] = []
    untimestamped: list[tuple[int, int, str]] = []
    for file_idx, trace_file in enumerate(trace_files):
        if not trace_file.exists():
            continue
        with trace_file.open("r", encoding="utf-8", errors="replace") as handle:
            for line_idx, raw_line in enumerate(handle):
                line = raw_line.rstrip("\n")
                if not line:
                    continue
                prefix, sep, _rest = line.partition(" | ")
                if not sep:
                    untimestamped.append((file_idx, line_idx, line))
                    continue
                try:
                    ts = datetime.strptime(prefix, "%Y-%m-%d %H:%M:%S")
                except ValueError:
                    untimestamped.append((file_idx, line_idx, line))
                    continue
                timestamped.append((ts, file_idx, line_idx, line))

    timestamped.sort(key=lambda item: (item[0], item[1], item[2]))
    untimestamped.sort(key=lambda item: (item[0], item[1]))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for _ts, _file_idx, _line_idx, line in timestamped:
            handle.write(f"{line}\n")
        for _file_idx, _line_idx, line in untimestamped:
            handle.write(f"{line}\n")

    for trace_file in trace_files:
        if trace_file == destination:
            continue
        if trace_file.exists():
            trace_file.unlink()
    return destination




def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run preprocessing pipeline.")
    parser.add_argument("--ct", required=True, type=Path, help="CT DICOM directory or NIfTI.")
    parser.add_argument("--pet", required=True, type=Path, help="PET DICOM directory or NIfTI.")
    parser.add_argument("--out", required=True, type=Path, help="Output root directory.")
    parser.add_argument("--csv-path", required=True, type=Path, help="CSV file to update.")
    parser.add_argument(
        "--case-metadata-json",
        default=None,
        help="Optional JSON object with case metadata to add as CSV columns.",
    )
    parser.add_argument("--device", default="gpu", help="Device to use (gpu/cuda/cpu/auto).")
    parser.add_argument("--study-uid", default=None, help="Optional DICOM StudyInstanceUID for case filtering.")
    parser.add_argument(
        "--ct-series-uid",
        dest="ct_series_uid",
        default=None,
        help="Optional CT SeriesInstanceUID for case filtering.",
    )
    parser.add_argument(
        "--pet-series-uid",
        dest="pet_series_uid",
        default=None,
        help="Optional PET SeriesInstanceUID for case filtering.",
    )
    parser.add_argument(
        "--ts-force-exit",
        action="store_true",
        default=False,
        help=(
            "Forward --force-exit to ts_dicom_pipeline.py (fallback, default: disabled). "
            "Use if your environment still hangs at the end of TS step."
        ),
    )
    parser.add_argument(
        "--no-ts-force-exit",
        dest="ts_force_exit",
        action="store_false",
        help="Do not forward --force-exit to ts_dicom_pipeline.py (default behavior).",
    )
    parser.add_argument(
        "--global-mean-weight",
        type=float,
        default=None,
        help="Optional legacy global fallback PatientWeight used for all sexes.",
    )
    parser.add_argument(
        "--global-mean-weights",
        type=str,
        default=None,
        help="JSON mapping of fallback PatientWeight by sex, e.g. '{\"M\":80,\"F\":65,\"U\":72.5}'.",
    )
    parser.add_argument(
        "--interpolate-body-weight",
        dest="interpolate_body_weight",
        type=_parse_interpolate_body_weight,
        default=True,
        help="Use fallback body weight when PatientWeight is missing/invalid (default: true).",
    )
    parser.add_argument(
        "--polarmap",
        dest="polarmap",
        action="store_true",
        default=True,
        help="Create LV PET polar-map outputs after metrics update (default: enabled).",
    )
    parser.add_argument(
        "--no-polarmap",
        dest="polarmap",
        action="store_false",
        help="Skip LV PET polar-map generation.",
    )
    parser.add_argument(
        "--polarmap-nearest-fill",
        action="store_true",
        default=False,
        help="Enable nearest-neighbor fill for empty bins in polar-map exports (CSV/NPY/PNG, default: disabled).",
    )
    parser.add_argument(
        "--polarmap-percentile-cutoff",
        type=float,
        default=5.0,
        help="Per-tail percentile cutoff for apex/base estimation in polarmap generation (default: 5.0).",
    )
    parser.add_argument(
        "--polarmap-no-percentile-cutoff",
        dest="polarmap_percentile_cutoff",
        action="store_const",
        const=0.0,
        help="Disable apex/base percentile cutoff for polarmap generation.",
    )
    parser.add_argument(
        "--polarmap-aha-scale-mode",
        choices=("fixed", "adaptive", "adaptive-relative"),
        default="adaptive-relative",
        help=(
            "AHA color scaling mode for polarmap outputs: fixed, adaptive, or adaptive-relative "
            "(default: adaptive-relative)."
        ),
    )
    parser.add_argument(
        "--polarmap-aha-adaptive-low-percentile",
        type=float,
        default=5.0,
        help="Lower percentile for adaptive AHA scale (default: 5.0).",
    )
    parser.add_argument(
        "--polarmap-aha-adaptive-high-percentile",
        type=float,
        default=95.0,
        help="Upper percentile for adaptive AHA scale (default: 95.0).",
    )
    parser.add_argument(
        "--polarmap-aha-vmin",
        type=float,
        default=0.5,
        help="Fixed AHA vmin for --polarmap-aha-scale-mode fixed (default: 0.5).",
    )
    parser.add_argument(
        "--polarmap-aha-vcenter",
        type=float,
        default=1.0,
        help="Fixed AHA vcenter for --polarmap-aha-scale-mode fixed (default: 1.0).",
    )
    parser.add_argument(
        "--polarmap-aha-vmax",
        type=float,
        default=2.5,
        help="Fixed AHA vmax for --polarmap-aha-scale-mode fixed (default: 2.5).",
    )
    parser.add_argument(
        "--polarmap-aha-threshold",
        type=float,
        default=1.5,
        help="Fixed AHA threshold for --polarmap-aha-scale-mode fixed (default: 1.5).",
    )
    return parser.parse_args()


def _build_global_mean_weights_payload(
    single_weight: float | None,
    per_sex_weight_json: str | None,
) -> str | None:
    if per_sex_weight_json is not None and per_sex_weight_json.strip():
        return per_sex_weight_json
    if single_weight is None:
        return None
    payload = {
        "M": float(single_weight),
        "F": float(single_weight),
        "U": float(single_weight),
    }
    return json.dumps(payload)


def main() -> None:
    args = parse_args()
    if not (0.0 <= args.polarmap_percentile_cutoff < 50.0):
        raise ValueError("--polarmap-percentile-cutoff must be in [0, 50).")
    if not (
        0.0
        <= args.polarmap_aha_adaptive_low_percentile
        < args.polarmap_aha_adaptive_high_percentile
        <= 100.0
    ):
        raise ValueError(
            "--polarmap-aha-adaptive-low-percentile and --polarmap-aha-adaptive-high-percentile "
            "must satisfy 0 <= low < high <= 100."
        )
    if args.polarmap_aha_scale_mode == "fixed":
        if not (args.polarmap_aha_vmin < args.polarmap_aha_vcenter < args.polarmap_aha_vmax):
            raise ValueError(
                "Fixed AHA scale must satisfy: "
                "--polarmap-aha-vmin < --polarmap-aha-vcenter < --polarmap-aha-vmax."
            )
        if not (args.polarmap_aha_vmin <= args.polarmap_aha_threshold <= args.polarmap_aha_vmax):
            raise ValueError(
                "Fixed AHA threshold must be inside "
                "[--polarmap-aha-vmin, --polarmap-aha-vmax]."
            )
    total_steps = 7 if args.polarmap else 6
    args.out.mkdir(parents=True, exist_ok=True)

    preprocess_trace_root = args.out / "preprocess_trace.txt"
    trace_path = preprocess_trace_root
    ts_log_path_root = args.out / "ts_subprocess.log"
    run_dir_marker = args.out / "ts_run_dir_marker.txt"

    _trace(trace_path, "PREPROCESS_START")
    known_run_names = {p.name for p in _list_run_dirs(args.out)}

    logger.info("Step 1/%d: Run CT/PET mask pipeline", total_steps)
    ts_pipeline = Path(__file__).resolve().parent / "ts_dicom_pipeline.py"
    global_mean_weights_arg = _build_global_mean_weights_payload(
        single_weight=args.global_mean_weight,
        per_sex_weight_json=args.global_mean_weights,
    )
    if USE_TS_SUBPROCESS:
        _trace(trace_path, "TS_SUBPROCESS_START")
        ts_log_path_root.parent.mkdir(parents=True, exist_ok=True)
        ts_cmd = [
            sys.executable,
            str(ts_pipeline),
            "--ct",
            str(args.ct),
            "--pet",
            str(args.pet),
            "--out",
            str(args.out),
            "--device",
            str(args.device),
            "--run-dir-marker",
            str(run_dir_marker),
        ]
        if args.ts_force_exit:
            ts_cmd.append("--force-exit")
        if global_mean_weights_arg is not None:
            ts_cmd.extend(["--global-mean-weights", str(global_mean_weights_arg)])
        ts_cmd.extend(["--interpolate-body-weight", str(args.interpolate_body_weight).lower()])
        if args.study_uid is not None:
            ts_cmd.extend(["--study-uid", str(args.study_uid)])
        if args.ct_series_uid is not None:
            ts_cmd.extend(["--ct-series-uid", str(args.ct_series_uid)])
        if args.pet_series_uid is not None:
            ts_cmd.extend(["--pet-series-uid", str(args.pet_series_uid)])
        with ts_log_path_root.open("a", encoding="utf-8") as handle:
            subprocess.run(
                ts_cmd,
                check=True,
                stdout=handle,
                stderr=handle,
            )
        _trace(trace_path, "TS_SUBPROCESS_DONE")
    else:
        _trace(trace_path, "TS_INLINE_START")
        from ts_dicom_pipeline import main as ts_main

        previous_argv = sys.argv[:]
        try:
            sys.argv = [
                str(ts_pipeline),
                "--ct",
                str(args.ct),
                "--pet",
                str(args.pet),
                "--out",
                str(args.out),
                "--device",
                str(args.device),
                "--run-dir-marker",
                str(run_dir_marker),
            ]
            if global_mean_weights_arg is not None:
                sys.argv.extend(["--global-mean-weights", str(global_mean_weights_arg)])
            sys.argv.extend(["--interpolate-body-weight", str(args.interpolate_body_weight).lower()])
            if args.study_uid is not None:
                sys.argv.extend(["--study-uid", str(args.study_uid)])
            if args.ct_series_uid is not None:
                sys.argv.extend(["--ct-series-uid", str(args.ct_series_uid)])
            if args.pet_series_uid is not None:
                sys.argv.extend(["--pet-series-uid", str(args.pet_series_uid)])
            ts_main()
        finally:
            sys.argv = previous_argv
        _trace(trace_path, "TS_INLINE_DONE")

    _trace(trace_path, "FIND_RUN_DIR_START")
    run_dir = _resolve_run_dir_after_ts(args.out, known_run_names, run_dir_marker)
    logger.info("Using run directory: %s", run_dir)
    logs_dir = run_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    trace_path = _move_log_file_if_exists(preprocess_trace_root, logs_dir / "preprocess_trace.txt")
    _move_log_file_if_exists(ts_log_path_root, logs_dir / "ts_subprocess.log")
    run_dir_marker_in_logs = _move_log_file_if_exists(run_dir_marker, logs_dir / "ts_run_dir_marker.txt")
    _trace(trace_path, f"FIND_RUN_DIR_DONE {run_dir}")

    logger.info("Step 2/%d: Split aorta mask", total_steps)
    _trace(trace_path, "AORTA_SPLIT_START")
    aorta_mask = run_dir / "total_task" / "aorta.nii.gz"
    if not aorta_mask.exists():
        raise FileNotFoundError(f"Aorta mask not found at {aorta_mask}")
    aorta_split_dir = run_dir / "aorta_split"
    split_aorta_file(aorta_mask, aorta_split_dir)
    _trace(trace_path, "AORTA_SPLIT_DONE")

    logger.info("Step 3/%d: Split septum mask", total_steps)
    _trace(trace_path, "SEPTUM_SPLIT_START")
    septum_dir = run_dir / "septum_split"
    split_septum_file(
        run_dir / "heart_myocardium.nii.gz",
        run_dir / "heart_ventricle_left.nii.gz",
        run_dir / "heart_ventricle_right.nii.gz",
        septum_dir,
        dilation_mm=13.0,
    )
    _trace(trace_path, "SEPTUM_SPLIT_DONE")

    logger.info("Step 4/%d: Create chamber shells", total_steps)
    _trace(trace_path, "CHAMBER_SHELLS_START")
    chamber_shell_dir = run_dir / "chamber_shells"
    create_chamber_shells(
        lv_mask=run_dir / "heart_ventricle_left.nii.gz",
        rv_mask=run_dir / "heart_ventricle_right.nii.gz",
        la_mask=run_dir / "heart_atrium_left.nii.gz",
        ra_mask=run_dir / "heart_atrium_right.nii.gz",
        output_dir=chamber_shell_dir,
        dilation_mm=5.0,
    )
    _trace(trace_path, "CHAMBER_SHELLS_DONE")

    logger.info("Step 5/%d: Create SVC inner mask", total_steps)
    _trace(trace_path, "SVC_CORE_START")
    svc_mask = run_dir / "total_task" / "superior_vena_cava.nii.gz"
    if svc_mask.exists():
        svc_dir = run_dir / "svc_core"
        create_svc_core_mask(svc_mask, svc_dir, erosion_mm=2.0)
        _trace(trace_path, "SVC_CORE_DONE")
    else:
        logger.warning("SVC mask not found at %s; skipping SVC inner mask.", svc_mask)
        _trace(trace_path, "SVC_CORE_SKIP")

    logger.info("Step 6/%d: Update CSV with aorta/septum stats", total_steps)
    _trace(trace_path, "CSV_UPDATE_START")
    pet_nifti = _latest_pet_nifti(run_dir)
    pet_img = nib.load(str(pet_nifti))
    pet_data = pet_img.get_fdata(dtype="float32")
    case_metadata: dict[str, str] | None = None
    if args.case_metadata_json is not None:
        parsed_metadata = json.loads(args.case_metadata_json)
        if not isinstance(parsed_metadata, dict):
            raise ValueError("--case-metadata-json must decode to a JSON object.")
        case_metadata = {
            str(key): str(value) if value is not None else ""
            for key, value in parsed_metadata.items()
        }

    apply_metrics(
        run_dir=run_dir,
        pet_img=pet_img,
        pet_data=pet_data,
        csv_path=args.csv_path,
        ct_id_path=str(args.ct),
        case_metadata=case_metadata,
    )
    logger.info("CSV updated: %s", args.csv_path)
    _trace(trace_path, "CSV_UPDATE_DONE")

    if args.polarmap:
        logger.info("Step 7/%d: Create LV PET polar-map outputs", total_steps)
        _trace(trace_path, "POLARMAP_START")
        polarmap_script = Path(__file__).resolve().parent / "polarmaps.py"
        polarmap_log_path = logs_dir / "polarmap_subprocess.log"
        polarmap_cmd = [
            sys.executable,
            str(polarmap_script),
            "--run-dir",
            str(run_dir),
            "--percentile-cutoff",
            str(args.polarmap_percentile_cutoff),
            "--aha-scale-mode",
            str(args.polarmap_aha_scale_mode),
            "--aha-adaptive-low-percentile",
            str(args.polarmap_aha_adaptive_low_percentile),
            "--aha-adaptive-high-percentile",
            str(args.polarmap_aha_adaptive_high_percentile),
            "--aha-vmin",
            str(args.polarmap_aha_vmin),
            "--aha-vcenter",
            str(args.polarmap_aha_vcenter),
            "--aha-vmax",
            str(args.polarmap_aha_vmax),
            "--aha-threshold",
            str(args.polarmap_aha_threshold),
        ]
        if args.polarmap_nearest_fill:
            polarmap_cmd.append("--nearest-fill")
        else:
            polarmap_cmd.append("--no-nearest-fill")
        with polarmap_log_path.open("a", encoding="utf-8") as handle:
            subprocess.run(
                polarmap_cmd,
                check=True,
                stdout=handle,
                stderr=handle,
            )
        _trace(trace_path, "POLARMAP_DONE")
    else:
        logger.info("LV PET polar-map outputs skipped (--no-polarmap)")
        _trace(trace_path, "POLARMAP_SKIP")

    _trace(trace_path, "PREPROCESS_DONE")
    combined_trace_path = _combine_trace_files(
        [
            logs_dir / "preprocess_trace.txt",
            logs_dir / "ts_trace_pending.txt",
            logs_dir / "ts_trace.txt",
        ],
        logs_dir / "pipeline_trace.txt",
    )
    _delete_file_if_exists(run_dir_marker_in_logs)
    logger.info("Combined trace written to %s", combined_trace_path)


if __name__ == "__main__":
    print("Starting preprocessing pipeline...")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    main()
