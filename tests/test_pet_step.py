"""Isolated PET conversion test to debug hangs without running CT segmentation."""

from __future__ import annotations

import argparse
import logging
from datetime import datetime
from pathlib import Path

from ts_dicom_pipeline import (
    _is_nifti,
    _prepare_single_series_input,
    convert_pet_dicom_to_suv_nifti,
)


logger = logging.getLogger(__name__)


def _trace(path: Path, message: str) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"{timestamp} | {message}\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Isolated PET conversion test.")
    parser.add_argument("--pet", required=True, type=Path, help="PET DICOM directory or NIfTI.")
    parser.add_argument("--out", required=True, type=Path, help="Output directory for test artifacts.")
    parser.add_argument(
        "--skip-cleanup",
        action="store_true",
        help="Skip TemporaryDirectory cleanup (useful to test hanging cleanup).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    trace_path = args.out / "pet_step_trace.txt"

    _trace(trace_path, "PET_TEST_START")
    pet_source = args.pet
    temp_series_dir = None

    if _is_nifti(pet_source):
        _trace(trace_path, "INPUT_IS_NIFTI")
        pet_nifti = pet_source
    else:
        pet_input_path = pet_source
        if pet_source.is_dir():
            _trace(trace_path, "PREPARE_SERIES_START")
            pet_input_path, temp_series_dir = _prepare_single_series_input(pet_source)
            _trace(trace_path, "PREPARE_SERIES_DONE")
        _trace(trace_path, "CONVERT_START")
        pet_nifti = convert_pet_dicom_to_suv_nifti(pet_input_path, args.out / "pet_nifti_test")
        _trace(trace_path, "CONVERT_DONE")

    logger.info("PET NIfTI: %s", pet_nifti)
    _trace(trace_path, "LOGGED_PET")

    if temp_series_dir is not None:
        if args.skip_cleanup:
            _trace(trace_path, "CLEANUP_SKIPPED")
        else:
            _trace(trace_path, "CLEANUP_START")
            temp_series_dir.cleanup()
            _trace(trace_path, "CLEANUP_DONE")

    _trace(trace_path, "PET_TEST_DONE")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    main()
