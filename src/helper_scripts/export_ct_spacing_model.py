"""Export CT spacings and manufacturer model metadata for every discovered case."""

from __future__ import annotations

import argparse
import csv
import logging
import os
from pathlib import Path
from statistics import mean

from _bootstrap import ensure_src_on_path

ensure_src_on_path()

from case_discovery import discover_ct_pet_cases
from pydicom import dcmread


logger = logging.getLogger(__name__)

NULL_VALUE = "NULL"

CSV_COLUMNS = [
    "CaseDir",
    "CTDir",
    "StudyInstanceUID",
    "CTSeriesInstanceUID",
    "Manufacturer",
    "ManufacturerModelName",
    "PixelSpacing",
    "SliceThickness",
    "SpacingBetweenSlices",
    "ComputedSliceSpacing",
    "ConvolutionKernel",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect per-case CT spacing metadata and manufacturer model info."
    )
    parser.add_argument("--root", required=True, type=Path, help="Root folder containing CT/PET cases.")
    parser.add_argument(
        "--out-csv",
        required=True,
        type=Path,
        help="Output CSV path.",
    )
    parser.add_argument(
        "--prefer-latest",
        action="store_true",
        help="Prefer latest series if multiple CT candidates exist.",
    )
    return parser.parse_args()


def _to_csv_value(raw_value: object | None) -> str:
    if raw_value is None:
        return NULL_VALUE
    text = str(raw_value).strip()
    if not text or text.lower() in {"none", "nan"}:
        return NULL_VALUE
    return text


def _first_readable_dicom(folder: Path) -> Path | None:
    if not folder.exists():
        return None
    for dirpath, _dirnames, filenames in os.walk(folder):
        for filename in sorted(filenames):
            candidate = Path(dirpath) / filename
            if not candidate.is_file():
                continue
            try:
                dcmread(str(candidate), stop_before_pixels=True)
            except Exception:
                continue
            return candidate
    return None


def _all_dicom_files(folder: Path) -> list[Path]:
    files: list[Path] = []
    if not folder.exists():
        return files
    for dirpath, _dirnames, filenames in os.walk(folder):
        for filename in sorted(filenames):
            candidate = Path(dirpath) / filename
            if not candidate.is_file():
                continue
            try:
                dcmread(str(candidate), stop_before_pixels=True)
            except Exception:
                continue
            files.append(candidate)
    return files


def _safe_float(value: object) -> str:
    try:
        return f"{float(value):.6f}"
    except (TypeError, ValueError):
        return NULL_VALUE


def _compute_series_spacing(files: list[Path]) -> str:
    if not files:
        return NULL_VALUE
    datasets = [dcmread(str(path), stop_before_pixels=True) for path in files]
    first = datasets[0]
    iop = getattr(first, "ImageOrientationPatient", None)
    if iop is None or len(iop) < 6:
        return _to_csv_value(getattr(first, "SpacingBetweenSlices", NULL_VALUE))

    try:
        row = [float(x) for x in iop[:3]]
        col = [float(x) for x in iop[3:6]]
        slice_dir = (
            row[1] * col[2] - row[2] * col[1],
            row[2] * col[0] - row[0] * col[2],
            row[0] * col[1] - row[1] * col[0],
        )

        distances: list[float] = []
        for ds in datasets:
            ipp = getattr(ds, "ImagePositionPatient", None)
            if ipp is None:
                continue
            distances.append(float(ipp[0]) * slice_dir[0] + float(ipp[1]) * slice_dir[1] + float(ipp[2]) * slice_dir[2])

        if len(distances) < 2:
            return _to_csv_value(getattr(first, "SpacingBetweenSlices", NULL_VALUE))

        distances = sorted(distances)
        deltas = [b - a for a, b in zip(distances[:-1], distances[1:])]
        deltas = [d for d in deltas if d != 0]
        if not deltas:
            return _to_csv_value(getattr(first, "SpacingBetweenSlices", NULL_VALUE))
        return _safe_float(mean(deltas))
    except Exception:
        return _to_csv_value(getattr(first, "SpacingBetweenSlices", NULL_VALUE))


def _collect_ct_row(case, prefer_latest: bool) -> dict[str, str]:
    ct_dicom = _first_readable_dicom(case.ct_dir)
    ct_files = _all_dicom_files(case.ct_dir) if ct_dicom is not None else []
    if prefer_latest and ct_files:
        ct_files = ct_files[-1:]
    row = {
        "CaseDir": str(case.case_dir),
        "CTDir": str(case.ct_dir),
        "StudyInstanceUID": _to_csv_value(case.study_uid),
        "CTSeriesInstanceUID": _to_csv_value(case.ct_series_uid),
        "Manufacturer": NULL_VALUE,
        "ManufacturerModelName": NULL_VALUE,
        "PixelSpacing": NULL_VALUE,
        "SliceThickness": NULL_VALUE,
        "SpacingBetweenSlices": NULL_VALUE,
        "ComputedSliceSpacing": NULL_VALUE,
        "ConvolutionKernel": NULL_VALUE,
    }

    if ct_dicom is None:
        return row

    try:
        ds = dcmread(str(ct_dicom), stop_before_pixels=True)
        row["Manufacturer"] = _to_csv_value(getattr(ds, "Manufacturer", None))
        row["ManufacturerModelName"] = _to_csv_value(getattr(ds, "ManufacturerModelName", None))
        row["ConvolutionKernel"] = _to_csv_value(getattr(ds, "ConvolutionKernel", None))
        row["SliceThickness"] = _to_csv_value(getattr(ds, "SliceThickness", None))
        row["SpacingBetweenSlices"] = _to_csv_value(getattr(ds, "SpacingBetweenSlices", None))
        pixel_spacing = getattr(ds, "PixelSpacing", None)
        if pixel_spacing is not None and len(pixel_spacing) >= 2:
            row["PixelSpacing"] = f"{_safe_float(pixel_spacing[0])}x{_safe_float(pixel_spacing[1])}"
        row["ComputedSliceSpacing"] = _compute_series_spacing(ct_files)
    except Exception as exc:
        logger.warning("Failed reading metadata from %s: %s", ct_dicom, exc)

    return row


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    out_csv = args.out_csv.resolve()
    if not root.exists():
        raise FileNotFoundError(f"Root folder not found: {root}")

    cases = discover_ct_pet_cases(root)
    logger.info("Detected %d case(s) under %s", len(cases), root)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for case in cases:
            writer.writerow(_collect_ct_row(case, args.prefer_latest))

    logger.info("Wrote %d case(s) to %s", len(cases), out_csv)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    main()
