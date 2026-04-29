"""Export selected DICOM metadata for all detected CT/PET cases into one CSV."""

from __future__ import annotations

import argparse
import csv
import logging
import os
from pathlib import Path

from _bootstrap import ensure_src_on_path

ensure_src_on_path()

from case_discovery import CaseMatch, discover_ct_pet_cases
from pydicom import dcmread

logger = logging.getLogger(__name__)

NULL_VALUE = "NULL"
BASE_METADATA_COLUMNS = [
    "StudyDate",
    "SeriesDate",
    "AcquisitionDate",
    "PatientName",
    "PatientID",
    "PatientBirthDate",
    "PatientSex",
    "PatientWeight",
    "PatientAge",
    "PatientSize",
    "ManufacturerModelName",
]
IDENTIFIER_COLUMNS = [
    "CaseDir",
    "CTDir",
    "PETDir",
    "StudyInstanceUID",
    "CTSeriesInstanceUID",
    "PETSeriesInstanceUID",
]
CSV_COLUMNS = [
    *BASE_METADATA_COLUMNS,
    *IDENTIFIER_COLUMNS,
]
CSV_TO_DICOM_ATTR = {
    "StudyDate": "StudyDate",
    "SeriesDate": "SeriesDate",
    "AcquisitionDate": "AcquisitionDate",
    "PatientName": "PatientName",
    "PatientID": "PatientID",
    "PatientBirthDate": "PatientBirthDate",
    "PatientSex": "PatientSex",
    "PatientWeight": "PatientWeight",
    "PatientAge": "PatientAge",
    "PatientSize": "PatientSize",
    "ManufacturerModelName": "ManufacturerModelName",}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create one CSV with selected DICOM metadata and case identifiers."
    )
    parser.add_argument("--root", required=True, type=Path, help="Root folder that contains CT/PET cases.")
    parser.add_argument("--out-csv", required=True, type=Path, help="Output CSV path.")
    parser.add_argument(
        "--prefer-modality",
        choices=("pet", "ct"),
        default="pet",
        help="Prefer reading metadata from PET or CT folder (default: pet).",
    )
    return parser.parse_args()


def _find_cases(root: Path) -> list[CaseMatch]:
    return discover_ct_pet_cases(root)


def _first_readable_dicom(folder: Path) -> Path | None:
    if not folder.exists():
        return None

    for dirpath, _dirnames, filenames in os.walk(folder):
        for filename in sorted(filenames):
            path = Path(dirpath) / filename
            if not path.is_file():
                continue
            try:
                dcmread(str(path), stop_before_pixels=True)
            except Exception:
                continue
            return path
    return None


def _to_csv_value(raw_value: object | None) -> str:
    if raw_value is None:
        return NULL_VALUE
    text = str(raw_value).strip()
    if not text or text.lower() == "none":
        return NULL_VALUE
    return text


def _null_row(columns: list[str]) -> dict[str, str]:
    return {column: NULL_VALUE for column in columns}


def _metadata_row(ds: object | None) -> dict[str, str]:
    if ds is None:
        return _null_row(BASE_METADATA_COLUMNS)

    row: dict[str, str] = {}
    for csv_column in BASE_METADATA_COLUMNS:
        dicom_attr = CSV_TO_DICOM_ATTR[csv_column]
        raw_value = getattr(ds, dicom_attr, None)
        row[csv_column] = _to_csv_value(raw_value)
    return row


def _identifier_row(case: CaseMatch) -> dict[str, str]:
    return {
        "CaseDir": str(case.case_dir),
        "CTDir": str(case.ct_dir),
        "PETDir": str(case.pet_dir),
        "StudyInstanceUID": _to_csv_value(case.study_uid),
        "CTSeriesInstanceUID": _to_csv_value(case.ct_series_uid),
        "PETSeriesInstanceUID": _to_csv_value(case.pet_series_uid),
    }


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    out_csv = args.out_csv.resolve()

    if not root.exists():
        raise FileNotFoundError(f"Root folder not found: {root}")

    cases = _find_cases(root)
    logger.info("Detected %d case(s) under %s", len(cases), root)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    written_rows = 0
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()

        for idx, case in enumerate(cases, start=1):
            if args.prefer_modality == "pet":
                primary_dir, fallback_dir = case.pet_dir, case.ct_dir
            else:
                primary_dir, fallback_dir = case.ct_dir, case.pet_dir

            dicom_path = _first_readable_dicom(primary_dir) or _first_readable_dicom(fallback_dir)
            ds = None
            if dicom_path is None:
                logger.warning("Case %d: no readable DICOM found in %s", idx, case.case_dir)
            else:
                try:
                    ds = dcmread(str(dicom_path), stop_before_pixels=True)
                except Exception as exc:
                    logger.warning("Case %d: failed to read %s (%s)", idx, dicom_path, exc)

            row = _metadata_row(ds)
            row.update(_identifier_row(case))
            if ds is not None:
                source_study_uid = _to_csv_value(getattr(ds, "StudyInstanceUID", None))
                if source_study_uid != NULL_VALUE and source_study_uid != case.study_uid:
                    logger.warning(
                        "Case %d: source DICOM StudyInstanceUID differs from matched case UID (%s != %s).",
                        idx,
                        source_study_uid,
                        case.study_uid,
                    )
            writer.writerow(row)
            written_rows += 1

    logger.info("Wrote %d row(s) to %s", written_rows, out_csv)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    main()
