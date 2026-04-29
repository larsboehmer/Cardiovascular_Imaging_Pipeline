"""Read DICOM metadata from a folder and print a compact summary."""

from __future__ import annotations

import argparse
import os
from collections import defaultdict
from statistics import mean
from pathlib import Path

from pydicom import dcmread
from pydicom.errors import InvalidDicomError


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Print DICOM metadata summary for a folder.",
    )
    parser.add_argument(
        "dicom_folder",
        type=Path,
        help="Path to a folder containing DICOM files.",
    )
    parser.add_argument(
        "--all-tags",
        action="store_true",
        help="Print all header tags from the first file of the largest series.",
    )
    parser.add_argument(
        "--core-tags",
        action="store_true",
        help=(
            "Print a compact set of clinically relevant tags for each series "
            "(no binary/private tag dump)."
        ),
    )
    return parser.parse_args()


def is_dicom(path: Path) -> bool:
    try:
        dcmread(path, stop_before_pixels=True)
        return True
    except (InvalidDicomError, OSError, PermissionError, ValueError):
        return False


def _format_float(value: object, precision: int = 6) -> str:
    try:
        return f"{float(value):.{precision}f}"
    except (TypeError, ValueError):
        return "n/a"


CORE_TAGS = [
    ("PatientID", "PatientID"),
    ("PatientName", "PatientName"),
    ("PatientSex", "PatientSex"),
    ("PatientAge", "PatientAge"),
    ("PatientWeight", "PatientWeight"),
    ("StudyInstanceUID", "StudyInstanceUID"),
    ("SeriesInstanceUID", "SeriesInstanceUID"),
    ("StudyDate", "StudyDate"),
    ("SeriesDate", "SeriesDate"),
    ("AcquisitionDate", "AcquisitionDate"),
    ("StudyDescription", "StudyDescription"),
    ("SeriesDescription", "SeriesDescription"),
    ("Modality", "Modality"),
    ("Manufacturer", "Manufacturer"),
    ("ManufacturerModelName", "ManufacturerModelName"),
    ("SoftwareVersions", "SoftwareVersions"),
    ("ConvolutionKernel", "ConvolutionKernel"),
    ("SliceThickness", "SliceThickness"),
    ("SpacingBetweenSlices", "SpacingBetweenSlices"),
    ("PixelSpacing", "PixelSpacing"),
    ("ReconstructionDiameter", "ReconstructionDiameter"),
    ("Rows", "Rows"),
    ("Columns", "Columns"),
    ("ImageOrientationPatient", "ImageOrientationPatient"),
    ("ImagePositionPatient", "ImagePositionPatient"),
    ("SliceLocation", "SliceLocation"),
]


def _format_tag_value(value: object) -> str:
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<binary: {len(value)} bytes>"
    if value is None:
        return "n/a"
    if isinstance(value, str):
        return value
    try:
        if len(value) > 20 and not isinstance(value, (tuple, list, dict)):
            return str(value)
    except TypeError:
        pass
    return str(value)


def _series_spatial_spacing(files: list[Path]) -> dict[str, str]:
    if not files:
        return {"xy_spacing": "n/a", "z_spacing": "n/a", "slice_thickness": "n/a"}

    first = dcmread(files[0], stop_before_pixels=True)
    pixel_spacing = getattr(first, "PixelSpacing", None)
    slice_thickness = getattr(first, "SliceThickness", None)
    spacing_x = spacing_y = "n/a"
    if pixel_spacing is not None and len(pixel_spacing) >= 2:
        spacing_y = _format_float(pixel_spacing[0])
        spacing_x = _format_float(pixel_spacing[1])

    distances = []
    try:
        iop = first.ImageOrientationPatient
        if iop is not None and len(iop) == 6:
            row = [float(x) for x in iop[:3]]
            col = [float(x) for x in iop[3:]]
            import numpy as np

            slice_dir = np.cross(row, col)
            for ds in [dcmread(path, stop_before_pixels=True) for path in files]:
                if not hasattr(ds, "ImagePositionPatient"):
                    continue
                pos = [float(x) for x in ds.ImagePositionPatient]
                distances.append(float(sum(p * d for p, d in zip(pos, slice_dir, strict=False))))

            if len(distances) > 1:
                distances = sorted(distances)
                deltas = [
                    b - a
                    for a, b in zip(distances[:-1], distances[1:], strict=False)
                    if b != a
                ]
                if deltas:
                    spacing_z = mean(deltas)
                else:
                    spacing_z = _format_float(slice_thickness)
            else:
                spacing_z = _format_float(slice_thickness)
        else:
            spacing_z = _format_float(slice_thickness)
    except Exception:
        spacing_z = _format_float(slice_thickness)

    return {
        "xy_spacing": (
            f"{spacing_x} x {spacing_y}"
            if spacing_x != "n/a" and spacing_y != "n/a"
            else "n/a"
        ),
        "z_spacing": str(spacing_z),
        "slice_thickness": _format_float(slice_thickness),
    }


def iter_files(folder: Path):
    for root, _, files in os.walk(folder):
        for name in files:
            yield Path(root) / name


def main() -> None:
    args = parse_args()
    folder = args.dicom_folder
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"Folder not found: {folder}")

    series_map: dict[str, list[Path]] = defaultdict(list)
    series_meta: dict[str, dict[str, str]] = {}

    for file_path in iter_files(folder):
        if not is_dicom(file_path):
            continue
        ds = dcmread(file_path, stop_before_pixels=True)
        series_uid = str(getattr(ds, "SeriesInstanceUID", "unknown"))
        series_map[series_uid].append(file_path)
        if series_uid not in series_meta:
            series_meta[series_uid] = {
                "modality": str(getattr(ds, "Modality", "unknown")),
                "series_desc": str(getattr(ds, "SeriesDescription", "unknown")),
                "study_desc": str(getattr(ds, "StudyDescription", "unknown")),
                "patient_id": str(getattr(ds, "PatientID", "unknown")),
                "study_id": str(getattr(ds, "StudyID", "unknown")),
                "study_date": str(getattr(ds, "StudyDate", "unknown")),
            }

    if not series_map:
        print(f"No DICOM files found under: {folder}")
        return

    total_files = sum(len(v) for v in series_map.values())
    print(f"Input folder: {folder}")
    print(f"Detected DICOM files: {total_files}")
    print(f"Detected series: {len(series_map)}")
    print("")

    sorted_series = sorted(series_map.items(), key=lambda item: len(item[1]), reverse=True)
    for idx, (series_uid, files) in enumerate(sorted_series, start=1):
        meta = series_meta[series_uid]
        print(f"[Series {idx}]")
        print(f"  UID: {series_uid}")
        print(f"  Files: {len(files)}")
        print(f"  Modality: {meta['modality']}")
        print(f"  SeriesDescription: {meta['series_desc']}")
        print(f"  StudyDescription: {meta['study_desc']}")
        print(f"  PatientID: {meta['patient_id']}")
        print(f"  StudyId: {meta['study_id']}")
        print(f"  StudyDate: {meta['study_date']}")
        spacing = _series_spatial_spacing(files)
        print(f"  PixelSpacing: {spacing['xy_spacing']}")
        print(f"  SliceSpacing (computed): {spacing['z_spacing']}")
        print(f"  SliceThickness: {spacing['slice_thickness']}")
        print(f"  ExampleFile: {files[0]}")
        if args.core_tags:
            ds = dcmread(files[0], stop_before_pixels=True)
            print("  Core tags:")
            for tag_name, tag_key in CORE_TAGS:
                print(f"    {tag_name}: {_format_tag_value(getattr(ds, tag_key, None))}")
        print("")

    if args.all_tags:
        largest_uid, largest_files = sorted_series[0]
        first_file = largest_files[0]
        print("All tags from first file of largest series:")
        print(f"  File: {first_file}")
        print("")
        ds = dcmread(first_file, stop_before_pixels=True)
        for elem in ds:
            print(f"{elem.tag} {elem.keyword}: {_format_tag_value(elem.value)}")


if __name__ == "__main__":
    main()
