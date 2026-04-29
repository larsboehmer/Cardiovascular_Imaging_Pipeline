"""Run the preprocessing pipeline for every case under a root folder."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import logging
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from case_discovery import (
    CaseMatch,
    DiscoveryIssue,
    discover_ct_pet_cases_with_issues,
    discover_ct_pet_cases_with_issues_and_global_weight,
    study_uid_tag,
)


logger = logging.getLogger(__name__)
SCRIPT_DIR = Path(__file__).resolve().parent
PREPROCESS_PIPELINE_SCRIPT = SCRIPT_DIR / "preprocess_pipeline.py"


NULL_VALUE = "NULL"
METADATA_COLUMNS = [
    "CaseDir",
    "CTDir",
    "PETDir",
    "StudyInstanceUID",
    "CTSeriesInstanceUID",
    "PETSeriesInstanceUID",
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
    "DICOMModalityUsed",
    "Status",
]
METADATA_TAGS = {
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
    "ManufacturerModelName": "ManufacturerModelName",
}


def _parse_interpolate_body_weight(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(
        "Invalid value for --interpolate-body-weight. Use one of: true, false, 1, 0, yes, no."
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Traverse a root folder and run preprocessing for each CT/PET case."
    )
    parser.add_argument("--root", required=True, type=Path, help="Root folder to traverse.")
    parser.add_argument("--csv-path", required=True, type=Path, help="CSV file to update.")
    parser.add_argument("--device", default="gpu", help="Device to use (gpu/cuda/cpu/auto).")
    parser.add_argument(
        "--ts-force-exit",
        action="store_true",
        default=False,
        help="Forward --ts-force-exit to preprocess_pipeline.py (fallback, default: disabled).",
    )
    parser.add_argument(
        "--no-ts-force-exit",
        dest="ts_force_exit",
        action="store_false",
        help="Disable --ts-force-exit forwarding to preprocess_pipeline.py (default behavior).",
    )
    parser.add_argument(
        "--interpolate-body-weight",
        dest="interpolate_body_weight",
        type=_parse_interpolate_body_weight,
        default=True,
        help="Use fallback body weight when PatientWeight is missing/invalid (default: true).",
    )
    parser.add_argument(
        "--start-case",
        type=int,
        default=1,
        help="1-based case index to start from. Earlier cases are marked as skipped.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List detected cases without running the pipeline.",
    )
    parser.add_argument(
        "--no-polarmap",
        action="store_true",
        help="Disable polarmap generation in preprocess_pipeline.py.",
    )
    parser.add_argument(
        "--polarmap-nearest-fill",
        action="store_true",
        default=False,
        help="Enable nearest-neighbor fill for empty bins in polar-map exports (CSV/NPY/PNG).",
    )
    parser.add_argument(
        "--polarmap-percentile-cutoff",
        type=float,
        default=5.0,
        help="Per-tail percentile cutoff for apex/base in polarmap generation (default: 5.0).",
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
            "AHA color scaling mode forwarded to preprocess_pipeline.py: fixed, adaptive, "
            "or adaptive-relative (default: adaptive-relative)."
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
    parser.add_argument(
        "--collect-metadata",
        action="store_true",
        default=True,
        help="Collect metadata for all discovered cases (default: enabled).",
    )
    parser.add_argument(
        "--no-collect-metadata",
        dest="collect_metadata",
        action="store_false",
        help="Disable metadata collection.",
    )
    parser.add_argument(
        "--metadata-prefer-modality",
        choices=("pet", "ct"),
        default="pet",
        help="Prefer metadata from PET or CT when reading DICOM headers (default: pet).",
    )
    return parser.parse_args()


@dataclass(frozen=True)
class CaseRun:
    case_dir: Path
    ct_dir: Path
    pet_dir: Path
    out_rel: Path
    study_uid: str
    ct_series_uid: str
    pet_series_uid: str


def _safe_value(value: object | None) -> str:
    text = str(value).strip() if value is not None else ""
    if not text or text.lower() == "none":
        return NULL_VALUE
    return text


def _first_readable_dicom(folder: Path) -> Path | None:
    if not folder.exists():
        return None

    for dirpath, _dirnames, filenames in os.walk(folder):
        for filename in sorted(filenames):
            path = Path(dirpath) / filename
            if not path.is_file():
                continue
            if _is_dicom_file(path):
                return path
    return None


def _is_dicom_file(path: Path) -> bool:
    from pydicom import dcmread
    from pydicom.errors import InvalidDicomError

    try:
        dcmread(path, stop_before_pixels=True)
        return True
    except (InvalidDicomError, OSError, PermissionError, ValueError):
        return False


def _to_csv_value(raw_value: object | None) -> str:
    return _safe_value(raw_value)


def _metadata_row(case: CaseRun, source: Path | None, preferred_modality: str) -> dict[str, str]:
    from pydicom import dcmread

    base = {
        "CaseDir": str(case.case_dir),
        "CTDir": str(case.ct_dir),
        "PETDir": str(case.pet_dir),
        "StudyInstanceUID": _to_csv_value(case.study_uid),
        "CTSeriesInstanceUID": _to_csv_value(case.ct_series_uid),
        "PETSeriesInstanceUID": _to_csv_value(case.pet_series_uid),
        "DICOMModalityUsed": preferred_modality.upper(),
        "Status": "discovered",
    }

    if source is None:
        for col in METADATA_TAGS:
            base[col] = NULL_VALUE
        return base

    ds = dcmread(str(source), stop_before_pixels=True)
    for column, dicom_tag in METADATA_TAGS.items():
        base[column] = _to_csv_value(getattr(ds, dicom_tag, None))
    source_study_uid = _to_csv_value(getattr(ds, "StudyInstanceUID", None))
    if source_study_uid != NULL_VALUE and source_study_uid != case.study_uid:
        logger.debug(
            "Metadata source StudyInstanceUID differs from matched case UID (%s != %s).",
            source_study_uid,
            case.study_uid,
        )
    return base


def _collect_case_metadata(
    cases: list[CaseRun],
    *,
    prefer_modality: str,
    status_by_case: dict[tuple[str, str, str], str] | None = None,
) -> list[dict[str, str]]:
    metadata_rows: list[dict[str, str]] = []
    for case in cases:
        key = (case.study_uid, case.ct_series_uid, case.pet_series_uid)
        status = status_by_case.get(key, "discovered") if status_by_case else "discovered"

        primary = case.pet_dir if prefer_modality == "pet" else case.ct_dir
        fallback = case.ct_dir if prefer_modality == "pet" else case.pet_dir
        source = _first_readable_dicom(primary) or _first_readable_dicom(fallback)
        row = _metadata_row(case, source, prefer_modality)
        row["Status"] = status
        metadata_rows.append(row)
    return metadata_rows


def _metadata_index(
    metadata_rows: list[dict[str, str]],
) -> dict[tuple[str, str, str], dict[str, str]]:
    by_case: dict[tuple[str, str, str], dict[str, str]] = {}
    for row in metadata_rows:
        by_case[
            (
                row.get("StudyInstanceUID", ""),
                row.get("CTSeriesInstanceUID", ""),
                row.get("PETSeriesInstanceUID", ""),
            )
        ] = row
    return by_case


def _relative_case_path(case_dir: Path, root: Path) -> Path:
    try:
        rel = case_dir.relative_to(root)
    except ValueError:
        return Path(case_dir.name or "case")
    return rel


def _dedupe_relative_path(path: Path, used: set[str]) -> Path:
    candidate = path
    idx = 2
    while str(candidate) in used:
        candidate = Path(f"{path}_{idx}")
        idx += 1
    used.add(str(candidate))
    return candidate


def _build_case_runs_from_matches(root: Path, matches: list[CaseMatch]) -> list[CaseRun]:
    cases = matches
    rel_paths = [_relative_case_path(case.case_dir, root) for case in cases]
    rel_counts = Counter(rel_paths)
    used_rel_paths: set[str] = set()

    runs: list[CaseRun] = []
    for case, rel_path in zip(cases, rel_paths):
        out_rel = rel_path
        # If multiple studies map to the same relative case folder (or root itself),
        # append the study tag to keep each output directory unique.
        if out_rel == Path(".") or rel_counts[out_rel] > 1:
            parent = Path() if out_rel == Path(".") else out_rel
            out_rel = parent / study_uid_tag(case.study_uid)
        out_rel = _dedupe_relative_path(out_rel, used_rel_paths)
        runs.append(
            CaseRun(
                case_dir=case.case_dir,
                ct_dir=case.ct_dir,
                pet_dir=case.pet_dir,
                out_rel=out_rel,
                study_uid=case.study_uid,
                ct_series_uid=case.ct_series_uid,
                pet_series_uid=case.pet_series_uid,
            )
        )
    return runs


def _build_case_runs(root: Path) -> list[CaseRun]:
    matches, _issues = discover_ct_pet_cases_with_issues(root)
    return _build_case_runs_from_matches(root, matches)


def _collect_cases_and_issues(
    root: Path,
) -> tuple[list[CaseRun], list[DiscoveryIssue], dict[str, float] | None]:
    matches, issues, mean_weights_by_sex = discover_ct_pet_cases_with_issues_and_global_weight(root)
    return _build_case_runs_from_matches(root, matches), issues, mean_weights_by_sex


def _extract_diagnostics(lines: list[str]) -> tuple[list[str], list[str]]:
    warnings: list[str] = []
    errors: list[str] = []
    for raw_line in lines:
        line = raw_line.rstrip("\n")
        if not line:
            continue
        if "WARNING" in line:
            warnings.append(line)
        if "ERROR" in line or line.startswith("Traceback"):
            errors.append(line)
    return warnings, errors


def _run_case(cmd: list[str]) -> tuple[int, list[str]]:
    output_lines: list[str] = []
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        sys.stdout.write(line)
        output_lines.append(line)
    process.wait()
    return process.returncode, output_lines


def _write_batch_diagnosis(
    diagnosis_path: Path,
    *,
    root: Path,
    csv_path: Path,
    start_case: int,
    records: list[dict[str, object]],
    metadata_rows: list[dict[str, str]] | None = None,
) -> None:
    metadata_by_key: dict[tuple[str, str, str], dict[str, str]] = {}
    if metadata_rows is not None:
        for row in metadata_rows:
            metadata_by_key[
                (
                    row.get("StudyInstanceUID", ""),
                    row.get("CTSeriesInstanceUID", ""),
                    row.get("PETSeriesInstanceUID", ""),
                )
            ] = row
    diagnosis_path.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with diagnosis_path.open("w", encoding="utf-8") as handle:
        handle.write(f"Batch diagnosis created: {now}\n")
        handle.write(f"Root: {root}\n")
        handle.write(f"CSV: {csv_path}\n")
        handle.write(f"Start case: {start_case}\n")
        handle.write(f"Total discovered cases: {len(records)}\n")
        handle.write("\n")
        for record in records:
            handle.write(f"Case {record['index']}: {record['status']}\n")
            handle.write(f"Case dir: {record['case_dir']}\n")
            handle.write(f"CT: {record['ct']}\n")
            handle.write(f"PET: {record['pet']}\n")
            handle.write(f"OUT: {record['out']}\n")
            handle.write(f"StudyUID: {record.get('study_uid', 'n/a')}\n")
            handle.write(f"CT SeriesUID: {record.get('ct_series_uid', 'n/a')}\n")
            handle.write(f"PET SeriesUID: {record.get('pet_series_uid', 'n/a')}\n")
            metadata = metadata_by_key.get(
                (
                    str(record.get("study_uid", "")),
                    str(record.get("ct_series_uid", "")),
                    str(record.get("pet_series_uid", "")),
                ),
                None,
            )
            if metadata is not None:
                handle.write("Metadata:\n")
                for key in METADATA_COLUMNS:
                    handle.write(f"  {key}: {metadata.get(key, 'n/a')}\n")
            warnings = record.get("warnings", [])
            errors = record.get("errors", [])
            handle.write(f"Warnings: {len(warnings)}\n")
            for warning in warnings:
                handle.write(f"  - {warning}\n")
            handle.write(f"Errors: {len(errors)}\n")
            for error in errors:
                handle.write(f"  - {error}\n")
            handle.write("\n")


def main() -> None:
    args = _parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    root = args.root.resolve()
    if not root.exists():
        raise FileNotFoundError(f"Root folder not found: {root}")
    if args.start_case < 1:
        raise ValueError("--start-case must be >= 1")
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

    logger.info("Starting case discovery under %s ...", root)
    cases, discovery_issues, global_mean_weight_by_sex = _collect_cases_and_issues(root)
    metadata_by_case: dict[tuple[str, str, str], dict[str, str]] = {}
    if args.collect_metadata:
        discovered_metadata = _collect_case_metadata(
            cases,
            prefer_modality=args.metadata_prefer_modality,
            status_by_case={
                (case.study_uid, case.ct_series_uid, case.pet_series_uid): "discovered"
                for case in cases
            },
        )
        metadata_by_case = _metadata_index(discovered_metadata)
    logger.info("Found %d case(s) under %s", len(cases), root)
    if global_mean_weight_by_sex is None:
        logger.warning("No valid PatientWeight found in discovered studies; global fallback unavailable.")
    else:
        logger.info(
            "Global mean PatientWeight by sex across discovered studies: M=%.6f | F=%.6f | U=%.6f",
            global_mean_weight_by_sex.get("M", float("nan")),
            global_mean_weight_by_sex.get("F", float("nan")),
            global_mean_weight_by_sex.get("U", float("nan")),
        )
    if args.start_case > len(cases) and cases:
        raise ValueError(f"--start-case={args.start_case} is greater than number of cases ({len(cases)}).")

    if args.dry_run:
        metadata_rows: list[dict[str, str]] | None = None
        if args.collect_metadata:
            status_by_case = {
                (case.study_uid, case.ct_series_uid, case.pet_series_uid): "dry-run"
                for case in cases
            }
            metadata_rows = _collect_case_metadata(
                cases,
                prefer_modality=args.metadata_prefer_modality,
                status_by_case=status_by_case,
            )
        for idx, case in enumerate(cases, start=1):
            out_dir = root / "Output" / case.out_rel
            if args.collect_metadata and metadata_rows is not None:
                meta_for_case = metadata_rows[idx - 1]
                logger.info(
                    "Case %d metadata: Patient=%s | Sex=%s | Weight=%s | Modality=%s",
                    idx,
                    meta_for_case.get("PatientName", "n/a"),
                    meta_for_case.get("PatientSex", "n/a"),
                    meta_for_case.get("PatientWeight", "n/a"),
                    meta_for_case.get("DICOMModalityUsed", "n/a"),
                )
            logger.info(
                "Case %d: StudyUID=%s | CT=%s | PET=%s | OUT=%s",
                idx,
                case.study_uid,
                case.ct_dir,
                case.pet_dir,
                out_dir,
            )
            logger.info(
                "Case %d: CTSeriesUID=%s | PETSeriesUID=%s",
                idx,
                case.ct_series_uid,
                case.pet_series_uid,
            )
        skipped_studies = [item for item in discovery_issues if item.reason in {"missing_ct", "missing_pt"}]
        extra_issues = [item for item in discovery_issues if item.reason not in {"missing_ct", "missing_pt"}]
        skipped_by_reason = Counter(item.reason for item in skipped_studies)
        logger.info("Dry-run summary: matched cases=%d", len(cases))
        logger.info("Dry-run summary: skipped studies=%d", len(skipped_studies))
        for skipped in skipped_studies:
            related_paths = "|".join(str(path) for path in skipped.related_paths) if skipped.related_paths else "-"
            logger.info(
                "Dry-run skipped: StudyUID=%s | reason=%s | path=%s | related-paths=%s",
                skipped.study_uid or "UNKNOWN",
                skipped.reason,
                skipped.path,
                related_paths,
            )
        for reason, count in sorted(skipped_by_reason.items()):
            logger.info("Dry-run summary: skipped reason '%s'=%d", reason, count)
        if extra_issues:
            extra_by_reason = Counter(item.reason for item in extra_issues)
            logger.info("Dry-run summary: additional discovery issues=%d", len(extra_issues))
            for issue in extra_issues:
                related_paths = "|".join(str(path) for path in issue.related_paths) if issue.related_paths else "-"
                logger.info(
                    "Dry-run issue: reason=%s | path=%s | StudyUID=%s | SeriesUID=%s | modality=%s | related-paths=%s",
                    issue.reason,
                    issue.path,
                    issue.study_uid or "UNKNOWN",
                    issue.series_uid or "UNKNOWN",
                    issue.modality or "UNKNOWN",
                    related_paths,
                )
            for reason, count in sorted(extra_by_reason.items()):
                logger.info("Dry-run summary: issue reason '%s'=%d", reason, count)
        return

    failures: list[tuple[Path, Path, Path]] = []
    diagnosis_records: list[dict[str, object]] = []
    status_by_case: dict[tuple[str, str, str], str] = {}
    for idx, case in enumerate(cases, start=1):
        out_dir = root / "Output" / case.out_rel
        case_key = (case.study_uid, case.ct_series_uid, case.pet_series_uid)
        record: dict[str, object] = {
            "index": idx,
            "case_dir": str(case.case_dir),
            "ct": str(case.ct_dir),
            "pet": str(case.pet_dir),
            "out": str(out_dir),
            "study_uid": case.study_uid,
            "ct_series_uid": case.ct_series_uid,
            "pet_series_uid": case.pet_series_uid,
            "warnings": [],
            "errors": [],
        }
        case_metadata: dict[str, str] = metadata_by_case.get(case_key, {})

        if idx < args.start_case:
            record["status"] = "skipped"
            status_by_case[case_key] = "skipped"
            diagnosis_records.append(record)
            logger.info(
                "Case %d/%d skipped (--start-case=%d): CT=%s | PET=%s | OUT=%s",
                idx,
                len(cases),
                args.start_case,
                case.ct_dir,
                case.pet_dir,
                out_dir,
            )
            logger.info(
                "Case %d/%d skipped ids: StudyUID=%s | CTSeriesUID=%s | PETSeriesUID=%s",
                idx,
                len(cases),
                case.study_uid,
                case.ct_series_uid,
                case.pet_series_uid,
            )
            continue

        logger.info(
            "Case %d/%d: CT=%s | PET=%s | OUT=%s",
            idx,
            len(cases),
            case.ct_dir,
            case.pet_dir,
            out_dir,
        )
        logger.info(
            "Case %d/%d ids: StudyUID=%s | CTSeriesUID=%s | PETSeriesUID=%s",
            idx,
            len(cases),
            case.study_uid,
            case.ct_series_uid,
            case.pet_series_uid,
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            str(PREPROCESS_PIPELINE_SCRIPT),
            "--ct",
            str(case.ct_dir),
            "--pet",
            str(case.pet_dir),
            "--out",
            str(out_dir),
            "--csv-path",
            str(args.csv_path),
            "--device",
            str(args.device),
            "--study-uid",
            str(case.study_uid),
            "--ct-series-uid",
            str(case.ct_series_uid),
            "--pet-series-uid",
            str(case.pet_series_uid),
            "--polarmap-percentile-cutoff",
            str(args.polarmap_percentile_cutoff),
            "--polarmap-aha-scale-mode",
            str(args.polarmap_aha_scale_mode),
            "--polarmap-aha-adaptive-low-percentile",
            str(args.polarmap_aha_adaptive_low_percentile),
            "--polarmap-aha-adaptive-high-percentile",
            str(args.polarmap_aha_adaptive_high_percentile),
            "--polarmap-aha-vmin",
            str(args.polarmap_aha_vmin),
            "--polarmap-aha-vcenter",
            str(args.polarmap_aha_vcenter),
            "--polarmap-aha-vmax",
            str(args.polarmap_aha_vmax),
            "--polarmap-aha-threshold",
            str(args.polarmap_aha_threshold),
        ]
        if args.no_polarmap:
            cmd.append("--no-polarmap")
        if args.polarmap_nearest_fill:
            cmd.append("--polarmap-nearest-fill")
        if args.ts_force_exit:
            cmd.append("--ts-force-exit")
        if global_mean_weight_by_sex is not None:
            cmd.extend(["--global-mean-weights", json.dumps(global_mean_weight_by_sex)])
        cmd.extend(["--interpolate-body-weight", str(args.interpolate_body_weight).lower()])
        if case_metadata:
            cmd.extend(["--case-metadata-json", json.dumps(case_metadata)])
        return_code, case_lines = _run_case(cmd)
        warnings, errors = _extract_diagnostics(case_lines)
        record["warnings"] = warnings
        record["errors"] = errors
        if return_code != 0:
            logger.error("Case failed; continuing to next case.")
            failures.append((case.ct_dir, case.pet_dir, out_dir))
            record["status"] = "failed"
            status_by_case[case_key] = "failed"
        else:
            record["status"] = "successful"
            status_by_case[case_key] = "successful"
        diagnosis_records.append(record)

    metadata_rows = None
    if args.collect_metadata:
        metadata_rows = _collect_case_metadata(
            cases,
            prefer_modality=args.metadata_prefer_modality,
            status_by_case=status_by_case,
        )

    output_root = root / "Output"
    diagnosis_path = output_root / f"batch_diagnosis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    _write_batch_diagnosis(
        diagnosis_path,
        root=root,
        csv_path=args.csv_path,
        start_case=args.start_case,
        records=diagnosis_records,
        metadata_rows=metadata_rows,
    )
    logger.info("Wrote batch diagnosis to %s", diagnosis_path)

    if failures:
        logger.info("Finished with %d failure(s):", len(failures))
        for ct_dir, pet_dir, out_dir in failures:
            logger.info("CT=%s | PET=%s | OUT=%s", ct_dir, pet_dir, out_dir)
        raise SystemExit(1)

    logger.info("All cases completed successfully.")


if __name__ == "__main__":
    main()
