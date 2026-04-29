"""Run TotalSegmentator on CT, extract PET stats, and fill the CSV table."""

from __future__ import annotations

import argparse
import multiprocessing as mp
import logging
import os
import json
import shutil
import tempfile
import time
import traceback
from datetime import datetime
from pathlib import Path
from queue import Empty
from math import isfinite
from typing import Iterable, Optional, Tuple

import numpy as np
import nibabel as nib
from nibabel.processing import resample_from_to
from pydicom import dcmread
from pydicom.errors import InvalidDicomError
from totalsegmentator.python_api import totalsegmentator


logger = logging.getLogger(__name__)
_TRACE_PATH: Path | None = None
_TRACE_DETAIL = True
_SKIP_TEMP_CLEANUP = os.environ.get("TS_SKIP_TEMP_CLEANUP", "0") == "1"
WORKER_EXIT_GRACE_SECONDS = 10.0

from convert_dicom_to_suv_nifti import (
    compute_average_weight_by_sex as _compute_average_weight_by_sex,
    dicom_affine_from_series as _dicom_affine_from_series,
    compute_suvbw as _compute_suvbw,
    load_pet_series as _load_pet_series,
)


def _trace(trace_path: Path | None, message: str) -> None:
    if trace_path is None:
        return
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with trace_path.open("a", encoding="utf-8") as handle:
        handle.write(f"{timestamp} | {message}\n")


def _trace_global(message: str) -> None:
    _trace(_TRACE_PATH, message)


def _move_file_if_exists(src: Path, dst: Path) -> Path:
    if not src.exists():
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        if src.resolve() == dst.resolve():
            return dst
    except OSError:
        # Keep going; replace() below will still raise if path handling is invalid.
        pass
    try:
        src.replace(dst)
    except OSError as exc:
        logger.warning("Could not move %s to %s (%s).", src, dst, exc)
    return dst


def _log_step(title: str) -> None:
    logger.info("=== %s ===", title)


def _is_readable_dicom(path: Path) -> bool:
    try:
        dcmread(path, stop_before_pixels=True)
        return True
    except (InvalidDicomError, PermissionError, OSError, ValueError):
        return False


def _normalize_modality(raw: object | None) -> str:
    modality = str(raw or "").upper().strip()
    if modality == "PET":
        return "PT"
    return modality or "UNKNOWN"


def _parse_interpolate_body_weight(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "t", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "f", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(
        "Invalid value for --interpolate-body-weight. Use one of: true, false, 1, 0, yes, no."
    )


def _normalize_fallback_sex(raw: object | None) -> str:
    value = str(raw or "").strip().upper()
    if value.startswith("M"):
        return "M"
    if value.startswith("F"):
        return "F"
    return "U"


def _parse_global_mean_weights(raw: str | None) -> dict[str, float] | None:
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("Invalid JSON for --global-mean-weights.") from exc
    if not isinstance(data, dict):
        raise ValueError("--global-mean-weights must be a JSON object.")
    resolved: dict[str, float] = {}
    for key, value in data.items():
        sex = _normalize_fallback_sex(key)
        try:
            weight = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid weight for sex '{key}': {value}") from exc
        if not isfinite(weight) or weight <= 0:
            raise ValueError(f"Invalid weight for sex '{key}': {value}")
        resolved[sex] = weight
    return resolved or None


def _matches_criteria(
    study_uid: str,
    series_uid: str,
    modality: str,
    *,
    expected_study_uid: str | None,
    expected_series_uid: str | None,
    expected_modality: str | None,
) -> bool:
    if expected_modality is not None and modality != expected_modality:
        return False
    if expected_study_uid is not None and study_uid != expected_study_uid:
        return False
    if expected_series_uid is not None and series_uid != expected_series_uid:
        return False
    return True


def _find_first_dicom_of_modality(
    path: Path,
    *,
    expected_study_uid: str | None = None,
    expected_series_uid: str | None = None,
    expected_modality: str | None = None,
) -> Path:
    """Return the path to the first readable DICOM file under `path`.

    If `path` is a file, it will be checked and returned if it matches the criteria.
    Otherwise the directory tree is walked and the first matching readable DICOM file is returned.
    """
    if path.is_file():
        logger.info("Checking DICOM file: %s", path)
        if not _is_readable_dicom(path):
            raise FileNotFoundError(f"No valid DICOM file at {path}")
        ds = dcmread(path, stop_before_pixels=True)
        if expected_modality is not None:
            expected_modality = _normalize_modality(expected_modality)
        if not _matches_criteria(
            str(getattr(ds, "StudyInstanceUID", "")).strip(),
            str(getattr(ds, "SeriesInstanceUID", "")).strip(),
            _normalize_modality(getattr(ds, "Modality", "")),
            expected_study_uid=expected_study_uid,
            expected_series_uid=expected_series_uid,
            expected_modality=expected_modality,
        ):
            raise FileNotFoundError(f"No matching DICOM at {path}")
        logger.info("Valid matching DICOM file found: %s", path)
        return path

    if not path.exists():
        raise FileNotFoundError(f"Path does not exist: {path}")
    if expected_modality is not None:
        expected_modality = _normalize_modality(expected_modality)
    logger.info("Searching for DICOM files under: %s", path)
    if _TRACE_DETAIL:
        _trace_global("FIND_FIRST_DICOM_START")
    checked = 0
    for root, _, files in os.walk(path):
        for fname in files:
            fp = Path(root) / fname
            checked += 1
            if _TRACE_DETAIL and checked % 500 == 0:
                _trace_global(f"FIND_FIRST_DICOM_CHECKED {checked}")
            if not _is_readable_dicom(fp):
                continue
            ds = dcmread(fp, stop_before_pixels=True)
            if not _matches_criteria(
                str(getattr(ds, "StudyInstanceUID", "")).strip(),
                str(getattr(ds, "SeriesInstanceUID", "")).strip(),
                _normalize_modality(getattr(ds, "Modality", "")),
                expected_study_uid=expected_study_uid,
                expected_series_uid=expected_series_uid,
                expected_modality=expected_modality,
            ):
                continue
            logger.info("Valid matching DICOM file found: %s", fp)
            if _TRACE_DETAIL:
                _trace_global(f"FIND_FIRST_DICOM_FOUND {checked}")
            return fp

    if _TRACE_DETAIL:
        _trace_global(f"FIND_FIRST_DICOM_DONE {checked}")

    raise FileNotFoundError(f"No matching DICOM file found in {path}")


def find_first_dicom(path: Path) -> Path:
    return _find_first_dicom_of_modality(path)


def _iter_dicom_files(path: Path) -> Iterable[Path]:
    checked = 0
    for root, _, files in os.walk(path):
        for fname in files:
            fp = Path(root) / fname
            checked += 1
            if _TRACE_DETAIL and checked % 1000 == 0:
                _trace_global(f"ITER_DICOM_CHECKED {checked}")
            if _is_readable_dicom(fp):
                yield fp


def _series_key_from_dicom(path: Path) -> Tuple[str, str, str, str]:
    ds = dcmread(path, stop_before_pixels=True)
    study_uid = str(getattr(ds, "StudyInstanceUID", "unknown"))
    series_uid = str(getattr(ds, "SeriesInstanceUID", "unknown"))
    series_desc = str(getattr(ds, "SeriesDescription", "unknown"))
    modality = _normalize_modality(getattr(ds, "Modality", "unknown"))
    return study_uid, series_uid, modality, series_desc


def _get_modality_from_source(
    path: Path,
    *,
    expected_study_uid: str | None = None,
    expected_series_uid: str | None = None,
    expected_modality: str | None = None,
) -> Optional[str]:
    if _is_nifti(path):
        return None
    try:
        dicom_path = _find_first_dicom_of_modality(
            path,
            expected_study_uid=expected_study_uid,
            expected_series_uid=expected_series_uid,
            expected_modality=expected_modality,
        )
    except FileNotFoundError:
        return None
    try:
        ds = dcmread(dicom_path, stop_before_pixels=True)
        return _normalize_modality(getattr(ds, "Modality", "unknown"))
    except Exception:
        return None


def _group_dicoms_by_series(
    path: Path,
    *,
    expected_study_uid: str | None = None,
    expected_series_uid: str | None = None,
    expected_modality: str | None = None,
) -> dict[Tuple[str, str, str, str], list[Path]]:
    if expected_modality is not None:
        expected_modality = _normalize_modality(expected_modality)
    series_map: dict[Tuple[str, str, str, str], list[Path]] = {}
    if _TRACE_DETAIL:
        _trace_global("GROUP_SERIES_START")
    for fp in _iter_dicom_files(path):
        study_uid, series_uid, modality, series_desc = _series_key_from_dicom(fp)
        if not _matches_criteria(
            study_uid,
            series_uid,
            modality,
            expected_study_uid=expected_study_uid,
            expected_series_uid=expected_series_uid,
            expected_modality=expected_modality,
        ):
            continue
        key = (study_uid, series_uid, modality, series_desc)
        series_map.setdefault(key, []).append(fp)
    if _TRACE_DETAIL:
        _trace_global(f"GROUP_SERIES_DONE {len(series_map)}")
    return series_map


def _prepare_single_series_input(
    dicom_dir: Path,
    *,
    expected_study_uid: str | None = None,
    expected_series_uid: str | None = None,
    expected_modality: str | None = None,
) -> Tuple[Path, Optional[tempfile.TemporaryDirectory]]:
    """Ensure only one DICOM series is passed to TotalSegmentator.

    Returns (input_path, temp_dir). If a temp dir is created, the caller must keep it alive
    for the duration of the segmentation.
    """
    if _TRACE_DETAIL:
        _trace_global("PREPARE_SERIES_START")
    if dicom_dir.is_file():
        return dicom_dir, None
    if expected_modality is not None:
        expected_modality = _normalize_modality(expected_modality)
    series_map = _group_dicoms_by_series(
        dicom_dir,
        expected_study_uid=expected_study_uid,
        expected_series_uid=expected_series_uid,
        expected_modality=expected_modality,
    )
    if not series_map:
        filters = [
            f"study={expected_study_uid}" if expected_study_uid is not None else None,
            f"series={expected_series_uid}" if expected_series_uid is not None else None,
            f"modality={expected_modality}" if expected_modality is not None else None,
        ]
        filters = " | ".join(item for item in filters if item is not None) or "none"
        raise FileNotFoundError(f"No matching DICOM series found in {dicom_dir}: {filters}")
    if _TRACE_DETAIL:
        _trace_global(f"PREPARE_SERIES_DONE {len(series_map)}")

    sorted_items = sorted(series_map.items(), key=lambda item: len(item[1]), reverse=True)
    selected_key: Tuple[str, str, str, str]
    selected_files: list[Path]
    if expected_series_uid is not None:
        selected_matches = [item for item in sorted_items if item[0][1] == expected_series_uid]
        if not selected_matches:
            available = ", ".join(item[0][1] for item in sorted_items)
            raise FileNotFoundError(
                f"Requested series UID '{expected_series_uid}' not found in {dicom_dir}. "
                f"Available series UIDs: {available}"
            )
        selected_key, selected_files = selected_matches[0]
    else:
        selected_key, selected_files = sorted_items[0]

    if (
        len(series_map) == 1
        and expected_study_uid is None
        and expected_series_uid is None
        and expected_modality is None
    ):
        study_uid, series_uid, modality, series_desc = selected_key
        logger.info(
            "Single series detected: UID=%s | Description=%s | Modality=%s | Files=%d",
            series_uid,
            series_desc,
            modality,
            len(selected_files),
        )
        return dicom_dir, None

    logger.warning("Multiple DICOM series detected. Selecting the largest series automatically.")
    for (study_uid, series_uid, modality, series_desc), files in sorted_items:
        logger.info(
            "Series: StudyUID=%s | SeriesUID=%s | Description=%s | Modality=%s | Files=%d",
            study_uid,
            series_uid,
            series_desc,
            modality,
            len(files),
        )
    study_uid, selected_uid, selected_modality, selected_desc = selected_key
    logger.info(
        "Selected series: StudyUID=%s | SeriesUID=%s | Description=%s | Modality=%s | Files=%d",
        study_uid,
        selected_uid,
        selected_desc,
        selected_modality,
        len(selected_files),
    )

    tmp_dir = tempfile.TemporaryDirectory(prefix="dicom_series_")
    tmp_path = Path(tmp_dir.name)
    for fp in selected_files:
        target = tmp_path / fp.name
        try:
            os.symlink(fp, target)
        except OSError:
            shutil.copy2(fp, target)

    return tmp_path, tmp_dir


def convert_pet_dicom_to_suv_nifti(
    input_path: Path,
    output_dir: Path,
    *,
    global_mean_weight_by_sex: dict[str, float] | None = None,
    allow_body_weight_fallback: bool = True,
) -> Path:
    _trace_global("PET_CONVERT_START")
    dicom_files = list(_iter_dicom_files(input_path))
    _trace_global(f"PET_CONVERT_LIST_DONE {len(dicom_files)}")
    if not dicom_files:
        raise FileNotFoundError(f"No DICOM files found in {input_path}")

    logger.info("Converting PET DICOM to SUV NIfTI (slice-wise scaling).")
    _trace_global("PET_CONVERT_LOAD_START")
    volume_bqml, datasets = _load_pet_series(dicom_files)
    _trace_global("PET_CONVERT_LOAD_DONE")
    _trace_global("PET_CONVERT_SUV_START")
    average_weight_by_sex = _compute_average_weight_by_sex(datasets)
    if global_mean_weight_by_sex is not None:
        average_weight_by_sex.update(global_mean_weight_by_sex)
    suv = _compute_suvbw(
        volume_bqml,
        datasets[0],
        average_weight_by_sex=average_weight_by_sex,
        allow_body_weight_fallback=allow_body_weight_fallback,
    )
    _trace_global("PET_CONVERT_SUV_DONE")
    _trace_global("PET_CONVERT_AFFINE_START")
    affine = _dicom_affine_from_series(datasets)
    _trace_global("PET_CONVERT_AFFINE_DONE")

    nii = nib.Nifti1Image(suv, affine)
    nii = nib.as_closest_canonical(nii)

    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / "pet_suv.nii.gz"
    _trace_global("PET_CONVERT_SAVE_START")
    nib.save(nii, out_path)
    _trace_global("PET_CONVERT_SAVE_DONE")
    logger.info("Saved PET SUV NIfTI: %s", out_path)
    _trace_global("PET_CONVERT_DONE")
    return out_path


def _call_totalsegmentator(
    input_path: Path,
    output_path: Path,
    device: Optional[str],
    *,
    task: str,
    fast: bool = False,
    statistics: bool = True,
    roi_subset: Optional[list[str]] = None,
) -> None:
    try:
        logger.info("Starting TotalSegmentator (task=%s, fast=%s, device=%s).", task, fast, device or "auto")
        if device:
            totalsegmentator(
                str(input_path),
                str(output_path),
                device=device,
                task=task,
                fast=fast,
                statistics=statistics,
                roi_subset=roi_subset,
            )
        else:
            totalsegmentator(
                str(input_path),
                str(output_path),
                task=task,
                fast=fast,
                statistics=statistics,
                roi_subset=roi_subset,
            )
        logger.info("TotalSegmentator completed successfully.")
    except TypeError:
        if device:
            logger.warning(
                "TotalSegmentator does not accept a 'device' argument in this installation. "
                "Retrying without explicit device selection."
            )
            totalsegmentator(
                str(input_path),
                str(output_path),
                task=task,
                fast=fast,
                statistics=statistics,
                roi_subset=roi_subset,
            )
            logger.info("TotalSegmentator completed successfully (no explicit device).")
        else:
            raise


def run_totalsegmentator_with_fallback(
    input_path: Path,
    output_path: Path,
    device: Optional[str],
    *,
    task: str,
    fast: bool = False,
    statistics: bool = True,
    roi_subset: Optional[list[str]] = None,
) -> None:
    try:
        logger.info("Running TotalSegmentator on DICOM input.")
        _call_totalsegmentator(
            input_path,
            output_path,
            device,
            task=task,
            fast=fast,
            statistics=statistics,
            roi_subset=roi_subset,
        )
        return
    except Exception as exc:
        if "out of memory" in str(exc).lower() and (device is None or device == "gpu" or device == "cuda"):
            logger.warning("CUDA out of memory. Retrying on CPU.")
            _call_totalsegmentator(
                input_path,
                output_path,
                device="cpu",
                task=task,
                fast=fast,
                statistics=statistics,
                roi_subset=roi_subset,
            )
            return

        logger.exception("TotalSegmentator failed with an unexpected error.")
        raise


def _is_nifti(path: Path) -> bool:
    return path.suffix in {".nii"} or path.name.endswith(".nii.gz")


def _load_nifti(path: Path) -> tuple[np.ndarray, float]:
    img = nib.load(str(path))
    data = img.get_fdata(dtype=np.float32)
    zooms = img.header.get_zooms()[:3]
    voxel_volume_mm3 = float(zooms[0] * zooms[1] * zooms[2])
    return data, voxel_volume_mm3


def _resample_mask_to_target(mask_path: Path, target_img: nib.Nifti1Image) -> np.ndarray:
    mask_img = nib.load(str(mask_path))
    if mask_img.shape == target_img.shape and np.allclose(mask_img.affine, target_img.affine):
        return mask_img.get_fdata(dtype=np.float32)
    resampled = resample_from_to(mask_img, target_img, order=0)
    return resampled.get_fdata(dtype=np.float32)


def _compute_mask_metrics(
    mask_path: Path,
    pet_data: np.ndarray,
    pet_img: nib.Nifti1Image,
) -> tuple[float, float, float]:
    mask_data = _resample_mask_to_target(mask_path, pet_img)
    zooms = pet_img.header.get_zooms()[:3]
    mask_voxel_volume = float(zooms[0] * zooms[1] * zooms[2])
    mask = mask_data > 0.5
    voxel_count = int(mask.sum())
    volume_mm3 = voxel_count * mask_voxel_volume
    if voxel_count == 0:
        return volume_mm3, float("nan"), float("nan")
    masked_values = pet_data[mask]
    return volume_mm3, float(masked_values.mean()), float(masked_values.max())


def _cleanup_temp_series_dir(
    tmp_dir: Optional[tempfile.TemporaryDirectory],
    *,
    label: str,
    skip_cleanup: bool,
) -> None:
    if tmp_dir is None:
        return
    if skip_cleanup:
        logger.warning("Skipping temp %s series cleanup (TS_SKIP_TEMP_CLEANUP=1).", label)
        finalizer = getattr(tmp_dir, "_finalizer", None)
        if finalizer is not None and hasattr(finalizer, "detach"):
            try:
                finalizer.detach()
                logger.info("Detached %s temp dir finalizer to avoid cleanup hang.", label)
            except Exception:
                logger.exception("Failed to detach %s temp dir finalizer.", label)
        return

    logger.info("Cleaning temp %s series dir: %s", label, tmp_dir.name)
    try:
        tmp_dir.cleanup()
        logger.info("Cleaned temp %s series dir.", label)
    except Exception:
        logger.exception("Failed to clean temp %s series dir.", label)


def _worker_run_heavy_steps(
    ct_input_path_str: str,
    pet_source_str: str,
    pet_study_uid: str,
    pet_series_uid: str,
    output_path_str: str,
    device: Optional[str],
    global_mean_weight_by_sex_json: str,
    allow_body_weight_fallback: bool,
    trace_path_str: str,
    trace_detail: bool,
    skip_temp_cleanup: bool,
    status_queue: object,
) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        force=True,
    )

    global _TRACE_PATH
    global _TRACE_DETAIL
    _TRACE_PATH = Path(trace_path_str)
    _TRACE_DETAIL = trace_detail

    ct_input_path = Path(ct_input_path_str)
    pet_source = Path(pet_source_str)
    pet_study_uid = pet_study_uid or None
    pet_series_uid = pet_series_uid or None
    output_path = Path(output_path_str)
    total_output_path = output_path / "total_task"
    pet_temp_series_dir: Optional[tempfile.TemporaryDirectory] = None
    pet_nifti_path: Path = pet_source
    parsed_global_mean_weight_by_sex = _parse_global_mean_weights(global_mean_weight_by_sex_json)

    try:
        _log_step("Step 4/6: Run TotalSegmentator (heart chambers)")
        _trace(_TRACE_PATH, "STEP4_START")
        run_totalsegmentator_with_fallback(
            ct_input_path,
            output_path,
            device,
            task="heartchambers_highres",
            statistics=False,
        )
        _trace(_TRACE_PATH, "STEP4_DONE")

        _log_step("Step 5/6: Run TotalSegmentator (whole body)")
        _trace(_TRACE_PATH, "STEP5_START")
        total_output_path.mkdir(parents=True, exist_ok=True)
        run_totalsegmentator_with_fallback(
            ct_input_path,
            total_output_path,
            device,
            task="total",
            fast=False,
            statistics=False,
        )
        _trace(_TRACE_PATH, "STEP5_DONE")

        _log_step("Step 6/6: Load/convert PET data")
        _trace(_TRACE_PATH, "STEP6_START")
        if not _is_nifti(pet_source):
            pet_input_path = pet_source
            if pet_source.is_dir():
                pet_input_path, pet_temp_series_dir = _prepare_single_series_input(
                    pet_source,
                    expected_study_uid=pet_study_uid,
                    expected_series_uid=pet_series_uid,
                    expected_modality="PT",
                )
            pet_nifti_path = convert_pet_dicom_to_suv_nifti(
                pet_input_path,
                output_path / "pet_nifti",
                global_mean_weight_by_sex=parsed_global_mean_weight_by_sex,
                allow_body_weight_fallback=allow_body_weight_fallback,
            )
        _trace(_TRACE_PATH, "STEP6_AFTER_CONVERT")
        logger.info("Using PET NIfTI: %s", pet_nifti_path)
        _trace(_TRACE_PATH, "STEP6_LOGGED_PET")
        logger.info("PET conversion complete.")
        _trace(_TRACE_PATH, "STEP6_LOGGED_DONE")
        _trace(_TRACE_PATH, "STEP6_DONE")
        status_queue.put(("ok", str(pet_nifti_path)))
    except Exception:
        status_queue.put(("error", traceback.format_exc()))
        raise
    finally:
        _trace(_TRACE_PATH, "WORKER_FINALLY_START")
        _cleanup_temp_series_dir(pet_temp_series_dir, label="PET", skip_cleanup=skip_temp_cleanup)
        _trace(_TRACE_PATH, "WORKER_FINALLY_DONE")


def _stop_worker_process(process: mp.Process) -> None:
    if not process.is_alive():
        process.join(timeout=0.1)
        return
    process.terminate()
    process.join(timeout=15)
    if process.is_alive():
        logger.error("Worker still alive after terminate(); killing it.")
        process.kill()
        process.join(timeout=5)


def _run_heavy_steps_in_worker(
    *,
    ct_input_path: Path,
    pet_source: Path,
    pet_study_uid: str | None,
    pet_series_uid: str | None,
    output_path: Path,
    device: Optional[str],
    global_mean_weights: dict[str, float] | None,
    allow_body_weight_fallback: bool,
    trace_path: Path,
    worker_timeout_seconds: float,
) -> Path:
    ctx = mp.get_context("spawn")
    status_queue: mp.Queue[tuple[str, str]] = ctx.Queue(maxsize=1)
    process = ctx.Process(
        target=_worker_run_heavy_steps,
        args=(
            str(ct_input_path),
            str(pet_source),
            str(pet_study_uid) if pet_study_uid is not None else "",
            str(pet_series_uid) if pet_series_uid is not None else "",
            str(output_path),
            device,
            json.dumps(global_mean_weights) if global_mean_weights is not None else "",
            allow_body_weight_fallback,
            str(trace_path),
            _TRACE_DETAIL,
            _SKIP_TEMP_CLEANUP,
            status_queue,
        ),
        daemon=False,
    )
    process.start()
    logger.info("Started TS worker process (pid=%s).", process.pid)

    start_time = time.monotonic()
    timeout = worker_timeout_seconds if worker_timeout_seconds > 0 else None
    try:
        while True:
            try:
                status, payload = status_queue.get(timeout=1.0)
                break
            except Empty:
                if not process.is_alive():
                    process.join(timeout=0.1)
                    raise RuntimeError(
                        f"TS worker exited unexpectedly with code {process.exitcode} before reporting status."
                    )
                if timeout is not None and (time.monotonic() - start_time) >= timeout:
                    logger.error(
                        "TS worker timed out after %.1f seconds; stopping worker process.",
                        timeout,
                    )
                    _stop_worker_process(process)
                    raise TimeoutError(
                        f"TS worker exceeded timeout ({timeout:.1f}s). "
                        "Use --worker-timeout-seconds to increase or 0 to disable timeout."
                    )

        if status == "error":
            _stop_worker_process(process)
            raise RuntimeError(f"TS worker failed:\n{payload}")
        if status != "ok":
            _stop_worker_process(process)
            raise RuntimeError(f"TS worker returned unknown status '{status}'.")

        process.join(timeout=WORKER_EXIT_GRACE_SECONDS)
        if process.is_alive():
            logger.warning(
                "TS worker reported success but did not exit in %.1f seconds; stopping worker process.",
                WORKER_EXIT_GRACE_SECONDS,
            )
            _stop_worker_process(process)
        elif process.exitcode not in (0, None):
            logger.warning(
                "TS worker reported success but exited with code %s; continuing with produced outputs.",
                process.exitcode,
            )
        return Path(payload)
    finally:
        status_queue.close()
        status_queue.join_thread()




def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run TotalSegmentator on CT, compute PET stats, and fill the CSV table.",
    )
    parser.add_argument(
        "ct_path",
        nargs="?",
        help="CT DICOM directory or NIfTI file.",
        type=Path,
    )
    parser.add_argument(
        "pet_path",
        nargs="?",
        help="PET DICOM directory or NIfTI file (SUV-scaled).",
        type=Path,
    )
    parser.add_argument(
        "output_path",
        nargs="?",
        help="Base output directory for this run.",
        type=Path,
    )
    parser.add_argument(
        "--ct",
        dest="ct_path_flag",
        help="CT DICOM directory or NIfTI file.",
        type=Path,
    )
    parser.add_argument(
        "--pet",
        dest="pet_path_flag",
        help="PET DICOM directory or NIfTI file (SUV-scaled).",
        type=Path,
    )
    parser.add_argument(
        "--out",
        dest="output_path_flag",
        help="Base output directory for this run.",
        type=Path,
    )
    parser.add_argument(
        "--study-uid",
        help="Optional DICOM StudyInstanceUID for filtering CT/PET series in shared folders.",
        default=None,
    )
    parser.add_argument(
        "--ct-series-uid",
        dest="ct_series_uid",
        help="Optional CT SeriesInstanceUID for filtering CT series.",
        default=None,
    )
    parser.add_argument(
        "--pet-series-uid",
        dest="pet_series_uid",
        help="Optional PET SeriesInstanceUID for filtering PET series.",
        default=None,
    )
    parser.add_argument(
        "--device",
        help="Explicitly set TotalSegmentator device (e.g., cpu, cuda).",
        default=None,
    )
    parser.add_argument(
        "--force-exit",
        action="store_true",
        help="Forcefully terminate the process after the pipeline finishes (useful in subprocess mode).",
    )
    parser.add_argument(
        "--run-dir-marker",
        type=Path,
        default=None,
        help="Optional file path where the created run_* directory path is written.",
    )
    parser.add_argument(
        "--worker-timeout-seconds",
        type=float,
        default=0.0,
        help=(
            "Timeout for the isolated TS worker process. "
            "0 disables timeout (default)."
        ),
    )
    parser.add_argument(
        "--global-mean-weight",
        type=float,
        default=None,
        help="Legacy global fallback PatientWeight used for all sexes.",
    )
    parser.add_argument(
        "--global-mean-weights",
        type=str,
        default=None,
        help="JSON mapping sex->weight for SUV fallback, e.g. '{\"M\":80,\"F\":65,\"U\":72.5}'.",
    )
    parser.add_argument(
        "--interpolate-body-weight",
        dest="allow_body_weight_fallback",
        type=_parse_interpolate_body_weight,
        default=True,
        help="Use fallback body weight when PatientWeight is missing/invalid (default: true).",
    )
    return parser.parse_args()


def _resolve_global_mean_weight_by_sex(
    *,
    global_mean_weight: float | None,
    global_mean_weights: str | None,
) -> dict[str, float] | None:
    if global_mean_weights is not None and global_mean_weights.strip():
        return _parse_global_mean_weights(global_mean_weights)
    if global_mean_weight is None:
        return None
    value = float(global_mean_weight)
    return {"M": value, "F": value, "U": value}


def main() -> None:
    args = parse_args()
    ct_source = args.ct_path or args.ct_path_flag
    pet_source = args.pet_path or args.pet_path_flag
    base_output_path = args.output_path or args.output_path_flag
    if ct_source is None or pet_source is None or base_output_path is None:
        raise ValueError("Missing required paths. Provide CT, PET, and output paths via positionals or --ct/--pet/--out.")
    device = args.device

    global _TRACE_PATH
    global _TRACE_DETAIL
    trace_pending_path = base_output_path / "ts_trace_pending.txt"
    trace_path: Path | None = trace_pending_path
    _trace(trace_path, "TS_START")
    _TRACE_PATH = trace_path
    try:
        logger.info("Starting pipeline.")
        _log_step("Step 1/6: Validate input modalities")
        _trace(trace_path, "STEP1_START")
        ct_modality = _get_modality_from_source(
            ct_source,
            expected_study_uid=args.study_uid,
            expected_series_uid=args.ct_series_uid,
            expected_modality="CT",
        )
        if (args.study_uid is not None or args.ct_series_uid is not None) and ct_modality is None:
            raise ValueError(
                "No CT DICOM found for the provided case filter (study_uid/ct_series_uid). "
                f"path={ct_source}"
            )
        if ct_modality and ct_modality != "CT":
            raise ValueError(f"CT input modality is '{ct_modality}', expected 'CT'.")
        if ct_modality:
            logger.info("CT modality confirmed: %s", ct_modality)

        pet_modality = _get_modality_from_source(
            pet_source,
            expected_study_uid=args.study_uid,
            expected_series_uid=args.pet_series_uid,
            expected_modality="PT",
        )
        if (args.study_uid is not None or args.pet_series_uid is not None) and pet_modality is None:
            raise ValueError(
                "No PET DICOM found for the provided case filter (study_uid/pet_series_uid). "
                f"path={pet_source}"
            )
        if pet_modality and pet_modality != "PT":
            raise ValueError(f"PET input modality is '{pet_modality}', expected 'PT' or 'PET'.")
        if pet_modality:
            logger.info("PET modality confirmed: %s", pet_modality)
        _trace(trace_path, "STEP1_DONE")
        _log_step("Step 2/6: Prepare CT input")
        _trace(trace_path, "STEP2_START")
        ct_dicom_path = (
            _find_first_dicom_of_modality(
                ct_source,
                expected_study_uid=args.study_uid,
                expected_series_uid=args.ct_series_uid,
                expected_modality="CT",
            )
            if not _is_nifti(ct_source)
            else ct_source
        )
        if ct_dicom_path != ct_source:
            logger.info("Using CT DICOM file: %s", ct_dicom_path)
            try:
                ds = dcmread(ct_dicom_path, stop_before_pixels=True)
                logger.info("CT modality: %s", getattr(ds, "Modality", "unknown"))
            except Exception:
                logger.warning("Could not read modality from CT DICOM file.")

        temp_series_dir = None
        if ct_source.is_dir():
            ct_input_path, temp_series_dir = _prepare_single_series_input(
                ct_source,
                expected_study_uid=args.study_uid,
                expected_series_uid=args.ct_series_uid,
                expected_modality="CT",
            )
        else:
            ct_input_path = ct_dicom_path.parent if ct_dicom_path != ct_source else ct_source
        _trace(trace_path, "STEP2_DONE")

        logger.info("Passing CT input: %s", ct_input_path)
        _log_step("Step 3/6: Create run output directory")
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = base_output_path / f"run_{timestamp}"
        output_path.mkdir(parents=True, exist_ok=True)
        logger.info("Output directory ready: %s", output_path)
        logs_dir = output_path / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)

        _move_file_if_exists(trace_pending_path, logs_dir / "ts_trace_pending.txt")

        if args.run_dir_marker is not None:
            args.run_dir_marker.parent.mkdir(parents=True, exist_ok=True)
            args.run_dir_marker.write_text(str(output_path.resolve()), encoding="utf-8")
            logger.info("Run directory marker written: %s", args.run_dir_marker)
        trace_path = logs_dir / "ts_trace.txt"
        _TRACE_PATH = trace_path
        _trace(trace_path, "OUTPUT_DIR_CREATED")

        try:
            _run_heavy_steps_in_worker(
                ct_input_path=ct_input_path,
                pet_source=pet_source,
                pet_study_uid=args.study_uid,
                pet_series_uid=args.pet_series_uid,
                output_path=output_path,
                device=device,
                allow_body_weight_fallback=args.allow_body_weight_fallback,
                global_mean_weights=_resolve_global_mean_weight_by_sex(
                    global_mean_weight=args.global_mean_weight,
                    global_mean_weights=args.global_mean_weights,
                ),
                trace_path=trace_path,
                worker_timeout_seconds=args.worker_timeout_seconds,
            )
        finally:
            _trace(trace_path, "FINALLY_START")
            _cleanup_temp_series_dir(temp_series_dir, label="CT", skip_cleanup=_SKIP_TEMP_CLEANUP)
            _trace(trace_path, "FINALLY_DONE")
        _trace(trace_path, "TS_MAIN_END")
    finally:
        pass

    if args.force_exit:
        logger.warning(
            "--force-exit requested: terminating with os._exit(0) to avoid lingering "
            "threads/finalizers after subprocess completion."
        )
        # Hard-exit intentionally bypasses normal interpreter teardown.
        os._exit(0)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    main()
