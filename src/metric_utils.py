"""Metrics utilities shared across the preprocessing pipeline."""

from __future__ import annotations

import csv
import io
import logging
from pathlib import Path

import nibabel as nib
import numpy as np

# Threshold configuration defaults.
SVC_STD_MULTIPLIER = 2.0
HEART_STD_MULTIPLIER = 2.0
HEART_MEAN_MULTIPLIER = 1.5
SVC_MEAN_MULTIPLIER = 1.5

CSV_HEADER_ORDER = [
    "ID (path)",
    "Run ID",
    "Volume myocardium",
    "Volume LV",
    "Volume RV",
    "Volume LA",
    "Volume RA",
    "Volume aorta ascendens",
    "Volume aortic arch",
    "Volume aorta descendens",
    "Volume heart",
    "Volume septum",
    "Volume SVC",
    "SUVmean myocardium",
    "SUVmean LV",
    "SUVmean RV",
    "SUVmean LA",
    "SUVmean RA",
    "SUVmean aorta ascendens",
    "SUVmean aortic arch",
    "SUVmean aorta descendens",
    "SUVmean heart",
    "SUVmean septum",
    "SUVmean SVC",
    "SUVmax myocardium",
    "SUVmax LV",
    "SUVmax RV",
    "SUVmax LA",
    "SUVmax RA",
    "SUVmax aorta ascendens",
    "SUVmax aortic arch",
    "SUVmax aorta descendens",
    "SUVmax heart",
    "SUVmax septum",
    "SUVmax SVC",
    "Metabolic volume (SVC) myocardium",
    "Metabolic volume (SVC) LV",
    "Metabolic volume (SVC) RV",
    "Metabolic volume (SVC) LA",
    "Metabolic volume (SVC) RA",
    "Metabolic volume (SVC) aorta ascendens",
    "Metabolic volume (SVC) aortic arch",
    "Metabolic volume (SVC) aorta descendens",
    "Metabolic volume (SVC) heart",
    "Metabolic volume (SVC) septum",
    "Metabolic volume (heart) myocardium",
    "Metabolic volume (heart) LV",
    "Metabolic volume (heart) RV",
    "Metabolic volume (heart) LA",
    "Metabolic volume (heart) RA",
    "Metabolic volume (heart) aorta ascendens",
    "Metabolic volume (heart) aortic arch",
    "Metabolic volume (heart) aorta descendens",
    "Metabolic volume (heart) heart",
    "Metabolic volume (heart) septum",
    "Metabolic activity (SVC) myocardium",
    "Metabolic activity (SVC) LV",
    "Metabolic activity (SVC) RV",
    "Metabolic activity (SVC) LA",
    "Metabolic activity (SVC) RA",
    "Metabolic activity (SVC) aorta ascendens",
    "Metabolic activity (SVC) aortic arch",
    "Metabolic activity (SVC) aorta descendens",
    "Metabolic activity (SVC) heart",
    "Metabolic activity (SVC) septum",
    "Metabolic activity (heart) myocardium",
    "Metabolic activity (heart) LV",
    "Metabolic activity (heart) RV",
    "Metabolic activity (heart) LA",
    "Metabolic activity (heart) RA",
    "Metabolic activity (heart) aorta ascendens",
    "Metabolic activity (heart) aortic arch",
    "Metabolic activity (heart) aorta descendens",
    "Metabolic activity (heart) heart",
    "Metabolic activity (heart) septum",
]

logger = logging.getLogger(__name__)


def _read_csv_rows(csv_path: Path) -> tuple[list[dict[str, str]], list[str]]:
    if csv_path.suffix.lower() in {".xlsx", ".xls"}:
        raise ValueError(
            f"CSV path points to an Excel file ({csv_path}). "
            "Please export it to .csv and pass the CSV path."
        )
    encodings = ["utf-8-sig", "utf-8", "cp1252", "latin-1"]
    raw = csv_path.read_bytes()
    if b"\x00" in raw:
        logger.warning("CSV contains NUL bytes; removing them before parsing: %s", csv_path)
        raw = raw.replace(b"\x00", b"")
    last_error: Exception | None = None
    for encoding in encodings:
        try:
            text = raw.decode(encoding)
            reader = csv.DictReader(io.StringIO(text))
            rows = list(reader)
            headers = reader.fieldnames or []
            # utf-8-sig is a normal UTF-8 variant (BOM-aware), not a problematic fallback.
            if encoding in {"cp1252", "latin-1"}:
                logger.warning("CSV read using fallback %s encoding: %s", encoding, csv_path)
            return rows, headers
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
    raise UnicodeDecodeError(
        "utf-8",
        b"",
        0,
        1,
        f"Unable to decode CSV {csv_path} with encodings {encodings}. Last error: {last_error}",
    )


def append_csv_row(csv_path: Path, id_path: str, updates: dict[str, str]) -> None:
    rows, headers = _read_csv_rows(csv_path)
    
    if not headers:
        headers = CSV_HEADER_ORDER.copy()

    # Ensure any new fields are added to the header.
    for key in updates.keys():
        if key not in headers:
            headers.append(key)
            for row in rows:
                row[key] = ""

    ordered_headers = []
    seen = set()
    for key in CSV_HEADER_ORDER:
        if key in headers:
            ordered_headers.append(key)
            seen.add(key)
    for key in headers:
        if key not in seen:
            ordered_headers.append(key)

    new_row = {header: "" for header in ordered_headers}
    new_row["ID (path)"] = id_path
    new_row.update(updates)
    rows.append(new_row)

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ordered_headers)
        writer.writeheader()
        writer.writerows(rows)


def mask_to_pet_grid(mask_path: Path, pet_img: nib.Nifti1Image) -> np.ndarray:
    from nibabel.processing import resample_from_to

    mask_img = nib.load(str(mask_path))
    if mask_img.shape == pet_img.shape and np.allclose(mask_img.affine, pet_img.affine):
        mask = mask_img.get_fdata(dtype=np.float32) > 0.5
    else:
        resampled = resample_from_to(mask_img, pet_img, order=0)
        mask = resampled.get_fdata(dtype=np.float32) > 0.5
    return mask


def mask_native_volume(mask_path: Path) -> float:
    """Compute mask volume in the native mask grid (before PET resampling)."""
    img = nib.load(str(mask_path))
    mask = img.get_fdata(dtype=np.float32) > 0.5
    voxel_count = int(mask.sum())
    zooms = img.header.get_zooms()[:3]
    voxel_volume_mm3 = float(np.prod(zooms))
    return float(voxel_count) * voxel_volume_mm3


# Threshold = mean * multiplier (1.5)
def svc_threshold(pet_data: np.ndarray, svc_mask: np.ndarray) -> float:
    svc_values = pet_data[svc_mask]
    if svc_values.size == 0:
        raise ValueError("SVC mask is empty on the PET grid.")
    mean = float(svc_values.mean())
    #std = float(svc_values.std())
    return mean * SVC_MEAN_MULTIPLIER

    # Threshold = mean * multiplier (1.5)
def heart_threshold(pet_data: np.ndarray, heart_mask: np.ndarray) -> float:
    heart_values = pet_data[heart_mask]
    if heart_values.size == 0:
        raise ValueError("Heart mask is empty on the PET grid.")
    mean = float(heart_values.mean())
    #std = float(heart_values.std())
    return mean * HEART_MEAN_MULTIPLIER


def metabolic_volume(
    pet_data: np.ndarray,
    pet_img: nib.Nifti1Image,
    target_mask: np.ndarray,
    threshold: float,
) -> float:
    zooms = pet_img.header.get_zooms()[:3]
    voxel_volume_mm3 = float(zooms[0] * zooms[1] * zooms[2])
    active = target_mask & (pet_data > threshold)
    return float(active.sum()) * voxel_volume_mm3


def metabolic_activity(
    pet_data: np.ndarray,
    pet_img: nib.Nifti1Image,
    target_mask: np.ndarray,
    threshold: float,
) -> float:
    zooms = pet_img.header.get_zooms()[:3]
    voxel_volume_mm3 = float(zooms[0] * zooms[1] * zooms[2])
    active = target_mask & (pet_data > threshold)
    if not np.any(active):
        return 0.0
    mean_active = float(pet_data[active].mean())
    return mean_active * float(active.sum()) * voxel_volume_mm3
