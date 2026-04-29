import argparse
import math
import os
import logging
from collections import defaultdict
from datetime import datetime

import nibabel as nib
import numpy as np
import pydicom

# --------------------------------------------------
# Helpers
# --------------------------------------------------

logger = logging.getLogger(__name__)

DEFAULT_WEIGHT_BY_SEX = {
    "M": 80.0,
    "F": 65.0,
    "U": 72.5,
}


def is_dicom(path):
    try:
        pydicom.dcmread(path, stop_before_pixels=True)
        return True
    except Exception:
        return False


def parse_dicom_datetime(date_str, time_str):
    if not date_str or not time_str:
        return None
    time_str = time_str.split(".")[0]
    return datetime.strptime(date_str + time_str, "%Y%m%d%H%M%S")


def decay_factor(delta_t, half_life):
    return math.exp(math.log(2) * delta_t / half_life)


def _normalize_sex(value):
    sex = str(value or "").strip().upper()
    if sex.startswith("M"):
        return "M"
    if sex.startswith("F"):
        return "F"
    return "U"


def _to_float_or_none(value):
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def compute_average_weight_by_sex(datasets):
    sums = {"M": 0.0, "F": 0.0, "U": 0.0}
    counts = {"M": 0, "F": 0, "U": 0}
    for ds in datasets:
        weight = _to_float_or_none(getattr(ds, "PatientWeight", None))
        if weight is None or weight <= 0:
            continue
        sex = _normalize_sex(getattr(ds, "PatientSex", None))
        sums[sex] += weight
        counts[sex] += 1

    global_count = counts["M"] + counts["F"] + counts["U"]
    global_avg = None
    if global_count > 0:
        global_avg = (sums["M"] + sums["F"] + sums["U"]) / global_count

    averages = {}
    for sex in ("M", "F", "U"):
        if counts[sex] > 0:
            averages[sex] = sums[sex] / counts[sex]
        elif global_avg is not None:
            averages[sex] = global_avg
        else:
            averages[sex] = DEFAULT_WEIGHT_BY_SEX[sex]
    return averages


# --------------------------------------------------
# SUV computation
# --------------------------------------------------


def compute_suvbw(
    volume_bqml,
    ds,
    average_weight_by_sex=None,
    *,
    allow_body_weight_fallback: bool = True,
):
    average_weight_by_sex = average_weight_by_sex or DEFAULT_WEIGHT_BY_SEX
    weight_kg = _to_float_or_none(getattr(ds, "PatientWeight", None))
    if weight_kg is None or weight_kg <= 0:
        if not allow_body_weight_fallback:
            raise RuntimeError(
                "Missing/invalid PatientWeight and body-weight interpolation is disabled. "
                "Enable interpolation or provide PatientWeight in DICOM metadata."
            )
        sex = _normalize_sex(getattr(ds, "PatientSex", None))
        weight_kg = average_weight_by_sex.get(sex, average_weight_by_sex.get("U", DEFAULT_WEIGHT_BY_SEX["U"]))
        logger.warning(
            "Missing/invalid PatientWeight for sex=%s. Using fallback %.2f kg.",
            sex,
            weight_kg,
        )

    rph = ds.RadiopharmaceuticalInformationSequence[0]
    injected_dose = float(rph.RadionuclideTotalDose)
    half_life = float(rph.RadionuclideHalfLife)

    inj_time = parse_dicom_datetime(ds.StudyDate, rph.RadiopharmaceuticalStartTime)
    acq_time = parse_dicom_datetime(ds.StudyDate, ds.AcquisitionTime)

    if inj_time is None or acq_time is None:
        raise RuntimeError("Missing PET timing information")

    delta_t = (acq_time - inj_time).total_seconds()

    if getattr(ds, "DecayCorrection", "").upper() != "START":
        injected_dose *= decay_factor(delta_t, half_life)

    suv = (volume_bqml * weight_kg * 1000.0) / injected_dose
    return suv


# --------------------------------------------------
# Load PET series (correct geometry + scaling)
# --------------------------------------------------


def load_pet_series(dicom_files):
    datasets = [pydicom.dcmread(f) for f in dicom_files]

    # Orientation vectors (DICOM LPS)
    iop = np.array(datasets[0].ImageOrientationPatient, dtype=float)
    row = iop[:3]
    col = iop[3:]
    slice_dir = np.cross(row, col)

    # Sort slices along slice normal
    positions = np.array([d.ImagePositionPatient for d in datasets], dtype=float)
    distances = positions @ slice_dir
    order = np.argsort(distances)
    datasets = [datasets[i] for i in order]

    # Apply RescaleSlope/Intercept PER SLICE
    slices = []
    for ds in datasets:
        slope = float(ds.RescaleSlope)
        intercept = float(ds.RescaleIntercept)
        slices.append(ds.pixel_array.astype(np.float32) * slope + intercept)

    # Stack -> (z, y, x)
    volume_bqml = np.stack(slices, axis=0)

    # Reorder -> (x, y, z)
    volume_bqml = np.transpose(volume_bqml, (2, 1, 0))

    return volume_bqml, datasets


# --------------------------------------------------
# Affine (DICOM LPS → NIfTI RAS)
# --------------------------------------------------


def dicom_affine_from_series(datasets):
    ds0 = datasets[0]

    # Pixel spacing
    dy, dx = map(float, ds0.PixelSpacing)

    # Orientation (LPS)
    iop = np.array(ds0.ImageOrientationPatient, dtype=float)
    row = iop[:3]
    col = iop[3:]
    slice_dir = np.cross(row, col)

    # Slice spacing
    positions = np.array([d.ImagePositionPatient for d in datasets], dtype=float)
    distances = positions @ slice_dir
    slice_spacing = np.mean(np.diff(np.sort(distances)))

    affine_lps = np.eye(4)
    affine_lps[:3, 0] = row * dx
    affine_lps[:3, 1] = col * dy
    affine_lps[:3, 2] = slice_dir * slice_spacing
    affine_lps[:3, 3] = positions[0]

    # LPS → RAS
    lps_to_ras = np.diag([-1, -1, 1, 1])
    affine_ras = lps_to_ras @ affine_lps

    return affine_ras


# --------------------------------------------------
# Main traversal
# --------------------------------------------------


def process_root(input_root, output_root):
    os.makedirs(output_root, exist_ok=True)

    for patient_id in sorted(os.listdir(input_root)):
        patient_path = os.path.join(input_root, patient_id)
        if not os.path.isdir(patient_path):
            continue

        print(f"\nProcessing patient: {patient_id}")

        pet_series = defaultdict(list)

        for root, _, files in os.walk(patient_path):
            for f in files:
                full = os.path.join(root, f)
                if not is_dicom(full):
                    continue

                ds = pydicom.dcmread(full, stop_before_pixels=True)
                if ds.Modality == "PT":
                    key = (ds.SeriesInstanceUID, root)
                    pet_series[key].append(full)

        if not pet_series:
            print("  No PET series found.")
            continue

        for (_, folder), files in pet_series.items():
            print(f"  PET series found in: {folder}")

            try:
                volume_bqml, datasets = load_pet_series(files)
                average_weight_by_sex = compute_average_weight_by_sex(datasets)
                suv = compute_suvbw(volume_bqml, datasets[0], average_weight_by_sex=average_weight_by_sex)
                affine = dicom_affine_from_series(datasets)

                nii = nib.Nifti1Image(suv, affine)
                nii = nib.as_closest_canonical(nii)

                # Unique, flat output filename
                rel = os.path.relpath(folder, patient_path).replace(os.sep, "_")
                out_name = f"{patient_id}__{rel}__PET_SUV.nii.gz"
                out_path = os.path.join(output_root, out_name)

                nib.save(nii, out_path)
                print(f"    Saved: {out_path}")

            except Exception as e:
                print(f"    ❌ Failed series: {e}")


# --------------------------------------------------
# Run
# --------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert PET DICOM series under an input root to SUV NIfTI files."
    )
    parser.add_argument(
        "--input-root",
        required=True,
        help="Root folder containing patient subfolders with DICOM data.",
    )
    parser.add_argument(
        "--output-root",
        required=True,
        help="Output folder where converted PET SUV NIfTI files are written.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    process_root(args.input_root, args.output_root)
