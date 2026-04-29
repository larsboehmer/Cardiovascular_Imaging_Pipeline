"""Input path resolution for LV PET polar-map generation."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from .types import InputPaths

logger = logging.getLogger(__name__)


def _latest_nifti(folder: Path) -> Path:
    files = sorted(folder.glob("*.nii*"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise FileNotFoundError(f"No NIfTI found in {folder}")
    return files[-1]


def _resolve_pet_path(run_dir: Path) -> Path:
    pet_dir = run_dir / "pet_nifti"
    exact = pet_dir / "pet_suv.nii.gz"
    if exact.exists():
        return exact
    if pet_dir.exists():
        return _latest_nifti(pet_dir)
    raise FileNotFoundError(f"PET directory not found: {pet_dir}")


def _resolve_optional_input(path: Path | None, run_dir: Path | None, fallback_relpath: str) -> Path | None:
    if path is not None:
        return path
    if run_dir is None:
        return None
    candidate = run_dir / fallback_relpath
    return candidate if candidate.exists() else None


def _require_existing(path: Path | None, label: str) -> Path:
    if path is None:
        raise ValueError(f"{label} is required but not provided.")
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")
    return path


def _validate_optional_path(path: Path | None, label: str) -> Path | None:
    if path is not None and not path.exists():
        logger.warning("%s does not exist and will be ignored: %s", label, path)
        return None
    return path


def resolve_inputs(args: argparse.Namespace) -> InputPaths:
    run_dir: Path | None = args.run_dir
    if run_dir is None and (args.pet is None or args.myocardium_mask is None or args.lv_mask is None):
        raise ValueError("Provide --run-dir or provide --pet --myocardium-mask --lv-mask.")

    if run_dir is not None and not run_dir.exists():
        raise FileNotFoundError(f"Run directory does not exist: {run_dir}")

    pet_path = args.pet if args.pet is not None else (_resolve_pet_path(run_dir) if run_dir is not None else None)
    myo_path = args.myocardium_mask if args.myocardium_mask is not None else (
        run_dir / "heart_myocardium.nii.gz" if run_dir is not None else None
    )
    lv_path = args.lv_mask if args.lv_mask is not None else (
        run_dir / "heart_ventricle_left.nii.gz" if run_dir is not None else None
    )
    rv_path = _resolve_optional_input(args.rv_mask, run_dir, "heart_ventricle_right.nii.gz")
    septum_path = _resolve_optional_input(args.septum_mask, run_dir, "septum_split/septum.nii.gz")

    out_dir = args.out or (run_dir / "polarmap" if run_dir is not None else Path.cwd() / "polarmap")
    out_dir.mkdir(parents=True, exist_ok=True)

    pet_path = _require_existing(pet_path, "PET NIfTI")
    myo_path = _require_existing(myo_path, "Myocardium mask")
    lv_path = _require_existing(lv_path, "LV mask")
    rv_path = _validate_optional_path(rv_path, "RV mask")
    septum_path = _validate_optional_path(septum_path, "Septum mask")

    return InputPaths(
        pet=pet_path,
        myocardium_mask=myo_path,
        lv_mask=lv_path,
        rv_mask=rv_path,
        septum_mask=septum_path,
        out_dir=out_dir,
    )
