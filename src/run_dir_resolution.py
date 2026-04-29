"""Utilities to resolve the active run_* directory after ts_dicom_pipeline."""

from __future__ import annotations

import logging
from pathlib import Path


logger = logging.getLogger(__name__)


def list_run_dirs(output_root: Path) -> list[Path]:
    return sorted(output_root.glob("run_*"), key=lambda p: p.stat().st_mtime)


def read_run_dir_marker(marker_path: Path | None) -> Path | None:
    if marker_path is None or not marker_path.exists():
        return None
    try:
        text = marker_path.read_text(encoding="utf-8").strip()
    except OSError as exc:
        logger.warning("Could not read run-dir marker %s (%s).", marker_path, exc)
        return None
    if not text:
        logger.warning("Run-dir marker is empty: %s", marker_path)
        return None
    run_dir = Path(text)
    if not run_dir.exists():
        logger.warning("Run-dir marker points to missing path: %s", run_dir)
        return None
    return run_dir


def resolve_run_dir_after_ts(
    output_root: Path,
    known_run_names: set[str],
    marker_path: Path | None = None,
) -> Path:
    marker_run_dir = read_run_dir_marker(marker_path)
    if marker_run_dir is not None:
        return marker_run_dir

    run_dirs = list_run_dirs(output_root)
    if not run_dirs:
        raise FileNotFoundError(f"No run_* directory found in {output_root}")

    created = [p for p in run_dirs if p.name not in known_run_names]
    if len(created) == 1:
        return created[0]
    if len(created) > 1:
        chosen = max(created, key=lambda p: p.stat().st_mtime)
        logger.warning(
            "Multiple new run_* directories detected after ts_dicom_pipeline; using newest: %s",
            chosen,
        )
        return chosen

    chosen = run_dirs[-1]
    logger.warning(
        "No newly created run_* directory detected; falling back to newest existing run dir: %s",
        chosen,
    )
    return chosen
