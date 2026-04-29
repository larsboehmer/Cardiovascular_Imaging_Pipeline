"""Batch entry point for preprocess_pipeline.py."""

from __future__ import annotations

import argparse
import logging
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger(__name__)
SCRIPT_DIR = Path(__file__).resolve().parent
RUN_BATCH_TRAVERSE_SCRIPT = SCRIPT_DIR / "run_batch_traverse.py"
PREPROCESS_PIPELINE_SCRIPT = SCRIPT_DIR / "preprocess_pipeline.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch runner for preprocess_pipeline.py")
    parser.add_argument(
        "--csv-path",
        required=True,
        type=Path,
        help="CSV file to append results to.",
    )
    parser.add_argument(
        "--root",
        type=Path,
        help="Root folder to discover CT/PET pairs from.",
    )
    parser.add_argument("--ct", type=Path, help="Legacy mode: one CT input folder/file.")
    parser.add_argument("--pet", type=Path, help="Legacy mode: one PET input folder/file.")
    parser.add_argument("--out", type=Path, help="Legacy mode: output root for this case.")
    parser.add_argument("--device", default="gpu", help="Legacy mode: device for preprocess_pipeline.")
    parser.add_argument(
        "--ts-force-exit",
        action="store_true",
        help="Pass --ts-force-exit to preprocess_pipeline.",
    )
    return parser.parse_args()


def _run_traversal(root: Path, csv_path: Path) -> None:
    cmd = [
        sys.executable,
        str(RUN_BATCH_TRAVERSE_SCRIPT),
        "--root",
        str(root),
        "--csv-path",
        str(csv_path),
    ]
    subprocess.run(cmd, check=True)


def _run_single_case(ct: Path, pet: Path, out: Path, csv_path: Path, device: str, ts_force_exit: bool) -> None:
    cmd = [
        sys.executable,
        str(PREPROCESS_PIPELINE_SCRIPT),
        "--ct",
        str(ct),
        "--pet",
        str(pet),
        "--out",
        str(out),
        "--csv-path",
        str(csv_path),
        "--device",
        str(device),
    ]
    if ts_force_exit:
        cmd.append("--ts-force-exit")
    subprocess.run(cmd, check=True)



def main() -> None:
    args = parse_args()
    if args.root is not None:
        logger.info("Running discovery traversal from root: %s", args.root)
        _run_traversal(args.root, args.csv_path)
        return

    if args.ct is None or args.pet is None or args.out is None:
        raise ValueError("Either --root must be set, or all of --ct, --pet, --out must be provided.")

    _run_single_case(
        args.ct,
        args.pet,
        args.out,
        args.csv_path,
        args.device,
        args.ts_force_exit,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    main()
