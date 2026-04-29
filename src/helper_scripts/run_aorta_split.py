"""Tiny wrapper so aorta splitting can be called from another Python file."""

from __future__ import annotations

import logging
from pathlib import Path

from _bootstrap import ensure_src_on_path

ensure_src_on_path()

from aorta_split import split_aorta_file


def run(aorta_mask: str | Path, output_dir: str | Path) -> int:
    return split_aorta_file(Path(aorta_mask), Path(output_dir))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    transition = run("aorta.nii.gz", "out_dir")
    print(f"Transition slice: {transition}")
