from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest


SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from run_dir_resolution import resolve_run_dir_after_ts  # noqa: E402


class PreprocessRunDirResolutionTests(unittest.TestCase):
    def test_prefers_marker_when_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_root = Path(tmp)
            existing = output_root / "run_20260101_120000"
            new_run = output_root / "run_20260101_120001"
            existing.mkdir()
            new_run.mkdir()
            marker = output_root / "ts_run_dir_marker.txt"
            marker.write_text(str(new_run), encoding="utf-8")

            resolved = resolve_run_dir_after_ts(
                output_root=output_root,
                known_run_names={existing.name},
                marker_path=marker,
            )
            self.assertEqual(new_run, resolved)

    def test_falls_back_to_newest_created_run_when_marker_is_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_root = Path(tmp)
            existing = output_root / "run_20260101_120000"
            created = output_root / "run_20260101_120001"
            existing.mkdir()
            created.mkdir()
            marker = output_root / "ts_run_dir_marker.txt"
            marker.write_text(str(output_root / "run_missing"), encoding="utf-8")

            resolved = resolve_run_dir_after_ts(
                output_root=output_root,
                known_run_names={existing.name},
                marker_path=marker,
            )
            self.assertEqual(created, resolved)


if __name__ == "__main__":
    unittest.main()
