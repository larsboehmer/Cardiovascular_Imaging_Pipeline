from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import types
import unittest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _fake_dcmread(path: str, stop_before_pixels: bool = True) -> object:
    del stop_before_pixels
    data: dict[str, str] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        data[key.strip()] = value.strip()
    if not data:
        raise ValueError("Not a readable DICOM header stub")
    return types.SimpleNamespace(**data)


if "pydicom" not in sys.modules:
    fake_pydicom = types.ModuleType("pydicom")
    fake_pydicom.dcmread = _fake_dcmread
    sys.modules["pydicom"] = fake_pydicom

from case_discovery import discover_ct_pet_cases, discover_ct_pet_cases_with_issues  # noqa: E402
from run_batch_traverse import _build_case_runs  # noqa: E402


def _write_minimal_dicom(
    path: Path,
    *,
    modality: str,
    study_uid: str,
    series_uid: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        (
            f"Modality={modality}\n"
            f"StudyInstanceUID={study_uid}\n"
            f"SeriesInstanceUID={series_uid}\n"
            "PatientName=Unit^Test\n"
            "PatientID=1234\n"
        ),
        encoding="utf-8",
    )


def _write_non_dicom(path: Path, text: str = "not dicom") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


class CaseDiscoveryTests(unittest.TestCase):
    def test_pairs_cases_by_study_uid_across_separate_ct_pet_trees(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            study_a = "1.2.826.0.1.3680043.8.498.1001"
            study_b = "1.2.826.0.1.3680043.8.498.1002"
            _write_minimal_dicom(
                root / "CT" / "A" / "ct1.dcm",
                modality="CT",
                study_uid=study_a,
                series_uid="1.2.3.4.10",
            )
            _write_minimal_dicom(
                root / "PET" / "A" / "pt1.dcm",
                modality="PT",
                study_uid=study_a,
                series_uid="1.2.3.4.11",
            )
            _write_minimal_dicom(
                root / "CT" / "B" / "ct1.dcm",
                modality="CT",
                study_uid=study_b,
                series_uid="1.2.3.4.20",
            )
            _write_minimal_dicom(
                root / "PET" / "B" / "pt1.dcm",
                modality="PT",
                study_uid=study_b,
                series_uid="1.2.3.4.21",
            )

            cases = discover_ct_pet_cases(root)
            self.assertEqual(2, len(cases))
            by_study = {case.study_uid: case for case in cases}
            self.assertEqual(root / "CT" / "A", by_study[study_a].ct_dir)
            self.assertEqual(root / "PET" / "A", by_study[study_a].pet_dir)
            self.assertEqual(root / "CT" / "B", by_study[study_b].ct_dir)
            self.assertEqual(root / "PET" / "B", by_study[study_b].pet_dir)

            runs = _build_case_runs(root)
            self.assertEqual(2, len(runs))
            out_rels = {str(run.out_rel) for run in runs}
            self.assertEqual(2, len(out_rels))
            for rel in out_rels:
                self.assertTrue(rel.startswith("study_"))

    def test_prefers_largest_series_when_modality_is_ambiguous(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            study_uid = "1.2.826.0.1.3680043.8.498.2000"
            small_series_uid = "1.2.3.100"
            large_series_uid = "1.2.3.101"
            pet_series_uid = "1.2.3.200"

            _write_minimal_dicom(
                root / "case" / "ct_small" / "ct1.dcm",
                modality="CT",
                study_uid=study_uid,
                series_uid=small_series_uid,
            )
            for idx in range(3):
                _write_minimal_dicom(
                    root / "case" / "ct_large" / f"ct{idx}.dcm",
                    modality="CT",
                    study_uid=study_uid,
                    series_uid=large_series_uid,
                )
            _write_minimal_dicom(
                root / "case" / "pet" / "pt1.dcm",
                modality="PT",
                study_uid=study_uid,
                series_uid=pet_series_uid,
            )

            cases = discover_ct_pet_cases(root)
            self.assertEqual(1, len(cases))
            case = cases[0]
            self.assertEqual(root / "case" / "ct_large", case.ct_dir)
            self.assertEqual(large_series_uid, case.ct_series_uid)

    def test_prefers_series_by_dicom_count_not_total_folder_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            study_uid = "1.2.826.0.1.3680043.8.498.4000"
            small_series_uid = "1.2.3.400"
            large_series_uid = "1.2.3.401"
            pet_series_uid = "1.2.3.402"

            # Only 2 DICOM files here, plus many non-DICOM files.
            for idx in range(2):
                _write_minimal_dicom(
                    root / "case" / "ct_noisy" / f"ct{idx}.dcm",
                    modality="CT",
                    study_uid=study_uid,
                    series_uid=small_series_uid,
                )
            for idx in range(20):
                _write_non_dicom(root / "case" / "ct_noisy" / f"junk_{idx}.txt")

            # 3 clean DICOM files should win.
            for idx in range(3):
                _write_minimal_dicom(
                    root / "case" / "ct_clean" / f"ct{idx}.dcm",
                    modality="CT",
                    study_uid=study_uid,
                    series_uid=large_series_uid,
                )

            _write_minimal_dicom(
                root / "case" / "pet" / "pt1.dcm",
                modality="PT",
                study_uid=study_uid,
                series_uid=pet_series_uid,
            )

            cases = discover_ct_pet_cases(root)
            self.assertEqual(1, len(cases))
            self.assertEqual(root / "case" / "ct_clean", cases[0].ct_dir)
            self.assertEqual(large_series_uid, cases[0].ct_series_uid)

    def test_discovery_issues_report_unknown_modality_missing_uid_and_no_readable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # Valid case to ensure normal matching still works.
            study_uid = "1.2.826.0.1.3680043.8.498.5000"
            _write_minimal_dicom(
                root / "valid" / "ct" / "ct1.dcm",
                modality="CT",
                study_uid=study_uid,
                series_uid="1.2.3.500",
            )
            _write_minimal_dicom(
                root / "valid" / "pt" / "pt1.dcm",
                modality="PT",
                study_uid=study_uid,
                series_uid="1.2.3.501",
            )

            # Unknown modality.
            _write_minimal_dicom(
                root / "unknown_mod" / "u1.dcm",
                modality="MR",
                study_uid="1.2.826.0.1.3680043.8.498.5001",
                series_uid="1.2.3.510",
            )

            # Missing UID info.
            _write_non_dicom(
                root / "missing_uid" / "m1.dcm",
                text="Modality=CT\nPatientName=NoUid\n",
            )

            # No readable DICOM at all.
            _write_non_dicom(root / "no_readable" / "x.bin", text="xxxx")

            matches, issues = discover_ct_pet_cases_with_issues(root)
            self.assertEqual(1, len(matches))
            reasons = {issue.reason for issue in issues}
            self.assertIn("unknown_modality", reasons)
            self.assertIn("missing_uid", reasons)
            self.assertIn("no_readable_dicom", reasons)


if __name__ == "__main__":
    unittest.main()
