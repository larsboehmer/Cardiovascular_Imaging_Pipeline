"""Shared CT/PT case discovery utilities based on DICOM StudyInstanceUID."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from math import isfinite
import logging
import os
from pathlib import Path

from pydicom import dcmread


logger = logging.getLogger(__name__)

SKIP_DIR_NAMES = {"output", "out"}


@dataclass(frozen=True)
class SeriesCandidate:
    """One detected CT/PT series directory."""

    directory: Path
    modality: str
    study_uid: str
    series_uid: str
    file_count: int


@dataclass(frozen=True)
class CaseMatch:
    """Matched CT/PT pair for one StudyInstanceUID."""

    case_dir: Path
    ct_dir: Path
    pet_dir: Path
    study_uid: str
    ct_series_uid: str
    pet_series_uid: str


@dataclass(frozen=True)
class DiscoveryIssue:
    """One discovery anomaly or skip reason with optional context."""

    reason: str
    path: Path
    study_uid: str | None = None
    series_uid: str | None = None
    modality: str | None = None
    related_paths: tuple[Path, ...] = ()


def _to_positive_weight(value: object) -> float | None:
    try:
        weight = float(value)
    except (TypeError, ValueError):
        return None
    if weight <= 0 or not isfinite(weight):
        return None
    return weight


def _normalize_sex(raw: object | None) -> str:
    sex = str(raw or "").strip().upper()
    if sex.startswith("M"):
        return "M"
    if sex.startswith("F"):
        return "F"
    return "U"


def _compute_global_weight_by_sex(study_weights: dict[str, tuple[str, float]]) -> dict[str, float] | None:
    if not study_weights:
        return None
    sums = {"M": 0.0, "F": 0.0, "U": 0.0}
    counts = {"M": 0, "F": 0, "U": 0}
    for _sex, weight in study_weights.values():
        if _sex in sums and isfinite(weight) and weight > 0:
            sums[_sex] += weight
            counts[_sex] += 1
    total_count = sum(counts.values())
    total_sum = sums["M"] + sums["F"] + sums["U"]
    global_avg = total_sum / total_count if total_count > 0 else None
    means: dict[str, float] = {}
    for sex in ("M", "F", "U"):
        if counts[sex] > 0:
            means[sex] = sums[sex] / counts[sex]
        elif global_avg is not None:
            means[sex] = global_avg
    return means or None


def _normalize_modality(raw: object | None) -> str | None:
    modality = str(raw or "").upper().strip()
    if modality == "PET":
        return "PT"
    if modality in {"CT", "PT"}:
        return modality
    return None


def _common_path_depth(*paths: Path) -> int:
    common = Path(os.path.commonpath([str(path) for path in paths]))
    return len(common.parts)


def _choose_paired_series(
    ct_candidates: list[SeriesCandidate],
    pet_candidates: list[SeriesCandidate],
) -> tuple[SeriesCandidate, SeriesCandidate, int]:
    if len(ct_candidates) == 1 and len(pet_candidates) == 1:
        ct = ct_candidates[0]
        pet = pet_candidates[0]
        return ct, pet, _common_path_depth(ct.directory, pet.directory)

    ranked_pairs: list[tuple[int, int, str, str, SeriesCandidate, SeriesCandidate]] = []
    for ct_candidate in ct_candidates:
        for pet_candidate in pet_candidates:
            depth = _common_path_depth(ct_candidate.directory, pet_candidate.directory)
            score = (depth, ct_candidate.file_count + pet_candidate.file_count)
            ranked_pairs.append(
                (
                    score[0],
                    score[1],
                    str(ct_candidate.directory),
                    str(pet_candidate.directory),
                    ct_candidate,
                    pet_candidate,
                )
            )

    if not ranked_pairs:
        raise ValueError("No CT/PET pair candidates available.")

    ranked_pairs.sort(key=lambda item: (item[0], item[1], item[2], item[3]), reverse=True)
    _, _, _, _, ct_best, pet_best = ranked_pairs[0]
    return ct_best, pet_best, ranked_pairs[0][0]


def _stable_issue_key(
    *,
    reason: str,
    path: Path,
    study_uid: str | None,
    series_uid: str | None,
    modality: str | None,
    related_paths: tuple[Path, ...],
) -> tuple[str, str, str, str, str, tuple[str, ...]]:
    return (
        reason,
        str(path),
        study_uid or "",
        series_uid or "",
        modality or "",
        tuple(str(item) for item in related_paths),
    )


def _directory_for_series_files(files: list[Path], root: Path) -> Path:
    if not files:
        raise ValueError("Series has no files.")

    parent_count = Counter(item.parent for item in files)
    parent_dirs = sorted(parent_count.keys(), key=lambda item: str(item))

    if len(parent_count) == 1:
        return parent_dirs[0]

    common_dir = Path(os.path.commonpath([str(item) for item in parent_dirs]))
    if common_dir != root:
        return common_dir

    # Avoid collapsing to a high-level root when a series is split across multiple
    # directories. Prefer the most populated directory (deterministic tie-break).
    max_count = max(parent_count.values())
    best_dirs = [path for path, count in parent_count.items() if count == max_count]
    if len(best_dirs) == 1:
        return best_dirs[0]

    return sorted(best_dirs, key=lambda item: (len(item.parts), str(item)))[-1]


def _scan_series_candidates(
    root: Path,
    skip_names: set[str] | None = None,
) -> tuple[list[SeriesCandidate], list[DiscoveryIssue], dict[str, tuple[str, float]]]:
    skip_names = {name.lower() for name in (skip_names or SKIP_DIR_NAMES)}
    series_files: dict[tuple[str, str, str], list[Path]] = defaultdict(list)
    study_weights: dict[str, tuple[str, float]] = {}
    issues: list[DiscoveryIssue] = []
    seen_issue_keys: set[tuple[str, str, str, str, str, tuple[str, ...]]] = set()

    def _add_issue(
        *,
        reason: str,
        path: Path,
        study_uid: str | None = None,
        series_uid: str | None = None,
        modality: str | None = None,
        related_paths: tuple[Path, ...] = (),
    ) -> None:
        key = _stable_issue_key(
            reason=reason,
            path=path,
            study_uid=study_uid,
            series_uid=series_uid,
            modality=modality,
            related_paths=related_paths,
        )
        if key in seen_issue_keys:
            return
        seen_issue_keys.add(key)
        issues.append(
            DiscoveryIssue(
                reason=reason,
                path=path,
                study_uid=study_uid,
                series_uid=series_uid,
                modality=modality,
                related_paths=related_paths,
            )
        )

    for dirpath, dirnames, filenames in os.walk(root):
        current_dir = Path(dirpath)
        if current_dir.name.lower() in skip_names:
            dirnames[:] = []
            continue
        dirnames[:] = [name for name in dirnames if name.lower() not in skip_names]
        if not filenames:
            continue

        readable_in_dir = False
        for filename in sorted(filenames):
            file_path = current_dir / filename
            if not file_path.is_file():
                continue
            try:
                ds = dcmread(str(file_path), stop_before_pixels=True)
            except Exception:
                continue
            readable_in_dir = True

            raw_modality = getattr(ds, "Modality", None)
            modality = _normalize_modality(raw_modality)
            study_uid = str(getattr(ds, "StudyInstanceUID", "")).strip()
            series_uid = str(getattr(ds, "SeriesInstanceUID", "")).strip()
            if study_uid:
                weight = _to_positive_weight(getattr(ds, "PatientWeight", None))
                if weight is not None and study_uid not in study_weights:
                    sex = _normalize_sex(getattr(ds, "PatientSex", None))
                    study_weights[study_uid] = (sex, weight)

            if not study_uid or not series_uid:
                _add_issue(
                    reason="missing_uid",
                    path=current_dir,
                    study_uid=study_uid or None,
                    series_uid=series_uid or None,
                    modality=str(raw_modality or "").strip() or None,
                )
                continue

            if modality is None:
                _add_issue(
                    reason="unknown_modality",
                    path=current_dir,
                    study_uid=study_uid,
                    series_uid=series_uid,
                    modality=str(raw_modality or "").strip() or None,
                )
                continue

            series_files[(study_uid, series_uid, modality)].append(file_path)

        if not readable_in_dir:
            _add_issue(reason="no_readable_dicom", path=current_dir)

    candidates: list[SeriesCandidate] = []
    for (study_uid, series_uid, modality), files in sorted(series_files.items(), key=lambda item: item[0]):
        series_dir = _directory_for_series_files(files, root=root)
        parent_dirs = tuple(sorted({item.parent for item in files}, key=lambda item: str(item)))
        if len(parent_dirs) > 1:
            _add_issue(
                reason="series_spans_multiple_dirs",
                path=series_dir,
                study_uid=study_uid,
                series_uid=series_uid,
                modality=modality,
                related_paths=parent_dirs,
            )
        candidates.append(
            SeriesCandidate(
                directory=series_dir,
                modality=modality,
                study_uid=study_uid,
                series_uid=series_uid,
                file_count=len(files),
            )
        )

    issues.sort(
        key=lambda item: (
            item.reason,
            item.study_uid or "",
            item.series_uid or "",
            str(item.path),
        )
    )
    return candidates, issues, study_weights


def iter_series_candidates(root: Path, skip_names: set[str] | None = None) -> list[SeriesCandidate]:
    """Collect CT/PT series candidates by scanning readable DICOM files."""
    candidates, _issues, _study_weights = _scan_series_candidates(root, skip_names=skip_names)
    return candidates


def _pick_primary_series(
    candidates: list[SeriesCandidate],
    *,
    modality: str,
    study_uid: str,
) -> SeriesCandidate:
    ranked = sorted(candidates, key=lambda item: (-item.file_count, str(item.directory)))
    if len(ranked) > 1:
        logger.warning(
            "Study %s has %d %s series; using largest %s (%d files).",
            study_uid,
            len(ranked),
            modality,
            ranked[0].directory,
            ranked[0].file_count,
        )
    return ranked[0]


def _build_case_matches(
    candidates: list[SeriesCandidate],
    issues: list[DiscoveryIssue],
    root: Path,
) -> tuple[list[CaseMatch], list[DiscoveryIssue]]:
    by_study: dict[str, list[SeriesCandidate]] = defaultdict(list)
    for candidate in candidates:
        by_study[candidate.study_uid].append(candidate)

    matches: list[CaseMatch] = []
    for study_uid, series in sorted(by_study.items(), key=lambda item: item[0]):
        ct_candidates = [item for item in series if item.modality == "CT"]
        pet_candidates = [item for item in series if item.modality == "PT"]
        if not ct_candidates or not pet_candidates:
            reason = "missing_ct" if not ct_candidates else "missing_pt"
            related_paths = tuple(sorted({item.directory for item in series}, key=lambda item: str(item)))
            issue_path = related_paths[0] if related_paths else root
            issues.append(
                DiscoveryIssue(
                    reason=reason,
                    path=issue_path,
                    study_uid=study_uid,
                    related_paths=related_paths,
                )
            )
            logger.warning(
                "Study %s skipped (%s).",
                study_uid,
                reason,
            )
            continue

        try:
            ct_series, pet_series, path_overlap = _choose_paired_series(ct_candidates, pet_candidates)
        except ValueError:
            issues.append(
                DiscoveryIssue(
                    reason="no_ct_pet_pair",
                    path=series[0].directory,
                    study_uid=study_uid,
                )
            )
            logger.warning("Study %s skipped (no_ct_pet_pair).", study_uid)
            continue
        if len(ct_candidates) > 1 or len(pet_candidates) > 1:
            logger.info(
                "Study %s has multiple CT/PET candidates; selected CT=%s PET=%s with directory overlap depth=%d.",
                study_uid,
                ct_series.directory,
                pet_series.directory,
                path_overlap,
            )
        case_dir = Path(os.path.commonpath([ct_series.directory, pet_series.directory]))
        matches.append(
            CaseMatch(
                case_dir=case_dir,
                ct_dir=ct_series.directory,
                pet_dir=pet_series.directory,
                study_uid=study_uid,
                ct_series_uid=ct_series.series_uid,
                pet_series_uid=pet_series.series_uid,
            )
        )

    matches.sort(key=lambda item: (str(item.case_dir), item.study_uid))
    issues.sort(
        key=lambda item: (
            item.reason,
            item.study_uid or "",
            item.series_uid or "",
            str(item.path),
        )
    )
    return matches, issues


def discover_ct_pet_cases_with_issues(
    root: Path,
    skip_names: set[str] | None = None,
) -> tuple[list[CaseMatch], list[DiscoveryIssue]]:
    candidates, issues, _study_weights = _scan_series_candidates(root, skip_names=skip_names)
    return _build_case_matches(candidates, issues, root)


def discover_ct_pet_cases_with_issues_and_global_weight(
    root: Path,
    skip_names: set[str] | None = None,
) -> tuple[list[CaseMatch], list[DiscoveryIssue], dict[str, float] | None]:
    candidates, issues, study_weights = _scan_series_candidates(root, skip_names=skip_names)
    matches, issues = _build_case_matches(candidates, issues, root)
    return matches, issues, _compute_global_weight_by_sex(study_weights)


def discover_ct_pet_cases(root: Path, skip_names: set[str] | None = None) -> list[CaseMatch]:
    """Match CT/PT case pairs by StudyInstanceUID."""
    matches, _issues, _mean_weight = discover_ct_pet_cases_with_issues_and_global_weight(
        root,
        skip_names=skip_names,
    )
    return matches


def study_uid_tag(study_uid: str, *, prefix: str = "study") -> str:
    """Filesystem-safe deterministic tag for a StudyInstanceUID."""
    safe = "".join(ch if ch.isalnum() else "_" for ch in study_uid).strip("_")
    if not safe:
        safe = "unknown"
    return f"{prefix}_{safe}"
