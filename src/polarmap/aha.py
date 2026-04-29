"""AHA-17 segmentation and visual output for LV PET polar maps."""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Literal

import numpy as np

from .types import AhaRow, EPS

logger = logging.getLogger(__name__)

MetricKey = Literal["suv_mean", "suv_max"]
ScaleTuple = tuple[float, float, float, float]
RELATIVE_VMIN = 0.0
RELATIVE_VCENTER = 70.0
RELATIVE_VMAX = 100.0
RELATIVE_THRESHOLD = 70.0


def compute_aha17(values: np.ndarray, s: np.ndarray, theta: np.ndarray) -> list[AhaRow]:
    theta_deg = np.degrees(theta) % 360.0
    segment = np.full(values.shape, -1, dtype=np.int16)

    cap = s < (1.0 / 6.0)
    apical = (s >= (1.0 / 6.0)) & (s < (1.0 / 3.0))
    mid = (s >= (1.0 / 3.0)) & (s < (2.0 / 3.0))
    basal = s >= (2.0 / 3.0)

    # Shift angular bins so segment numbering matches the visual template:
    # basal/mid segment 1/7 centered at 90 deg (top),
    # apical segment 13 centered at 90 deg.
    theta6 = np.mod(theta_deg - 60.0, 360.0)
    theta4 = np.mod(theta_deg - 45.0, 360.0)

    segment[cap] = 17
    segment[apical] = 13 + np.floor(theta4[apical] / 90.0).astype(np.int16)
    segment[mid] = 7 + np.floor(theta6[mid] / 60.0).astype(np.int16)
    segment[basal] = 1 + np.floor(theta6[basal] / 60.0).astype(np.int16)

    rows: list[AhaRow] = []
    for seg_id in range(1, 18):
        sel = segment == seg_id
        count = int(sel.sum())
        if count == 0:
            rows.append(
                {
                    "segment": seg_id,
                    "voxel_count": 0,
                    "suv_mean": float("nan"),
                    "suv_max": float("nan"),
                }
            )
            continue
        seg_vals = values[sel]
        rows.append(
            {
                "segment": seg_id,
                "voxel_count": count,
                "suv_mean": float(seg_vals.mean()),
                "suv_max": float(seg_vals.max()),
            }
        )
    return rows


def _aha_segment_angles() -> dict[int, tuple[float, float]]:
    angles: dict[int, tuple[float, float]] = {}

    basal_centers = [90.0, 150.0, 210.0, 270.0, 330.0, 30.0]
    for seg, center in enumerate(basal_centers, start=1):
        angles[seg] = (center - 30.0, center + 30.0)

    mid_centers = [90.0, 150.0, 210.0, 270.0, 330.0, 30.0]
    for idx, center in enumerate(mid_centers, start=7):
        angles[idx] = (center - 30.0, center + 30.0)

    apical_centers = [90.0, 180.0, 270.0, 0.0]
    for idx, center in enumerate(apical_centers, start=13):
        angles[idx] = (center - 45.0, center + 45.0)

    angles[17] = (0.0, 360.0)
    return angles


def _aha_segment_radii() -> dict[int, tuple[float, float]]:
    radii: dict[int, tuple[float, float]] = {}
    for seg in range(1, 7):
        radii[seg] = (2.0 / 3.0, 1.0)
    for seg in range(7, 13):
        radii[seg] = (1.0 / 3.0, 2.0 / 3.0)
    for seg in range(13, 17):
        radii[seg] = (1.0 / 6.0, 1.0 / 3.0)
    radii[17] = (0.0, 1.0 / 6.0)
    return radii


def _aha_label_xy(
    seg_id: int,
    angles: dict[int, tuple[float, float]],
    radii: dict[int, tuple[float, float]],
) -> tuple[float, float]:
    if seg_id == 17:
        # Center segment value should be centered in the bullseye.
        return 0.0, 0.0
    theta1, theta2 = angles[seg_id]
    angle = 0.5 * (theta1 + theta2)
    angle_rad = np.deg2rad(angle)
    r_in, r_out = radii[seg_id]
    r = 0.5 * (r_in + r_out)
    return float(r * np.cos(angle_rad)), float(r * np.sin(angle_rad))


def _aha_rows_to_metric_map(
    aha_rows: list[AhaRow],
    metric_key: MetricKey,
) -> dict[int, float]:
    return {int(row["segment"]): float(row[metric_key]) for row in aha_rows}


def _finite_metric_values(
    aha_rows: list[AhaRow],
    metric_key: MetricKey,
) -> np.ndarray:
    values = np.array([float(row[metric_key]) for row in aha_rows], dtype=np.float64)
    return values[np.isfinite(values)]


def _ensure_valid_scale(vmin: float, vcenter: float, vmax: float) -> tuple[float, float, float]:
    span = vmax - vmin
    if not np.isfinite(span) or span <= 0.0:
        center = 1.0 if not np.isfinite(vcenter) else float(vcenter)
        half = max(abs(center) * 0.1, 0.1)
        return center - half, center, center + half

    min_span = max(abs(vcenter) * 0.05, 0.1)
    if span < min_span:
        half = 0.5 * min_span
        vmin = vcenter - half
        vmax = vcenter + half

    if not (vmin < vcenter < vmax):
        vcenter = 0.5 * (vmin + vmax)

    eps = max(EPS, (vmax - vmin) * 1e-6)
    if vcenter <= vmin:
        vcenter = vmin + eps
    if vcenter >= vmax:
        vcenter = vmax - eps
    if vmin >= vcenter:
        vmin = vcenter - eps
    if vmax <= vcenter:
        vmax = vcenter + eps
    return float(vmin), float(vcenter), float(vmax)


def compute_adaptive_scale(
    aha_rows: list[AhaRow],
    metric_key: MetricKey,
    *,
    low_percentile: float = 5.0,
    high_percentile: float = 95.0,
) -> ScaleTuple:
    values = _finite_metric_values(aha_rows, metric_key)
    if values.size == 0:
        return _ensure_valid_scale(0.5, 1.0, 2.5) + (1.0,)

    vmin = float(np.percentile(values, low_percentile))
    vmax = float(np.percentile(values, high_percentile))
    vcenter = float(np.median(values))
    vmin, vcenter, vmax = _ensure_valid_scale(vmin, vcenter, vmax)
    return vmin, vcenter, vmax, vcenter


def build_relative_aha_rows(
    aha_rows: list[AhaRow],
) -> tuple[list[AhaRow], float | None, float | None]:
    mean_values = _finite_metric_values(aha_rows, "suv_mean")
    max_values = _finite_metric_values(aha_rows, "suv_max")
    mean_ref = float(np.max(mean_values)) if mean_values.size > 0 else float("nan")
    max_ref = float(np.max(max_values)) if max_values.size > 0 else float("nan")

    rows: list[AhaRow] = []
    for row in aha_rows:
        mean_value = float(row["suv_mean"])
        max_value = float(row["suv_max"])
        rel_mean = float("nan")
        rel_max = float("nan")
        if np.isfinite(mean_value) and np.isfinite(mean_ref) and mean_ref > 0.0:
            rel_mean = 100.0 * mean_value / mean_ref
        if np.isfinite(max_value) and np.isfinite(max_ref) and max_ref > 0.0:
            rel_max = 100.0 * max_value / max_ref
        rows.append(
            {
                "segment": int(row["segment"]),
                "voxel_count": int(row["voxel_count"]),
                "suv_mean": rel_mean,
                "suv_max": rel_max,
            }
        )

    return (
        rows,
        float(mean_ref) if np.isfinite(mean_ref) else None,
        float(max_ref) if np.isfinite(max_ref) else None,
    )


def _label_color_for_face(face_rgba: tuple[float, float, float, float]) -> str:
    r, g, b, _ = face_rgba
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "black" if luminance > 0.56 else "white"


def _value_text(seg_val: float) -> str:
    if np.isfinite(seg_val):
        return f"{seg_val:.1f}"
    return "na"


def _value_font_size(seg_id: int) -> float:
    if seg_id == 17:
        return 7.2
    if seg_id >= 13:
        return 7.0
    return 8.4


def _segment_ring(seg_id: int) -> Literal["basal", "mid", "apical", "cap"]:
    if 1 <= seg_id <= 6:
        return "basal"
    if 7 <= seg_id <= 12:
        return "mid"
    if 13 <= seg_id <= 16:
        return "apical"
    if seg_id == 17:
        return "cap"
    raise ValueError(f"Unsupported AHA segment id: {seg_id}")


def _segment_id_badge_pad(seg_id: int) -> float:
    ring = _segment_ring(seg_id)
    if ring == "apical":
        return 0.15
    if ring == "mid":
        return 0.14
    if ring == "basal":
        return 0.13
    return 0.14


def _segment_id_below_value_offset(seg_id: int) -> float:
    ring = _segment_ring(seg_id)
    if ring == "apical":
        return 0.048
    if ring == "mid":
        return 0.056
    if ring == "basal":
        return 0.064
    return 0.052


def _compute_segment_id_positions(
    angles: dict[int, tuple[float, float]],
    radii: dict[int, tuple[float, float]],
) -> dict[int, tuple[float, float]]:
    positions: dict[int, tuple[float, float]] = {}
    for seg_id in range(1, 18):
        value_x, value_y = _aha_label_xy(seg_id, angles, radii)
        positions[seg_id] = (value_x, value_y - _segment_id_below_value_offset(seg_id))
    return positions


def _segment_id_font_size(seg_id: int) -> float:
    if seg_id == 17:
        return 5.6
    if seg_id >= 13:
        return 5.3
    if seg_id >= 7:
        return 5.4
    return 5.5


def _segment_id_text(seg_id: int) -> str:
    return str(seg_id)


def _segment_id_badge_style(
    _face_rgba: tuple[float, float, float, float],
) -> tuple[str, str, tuple[float, float, float, float]]:
    # Keep segment ids visually neutral and consistent across all segment colors.
    return "#5f6368", "#7a7a7a", (0.88, 0.88, 0.88, 0.92)


def save_aha_bullseye_png(
    path: Path,
    aha_rows: list[AhaRow],
    *,
    metric_key: MetricKey,
    vmin: float,
    vcenter: float,
    vmax: float,
    threshold_value: float,
    show_values: bool = False,
) -> bool:
    try:
        import matplotlib.pyplot as plt
        from matplotlib import cm, colors
        from matplotlib.colors import LinearSegmentedColormap
        from matplotlib.patches import Wedge
        from matplotlib import patheffects
    except Exception as exc:  # pragma: no cover - depends on runtime env
        logger.warning("matplotlib not available (%s). Skipping AHA bullseye PNG.", exc)
        return False

    if not (vmin < vcenter < vmax):
        raise ValueError("AHA color scale requires vmin < vcenter < vmax.")
    if not (vmin <= threshold_value <= vmax):
        raise ValueError("AHA threshold marker must be within [vmin, vmax].")

    seg_to_value = _aha_rows_to_metric_map(aha_rows, metric_key)
    angles = _aha_segment_angles()
    radii = _aha_segment_radii()

    norm = colors.TwoSlopeNorm(vmin=vmin, vcenter=vcenter, vmax=vmax)
    cmap = LinearSegmentedColormap.from_list(
        "lv_pet_diverging",
        ["#2c63a2", "#e9e9e9", "#c42b2d"],
        N=256,
    )
    metric_label = "SUV mean" if metric_key == "suv_mean" else "SUV max"
    title_suffix = "value centered, id below value" if show_values else "segment number"
    id_positions = _compute_segment_id_positions(angles, radii) if show_values else {}

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.set_aspect("equal")
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-1.08, 1.08)
    ax.axis("off")
    ax.set_title(f"AHA 17-Segment LV Bullseye ({metric_label}, {title_suffix})")

    for seg_id in range(1, 18):
        theta1, theta2 = angles[seg_id]
        r_in, r_out = radii[seg_id]
        seg_val = seg_to_value.get(seg_id, float("nan"))
        if not np.isfinite(seg_val):
            face = (0.86, 0.86, 0.86, 1.0)
        else:
            clipped = float(np.clip(seg_val, vmin, vmax))
            face = cmap(norm(clipped))
        patch = Wedge(
            center=(0.0, 0.0),
            r=r_out,
            theta1=theta1,
            theta2=theta2,
            width=(r_out - r_in),
            facecolor=face,
            edgecolor="black",
            linewidth=1.2,
        )
        ax.add_patch(patch)
        value_x, value_y = _aha_label_xy(seg_id, angles, radii)
        value_color = _label_color_for_face(face)
        if show_values:
            txt = ax.text(
                value_x,
                value_y,
                _value_text(seg_val),
                ha="center",
                va="center",
                fontsize=_value_font_size(seg_id),
                color=value_color,
                fontweight="semibold",
                zorder=4,
            )
            halo_color = "black" if value_color == "white" else "white"
            txt.set_path_effects(
                [patheffects.withStroke(linewidth=1.25, foreground=halo_color, alpha=0.34)]
            )
            id_x, id_y = id_positions[seg_id]
            id_color, badge_edge, badge_face = _segment_id_badge_style(face)
            ax.text(
                id_x,
                id_y,
                _segment_id_text(seg_id),
                ha="center",
                va="center",
                fontsize=_segment_id_font_size(seg_id),
                color=id_color,
                fontweight="semibold",
                zorder=5,
                bbox={
                    "boxstyle": f"circle,pad={_segment_id_badge_pad(seg_id):.2f}",
                    "fc": badge_face,
                    "ec": badge_edge,
                    "lw": 0.90,
                },
            )
        else:
            ax.text(
                value_x,
                value_y,
                str(seg_id),
                ha="center",
                va="center",
                fontsize=10.0,
                color=value_color,
                fontweight="semibold",
                zorder=4,
            )

    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.048, pad=0.04)
    cbar.set_label(metric_label)
    tick_values = sorted(set([vmin, vcenter, threshold_value, vmax]))
    cbar.set_ticks(tick_values)
    cbar.ax.axhline(vcenter, color="black", linewidth=1.6)
    if abs(threshold_value - vcenter) > EPS:
        cbar.ax.axhline(threshold_value, color="black", linewidth=1.2, linestyle="--")

    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return True


def save_aha_csv(path: Path, aha_rows: list[AhaRow]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["segment", "voxel_count", "suv_mean", "suv_max"])
        for row in aha_rows:
            mean = row["suv_mean"]
            max_value = row["suv_max"]
            mean_text = "" if not np.isfinite(mean) else f"{float(mean):.6f}"
            max_text = "" if not np.isfinite(max_value) else f"{float(max_value):.6f}"
            writer.writerow([row["segment"], row["voxel_count"], mean_text, max_text])


def save_aha_relative_csv(path: Path, aha_rows: list[AhaRow]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["segment", "voxel_count", "suv_mean_pct_of_case_max", "suv_max_pct_of_case_max"])
        for row in aha_rows:
            mean = row["suv_mean"]
            max_value = row["suv_max"]
            mean_text = "" if not np.isfinite(mean) else f"{float(mean):.6f}"
            max_text = "" if not np.isfinite(max_value) else f"{float(max_value):.6f}"
            writer.writerow([row["segment"], row["voxel_count"], mean_text, max_text])


def write_aha_outputs(
    *,
    out_dir: Path,
    aha_rows: list[AhaRow],
    mean_scale: ScaleTuple,
    max_scale: ScaleTuple,
    write_relative_outputs: bool,
) -> tuple[bool, bool, bool, bool]:
    save_aha_csv(out_dir / "aha17.csv", aha_rows)
    mean_vmin, mean_vcenter, mean_vmax, mean_threshold = mean_scale
    max_vmin, max_vcenter, max_vmax, max_threshold = max_scale
    mean_written = save_aha_bullseye_png(
        out_dir / "aha17_bullseye_suv_mean.png",
        aha_rows,
        metric_key="suv_mean",
        vmin=mean_vmin,
        vcenter=mean_vcenter,
        vmax=mean_vmax,
        threshold_value=mean_threshold,
    )
    max_written = save_aha_bullseye_png(
        out_dir / "aha17_bullseye_suv_max.png",
        aha_rows,
        metric_key="suv_max",
        vmin=max_vmin,
        vcenter=max_vcenter,
        vmax=max_vmax,
        threshold_value=max_threshold,
    )
    mean_annotated_written = save_aha_bullseye_png(
        out_dir / "aha17_bullseye_suv_mean_annotated.png",
        aha_rows,
        metric_key="suv_mean",
        vmin=mean_vmin,
        vcenter=mean_vcenter,
        vmax=mean_vmax,
        threshold_value=mean_threshold,
        show_values=True,
    )
    max_annotated_written = save_aha_bullseye_png(
        out_dir / "aha17_bullseye_suv_max_annotated.png",
        aha_rows,
        metric_key="suv_max",
        vmin=max_vmin,
        vcenter=max_vcenter,
        vmax=max_vmax,
        threshold_value=max_threshold,
        show_values=True,
    )
    if write_relative_outputs:
        rel_rows, mean_ref, max_ref = build_relative_aha_rows(aha_rows)
        save_aha_relative_csv(out_dir / "aha17_relative.csv", rel_rows)
        save_aha_bullseye_png(
            out_dir / "aha17_bullseye_suv_mean_relative.png",
            rel_rows,
            metric_key="suv_mean",
            vmin=RELATIVE_VMIN,
            vcenter=RELATIVE_VCENTER,
            vmax=RELATIVE_VMAX,
            threshold_value=RELATIVE_THRESHOLD,
        )
        save_aha_bullseye_png(
            out_dir / "aha17_bullseye_suv_max_relative.png",
            rel_rows,
            metric_key="suv_max",
            vmin=RELATIVE_VMIN,
            vcenter=RELATIVE_VCENTER,
            vmax=RELATIVE_VMAX,
            threshold_value=RELATIVE_THRESHOLD,
        )
        save_aha_bullseye_png(
            out_dir / "aha17_bullseye_suv_mean_relative_annotated.png",
            rel_rows,
            metric_key="suv_mean",
            vmin=RELATIVE_VMIN,
            vcenter=RELATIVE_VCENTER,
            vmax=RELATIVE_VMAX,
            threshold_value=RELATIVE_THRESHOLD,
            show_values=True,
        )
        save_aha_bullseye_png(
            out_dir / "aha17_bullseye_suv_max_relative_annotated.png",
            rel_rows,
            metric_key="suv_max",
            vmin=RELATIVE_VMIN,
            vcenter=RELATIVE_VCENTER,
            vmax=RELATIVE_VMAX,
            threshold_value=RELATIVE_THRESHOLD,
            show_values=True,
        )
        logger.info(
            "AHA relative outputs written (%% of case max): mean_ref=%.4f, max_ref=%.4f",
            mean_ref if mean_ref is not None else float("nan"),
            max_ref if max_ref is not None else float("nan"),
        )
    return mean_written, max_written, mean_annotated_written, max_annotated_written
