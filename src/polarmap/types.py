"""Shared types and constants for LV PET polar-map generation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import numpy as np

EPS = 1e-8
MIN_LONG_BINS = 4
MIN_ANGLE_BINS = 8

DEFAULT_N_LONG = 36
DEFAULT_N_ANGLE = 48
DEFAULT_AHA_VMIN = 0.5
DEFAULT_AHA_VCENTER = 1.0
DEFAULT_AHA_VMAX = 2.5
DEFAULT_AHA_THRESHOLD = 1.5
# Percentile cutoff per tail for apex/base estimation on the LV long axis.
# 5.0 means [5th, 95th] percentiles; 0.0 means no cutoff (full min/max range).
DEFAULT_APEX_BASE_PERCENTILE_CUTOFF = 5.0


@dataclass(frozen=True)
class LongAxisModel:
    center_mm: np.ndarray
    axis_unit: np.ndarray
    apex_t_mm: float
    base_t_mm: float
    low_end_radius_mm: float
    high_end_radius_mm: float


@dataclass(frozen=True)
class PolarBasis:
    u: np.ndarray
    v: np.ndarray
    source: str


@dataclass(frozen=True)
class InputPaths:
    pet: Path
    myocardium_mask: Path
    lv_mask: Path
    rv_mask: Path | None
    septum_mask: Path | None
    out_dir: Path


class AhaRow(TypedDict):
    segment: int
    voxel_count: int
    suv_mean: float
    suv_max: float
