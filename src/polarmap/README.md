# Polarmap Module Layout

This folder contains the LV PET polar-map implementation used by `src/polarmaps.py`.

## Runtime Requirements

- Python dependencies are provided through the project `requirements.txt`.
- `matplotlib` is required for PNG outputs (`polar_map.png` and AHA bullseye PNGs).
- Inputs must be in PET image space (the loader resamples masks to PET grid).

## Modules

- `types.py`: shared dataclasses, typed dicts, and constants.
- `inputs.py`: resolves CLI/run-directory inputs and validates required files.
- `geometry.py`: coordinate conversion, long-axis estimation, polar basis, and voxel-to-bullseye binning.
- `aha.py`: AHA-17 segmentation and AHA bullseye outputs (`suv_mean`, `suv_max`).
- `outputs.py`: generic outputs (`polar_map.csv/png`, metadata) and PET-grid mask loading.

## Data Flow

1. `polarmaps.py` parses CLI arguments.
2. `inputs.resolve_inputs(...)` locates PET + masks and output folder.
3. `outputs.load_masks_on_pet_grid(...)` resamples masks onto PET space.
4. `geometry.estimate_long_axis(...)` + `geometry.build_polar_basis(...)` define LV coordinates.
5. `geometry.compute_polar_map(...)` creates continuous polar bins and values.
6. `aha.compute_aha17(...)` aggregates voxel values into AHA-17 segments.
7. `outputs.*` and `aha.write_aha_outputs(...)` write CSV/PNG/JSON artifacts.

## CLI Usage

Run on an existing preprocessing run directory:

```bash
python src/polarmaps.py --run-dir /path/to/run_YYYYMMDD_HHMMSS
```

Alternative explicit mode (without `--run-dir`):

```bash
python src/polarmaps.py \
  --pet /path/to/pet_suv.nii.gz \
  --myocardium-mask /path/to/heart_myocardium.nii.gz \
  --lv-mask /path/to/heart_ventricle_left.nii.gz \
  --out /path/to/polarmap_output
```

Useful toggles:

- `--nearest-fill`: fills empty bins in `polar_map.csv`, `polar_map.npy`, and `polar_map.png` via nearest-neighbor interpolation (default: disabled).
- `--no-nearest-fill`: keeps empty bins as empty/NaN in polar-map exports.
- `--percentile-cutoff 5.0` (default): uses symmetric apex/base cutoff via percentiles (5th/95th).
- `--no-percentile-cutoff`: disables cutoff and uses full min/max apex-base range.
- `--aha-scale-mode adaptive-relative` (default): adaptive per-case SUV scale plus additional relative (% of case max) AHA outputs.
- `--aha-scale-mode adaptive`: adaptive per-case SUV scale only.
- `--aha-scale-mode fixed`: fixed AHA scale using `--aha-vmin`, `--aha-vcenter`, `--aha-vmax`, `--aha-threshold`.
- `--no-aha`: skips AHA-17 output generation.

### AHA Scale Modes

| Mode | Scale behavior | Typical use |
| --- | --- | --- |
| `fixed` | Uses manual `--aha-vmin`, `--aha-vcenter`, `--aha-vmax`, `--aha-threshold` exactly. | Strict cross-case visual comparability and publication-style fixed legends. |
| `adaptive` | Computes per-case SUV scales from configured low/high percentiles (`--aha-adaptive-low-percentile`, `--aha-adaptive-high-percentile`) with median-centered color mapping. | Best per-case contrast when absolute case-to-case comparability is less important. |
| `adaptive-relative` (default) | Produces adaptive absolute outputs and additional relative outputs normalized to `% of case max` (`aha17_relative.csv`, relative bullseyes). | Balanced workflow: good case readability plus relative comparison outputs. |

Scale mode quick recommendations:

- Use `fixed` for side-by-side cohorts where all maps must share one absolute legend.
- Use `adaptive` for exploratory single-case review.
- Use `adaptive-relative` for routine analysis where relative perfusion pattern comparison is needed.

AHA outputs include:

- `aha17.csv`
- `aha17_bullseye_suv_mean.png`
- `aha17_bullseye_suv_max.png`
- `aha17_bullseye_suv_mean_annotated.png` (segment number + value)
- `aha17_bullseye_suv_max_annotated.png` (segment number + value)
- `aha17_relative.csv` (when `--aha-scale-mode adaptive-relative`)
- `aha17_bullseye_suv_mean_relative.png` (when `--aha-scale-mode adaptive-relative`)
- `aha17_bullseye_suv_max_relative.png` (when `--aha-scale-mode adaptive-relative`)
- `aha17_bullseye_suv_mean_relative_annotated.png` (when `--aha-scale-mode adaptive-relative`)
- `aha17_bullseye_suv_max_relative_annotated.png` (when `--aha-scale-mode adaptive-relative`)

## Validation

There is currently no dedicated standalone `polarmap_validate.py` script in this repository.
For debugging, use:

- `metadata.json` in each `polarmap` output directory (axis model + runtime settings),
- `polar_map.csv`/`polar_map.npy` for empty-bin and value checks,
- pipeline logs (`ts_subprocess.log`, `polarmap_subprocess.log`) for processing diagnostics.
