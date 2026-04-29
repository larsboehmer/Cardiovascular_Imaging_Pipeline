# AI for Cardiovascular Imaging

End-to-end CT/PET preprocessing pipeline with:

1. CT segmentation via TotalSegmentator
2. PET DICOM -> SUV NIfTI conversion
3. Post-processing masks (aorta split, septum split, chamber shells, SVC core)
4. Metrics export to CSV
5. Optional LV polar-map + AHA-17 outputs

## Supported Environment

- Primary target: Linux
- Python: 3.10 or newer
- GPU is optional; CPU-only execution is supported

## Linux Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Initialize a metrics CSV before the first pipeline run:

```bash
printf "ID (path)\n" > /path/to/metrics.csv
```

## Requirements

`requirements.txt` contains all direct runtime dependencies used by the scripts in this repository, each with explicit version constraints.

Notes:

- `matplotlib` is required for PNG exports in the polar-map/AHA outputs.
- `totalsegmentator` pulls in its own deep-learning stack. GPU usability depends on your CUDA/PyTorch environment.

## Single-Case Pipeline

Recommended entry point:

```bash
python src/preprocess_pipeline.py \
  --ct "/path/to/case/CT" \
  --pet "/path/to/case/PET" \
  --out "/path/to/output_root" \
  --csv-path "/path/to/metrics.csv" \
  --device cpu
```

Important:

- `--ct` and `--pet` accept DICOM folders or NIfTI files.
- A run directory `run_YYYYMMDD_HHMMSS` is created under `--out`.
- Default `--device` is `gpu`; for portable runs on unknown machines, use `--device cpu`.

## Batch Processing

Run all discovered CT/PET cases under one root folder:

```bash
python src/run_batch_traverse.py \
  --root "/path/to/cases_root" \
  --csv-path "/path/to/metrics.csv" \
  --device cpu
```

Outputs are written to `<root>/Output/...`.

## Additional Utilities

Export one metadata CSV for all discovered cases:

```bash
python src/helper_scripts/export_case_metadata_csv.py \
  --root "/path/to/cases_root" \
  --out-csv "/path/to/case_metadata.csv"
```

Run only the polar-map/AHA step for an existing run directory:

```bash
python src/polarmaps.py --run-dir "/path/to/run_YYYYMMDD_HHMMSS"
```

For module-level details, see `src/polarmap/README.md`.

## CLI Reference

The tables below document the three main entry points with defaults and intended usage.

### `src/preprocess_pipeline.py`

```bash
python src/preprocess_pipeline.py \
  --ct "/path/to/case/CT" \
  --pet "/path/to/case/PET" \
  --out "/path/to/output_root" \
  --csv-path "/path/to/metrics.csv"
```

| Option | Default | Description |
| --- | --- | --- |
| `--ct` | required | CT DICOM folder or CT NIfTI. |
| `--pet` | required | PET DICOM folder or PET NIfTI. |
| `--out` | required | Output root (run directory is created beneath it). |
| `--csv-path` | required | Metrics CSV to update. |
| `--case-metadata-json` | `None` | Optional JSON object merged into CSV columns for this case. |
| `--device` | `gpu` | Device for TotalSegmentator stage (`gpu/cuda/cpu/auto`). |
| `--study-uid` | `None` | Optional StudyInstanceUID for filtering. |
| `--ct-series-uid` | `None` | Optional CT SeriesInstanceUID for filtering. |
| `--pet-series-uid` | `None` | Optional PET SeriesInstanceUID for filtering. |
| `--ts-force-exit` / `--no-ts-force-exit` | disabled | Forwards `--force-exit` to `ts_dicom_pipeline.py`. |
| `--global-mean-weight` | `None` | Legacy global fallback PatientWeight for all sexes. |
| `--global-mean-weights` | `None` | JSON fallback PatientWeight map by sex (`M/F/U`). |
| `--interpolate-body-weight` | `true` | Enable fallback body-weight interpolation when missing/invalid. |
| `--polarmap` / `--no-polarmap` | enabled | Enable or disable polar-map/AHA step. |
| `--polarmap-nearest-fill` | disabled | Fill empty polar-map bins for CSV/NPY/PNG. |
| `--polarmap-percentile-cutoff` | `5.0` | Per-tail apex/base cutoff percentile. |
| `--polarmap-no-percentile-cutoff` | n/a | Sets cutoff to `0.0` (full min/max span). |
| `--polarmap-aha-scale-mode` | `adaptive-relative` | `fixed`, `adaptive`, or `adaptive-relative`. |
| `--polarmap-aha-adaptive-low-percentile` | `5.0` | Lower percentile for adaptive AHA scale. |
| `--polarmap-aha-adaptive-high-percentile` | `95.0` | Upper percentile for adaptive AHA scale. |
| `--polarmap-aha-vmin` | `0.5` | Fixed-mode lower AHA color bound. |
| `--polarmap-aha-vcenter` | `1.0` | Fixed-mode center AHA color value. |
| `--polarmap-aha-vmax` | `2.5` | Fixed-mode upper AHA color bound. |
| `--polarmap-aha-threshold` | `1.5` | Fixed-mode AHA threshold marker. |

### `src/run_batch_traverse.py`

```bash
python src/run_batch_traverse.py \
  --root "/path/to/cases_root" \
  --csv-path "/path/to/metrics.csv"
```

| Option | Default | Description |
| --- | --- | --- |
| `--root` | required | Root directory for case discovery. |
| `--csv-path` | required | Metrics CSV to update across cases. |
| `--device` | `gpu` | Device forwarded to `preprocess_pipeline.py`. |
| `--ts-force-exit` / `--no-ts-force-exit` | disabled | Forward TS force-exit behavior to child pipeline. |
| `--interpolate-body-weight` | `true` | Forward body-weight interpolation behavior. |
| `--start-case` | `1` | 1-based start index for resume runs. |
| `--dry-run` | disabled | Discover and report cases without processing. |
| `--no-polarmap` | disabled | Disable polarmap generation in child pipeline. |
| `--polarmap-nearest-fill` | disabled | Forward nearest-fill behavior to child pipeline. |
| `--polarmap-percentile-cutoff` | `5.0` | Forward apex/base percentile cutoff. |
| `--polarmap-no-percentile-cutoff` | n/a | Sets cutoff to `0.0`. |
| `--polarmap-aha-scale-mode` | `adaptive-relative` | Forward AHA scale mode. |
| `--polarmap-aha-adaptive-low-percentile` | `5.0` | Forward adaptive AHA lower percentile. |
| `--polarmap-aha-adaptive-high-percentile` | `95.0` | Forward adaptive AHA upper percentile. |
| `--polarmap-aha-vmin` | `0.5` | Forward fixed-mode AHA lower bound. |
| `--polarmap-aha-vcenter` | `1.0` | Forward fixed-mode AHA center value. |
| `--polarmap-aha-vmax` | `2.5` | Forward fixed-mode AHA upper bound. |
| `--polarmap-aha-threshold` | `1.5` | Forward fixed-mode AHA threshold. |
| `--collect-metadata` / `--no-collect-metadata` | enabled | Enable or disable DICOM metadata collection/reporting. |
| `--metadata-prefer-modality` | `pet` | Prefer PET or CT header when collecting metadata. |

### `src/polarmaps.py`

```bash
python src/polarmaps.py --run-dir "/path/to/run_YYYYMMDD_HHMMSS"
```

| Option | Default | Description |
| --- | --- | --- |
| `--run-dir` | `None` | Pipeline run directory (auto-resolves PET and masks). |
| `--pet` | `None` | PET SUV NIfTI path (explicit mode). |
| `--myocardium-mask` | `None` | Myocardium mask NIfTI path (explicit mode). |
| `--lv-mask` | `None` | LV mask NIfTI path (explicit mode). |
| `--rv-mask` | `None` | Optional RV mask path for angular reference. |
| `--septum-mask` | `None` | Optional septum mask path for angular reference. |
| `--out` | `None` | Output directory (defaults to `<run-dir>/polarmap`). |
| `--n-long` | `36` | Number of apex-to-base bins. |
| `--n-angle` | `48` | Number of circumferential bins. |
| `--invert-long-axis` | disabled | Flip apex/base mapping. |
| `--percentile-cutoff` | `5.0` | Per-tail percentile cutoff for apex/base estimation. |
| `--no-percentile-cutoff` | n/a | Sets cutoff to `0.0` (full min/max span). |
| `--nearest-fill` / `--no-nearest-fill` | disabled | Enable or disable nearest fill for empty bins in exports. |
| `--aha-scale-mode` | `adaptive-relative` | `fixed`, `adaptive`, or `adaptive-relative`. |
| `--aha-adaptive-low-percentile` | `5.0` | Lower percentile for adaptive AHA scale. |
| `--aha-adaptive-high-percentile` | `95.0` | Upper percentile for adaptive AHA scale. |
| `--aha-vmin` | `0.5` | Fixed-mode lower AHA color bound. |
| `--aha-vcenter` | `1.0` | Fixed-mode center AHA color value. |
| `--aha-vmax` | `2.5` | Fixed-mode upper AHA color bound. |
| `--aha-threshold` | `1.5` | Fixed-mode AHA threshold marker. |
| `--no-aha` | disabled | Skip AHA-17 outputs. |

## Common Recipes

### 1) Single case, full default pipeline

```bash
python src/preprocess_pipeline.py \
  --ct "/data/case001/CT" \
  --pet "/data/case001/PET" \
  --out "/data/output/case001" \
  --csv-path "/data/output/metrics.csv"
```

### 2) Single case, CPU-safe run (portable)

```bash
python src/preprocess_pipeline.py \
  --ct "/data/case001/CT" \
  --pet "/data/case001/PET" \
  --out "/data/output/case001" \
  --csv-path "/data/output/metrics.csv" \
  --device cpu
```

### 3) Single case without polar-map step

```bash
python src/preprocess_pipeline.py \
  --ct "/data/case001/CT" \
  --pet "/data/case001/PET" \
  --out "/data/output/case001" \
  --csv-path "/data/output/metrics.csv" \
  --no-polarmap
```

### 4) Single case with fixed AHA color scale

```bash
python src/preprocess_pipeline.py \
  --ct "/data/case001/CT" \
  --pet "/data/case001/PET" \
  --out "/data/output/case001" \
  --csv-path "/data/output/metrics.csv" \
  --polarmap-aha-scale-mode fixed \
  --polarmap-aha-vmin 0.5 \
  --polarmap-aha-vcenter 1.0 \
  --polarmap-aha-vmax 2.5 \
  --polarmap-aha-threshold 1.5
```

### 5) Batch run over discovered cases

```bash
python src/run_batch_traverse.py \
  --root "/data/studies_root" \
  --csv-path "/data/output/metrics.csv"
```

### 6) Batch resume from case index

```bash
python src/run_batch_traverse.py \
  --root "/data/studies_root" \
  --csv-path "/data/output/metrics.csv" \
  --start-case 42
```

### 7) Batch dry-run discovery only

```bash
python src/run_batch_traverse.py \
  --root "/data/studies_root" \
  --csv-path "/data/output/metrics.csv" \
  --dry-run
```

### 8) Re-run only polar-map/AHA for one existing run directory

```bash
python src/polarmaps.py \
  --run-dir "/data/output/case001/run_YYYYMMDD_HHMMSS" \
  --aha-scale-mode adaptive-relative \
  --nearest-fill
```

## Output Structure And Artifacts

Typical run tree (single case):

```text
<out>/
  run_YYYYMMDD_HHMMSS/
    logs/
      pipeline_trace.txt
      ts_subprocess.log
      polarmap_subprocess.log         # only when polarmap is enabled
    pet_nifti/
    total_task/
    aorta_split/
    septum_split/
    chamber_shells/
    svc_core/                         # only if SVC mask exists
    polarmap/                         # only when polarmap is enabled
      polar_map.npy
      polar_map.csv
      polar_map.png
      metadata.json
      aha17.csv
      aha17_bullseye_*.png
      aha17_relative.csv              # only in adaptive-relative mode
```

Artifact contract summary:

| Artifact | Produced when | Purpose |
| --- | --- | --- |
| `<root>/Output/...` | `run_batch_traverse.py` | Per-case output root in batch mode. |
| `run_YYYYMMDD_HHMMSS/` | `preprocess_pipeline.py` | Timestamped run directory for one case. |
| `logs/pipeline_trace.txt` | always | Combined execution timeline for pipeline stages. |
| `logs/ts_subprocess.log` | always | Full stdout/stderr from TotalSegmentator + PET DICOM conversion stage. |
| `logs/polarmap_subprocess.log` | if polarmap enabled | Full stdout/stderr from `polarmaps.py`. |
| `pet_nifti/*.nii*` | always | Converted PET NIfTI output(s). |
| `aorta_split/` | always | Split aorta masks from `aorta.nii.gz`. |
| `septum_split/` | always | Septum mask outputs derived from myocardium + ventricles. |
| `chamber_shells/` | always | Chamber shell masks for LV/RV/LA/RA. |
| `svc_core/` | if SVC mask exists | Eroded SVC core mask. |
| `polarmap/polar_map.npy` | if polarmap enabled | Polar grid values (float matrix). |
| `polarmap/polar_map.csv` | if polarmap enabled | Polar grid values in CSV, empty cells indicate NaN bins when fill disabled. |
| `polarmap/polar_map.png` | if polarmap enabled and matplotlib available | Polar heatmap visualization. |
| `polarmap/metadata.json` | if polarmap enabled | Input paths, axis model, polar settings, and effective AHA scale config. |
| `polarmap/aha17.csv` | if AHA enabled | Segment-wise SUV mean/max for AHA-17. |
| `polarmap/aha17_relative.csv` | `aha-scale-mode adaptive-relative` | Segment-wise values as `% of case max`. |
| `polarmap/aha17_bullseye_*.png` | if AHA enabled and matplotlib available | AHA bullseye outputs for mean/max (standard and annotated, plus relative variants in adaptive-relative mode). |
| user-provided `--csv-path` | always | Metrics table updated in-place by `apply_metrics(...)`. |

## Pipeline Assumptions And Thresholds

This section summarizes the main hard-coded assumptions and threshold rules that directly affect behavior and outputs.

### Discovery And Case Pairing

| Rule | Value / Behavior | Where enforced |
| --- | --- | --- |
| Skipped directory names during recursive scan | `output`, `out` (case-insensitive) | `src/case_discovery.py` (`SKIP_DIR_NAMES`) |
| Accepted DICOM modalities for case discovery | `CT` and `PT` (`PET` is normalized to `PT`) | `src/case_discovery.py` (`_normalize_modality`) |
| Case pairing key | `StudyInstanceUID` | `src/case_discovery.py` |
| Missing CT/PT in one study | Study is skipped (`missing_ct` / `missing_pt`) | `src/case_discovery.py` |
| Multiple CT/PT candidates for one study | Pair chosen by deepest shared path, tie-break by highest combined file count | `src/case_discovery.py` (`_choose_paired_series`) |
| Multiple DICOM series in one CT/PET input folder | Largest matching series is auto-selected unless explicit `--*-series-uid` is provided | `src/ts_dicom_pipeline.py` (`_prepare_single_series_input`) |
| Batch resume index | `--start-case` must be `>= 1` and not greater than discovered case count | `src/run_batch_traverse.py` |

### Run And Worker Execution

| Rule | Value / Behavior | Where enforced |
| --- | --- | --- |
| Per-case run directory naming | `run_YYYYMMDD_HHMMSS` | `src/ts_dicom_pipeline.py` |
| TS worker timeout | Default `0.0` seconds (disabled) | `src/ts_dicom_pipeline.py` (`--worker-timeout-seconds`) |
| TS worker graceful-exit window after success | `10.0` seconds before forced stop | `src/ts_dicom_pipeline.py` (`WORKER_EXIT_GRACE_SECONDS`) |
| OOM fallback behavior | If error text contains `"out of memory"` and device is `None`, `gpu`, or `cuda`, retry on CPU | `src/ts_dicom_pipeline.py` (`run_totalsegmentator_with_fallback`) |
| Force hard process exit | Disabled by default; only via `--force-exit` / `--ts-force-exit` | `src/ts_dicom_pipeline.py`, `src/preprocess_pipeline.py` |

### Mask Processing And Metrics

| Rule | Value / Behavior | Where enforced |
| --- | --- | --- |
| Binary mask threshold | Voxels are considered mask if `value > 0.5` | `src/mask_utils.py`, `src/metric_utils.py` |
| Septum estimate dilation | `13.0 mm` in full pipeline | `src/preprocess_pipeline.py` -> `src/septum_split.py` |
| Chamber shell thickness | `5.0 mm` in full pipeline | `src/preprocess_pipeline.py` -> `src/chamber_shells.py` |
| SVC core erosion | `2.0 mm` in full pipeline | `src/preprocess_pipeline.py` -> `src/svc_core.py` |
| Aorta split arch band | `3` slices below detected transition | `src/aorta_split.py` |
| Aorta split transition criterion | Component transition around `1 -> >=2` with 2D closing (`iterations=1`) | `src/aorta_split.py` |
| Metabolic threshold (SVC-based) | `threshold = 1.5 * mean(SVC SUV)` | `src/metric_utils.py` (`SVC_MEAN_MULTIPLIER`) |
| Metabolic threshold (heart-based) | `threshold = 1.5 * mean(heart SUV)` | `src/metric_utils.py` (`HEART_MEAN_MULTIPLIER`) |
| Active metabolic voxel definition | `target_mask & (pet_data > threshold)` | `src/metric_utils.py` |

### Polar-Map And AHA

| Rule | Value / Behavior | Where enforced |
| --- | --- | --- |
| Default polar bins | `n_long=36`, `n_angle=48` | `src/polarmap/types.py`, `src/polarmaps.py` |
| Minimum polar bins | `n_long >= 4`, `n_angle >= 8` | `src/polarmap/types.py`, `src/polarmap/geometry.py` |
| Apex/base percentile cutoff | Default `5.0`; valid range `[0, 50)`; `0.0` means full min/max span | `src/polarmaps.py`, `src/polarmap/geometry.py` |
| Minimum apex-base span | Must be at least `5.0 mm` | `src/polarmap/geometry.py` |
| Empty-bin fill | Disabled by default; optional nearest-neighbor fill (`--nearest-fill`) | `src/polarmaps.py`, `src/polarmap/outputs.py` |
| AHA scale mode default | `adaptive-relative` | `src/polarmaps.py` |
| Adaptive percentile defaults | Low=`5.0`, High=`95.0`; must satisfy `0 <= low < high <= 100` | `src/polarmaps.py` |
| Fixed AHA default scale | `vmin=0.5`, `vcenter=1.0`, `vmax=2.5`, `threshold=1.5` | `src/polarmap/types.py`, `src/polarmaps.py` |
| Fixed AHA validity | Must satisfy `vmin < vcenter < vmax` and `threshold in [vmin, vmax]` | `src/polarmaps.py`, `src/polarmap/outputs.py` |
| AHA 17 ring split along normalized long axis `s` | cap `< 1/6`, apical `[1/6, 1/3)`, mid `[1/3, 2/3)`, basal `>= 2/3` | `src/polarmap/aha.py` |
| Relative AHA output scale (adaptive-relative mode) | `0..100` with `vcenter=70` and `threshold=70` (% of case max) | `src/polarmap/aha.py` |

### PET SUV Conversion And Body-Weight Fallback

| Rule | Value / Behavior | Where enforced |
| --- | --- | --- |
| Body-weight fallback behavior | Enabled by default (`--interpolate-body-weight true`) | `src/preprocess_pipeline.py`, `src/ts_dicom_pipeline.py` |
| Hard default fallback weights by sex | `M=80.0 kg`, `F=65.0 kg`, `U=72.5 kg` | `src/convert_dicom_to_suv_nifti.py` |
| Batch-level fallback override | Global mean PatientWeight by sex from discovered studies, if available | `src/case_discovery.py`, `src/run_batch_traverse.py` |
| Missing/invalid PatientWeight with fallback disabled | Raises runtime error | `src/convert_dicom_to_suv_nifti.py` (`compute_suvbw`) |
| Required PET timing metadata for SUV conversion | Requires injection and acquisition timestamps; otherwise conversion fails | `src/convert_dicom_to_suv_nifti.py` |
| Decay correction handling | If `DecayCorrection != START`, injected dose is decay-corrected using half-life and time delta | `src/convert_dicom_to_suv_nifti.py` |

## Troubleshooting

| Symptom | Likely cause | What to do |
| --- | --- | --- |
| `CUDA out of memory` during segmentation | GPU fragmentation or too little free VRAM | Re-run with `--device cpu` or free GPU memory (`nvidia-smi` and stop stale processes). |
| Pipeline appears stuck after TS stage | Environment-specific subprocess cleanup issues | Try `--ts-force-exit`; inspect `logs/ts_subprocess.log` and `logs/pipeline_trace.txt`. |
| `ModuleNotFoundError` (e.g. `nibabel`, `numpy`, `pydicom`) | Incomplete environment | Recreate venv and run `python -m pip install -r requirements.txt`. |
| Polar-map PNG missing | `matplotlib` unavailable | Install dependencies from `requirements.txt`; check polarmap log for the warning. |
| Many empty bins in `polar_map.csv` | Sparse mask/binning combination | Enable `--nearest-fill` and/or lower `--n-long` / `--n-angle`, review percentile cutoff settings. |
| Batch finds cases but outputs look incomplete | Wrong start index or skipped cases | Verify `--start-case`, use `--dry-run` first, inspect generated batch diagnosis report under `<root>/Output/`. |
| AHA colors differ between runs | Adaptive scales are data-dependent | Use fixed mode (`--polarmap-aha-scale-mode fixed`) with explicit vmin/vcenter/vmax for cross-case comparability. |

## Tests

```bash
python -m unittest discover -s tests -v
```


## Notes on Other Operating Systems

Potential issues outside Linux:

- macOS: usually CPU-only for this workflow; CUDA-based GPU execution is typically unavailable.
- Windows: path handling and quoting can differ, especially for long or space-containing paths.
- Any OS with GPU: CUDA driver/toolkit, PyTorch build, and TotalSegmentator compatibility must match.
- First TotalSegmentator runs may download model assets; internet access may be required on a fresh machine.
