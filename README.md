# Hue Coverage Analysis and Range Selection for Pseudocolor X-ray Detection

Code, experiment manifests and archived measurements accompanying the manuscript on
robust prohibited-item detection in pseudocolor X-ray images.

## Reproduce the paper tables (no training or inference)

Run from the repository root with Python 3.10 or later. This command uses only the
standard library and the CSVs in `results/`.

```sh
python -m xray_hue.reproduce --out outputs
```

The script reconstructs the 11-angle results (Table S3), the worst-side summary,
the three-candidate source validation, the independently evaluated source test
results, the target-domain paired effects and the cross-detector comparisons.
It checks the fixed-seed image-pair bootstrap intervals against the 1,000 archived
draws per domain and configuration. Original per-image prediction captures are
separate from this repository; reproducing the draws themselves requires those
captures or a new prediction pass with the original weights.

On OPIXray, the full configuration raises the mean of each of three YOLO11n
seeds' worse ±50° mAP₅₀ from **8.60%** with Base to **86.35%**. The
unperturbed mean is **89.78%** with Base and **88.39%** with C4. In the
matched C3-to-C4 comparison, mean mAP₅₀ at −50° rises from **51.39%** to
**86.59%**.

The PDSXray source validation selects **40°** from **0°/20°/40°**. In the
seed-100 target-domain comparison, the full configuration mitigates
recoloring losses relative to Base by **11.68** and **8.56 percentage points**
in domains 2 and 3. The three-seed mitigations relative to C3 are **7.32**
and **3.33 percentage points**, respectively.

The archived mAP columns are fractions. Generated tables express absolute
mAP as percent and differences as percentage points. Multiseed summaries use
sample standard deviation. The source score averages each seed's lower result
at −50° and +50°. The target benefit subtracts the reference configuration's
paired change from the candidate's paired change using the same seed and
image pairs. `pdsxray_paired_effects.csv` uses C3 as the reference.
`pdsxray_seed100_full_vs_base.csv` uses Base. Base participates in the
single-seed target comparison and is outside the range selection. The
bootstrap intervals describe image sampling with fixed seed-100 weights.

## Prepare data from the original providers

- [OPIXray](https://github.com/OPIXray-author/OPIXray). Extract the raw release to
  a directory containing `train/train_image` and `test/test_image` with
  their corresponding `*_annotation` directories.
- [PDSXray](https://doi.org/10.6084/m9.figshare.29958461). Extract the
  `PDS-EDS-Synthetic` subset and point the script to that directory.
  Domain 1 is the only source used for training and range selection. Domains
  2 and 3 use their provided `_pds` views and the archived matched stems.

The manifests contain relative filenames and hashes, rather than dataset image
or annotation payloads. Preparation checks the frozen file identity and creates
a new YOLO-format directory for each dataset. It checks OPIXray conversion
against the frozen normalized labels and accepts CRLF line endings in the
original PDS labels only when normalization verifies against the expected hash.

```sh
python -m pip install -r requirements-data.txt
python -m xray_hue.prepare_data split --dataset opixray --source /data/OPIXray --out outputs/opixray
python -m xray_hue.prepare_data split --dataset pdsxray --source /data/PDS-EDS-Synthetic --out outputs/pdsxray
python -m xray_hue.prepare_data views --dataset opixray --source outputs/opixray --out outputs/opixray_views
python -m xray_hue.prepare_data views --dataset pdsxray --source outputs/pdsxray --out outputs/pdsxray_val_views
```

The OPIXray views are the clean test images and ten controlled shifts.
The PDS source views are clean, −50° and +50° on the 489 validation images.
For nonzero test angles the frozen procedure shifts Pillow's HSV hue channel by
`int(angle / 360 * 255)` and wraps modulo 256. The training transform rounds
`angle * 256 / 360` instead; both operations are kept separate. The locally regenerated Windows PNGs did not
match the archived Linux file hashes. The shift operation was checked against
the original algorithm. Use the archived result tables for the exact reported
measurements.

The full colour-band statistics (Table S1) and the OpenCV hue histograms are
in `results/`. To recalculate a band summary from the raw training pixels
after preparing a dataset:

```sh
python -m xray_hue.coverage --images outputs/opixray/images/train --out outputs/opixray_bands.csv
```

## Training and checkpoint evaluation

Use Python 3.11 and the CUDA environment appropriate for the GPU. The archived
RT-DETR-L and recent matched training runs declare PyTorch 2.4.1+cu121,
NumPy 1.26.4 and Pillow 12.3.0. Follow the
[official PyTorch version-specific install instructions](https://pytorch.org/get-started/previous-versions/)
for PyTorch and torchvision. Then install `requirements-experiments.txt`.
The code checks **Ultralytics 8.3.0** because its built-in hue augmentation
is version-specific.

For example, train the OPIXray YOLO11n C4 seed-100 configuration from the
official YOLO11n pretrained checkpoint and evaluate its selected checkpoint:

```sh
python -m xray_hue.run train --detector YOLO11n --dataset opixray --arm C4 --seed 100 --weights /weights/yolo11n.pt --data outputs/opixray/train.yaml --out outputs/opixray_c4_s100
python -m xray_hue.run val --detector YOLO11n --dataset opixray --weights outputs/opixray_c4_s100/weights/best.pt --data outputs/opixray_views/minus50.yaml --out outputs/opixray_c4_s100_minus50.json
```

For PDS use YOLO11n, `--dataset pdsxray`, and train C3, A20 and C4 with
each of 100, 123 and 2026 using `outputs/pdsxray/train.yaml`. Evaluate
the selected checkpoints against the three PDS source validation view YAMLs
and the corresponding target YAMLs. The repository includes the exact
candidate rule and archived outcomes in `configs/experiments.json` and
`results/pdsxray_official.csv`.

YOLOv8n and RT-DETR-L use Base, C3 and C4 on OPIXray with seed 100, each with
its own pretrained checkpoint. The RT-DETR-L training configuration is
included in `configs/rtdetr_train.json`. The portable runner keeps the
training augmentation order, source-val mAP50 checkpoint selection, 150
epochs and the dataset-specific official `val()` settings. The RT-DETR-L
training batch is 32 and official independent validation uses 16; PDS YOLO11n
official validation uses 32. The two YOLO models use rectangular validation;
RT-DETR-L uses non-rectangular validation. All formal independent validation
uses `max_det=300`. Run either command with `--dry-run` to inspect its
resolved arguments without loading weights or starting training.

These are portable entry points adapted from the experiment runners. The
declared training configuration is in the JSON files (Table S2). The
archived measurements and evaluated weight SHA-256 values are provided for
verification. Trained and pretrained checkpoint binaries are separate from
this repository. A new training run can produce different checkpoint bytes.

To draw the color-response, source-selection and paired-effect plots from the same archived results, install Matplotlib and run `python -m xray_hue.plot_results --out outputs`.

## Contents

- `xray_hue/`: portable training/evaluation, split preparation, HSV coverage,
  frozen three-component augmentation and article-table recomputation.
- `configs/`: experiment settings and the separate RT-DETR-L protocol.
- `data/`: dataset split and target-pair identities.
- `results/`: archived official measurements, coverage statistics, bootstrap
  draws and their recorded intervals. See `results/provenance.json`.

Use the official dataset and detector repositories for the respective data,
model weight and library terms.
