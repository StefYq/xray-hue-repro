# Data Augmentation for Robust Prohibited Item Detection under Hue Shifts in Pseudocolor X-ray Images

This repository accompanies the study of hue-shift robustness on OPIXray and
PDSXray. The training pipeline combines channel gain, Poisson noise and a
circular additive hue shift. The detector and inference pipeline are unchanged.

## Reproduce the numerical results locally

From the repository root, use Python 3.10 or later. The first two commands
require only the standard library. No dataset download, trained weights or GPU
are needed to aggregate the archived evaluations.

```sh
python -m xray_hue.reproduce --out outputs/paper
python -m unittest discover -s tests -v
```

For the OPIXray response curves, cross-detector comparison and PDSXray
range-selection plots, install Matplotlib and run the following command.
It also regenerates the tables. Use a dedicated output folder because each run
replaces generated tables with the same names.

```sh
python -m pip install matplotlib
python -m xray_hue.plot_results --out outputs/paper
```

| Check | Expected result |
| --- | --- |
| OPIXray, YOLO11n, lower mAP50 across ±50° | Base 8.60%, BaseHue40 82.51%, C3 51.39%, C4 86.35% |
| PDSXray Domain 1 validation | 60° selected among 0°, 20°, 40°, 60°, also after excluding training duplicates |
| Domain 1 test, 60° minus 40° | +0.82 pp on the lower side and −1.20 pp on original images |
| Matched recoloring effect, A60 relative to Base | +14.05 pp in Domain 2 and +6.12 pp in Domain 3 |

OPIXray uses a fixed 40° half-width for C4. On PDSXray the four candidates
share the same channel-gain and noise settings. For each training seed we take
the lower of the two scores at −50° and +50°, then average over seeds. This
order matters. On OPIXray, for example, C4 scores 86.59% on average at −50°,
while its mean lower-side score is 86.35%.

Only Domain 1 validation mAP50 determines the PDSXray half-width. We retain
candidates within 2.0 percentage points (pp) of C3 on original images, then
select the smallest half-width within 0.5 pp of the best feasible lower-side
score. Base provides a separate comparison with standard training. Test and
target scores do not enter this rule. A 1.0 pp limit is a sensitivity check.

## Where to find each result

The files below are written under the specified output directory unless a
repository path is shown. Each CSV includes column names. Absolute scores are
percentages and differences are in pp. The two metrics are mAP50 and mAP50_95.
Sample standard deviations are calculated over seeds 100, 123 and 2026.
The archived per-evaluation mAP inputs in `results/` are fractions.

| Paper | Files and filters |
| --- | --- |
| Tables 1–2, S2 | `data/` split and pairing manifests, `configs/experiments.json`, `configs/rtdetr_train.json` |
| S1, Figure 5 | `results/hue_bands.csv`, `results/hue_displacement.csv`, `hue_coverage.csv`, `figure5c_continuous_displacement.csv` |
| Table 3, S3–S4, S6 | `opixray_worst_side.csv`, `table_S3_opixray_11_angles.csv` (both metrics), `opixray_basehue40.csv` |
| Table 4, S7 | `opixray_single_seed_checks.csv`, seed 100 |
| Table 5, S8 | `opixray_ablation.csv` and `opixray_ablation_effects.csv`. Filter by clean, minus50, plus50, gain or noise |
| Table 6, S5 | `opixray_cross_detector.csv`, seed 100 |
| Table 7, S9–S13 | `pds_domain1.csv`, `pds_domain1_contrasts.csv`, `pds_selection_sensitivity.csv`. Filter by sample (full or excluded) and split (val or test) |
| Table 8, S14–S16 | `pds_targets.csv`, `pds_target_seeds.csv`, `pds_target_contrasts.csv` |
| S17, S19–S20 | `a60pds_s100_intervals.csv`, `pdsxray_seed100_full_vs_base.csv`, `pdsxray_seed100_paired_intervals.csv` (C4 vs C3) |
| S18 | `pds_domain1_contrasts.csv` (full test) and `pds_target_contrasts.csv` |
| S21 | `pds_domain2_originals.csv`, all 4338 originals vs 3657 matched originals, seed 100 |

For target domains, G is the score on recolored images minus the score on
their matched originals. B is the difference in G between two configurations
within a seed. For example, the A60–C4 contrast in Domain 3 is −0.52 pp even
though A60 scores higher on the recolored images. All contrasts use unrounded
scores. The target sets contain 3657 pairs in Domain 2 and 5027 in Domain 3.

The bootstrap tables use fixed seed-100 checkpoints. The code matches archived
draws by domain and replicate across configurations, computes contrasts and
takes the 2.5th and 97.5th percentiles. These intervals describe image-pair
sampling. The original 1000 resamples per domain used seed 20261125, Domain 2
followed by Domain 3 without restarting the random stream. Recreating the
draws themselves requires per-image captures for each configuration.

## Prepare data from the original providers

- [OPIXray](https://github.com/OPIXray-author/OPIXray). Use the directory
  containing `train/train_image`, `test/test_image` and the associated
  `*_annotation` folders.
- [PDSXray](https://doi.org/10.6084/m9.figshare.29958461). Use the
  `PDS-EDS-Synthetic` directory including the original and provided
  recolored target views.

The split command checks the source images and converted labels against
the manifests. It can hard-link originals to save disk space. Treat the
prepared files as read-only. Each preparation step requires a new output
directory. For the following example use Python 3.11.

```sh
python -m pip install -r requirements-data.txt
python -m xray_hue.prepare_data split --dataset opixray --source /data/OPIXray --out outputs/opixray
python -m xray_hue.prepare_data split --dataset pdsxray --source /data/PDS-EDS-Synthetic --out outputs/pdsxray
python -m xray_hue.prepare_data views --dataset opixray --source outputs/opixray --out outputs/opixray_views --auxiliary
python -m xray_hue.prepare_data views --dataset pdsxray --source outputs/pdsxray --out outputs/pds_views
python -m xray_hue.verify_views --dataset opixray --source outputs/opixray_views
python -m xray_hue.verify_views --dataset pdsxray --source outputs/pds_views
```

- OPIXray has 11 test angles from −50° to +50° in 10° steps. The optional
  `--auxiliary` flag adds two separate tests on original images. RGB gains
  are (1.30, 1.00, 0.75). Poisson noise uses gain 0.3 and a zero-based seed
  equal to the image index after sorting by stem.
- PDSXray validation uses `clean.yaml`, `minus50.yaml`, `plus50.yaml`.
  The 722-image test set uses the prefix `test_`. Each view also has an
  `_excluded.yaml` version that omits images with training-set hashes,
  leaving 483 validation and 720 test images. Reuse the same checkpoints.
- Target YAMLs are in `outputs/pdsxray`. Compare `domain2.yaml` with
  `domain2_pds.yaml`, and similarly for Domain 3. Use `domain2_all.yaml`
  only for the original-image check. No recolored images are generated for
  the 681 unmatched originals.
- Training shifts round `angle * 256 / 360`. Controlled test shifts truncate
  `angle * 255 / 360` toward zero. Both wrap the Pillow hue code modulo 256.
- `verify_views` covers ±50° for both datasets and both auxiliary OPIXray
  views. If auxiliary views were omitted, add `--views minus50 plus50`.
  It checks the archived SHA-256 directly, then tries two lossless PNG
  encodings of the same scanlines in memory. A mismatch stops verification.
  Other angles have no published file-level check here.

## Train and evaluate detectors

Install PyTorch and torchvision for your GPU first. The archived environment
used PyTorch 2.4.1+cu121. See the [PyTorch installation guide](https://pytorch.org/get-started/previous-versions/).
The experiment requirements pin Ultralytics 8.3.0. For example, to train C4
and evaluate the −50° test view on OPIXray, use a local pretrained checkpoint.

```sh
python -m pip install -r requirements-experiments.txt
python -m xray_hue.run train --dataset opixray --detector YOLO11n --arm C4 --seed 100 --weights /weights/yolo11n.pt --data outputs/opixray/train.yaml --out outputs/opix_c4_s100
python -m xray_hue.run val --dataset opixray --detector YOLO11n --weights outputs/opix_c4_s100/weights/best.pt --data outputs/opixray_views/minus50.yaml --out outputs/opix_c4_minus50.json
python -m xray_hue.coverage --images outputs/opixray/images/train --out outputs/opixray_bands.csv
```

Use `--dry-run` on either `run` command to inspect settings before loading
any models. Each real validation writes both mAP metrics, the checkpoint
SHA-256 and evaluation settings to a new JSON file. For PDSXray switch the
dataset to `pdsxray` and use `outputs/pdsxray/train.yaml` for training.

| Dataset and detector | Training arms | Seeds |
| --- | --- | --- |
| OPIXray, YOLO11n | Base, BaseHue40, C3, A20, C4, C3NoGain, C3NoNoise, C4NoGain, C4NoNoise | 100, 123, 2026 |
| OPIXray, YOLO11n | C2, HighMultiplicative | 100 |
| OPIXray, YOLOv8n or RT-DETR-L | Base, C3, C4 | 100 |
| PDSXray, YOLO11n | Base, C3, A20, C4, A60 | 100, 123, 2026 |

The enabled training transforms precede Format in the order channel gain,
Poisson noise, additive hue. They are removed when the training transforms
are rebuilt at Mosaic closure for the final ten epochs. The trainer selects
checkpoints by source-validation mAP50 over 150 epochs. Independent evaluation
uses image size 640, confidence 0.001, IoU 0.7 and max_det 300. Validation
batch sizes are 16 on OPIXray and 32 on PDSXray. YOLO uses rectangular
validation and RT-DETR-L uses nonrectangular validation.

## Archived assets and provenance

The [checkpoint catalog](results/checkpoint_catalog.csv) lists all 50 evaluated
checkpoints by dataset, detector, training arm and seed. All 35 OPIXray and 15
PDSXray checkpoints are available across the three releases below. Download
the three checkpoint ZIPs for the full set or use the catalog to locate a
specific model. Each archive includes its own checkpoint manifest.

| Release | Checkpoints | Seed-100 target data |
| --- | --- | --- |
| [v1.0.0](https://github.com/StefYq/xray-hue-repro/releases/tag/paper-repro-assets-v1.0.0) | [32 original models](https://github.com/StefYq/xray-hue-repro/releases/download/paper-repro-assets-v1.0.0/xray-hue-paper-checkpoints.zip) | Predictions with bounding boxes for Base, C3, A20 and C4 |
| [v1.1.0](https://github.com/StefYq/xray-hue-repro/releases/tag/paper-repro-assets-v1.1.0) | [10 OPIXray ablations and 2 PDSXray Base models](https://github.com/StefYq/xray-hue-repro/releases/download/paper-repro-assets-v1.1.0/xray-hue-additional-checkpoints.zip) | A60 per-image scores, classes and IoU matches for both views in each target domain |
| [v1.2.0](https://github.com/StefYq/xray-hue-repro/releases/tag/paper-repro-assets-v1.2.0) | [OPIXray BaseHue40 and PDSXray A60, each at seeds 100, 123 and 2026](https://github.com/StefYq/xray-hue-repro/releases/download/paper-repro-assets-v1.2.0/xray-hue-a60-basehue40-checkpoints.zip) | A60 evaluation statistics are in v1.1.0 |

Download the desired ZIPs using their original filenames. Each version has
its own SHA256SUMS.txt. The following optional check reads the archives
directly and never deserializes model objects. It verifies the five downloads
against [recorded SHA-256 values](results/release_assets.json) and compares
each checkpoint with the catalog. Pass just one ZIP to check it individually.

```sh
python -m pip install numpy
python -m xray_hue.verify_assets xray-hue-paper-checkpoints.zip pdsxray-seed100-paired-predictions.zip xray-hue-additional-checkpoints.zip pdsxray-a60-seed100-paired-stats.zip xray-hue-a60-basehue40-checkpoints.zip
```

For A60, the checker also matches the image IDs and independently computes
both AP metrics from the stored true-positive matches. The tolerance is
0.0001 on the 0–1 scale to accommodate sorting of tied confidences. These
captures support AP analysis at the original matching thresholds. They do
not contain box coordinates. For inference with the original models, use the
A60 and BaseHue40 checkpoints from v1.2.0. Retrained checkpoints may differ.

See `results/provenance.json`, `results/followup_provenance.json` and
`results/holdout_provenance.json` for the original measurements. The earlier
[three-candidate implementation](https://github.com/StefYq/xray-hue-repro/tree/85662bd998f320e5c2354daa75eba2725a42a880)
is preserved in the repository history. Dataset and model terms are set by
their respective providers.
