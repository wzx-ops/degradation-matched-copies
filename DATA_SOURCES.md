# Data sources, licences and citations

Everything below was checked against the source on 2026-12-09. Where a licence could not be
established, that is stated rather than assumed.

## 1. GC10-DET — primary benchmark

| item | value |
|---|---|
| release used | *GC10-DET Dataset for REFN-DETR*, Zenodo record 23245839, published 2026-10-08, author Xu Xuewei |
| DOI | 10.5281/zenodo.23245839 |
| licence | **CC BY 4.0** (Zenodo API: `metadata.license.id = cc-by-4.0`, `access_right = open`) |
| split | 1832 / 230 / 230 images; the file lists in `splits/` are exactly this release's split |
| original benchmark | Lv X., Duan F., Jiang J., Fu X., *Deep Metallic Surface Defect Detection: The New Benchmark and Detection Network*, **Sensors** 20(6):1562, 2020, DOI 10.3390/s20061562 |

Derived degraded images are **not** redistributed. If they ever are, CC BY 4.0 requires
attribution to both entries above.

## 2. Magnetic-tile (MTD) — third domain

| item | value |
|---|---|
| source | `github.com/abin24/Magnetic-tile-defect-datasets` (master archive, 52 380 346 B) |
| content | 1338 images: 386 defective (six classes) + 952 defect-free (`MT_Free`) |
| licence | **no LICENSE file in the archive.** Its README says only: *"It is welcomed to use our dataset. And if it is used in your research, please cite our paper."* |
| therefore | the images are used for research only, are **not** redistributed here, and no licence name is claimed for them |
| citation | Huang Y., Qiu C., Yuan K., *Surface defect saliency of magnetic tile*, **The Visual Computer** 36(1):85–96, 2020, DOI 10.1007/s00371-018-1588-5 |

`prep/prep_mtd.py --seed 42` regenerates the split used in the paper: 935 / 202 / 201 images
(269 / 59 / 58 of them defective); boxes per split 312 / 67 / 65. The split is deterministic
(`random.Random(42)` over the sorted archive listing), so the lists do not need to be shipped.

## 3. What the battery assumes about the inputs

- Images are read as 8-bit BGR; labels are YOLO `cls cx cy w h` normalised.
- Every condition, including `clean`, is written as JPEG at quality 95; the `jpeg` axis writes at
  its own quality. This is why a battery `clean` number can differ slightly from an evaluation on
  the original PNG/JPEG — the pixels are re-encoded. Compare battery rows with battery rows.
- Noise is seeded per image, so re-running the generator reproduces the same noise field.

## 4. Not used in this repository

Author-collected coin images appear in earlier work on a different dataset and are not part of
this manuscript; they are not included here.

## 5. Where the result tables come from

Each folder in `results/` is one experiment from the same study; the arm/seed naming is carried
through unchanged so a number in the paper can be traced to its file.

| folder | what it holds | trained on | used for |
|---|---|---|---|
| `e37/` | battery summaries for the baseline (`e15_*`) and the contrast-matched arm (`e17_lowc_*`), 3 seeds | GC10 real 1832 vs real+matched 3664 | Tables 3–5, Fig. 3 |
| `e41/` | the comparison arms of the same battery: `e27_qty`, `e27_amp`, `e27_paste`, `e32_glob`, `e32_rbhard`, `e32_hsv5`, `e32_cp8` | same budget, different copy content | Table 3 / Fig. 3, the ordering in Section 8 |
| `e45/` | composition arms `e45_h1`, `e45_h2`, `e45_bl` at seeds 42/1/2, plus `h2`/`bl` at seeds 3/4 | 916 copies (half budget) | Table 4, Fig. 4, the five-seed sentence in Section 6 |
| `e29/` | half-budget contrast arm `e29_lowc50` | 916 matched copies | the saturation percentage in Section 5 |
| `e25/`, `e33/` | per-condition predictions; `e25` seeds 42/1/2, `e33` seeds 3–9 | baseline vs matched | Table 2 / Fig. 2 (10 seeds) |
| `e30/` | clean-set results on the magnetic tile set (3 arms × 3 seeds) | 269 defective tiles, one or two copies | the transfer paragraph in Section 6 |
| `e42/` | composite-chain batteries (real / lowc / glob / qty / paste) | as above | the "43–49% retained" sentence |
| `e46/` | second-backbone batteries, YOLOv8s, real vs matched | GC10, same protocol | the "28 of 31 conditions" sentence |
| `e56/pod_recipe.csv` | POD at fixed FP/image, 15 checkpoints × 6 conditions × 3 FP targets | re-scored from stored predictions | Table 5 / Fig. 5 |
| `e43/e43_mtd_points.csv` | recall at fixed FP/image on the tile test split | same checkpoints | the magnetic-tile operating points in Section 7 |

## 6. Calibration files, and two caveats

- `calibration/e48_calibration.csv` is the long-format table behind the dose specification: one row
  per (dataset, axis, dose, metric). It contains **GC10 and coin rows**; the coin rows belong to a
  different study and are **not used** by this manuscript — filter on `dataset == "GC10"`.
- The metrics in that file are `weber`, `grad`, `hf`, `img_mu`. PSNR and SSIM live in
  `calibration/e48b_psnr_ssim.json` (also both datasets). `clean` has no row because there is no
  degradation to measure; it is the reference.
- The JPEG axis writes at its own quality, all other conditions at quality 95 — so a battery `clean`
  number is a re-encoded image, not the original file. Only compare battery rows with battery rows.
