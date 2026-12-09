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
