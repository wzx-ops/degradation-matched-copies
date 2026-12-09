# Degradation-matched copies — reproducibility package

Code, parameters and result tables for the manuscript

> *Same Budget, Different Content: Degradation-Matched Copies as a Targeted Intervention for
> Surface-Defect Detectors*

Every number in the paper is computed from the JSON/CSV files in `results/`; every figure is
regenerated from those files by `figures/make_figures.py`, and `figures/checks.py` re-runs the
figure script and compares the data hashes to prove it.

## What is here

```
battery/
  gen_battery.py          the 31-condition degradation battery (six axes x five doses + clean)
  axis_parameters.csv     the parameters of every dose, with the condition tags used in results/
  eval_battery.py         evaluates one checkpoint on all 31 conditions
prep/
  prep_mtd.py             builds the magnetic-tile YOLO dataset from the public archive (seed 42)
training/
  train_e45.py            one arm x one seed, as used for the composition arms
  eval_neg_fp3.py         false positives per image on the defect-free tile images
calibration/
  e48_calibration.csv     measured strength of every dose (PSNR/SSIM, box-level Weber, gradient energy)
results/                  result tables the paper's numbers come from
  e37/ e41/ e45/          battery summaries (mAP50, mAP50-95, per-class AP50 per condition)
  e25/ e33/               dose-response per-condition predictions used for Table 2 / Fig. 2
  e56/pod_recipe.csv      detection probability at fixed FP/image (Table 5 / Fig. 5)
  e43/e43_mtd_points.csv  magnetic-tile operating points
splits/                   GC10 train/val/test file lists (the split used in the paper)
figures/
  make_figures.py         Fig. 1-5 at SPIE sizes, 600 dpi TIFF + vector PDF
  checks.py               independent re-check (geometry, palette, data hashes, re-run)
figures_out/              the five figures as shipped
checks_out/               data hashes and the last check report
```

## How to reproduce

```bash
pip install -r requirements.txt

# figures + internal gates (writes figures_out/, figures_preview/, checks_out/)
python figures/make_figures.py
python figures/checks.py            # exits non-zero if any gate fails

# the battery itself (needs the images; see DATA_SOURCES.md)
python battery/gen_battery.py --help
python battery/eval_battery.py --help
```

`figures/checks.py` re-executes `make_figures.py` and compares `checks_out/data_hash.txt`
before and after: a mismatch means the result tables or the figure code changed.

## What is deliberately not here

- No images. The degradation battery is specified by `axis_parameters.csv` plus
  `calibration/e48_calibration.csv`, so all 31 conditions can be regenerated from the two public
  sources instead of redistributing derived copies.
- No model weights (the arms are simple to retrain from `training/train_e45.py`; the exact
  environment is pinned below).
- No manuscript source.

## Environment used for the paper

Python 3.11, `torch==2.1.2`, `torchvision==0.16.2`, `numpy==1.26.4`, `ultralytics==8.4.115`,
`opencv-python(-headless)==4.11`, `matplotlib>=3.7`, `Pillow>=10`. Training used one 24 GB GPU,
images at 1280 px, batch 4, 200-epoch cap, patience 60.

## Data and licence

Data sources, their licences and the required citations are in `DATA_SOURCES.md`.
Code in this repository is MIT-licensed (`LICENSE`); the data keep their own terms and are **not**
relicensed here.
