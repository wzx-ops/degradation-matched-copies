# Degradation-matched copies — reproducibility package

Code, parameters and result tables for the manuscript

> *Same Budget, Different Content: Degradation-Matched Copies as a Targeted Intervention for
> Surface-Defect Detectors*

Every figure is regenerated from the files in `results/` by `figures/make_figures.py`, and
`figures/checks.py` re-runs that script and compares the data hashes to prove it. `audit/audit_numbers.py`
recomputes the quantitative claims quoted in the text and compares them with what the manuscript says —
81 checks, all passing; it exits non-zero on any mismatch.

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
  e48_calibration.csv     per-dose box-level Weber / gradient / high-frequency stats (GC10, plus coin
                          rows that are not used here; see DATA_SOURCES.md)
  e48b_psnr_ssim.json     PSNR/SSIM of every dose (the other half of the dose specification)
results/                  result tables the paper's numbers come from
  e37/                    baseline and contrast-matched batteries on GC10 (Tables 3-5 region)
  e41/                    the comparison arms: qty / amp / paste / glob / rbhard / hsv5 / cp8
  e45/                    composition arms H1 / H2 / BL; H2 and BL also at seeds 3-4 (the n=5 check)
  e29/                    half-budget contrast arm (the saturation point)
  e25/ e33/               dose-response per-condition predictions, 10 seeds (Table 2 / Fig. 2)
  e30/                    magnetic-tile clean-set results (the transfer paragraph of Section 6)
  e42/                    composite-chain batteries (the retained-fraction claim)
  e46/                    second-backbone batteries (YOLOv8s)
  e56/pod_recipe.csv      detection probability at fixed FP/image (Table 5 / Fig. 5)
  e43/e43_mtd_points.csv  magnetic-tile operating points
audit/
  audit_numbers.py        recomputes 81 claimed numbers and diffs them against the manuscript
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

# every quantitative claim in the text, recomputed from results/
python audit/audit_numbers.py       # exits non-zero if any claim does not match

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
