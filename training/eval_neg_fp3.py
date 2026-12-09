# -*- coding: utf-8 -*-
"""E30 · 无缺陷图 FP/图（v3：逐图计数 + 多阈值曲线）

与 v2 同一推理口径（imgsz 1280、TTA、iou 0.5），差别只在记录方式：
  - predict 置信度放到 --conf-floor（默认 0.001），拿到每张图的全部框分数；
  - 每张图记：主口径 conf=0.15 的框数（per_image，供 e30_analyze.py 出 FP每图 CSV）、
    最大分数、以及 --thresholds 每一档的框数（per_image_grid，供 E43 做 FP/图-阈值曲线）；
  - 分组合计 splits/heldout 仍按 conf=0.15 报，与 v2 逐位可比。
逐图推理（batch=1），单图失败单独记账。
"""
from __future__ import annotations

import argparse
import json
import traceback
from datetime import datetime, timezone
from pathlib import Path

import yaml

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
ARMS = ("real", "x1", "x2")
SEEDS = (42, 1, 2)
DEFAULT_THS = "0.001,0.01,0.05,0.1,0.15,0.2,0.25,0.3,0.4,0.5,0.65"


def resolve(root: Path, v) -> Path:
    p = Path(v)
    return p if p.is_absolute() else (root / p)


def list_images(p: Path) -> list[Path]:
    if p.is_file():
        return [Path(x.strip()) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    return sorted(q for q in p.rglob("*") if q.is_file() and q.suffix.lower() in IMG_EXT)


def label_path(img: Path) -> Path:
    s = str(img).replace("\\", "/")
    if "/images/" in s:
        return Path(s.replace("/images/", "/labels/")).with_suffix(".txt")
    return img.parent.parent / "labels" / f"{img.stem}.txt"


def is_neg(img: Path) -> bool:
    lbl = label_path(img)
    if not lbl.exists():
        return True
    return not any(line.strip() for line in lbl.read_text(encoding="utf-8").splitlines())


def now() -> str:
    return datetime.now(timezone.utc).strftime("%FT%TZ")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--yaml", default="/workspace/data/mtd/mtd_real.yaml")
    ap.add_argument("--out", default="/workspace/e30/fp_grid")
    ap.add_argument("--only", default="")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.15, help="主口径阈值（与 v1/v2 一致）")
    ap.add_argument("--conf-floor", type=float, default=0.001, help="predict 下限，取全部框做阈值扫描")
    ap.add_argument("--thresholds", default=DEFAULT_THS)
    ap.add_argument("--batch", type=int, default=1)
    args = ap.parse_args()

    import torch
    from ultralytics import YOLO

    ths = sorted({float(t) for t in args.thresholds.split(",") if t.strip()} | {args.conf})
    y = Path(args.yaml)
    cfg = yaml.safe_load(y.read_text(encoding="utf-8"))
    root = Path(cfg.get("path") or y.parent)
    root = root if root.is_absolute() else (y.parent / root).resolve()
    splits = {"train": list_images(resolve(root, cfg["train"])),
              "val": list_images(resolve(root, cfg["val"])),
              "test": list_images(resolve(root, cfg["test"]))}
    negs = {s: [p for p in v if is_neg(p)] for s, v in splits.items()}
    for s, v in splits.items():
        print(f"[fp3] {s}: {len(v)} 图，无缺陷 {len(negs[s])}", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    want = {t.strip() for t in args.only.split(",") if t.strip()}
    failed_arms = []

    for arm in ARMS:
        for seed in SEEDS:
            tag = f"e30_{arm}_s{seed}"
            if want and tag not in want:
                continue
            dst = out / f"fp_e30_{tag}.json"
            if dst.exists():
                print(f"[fp3] SKIP 已有 {tag}", flush=True)
                continue
            w = Path(f"/workspace/runs/e30/mtd_{arm}_s{seed}/weights/best.pt")
            if not w.exists():
                failed_arms.append(tag)
                print(f"[fp3] 缺权重 {w}", flush=True)
                continue

            rec = {"tag": tag, "weights": str(w), "imgsz": args.imgsz,
                   "conf": args.conf, "conf_floor": args.conf_floor, "iou": 0.5,
                   "tta": True, "thresholds": ths, "splits": {}, "per_image": {},
                   "per_image_max": {}, "per_image_grid": {}, "arms_ok": True, "ts": now()}
            try:
                model = YOLO(str(w))
                torch.cuda.empty_cache()
                held = {t: [] for t in ths}  # 仅 val+test
                for s, imgs in negs.items():
                    per_img, per_max, per_grid = {}, {}, {}
                    counts = {t: [] for t in ths}
                    bad = []

                    def take(p, sc):
                        stem = p.stem
                        per_img[stem] = int(sum(1 for x in sc if x >= args.conf))
                        per_max[stem] = round(max(sc), 4) if sc else 0.0
                        per_grid[stem] = {str(t): int(sum(1 for x in sc if x >= t)) for t in ths}
                        for t in ths:
                            counts[t].append(per_grid[stem][str(t)])

                    try:  # 整组流式推理（快），失败再退回逐图
                        by_stem = {p.stem: p for p in imgs}
                        seen = 0
                        for r in model.predict(source=[str(p) for p in imgs], imgsz=args.imgsz,
                                               conf=args.conf_floor, iou=0.5, augment=True,
                                               batch=1, stream=True, verbose=False, device=0):
                            stem = Path(str(r.path)).stem
                            sc = [float(x) for x in r.boxes.conf] if r.boxes is not None and len(r.boxes) else []
                            take(by_stem.get(stem, Path(str(r.path))), sc)
                            seen += 1
                            if seen % 100 == 0:
                                print(f"[fp3] {tag} {s} {seen}/{len(imgs)}", flush=True)
                    except Exception as e:
                        msg = str(e).splitlines()[0] if str(e) else "error"
                        print(f"[fp3] {tag} {s} 整组失败({msg})，退回逐图", flush=True)
                        torch.cuda.empty_cache()
                        per_img.clear(); per_max.clear(); per_grid.clear()
                        counts = {t: [] for t in ths}
                        for p in imgs:
                            try:
                                rr = next(iter(model.predict(source=str(p), imgsz=args.imgsz,
                                                             conf=args.conf_floor, iou=0.5,
                                                             augment=True, batch=1, stream=True,
                                                             verbose=False, device=0)))
                                sc = [float(x) for x in rr.boxes.conf] if rr.boxes is not None and len(rr.boxes) else []
                                take(p, sc)
                            except Exception as e2:
                                bad.append({"img": str(p), "why": str(e2).splitlines()[0] if str(e2) else "error"})
                                torch.cuda.empty_cache()
                    per_image = {"per_image": per_img, "per_image_max": per_max,
                                 "per_image_grid": per_grid}
                    rec["per_image"][s] = per_image["per_image"]
                    rec["per_image_max"][s] = per_image["per_image_max"]
                    rec["per_image_grid"][s] = per_image["per_image_grid"]
                    n = len(counts[args.conf])
                    rec["splits"][s] = {
                        "n_img": n,
                        "n_box": int(sum(counts[args.conf])),
                        "fp_per_img": round(sum(counts[args.conf]) / n, 4) if n else None,
                        "fp_rate_img": round(sum(1 for c in counts[args.conf] if c > 0) / n, 4) if n else None,
                        "max_box_img": int(max(counts[args.conf])) if n else 0,
                        "n_failed": len(bad), "failed": bad,
                        "grid": {str(t): {"fp_per_img": round(sum(c) / len(c), 4) if c else None,
                                          "fp_rate_img": round(sum(1 for x in c if x > 0) / len(c), 4) if c else None}
                                 for t, c in counts.items()},
                    }
                    if s in ("val", "test"):
                        for t in ths:
                            held[t].extend(counts[t])
                hc = held[args.conf]
                rec["heldout"] = {"n_img": len(hc), "n_box": int(sum(hc)),
                                  "fp_per_img": round(sum(hc) / len(hc), 4) if hc else None,
                                  "fp_rate_img": round(sum(1 for c in hc if c > 0) / len(hc), 4) if hc else None,
                                  "grid": {str(t): {"fp_per_img": round(sum(c) / len(c), 4) if c else None,
                                                    "fp_rate_img": round(sum(1 for x in c if x > 0) / len(c), 4) if c else None}
                                           for t, c in held.items()}}
                print(f"[fp3] {tag} held-out FP/图(conf={args.conf}) {rec['heldout']['fp_per_img']} "
                      f"grid@0.1 {rec['heldout']['grid'].get('0.1', {}).get('fp_per_img')} "
                      f"@0.3 {rec['heldout']['grid'].get('0.3', {}).get('fp_per_img')}", flush=True)
            except Exception:
                rec["arms_ok"] = False
                rec["error"] = traceback.format_exc(limit=6)
                failed_arms.append(tag)
                print(f"[fp3] {tag} 整臂失败：\n{rec['error']}", flush=True)
                torch.cuda.empty_cache()

            dst.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
            print(f"[fp3] 写入 {dst} {now()}", flush=True)

    summary = {"ts": now(), "failed_arms": failed_arms,
               "n_json": len(list(out.glob("fp_e30_*.json")))}
    (out / "_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                       encoding="utf-8")
    print(f"[fp3] DONE failed_arms={len(failed_arms)} n_json={summary['n_json']} {now()}", flush=True)
    return 0 if not failed_arms else 1


if __name__ == "__main__":
    raise SystemExit(main())
