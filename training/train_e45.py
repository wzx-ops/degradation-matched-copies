# -*- coding: utf-8 -*-
"""E45 · GC10-DET 上的对冲配方臂（H1 / H2 / BL，三臂副本各 916 张、合计 2748 图）。

本文件逐字照抄 E29 的 train_e29.py，只改 --arm 取值、--data、--project、--out 与 run 名前缀。
AUG、轮数、patience、imgsz、batch、optimizer 一同不动——三臂与 E29 的 50% 臂只差"副本构成"这一个变量。

与 E15 S1（real-only 1832 图）逐项同配方，唯一变量是训练集多了一倍的低对比度副本
（3664 图）。评估两套：

① 官方 test（230 图 / 364 框），口径同 E15：imgsz 1280 + TTA + conf 0.15 + IoU 0.5
   —— 回答"增广会不会伤基线"；
② E16 的对比度剂量 test 档 s=1.0 / 0.5 / 0.3
   —— 回答"见过低对比度样本的模型，在低剂量档上是不是掉得少"。
   这是 E17 的主读数：E16 已测出 real-only 权重在 s=0.5 掉到 0.468、s=0.3 掉到 0.330。

用法
----
    python e45/train_e45.py --seed 42 --arm h1 --data /workspace/data/gc10_e45_h1/gc10_e45_h1.yaml
"""
from __future__ import annotations

import argparse
import json
import tempfile
import shutil
from datetime import datetime, timezone
from pathlib import Path

import yaml
from PIL import Image
from ultralytics import YOLO

AUG = dict(mosaic=1.0, close_mosaic=50, copy_paste=0.2, fliplr=0.5, scale=0.5,
           degrees=2.0, translate=0.1, hsv_s=0.4, hsv_v=0.1, cos_lr=True)
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
DOSES = ["100", "050", "030"]


def split_dir(cfg: dict, yaml_path: Path, key: str) -> Path:
    root = Path(cfg.get("path") or yaml_path.parent)
    if not root.is_absolute():
        root = (yaml_path.parent / root).resolve()
    v = cfg.get(key)
    if v is None:
        raise SystemExit(f"yaml 缺 {key} 字段：{yaml_path}")
    if isinstance(v, list):
        raise SystemExit(f"{key} 是列表，本脚本只处理单目录")
    p = Path(v)
    return p if p.is_absolute() else (root / p).resolve()


def list_images(d: Path) -> list[Path]:
    return sorted(p for p in d.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT)


def eval_extras(model: YOLO, imgsz: int) -> dict:
    """在 E16 的剂量 test 档上评测；缺档就跳过并记录。"""
    out = {}
    for t in DOSES:
        y = Path(f"/workspace/data/gc10_dose/gc10_dose_{t}.yaml")
        if not y.exists():
            out[t] = None
            print(f"[e45] 缺剂量档 yaml：{y}", flush=True)
            continue
        r = model.val(data=str(y), split="test", plots=False, verbose=False,
                      imgsz=imgsz, conf=0.15, iou=0.5, augment=True)
        out[t] = {"map50": round(float(r.box.map50), 4), "map50_95": round(float(r.box.map), 4)}
        print(f"[e45] dose s={t} mAP50 {out[t]['map50']:.4f}", flush=True)
    return out


def export_preds(model: YOLO, imgs: list[Path], yaml_path: str, out_json: Path, imgsz: int) -> None:
    tmp = Path(tempfile.mkdtemp(prefix="e45_pred_"))
    model.val(data=yaml_path, split="test", save_txt=True, save_conf=True,
              project=str(tmp), name="pred", plots=False, verbose=False,
              imgsz=imgsz, conf=0.15, iou=0.5, augment=True)
    lbl_dirs = list(tmp.glob("*/labels"))
    lbl_dir = lbl_dirs[0] if lbl_dirs else None
    if lbl_dir is None:
        raise SystemExit("val 没有产出 labels 目录")
    out = {}
    for p in imgs:
        f = lbl_dir / f"{p.stem}.txt"
        conf, cls, boxes = [], [], []
        if f.exists():
            W, H = Image.open(p).size
            for line in f.read_text(encoding="utf-8").splitlines():
                q = line.split()
                if len(q) < 5:
                    continue
                c = int(float(q[0]))
                cx, cy, bw, bh = float(q[1]), float(q[2]), float(q[3]), float(q[4])
                cf = float(q[5]) if len(q) > 5 else 1.0
                conf.append(cf); cls.append(c)
                boxes.append([(cx - bw / 2) * W, (cy - bh / 2) * H,
                              (cx + bw / 2) * W, (cy + bh / 2) * H])
        out[p.stem] = {"conf": conf, "cls": cls, "xyxy": boxes}
    shutil.rmtree(tmp, ignore_errors=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out), encoding="utf-8")
    print(f"[e45] preds -> {out_json}（{len(out)} 图）", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--arm", default="h1", choices=["h1", "h2", "bl"])
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", default="/workspace/yolo11s.pt")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=60)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--project", default="/workspace/runs/e45")
    ap.add_argument("--out", default="/workspace/e45/results")
    args = ap.parse_args()

    yaml_path = Path(args.data)
    # 臂与数据必须配平：h1 只能配 gc10_e45_h1，bl 不能误用 h2 的清单（否则三臂就混了）
    want = {"h1": "gc10_e45_h1", "h2": "gc10_e45_h2", "bl": "gc10_e45_bl"}[args.arm]
    if want not in str(yaml_path):
        raise SystemExit(f"[e45] 臂 {args.arm} 应配 {want} 的清单，实际给了 {yaml_path}")
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    test_dir = split_dir(cfg, yaml_path, "test")
    test_imgs = list_images(test_dir)
    if not test_imgs:
        raise SystemExit(f"test 划分没找到图片：{test_dir}")
    name = f"e45_{args.arm}_s{args.seed}"
    print(f"[e45] seed={args.seed} arm={args.arm} imgsz={args.imgsz} test={len(test_imgs)} 图 "
          f"start {datetime.now(timezone.utc):%FT%TZ}", flush=True)

    model = YOLO(args.weights)
    model.train(data=str(yaml_path), epochs=args.epochs, patience=args.patience,
                imgsz=args.imgsz, batch=args.batch, seed=args.seed,
                deterministic=True, optimizer="auto", workers=4, device=0,
                project=args.project, name=name, exist_ok=True,
                plots=False, val=True, save=True, **AUG)

    run_dir = Path(args.project) / name
    best = run_dir / "weights" / "best.pt"
    if not best.exists():
        raise SystemExit(f"缺 best.pt：{best}")

    m = YOLO(str(best))
    res = m.val(data=str(yaml_path), split="test", plots=False, verbose=False,
                imgsz=args.imgsz, conf=0.15, iou=0.5, augment=True)
    names = res.names if isinstance(res.names, dict) else dict(enumerate(res.names))
    ap50 = {names[i]: round(float(v), 4) for i, v in zip(res.box.ap_class_index, res.box.ap50)}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rec = {"dataset": "GC10-DET (Zenodo 23245839)", "arm": args.arm, "seed": args.seed,
           "name": name, "imgsz": args.imgsz, "split": "official test",
           "test_map50": round(float(res.box.map50), 4),
           "test_map50_95": round(float(res.box.map), 4),
           "test_per_class_ap50": ap50, "n_test": len(test_imgs),
           "epochs_cap": args.epochs, "patience": args.patience,
           "finished_utc": datetime.now(timezone.utc).strftime("%FT%TZ")}
    print(f"[e45] RESULT {json.dumps(rec, ensure_ascii=False)}", flush=True)

    rec["dose"] = eval_extras(m, args.imgsz)
    (out / f"{name}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    export_preds(m, test_imgs, str(yaml_path), out / "preds" / f"{name}.json", args.imgsz)
    print(f"[e45] done {name}", flush=True)


if __name__ == "__main__":
    main()
