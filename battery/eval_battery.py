# -*- coding: utf-8 -*-
"""E37 · 用一份权重把某一数据集整套退化电池（31 条件）评一遍。

口径与 E15/E16/E25 逐项一致：best.pt + TTA（augment=True）、imgsz 1280、conf 0.15、NMS IoU 0.5。
逐条件落 <tag>__<cond>.json（与 E25 同格式，E40/E36 的分析脚本可以复用），最后落一份汇总。

用法：
    python eval_battery.py --tag e15_s42 --weights /workspace/runs/e15/gc10_s42/weights/best.pt \
        --data-dir /workspace/data/e37_gc10 --name gc10 --out /workspace/e37/results/gc10
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--name", required=True, help="数据集名，如 gc10 / coin")
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--only", default="", help="逗号分隔的条件子集，冒烟用")
    args = ap.parse_args()

    from ultralytics import YOLO

    ddir = Path(args.data_dir)
    bat = json.loads((ddir / f"battery_{args.name}.json").read_text(encoding="utf-8"))
    conds = sorted(bat["conditions"])
    if args.only:
        want = {c.strip() for c in args.only.split(",") if c.strip()}
        conds = [c for c in conds if c in want]
    if not conds:
        raise SystemExit("[e37] 没有可评的条件")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"[e37] {args.tag} on {args.name}: {len(conds)} 条件、{bat['n_img']} 图", flush=True)

    model = YOLO(args.weights)
    res = {}
    for c in conds:
        y = ddir / f"y_{args.name}_{c}.yaml"
        if not y.exists():
            raise SystemExit(f"[e37] 缺条件 yaml：{y}")
        r = model.val(data=str(y), split="val", plots=False, verbose=False,
                      imgsz=args.imgsz, conf=0.15, iou=0.5, augment=True)
        m50, m95 = float(r.box.map50), float(r.box.map)
        names = r.names if isinstance(r.names, dict) else dict(enumerate(r.names))
        ap50 = {names[i]: round(float(v), 4) for i, v in zip(r.box.ap_class_index, r.box.ap50)}
        res[c] = {"map50": round(m50, 4), "map50_95": round(m95, 4), "per_class_ap50": ap50}
        (out / f"{args.tag}__{c}.json").write_text(json.dumps(
            {"tag": args.tag, "dataset": args.name, "condition": c, "weights": args.weights,
             "imgsz": args.imgsz, "map50": round(m50, 4), "map50_95": round(m95, 4),
             "per_class_ap50": ap50, "eval": "TTA, conf 0.15, iou 0.5"},
            ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[e37] {args.tag} {c} mAP50 {m50:.4f}", flush=True)

    (out / f"battery_{args.name}_{args.tag}.json").write_text(json.dumps(
        {"tag": args.tag, "dataset": args.name, "conditions": res,
         "n_img": bat["n_img"]}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[e37] DONE {args.tag} on {args.name}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
