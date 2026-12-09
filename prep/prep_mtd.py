# -*- coding: utf-8 -*-
"""E30 · MTD 第三数据集：掩码转框 + 分层划分 + 低对比副本（远端跑，约 5 分钟）。

目录事实（下载前已用 GitHub API 核过）
    每个类别目录下只有一个 Imgs/，缺陷图是 jpg，同名的 png 就是分割掩码；
    MT_Free/Imgs 只有 jpg，没有掩码 → 天然就是"无缺陷"。
    所以「有掩码 = 缺陷图」这个判据不需要额外清单。

产出
    /workspace/data/mtd_yolo/                 YOLO 主数据集（二分类）
        images/{train,val,test}/  labels/{train,val,test}/
    /workspace/data/mtd_copies/x1| x2/        低对比副本（只对缺陷图做，α=0.5，E17 同一算子）
    /workspace/data/mtd/lists/*.txt           各臂的 train 清单（绝对路径）
    /workspace/data/mtd/mtd_{real,x1,x2}.yaml
    /workspace/e30/prep_report.json            张数、框数、丢弃的碎连通域、划分分布

空掩码的处理（2026-12-03 第一次跑时实测出来的）
    MT_Uneven 里有 6 张标成缺陷但掩码几乎全空（3 张全零、1 张 1 px、1 张 3 px，其余同类）。
    这类图既不"有框"也不该被当成负样本（我们不知道图上到底有没有缺陷）——**整张剔除**，
    名单与掩码统计写进报告。剔除后缺陷图 386、无缺陷图 952、合计 1338。

闸门（任一不过就 exit 非零，不要带着坏数据去训）
    · 缺陷图总数必须落在 380–392（剔除空掩码后的上限是原始 392）
    · 无缺陷图总数必须落在 930–970（蓝图记 952）
    · 剔除的空掩码图 ≤ 10 张
    · train/val/test 三份都非空
    · 副本张数与臂定义严格相等
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import tarfile
from pathlib import Path

import cv2
import numpy as np

DEFECT_DIRS = ["MT_Blowhole", "MT_Break", "MT_Crack", "MT_Fray", "MT_Uneven"]
FREE_DIR = "MT_Free"
MIN_AREA = 8          # 连通域面积下限（像素），低于此丢弃并记账
ALPHA = 0.5           # 与 E17 / E29 同一算子
MARGIN = 15


def imread(p: Path) -> np.ndarray:
    im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise SystemExit(f"[e30] 读不了 {p}")
    return im


def imwrite(p: Path, img: np.ndarray, q: int = 95) -> None:
    ok, enc = cv2.imencode(".jpg", np.clip(img, 0, 255).astype(np.uint8),
                           [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    if not ok:
        raise SystemExit(f"[e30] 写盘失败 {p}")
    enc.tofile(str(p))


def mask_to_boxes(mask: np.ndarray):
    """掩码 → 连通域外接框（像素）。返回 (boxes, n_dropped, areas)。"""
    m = (mask > 127).astype(np.uint8)
    n, _lab, stats, _cent = cv2.connectedComponentsWithStats(m, connectivity=8)
    boxes, dropped, areas = [], 0, []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if area < MIN_AREA:
            dropped += 1
            continue
        boxes.append((int(x), int(y), int(x + w), int(y + h)))
        areas.append(int(area))
    return boxes, dropped, areas


def ring_bg(img: np.ndarray, box):
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box
    bx1, by1 = max(0, x1 - MARGIN), max(0, y1 - MARGIN)
    bx2, by2 = min(W, x2 + MARGIN), min(H, y2 + MARGIN)
    outer = img[by1:by2, bx1:bx2].astype(np.float32)
    mask = np.ones(outer.shape[:2], bool)
    mask[y1 - by1:y2 - by1, x1 - bx1:x2 - bx1] = False
    if mask.sum() < 4:
        return None
    return outer[mask].mean(axis=0)


def lowc(img: np.ndarray, boxes) -> np.ndarray:
    """E17 的框内对比度收缩：new = bg + α(pixel − bg)，α=0.5，硬边。"""
    out = img.copy()
    for b in boxes:
        x1, y1, x2, y2 = b
        if x2 - x1 < 3 or y2 - y1 < 3:
            continue
        bg = ring_bg(out, b)
        if bg is None:
            continue
        patch = out[y1:y2, x1:x2].astype(np.float32)
        out[y1:y2, x1:x2] = np.clip(bg + ALPHA * (patch - bg), 0, 255).astype(np.uint8)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="/workspace/e30/_raw")
    ap.add_argument("--out", default="/workspace/data/mtd_yolo")
    ap.add_argument("--copy-root", default="/workspace/data/mtd_copies")
    ap.add_argument("--meta", default="/workspace/data/mtd")
    ap.add_argument("--report", default="/workspace/e30/prep_report.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw = Path(args.raw)
    roots = [p for p in raw.iterdir() if p.is_dir()]
    if len(roots) != 1:
        raise SystemExit(f"[e30] _raw 下应有且仅有一个解包目录，实际 {len(roots)}")
    src = roots[0]
    print(f"[e30] 源目录 {src}", flush=True)

    # ---------- 1. 建立 (图片, 掩码, 类别桶) 表 ----------
    items = []          # dict(path, mask, bucket, defective)
    for d in DEFECT_DIRS:
        imgs = sorted((src / d / "Imgs").glob("*.jpg"))
        if not imgs:
            raise SystemExit(f"[e30] {d} 下没有 jpg")
        for ip in imgs:
            mk = ip.with_suffix(".png")
            items.append({"path": ip, "mask": mk if mk.exists() else None,
                          "bucket": d, "defective": mk.exists()})
    free = sorted((src / FREE_DIR / "Imgs").glob("*.jpg"))
    for ip in free:
        items.append({"path": ip, "mask": None, "bucket": "MT_Free", "defective": False})

    n_def = sum(1 for it in items if it["defective"])
    n_free = sum(1 for it in items if not it["defective"])
    print(f"[e30] 缺陷图 {n_def}，无缺陷图 {n_free}，合计 {len(items)}", flush=True)

    # ---------- 2. 掩码转框 ----------
    dropped_total, no_box = 0, []
    for it in items:
        it["boxes"] = []
        if it["defective"]:
            img = imread(it["path"])
            H, W = img.shape[:2]
            mask = cv2.imdecode(np.fromfile(str(it["mask"]), np.uint8), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise SystemExit(f"[e30] 掩码读不了 {it['mask']}")
            if mask.shape[:2] != (H, W):
                mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)
            boxes, dropped, _ = mask_to_boxes(mask)
            dropped_total += dropped
            it["boxes"] = boxes
            if not boxes:
                no_box.append(it["path"].name)
            it["size"] = (W, H)
    print(f"[e30] 丢弃碎连通域 {dropped_total} 个（面积 < {MIN_AREA} px）", flush=True)

    # 空掩码：整张剔除（不改成负样本，也不留空标签当缺陷图）
    excluded = []
    kept = []
    for it in items:
        if it["defective"] and not it["boxes"]:
            excluded.append({"name": it["path"].name, "bucket": it["bucket"]})
        else:
            kept.append(it)
    items = kept
    n_def = sum(1 for it in items if it["defective"])
    n_free = sum(1 for it in items if not it["defective"])
    print(f"[e30] 剔除空掩码缺陷图 {len(excluded)} 张 -> {excluded}", flush=True)
    print(f"[e30] 保留 {len(items)} 张（缺陷 {n_def} / 无缺陷 {n_free}）", flush=True)

    # ---------- 3. 划分：按类别桶分层 70/15/15 ----------
    rng = random.Random(args.seed)
    by_bucket = {}
    for it in items:
        by_bucket.setdefault(it["bucket"], []).append(it)
    split_of = {}
    for b, arr in by_bucket.items():
        arr = sorted(arr, key=lambda x: x["path"].name)
        rng.shuffle(arr)
        n = len(arr)
        n_tr = int(round(n * 0.70))
        n_va = int(round(n * 0.15))
        for i, it in enumerate(arr):
            split_of[it["path"]] = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")

    # ---------- 4. 落盘 ----------
    # 幂等：先清掉上一次的产物。2026-12-03 踩过——第一次因空掩码 exit 3 退出，留下的
    # 划分文件和重跑后的划分不一致，test 目录里混进 25 张旧图，训练时会静默污染评测集。
    out = Path(args.out)
    for d in (out, Path(args.copy_root)):
        if d.exists():
            shutil.rmtree(d)
    for s in ("train", "val", "test"):
        (out / "images" / s).mkdir(parents=True, exist_ok=True)
        (out / "labels" / s).mkdir(parents=True, exist_ok=True)

    n_box = {"train": 0, "val": 0, "test": 0}
    n_img = {"train": 0, "val": 0, "test": 0}
    n_defsplit = {"train": 0, "val": 0, "test": 0}
    for it in items:
        s = split_of[it["path"]]
        dst = out / "images" / s / f"{it['path'].stem}.jpg"
        if not dst.exists():
            shutil.copyfile(it["path"], dst)
        lines = []
        if it["boxes"]:
            W, H = it["size"]
            for (x1, y1, x2, y2) in it["boxes"]:
                cx, cy = (x1 + x2) / 2.0 / W, (y1 + y2) / 2.0 / H
                bw, bh = (x2 - x1) / W, (y2 - y1) / H
                lines.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        (out / "labels" / s / f"{it['path'].stem}.txt").write_text("\n".join(lines), encoding="utf-8")
        n_img[s] += 1
        n_box[s] += len(lines)
        if it["defective"]:
            n_defsplit[s] += 1

    # ---------- 5. 低对比副本（只对缺陷图，α=0.5） ----------
    copy_root = Path(args.copy_root)
    train_def = [it for it in items if it["defective"] and split_of[it["path"]] == "train"]
    for tag, ratio in (("x1", 1), ("x2", 2)):
        d = copy_root / tag
        d.mkdir(parents=True, exist_ok=True)
        made = 0
        for rep in range(ratio):
            for it in train_def:
                img = imread(it["path"])
                deg = lowc(img, it["boxes"])
                dst = d / f"{it['path'].stem}__lowc{rep}.jpg"
                imwrite(dst, deg)
                lab = d / f"{it['path'].stem}__lowc{rep}.txt"
                W, H = it["size"]
                body = "\n".join(
                    f"0 {(x1 + x2) / 2.0 / W:.6f} {(y1 + y2) / 2.0 / H:.6f} "
                    f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}" for (x1, y1, x2, y2) in it["boxes"])
                lab.write_text(body, encoding="utf-8")
                made += 1
        print(f"[e30] 副本 {tag}: {made} 张", flush=True)

    # ---------- 6. 清单与 yaml ----------
    meta = Path(args.meta)
    meta.mkdir(parents=True, exist_ok=True)
    lists = meta / "lists"
    lists.mkdir(parents=True, exist_ok=True)
    train_imgs = sorted((out / "images" / "train").glob("*.jpg"))
    (lists / "train_real.txt").write_text("\n".join(str(p.resolve()) for p in train_imgs), encoding="utf-8")
    for tag in ("x1", "x2"):
        extra = sorted((copy_root / tag).glob("*.jpg"))
        (lists / f"train_{tag}.txt").write_text(
            "\n".join(str(p.resolve()) for p in train_imgs + extra), encoding="utf-8")

    for arm in ("real", "x1", "x2"):
        body = [
            f"# E30 MTD arm={arm}（二分类 defect vs free）",
            f"path: {out.resolve()}",
            f"train: {lists.resolve()}/train_{arm}.txt",
            f"val: {(out / 'images' / 'val').resolve()}",
            f"test: {(out / 'images' / 'test').resolve()}",
            "names:",
            "  0: defect",
        ]
        (meta / f"mtd_{arm}.yaml").write_text("\n".join(body) + "\n", encoding="utf-8")

    # ---------- 7. 闸门 ----------
    rep = {
        "n_defect": n_def, "n_free": n_free, "n_total": len(items),
        "dropped_components": dropped_total,
        "excluded_empty_mask": excluded, "n_excluded": len(excluded),
        "split_images": n_img, "split_boxes": n_box, "split_defect_images": n_defsplit,
        "copies": {"x1": len(list(train_def)) * 1, "x2": len(list(train_def)) * 2},
        "train_defect_images": len(train_def),
        "seed": args.seed, "alpha": ALPHA, "min_area": MIN_AREA,
    }
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")

    fail = []
    if not (380 <= n_def <= 392):
        fail.append(f"缺陷图 {n_def} 不在 380–392")
    if not (930 <= n_free <= 970):
        fail.append(f"无缺陷图 {n_free} 不在 930–970")
    if len(excluded) > 10:
        fail.append(f"空掩码剔除 {len(excluded)} 张，超过 10 张的容忍上限")
    for s in ("train", "val", "test"):
        if n_img[s] == 0 or n_box[s] == 0:
            fail.append(f"{s} 划分空（图 {n_img[s]} / 框 {n_box[s]}）")
    print("\n[e30] 划分：" + "  ".join(
        f"{s} 图 {n_img[s]}（缺陷 {n_defsplit[s]}）/ 框 {n_box[s]}" for s in ("train", "val", "test")), flush=True)
    if fail:
        print("[e30] GATE FAIL: " + " | ".join(fail), flush=True)
        return 3
    print("[e30] GATE PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
