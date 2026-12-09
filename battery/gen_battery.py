# -*- coding: utf-8 -*-
"""E37 · 退化电池生成器：6 轴 × 5 剂量 + 干净档，逐条件落图、落清单、落统计量。

轴与剂量（写死，预登记）：
    contrast  框内对比度收缩（E16/E25 同一算子，8 px 余弦带）  s ∈ 0.90 / 0.70 / 0.50 / 0.30 / 0.15
    blur      高斯模糊 sigma                                  ∈ 1 / 2 / 3 / 5 / 8
    noise     加性高斯噪声 std（逐图固定种子）                ∈ 4 / 8 / 16 / 32 / 64
    jpeg      JPEG 质量                                       ∈ 70 / 50 / 30 / 20 / 10
    gamma     伽马（曝光）                                    ∈ 0.5 / 0.7 / 1.4 / 2.0 / 3.0
    downscale 先降采样再升回原尺寸，比例                        ∈ 0.50 / 0.35 / 0.25 / 0.18 / 0.12

落盘结构（ultralytics 靠 /images/ → /labels/ 换路径找标签，所以两侧都要镜像）：
    <out>/images/<cond>/<stem>.jpg
    <out>/labels/<cond>/<stem>.txt
    <out>/lists/<cond>.txt        # 一行一个绝对路径
    <out>/y_<name>_<cond>.yaml
    <out>/battery_<name>.json     # 每条件 × 每统计量（框内 Weber / RMS / 梯度能量 / 高频占比）+
                                  # 全图 mean/std，都是框级均值

用法：
    python gen_battery.py --src-yaml /workspace/data/gc10/gc10.yaml --split test --name gc10 --out /workspace/data/e37_gc10
    python gen_battery.py --src-yaml /workspace/data/cv/f0.yaml      --split val  --name coin --out /workspace/data/e37_coin
"""
from __future__ import annotations

import argparse
import json
import shutil
import zlib
from pathlib import Path

import cv2
import numpy as np
import yaml

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MARGIN = 15
EPS = 1e-6
TAPER_BAND = 8

AXES = {
    "contrast": [0.90, 0.70, 0.50, 0.30, 0.15],
    "blur": [1.0, 2.0, 3.0, 5.0, 8.0],
    "noise": [4.0, 8.0, 16.0, 32.0, 64.0],
    "jpeg": [70, 50, 30, 20, 10],
    "gamma": [0.5, 0.7, 1.4, 2.0, 3.0],
    "downscale": [0.50, 0.35, 0.25, 0.18, 0.12],
}


def cond_name(axis: str, v) -> str:
    tag = {"contrast": "ct", "blur": "bl", "noise": "nz",
           "jpeg": "jp", "gamma": "gm", "downscale": "ds"}[axis]
    s = f"{v:g}".replace(".", "")
    return f"{tag}{s}"


# ---------------------------------------------------------------- IO
def imread_bgr(p: Path) -> np.ndarray:
    im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise SystemExit(f"[e37] 读不动 {p}")
    return im


def imwrite_jpg(p: Path, img: np.ndarray, q: int = 95) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), q])
    if not ok:
        raise SystemExit(f"[e37] 编不动 {p}")
    enc.tofile(str(p))


def read_boxes(lbl: Path, W: int, H: int):
    out = []
    if not lbl.exists():
        return out
    for line in lbl.read_text(encoding="utf-8").splitlines():
        q = line.split()
        if len(q) < 5:
            continue
        cx, cy, bw, bh = (float(x) for x in q[1:5])
        out.append((max(0, int(round((cx - bw / 2) * W))), max(0, int(round((cy - bh / 2) * H))),
                    min(W, int(round((cx + bw / 2) * W))), min(H, int(round((cy + bh / 2) * H)))))
    return out


# ---------------------------------------------------------------- 退化算子
def taper(n: int, band: int) -> np.ndarray:
    w = np.ones(max(n, 1), np.float32)
    if n < 3:
        return w
    b = min(band, n // 2)
    if b <= 0:
        return w
    t = 0.5 * (1 - np.cos(np.pi * (np.arange(b) + 1) / b)).astype(np.float32)
    w[:b] = np.minimum(w[:b], t)
    w[n - b:] = np.minimum(w[n - b:], t[::-1])
    return w


def shrink_box(img: np.ndarray, box, alpha: float) -> None:
    """框内对比度向环形背景收缩（与 E16/E25 同算子，8 px 余弦带）。"""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = box
    if x2 - x1 < 3 or y2 - y1 < 3:
        return
    bx1, by1 = max(0, x1 - MARGIN), max(0, y1 - MARGIN)
    bx2, by2 = min(W, x2 + MARGIN), min(H, y2 + MARGIN)
    outer = img[by1:by2, bx1:bx2].astype(np.float32)
    mask = np.ones(outer.shape[:2], bool)
    mask[y1 - by1:y2 - by1, x1 - bx1:x2 - bx1] = False
    if mask.sum() < 4:
        return
    bm = float(outer[mask].mean(axis=0).mean())
    w = taper(y2 - y1, TAPER_BAND)[:, None] * taper(x2 - x1, TAPER_BAND)[None, :]
    scale = (1.0 - (1.0 - alpha) * w)[..., None]
    sub = img[y1:y2, x1:x2].astype(np.float32)
    img[y1:y2, x1:x2] = np.clip(bm + scale * (sub - bm), 0, 255).astype(np.uint8)


def degrade(img: np.ndarray, axis: str, v, boxes, seed: int) -> np.ndarray:
    if axis == "contrast":
        out = img.copy()
        for b in boxes:
            shrink_box(out, b, float(v))
        return out
    if axis == "blur":
        k = int(round(float(v) * 3)) | 1
        return cv2.GaussianBlur(img, (k, k), float(v))
    if axis == "noise":
        rng = np.random.default_rng(seed)
        n = rng.normal(0, float(v), img.shape).astype(np.float32)
        return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)
    if axis == "jpeg":
        ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(v)])
        if not ok:
            return img
        return cv2.imdecode(enc, cv2.IMREAD_COLOR)
    if axis == "gamma":
        lut = np.array([((i / 255.0) ** float(v)) * 255 for i in range(256)], np.uint8)
        return cv2.LUT(img, lut)
    if axis == "downscale":
        H, W = img.shape[:2]
        h, w = max(8, int(round(H * float(v)))), max(8, int(round(W * float(v))))
        small = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
    raise SystemExit(f"[e37] 未知轴 {axis}")


# ---------------------------------------------------------------- 统计量
def ring_mean(g: np.ndarray, box):
    H, W = g.shape
    x1, y1, x2, y2 = box
    bx1, by1 = max(0, x1 - MARGIN), max(0, y1 - MARGIN)
    bx2, by2 = min(W, x2 + MARGIN), min(H, y2 + MARGIN)
    outer = g[by1:by2, bx1:bx2]
    mask = np.ones(outer.shape, bool)
    mask[y1 - by1:y2 - by1, x1 - bx1:x2 - bx1] = False
    if mask.sum() < 4:
        return None
    return float(outer[mask].mean())


def box_stats(img: np.ndarray, boxes):
    """返回每框的 (weber, rms, grad, hf)，以及整图的 mean/std。"""
    g = img.mean(axis=2).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.abs(gx) + np.abs(gy)
    # 高频占比：减去 3×3 均值后的能量 / 总能量
    blur = cv2.blur(g, (3, 3))
    hf = np.abs(g - blur)
    out = []
    for b in boxes:
        x1, y1, x2, y2 = b
        if x2 - x1 < 3 or y2 - y1 < 3:
            continue
        bm = ring_mean(g, b)
        if bm is None:
            continue
        sub = g[y1:y2, x1:x2]
        mu = float(sub.mean())
        weber = abs(mu - bm) / (bm + EPS)
        rms = float(sub.std() / (mu + EPS))
        grad = float(mag[y1:y2, x1:x2].mean())
        hf_r = float(hf[y1:y2, x1:x2].mean() / (sub.std() + EPS))
        out.append((weber, rms, grad, hf_r))
    return out, float(g.mean()), float(g.std())


# ---------------------------------------------------------------- 主流程
def list_split_images(src_yaml: Path, split: str):
    cfg = yaml.safe_load(src_yaml.read_text(encoding="utf-8"))
    root = Path(cfg.get("path") or src_yaml.parent)
    root = root if root.is_absolute() else (src_yaml.parent / root).resolve()
    v = cfg.get(split)
    if v is None:
        raise SystemExit(f"[e37] {src_yaml} 里没有 {split}")
    p = Path(v)
    p = p if p.is_absolute() else (root / p)
    if p.is_file():
        lines = [Path(x.strip()) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
        return [x if x.is_absolute() else (root / x) for x in lines], cfg
    imgs = sorted(x for x in p.rglob("*") if x.suffix.lower() in IMG_EXT and not x.name.startswith("."))
    return imgs, cfg


def label_for(img: Path, src_yaml: Path) -> Path:
    s = str(img)
    if "/images/" in s.replace("\\", "/"):
        cand = Path(s.replace("\\", "/").replace("/images/", "/labels/"))
        cand = cand.with_suffix(".txt")
        if cand.exists():
            return cand
    cfg = yaml.safe_load(src_yaml.read_text(encoding="utf-8"))
    root = Path(cfg.get("path") or src_yaml.parent)
    root = root if root.is_absolute() else (src_yaml.parent / root).resolve()
    return root / "labels" / f"{img.stem}.txt"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-yaml", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jpeg-quality", type=int, default=95, help="非 jpeg 轴的保存质量")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    src_yaml = Path(args.src_yaml)
    imgs, cfg = list_split_images(src_yaml, args.split)
    if args.limit:
        imgs = imgs[: args.limit]
    if not imgs:
        raise SystemExit("[e37] 没找到图")
    out = Path(args.out)
    names = cfg.get("names")
    if isinstance(names, dict):
        names = [names[i] for i in sorted(names)]
    if not names:
        raise SystemExit("[e37] 源 yaml 没有 names")

    conds = ["clean"] + [cond_name(ax, v) for ax, vs in AXES.items() for v in vs]
    spec = {c: (None, None) for c in conds}
    for ax, vs in AXES.items():
        for v in vs:
            spec[cond_name(ax, v)] = (ax, v)
    print(f"[e37] {args.name}: {len(imgs)} 图 × {len(conds)} 条件 = {len(imgs) * len(conds)} 张派生图",
          flush=True)

    acc = {c: {"weber": [], "rms": [], "grad": [], "hf": [], "mu": [], "sd": []} for c in conds}
    lists = {c: [] for c in conds}
    n_neg = 0
    for i, ip in enumerate(imgs):
        img = imread_bgr(ip)
        H, W = img.shape[:2]
        lbl = label_for(ip, src_yaml)
        boxes = read_boxes(lbl, W, H)
        if not boxes:
            # 负样本（无框背景图）：硬币集里约 11% 的图就是这种，不能丢——
            # 丢了会改变评测集的 FP 组成。全局轴照常退化，contrast 轴无框可缩→原样复制；
            # 框级统计量（Weber/RMS/梯度/高频）不计入，全图 μ/σ 照常计入。
            n_neg += 1
        for c in conds:
            ax, v = spec[c]
            deg = img if ax is None else degrade(img, ax, v, boxes, seed=zlib.crc32(f"{ip.stem}|{c}".encode()) & 0x7FFFFFFF)
            dst = out / "images" / c / f"{ip.stem}.jpg"
            imwrite_jpg(dst, deg, q=args.jpeg_quality)
            ldst = out / "labels" / c / f"{ip.stem}.txt"
            if not ldst.exists():
                ldst.parent.mkdir(parents=True, exist_ok=True)
                # 负样本在源数据里本来就没有 txt（YOLO 用"缺文件"表示无框），
                # 这里落一个空 txt 而不是 copyfile，否则 copyfile 直接 FileNotFoundError
                # 把整条链打断（2026-11-21 就挂在这里：coin 50/102）。
                if lbl.exists():
                    shutil.copyfile(lbl, ldst)
                else:
                    ldst.write_text("", encoding="utf-8")
            lists[c].append(dst.resolve())
            st, mu, sd = box_stats(deg, boxes)
            for w, r, g_, h_ in st:
                acc[c]["weber"].append(w); acc[c]["rms"].append(r)
                acc[c]["grad"].append(g_); acc[c]["hf"].append(h_)
            acc[c]["mu"].append(mu); acc[c]["sd"].append(sd)
        if (i + 1) % 50 == 0:
            print(f"[e37] {args.name} {i + 1}/{len(imgs)}", flush=True)

    stats = {}
    for c in conds:
        a = acc[c]
        stats[c] = {
            "axis": spec[c][0], "level": spec[c][1],
            "weber": round(float(np.mean(a["weber"])), 6) if a["weber"] else None,
            "rms": round(float(np.mean(a["rms"])), 6) if a["rms"] else None,
            "grad": round(float(np.mean(a["grad"])), 6) if a["grad"] else None,
            "hf": round(float(np.mean(a["hf"])), 6) if a["hf"] else None,
            "img_mu": round(float(np.mean(a["mu"])), 4) if a["mu"] else None,
            "img_sd": round(float(np.mean(a["sd"])), 4) if a["sd"] else None,
            "n_img": len(lists[c]),
        }
        lst = out / "lists" / f"{c}.txt"
        lst.parent.mkdir(parents=True, exist_ok=True)
        lst.write_text("\n".join(str(p) for p in lists[c]), encoding="utf-8")
        y = out / f"y_{args.name}_{c}.yaml"
        # ultralytics 校 yaml 时强制要 train 键；E37 只做评测，train 填 clean 清单占位
        y.write_text(f"path: {out.as_posix()}\n"
                     f"train: {(out / 'lists' / 'clean.txt').as_posix()}\n"
                     f"val: {lst.as_posix()}\n"
                     "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)),
                     encoding="utf-8")
        if stats[c]["n_img"] != len(imgs):
            raise SystemExit(f"[e37] {c} 只落了 {stats[c]['n_img']}/{len(imgs)} 张")

    (out / f"battery_{args.name}.json").write_text(
        json.dumps({"dataset": args.name, "src_yaml": str(src_yaml), "split": args.split,
                    "n_img": len(imgs), "n_neg": n_neg, "conditions": stats},
                   ensure_ascii=False, indent=1),
        encoding="utf-8")
    print(f"[e37] DONE {args.name}：{len(conds)} 条件 × {len(imgs)} 图（其中负样本 {n_neg}）-> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
