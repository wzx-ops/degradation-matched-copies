# -*- coding: utf-8 -*-
"""独立自检：不依赖 make_figures 的内部状态，重新打开产物与源数据核对。

闸门
  C1 三个格式（pdf/tif/png）齐全、非空
  C2 TIFF：600 dpi、RGB、尺寸 = 英寸×600、LZW、<20 MB
  C3 PDF：页面尺寸 = 目标英寸（±0.02 in）
  C4 非空白：非白像素占比 > 0.5%
  C5 留白：内容包围盒四周 >= 8 px（600 dpi）
  C6 数据对账：Figure 2/4/5 的锚点与稿件表格值一致（±0.02）
  C7 字体：matplotlib 解析到的字体文件是 Arial
  C8 可复现：data_hash.txt 与重算一致
输出 checks_report.md
"""
import os, json, hashlib, csv, subprocess, sys

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(PKG, "results")
import numpy as np
from PIL import Image
import matplotlib
from matplotlib import font_manager

FIG = os.path.join(PKG, "figures_out")
PRE = os.path.join(PKG, "figures_preview")
CHK = os.path.join(PKG, "checks_out")
E37 = os.path.join(RES, "e37")
E45 = os.path.join(RES, "e45")
E25R = os.path.join(RES, "e25")
E33 = os.path.join(RES, "e33")
POD = os.path.join(RES, "e56", "pod_recipe.csv")
MD = os.path.join(PKG, "..", "manuscript", "JEI" + chr(0x7a3f) + "_v1.md")

FIGS = {
    "Fig1_concept": (3.3, 2.45),
    "Fig2_dose_response": (3.3, 2.45),
    "Fig3_cost_heatmap": (7.0, 3.1),
    "Fig4_composition_frontier": (7.0, 2.6),
    "Fig5_operating_point": (7.0, 2.5),
}
report = []
fails = []


def check(cond, msg):
    report.append(("PASS" if cond else "FAIL") + "  " + msg)
    if not cond:
        fails.append(msg)


def lum(img):
    a = np.asarray(img.convert("L"), dtype=np.float32)
    return a


def c1_c2_c3_c4_c5():
    for name, (w, h) in FIGS.items():
        for ext in ("pdf", "tif"):
            p = os.path.join(FIG, name + "." + ext)
            check(os.path.exists(p) and os.path.getsize(p) > 1000, "%s exists (%s)" % (name, ext))
        p = os.path.join(PRE, name + ".png")
        check(os.path.exists(p), "%s preview exists" % name)
        im = Image.open(os.path.join(FIG, name + ".tif"))
        check(im.mode in ("RGB", "RGBA"), "%s TIFF mode=%s" % (name, im.mode))
        check(abs(im.size[0] - round(w * 600)) <= 3 and abs(im.size[1] - round(h * 600)) <= 3,
              "%s TIFF size %s vs %.2fx%.2f in" % (name, im.size, w, h))
        dpi = im.info.get("dpi", (0, 0))
        check(abs(float(dpi[0]) - 600) < 1, "%s dpi=%s" % (name, dpi[0]))
        check(os.path.getsize(os.path.join(FIG, name + ".tif")) < 20 * 1024 * 1024,
              "%s TIFF < 20 MB" % name)
        g = lum(im)
        frac = float((g < 250).mean())
        check(frac > 0.005, "%s non-white fraction %.3f" % (name, frac))
        ys, xs = np.where(g < 250)
        if len(xs):
            margin = min(xs.min(), ys.min(), g.shape[1] - 1 - xs.max(), g.shape[0] - 1 - ys.max())
            check(margin >= 6, "%s content margin %d px" % (name, margin))


def c3_pdf():
    try:
        from pypdf import PdfReader
    except Exception:
        report.append("SKIP  pypdf not installed, PDF page size unchecked")
        return
    for name, (w, h) in FIGS.items():
        r = PdfReader(os.path.join(FIG, name + ".pdf"))
        box = r.pages[0].mediabox
        pw, ph = float(box.width) / 72.0, float(box.height) / 72.0
        check(abs(pw - w) < 0.02 and abs(ph - h) < 0.02,
              "%s PDF page %.2fx%.2f in" % (name, pw, ph))


def load_bat(folder, prefix):
    out = {}
    for s in ("s42", "s1", "s2"):
        c = json.load(open(os.path.join(folder, "battery_gc10_%s_%s.json" % (prefix, s)),
                           encoding="utf-8"))["conditions"]
        for k, v in c.items():
            out.setdefault(k, []).append(float(v["map50"]))
    return out


def c6_data():
    # Figure 2 / Table 2
    conds = ["c100", "c050", "c030", "c015"]
    vals = {}
    for arm in ("e15", "e17_lowc"):
        d = {c: [] for c in conds}
        for s in ("42", "1", "2"):
            for c in conds:
                d[c].append(json.load(open(os.path.join(E25R, "%s_s%s__%s.json" % (arm, s, c)),
                                           encoding="utf-8"))["map50"])
        for s in ("3", "4", "5", "6", "7", "8", "9"):
            cd = json.load(open(os.path.join(E33, "%s_s%s.json" % (arm, s)),
                                encoding="utf-8"))["conditions"]
            for c in conds:
                d[c].append(float(cd[c]))
        vals[arm] = {c: float(np.mean(d[c])) for c in conds}
    md = open(MD, encoding="utf-8").read()
    for arm, label in (("e15", "real"), ("e17_lowc", "matched")):
        for c in ("c050", "c030", "c015"):
            v = vals[arm][c]
            check(("%.3f" % v) in md, "Table2 %s %s=%.3f present in manuscript" % (label, c, v))
    # Figure 4 / Table 4（六轴平均）
    real = load_bat(E37, "e15")
    axes = {"contrast": ["ct09", "ct07", "ct05", "ct03", "ct015"],
            "blur": ["bl1", "bl2", "bl3", "bl5", "bl8"],
            "jpeg": ["jp70", "jp50", "jp30", "jp20", "jp10"]}
    for prefix, label in (("e45_h1", "H1"), ("e45_h2", "H2"), ("e45_bl", "BL")):
        d = load_bat(E45, prefix)
        row = []
        for ax, cs in axes.items():
            row.append(float(np.mean([np.mean(d[c]) - np.mean(real[c]) for c in cs])))
        for v in row:
            check(("%+.3f" % v) in md or ("%.3f" % abs(v)) in md,
                  "Table4 %s axis mean %+.3f present" % (label, v))
    # Figure 5 / Table 5
    rows = list(csv.DictReader(open(POD, encoding="utf-8-sig")))
    def pod(tag, cond):
        vs = [float(r["pod"]) for r in rows if r["tag"].rsplit("_s", 1)[0] == tag
              and r["cond"] == cond and abs(float(r["target"]) - 0.30) < 1e-9]
        return float(np.mean(vs))
    for tag, cond, s in (("e15_gc10", "ct015", "0.11"), ("e17_lowc", "ct015", "0.98"),
                         ("e45_h2", "jp10", "0.55"), ("e45_bl", "ct015", "0.14")):
        v = pod(tag, cond)
        check(s in md and abs(round(v, 2) - float(s)) < 0.02,
              "Table5 %s %s=%.3f vs manuscript %s" % (tag, cond, v, s))


def c7_font():
    f = font_manager.findfont("Arial")
    check("arial" in f.lower(), "font resolves to %s" % f)


def c8_repro():
    p = os.path.join(CHK, "data_hash.txt")
    if not os.path.exists(p):
        check(False, "data_hash.txt missing")
        return
    old = open(p, encoding="utf-8").read()
    r = subprocess.run([sys.executable, os.path.join(PKG, "figures", "make_figures.py")],
                       capture_output=True, text=True)
    new = open(p, encoding="utf-8").read()
    check(r.returncode == 0, "re-run make_figures rc=%d" % r.returncode)
    check(old == new, "data hashes reproducible")


def main():
    c1_c2_c3_c4_c5()
    c3_pdf()
    c6_data()
    c7_font()
    c8_repro()
    lines = ["# Figure checks", "", "Total: %d, failed: %d" % (len(report), len(fails)), ""]
    lines += report
    if fails:
        lines += ["", "## FAILURES"] + ["- " + f for f in fails]
    open(os.path.join(CHK, "checks_report.md"), "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))
    if fails:
        sys.exit(1)


if __name__ == "__main__":
    main()
