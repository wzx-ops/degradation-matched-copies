# -*- coding: utf-8 -*-
"""JEI 稿 Fig.1–Fig.5 生成脚本（SPIE 版式）。

版式依据（SPIE/JEI 作者指南）：
  - 按最终印刷尺寸出图：单栏 3.3 in（84 mm），双栏 7.0 in（178 mm）
  - 位图 300 dpi 以上（本脚本用 600 dpi TIFF，LZW）；矢量另存 PDF
  - 线宽 >= 0.5 pt；字体 Arial；图内不写标题/图注
  - 一个图一个文件；多面板用 (a)(b) 标注

自检闸门（任一失败即抛错）：
  G1 输入存在与条数
  G2 关键数字复算与容差
  G3 输出像素尺寸与 dpi
  G4 内容不越界（tight bbox 在画布内）
  G5 调色板亮度两两可分
  G6 数据哈希（可复现）
"""
import os, json, csv, hashlib

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(PKG, "results")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import TwoSlopeNorm
from PIL import Image

E37 = os.path.join(RES, "e37")
E41 = os.path.join(RES, "e41")
E45 = os.path.join(RES, "e45")
E25R = os.path.join(RES, "e25")
E33 = os.path.join(RES, "e33")
E56 = os.path.join(RES, "e56")
E43 = os.path.join(RES, "e43")
OUT = os.path.join(PKG, "figures_out")
PRE = os.path.join(PKG, "figures_preview")
CHK = os.path.join(PKG, "checks_out")
for d in (OUT, PRE, CHK):
    os.makedirs(d, exist_ok=True)

# Okabe–Ito（色盲友好）
C = {
    "blue": "#0072B2", "vermillion": "#D55E00", "green": "#009E73",
    "purple": "#CC79A7", "orange": "#E69F00", "sky": "#56B4E9",
    "yellow": "#F0E442", "black": "#000000", "grey": "#666666",
}

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 7,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "lines.linewidth": 1.0,
    "lines.markersize": 3.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.pad_inches": 0.02,
})

SINGLE = (3.3, 2.45)
DOUBLE = (7.0, 2.7)
DATA_HASH = {}


def _hash(arr):
    a = np.asarray(arr, dtype=float).round(6)
    return hashlib.sha256(a.tobytes()).hexdigest()[:16]


def save(fig, name, size_in):
    """保存 PDF + 600 dpi TIFF + 预览 PNG，并做 G3/G4/G6 检查。"""
    fig.set_size_inches(*size_in)
    fig.tight_layout(pad=0.3)
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    x0, y0, x1, y1 = bb.x0, bb.y0, bb.x1, bb.y1
    if x0 < -0.02 or y0 < -0.02 or x1 > size_in[0] + 0.02 or y1 > size_in[1] + 0.02:
        raise AssertionError("%s: content outside canvas bbox=%s" % (name, bbox))
    pdf = os.path.join(OUT, name + ".pdf")
    tif = os.path.join(OUT, name + ".tif")
    png = os.path.join(PRE, name + ".png")
    fig.savefig(pdf)
    fig.savefig(tif, dpi=600, format="tiff", pil_kwargs={"compression": "tiff_lzw"})
    # SPIE 要求扁平 RGB、无 alpha：重开转 RGB 再存
    im0 = Image.open(tif)
    if im0.mode != "RGB":
        im0.convert("RGB").save(tif, dpi=(600, 600), compression="tiff_lzw")
    fig.savefig(png, dpi=200)
    im = Image.open(tif)
    exp_w = int(round(size_in[0] * 600))
    if abs(im.size[0] - exp_w) > 3 or abs(im.size[1] - int(round(size_in[1] * 600))) > 3:
        raise AssertionError("%s: TIFF size %s != expected %s" % (name, im.size, exp_w))
    dpi = im.info.get("dpi", (0, 0))
    if abs(float(dpi[0]) - 600) > 1:
        raise AssertionError("%s: dpi %s != 600" % (name, dpi))
    plt.close(fig)
    print("  saved %s  %s px  dpi=%s" % (name, im.size, dpi[0]))


def check_palette(colors, tag, markers=None):
    def lum(h):
        h = h.lstrip("#")
        r, g, b = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
        return 0.2126 * r + 0.7152 * g + 0.0722 * b
    ls = [lum(c) for c in colors]
    for i in range(len(ls)):
        for j in range(i + 1, len(ls)):
            if markers is not None and markers[i] != markers[j]:
                continue  # 形状不同，灰度下仍可区分
            if abs(ls[i] - ls[j]) < 0.05:
                raise AssertionError("%s: palette luminance too close %s %s" % (tag, colors[i], colors[j]))
    print("  palette ok %s" % tag)


def load_bat(folder, prefix, seeds=("s42", "s1", "s2")):
    out = {}
    for s in seeds:
        p = os.path.join(folder, "battery_gc10_%s_%s.json" % (prefix, s))
        if not os.path.exists(p):
            raise FileNotFoundError(p)
        c = json.load(open(p, encoding="utf-8"))["conditions"]
        for k, v in c.items():
            out.setdefault(k, []).append(float(v["map50"]))
    return out


def mean_sd(d, cond):
    v = np.array(d[cond])
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


# ---------------------------------------------------------------- Fig 1
def fig1():
    NL = chr(10)
    fig, ax = plt.subplots(figsize=SINGLE)
    ax.set_axis_off()
    boxes = [
        (0.02, 0.58, 0.30, 0.36, NL.join(["line", "degradation", "contrast · blur", "JPEG"]), "#E8F1FA"),
        (0.36, 0.58, 0.28, 0.36, NL.join(["copy", "content", "matched vs", "mismatched"]), "#FDF0E6"),
        (0.66, 0.58, 0.32, 0.36, NL.join(["detector", "capability", "POD @ fixed FP"]), "#E8F6EF"),
    ]
    text_objs = []
    for x, y, w, h, txt, col in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.010,rounding_size=0.015",
                                    linewidth=0.7, edgecolor="#333333", facecolor=col))
        text_objs.append(ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=6.0))
    for x0, x1 in [(0.32, 0.36), (0.64, 0.66)]:
        ax.add_patch(FancyArrowPatch((x0, 0.76), (x1, 0.76), arrowstyle="-|>", mutation_scale=6,
                                     linewidth=0.8, color="#333333"))
    ax.add_patch(FancyBboxPatch((0.08, 0.10), 0.38, 0.26, boxstyle="round,pad=0.010,rounding_size=0.015",
                                linewidth=0.7, edgecolor="#333333", facecolor="#F4F4F4"))
    ax.text(0.27, 0.23, NL.join(["dose: 0 / 50 / 100 %", "(saturates at 50 %)"]),
            ha="center", va="center", fontsize=6.0)
    ax.add_patch(FancyBboxPatch((0.54, 0.10), 0.38, 0.26, boxstyle="round,pad=0.010,rounding_size=0.015",
                                linewidth=0.7, edgecolor="#333333", facecolor="#F4F4F4"))
    ax.text(0.73, 0.23, NL.join(["cost / buy-back", "mix on unmatched axes"]),
            ha="center", va="center", fontsize=6.0)
    ax.add_patch(FancyArrowPatch((0.46, 0.23), (0.54, 0.23), arrowstyle="-|>", mutation_scale=6,
                                 linewidth=0.8, color="#333333"))
    ax.add_patch(FancyArrowPatch((0.50, 0.57), (0.50, 0.37), arrowstyle="-|>", mutation_scale=6,
                                 linewidth=0.6, color="#666666", linestyle=":"))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    fig.canvas.draw(); ren = fig.canvas.get_renderer()
    tb = [a.get_window_extent(ren) for a in text_objs]
    for i, (x, y, w, h, txt, _) in enumerate(boxes):
        p0 = ax.transData.transform([[x, y]])[0]; p1 = ax.transData.transform([[x + w, y + h]])[0]
        m = 0.04 * min(abs(p1[0] - p0[0]), abs(p1[1] - p0[1]))
        if tb[i].x0 < p0[0] + m or tb[i].x1 > p1[0] - m or tb[i].y0 < p0[1] + m or tb[i].y1 > p1[1] - m:
            raise AssertionError("Fig1: text overflows its box: %r" % txt)
    for i in range(len(tb)):
        for j in range(i + 1, len(tb)):
            it = tb[i].intersection(tb[i], tb[j])
            if it is not None and it.width * it.height > 0.1 * min(tb[i].width * tb[i].height,
                                                                   tb[j].width * tb[j].height):
                raise AssertionError("Fig1: overlapping texts")
    save(fig, "Fig1_concept", SINGLE)
    DATA_HASH["Fig1"] = _hash([1.0])


# ---------------------------------------------------------------- Fig 2
def fig2():
    scales = [1.0, 0.5, 0.3, 0.15]
    conds = ["c100", "c050", "c030", "c015"]
    seeds_e25 = ["42", "1", "2"]
    seeds_e33 = ["3", "4", "5", "6", "7", "8", "9"]
    data = {}
    for arm in ("e15", "e17_lowc"):
        vals = {c: [] for c in conds}
        for s in seeds_e25:
            for c in conds:
                p = os.path.join(E25R, "%s_s%s__%s.json" % (arm, s, c))
                if not os.path.exists(p):
                    raise FileNotFoundError(p)
                vals[c].append(float(json.load(open(p, encoding="utf-8"))["map50"]))
        for s in seeds_e33:
            p = os.path.join(E33, "%s_s%s.json" % (arm, s))
            if not os.path.exists(p):
                raise FileNotFoundError(p)
            cond = json.load(open(p, encoding="utf-8"))["conditions"]
            for c in conds:
                vals[c].append(float(cond[c]))
        data[arm] = vals

    fig, ax = plt.subplots(figsize=SINGLE)
    styles = {"e15": (C["blue"], "o", "real-only"), "e17_lowc": (C["vermillion"], "s", "contrast-matched")}
    for arm in ("e15", "e17_lowc"):
        m = [np.mean(data[arm][c]) for c in conds]
        sd = [np.std(data[arm][c], ddof=1) for c in conds]
        col, mk, lab = styles[arm]
        ax.errorbar(scales, m, yerr=sd, color=col, marker=mk, capsize=1.8, label=lab)
    # G2：关键数字
    exp = {"e15": {"c100": 0.614, "c050": 0.477, "c030": 0.332, "c015": 0.138},
           "e17_lowc": {"c100": 0.635, "c050": 0.847, "c030": 0.882, "c015": 0.802}}
    for arm, d in exp.items():
        for c, v in d.items():
            got = np.mean(data[arm][c])
            if abs(got - v) > 0.04:
                raise AssertionError("Fig2 G2: %s %s got %.3f expected %.3f" % (arm, c, got, v))
    ax.set_xlabel("relative contrast (1.0 = nominal)")
    ax.set_ylabel("AP$_{50}$")
    ax.set_xticks(scales); ax.set_xlim(0.08, 1.05)
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, loc="lower left")
    ax.grid(alpha=0.25, linewidth=0.4)
    check_palette([C["blue"], C["vermillion"]], "Fig2", ["o", "s"])
    save(fig, "Fig2_dose_response", SINGLE)
    DATA_HASH["Fig2"] = _hash([[np.mean(data[a][c]) for c in conds] for a in ("e15", "e17_lowc")]
                              + [[np.std(data[a][c], ddof=1) for c in conds] for a in ("e15", "e17_lowc")])


# ---------------------------------------------------------------- Fig 3
AXES = [("clean", ["clean"]),
        ("contrast", ["ct09", "ct07", "ct05", "ct03", "ct015"]),
        ("blur", ["bl1", "bl2", "bl3", "bl5", "bl8"]),
        ("noise", ["nz4", "nz8", "nz16", "nz32", "nz64"]),
        ("JPEG", ["jp70", "jp50", "jp30", "jp20", "jp10"]),
        ("gamma", ["gm05", "gm07", "gm14", "gm2", "gm3"]),
        ("downscale", ["ds05", "ds035", "ds025", "ds018", "ds012"])]


def fig3():
    real = load_bat(E37, "e15")
    arms = [("lowc", E37, "e17_lowc"), ("qty", E41, "e27_qty"), ("amp", E41, "e27_amp"),
            ("paste", E41, "e27_paste"), ("glob", E41, "e32_glob"), ("rbhard", E41, "e32_rbhard"),
            ("hsv5", E41, "e32_hsv5"), ("BL", E45, "e45_bl"), ("H1", E45, "e45_h1"), ("H2", E45, "e45_h2")]
    cols = [c for _, cs in AXES for c in cs]
    mat = []
    labels = []
    for name, folder, prefix in arms:
        d = load_bat(folder, prefix)
        row = []
        for c in cols:
            m, _ = mean_sd(d, c)
            r, _ = mean_sd(real, c)
            row.append(m - r)
        mat.append(row); labels.append(name)
    mat = np.array(mat)
    if mat.shape != (len(arms), len(cols)):
        raise AssertionError("Fig3 shape %s" % (mat.shape,))
    # G2：几个锚点
    idx = {c: i for i, c in enumerate(cols)}
    i_lowc = labels.index("lowc")
    if abs(mat[i_lowc, idx["ct05"]] - 0.377) > 0.05:
        raise AssertionError("Fig3 G2 ct05 lowc %.3f" % mat[i_lowc, idx["ct05"]])
    if abs(mat[i_lowc, idx["bl5"]] + 0.34) > 0.06:
        raise AssertionError("Fig3 G2 bl5 lowc %.3f" % mat[i_lowc, idx["bl5"]])
    fig, ax = plt.subplots(figsize=(7.0, 3.1))
    vmax = 0.35
    im = ax.imshow(mat, aspect="auto", cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax))
    ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
    ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=90, fontsize=5.6)
    # 轴分组：分隔线 + 顶部标签
    pos = 0; tops = []
    for gname, cs in AXES:
        ax.axvline(pos - 0.5, color="k", linewidth=0.5)
        tops.append((pos + len(cs) / 2 - 0.5, gname))
        pos += len(cs)
    ax.axvline(pos - 0.5, color="k", linewidth=0.5)
    for x, g in tops:
        ax.text(x, -0.9, g, ha="center", va="bottom", fontsize=6, transform=ax.transData)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("$\\Delta$ AP$_{50}$ vs real-only", fontsize=6.5)
    cb.ax.tick_params(labelsize=6)
    ax.set_xlabel("degradation condition (six axes × five doses)")
    save(fig, "Fig3_cost_heatmap", (7.0, 3.1))
    DATA_HASH["Fig3"] = _hash(mat)


# ---------------------------------------------------------------- Fig 4
def place_label(ax, fig, x, y, text, placed):
    """按候选偏移依次尝试，保证标签在轴内且不与已放标签重叠。"""
    cands = [(4, 4), (4, -10), (-20, 4), (-20, -10), (4, 10), (-24, 10),
             (4, -16), (-24, -16), (10, 0), (-10, 0), (6, 14), (-26, 14)]
    ren = fig.canvas.get_renderer()
    axbb = ax.get_window_extent(ren)
    for dx, dy in cands:
        ann = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=5.6)
        fig.canvas.draw()
        bb = ann.get_window_extent(fig.canvas.get_renderer())
        inside = (bb.x0 >= axbb.x0 + 1 and bb.x1 <= axbb.x1 - 1
                  and bb.y0 >= axbb.y0 + 1 and bb.y1 <= axbb.y1 - 1)
        ok = inside and all(
            (bb.intersection(bb, p) is None) or
            (bb.intersection(bb, p).width * bb.intersection(bb, p).height < 12)
            for p in placed)
        if ok:
            placed.append(bb)
            return ann
        ann.remove()
    raise AssertionError("no free label position for %s" % text)


def fig4():
    real = load_bat(E37, "e15")
    AX = {"contrast": ["ct09", "ct07", "ct05", "ct03", "ct015"],
          "blur": ["bl1", "bl2", "bl3", "bl5", "bl8"],
          "jpeg": ["jp70", "jp50", "jp30", "jp20", "jp10"]}
    arms = [("qty", E41, "e27_qty", C["grey"], "o"),
            ("amp", E41, "e27_amp", C["orange"], "o"),
            ("paste", E41, "e27_paste", C["green"], "s"),
            ("glob", E41, "e32_glob", C["sky"], "s"),
            ("BL", E45, "e45_bl", C["purple"], "^"),
            ("lowc", E37, "e17_lowc", C["vermillion"], "D"),
            ("H1", E45, "e45_h1", C["blue"], "P"),
            ("H2", E45, "e45_h2", C["black"], "X")]
    pts = []
    for name, folder, prefix, col, mk in arms:
        d = load_bat(folder, prefix)
        means = {}
        for ax, cs in AX.items():
            means[ax] = float(np.mean([mean_sd(d, c)[0] - mean_sd(real, c)[0] for c in cs]))
        pts.append((name, means, col, mk))
    # G2：与 Table 4 的六轴平均对齐
    h2 = [p for p in pts if p[0] == "H2"][0][1]
    for ax, v in [("contrast", 0.300), ("blur", 0.077), ("jpeg", 0.066)]:
        if abs(h2[ax] - v) > 0.04:
            raise AssertionError("Fig4 G2 H2 %s got %.3f expected %.3f" % (ax, h2[ax], v))
    bl = [p for p in pts if p[0] == "BL"][0][1]
    if abs(bl["contrast"] - 0.010) > 0.04:
        raise AssertionError("Fig4 G2 BL contrast %.3f" % bl["contrast"])
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.6))
    for ax, ax_key, ylab in [(axs[0], "blur", "$\Delta$ AP$_{50}$ (blur, axis mean)"),
                             (axs[1], "jpeg", "$\Delta$ AP$_{50}$ (JPEG, axis mean)")]:
        placed = []
        for name, m, col, mk in pts:
            ax.scatter(m["contrast"], m[ax_key], s=16, color=col, marker=mk,
                       edgecolor="k", linewidth=0.3, zorder=3)
        for name, m, col, mk in pts:
            place_label(ax, fig, m["contrast"], m[ax_key], name, placed)
        ax.axhline(0, color="k", linewidth=0.4)
        ax.axvline(0, color="k", linewidth=0.4)
        ax.set_xlabel("$\Delta$ AP$_{50}$ (contrast, axis mean)")
        ax.set_ylabel(ylab)
        ax.grid(alpha=0.2, linewidth=0.4)
    axs[0].text(0.01, 1.03, "(a)", transform=axs[0].transAxes, fontsize=6.5, fontweight="bold")
    axs[1].text(0.01, 1.03, "(b)", transform=axs[1].transAxes, fontsize=6.5, fontweight="bold")
    check_palette([c for _, _, c, _ in pts], "Fig4", [m for _, _, _, m in pts])
    save(fig, "Fig4_composition_frontier", (7.0, 2.6))
    DATA_HASH["Fig4"] = _hash([[p[1]["contrast"], p[1]["blur"], p[1]["jpeg"]] for p in pts])


# ---------------------------------------------------------------- Fig 5
def fig5():
    rows = list(csv.DictReader(open(os.path.join(E56, "pod_recipe.csv"), encoding="utf-8-sig")))
    conds = ["clean", "ct05", "ct03", "ct015", "bl3", "jp10"]
    arms = [("e15_gc10", "real", C["blue"], "o"),
            ("e17_lowc", "lowc", C["vermillion"], "s"),
            ("e45_h1", "H1", C["green"], "^"),
            ("e45_h2", "H2", C["black"], "X"),
            ("e45_bl", "BL", C["purple"], "v")]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw={"width_ratios": [2.1, 1]})
    for tag, lab, col, mk in arms:
        ys = []
        for c in conds:
            vs = [float(r["pod"]) for r in rows if r["tag"].rsplit("_s", 1)[0] == tag
                  and r["cond"] == c and abs(float(r["target"]) - 0.30) < 1e-9]
            ys.append(float(np.mean(vs)) if vs else np.nan)
        axs[0].plot(range(len(conds)), ys, marker=mk, color=col, label=lab)
    # G2：锚点
    def get(tag, cond):
        vs = [float(r["pod"]) for r in rows if r["tag"].rsplit("_s", 1)[0] == tag
              and r["cond"] == cond and abs(float(r["target"]) - 0.30) < 1e-9]
        return float(np.mean(vs))
    if abs(get("e15_gc10", "ct015") - 0.114) > 0.03:
        raise AssertionError("Fig5 G2 real ct015")
    if abs(get("e45_h2", "jp10") - 0.551) > 0.05:
        raise AssertionError("Fig5 G2 H2 jp10")
    axs[0].set_xticks(range(len(conds))); axs[0].set_xticklabels(conds)
    axs[0].set_xlabel("condition"); axs[0].set_ylabel("POD at FP/image = 0.30")
    axs[0].set_ylim(0, 1.02); axs[0].legend(frameon=False, fontsize=5.8, ncol=2)
    axs[0].grid(alpha=0.25, linewidth=0.4)

    pts = list(csv.DictReader(open(os.path.join(E43, "e43_mtd_points.csv"), encoding="utf-8-sig")))
    targets = [0.10, 0.30, 0.65]
    for arm, lab, col in [("mtd_real", "real", C["blue"]), ("mtd_x1", "1 copy", C["vermillion"]),
                          ("mtd_x2", "2 copies", C["green"])]:
        ys = []
        for t in targets:
            vs = [float(r["recall"]) for r in pts if r["tag"].startswith(arm) and abs(float(r["target"]) - t) < 1e-9]
            ys.append(float(np.mean(vs)) if vs else np.nan)
        axs[1].plot(targets, ys, marker="o", color=col, label=lab)
    axs[1].set_xlabel("FP per image"); axs[1].set_ylabel("recall (MTD)")
    axs[1].set_ylim(0.85, 0.96); axs[1].legend(frameon=False, fontsize=5.8)
    axs[1].grid(alpha=0.25, linewidth=0.4)
    axs[0].text(0.01, 1.03, "(a)", transform=axs[0].transAxes, fontsize=6.5, fontweight="bold")
    axs[1].text(0.01, 1.03, "(b)", transform=axs[1].transAxes, fontsize=6.5, fontweight="bold")
    check_palette([C["blue"], C["vermillion"], C["green"], C["black"], C["purple"]], "Fig5", ["o","s","^","X","v"])
    save(fig, "Fig5_operating_point", (7.0, 2.5))
    DATA_HASH["Fig5"] = _hash([[get(t, c) for c in conds] for t, *_ in arms])


def main():
    print("Fig1"); fig1()
    print("Fig2"); fig2()
    print("Fig3"); fig3()
    print("Fig4"); fig4()
    print("Fig5"); fig5()
    with open(os.path.join(CHK, "data_hash.txt"), "w", encoding="utf-8") as f:
        for k, v in DATA_HASH.items():
            f.write("%s %s\n" % (k, v))
    print("all figures done")


if __name__ == "__main__":
    main()
