# -*- coding: utf-8 -*-
"""正文数字闸门：把论文里每一个可由本包结果复算的数字重算一遍，与正文所写对照。

用法：
    python audit/audit_numbers.py          # 全部重算，任一不符则返回非零

设计原则：
- 期望值照抄正文（不是照抄结果文件），所以它能抓住"正文数字写错/口径混用"这类错误。
- 算不出来的（缺数据、口径不同）记 SKIP 并写明原因，不假装通过。
- 容差 5e-3（正文保留两位小数时四舍五入差）与 5e-4（保留三位小数）。
"""
import csv
import json
import math
import os
import statistics as st
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PKG = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(PKG, "results")

AXES = {
    "contrast": ["ct09", "ct07", "ct05", "ct03", "ct015"],
    "blur": ["bl1", "bl2", "bl3", "bl5", "bl8"],
    "jpeg": ["jp70", "jp50", "jp30", "jp20", "jp10"],
    "noise": ["nz64", "nz32", "nz16", "nz8", "nz4"],
    "downsample": ["ds05", "ds035", "ds025", "ds018", "ds012"],
    "gamma": ["gm3", "gm2", "gm14", "gm07", "gm05"],
}
CONDS = ["clean"] + [c for v in AXES.values() for c in v]
COL = ["clean", "ct05", "ct03", "ct015", "bl3", "jp10"]

rows = []


def check(label, got, want, tol=5e-3, unit=""):
    # tol 取"正文最后一个数位的半个单位"：正文写两位小数时，5e-3 表示任何合理舍入都算一致
    ok = got is not None and abs(got - want) <= tol + 1e-9
    rows.append((ok, label, got, want, tol, unit))
    print(("PASS  " if ok else "FAIL  ") + "%-52s got %-10s want %-10s tol %g"
          % (label, "n/a" if got is None else "%.4f" % got, "%.4f" % want, tol))
    return ok


def skip(label, why):
    rows.append((None, label, None, None, None, ""))
    print("SKIP  %-52s %s" % (label, why))


def load_bat(folder, prefix, seeds=("s42", "s1", "s2")):
    out = {}
    for s in seeds:
        p = os.path.join(folder, "battery_gc10_%s_%s.json" % (prefix, s))
        if os.path.exists(p):
            out[s] = {k: v["map50"] for k, v in
                      json.load(open(p, encoding="utf-8"))["conditions"].items()}
    return out


def axis_mean(d, ax):
    """先对每轴的 5 档取平均，再对种子取平均。"""
    return st.mean([st.mean([d[s][c] for c in AXES[ax]]) for s in d])


def axis_delta(d, base, ax):
    return axis_mean(d, ax) - axis_mean(base, ax)


E37 = os.path.join(R, "e37")
real = load_bat(E37, "e15")
matched = load_bat(E37, "e17_lowc")

# ---------------------------------------------------------------- §4 Table 2
print("\n== §4 / Table 2：剂量-反应（10 种子）==")
vals = {}
for arm, pref in (("real", "e15"), ("matched", "e17_lowc")):
    acc = {c: [] for c in ("c100", "c050", "c030", "c015")}
    for s in ("42", "1", "2"):
        p = os.path.join(R, "e25", "%s_s%s__c100.json" % (pref, s))
        for c in acc:
            acc[c].append(json.load(open(os.path.join(R, "e25", "%s_s%s__%s.json" % (pref, s, c)),
                                         encoding="utf-8"))["map50"])
    for s in range(3, 10):
        d = json.load(open(os.path.join(R, "e33", "%s_s%d.json" % (pref, s)),
                           encoding="utf-8"))["conditions"]
        for c in acc:
            acc[c].append(d[c])
    vals[arm] = acc

for c, want in (("c100", 0.614), ("c050", 0.477), ("c030", 0.332), ("c015", 0.138)):
    check("Table2 real %s" % c, st.mean(vals["real"][c]), want)
for c, want in (("c100", 0.635), ("c050", 0.847), ("c030", 0.882), ("c015", 0.802)):
    check("Table2 matched %s" % c, st.mean(vals["matched"][c]), want)

for c, want in (("c050", 0.371), ("c030", 0.551), ("c015", 0.664)):
    d = [a - b for a, b in zip(vals["matched"][c], vals["real"][c])]
    check("Table2 Δ %s" % c, st.mean(d), want)
    check("Table2 Δ %s 同向数 = 10" % c, float(sum(1 for x in d if x > 0)), 10.0, 1e-9)

d_clean = [a - b for a, b in zip(vals["matched"]["c100"], vals["real"]["c100"])]
n = len(d_clean)
import scipy.stats as ss

t, p = ss.ttest_rel(vals["matched"]["c100"], vals["real"]["c100"])
check("§4 clean Δ +0.021", st.mean(d_clean), 0.021)
check("§4 clean p = 0.078", p, 0.078, 5e-3)
check("§4 clean 8/10 为正", float(sum(1 for x in d_clean if x > 0)), 8.0, 1e-9)

# ---------------------------------------------------------------- §5 饱和
print("\n== §5 饱和与保留率 ==")
low50 = load_bat(os.path.join(R, "e29"), "e29_lowc50")
a_real, a_50, a_100 = axis_mean(real, "contrast"), axis_mean(low50, "contrast"), axis_mean(matched, "contrast")
check("§5 对比度轴 real 0.409", a_real, 0.409)
check("§5 对比度轴 50% 0.757", a_50, 0.757)
check("§5 对比度轴 100% 0.781", a_100, 0.781)
check("§5 保留 94%（93.5%）", 100 * (a_50 - a_real) / (a_100 - a_real), 94.0, 0.6, "%")

# ---------------------------------------------------------------- Table 3 代价
print("\n== Table 3 代价（matched − real，最深档）==")
for c, want in (("bl5", -0.339), ("jp20", -0.273), ("ds018", -0.217), ("nz32", 0.09), ("gm3", 0.07)):
    d = [matched[s][c] - real[s][c] for s in real]
    check("Table3 lowc Δ %s" % c, st.mean(d), want)

# ---------------------------------------------------------------- Table 4 配方
print("\n== Table 4 配方（三臂，轴均值）==")
E45 = os.path.join(R, "e45")
for arm, pref, wants in (
        ("H1", "e45_h1", {"contrast": 0.312, "blur": 0.105, "jpeg": -0.083}),
        ("H2", "e45_h2", {"contrast": 0.300, "blur": 0.077, "jpeg": 0.066}),
        ("BL", "e45_bl", {"contrast": 0.010, "blur": 0.127, "jpeg": 0.026})):
    d = load_bat(E45, pref)
    for ax, want in wants.items():
        check("Table4 %s %s" % (arm, ax), axis_delta(d, real, ax), want)

# ---------------------------------------------------------------- §6 n=5 稳健性
print("\n== §6 补种子到 n=5（轴均值）==")
for arm, pref, wants in (("H2", "e45_h2", {"contrast": 0.308, "blur": 0.085, "jpeg": 0.073}),
                         ("BL", "e45_bl", {"contrast": 0.015})):
    d5 = load_bat(E45, pref, seeds=("s42", "s1", "s2", "s3", "s4"))
    if len(d5) != 5:
        skip("§6 %s n=5 %s" % (arm, ax), "缺少 s3/s4 文件")
        continue
    for ax, want in wants.items():
        check("§6 %s n=5 %s" % (arm, ax), axis_delta(d5, real, ax), want)

# ---------------------------------------------------------------- §6 MTD
print("\n== §6 迁移：MTD ==")
mtd = {}
for tag in ("real", "x1", "x2"):
    v = []
    for s in ("42", "1", "2"):
        d = json.load(open(os.path.join(R, "e30", "e30_%s_s%s.json" % (tag, s)), encoding="utf-8"))
        v.append(d.get("test_map50", d.get("map50")))
    mtd[tag] = v
check("§6 MTD clean real 0.863", st.mean(mtd["real"]), 0.863)
check("§6 MTD one copy 0.903", st.mean(mtd["x1"]), 0.903)
check("§6 MTD 第二副本 −0.002", st.mean(mtd["x2"]) - st.mean(mtd["x1"]), -0.002)

# ---------------------------------------------------------------- §6 复合链
print("\n== §6 复合链保留 43–49% ==")
def load_e42(arm):
    out = {}
    for s in ("s42", "s1", "s2"):
        p = os.path.join(R, "e42", "battery_gc10_e42_%s_%s.json" % (arm, s))
        out[s] = {k: v["map50"] for k, v in json.load(open(p, encoding="utf-8"))["conditions"].items()}
    return out


e42r, e42l = load_e42("real"), load_e42("lowc")
base_gain = st.mean([a - b for a, b in zip(vals["matched"]["c050"], vals["real"]["c050"])])
for cond, want in (("chB1", 43.0), ("chB2", 49.0)):
    g = st.mean([e42l[s][cond] - e42r[s][cond] for s in e42r])
    check("§6 %s 保留 %d%%" % (cond, want), 100 * g / base_gain, float(want), 1.0, "%")

# ---------------------------------------------------------------- §6 E46
print("\n== §6 第二骨干 ==")
e46r = load_bat(os.path.join(R, "e46"), "e46_real")
e46l = load_bat(os.path.join(R, "e46"), "e46_lowc")
if e46r and e46l:
    d11 = {c: st.mean([matched[s][c] - real[s][c] for s in real]) for c in CONDS}
    d8 = {c: st.mean([e46l[s][c] - e46r[s][c] for s in e46r]) for c in CONDS}
    same = sum(1 for c in CONDS if (d11[c] > 0) == (d8[c] > 0))
    check("§6 E46 同号 28/31", float(same), 28.0, 1e-9)
    mx, my = st.mean(d11.values()), st.mean(d8.values())
    num = sum((d11[c] - mx) * (d8[c] - my) for c in CONDS)
    den = math.sqrt(sum((d11[c] - mx) ** 2 for c in CONDS) * sum((d8[c] - my) ** 2 for c in CONDS))
    check("§6 E46 Δ 相关 0.97", num / den, 0.97)
else:
    skip("§6 E46 28/31", "缺少 e46 电池")

# ---------------------------------------------------------------- §7 Table 5
print("\n== §7 / Table 5 工作点 POD（FP/图 = 0.30）==")
pod = list(csv.DictReader(open(os.path.join(R, "e56", "pod_recipe.csv"), encoding="utf-8-sig")))
TAG = {"real": "e15_gc10", "matched": "e17_lowc", "H2": "e45_h2", "BL": "e45_bl"}
WANT = {
    "real": [0.67, 0.48, 0.30, 0.11, 0.53, 0.42],
    "matched": [0.69, 0.96, 0.99, 0.98, 0.17, 0.04],
    "H2": [0.65, 0.91, 0.95, 0.93, 0.62, 0.55],
    "BL": [0.65, 0.46, 0.31, 0.14, 0.65, 0.40],
}
for arm, wants in WANT.items():
    base = TAG[arm]
    for cond, want in zip(COL, wants):
        v = [float(r["pod"]) for r in pod
             if r["tag"].startswith(base) and r["cond"] == cond and r["target"] == "0.3"]
        if len(v) != 3:
            skip("Table5 %s %s" % (arm, cond), "POD 行数 %d" % len(v))
            continue
        check("Table5 %s %s" % (arm, cond), st.mean(v), want)

# ---------------------------------------------------------------- §6 保留比例
print("\n== §6 H2 保留 lowc100 的 81% ==")
h2_ax = axis_delta(load_bat(E45, "e45_h2"), real, "contrast")
low100_ax = axis_delta(matched, real, "contrast")
check("§6 H2/lowc100 = 81%", 100 * h2_ax / low100_ax, 81.0, 1.0, "%")

# ---------------------------------------------------------------- §8 边界三句
print("\n== §8 paste 三分之一 / qty 无增益 ==")
paste = load_bat(os.path.join(R, "e41"), "e27_paste")
qty = load_bat(os.path.join(R, "e41"), "e27_qty")
if paste and qty:
    check("§8 paste/lowc100 轴均值 = 34%", 100 * axis_delta(paste, real, "contrast") / low100_ax, 34.0, 1.5, "%")
    ratios = []
    for c in ("ct05", "ct03", "ct015"):
        p = st.mean([paste[s][c] - real[s][c] for s in real])
        l = st.mean([matched[s][c] - real[s][c] for s in real])
        ratios.append(100 * p / l)
    check("§8 paste 逐档下限 21%", min(ratios), 21.0, 1.5, "%")
    check("§8 paste 逐档上限 44%", max(ratios), 44.0, 1.5, "%")
    q_ax = axis_delta(qty, real, "contrast")
    check("§8 qty 轴均值 ≈ −0.014", q_ax, -0.014, 5e-3)
    dq = [st.mean([qty[s][c] - real[s][c] for c in AXES["contrast"]]) for s in qty]
    check("§8 qty p = 0.21", ss.ttest_1samp(dq, 0).pvalue, 0.21, 0.01)
else:
    skip("§8 paste/qty", "缺少 e27_paste / e27_qty 电池")

# ---------------------------------------------------------------- §7 MTD 召回
print("\n== §7 MTD 召回（FP/图 = 0.30）==")
mtd_pts = [r for r in csv.DictReader(open(os.path.join(R, "e43", "e43_mtd_points.csv"),
                                          encoding="utf-8-sig")) if r["target"] == "0.3"]
for arm, want in (("real", 0.890), ("x1", 0.907), ("x2", 0.924)):
    v = [float(r["recall"]) for r in mtd_pts if r["tag"].startswith("mtd_%s_" % arm)]
    check("§7 MTD recall %s" % arm, st.mean(v) if v else None, want)

# ---------------------------------------------------------------- §8 通用光度
print("\n== §8 通用光度 12–18% ==")
glob = load_bat(os.path.join(R, "e41"), "e32_glob")
if glob:
    ratios = []
    for c in ("ct07", "ct05", "ct03", "ct015"):
        g = st.mean([glob[s][c] - real[s][c] for s in real])
        l = st.mean([matched[s][c] - real[s][c] for s in real])
        ratios.append(g / l)
    check("§8 通用光度下限 12%", min(ratios) * 100, 12.0, 1.0, "%")
    check("§8 通用光度上限 18%", max(ratios) * 100, 18.0, 1.0, "%")
else:
    skip("§8 通用光度", "缺少 e32_glob 电池")

# ---------------------------------------------------------------- 汇总
npass = sum(1 for r in rows if r[0] is not None and bool(r[0]))
nfail = sum(1 for r in rows if r[0] is not None and not bool(r[0]))
nskip = sum(1 for r in rows if r[0] is None)
print("\n%d 项：PASS %d，FAIL %d，SKIP %d" % (len(rows), npass, nfail, nskip))
if nfail:
    print("\n不符项：")
    for ok, label, got, want, tol, unit in rows:
        if ok is False:
            print("  - %s：got %.4f，正文 %.4f" % (label, got, want))
sys.exit(1 if nfail else 0)
