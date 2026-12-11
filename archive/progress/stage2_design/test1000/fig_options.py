"""Every stage-1 and stage-2 option we have, on test blocks (CPU, reads saved maps and predictions).
  fig5_stage1_gallery.png      real map / (3) / (3) + guidance for 8 blocks (target block outlined)
  options/block_<row>.png      rows = input map, columns = real buildings and each stage-2 method
  python archive/progress/stage2_design/test1000/fig_options.py"""
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "stage2"))
os.chdir(os.path.join(ROOT, "stage2"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, LogNorm
from matplotlib.patches import Patch
from common import config as C
from common.records import load, polys, read_pred, stage1_maps
from common.visualize import CLASS_COLORS

plt.rcParams["font.family"] = ["Microsoft JhengHei"]
plt.rcParams["axes.unicode_minus"] = False
BG, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9"
OUT = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(OUT, "options"), exist_ok=True)

recs = {r["row"]: r for r in load("test1000")}
MAPS = {"real": None, "c3": stage1_maps("out/stage1/nyc_c3.pkl"), "c3g": stage1_maps("out/stage1/nyc_c3g3p0.pkl")}
MAP_NAME = {"real": "真實底圖", "c3": "(3) 無 guidance", "c3g": "(3)＋guidance w=3"}
PRED = {  # (stage-2 method, input map) -> file
    ("rule", "real"): "out/rule/test1000_oracle.jsonl", ("rule", "c3"): "out/rule/test1000_nyc_c3.jsonl",
    ("rule", "c3g"): "out/rule/test1000_nyc_c3g3p0.jsonl",
    ("rd", "real"): "out/rd_full/test1000/test1000_oracle.jsonl", ("rd", "c3"): "out/rd_full/test1000/test1000_nyc_c3.jsonl",
    ("rd", "c3g"): "out/rd_full/test1000/test1000_nyc_c3g3p0.jsonl",
    ("num", "real"): "out/rd_num/test1000_oracle.jsonl", ("num", "c3g"): "out/rd_num/test1000_nyc_c3g3p0.jsonl",
    ("num", "c3"): "out/rd_num/test1000_nyc_c3.jsonl",
    ("wall", "real"): "out/rd_wall1p0/test1000_oracle.jsonl", ("wall", "c3g"): "out/rd_wall1p0/test1000_nyc_c3g3p0.jsonl"}
P = {k: read_pred(v) for k, v in PRED.items()}
METHODS = [("rule", "規則切分"), ("rd", "乙（原本）"), ("num", "乙＋②"), ("wall", "選項一：乙＋②，牆 2 倍")]

cmap = LinearSegmentedColormap.from_list("h", ["#86b6ef", "#2a78d6", "#0d366b"])
norm = LogNorm(3, 60, clip=True)
CM = ListedColormap(CLASS_COLORS)
LEGEND = ["街道", "空地", "住 1-2", "住 3-5", "住 6-12", "住 13+", "非住 1-2", "非住 3-5", "非住 6-12", "非住 13+"]


def map_of(key, r):
    return r["cls4"] if key == "real" else MAPS[key][r["row"]][0]


def setup(x, r, title=None):
    h, w = r["cls4"].shape
    x.set_xlim(0, w * C.CELL); x.set_ylim(h * C.CELL, 0); x.set_aspect("equal")
    x.set_xticks([]); x.set_yticks([]); x.set_facecolor(BG)
    for s in x.spines.values():
        s.set_color(GRID)
    if title:
        x.set_title(title, loc="left", fontsize=10)


def draw_map(x, m, r):
    h, w = m.shape
    ext = (0, w * C.CELL, h * C.CELL, 0)
    x.imshow(m, cmap=CM, vmin=-0.5, vmax=9.5, extent=ext, interpolation="nearest")
    x.contour((np.arange(w) + 0.5) * C.CELL, (np.arange(h) + 0.5) * C.CELL, r["inside"].astype(float),
              levels=[0.5], colors=[INK], linewidths=1.2)


def draw_b(x, g, hs):
    for p, z in zip(g, hs):
        x.fill(*np.asarray(p.exterior.coords).T, fc=cmap(norm(z)), ec=BG, lw=0.6)
    med = np.median(hs) if len(hs) else 0
    x.text(0.02, 0.02, f"{len(g)} 棟 · 中位高 {med:.0f} m", transform=x.transAxes, fontsize=9, color=MUTED)


def legend(fig):
    fig.legend([Patch(fc=c, ec=GRID) for c in CLASS_COLORS], LEGEND, loc="lower center", ncol=10, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, -0.005))


# 1. stage-1 gallery
gallery = [13258, 513, 2388, 18184, 5246, 31323, 30760, 513]
seen, rows = set(), []
for g in gallery:
    if g not in seen:
        rows.append(g); seen.add(g)
tall = sorted([r for r in recs.values() if 10 <= len(r["polys"]) <= 60 and 15 <= np.median(r["height"]) < 40],
              key=lambda r: r["row"])
rows += [tall[len(tall) // 2]["row"]] if tall else []
fig, ax = plt.subplots(len(rows), 3, figsize=(10.5, 3.3 * len(rows)), squeeze=False, facecolor=BG)
for i, row in enumerate(rows):
    r = recs[row]
    for j, k in enumerate(["real", "c3", "c3g"]):
        draw_map(ax[i, j], map_of(k, r), r)
        setup(ax[i, j], r, MAP_NAME[k] if i == 0 else None)
    ax[i, 0].set_ylabel(f"{r['boro']} {r['block_id']}\n真實 {len(r['polys'])} 棟 · 中位高 {np.median(r['height']):.0f} m",
                        fontsize=9, color=MUTED)
fig.suptitle("第一階段輸出：黑線內是要生成的街廓，外面是真實的周邊", x=0.02, ha="left", fontsize=13)
fig.tight_layout(rect=(0, 0.02, 1, 0.985))
legend(fig)
f = os.path.join(OUT, "fig5_stage1_gallery.png")
fig.savefig(f, dpi=80, facecolor=BG)
print(f)

# 2. option matrix per block
for row in [13258, 513, 18184, 2388, 31323]:
    r = recs[row]
    fig, ax = plt.subplots(3, 2 + len(METHODS), figsize=(3.1 * (2 + len(METHODS)), 3.3 * 3), squeeze=False,
                           facecolor=BG)
    for i, k in enumerate(["real", "c3", "c3g"]):
        draw_map(ax[i, 0], map_of(k, r), r)
        setup(ax[i, 0], r, "輸入底圖" if i == 0 else None)
        ax[i, 0].set_ylabel(MAP_NAME[k], fontsize=11, color=INK)
        draw_b(ax[i, 1], polys(r), r["height"])
        setup(ax[i, 1], r, "真實建物（答案）" if i == 0 else None)
        for j, (m, name) in enumerate(METHODS, 2):
            x = ax[i, j]
            setup(x, r, name if i == 0 else None)
            if (m, k) in P and r["row"] in P[(m, k)]:
                draw_b(x, *P[(m, k)][r["row"]].get(0, ([], [])))
            else:
                x.text(0.5, 0.5, "沒跑這個組合", transform=x.transAxes, ha="center", va="center", fontsize=10, color=MUTED)
    fig.suptitle(f"{r['boro']} {r['block_id']}：列＝第一階段給的底圖，欄＝第二階段的方法", x=0.02, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0, 0.97, 0.96))
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=ax, shrink=0.5, pad=0.01, ticks=[3, 6, 12, 25, 60])
    cb.ax.set_yticklabels(["3", "6", "12", "25", "60+"]); cb.ax.minorticks_off(); cb.outline.set_visible(False)
    cb.set_label("建物高度（公尺）", fontsize=9)
    f = os.path.join(OUT, "options", f"block_{row}.png")
    fig.savefig(f, dpi=80, facecolor=BG)
    print(f)
