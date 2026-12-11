"""More examples of the final pipeline, stage 1 (3) + guidance w = 3 -> raster + numbers (CPU, saved predictions).
  fig8_final_random_blocks.png   12 random test blocks; buildings under 60 m2 in red (answer and output)
  fig9_final_four_samples.png    the 4 samples of 3 blocks (stage-1 map and stage-2 output of each sample)
  python archive/progress/stage2_design/test1000/fig_samples.py"""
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
BG, INK, MUTED, GRID, RED = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9", "#d6392b"
SMALL = 60.0
OUT = os.path.dirname(os.path.abspath(__file__))

recs = {r["row"]: r for r in load("test1000")}
S1 = stage1_maps("out/stage1/nyc_c3g3p0.pkl")
PR = read_pred("out/rd_num/test1000_nyc_c3g3p0.jsonl")
cmap = LinearSegmentedColormap.from_list("h", ["#86b6ef", "#2a78d6", "#0d366b"])
norm = LogNorm(3, 60, clip=True)
CM = ListedColormap(CLASS_COLORS)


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
    x.imshow(m, cmap=CM, vmin=-0.5, vmax=9.5, extent=(0, w * C.CELL, h * C.CELL, 0), interpolation="nearest")
    x.contour((np.arange(w) + 0.5) * C.CELL, (np.arange(h) + 0.5) * C.CELL, r["inside"].astype(float),
              levels=[0.5], colors=[INK], linewidths=1.0)


def draw_b(x, g, hs):
    small = 0
    for p, z in zip(g, hs):
        s = p.area < SMALL
        small += s
        x.fill(*np.asarray(p.exterior.coords).T, fc=RED if s else cmap(norm(z)), ec=BG, lw=0.5)
    med = np.median(hs) if len(hs) else 0
    x.text(0.02, 0.02, f"{len(g)} 棟（小 {small}）· 中位高 {med:.0f} m", transform=x.transAxes, fontsize=8.5, color=MUTED)


def note(fig):
    fig.legend([Patch(fc=RED), Patch(fc="#2a78d6")], [f"面積 < {SMALL:.0f} m² 的建物", "其他建物（顏色深淺＝高度）"],
               loc="lower center", ncol=2, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.0))


# 1. random blocks
ok = [r for r in recs.values() if r["row"] in PR and r["row"] in S1 and 8 <= len(r["polys"]) <= 80]
pick = [ok[i] for i in np.random.default_rng(11).choice(len(ok), 12, replace=False)]
pick.sort(key=lambda r: (r["boro"], r["row"]))
pairs = [pick[i:i + 2] for i in range(0, len(pick), 2)]
cols = ["真實底圖", "真實建物", "(3)＋guidance 底圖", "乙＋② 輸出"]
fig, ax = plt.subplots(len(pairs), 8, figsize=(2.6 * 8, 2.8 * len(pairs)), squeeze=False, facecolor=BG)
for i, pr in enumerate(pairs):
    for k, r in enumerate(pr):
        a = ax[i, 4 * k:4 * k + 4]
        draw_map(a[0], r["cls4"], r)
        draw_b(a[1], polys(r), r["height"])
        draw_map(a[2], S1[r["row"]][0], r)
        draw_b(a[3], *PR[r["row"]].get(0, ([], [])))
        for j, x in enumerate(a):
            setup(x, r, cols[j] if i == 0 else None)
        a[0].set_ylabel(f"{r['boro']} {r['block_id']}", fontsize=9, color=MUTED)
fig.suptitle("最終流程在 12 個隨機測試街廓上（每個街廓的第 1 個樣本）", x=0.01, ha="left", fontsize=13)
fig.tight_layout(rect=(0, 0.025, 1, 0.975))
note(fig)
f = os.path.join(OUT, "fig8_final_random_blocks.png")
fig.savefig(f, dpi=72, facecolor=BG)
print(f, [r["row"] for r in pick])

# 2. four samples of three blocks
three = [13258, 513, 18184]
fig, ax = plt.subplots(2 * len(three), 5, figsize=(2.9 * 5, 2.9 * 2 * len(three)), squeeze=False, facecolor=BG)
for i, row in enumerate(three):
    r = recs[row]
    top, bot = ax[2 * i], ax[2 * i + 1]
    draw_map(top[0], r["cls4"], r)
    setup(top[0], r, "真實底圖")
    draw_b(bot[0], polys(r), r["height"])
    setup(bot[0], r, "真實建物")
    top[0].set_ylabel(f"{r['boro']} {r['block_id']}", fontsize=10, color=INK)
    for s in range(4):
        draw_map(top[s + 1], S1[row][s % len(S1[row])], r)
        setup(top[s + 1], r, f"樣本 {s + 1}：第一階段底圖")
        draw_b(bot[s + 1], *PR[row].get(s, ([], [])))
        setup(bot[s + 1], r, f"樣本 {s + 1}：乙＋② 輸出")
fig.suptitle("同一個街廓生成 4 次：第一階段每次畫得不同，第二階段跟著變", x=0.01, ha="left", fontsize=13)
fig.tight_layout(rect=(0, 0.02, 1, 0.975))
note(fig)
f = os.path.join(OUT, "fig9_final_four_samples.png")
fig.savefig(f, dpi=72, facecolor=BG)
print(f)
