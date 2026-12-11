"""Stage 1 (3) without and with guidance, each followed by raster + numbers, against the original pipeline (CPU).
  python archive/progress/stage2_design/test1000/fig_noguidance_pipeline.py"""
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
S2 = os.path.join(ROOT, "stage2")
sys.path.insert(0, S2)
os.chdir(S2)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, LogNorm
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from shapely.ops import unary_union
from common import config as C
from common.records import load, polys, read_pred, stage1_maps
from common.visualize import CLASS_COLORS

plt.rcParams["font.family"] = ["Microsoft JhengHei"]
plt.rcParams["axes.unicode_minus"] = False
BG, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9"
OUT = os.path.dirname(os.path.abspath(__file__))

recs = {r["row"]: r for r in load("test1000")}
M = {"old": stage1_maps("out/stage1/nyc_c3.pkl"), "new": stage1_maps("out/stage1/nyc_c3g3p0.pkl")}
P = {"old": read_pred("out/rd_full/test1000/test1000_nyc_c3.jsonl"),
     "num": read_pred("out/rd_num/test1000_nyc_c3.jsonl"),
     "new": read_pred("out/rd_num/test1000_nyc_c3g3p0.jsonl")}

rows = [30760, 13258, 18184, 5246, 513, 31323]               # the blocks of fig1_blocks_2d.png
tall = [r for r in recs.values() if 10 <= len(r["polys"]) <= 40 and np.median(r["height"]) >= 25
        and r["row"] in P["new"] and r["row"] in P["old"]]
if tall:
    rows.append(sorted(tall, key=lambda r: -np.median(r["height"]))[len(tall) // 3]["row"])
pick = [recs[x] for x in rows]

cmap = LinearSegmentedColormap.from_list("h", ["#86b6ef", "#2a78d6", "#0d366b"])
norm = LogNorm(3, 60, clip=True)
CM = ListedColormap(CLASS_COLORS)


def pred(k, r):
    return P[k].get(r["row"], {}).get(0, ([], []))


def real(r):
    return polys(r), r["height"]


def draw_map(x, m):
    h, w = m.shape
    x.imshow(m, cmap=CM, vmin=-0.5, vmax=9.5, extent=(0, w * C.CELL, h * C.CELL, 0), interpolation="nearest")


def draw_b(x, g, hs):
    for p, z in zip(g, hs):
        x.fill(*np.asarray(p.exterior.coords).T, fc=cmap(norm(z)), ec=BG, lw=0.6)
    med = np.median(hs) if len(hs) else 0
    x.text(0.02, 0.02, f"{len(g)} 棟 · 中位高 {med:.0f} m", transform=x.transAxes, fontsize=9, color=MUTED)


cols = ["真實 4 m 底圖", "真實建物（答案）", "(3) 無 guidance 底圖", "→ 乙（原本）", "→ 乙＋②",
        "(3)＋guidance 底圖", "→ 乙＋②"]
fig, ax = plt.subplots(len(pick), len(cols), figsize=(3.0 * len(cols), 3.0 * len(pick)), squeeze=False,
                       facecolor=BG, constrained_layout=True)
for i, r in enumerate(pick):
    h, w = r["cls4"].shape
    draw_map(ax[i, 0], r["cls4"])
    draw_b(ax[i, 1], *real(r))
    draw_map(ax[i, 2], M["old"][r["row"]][0])
    draw_b(ax[i, 3], *pred("old", r))
    draw_b(ax[i, 4], *pred("num", r))
    draw_map(ax[i, 5], M["new"][r["row"]][0])
    draw_b(ax[i, 6], *pred("new", r))
    for j, x in enumerate(ax[i]):
        x.set_xlim(0, w * C.CELL); x.set_ylim(h * C.CELL, 0); x.set_aspect("equal")
        x.set_xticks([]); x.set_yticks([]); x.set_facecolor(BG)
        for s in x.spines.values():
            s.set_color(GRID)
        if i == 0:
            x.set_title(cols[j], loc="left", fontsize=11)
    ax[i, 0].set_ylabel(f"{r['boro']}  {r['block_id']}", fontsize=9, color=MUTED)
sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
cb = fig.colorbar(sm, ax=ax, shrink=0.3, pad=0.01, ticks=[3, 6, 12, 25, 60])
cb.ax.set_yticklabels(["3", "6", "12", "25", "60+"]); cb.ax.minorticks_off(); cb.outline.set_visible(False)
cb.set_label("建物高度（公尺）", fontsize=9)
f1 = os.path.join(OUT, "fig6_noguidance_pipeline_2d.png")
fig.savefig(f1, dpi=85, facecolor=BG)
print(f1, rows)


def massing(x, g, hs, title):
    for p, z in zip(g, hs):
        xy = np.asarray(p.exterior.coords)[:-1]
        col = cmap(norm(z))
        n = len(xy)
        sides = [[(xy[k][0], xy[k][1], 0), (xy[(k + 1) % n][0], xy[(k + 1) % n][1], 0),
                  (xy[(k + 1) % n][0], xy[(k + 1) % n][1], z), (xy[k][0], xy[k][1], z)] for k in range(n)]
        x.add_collection3d(Poly3DCollection(sides, fc=col, ec=(1, 1, 1, .35), lw=.3, alpha=.95))
        x.add_collection3d(Poly3DCollection([[(a, b, z) for a, b in xy]], fc=col, ec=(1, 1, 1, .6), lw=.4))
    x.set_title(f"{title}（{len(g)} 棟）", fontsize=11, loc="left")


three = [pick[1], recs[513], pick[-1]]
tcols = [("真實建物", real), ("無 guidance → 乙", lambda r: pred("old", r)), ("無 guidance → 乙＋②", lambda r: pred("num", r)),
         ("guidance → 乙＋②", lambda r: pred("new", r))]
fig = plt.figure(figsize=(4.6 * len(tcols), 3.6 * len(three)), facecolor=BG)
for i, r in enumerate(three):
    allg = unary_union([q for _, f in tcols for q in f(r)[0]])
    b0 = allg.bounds
    x0, y0, x1, y1 = b0[0] - 6, b0[1] - 6, b0[2] + 6, b0[3] + 6
    zmax = max(max(f(r)[1], default=0) for _, f in tcols) * 1.1
    for j, (t, f) in enumerate(tcols):
        x = fig.add_subplot(len(three), len(tcols), i * len(tcols) + j + 1, projection="3d")
        x.set_facecolor(BG)
        massing(x, *f(r), t)
        x.set_xlim(x0, x1); x.set_ylim(y1, y0); x.set_zlim(0, zmax)
        x.set_box_aspect((x1 - x0, y1 - y0, zmax * 1.3))
        x.view_init(elev=35, azim=-60)
        x.set_axis_off()
        gx, gy = [x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0]
        x.plot(gx, gy, [0] * 5, color=GRID, lw=.8)
        if j == 0:
            x.text2D(0, 1.08, f"{r['boro']}  {r['block_id']}", transform=x.transAxes, fontsize=9, color=MUTED)
fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.02, wspace=0.02, hspace=0.12)
f2 = os.path.join(OUT, "fig7_noguidance_pipeline_3d.png")
fig.savefig(f2, dpi=85, facecolor=BG)
print(f2)
