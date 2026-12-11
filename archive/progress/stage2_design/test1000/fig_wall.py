"""Option 1 (wall weight 5x -> 2x) against raster + numbers on test blocks (CPU). Buildings under 60 m2 in red.
  real map: fig10_wall_real_map.png, fig11_wall_real_map_3d.png
  stage-1 (3) + guidance maps: fig12_wall_stage1_map.png, fig13_wall_stage1_map_3d.png
  python archive/progress/stage2_design/test1000/fig_wall.py"""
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
PA = read_pred("out/rd_num/test1000_oracle.jsonl")
PB = read_pred("out/rd_wall1p0/test1000_oracle.jsonl")
GA = read_pred("out/rd_num/test1000_nyc_c3g3p0.jsonl")
GB = read_pred("out/rd_wall1p0/test1000_nyc_c3g3p0.jsonl")
S1 = stage1_maps("out/stage1/nyc_c3g3p0.pkl")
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



from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from shapely.ops import unary_union
fixed = [30760, 13258, 18184, 5246, 513, 31323, 11993, 18677]
ok = [r for r in recs.values() if r["row"] in PA and r["row"] in PB and 8 <= len(r["polys"]) <= 80 and r["row"] not in fixed]
rnd = [ok[i]["row"] for i in np.random.default_rng(5).choice(len(ok), 8, replace=False)]
pick = [recs[x] for x in fixed + rnd]
pairs = [pick[i:i + 2] for i in range(0, len(pick), 2)]
cols = ["真實底圖", "真實建物（答案）", "乙＋②（牆 5 倍）", "選項一（牆 2 倍）"]
fig, ax = plt.subplots(len(pairs), 8, figsize=(2.6 * 8, 2.8 * len(pairs)), squeeze=False, facecolor=BG)
for i, pr in enumerate(pairs):
    for k, r in enumerate(pr):
        a = ax[i, 4 * k:4 * k + 4]
        draw_map(a[0], r["cls4"], r)
        draw_b(a[1], polys(r), r["height"])
        draw_b(a[2], *PA[r["row"]].get(0, ([], [])))
        draw_b(a[3], *PB[r["row"]].get(0, ([], [])))
        for j, x in enumerate(a):
            setup(x, r, cols[j] if i == 0 else None)
        a[0].set_ylabel(f"{r['boro']} {r['block_id']}", fontsize=9, color=MUTED)
fig.suptitle("輸入真實底圖：乙＋② vs 選項一（前 8 個是之前圖裡的街廓，後 8 個隨機）", x=0.01, ha="left", fontsize=13)
fig.tight_layout(rect=(0, 0.02, 1, 0.98))
note(fig)
f = os.path.join(OUT, "fig10_wall_real_map.png")
fig.savefig(f, dpi=70, facecolor=BG)
print(f)


def massing(x, g, hs, title):
    for p, z in zip(g, hs):
        xy = np.asarray(p.exterior.coords)[:-1]
        col = cmap(norm(z)); n = len(xy)
        sides = [[(xy[k][0], xy[k][1], 0), (xy[(k + 1) % n][0], xy[(k + 1) % n][1], 0),
                  (xy[(k + 1) % n][0], xy[(k + 1) % n][1], z), (xy[k][0], xy[k][1], z)] for k in range(n)]
        x.add_collection3d(Poly3DCollection(sides, fc=col, ec=(1, 1, 1, .35), lw=.3, alpha=.95))
        x.add_collection3d(Poly3DCollection([[(a, b, z) for a, b in xy]], fc=col, ec=(1, 1, 1, .6), lw=.4))
    x.set_title(f"{title}（{len(g)} 棟）", fontsize=11, loc="left")


tcols = [("真實建物", lambda r: (polys(r), r["height"])), ("乙＋②", lambda r: PA[r["row"]].get(0, ([], []))),
         ("選項一", lambda r: PB[r["row"]].get(0, ([], [])))]
three = [recs[x] for x in (13258, 513, 11993)]
fig = plt.figure(figsize=(5.0 * 3, 3.6 * 3), facecolor=BG)
for i, r in enumerate(three):
    b0 = unary_union([q for _, f in tcols for q in f(r)[0]]).bounds
    x0, y0, x1, y1 = b0[0] - 6, b0[1] - 6, b0[2] + 6, b0[3] + 6
    zmax = max(max(f(r)[1], default=0) for _, f in tcols) * 1.1
    for j, (t, f) in enumerate(tcols):
        x = fig.add_subplot(3, 3, i * 3 + j + 1, projection="3d")
        x.set_facecolor(BG)
        massing(x, *f(r), t)
        x.set_xlim(x0, x1); x.set_ylim(y1, y0); x.set_zlim(0, zmax)
        x.set_box_aspect((x1 - x0, y1 - y0, zmax * 1.3)); x.view_init(elev=35, azim=-60); x.set_axis_off()
        x.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], [0] * 5, color=GRID, lw=.8)
        if j == 0:
            x.text2D(0, 1.08, f"{r['boro']}  {r['block_id']}", transform=x.transAxes, fontsize=9, color=MUTED)
fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.02, wspace=0.02, hspace=0.12)
f = os.path.join(OUT, "fig11_wall_real_map_3d.png")
fig.savefig(f, dpi=80, facecolor=BG)
print(f)


# stage-1 (3) + guidance maps: the whole pipeline
cols = ["真實底圖", "真實建物（答案）", "(3)＋guidance 底圖", "乙＋②", "選項一（牆 2 倍）"]
fig, ax = plt.subplots(len(pick), 5, figsize=(2.9 * 5, 2.9 * len(pick)), squeeze=False, facecolor=BG)
for i, r in enumerate(pick):
    a = ax[i]
    draw_map(a[0], r["cls4"], r)
    draw_b(a[1], polys(r), r["height"])
    draw_map(a[2], S1[r["row"]][0], r)
    draw_b(a[3], *GA[r["row"]].get(0, ([], [])))
    draw_b(a[4], *GB[r["row"]].get(0, ([], [])))
    for j, x in enumerate(a):
        setup(x, r, cols[j] if i == 0 else None)
    a[0].set_ylabel(f"{r['boro']} {r['block_id']}", fontsize=9, color=MUTED)
fig.suptitle("整條流程（第一階段 (3)＋guidance）：乙＋② vs 選項一", x=0.01, y=0.999, ha="left", fontsize=13)
fig.tight_layout(rect=(0, 0.012, 1, 0.982))
note(fig)
f = os.path.join(OUT, "fig12_wall_stage1_map.png")
fig.savefig(f, dpi=66, facecolor=BG)
print(f)

tcols = [("真實建物", lambda r: (polys(r), r["height"])), ("乙＋②", lambda r: GA[r["row"]].get(0, ([], []))),
         ("選項一", lambda r: GB[r["row"]].get(0, ([], [])))]
fig = plt.figure(figsize=(5.0 * 3, 3.6 * 3), facecolor=BG)
for i, r in enumerate(three):
    b0 = unary_union([q for _, f in tcols for q in f(r)[0]]).bounds
    x0, y0, x1, y1 = b0[0] - 6, b0[1] - 6, b0[2] + 6, b0[3] + 6
    zmax = max(max(f(r)[1], default=0) for _, f in tcols) * 1.1
    for j, (t, f) in enumerate(tcols):
        x = fig.add_subplot(3, 3, i * 3 + j + 1, projection="3d")
        x.set_facecolor(BG)
        massing(x, *f(r), t)
        x.set_xlim(x0, x1); x.set_ylim(y1, y0); x.set_zlim(0, zmax)
        x.set_box_aspect((x1 - x0, y1 - y0, zmax * 1.3)); x.view_init(elev=35, azim=-60); x.set_axis_off()
        x.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], [0] * 5, color=GRID, lw=.8)
        if j == 0:
            x.text2D(0, 1.08, f"{r['boro']}  {r['block_id']}", transform=x.transAxes, fontsize=9, color=MUTED)
fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.02, wspace=0.02, hspace=0.12)
f = os.path.join(OUT, "fig13_wall_stage1_map_3d.png")
fig.savefig(f, dpi=80, facecolor=BG)
print(f)
