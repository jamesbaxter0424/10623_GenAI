"""Figures of the test1000 results: 2D comparison per block and a 3D massing view. CPU only, reads the saved predictions."""
import os, sys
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
from common import config as C
from common.records import load, polys, read_pred, stage1_maps
from common.visualize import CLASS_COLORS

plt.rcParams["font.family"] = ["Microsoft JhengHei"]
plt.rcParams["axes.unicode_minus"] = False
BG, INK, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9"
OUT = os.path.join(ROOT, "archive", "progress", "stage2_design", "test1000")
os.makedirs(OUT, exist_ok=True)

recs = load("test1000")
c3 = stage1_maps("out/stage1/nyc_c3.pkl")
P = {k: read_pred(v) for k, v in {
    "rd_o": "out/rd_full/test1000/test1000_oracle.jsonl",
    "rd_c": "out/rd_full/test1000/test1000_nyc_c3.jsonl",
    "rule_o": "out/rule/test1000_oracle.jsonl",
    "rule_c": "out/rule/test1000_nyc_c3.jsonl"}.items()}

ok = [r for r in recs if 15 <= len(r["polys"]) <= 50 and all(r["row"] in p for p in P.values()) and r["row"] in c3]
rng = np.random.default_rng(7)
by_boro = {}
for i in rng.permutation(len(ok)):
    by_boro.setdefault(ok[i]["boro"], []).append(ok[i])
pick = [v[0] for v in by_boro.values()][:5]
pick += [r for r in (v[1] for v in by_boro.values() if len(v) > 1) if r not in pick][:6 - len(pick)]

cmap = LinearSegmentedColormap.from_list("h", ["#86b6ef", "#2a78d6", "#0d366b"])
norm = LogNorm(3, 60, clip=True)
CM = ListedColormap(CLASS_COLORS)


def pred(key, r):
    return P[key].get(r["row"], {}).get(0, ([], []))


def draw_map(x, m, r):
    h, w = m.shape
    x.imshow(m, cmap=CM, vmin=-0.5, vmax=9.5, extent=(0, w * C.CELL, h * C.CELL, 0), interpolation="nearest")


def draw_b(x, g, hs):
    for p, z in zip(g, hs):
        x.fill(*np.asarray(p.exterior.coords).T, fc=cmap(norm(z)), ec=BG, lw=0.6)
    x.text(0.02, 0.02, f"{len(g)} 棟", transform=x.transAxes, fontsize=9, color=MUTED)


cols = ["① 真實 4 m 底圖", "真實建物（答案）", "乙：輸入真實底圖", "規則：輸入真實底圖",
        "② 第一階段 (3) 生成的底圖", "乙：輸入第一階段底圖", "規則：輸入第一階段底圖"]
fig, ax = plt.subplots(len(pick), len(cols), figsize=(3.0 * len(cols), 3.0 * len(pick)), squeeze=False,
                       facecolor=BG, constrained_layout=True)
for i, r in enumerate(pick):
    h, w = r["cls4"].shape
    draw_map(ax[i, 0], r["cls4"], r)
    draw_b(ax[i, 1], polys(r), r["height"])
    draw_b(ax[i, 2], *pred("rd_o", r))
    draw_b(ax[i, 3], *pred("rule_o", r))
    draw_map(ax[i, 4], c3[r["row"]][0], r)
    draw_b(ax[i, 5], *pred("rd_c", r))
    draw_b(ax[i, 6], *pred("rule_c", r))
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
f1 = os.path.join(OUT, "fig1_blocks_2d.png")
fig.savefig(f1, dpi=90, facecolor=BG)
print(f1, [r["row"] for r in pick])

# 3D massing for two of the blocks
def massing(x, g, hs, title):
    for p, z in zip(g, hs):
        xy = np.asarray(p.exterior.coords)[:-1]
        col = cmap(norm(z))
        top = [[(a, b, z) for a, b in xy]]
        sides = [[(xy[k][0], xy[k][1], 0), (xy[(k + 1) % len(xy)][0], xy[(k + 1) % len(xy)][1], 0),
                  (xy[(k + 1) % len(xy)][0], xy[(k + 1) % len(xy)][1], z), (xy[k][0], xy[k][1], z)] for k in range(len(xy))]
        x.add_collection3d(Poly3DCollection(sides, fc=col, ec=(1, 1, 1, .35), lw=.3, alpha=.95))
        x.add_collection3d(Poly3DCollection(top, fc=col, ec=(1, 1, 1, .6), lw=.4))
    x.set_title(f"{title}（{len(g)} 棟）", fontsize=11, loc="left")


three = pick[:3]
tcols = [("真實建物", lambda r: (polys(r), r["height"])), ("乙：輸入真實底圖", lambda r: pred("rd_o", r)),
         ("乙：輸入第一階段底圖", lambda r: pred("rd_c", r)), ("規則：輸入第一階段底圖", lambda r: pred("rule_c", r))]
fig = plt.figure(figsize=(4.6 * len(tcols), 3.6 * len(three)), facecolor=BG)
for i, r in enumerate(three):
    h, w = r["cls4"].shape
    from shapely.ops import unary_union
    allg = unary_union([q for _, f in tcols for q in f(r)[0]])
    b0 = allg.bounds; m = 6
    bb = (b0[0] - m, b0[1] - m, b0[2] + m, b0[3] + m)
    zmax = max([max(r["height"], default=10)] + [max(f(r)[1], default=0) for _, f in tcols[1:]]) * 1.1
    for j, (t, f) in enumerate(tcols):
        x = fig.add_subplot(len(three), len(tcols), i * len(tcols) + j + 1, projection="3d")
        x.set_facecolor(BG)
        massing(x, *f(r), t)
        x0, y0, x1, y1 = bb
        x.set_xlim(x0, x1); x.set_ylim(y1, y0); x.set_zlim(0, zmax)
        x.set_box_aspect((x1 - x0, y1 - y0, zmax * 1.3))
        x.view_init(elev=35, azim=-60)
        x.set_axis_off()
        gx = [x0, x1, x1, x0]; gy = [y0, y0, y1, y1]
        x.plot(gx + gx[:1], gy + gy[:1], [0] * 5, color=GRID, lw=.8, zorder=0)
        if j == 0:
            x.text2D(0, 1.08, f"{r['boro']}  {r['block_id']}", transform=x.transAxes, fontsize=9, color=MUTED)
fig.subplots_adjust(left=0.01, right=0.99, top=0.95, bottom=0.02, wspace=0.02, hspace=0.12)
f2 = os.path.join(OUT, "fig2_blocks_3d.png")
fig.savefig(f2, dpi=90, facecolor=BG)
print(f2)
