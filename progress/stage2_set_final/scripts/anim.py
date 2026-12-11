"""Denoising animation for one block: input | real (top), raster diffusion | set diffusion (bottom)."""
import sys, pickle, numpy as np, shapely
sys.path.insert(0, ".")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.colors import ListedColormap, LinearSegmentedColormap, LogNorm
from matplotlib.patches import Polygon as MPoly
from matplotlib.collections import PatchCollection
from common import config as C
from common.records import load, polys
from common.dataset import RasterFrame, canonical
from common.geometry import rect
from common.visualize import CLASS_COLORS
from set_diffusion.tokens import decode as sd_decode

V, row, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
plt.rcParams.update({"font.family": "Inter", "font.size": 11, "text.color": "#26251f"})
sd = pickle.load(open(f"{V}/traj.pkl", "rb"))[row]; rd = pickle.load(open(f"{V}/rd_traj_xt.pkl", "rb"))[row]
r = {x["row"]: x for x in load("val200", C.DATA)}[row]
rf = RasterFrame(r["inside"]); _, fr = canonical(r["cls4"], r["inside"])
W, H = rf.W, rf.H
BG, INK, MUTED = "#fbfaf7", "#26251f", "#8a877c"
hc = LinearSegmentedColormap.from_list("h", ["#9cc3f2", "#2a78d6", "#0b2f5e"]); hn = LogNorm(3, 40, clip=True)

# input map resampled to the 1 m block frame
rr, cc, ok = rf._cells(r["cls4"].shape)
inmap = np.full((H, W), -1); inmap[ok] = r["cls4"][rr[ok], cc[ok]]
inside = np.zeros((H, W), bool); inside[ok] = r["inside"][rr[ok], cc[ok]]

def to_frame(g): return [rf.poly_to(p) for p in g]
real = (to_frame(polys(r)), r["height"])
rd_final = (to_frame(rd["final"][0]), rd["final"][1])
sd_final = (to_frame(sd["final"][0]), sd["final"][1])

def sd_boxes(x):
    """all 128 tokens -> (polygon in block frame, alpha, height)."""
    b = sd_decode(x, thresh=-np.inf); e = np.asarray(x)[:, 0]
    out = []
    for (u, v, a, c, d, h), ex in zip(b, e):
        X, Y = fr.to_xy(u / fr.half, v / fr.half)
        out.append((rf.poly_to(rect(float(X), float(Y), max(a, .3), max(c, .3), d + fr.theta)), 1 / (1 + np.exp(-4 * ex)), h))
    return out

def rd_image(x0):
    m, d, h = x0.astype(np.float32)
    a = np.clip((m + 1) / 2, 0, 1)
    dist = (np.clip(d, -1, 1) + 1) / 2                       # 0 at walls, 1 at >= 4 m inside
    col = plt.get_cmap("Blues")(0.25 + 0.7 * dist)
    img = np.ones((H, W, 4)); img[..., :3] = np.array(matplotlib.colors.to_rgb(BG))
    img[..., :3] = img[..., :3] * (1 - a[..., None]) + col[..., :3] * a[..., None]
    return img

steps = len(sd["x0s"]); HOLD0, PER, HOLD1, SPLIT = 14, 2, 10, 30
frames = [("start", 0)] * HOLD0 + [("step", i) for i in range(steps) for _ in range(PER)] + [("last", steps - 1)] * HOLD1 + [("final", 0)] * SPLIT

fig, ax = plt.subplots(2, 2, figsize=(12.8, 7.2), facecolor=BG)
fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.03, wspace=0.04, hspace=0.18)
for a in ax.flat:
    a.set_xlim(0, W); a.set_ylim(H, 0); a.set_aspect("equal"); a.axis("off"); a.set_facecolor(BG)
titles = [["Input: 4 m map from stage 1", "Real buildings"], ["Raster diffusion (James): draw a 1 m image", "Set diffusion (Daehong): move 128 boxes"]]
for i in range(2):
    for j in range(2):
        ax[i, j].set_title(titles[i][j], loc="left", fontsize=12, color=INK, pad=6)
ax[0, 0].imshow(inmap, cmap=ListedColormap([BG] + CLASS_COLORS), vmin=-1.5, vmax=9.5, interpolation="nearest")
ax[0, 0].contour(inside, levels=[0.5], colors=[INK], linewidths=0.8)

def draw_polys(a, g, hs, alphas=None, lw=0.7):
    patches = [MPoly(np.asarray(p.exterior.coords), closed=True) for p in g if not p.is_empty and p.geom_type == "Polygon"]
    keep = [k for k, p in enumerate(g) if not p.is_empty and p.geom_type == "Polygon"]
    fc = [hc(hn(hs[k])) for k in keep]
    if alphas is not None:
        fc = [(*c[:3], alphas[k]) for c, k in zip(fc, keep)]
    a.add_collection(PatchCollection(patches, facecolors=fc, edgecolors=BG, linewidths=lw))

GH = ListedColormap([BG, "#ebe9e1"])
def ghost(a):
    a.imshow(inside.astype(int), cmap=GH, vmin=0, vmax=1, interpolation="nearest")

ghost(ax[0, 1]); draw_polys(ax[0, 1], *real)
ax[0, 1].text(0.99, -0.02, f"{len(real[0])} buildings", transform=ax[0, 1].transAxes, ha="right", va="top", color=MUTED)
sup = fig.text(0.02, 0.95, "", fontsize=16, color=INK, weight="semibold")
sub = fig.text(0.02, 0.915, "", fontsize=11, color=MUTED)
bar_bg = fig.add_axes([0.70, 0.925, 0.28, 0.012]); bar_bg.axis("off")

def render(k):
    kind, i = frames[k]
    for a in (ax[1, 0], ax[1, 1]):
        for c in list(a.collections) + list(a.images) + list(a.texts): c.remove()
    t = 1.0 if kind == "start" else float(sd["ts"][i + 1]) if kind in ("step", "last") else 0.0
    if kind == "final":
        ghost(ax[1, 0]); draw_polys(ax[1, 0], *rd_final)
        ghost(ax[1, 1]); draw_polys(ax[1, 1], *sd_final)
        ax[1, 0].text(0.99, -0.02, f"split along the valleys: {len(rd_final[0])} buildings", transform=ax[1, 0].transAxes, ha="right", va="top", color=MUTED)
        ax[1, 1].text(0.99, -0.02, f"boxes that exist, overlaps trimmed: {len(sd_final[0])} buildings", transform=ax[1, 1].transAxes, ha="right", va="top", color=MUTED)
        sup.set_text("Result")
        sub.set_text("Raster: watershed on the distance image.  Set: keep boxes with exist > 0.")
    else:
        img = rd_image(rd["xs"][0 if kind == "start" else i + 1])
        ax[1, 0].imshow(img, interpolation="nearest")
        ax[1, 0].contour(inside, levels=[0.5], colors=[INK], linewidths=0.6)
        xs = sd["xs"][0 if kind == "start" else i + 1]
        bx = sd_boxes(xs)
        ghost(ax[1, 1])
        draw_polys(ax[1, 1], [b[0] for b in bx], [b[2] for b in bx], [0.08 + 0.85 * b[1] for b in bx], lw=0.4)
        n = int((np.asarray(xs)[:, 0] > 0).sum())
        ax[1, 0].text(0.99, -0.02, "dark = far from a wall, light = wall", transform=ax[1, 0].transAxes, ha="right", va="top", color=MUTED)
        ax[1, 1].text(0.99, -0.02, f"{n} boxes say \"I exist\"", transform=ax[1, 1].transAxes, ha="right", va="top", color=MUTED)
        step = 0 if kind == "start" else i + 1
        sup.set_text(f"Denoising, step {step} of {steps}")
        sub.set_text("Both models start from noise and clean it up a little at every step, guided by the 4 m map.")
    bar_bg.clear(); bar_bg.axis("off"); bar_bg.set_xlim(0, 1); bar_bg.set_ylim(0, 1)
    bar_bg.barh(0.5, 1, height=1, color="#e7e5dd"); bar_bg.barh(0.5, 1 - t, height=1, color="#2a78d6")
    bar_bg.text(0, 2.2, "noise", fontsize=9, color=MUTED, transform=bar_bg.transAxes)
    bar_bg.text(1, 2.2, "clean", fontsize=9, color=MUTED, ha="right", transform=bar_bg.transAxes)
    return []

if len(sys.argv) > 4:   # stills for checking
    for k in map(int, sys.argv[4:]):
        render(k); fig.savefig(f"{out}_f{k}.png", dpi=80, facecolor=BG)
else:
    ani = animation.FuncAnimation(fig, render, frames=len(frames), blit=False)
    ani.save(out + ".mp4", writer=animation.FFMpegWriter(fps=20, bitrate=4000), dpi=150, savefig_kwargs={"facecolor": BG})
    ani.save(out + ".gif", writer=animation.PillowWriter(fps=20), dpi=70, savefig_kwargs={"facecolor": BG})
    print("frames", len(frames))
