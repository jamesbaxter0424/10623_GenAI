"""Validation score (val200) of set diffusion (this run) and raster diffusion (James, rd_full), by step and by training compute."""
import sys, csv
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sd_csv, rd_csv, out = sys.argv[1:4]
RULE = 0.202
TF = {"set": 0.728, "raster": 5.585}          # measured TFLOP per training step (forward + backward)
rd = [(int(r["step"]), float(r["score"])) for r in csv.DictReader(open(rd_csv))]
sd = [(int(r["step"]), float(r["score"])) for r in csv.DictReader(open(sd_csv))]
plt.rcParams.update({"font.family": "Inter", "font.size": 10, "axes.edgecolor": "#c9c6bd", "axes.labelcolor": "#3d3b36",
                     "xtick.color": "#5c5a55", "ytick.color": "#5c5a55"})
C = {"set": "#2a78d6", "raster": "#d9622b"}
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True, sharey=True)
for a, xf, xl in [(ax[0], lambda s, k: s / 1000, "training step (thousands)"),
                  (ax[1], lambda s, k: s * TF[k] / 1000, "training compute (PFLOP)")]:
    for k, d in [("raster", rd), ("set", sd)]:
        x = [xf(s, k) for s, _ in d]; y = [v for _, v in d]
        a.plot(x, y, color=C[k], lw=2, marker="o", ms=3.5, label={"set": "set (this run)", "raster": "raster (James)"}[k])
        i = min(range(len(y)), key=y.__getitem__)
        a.plot(x[i], y[i], "o", ms=9, mfc="white", mec=C[k], mew=2)
        a.annotate(f"best {y[i]:.3f}", (x[i], y[i]), xytext=(0, -16), textcoords="offset points", ha="center", fontsize=9, color="#26251f")
    a.axhline(RULE, color="#8a877c", lw=1, ls=(0, (4, 3)))
    a.text(a.get_xlim()[1] if False else 0.99, RULE, "rule baseline 0.202", transform=a.get_yaxis_transform(), ha="right", va="bottom", fontsize=9, color="#5c5a55")
    a.set_xlabel(xl); a.grid(axis="y", color="#ebe9e1", lw=0.8); a.set_axisbelow(True)
    for s in ("top", "right"): a.spines[s].set_visible(False)
    a.set_xlim(left=0)
ax[0].set_ylabel("val200 score (lower is better)")
ax[0].set_ylim(0.13, 0.40)
ax[0].text(rd[-1][0] / 1000 + 3, rd[-1][1], "raster (James)", color=C["raster"], fontsize=10, ha="left", va="center", weight="semibold")
ax[0].text(sd[-1][0] / 1000, sd[-1][1] + 0.012, "set (this run)", color=C["set"], fontsize=10, ha="right", weight="semibold")
ax[1].legend(frameon=False, loc="upper right")
ax[0].set_title("By step", loc="left", fontsize=11)
ax[1].set_title("By training compute (TFLOP/step: set 0.73, raster 5.59)", loc="left", fontsize=11)
fig.savefig(out, dpi=150, facecolor="white")
