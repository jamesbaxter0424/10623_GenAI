"""Do generated heights follow the neighbours? Uses pairs.csv of the test1000 evaluations (CPU, seconds).
E = generated mean floors - real mean floors of the target block; C = neighbour mean floors - real mean floors.
A slope of E on C above 0 means the generated height is pulled toward the neighbours.
  python context_pull.py [REF NAME ...]   (result folders; each NAME is compared with REF)"""
import os
import sys
import numpy as np, pandas as pd
R = os.path.join(os.path.dirname(__file__), "..", "..", "..", "stage1", "evaluation", "results")


def agg(n):
    p = pd.read_csv(os.path.join(R, n, "pairs.csv"))
    p["E"] = p.d_gen - p.d_real
    p["C"] = -p.d_real
    return p.groupby(["sample_id", "block"]).agg(E=("E", "mean"), C=("C", "mean"))


rng = np.random.default_rng(0)
names = sys.argv[1:] or ["nyc_c1_test1000", "nyc_baseline_test1000_gtpos", "nyc_c3_test1000"]
for n in names:
    g = agg(n).reset_index()
    print(n, "slope %.2f" % np.polyfit(g.C, g.E, 1)[0])
    for lo, hi, lab in [(-99, -3, ">=3 floors above neighbours"), (-3, -1, "1-3 above"), (-1, 1, "about equal"), (1, 99, "neighbours taller")]:
        m = (g.C >= lo) & (g.C < hi)
        print("   %-28s n=%5d  mean error %+.2f floors" % (lab, m.sum(), g.E[m].mean()))
for n in names[1:]:
    j = agg(names[0]).join(agg(n), lsuffix="1", rsuffix="3", how="inner").reset_index()
    blocks = j.block.unique()
    d, e = [], []
    for _ in range(1000):
        s = j.set_index("block").loc[rng.choice(blocks, len(blocks))]
        d.append(np.polyfit(s.C3, s.E3, 1)[0] - np.polyfit(s.C1, s.E1, 1)[0])
        t = s[s.C3 <= -3]
        e.append((t.E3 - t.E1).mean())
    tall = j[j.C3 <= -3]
    print("%s - %s: slope %+.2f [%.2f, %.2f]; blocks >=3 floors above neighbours %+.2f floors [%.2f, %.2f] (block bootstrap)" % (
        n, names[0], np.polyfit(j.C3, j.E3, 1)[0] - np.polyfit(j.C1, j.E1, 1)[0], *np.percentile(d, [2.5, 97.5]),
        (tall.E3 - tall.E1).mean(), *np.nanpercentile(e, [2.5, 97.5])))
