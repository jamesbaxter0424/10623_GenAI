"""How fragmented are the generated 4 m maps inside the target mask? (CPU, reads Generated/*.npz)
Building cells = classes 2-9. Per window and sample: number of separate building patches (4-connected)
and single-cell patches; the same for the real map (gt).
  python fragments.py GEN_DIR [GEN_DIR ...]"""
import glob
import os
import sys

import numpy as np
from scipy import ndimage


def patches(m):
    lab, n = ndimage.label(m)
    sizes = np.bincount(lab.ravel())[1:]
    return n, int((sizes == 1).sum()), int(m.sum())


for d in sys.argv[1:]:
    files = sorted(glob.glob(os.path.join(d, "Generated", "*.npz")) or glob.glob(os.path.join(d, "*.npz")))
    g, r = [], []
    for f in files:
        with np.load(f) as z:
            mask = z["mask"].astype(bool)
            r.append(patches((z["gt"] >= 2) & mask))
            g += [patches((s >= 2) & mask) for s in z["gen"]]
    g, r = np.array(g), np.array(r)
    print("%-40s windows %4d | patches per window gen %.1f real %.1f | single cells gen %.2f real %.2f | building cells gen %.0f real %.0f" % (
        os.path.basename(os.path.normpath(d)), len(files), g[:, 0].mean(), r[:, 0].mean(), g[:, 1].mean(), r[:, 1].mean(),
        g[:, 2].mean(), r[:, 2].mean()))
