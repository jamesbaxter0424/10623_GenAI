"""Option 2 (Nov 26): give the raster model the six numbers that stage 1 already gets for every block
(change 1 of stage 1): coverage, log(1+FAR), log(1+median floors)/2, residential share, log10(area m2)/5,
unreliable flag. They are part of the user's description of the block, so no extra information is used.

Same formula as numeric_features() in stage1/control-3d-scene/datasets/nyc_dataset.py (copied, because that
package needs torch_geometric). Stage-2 rows are rows of blocks.parquet (checked for val200, test1000, pilot2000).
"""
import functools
import os

import numpy as np
import pandas as pd

from common import config as C

N_NUM = 6
COLUMNS = ["coverage", "far_fp", "median_floors", "res_share", "area_m2", "valid"]


@functools.lru_cache(maxsize=2)
def table(city=None):
    """[n_blocks, 6] float32 for every row of blocks.parquet."""
    b = pd.read_parquet(os.path.join(city or C.CITY, "blocks.parquet"), columns=COLUMNS)
    valid = b["valid"].to_numpy().astype(bool)
    f = np.stack([
        b["coverage"].to_numpy(),
        np.log1p(b["far_fp"].to_numpy()),
        np.log1p(b["median_floors"].to_numpy()) / 2,
        b["res_share"].to_numpy(),
        np.log10(np.maximum(b["area_m2"].to_numpy(), 1.0)) / 5,
        np.zeros(len(b)),
    ], 1).astype(np.float32)
    f = np.nan_to_num(f)
    f[~valid] = 0.0
    f[~valid, -1] = 1.0
    return f


def numbers(row, city=None):
    return table(city)[row]
