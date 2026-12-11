"""Option 1 (Nov 27): stage-1 maps of TRAINING blocks, so that the raster model also learns from real stage-1 errors.

  pick: choose stage-1 training windows that cover stage-2 training blocks (one window per block, random order)
      python -m raster_diffusion.stage1_train pick --windows 4000 --out out/stage1/train_windows.json
  then generate them with stage 1 (launch.py ... --infer_split train --infer_subset out/stage1/train_windows.json
      --infer_n 4000 --samples_per_input 1 --guidance 3.0)
  cut: target block of each window -> {row: uint8 [S, h, w]} like common/stage1_input.py (cells outside the
      window come from the real map)
      python -m raster_diffusion.stage1_train cut --windows out/stage1/train_windows.json \
          --pred_dir <generated>/nyc_c3g3p0_train4000 --out out/stage1/train_c3g3p0.pkl

For checkpoint selection, the same for val200: pick --subset val200 --split val, cut --subset val200.

Caveat: stage 1 was trained on these windows, so its maps here may be cleaner than on test windows; compare the
fragment counts (progress/step13_change3/fragments.py) before training on them.
"""
import argparse
import json
import os
import pickle

import numpy as np
import pandas as pd

from common import config as C
from common.records import load, names


def pick(n_windows, data=C.DATA, city=C.CITY, seed=0, subset="train", split="train"):
    train = set(names(data)[subset])
    s = pd.read_parquet(os.path.join(city, "samples.parquet"), columns=["sample_id", "targets", "split", "ctx_other_split"])
    s = s[(s["split"] == split) & (~s["ctx_other_split"])]
    hits = [[int(b) for b in t if int(b) in train] for t in s["targets"]]
    ids = s["sample_id"].to_numpy()
    block_window, chosen = {}, []
    for i in np.random.default_rng(seed).permutation(len(s)):
        new = [b for b in hits[i] if b not in block_window]
        if not new:
            continue
        for b in new:
            block_window[b] = int(ids[i])
        chosen.append(int(ids[i]))
        if len(chosen) >= n_windows:
            break
    return {"split": split, "subset": subset, "seed": seed, "n": len(chosen), "sample_ids": chosen,
            "block_window": {str(b): w for b, w in block_window.items()}}


def cut(windows, pred_dir, data=C.DATA, city=C.CITY, samples=1, subset="train"):
    d = os.path.join(pred_dir, "Generated")
    d = d if os.path.isdir(d) else pred_dir
    win = windows["block_window"]
    s = pd.read_parquet(os.path.join(city, "samples.parquet"), columns=["sample_id", "row0", "col0"]).set_index("sample_id")
    out, missing = {}, 0
    for r in load(subset, data):
        sid = win.get(str(r["row"]))
        f = os.path.join(d, f"{sid}.npz")
        if sid is None or not os.path.exists(f):
            missing += sid is not None
            continue
        with np.load(f) as z:
            gen = z["gen"][:samples]
        if gen.ndim == 4:
            gen = gen[..., 0]
        r0, c0 = int(s.loc[sid, "row0"]), int(s.loc[sid, "col0"])
        h, w = r["cls4"].shape
        m = np.repeat(r["cls4"][None], len(gen), 0)
        a0, a1 = max(r["r0"], r0), min(r["r0"] + h, r0 + 128)
        b0, b1 = max(r["c0"], c0), min(r["c0"] + w, c0 + 128)
        sub = m[:, a0 - r["r0"]:a1 - r["r0"], b0 - r["c0"]:b1 - r["c0"]]
        g = gen[:, a0 - r0:a1 - r0, b0 - c0:b1 - c0]
        ins = r["inside"][a0 - r["r0"]:a1 - r["r0"], b0 - r["c0"]:b1 - r["c0"]]
        sub[:, ins] = g[:, ins]                              # only the target block is generated
        out[r["row"]] = m.astype(np.uint8)
    return out, missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pick", "cut"])
    ap.add_argument("--windows", required=True, help="pick: number of windows; cut: the json written by pick")
    ap.add_argument("--pred_dir")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--subset", default="train", help="stage-2 block list (val200: maps for checkpoint selection)")
    ap.add_argument("--split", default="train", help="stage-1 windows of this split")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    if a.cmd == "pick":
        w = pick(int(a.windows), subset=a.subset, split=a.split)
        json.dump(w, open(a.out, "w"))
        print(f"{w['n']} windows cover {len(w['block_window'])} {a.subset} blocks -> {a.out}")
    else:
        out, missing = cut(json.load(open(a.windows)), a.pred_dir, samples=a.samples, subset=a.subset)
        with open(a.out, "wb") as f:
            pickle.dump(out, f, protocol=4)
        print(f"{len(out)} training blocks with stage-1 maps ({missing} windows missing) -> {a.out}")


if __name__ == "__main__":
    main()
