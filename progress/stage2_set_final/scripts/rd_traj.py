"""Raster diffusion on val200 blocks (CPU): x0 prediction per DDIM step and the final buildings."""
import sys, pickle, time, numpy as np, torch
sys.path.insert(0, ".")
from common import config as C
from common.records import load
from common.dataset import RasterFrame
from common.diffusion import Diffusion
from common.train_utils import load_best
from raster_diffusion.model import build
from raster_diffusion.sampling import to_buildings
from raster_diffusion.targets import pad_cond

torch.set_num_threads(6)
ckpt, out, core = sys.argv[1], sys.argv[2], float(sys.argv[3])
rows = [int(r) for r in sys.argv[4:]]
model, cfg = load_best(ckpt, build, torch.device("cpu"))
cfg["core"] = core
recs = {r["row"]: r for r in load("val200", C.DATA)}
D = Diffusion()
res = {}
with torch.no_grad():
    for row in rows:
        t0 = time.time()
        r = recs[row]
        f = RasterFrame(r["inside"])
        cond = f.cond(r["cls4"], r["inside"])
        h, w = cond.shape[1:]
        c = torch.from_numpy(pad_cond(cond))[None]
        g = torch.Generator().manual_seed(0)
        steps = cfg["gen_steps"]
        x = torch.randn((1, 3, *c.shape[-2:]), generator=g)
        ts = torch.linspace(1, 0, steps + 1)
        x0s, xs = [], [x[0, :, :h, :w].numpy().astype(np.float16)]
        for i in range(steps):
            t = torch.full((1,), float(ts[i]))
            v = model(x, t, c).float()
            a, s = (D._ex(q, x) for q in D.alpha_sigma(t))
            x0 = (a * x - s * v).clamp(-1, 1)
            x0s.append(x0[0, :, :h, :w].numpy().astype(np.float16))
            if i == steps - 1:
                x = x0
            else:
                eps = (x - a * x0) / s.clamp(min=1e-4)
                a2, s2 = (D._ex(q, x) for q in D.alpha_sigma(torch.full((1,), float(ts[i + 1]))))
                x = a2 * x0 + s2 * eps
            xs.append(x[0, :, :h, :w].numpy().astype(np.float16))
        final = to_buildings(x[0, :, :h, :w].numpy(), cond, f, cfg)
        res[row] = dict(x0s=np.stack(x0s), xs=np.stack(xs), final=final, theta=f.__dict__.copy())
        print(row, "real", len(r["polys"]), "pred", len(final[0]), f"{time.time()-t0:.0f}s", flush=True)
        pickle.dump(res, open(out, "wb"))
