"""Record the set-diffusion denoising trajectory for val200 blocks (CPU). Saves x_t and x0-pred per step."""
import sys, pickle, numpy as np, torch
sys.path.insert(0, ".")
from common import config as C
from common.records import load
from common.dataset import canonical
from common.diffusion import Diffusion
from common.train_utils import load_best
from set_diffusion.model import build
from set_diffusion.tokens import DIM, decode, to_polygons

torch.set_num_threads(4)
ckpt, out, rows = sys.argv[1], sys.argv[2], [int(r) for r in sys.argv[3:]]
model, cfg = load_best(ckpt, build, torch.device("cpu"))
recs = {r["row"]: r for r in load("val200", C.DATA)}
if not rows:   # candidates: 20-50 real buildings
    rows = [r for r, x in recs.items() if 20 <= len(x["polys"]) <= 50][:12]
D = Diffusion()
res = {}
with torch.no_grad():
    for row in rows:
        r = recs[row]
        cond, fr = canonical(r["cls4"], r["inside"])
        b = {"cond": torch.from_numpy(cond)[None], "scal": torch.from_numpy(fr.scalars())[None],
             "half": torch.tensor([fr.half], dtype=torch.float32)}
        enc = model.encode_map(b)
        g = torch.Generator().manual_seed(0)
        steps = cfg["sample_steps"]
        x = torch.randn((1, cfg["tokens"], DIM), generator=g)
        ts = torch.linspace(1, 0, steps + 1)
        xs, x0s = [x[0].numpy().copy()], []
        for i in range(steps):
            t = torch.full((1,), float(ts[i]))
            v = model(x, t, enc).float()
            a, s = (D._ex(q, x) for q in D.alpha_sigma(t))
            x0 = (a * x - s * v).clamp(-16, 16)
            x0s.append(x0[0].numpy().copy())
            if i == steps - 1:
                x = x0
            else:
                eps = (x - a * x0) / s.clamp(min=1e-4)
                a2, s2 = (D._ex(q, x) for q in D.alpha_sigma(torch.full((1,), float(ts[i + 1]))))
                x = a2 * x0 + s2 * eps
            xs.append(x[0].numpy().copy())
        final = to_polygons(decode(xs[-1], cfg["exist_thresh"]), fr, cfg["trim"])
        res[row] = dict(xs=np.stack(xs), x0s=np.stack(x0s), ts=ts.numpy(), final=final, n_real=len(r["polys"]))
        print(row, r["block_id"], "real", len(r["polys"]), "pred", len(final[0]), flush=True)
pickle.dump(res, open(out, "wb"))
