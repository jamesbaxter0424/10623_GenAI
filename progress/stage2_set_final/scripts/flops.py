"""Training FLOPs per step for set and raster diffusion (one batch, forward+backward, CPU, fp32)."""
import sys, yaml, torch
from torch.utils.flop_counter import FlopCounterMode
from torch.utils.data import DataLoader
sys.path.insert(0, ".")
from common import config as C
from common.records import load
torch.set_num_threads(4)
torch.manual_seed(0)
recs = load("val200", C.DATA)

def measure(name, cfg, Blocks, build, loss_fn):
    cfg.update(data=C.DATA)
    ds = Blocks(recs, cfg)
    b = next(iter(DataLoader(ds, cfg["batch"], shuffle=True, num_workers=0, drop_last=True)))
    m = build(cfg); m.train()
    with FlopCounterMode(display=False) as fc:
        l = loss_fn(m, b)["total"]; l.backward()
    f = fc.get_total_flops()
    print(f"{name}: params {sum(p.numel() for p in m.parameters())/1e6:.2f} M, batch {cfg['batch']}, "
          f"{f/1e9:.1f} GFLOP per training step", flush=True)

which = sys.argv[1]
if which == "set":
    from set_diffusion.model import build
    from set_diffusion.losses import make_loss
    from set_diffusion.tokens import Blocks
    cfg = yaml.safe_load(open("set_diffusion/config.yaml"))
    measure("set", cfg, Blocks, build, make_loss(cfg))
else:
    from raster_diffusion.model import build
    from raster_diffusion.targets import Blocks
    from raster_diffusion.train import make_loss
    cfg = yaml.safe_load(open("raster_diffusion/config.yaml"))
    measure("raster", cfg, Blocks, build, make_loss(cfg))
