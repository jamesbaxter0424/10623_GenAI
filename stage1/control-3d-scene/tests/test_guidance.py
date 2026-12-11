"""Classifier-free guidance in ConditionalDiffusion.sample (CPU, seconds):
  python -m pytest -q tests/test_guidance.py   (from control-3d-scene/)"""
import os
import sys

import torch
import torch.nn as nn

import importlib.util  # noqa: E402

# load models/diffusion.py alone: models/__init__ needs torch_scatter, which the test does not use
_spec = importlib.util.spec_from_file_location(
    "diffusion", os.path.join(os.path.dirname(__file__), "..", "models", "diffusion.py"))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
ConditionalDiffusion = _mod.ConditionalDiffusion

K, H, W = 4, 6, 5


class Dummy(nn.Module):
    """Logits depend on the condition only: channel c of cond adds to class c."""
    def forward(self, x_t, cond, t):
        return 3.0 * cond[:, :K, ..., 0].unsqueeze(-1) + 0.0 * x_t.unsqueeze(1).float()


def make():
    return ConditionalDiffusion(Dummy(), num_classes=K, num_timesteps=10, auxiliary_loss_weight=0.0)


def cond_onehot(cls, b=2):
    c = torch.zeros(b, K, H, W, 1)
    c[:, cls] = 1.0
    return c


def run(d, cond, **kw):
    torch.manual_seed(0)
    return d.sample(cond, **kw)


def test_guidance_one_is_plain_sampler():
    d = make()
    c, n = cond_onehot(1), cond_onehot(2)
    assert torch.equal(run(d, c), run(d, c, cond_null=n, guidance=1.0))


def test_guidance_zero_is_null_model():
    d = make()
    c, n = cond_onehot(1), cond_onehot(2)
    a = run(d, c, cond_null=n, guidance=0.0)
    b = run(d, n, cond_null=n, guidance=0.0)   # both reduce to the null logits
    assert torch.equal(a, b)
    assert (a == 2).float().mean() > 0.5


def test_guidance_pushes_toward_condition():
    d = make()
    c = torch.zeros(64, K, H, W, 1)
    c[:, 1] = 0.3
    c[:, 2] = 0.2            # condition slightly favours class 1
    n = torch.zeros_like(c)
    n[:, 2] = 0.3            # null favours class 2
    share = lambda w: (run(d, c, cond_null=n, guidance=w) == 1).float().mean().item()
    assert share(3.0) > share(1.0) + 0.05


def test_mask_keeps_known_cells():
    d = make()
    c, n = cond_onehot(1), cond_onehot(2)
    known = torch.full((2, H, W, 1), 3, dtype=torch.long)
    m = torch.zeros(2, H, W, 1, dtype=torch.bool)
    m[:, 2:4, 1:3] = True
    out = run(d, c, x_known=known, mask=m, cond_null=n, guidance=2.0)
    assert torch.equal(out[~m], known[~m])
