"""Coarse-grained state of a phase-field frame, and the rules that are not learned.

A coarse cell is r x r fine cells. Its state:

  fs      solid fraction, the block mean of (phi+1)/2
  c       solute, the block mean of (1+(1-k)U)(1+k-(1-k)phi)/2. This is the conserved
          quantity; in liquid it is 1+(1-k)U, so the far field needs no extra input
  oc, os  cos, sin of 4*theta of the solid in the cell (solid-weighted mean), zero
          where fs <= FS_MIN
"""
import torch
import torch.nn.functional as F

K = 0.113
FS_MIN = 0.02


def coarsen(phi, U, c4, s4, r, k=K):
    """[..., H, W] fine fields -> [..., 4, H/r, W/r]."""
    w = (phi + 1)/2
    c = (1 + (1-k)*U)*(1 + k - (1-k)*phi)/2
    sh = phi.shape[:-2]
    x = torch.stack([w, c, w*c4, w*s4], -3).reshape(-1, 4, *phi.shape[-2:])
    x = F.avg_pool2d(x, r)
    fs = x[:, 0]
    has = fs > FS_MIN
    den = fs.clamp_min(1e-6)
    x[:, 2] = torch.where(has, x[:, 2]/den, 0)
    x[:, 3] = torch.where(has, x[:, 3]/den, 0)
    return x.reshape(*sh, 4, *x.shape[-2:])


def inherit(fs, oc, os, passes=3):
    """Cells that have become solid and carry no orientation take the fs-weighted mean
    of their oriented neighbours: the solver's rule (phasefield-dendrite multigrain.py), on the coarse grid."""
    for _ in range(passes):
        has = (oc*oc + os*os) > 1e-4
        need = (fs > FS_MIN) & ~has
        if not bool(need.any()):
            break
        w = (fs*has)[:, None]
        k = torch.ones(1, 1, 3, 3, device=fs.device, dtype=w.dtype)
        # float32 whatever the autocast mode: in half precision cs*cs underflows to 0
        # for weakly solid neighbours and cs/mag is 0/0
        ws = F.conv2d(w, k, padding=1)[:, 0].float()
        cs = F.conv2d(w*oc[:, None], k, padding=1)[:, 0].float()
        ss = F.conv2d(w*os[:, None], k, padding=1)[:, 0].float()
        mag = torch.sqrt(cs*cs + ss*ss)
        ok = need & (ws > 1e-6) & (mag > 1e-9)
        mag = mag.clamp_min(1e-9)
        oc = torch.where(ok, cs/mag, oc)
        os = torch.where(ok, ss/mag, os)
    return oc, os
