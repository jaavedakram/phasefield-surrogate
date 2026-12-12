"""Full resolution where it is wanted: the exact solver (pf/fast.py) in a window, driven
by the coarse fields.

The coarse state is turned back into fine fields by interpolation:
  phi  = 2 fs - 1, bilinear. A coarse cell (r = 4: 3.2 W0) is about as wide as the
         interface, so this is already close to the tanh profile; the solver sharpens
         it within a few tau0
  U    from the interpolated solute and that phi, by inverting
         c = (1+(1-k)U)(1+k-(1-k)phi)/2
  c4, s4 nearest coarse cell, renormalised
The window starts from that. While it runs, a rim of `rim` fine cells is overwritten
with the reconstruction of the coarse state (linear in time between coarse frames):
that is the window's boundary condition. Inside the rim the physics is exact.
"""
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

sys.path.append(str(Path(__file__).resolve().parent.parent/'pf'))
import fast
from common import K, FS_MIN


def reconstruct(X, r, win, k=K):
    """X [4, h, w] coarse (torch) -> phi, U, c4, s4, got (numpy) on the fine window
    win = (i0, j0, n), in fine cells."""
    i0, j0, n = win
    up = F.interpolate(X[None, :2].float(), scale_factor=r, mode='bilinear', align_corners=False)[0]
    fs, c = up[0, i0:i0+n, j0:j0+n].clamp(0, 1), up[1, i0:i0+n, j0:j0+n]
    phi = 2*fs - 1
    U = ((2*c/(1 + k - (1-k)*phi) - 1)/(1-k)).clamp(-0.7, 0.3)
    o = X[2:].float().repeat_interleave(r, 1).repeat_interleave(r, 2)[:, i0:i0+n, j0:j0+n]
    mag = torch.sqrt((o*o).sum(0))
    has = mag > 1e-2
    o = torch.where(has, o/mag.clamp_min(1e-9), torch.zeros_like(o))
    got = has & (phi > -0.9)
    return tuple(a.cpu().numpy() for a in (phi, U, o[0]*got, o[1]*got, got))


class Zoom:
    def __init__(self, r, win, rim=16, sub=5.0):
        """sub: tau0 between refreshes of the rim."""
        self.r, self.win, self.rim, self.sub = r, win, rim, sub
        self.pf = fast.FastPF(n=win[2])
        m = np.zeros((win[2], win[2]), bool)
        m[:rim] = m[-rim:] = True; m[:, :rim] = m[:, -rim:] = True
        self.mask = m

    def start(self, X):
        self.pf.set(*reconstruct(X, self.r, self.win))

    def advance(self, X0, X1, Dt):
        """Run Dt tau0 while the coarse state goes from X0 to X1."""
        ns = max(1, int(round(Dt/self.sub)))
        nsub = int(round(Dt/ns/self.pf.dt))
        for s in range(1, ns + 1):
            self.pf.step(nsub)
            a = s/ns
            new = reconstruct((1-a)*X0 + a*X1, self.r, self.win)
            cur = self.pf.get()
            self.pf.set(*[np.where(self.mask, b, c) for b, c in zip(new, cur)])

    def get(self):
        return self.pf.get()
