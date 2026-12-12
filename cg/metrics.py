"""Scores of a coarse surrogate state against the solver's, used by compare.py, compare_big.py
and long.py.

  solute    rms error of c in the solver's liquid (fs < 0.02), in units of (1 - k) Omega
  dfs       solid fraction error, mean fs / true mean fs - 1
  mismatch  sum |fs - fs_true| / sum fs_true
  merges    grains of the solver that the surrogate joins into one
"""
import numpy as np
import torch
import torch.nn.functional as F
from common import K


def frames(d):
    """A coarse run file (testset.py, gen_train.py) -> tensor [T, 4, N, N] of fs, c, oc, os (CPU)."""
    return torch.tensor(np.concatenate([d['fso'][:, :1].astype(np.float32), d['c'][:, None],
                                        d['fso'][:, 1:].astype(np.float32)], 1))


def errors(fs, c, T, Ct, omega):
    """(solute, dfs, mismatch) of the surrogate's fs, c against the solver's T, Ct."""
    liq = T < 0.02
    return (float((c - Ct)[liq].pow(2).mean().sqrt())/((1 - K)*omega), float(fs.mean()/T.mean() - 1),
            float((fs - T).abs().sum()/T.sum()))


def labels(m):
    """4-connected components of the mask m [H, W]: each cell gets the largest cell id of its component."""
    lab = torch.where(m, torch.arange(1, m.numel() + 1, device=m.device, dtype=torch.float32).view(m.shape), 0)
    while True:
        old = lab
        for _ in range(16):
            p = F.pad(lab, (1, 1, 1, 1))
            lab = torch.where(m, torch.stack([lab, p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]]).amax(0), 0)
        if torch.equal(old, lab):
            return lab


def bodies(fs):
    """Number of separate solid bodies (fs > 0.5)."""
    return int(torch.unique(labels(fs > 0.5)).numel() - 1)


def merges(T, Pd):
    """Solver grains (fs > 0.5, at least 5 cells) that share a surrogate body with another one."""
    lt, lp = labels(T > 0.5), labels(Pd > 0.5)
    ids, cnt = torch.unique(lt[lt > 0], return_counts=True)
    big = ids[cnt >= 5]
    both = (lt > 0) & (lp > 0) & torch.isin(lt, big)
    pairs, n = torch.unique(torch.stack([lp[both], lt[both]]), dim=1, return_counts=True)
    pairs = pairs[:, n >= 3]
    pb, per = torch.unique(pairs[0], return_counts=True)
    return int((per - 1).sum())
