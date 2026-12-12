"""Multi-grain training runs on 1200 x 1200 fine cells, made with the fused solver (pf/fast.py),
stored coarse every 50 tau0 from the seeds. Groups, by training round:

  b  sparse   2-6 grains, Omega 0.35-0.45, to 3000 tau0: long free growth, arms far longer
              than the 120 W0 at which the single-grain runs stop
     dense    16-40 grains, Omega 0.35-0.45, to 4000 tau0: growth that stalls at equilibrium
              and stays there
  c  crowd    60-120 grains, Omega 0.35-0.60, to 4000 tau0: neighbours meet and leave thin
              solute-rich liquid gaps that must stay liquid
     rows     seeds along the top and bottom edges, 50-150 fine cells apart, Omega 0.35-0.50,
              to 4000 tau0: columns side by side
  d  crowdh, rowsh      as crowd and rows at Omega 0.50-0.60
  f  sparseh, denseh    as sparse and dense at Omega 0.50-0.62, to 1500 / 2000 tau0 (one grain
                        at Omega 0.60 reaches the wall by ~1200 tau0)

Omega is uniform in its range, not on a grid. Output: data_cg<r>/ (b, c), data_cg<r>d/ (d),
data_cg<r>h/ (f); build_all.sh links the earlier sets into the later folders. train.py holds out
run 19 of sparse/dense, 11 of crowd, 07 of rows, and the same numbers of their h variants.
Resumable: runs already on disk are skipped.

usage (from cg/): uv run python gen_train.py --groups sparse dense
"""
import argparse, math, sys, time
from pathlib import Path
import numpy as np
import torch
sys.path.append(str(Path(__file__).resolve().parent.parent/'pf'))
import fast
from common import coarsen

P = argparse.ArgumentParser()
P.add_argument('--n', type=int, default=1200)
P.add_argument('--runs', type=int, default=20, help='per group')
P.add_argument('--r', type=int, default=4)
P.add_argument('--groups', nargs='+', default=['sparse', 'dense'],
               choices=['sparse', 'dense', 'crowd', 'rows', 'crowdh', 'rowsh', 'sparseh', 'denseh'])
A = P.parse_args()
fast.init('f32')
N, DX = A.n, 0.8
ROOT = Path(__file__).resolve().parent.parent
pf = fast.FastPF(n=N)
sub = int(round(50.0/0.064))
yy, xx = np.meshgrid(np.arange(N), np.arange(N), indexing='ij')
t = lambda a: torch.tensor(a.astype(np.float32), device='cuda')
# grains, end time, Omega range, seed group, runs, output folder suffix
GROUPS = {'sparse': ((2, 6), 3000.0, (0.35, 0.45), 7, A.runs, ''), 'dense': ((16, 40), 4000.0, (0.35, 0.45), 8, A.runs, ''),
          'crowd': ((60, 120), 4000.0, (0.35, 0.60), 9, 12, ''), 'rows': ((0, 0), 4000.0, (0.35, 0.50), 10, 8, ''),
          'crowdh': ((60, 120), 4000.0, (0.50, 0.60), 19, 16, 'd'), 'rowsh': ((0, 0), 4000.0, (0.50, 0.60), 20, 8, 'd'),
          'sparseh': ((2, 6), 1500.0, (0.50, 0.62), 21, 20, 'h'), 'denseh': ((16, 40), 2000.0, (0.50, 0.62), 22, 20, 'h')}
for grp in A.groups:
    (lo, hi), tend, (olo, ohi), gseed, nruns, sfx = GROUPS[grp]
    out = ROOT/f'data_cg{A.r}{sfx}'
    out.mkdir(exist_ok=True)
    for k in range(nruns):
        name = f'{grp}{k:02d}'
        if (out/f'{name}.npz').exists():
            continue
        g = np.random.default_rng(gseed*1000 + k)
        if grp.startswith('rows'):
            om = float(g.uniform(olo, ohi))
            pos = []
            for row in (8, N - 9):
                x = int(g.integers(10, 150))
                while x < N - 10:
                    pos.append(np.array([row, x])); x += int(g.integers(50, 150))
            ng = len(pos)
        else:
            ng = int(g.integers(lo, hi + 1)); om = float(g.uniform(olo, ohi))   # same draw order as before
            spacing = 300 if grp.startswith('sparse') else int(0.6*N/math.sqrt(ng))
            pos = []
            while len(pos) < ng:
                p = g.integers(80, N-80, 2)
                if all(np.hypot(*(p - q)) >= spacing for q in pos):
                    pos.append(p)
        seeds = [(int(i), int(j), float(a)) for (i, j), a in zip(pos, g.uniform(0, 90, ng))]
        phi = np.full((N, N), -1.0, np.float32); c4 = np.zeros((N, N), np.float32); s4 = c4.copy()
        got = np.zeros((N, N), bool)
        for ci, cj, a in seeds:
            sl = np.s_[max(ci-20, 0):min(ci+21, N), max(cj-20, 0):min(cj+21, N)]   # clipped at the walls
            r = np.hypot((yy[sl]-ci)*DX, (xx[sl]-cj)*DX)
            phi[sl] = np.maximum(phi[sl], np.tanh((6.0 - r)/np.sqrt(2.0)))
            m = r < 6.0 + 2.0*DX
            c4[sl][m], s4[sl][m] = math.cos(4*math.radians(a)), math.sin(4*math.radians(a))
            got[sl] |= m
        pf.set(phi, np.full((N, N), -om, np.float32), c4, s4, got)
        pf.t, X, t0 = 0.0, [], time.time()
        while True:
            s = pf.get()
            X.append(coarsen(t(s[0]), t(s[1]), t(s[2]), t(s[3]), A.r).cpu().numpy())
            if pf.t >= tend - 1:
                break
            pf.step(sub)
        X = np.array(X)
        np.savez(out/f'{name}.npz', fso=X[:, [0, 2, 3]].astype(np.float16), c=X[:, 1].astype(np.float32),
                 omega=om, theta0=-1.0, every=50.0, r=A.r, multi=True, seeds=np.array(seeds))
        print(f"{name} {ng:3d} grains  Omega {om:.3f}  {len(X)} frames  fs end {X[-1, 0].mean():.4f}  "
              f"{time.time()-t0:5.0f} s", flush=True)
