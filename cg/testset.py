"""Large-domain test set for the one-material case: 2400 x 2400 fine cells, exact fused
solver, stored coarse every 50 tau0 from the seeds (t = 0) in data_cg<r>_test/.

Omega 0.35, 0.40, 0.45 (the ends and middle of the trained range) x 16, 64, 144 grains,
two seeds each for 16 and 64, one for 144. None of these layouts, grain counts or
domain sizes are in the training set. Resumable.
"""
import argparse, math, sys, time
from pathlib import Path
import numpy as np
import torch
sys.path.append(str(Path(__file__).resolve().parent.parent/'pf'))
import fast
from common import coarsen

P = argparse.ArgumentParser()
P.add_argument('--n', type=int, default=2400)
P.add_argument('--tend', type=float, default=3000.0)
P.add_argument('--r', type=int, default=4)
P.add_argument('--omegas', type=float, nargs='+', default=[0.35, 0.40, 0.45])
P.add_argument('--grains', type=int, nargs='+', default=[16, 64, 144])
P.add_argument('--seeds', type=int, default=2, help='layouts for 16 and 64 grains; 144 always gets one')
P.add_argument('--spacing', type=int, default=0, help='min seed spacing in fine cells; default SPACING below')
P.add_argument('--dir', default='', help='output folder; default data_cg<r>_test')
A = P.parse_args()
fast.init('f32')
import taichi as ti
N, DX = A.n, 0.8
out = Path(__file__).resolve().parent.parent/(A.dir or f'data_cg{A.r}_test')
out.mkdir(exist_ok=True)
SPACING = {16: 400, 64: 200, 144: 130}
jobs = [(om, ng, sd) for om in A.omegas for ng in A.grains for sd in range(1 if ng == 144 else A.seeds)]
pf = fast.FastPF(n=N)
sub = int(round(50.0/0.064))
yy, xx = np.meshgrid(np.arange(N), np.arange(N), indexing='ij')
t = lambda a: torch.tensor(a.astype(np.float32), device='cuda')
for om, ng, sd in jobs:
    name = f"g{ng}_om{om:.2f}_s{sd}".replace('.', 'p')
    if (out/f'{name}.npz').exists():
        continue
    g = np.random.default_rng(1000*ng + 10*sd + int(round(om*100)))
    pos = []
    while len(pos) < ng:
        p = g.integers(80, N-80, 2)
        if all(np.hypot(*(p - q)) >= (A.spacing or SPACING[ng]) for q in pos):
            pos.append(p)
    seeds = [(int(i), int(j), float(a)) for (i, j), a in zip(pos, g.uniform(0, 90, ng))]
    phi = np.full((N, N), -1.0, np.float32); c4 = np.zeros((N, N), np.float32); s4 = c4.copy()
    got = np.zeros((N, N), bool)
    for ci, cj, a in seeds:
        sl = np.s_[ci-20:ci+21, cj-20:cj+21]
        r = np.hypot((yy[sl]-ci)*DX, (xx[sl]-cj)*DX)
        phi[sl] = np.maximum(phi[sl], np.tanh((6.0 - r)/np.sqrt(2.0)))
        m = r < 6.0 + 2.0*DX
        c4[sl][m], s4[sl][m] = math.cos(4*math.radians(a)), math.sin(4*math.radians(a))
        got[sl] |= m
    pf.set(phi, np.full((N, N), -om, np.float32), c4, s4, got)
    pf.t, wall, X = 0.0, 0.0, []
    while True:
        s = pf.get()
        X.append(coarsen(t(s[0]), t(s[1]), t(s[2]), t(s[3]), A.r).cpu().numpy())
        if pf.t >= A.tend - 1:
            break
        t0 = time.perf_counter(); pf.step(sub); ti.sync(); wall += time.perf_counter() - t0
    X = np.array(X)
    np.savez_compressed(out/f'{name}.npz', fso=X[:, [0, 2, 3]].astype(np.float16), c=X[:, 1].astype(np.float32),
                        omega=om, theta0=-1.0, every=50.0, r=A.r, multi=True, wall=wall, seeds=np.array(seeds))
    print(f"{name:18s} {len(X)} frames  fs end {X[-1, 0].mean():.4f}  solver wall {wall:6.1f} s", flush=True)
