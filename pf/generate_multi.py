"""Multi-grain training set: what the single-grain runs never showed the surrogate.

Single-grain runs stop at R = 120 W0 in a large domain, so they contain neither overlapping
boundary layers nor a box whose mean U is rising. These runs do.

2-6 grains at random positions with a minimum spacing, random orientation, Omega over
the validated window, run to --tend or until two grains touch (with one phi there is
no grain boundary, so the generator itself is wrong past contact).

Stored per frame as float16: phi, U (float32 with --u32), c4, s4. Orientation is a field here, unlike the
single-grain set. Resumable.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch

from multigrain import MultiGrain     # the phasefield-dendrite package

P = argparse.ArgumentParser()
P.add_argument('--out', default='../data_pf_multi')
P.add_argument('--runs', type=int, default=20)
P.add_argument('--n', type=int, default=600)
P.add_argument('--omegas', type=float, nargs='+', default=[0.35, 0.375, 0.4, 0.425, 0.45])
P.add_argument('--grains', type=int, nargs=2, default=[2, 6])
P.add_argument('--spacing', type=int, default=100, help='minimum seed distance, cells')
P.add_argument('--every', type=float, default=10.0, help='frame interval, tau0')
P.add_argument('--tend', type=float, default=2500.0)
P.add_argument('--u32', action='store_true',
               help='store U as float32: float16 steps (2.4e-4 at |U| 0.3) band the far-field increments')
P.add_argument('--dt', type=float, default=0.064)
A = P.parse_args()

out = Path(__file__).resolve().parent/A.out
out.mkdir(parents=True, exist_ok=True)
dev = 'cuda'
meta = dict(n=A.n, dx=0.8, eps4=0.05, D=2.0, k=0.113, dt=A.dt, every=A.every,
            tend=A.tend, omegas=A.omegas, grains=A.grains, spacing=A.spacing,
            fields=f"phi, c4, s4 float16, U {'float32' if A.u32 else 'float16'} per frame")
(out/'meta.json').write_text(json.dumps(meta, indent=2))
sub = int(round(A.every/A.dt))


def place(g, ng):
    lo, hi = int(0.15*A.n), int(0.85*A.n)
    for _ in range(10000):
        pos = g.integers(lo, hi, (ng, 2))
        d = np.hypot(*(pos[:, None] - pos[None]).transpose(2, 0, 1))
        if (d + 1e9*np.eye(ng)).min() >= A.spacing:
            return [(int(i), int(j), float(a)) for (i, j), a in zip(pos, g.uniform(0, 90, ng))]
    raise RuntimeError(f'cannot place {ng} grains at spacing {A.spacing}')


print(f"{'run':>4} {'grains':>6} {'omega':>6} {'frames':>7} {'t':>6} {'fs':>6} "
      f"{'touch':>6} {'drift':>9} {'MB':>6} {'s':>6}", flush=True)
for r in range(A.runs):
    f = out/f'multi{r:02d}.npz'
    if f.exists():
        continue
    g = np.random.default_rng(1000 + r)
    ng = int(g.integers(A.grains[0], A.grains[1] + 1))
    om = A.omegas[r % len(A.omegas)]
    seeds = place(g, ng)
    t0 = time.time()
    m = MultiGrain(n=A.n, dx=0.8, eps4=0.05, Dtilde=2.0, omega=om, seeds=seeds,
                   dt=A.dt, device=dev, iso=True)
    c0 = m.solute()
    F = {k: [] for k in ('phi', 'U', 'c4', 's4')}
    touch = 0
    while True:
        for k in F:
            F[k].append(getattr(m, k).to(torch.float32 if A.u32 and k == 'U' else torch.float16).cpu().numpy())
        if m.t >= A.tend - 1e-6:
            break
        m.step(sub)
        touch = m.touching()
        if touch:
            break
    drift = (m.solute() - c0)/abs(c0)
    np.savez_compressed(f, **{k: np.array(v) for k, v in F.items()}, omega=om,
                        seeds=np.array(seeds), touched=touch, drift=drift, every=A.every)
    print(f"{r:4d} {ng:6d} {om:6.3f} {len(F['phi']):7d} {m.t:6.0f} "
          f"{float((m.phi > 0).float().mean()):6.3f} {touch:6d} {drift:+9.1e} "
          f"{f.stat().st_size/1e6:6.0f} {time.time()-t0:6.0f}", flush=True)
