"""Training set: single-grain phase-field trajectories over orientation and driving force.

Omega 0.35-0.45 only: there the generator reproduces the 2D Ivantsov relation (+0.6% at
Omega 0.35, -2.3% at 0.45). Below ~0.35 the solute boundary layer D/V outgrows the domain;
above ~0.5 the tip radius falls to 3-4 W0 and the thin-interface asymptotics stop holding.

Stored per run: phi and U (float16; U float32 with --u32), plus the times. Orientation is a scalar for a
single grain, so it lives in the metadata rather than costing two more fields; the
multi-grain case carries it as a field and is generated separately.

Resumable: a run whose file already exists is skipped, so this can be interrupted.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import torch

from phasefield import PhaseField     # the phasefield-dendrite package

P = argparse.ArgumentParser()
P.add_argument('--out', default='../data_pf')
P.add_argument('--n', type=int, default=600)
P.add_argument('--dx', type=float, default=0.8)
P.add_argument('--omegas', type=float, nargs='+', default=[0.35, 0.40, 0.45])
P.add_argument('--angles', type=float, nargs='+',
               default=[0, 5, 10, 15, 20, 25, 30, 35, 40])
P.add_argument('--eps4', type=float, default=0.05)
P.add_argument('--D', type=float, default=2.0)
P.add_argument('--k', type=float, default=0.113)
P.add_argument('--dt', type=float, default=0.064)
P.add_argument('--every', type=float, default=25.0, help='frame interval in tau0')
P.add_argument('--rstop', type=float, default=120.0)
P.add_argument('--u32', action='store_true',
               help='store U as float32: float16 steps ring the far-field increments')
P.add_argument('--limit', type=int, default=0, help='stop after N runs, for a pilot')
A = P.parse_args()

out = Path(__file__).resolve().parent/A.out
out.mkdir(parents=True, exist_ok=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
half = A.n*A.dx/2

meta = dict(n=A.n, dx=A.dx, eps4=A.eps4, D=A.D, k=A.k, dt=A.dt,
            every=A.every, rstop=A.rstop, omegas=A.omegas, angles=A.angles,
            fields=f"phi float16, U {'float32' if A.u32 else 'float16'}; theta0 is scalar metadata",
            window='Omega 0.35-0.45 (Ivantsov check within 2.3%)',
            holdout_suggestion=15.0)
(out/'meta.json').write_text(json.dumps(meta, indent=2))

jobs = [(om, th) for om in A.omegas for th in A.angles]
if A.limit:
    jobs = jobs[:A.limit]
print(f"{len(jobs)} runs -> {out}")
print(f"n={A.n} ({A.n*A.dx:.0f} W0, half-width {half:.0f}), dt={A.dt}, "
      f"frames every {A.every} tau0, stop at R={A.rstop} W0, device={dev}\n")
print(f"{'omega':>6} {'theta':>6} {'frames':>7} {'steps':>8} {'t':>8} "
      f"{'R':>7} {'D/V':>7} {'margin':>7} {'drift':>10} {'MB':>7} {'s':>6}")

sub = max(1, int(round(A.every/A.dt)))
for om, th in jobs:
    name = f"om{om:g}_th{th:g}".replace('.', 'p') + '.npz'
    if (out/name).exists():
        print(f"{om:6.2f} {th:6.1f}   exists, skipped", flush=True)
        continue
    t0 = time.time()
    m = PhaseField(n=A.n, dx=A.dx, k=A.k, eps4=A.eps4, Dtilde=A.D, omega=om,
                   theta0=th, device=dev, iso=True, dt=A.dt)
    c0 = m.solute()
    PH, UU, TT, RR = [], [], [], []
    while True:
        PH.append(m.phi.to(torch.float16).cpu().numpy())
        UU.append(m.U.to(torch.float32 if A.u32 else torch.float16).cpu().numpy())
        TT.append(m.t); RR.append(m.tip())
        if RR[-1] > A.rstop or not np.isfinite(RR[-1]):
            break
        if m.steps > 2_000_000:
            print("   step cap hit"); break
        m.step(sub)
    PH = np.array(PH); UU = np.array(UU)
    TT = np.array(TT); RR = np.array(RR)
    sel = RR > 0.6*RR.max()
    V = np.polyfit(TT[sel], RR[sel], 1)[0] if sel.sum() > 3 else np.nan
    drift = (m.solute()-c0)/abs(c0)
    # the solute boundary layer must stay inside the domain or it is not free growth
    margin = half - (RR[-1] + A.D/V) if np.isfinite(V) and V > 0 else np.nan
    np.savez_compressed(out/name, phi=PH, U=UU, t=TT, R=RR, omega=om, theta0=th,
                        n=A.n, dx=A.dx, eps4=A.eps4, D=A.D, k=A.k, V=V,
                        drift=drift, every=A.every)
    mb = (out/name).stat().st_size/1e6
    print(f"{om:6.2f} {th:6.1f} {len(PH):7d} {m.steps:8d} {m.t:8.0f} "
          f"{RR[-1]:7.1f} {A.D/V:7.1f} {margin:7.1f} {drift:+10.2e} {mb:7.1f} "
          f"{time.time()-t0:6.0f}", flush=True)

tot = sum(f.stat().st_size for f in out.glob('*.npz'))/1e9
print(f"\ntotal {len(list(out.glob('*.npz')))} runs, {tot:.2f} GB in {out}")
print("margin is half-width minus (R + D/V): negative means the boundary layer "
      "reached the wall and that run is not free growth")
