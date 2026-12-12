"""Zoom window check: the exact solver in a window, driven by the surrogate, against the full solver run.

The coarse state, one frame every 100 tau0, comes from one of
  mixed   the surrogate from the seeds: cg4_u50f once, then cg4_u100f (the published recipe)
  truth   the solver run, coarsened: the limit of the method, with a perfect coarse state
The window is rebuilt from the coarse state at --t0 (zoom.py) and run with the exact solver to
--t1, its rim driven by the coarse frames. Scored inside the rim (rim + 8 cells in) against the
fine solver run:
  dfs         solid cells (phi > 0) / true - 1
  moved       cells on the wrong side of the interface / true solid cells
  shift       the same per interface cell: mean interface offset in fine cells
  sol_zoom    rms of c (zoom - solver) in the liquid, / (1-k) Omega
  sol_coarse  the same for the coarse state alone, rebuilt on the fine grid

The run needs fine-grid solver fields, so it is one of the multi-grain runs from
pf/generate_multi.py (data_pf_multi32, 600 x 600, frames every 10 tau0). multi09 is held out of
training. Writes output/zoom_<run>_<drive>.npz and, with --fig, output/zoom_<run>_<drive>.png:
solute (wt% Si) from the coarse state, the window and the solver, and a profile along --row.

usage (from cg/): uv run python zoom_check.py --drive mixed --fig
"""
import argparse, time
from pathlib import Path
import numpy as np
import torch

import zoom as Z
from common import coarsen, K
from model import load

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT/'output'; OUT.mkdir(exist_ok=True)
P = argparse.ArgumentParser()
P.add_argument('--data', default='data_pf_multi32')
P.add_argument('--run', default='multi09')
P.add_argument('--drive', default='mixed', choices=['mixed', 'truth'])
P.add_argument('--t0', type=float, default=1050.0)
P.add_argument('--t1', type=float, default=1550.0)
P.add_argument('--win', type=int, nargs=3, default=[40, 40, 320], help='i0 j0 n, fine cells')
P.add_argument('--rim', type=int, default=16)
P.add_argument('--fig', action='store_true')
P.add_argument('--row', type=int, default=120, help='window row of the profile')
A = P.parse_args()
r = 4
Dt = 100.0
Z.fast.init('f32')
d = np.load(ROOT/A.data/f'{A.run}.npz')
om = float(d['omega'])
i0, j0, n = A.win


def coarse_truth(kf):
    g = lambda a: torch.tensor(np.asarray(a, dtype=np.float32), device='cuda')
    return coarsen(g(d['phi'][kf]), g(d['U'][kf]), g(d['c4'][kf]), g(d['s4'][kf]), r)


st = int(round(Dt/10))
k0, k1 = int(round(A.t0/10)), int(round(A.t1/10))
frames = list(range(k0, k1 + 1, st))
tc = 0.0
if A.drive == 'truth':
    X = [coarse_truth(k) for k in frames]
else:
    n50, _ = load(HERE/'cg4_u50f.pt'); n100, _ = load(HERE/'cg4_u100f.pt')
    n50.limit = n100.limit = True
    fs, c, oc, os = coarse_truth(0)[None].unbind(1)
    X, kk, first = [], 0, True
    torch.cuda.synchronize(); t = time.time()
    with torch.no_grad():
        while kk <= frames[-1]:
            if kk in frames:
                X.append(torch.stack([fs[0], c[0], oc[0], os[0]]).float())
            fs, c, oc, os = (n50 if first else n100)(fs, c, oc, os)
            kk += 5 if first else 10
            first = False
    torch.cuda.synchronize(); tc = time.time() - t
    assert len(X) == len(frames), (len(X), frames)


def cfield(phi, U):
    return (1 + (1-K)*U)*(1 + K - (1-K)*phi)/2


zw = Z.Zoom(r, A.win, rim=A.rim)
zw.start(X[0])
e = A.rim + 8
inn = np.s_[e:n-e, e:n-e]
sc = (1-K)*om
print(f"{A.run} (Omega {om}), window {n} at ({i0},{j0}), drive {A.drive}"
      + (f", coarse rollout {tc:.2f} s" if tc else ''))
print(f"{'tau0':>6} {'fs true':>8} {'dfs':>8} {'moved':>7} {'shift':>6} {'sol_zoom':>9} {'sol_coarse':>10}")
tw = 0.0
for a, (kf, Xa) in enumerate(zip(frames, X)):
    if a:
        torch.cuda.synchronize(); t = time.time()
        zw.advance(X[a-1], Xa, Dt)
        tw += time.time() - t
    p, u = zw.get()[:2]
    pt = d['phi'][kf, i0:i0+n, j0:j0+n].astype(np.float64); ut = d['U'][kf, i0:i0+n, j0:j0+n].astype(np.float64)
    pr, ur = Z.reconstruct(Xa, r, A.win)[:2]
    S, St = p[inn] > 0, pt[inn] > 0
    edge = (St[1:] != St[:-1]).sum() + (St[:, 1:] != St[:, :-1]).sum()
    ct = cfield(pt, ut)[inn]
    liq = (pt[inn] < -0.9) & (p[inn] < -0.9)
    liqr = (pt[inn] < -0.9) & (pr[inn] < -0.9)
    ez = np.sqrt(np.mean((cfield(p, u)[inn] - ct)[liq]**2))/sc
    er = np.sqrt(np.mean((cfield(pr, ur)[inn] - ct)[liqr]**2))/sc
    print(f"{kf*10:6d} {St.mean():8.4f} {S.sum()/max(St.sum(), 1)-1:+8.2%} "
          f"{(S != St).sum()/max(St.sum(), 1):7.2%} {(S != St).sum()/max(edge, 1):6.2f} {ez:9.2%} {er:10.2%}", flush=True)
print(f"window solver time {tw:.1f} s for {(frames[-1]-frames[0])*10} tau0 on {n}^2 fine cells")
tag = f"zoom_{A.run}_{A.drive}"
np.savez_compressed(OUT/f'{tag}.npz', p=p, u=u, pt=pt, ut=ut, pr=pr, ur=ur, Xc=X[-1].cpu().numpy(),
                    win=np.array(A.win), rim=A.rim, t=frames[-1]*10, t0=frames[0]*10, omega=om, tw=tw, tc=tc)
print('saved', OUT/f'{tag}.npz')

if A.fig:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    wt = 7.0/(1 - (1-K)*om)                       # c in units of the far-field liquid -> wt% Si for Al-7Si
    cs, cz = wt*cfield(pt, ut), wt*cfield(p, u)
    cc = wt*X[-1][1].cpu().numpy()[i0//r:(i0+n)//r, j0//r:(j0+n)//r]
    cc = np.repeat(np.repeat(cc, r, 0), r, 1)
    s = np.s_[e:n-e, e:n-e]
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.6), gridspec_kw=dict(width_ratios=[1, 1, 1, 1.5]))
    for a_, img, name in zip(ax[:3], (cc, cz, cs), ('coarse surrogate', 'zoom window', 'solver')):
        im = a_.imshow(img[s], cmap='RdBu_r', vmin=0.5, vmax=12.0)
        a_.axhline(A.row - e, color='k', ls='--', lw=1)
        a_.set_title(name); a_.set_xticks([]); a_.set_yticks([])
    fig.colorbar(im, ax=ax[:3], shrink=0.8, label='Si (wt%)')
    x = (np.arange(e, n-e) + 0.5)*0.8
    ax[3].plot(x, cs[A.row, e:n-e], 'k', lw=2.5, label='solver')
    ax[3].plot(x, cz[A.row, e:n-e], 'C1--', lw=1.5, label='zoom window')
    ax[3].step(x, cc[A.row, e:n-e], 'C0', where='mid', lw=1.2, label='coarse surrogate')
    ax[3].set_xlabel('distance along the line (W0)'); ax[3].set_ylabel('Si (wt%)'); ax[3].legend()
    fig.suptitle(f'{A.run}, Omega {om:.2f}, {frames[-1]*10} tau0, drive {A.drive}')
    plt.savefig(OUT/f'{tag}.png', dpi=110, bbox_inches='tight')
    rz = np.sqrt(np.mean((cz - cs)[A.row, e:n-e]**2)); rc = np.sqrt(np.mean((cc - cs)[A.row, e:n-e]**2))
    print(f'profile rms against the solver: zoom {rz:.2f} wt%, coarse {rc:.2f} wt%; saved', OUT/f'{tag}.png')
