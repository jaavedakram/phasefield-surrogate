"""Long rollout: does the surrogate hold up well past the 3000 tau0 it was trained on?

Against a long solver run, every frame:
  - models cg4_u50f / cg4_u100f (mixed = one u50f step then u100f; u50 = u50f throughout), fp32, limit on;
  - solid fraction error, mismatch, grain count, and the solute error in liquid (rms of c where true fs < 0.02, in units of (1 - k) Omega, as compare.py);
  - the solver frames stay on the CPU (15000 tau0 = 301 frames, too much for a 4 GB card);
  - also times the stepping alone against the solver's wall time;
  - pictures written to output/.
Runs from testset.py --omegas 0.10 0.15 --grains 64 --seeds 1 --tend 15000 --dir data_cg4_vlow_long.

usage (from cg/): uv run python long.py --run ../data_cg4_vlow_long/g64_om0p10_s0.npz --tag _om0p10
"""
import argparse, sys, time
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import load
from metrics import frames, errors, bodies

P = argparse.ArgumentParser()
P.add_argument('--run', default='../data_cg4_vlow_long/g64_om0p10_s0.npz')
P.add_argument('--tag', default='')
A = P.parse_args()
HERE = Path(__file__).resolve().parent
OUT = Path(__file__).resolve().parent.parent/'output'; OUT.mkdir(exist_ok=True)
n100, _ = load(HERE/'cg4_u100f.pt'); n50, _ = load(HERE/'cg4_u50f.pt')
n100.limit = n50.limit = True

d = np.load(HERE/A.run)
x = frames(d)      # CPU
NF = len(x)


def channels(T):
    """Liquid cells squeezed between solid: solid within 2 cells on both sides in x or y."""
    def side(dy, dx):
        acc = torch.zeros_like(T, dtype=torch.bool)
        for k in (1, 2):
            acc |= torch.roll(T > 0.5, (dy*k, dx*k), (0, 1))
        return acc
    x_pair = side(0, 1) & side(0, -1)
    y_pair = side(1, 0) & side(-1, 0)
    return (T < 0.5) & (x_pair | y_pair)


def score(fs, c, k):
    T, Ct = x[k, 0].cuda(), x[k, 1].cuda()
    ch = channels(T)
    sol, dfs, mis = errors(fs, c, T, Ct, float(d['omega']))
    return dict(t=50*k, sol=sol, fs_true=float(T.mean()), dfs=dfs, mis=mis,
                filled=float(((fs > 0.5) & ch).sum()/ch.sum().clamp_min(1)), nch=int(ch.sum()),
                b_true=bodies(T), b_pred=bodies(fs))


# ---- timing: the same rollouts with nothing else in the loop (no scoring, no copies) -----------------
print(f"solver wall time for this run (testset.py): {float(d['wall']):.0f} s", flush=True)
for rc in ('mixed', 'u50'):
    s, k = x[0:1].cuda().unbind(1), 0
    torch.cuda.synchronize(); t0 = time.perf_counter()
    with torch.no_grad():
        while True:
            net = n50 if (rc == 'u50' or k == 0) else n100
            step = 1 if net is n50 else 2
            if k + step >= NF:
                break
            s = net(*s); k += step
    torch.cuda.synchronize(); w = time.perf_counter() - t0
    print(f"surrogate {rc:>5}: {w:6.1f} s to {50*k} tau0, {float(d['wall'])/w:5.0f}x faster than the solver", flush=True)
res, snaps = {}, {}
SNAP = (3000, 7500, 15000)
for rc in ('mixed', 'u50'):
    s, k, R = x[0:1].cuda().unbind(1), 0, []
    with torch.no_grad():
        while True:
            net = n50 if (rc == 'u50' or k == 0) else n100
            step = 1 if net is n50 else 2
            if k + step >= NF:
                break
            s = net(*s); k += step
            fs = s[0][0]
            if (50*k) % 500 in (0, 50) or k + step >= NF:
                R.append(score(fs, s[1][0], k))
                r = R[-1]
                print(f"{rc:>6} t {r['t']:6d}  fs true {r['fs_true']:.4f}  dfs {r['dfs']:+7.2%}  solute {r['sol']:6.2%}  mismatch {r['mis']:.3f}"
                      f"  filled {r['filled']:6.1%} of {r['nch']:5d}  bodies true {r['b_true']:4d} pred {r['b_pred']:4d}",
                      flush=True)
            for ts in SNAP:
                if 50*k in (ts, ts - 50):   # the later one wins: exact time when the recipe lands on it
                    snaps[(rc, ts)] = (x[k, 0].cpu().numpy(), fs.cpu().numpy(), 50*k)
    res[rc] = R

# ---- curves -------------------------------------------------------------------------
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e5e7eb', 'grid.linewidth': 0.6})
COL = {'mixed': '#d9730d', 'u50': '#2a6fbb'}
fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))
for rc, R in res.items():
    t = [r['t'] for r in R]
    ax[0].plot(t, [100*r['dfs'] for r in R], color=COL[rc], lw=1.8, label=rc)
    ax[1].plot(t, [100*r['mis'] for r in R], color=COL[rc], lw=1.8, label=rc)
    ax[2].plot(t, [100*r['filled'] for r in R], color=COL[rc], lw=1.8, label=rc)
    ax[3].plot(t, [r['b_pred'] for r in R], color=COL[rc], lw=1.8, label=f'surrogate {rc}')
R = res['mixed']
ax[3].plot([r['t'] for r in R], [r['b_true'] for r in R], color='#111827', lw=1.8, ls='--', label='phase field')
for a, tl, yl in zip(ax, ('Solid fraction error', 'Microstructure mismatch', 'Liquid channels filled in',
                          'Separate solid bodies'),
                     ('%', '%', '% of the solver\'s channel cells', 'count')):
    a.axvspan(0, 3000, color='#2a6fbb', alpha=0.08, lw=0)
    a.set(title=tl, xlabel='time, tau0', ylabel=yl)
ax[0].text(1500, 0.97, 'trained span', transform=ax[0].get_xaxis_transform(), ha='center', va='top', color='#2a6fbb')
ax[0].legend(frameon=False); ax[3].legend(frameon=False)
fig.suptitle(f'Long rollout, Omega {float(d["omega"]):.2f}, 64 grains, 2400 x 2400 fine cells', fontweight='bold')
plt.tight_layout(); plt.savefig(OUT/f'cg_long_curves{A.tag}.png', dpi=110, bbox_inches='tight'); plt.close(fig)

# ---- fields: full domain + a zoom, at each snapshot time, per recipe ------------------
Z = np.s_[200:350, 200:350]
for rc in ('mixed', 'u50'):
    ts_ = [ts for ts in SNAP if (rc, ts) in snaps]
    fig, ax = plt.subplots(len(ts_), 4, figsize=(15, 3.8*len(ts_)))
    ax = np.atleast_2d(ax)
    for i, ts in enumerate(ts_):
        T, Pd, tt = snaps[(rc, ts)]
        for j, (img, nm) in enumerate(((T, 'phase field'), (Pd, f'surrogate ({rc})'),
                                       (T[Z], 'phase field, zoom'), (Pd[Z], f'surrogate ({rc}), zoom'))):
            ax[i, j].imshow(img, cmap='Greys', vmin=0, vmax=1, interpolation='nearest')
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([]); ax[i, j].grid(False)
            ax[i, j].set_title(f'{nm}, t = {tt} tau0', fontsize=9)
        for j in (0, 1):
            ax[i, j].add_patch(plt.Rectangle((200, 200), 150, 150, fill=False, ec='#d9730d', lw=1))
    sfx = '' if rc == 'mixed' else '_u50'
    plt.tight_layout(); plt.savefig(OUT/f'cg_long_fields{sfx}{A.tag}.png', dpi=100, bbox_inches='tight'); plt.close(fig)
print('saved', OUT/f'cg_long_curves{A.tag}.png', OUT/f'cg_long_fields{A.tag}.png')
