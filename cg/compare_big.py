"""Accuracy on a 4x larger domain than the test set: f models against the solver on 4800 x 4800 fine
cells (1200 x 1200 coarse), 256 grains, from testset.py --n 4800 --grains 256 --spacing 200 --seeds 1 --omegas 0.40 0.15 --dir data_cg4_big.
Same measures as compare.py (metrics.py: solute, dfs, mismatch, merges),
at every 500 tau0 and at the end, recipes mixed and u50, whole-field network (fits: 0.8 GB).
Also times the stepping alone, and draws solver vs surrogate at the end (whole domain and a zoom).

usage (from cg/): uv run python compare_big.py ../data_cg4_big/g256_om0p40_s0.npz
"""
import sys, time
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import load
from metrics import frames, errors, merges

HERE = Path(__file__).resolve().parent
OUT = Path(__file__).resolve().parent.parent/'output'; OUT.mkdir(exist_ok=True)
n50, _ = load(HERE/'cg4_u50f.pt'); n100, _ = load(HERE/'cg4_u100f.pt')
n50.limit = n100.limit = True
f = Path(sys.argv[1]); d = np.load(HERE/f if not f.is_absolute() else f)
x = frames(d)      # CPU
NF = len(x)


def plan(rc):
    return [n50] + [n100]*((NF - 2)//2) if rc == 'mixed' else [n50]*(NF - 1)


print(f"{f.stem}: {x.shape[-1]} x {x.shape[-1]} coarse, Omega {float(d['omega']):.2f}, {len(d['seeds'])} grains, "
      f"solver wall {float(d['wall']):.0f} s to {50*(NF - 1)} tau0", flush=True)
x0 = x[0:1].cuda()
for rc in ('mixed', 'u50'):
    with torch.no_grad():
        s = x0.unbind(1); n50(*s); torch.cuda.synchronize(); t0 = time.perf_counter()
        for net in plan(rc):
            s = net(*s)
        torch.cuda.synchronize(); w = time.perf_counter() - t0
    print(f"surrogate {rc:>5}: {w:6.1f} s, {float(d['wall'])/w:5.0f}x faster than the solver", flush=True)

print(f"\n{'recipe':>6} {'t tau0':>6} {'true fs':>7} {'solute':>7} {'dfs':>7} {'mism':>6} {'merges':>6}")
end = {}
for rc in ('mixed', 'u50'):
    s, k = x0.unbind(1), 0
    with torch.no_grad():
        for net in plan(rc):
            s = net(*s); k += 1 if net is n50 else 2
            if k % 10 == (9 if rc == 'mixed' else 0):     # every 500 tau0 (mixed lands on 450, 950, ...)
                T, Ct = x[k, 0].cuda(), x[k, 1].cuda()
                fs, c = s[0][0], s[1][0]
                r = (*errors(fs, c, T, Ct, float(d['omega'])), merges(T, fs))
                print(f"{rc:>6} {50*k:6d} {float(T.mean()):7.4f} {r[0]:7.2%} {r[1]:+7.2%} {r[2]:6.3f} {r[3]:6d}", flush=True)
    end[rc] = s[0][0].cpu().numpy()

T = x[-1, 0].numpy(); N = T.shape[0]; z = slice(N//2 - 150, N//2 + 150)
fig, ax = plt.subplots(2, 3, figsize=(15, 10))
for j, (img, tt) in enumerate(((T, 'solver'), (end['mixed'], 'surrogate f, mixed'), (end['mixed'] - T, 'surrogate - solver'))):
    cm, lo = ('RdBu_r', -1) if j == 2 else ('gray', 0)
    ax[0, j].imshow(img, cmap=cm, vmin=lo, vmax=1); ax[0, j].set_title(f'{tt}, whole {4*N} x {4*N} fine')
    ax[1, j].imshow(img[z, z], cmap=cm, vmin=lo, vmax=1); ax[1, j].set_title(f'{tt}, centre 1200 x 1200 fine')
    for a in ax[:, j]:
        a.set_xticks([]); a.set_yticks([])
fig.suptitle(f'{f.stem}: solid fraction at {50*(NF - 1)} tau0')
fig.savefig(OUT/f'big_fields_{f.stem}.png', dpi=100, bbox_inches='tight')
print(f"saved {OUT/f'big_fields_{f.stem}.png'}")
