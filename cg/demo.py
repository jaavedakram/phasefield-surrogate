"""Run the surrogate from seeds, no solver data needed.

Seeds radius-6 W0 grains with random orientations on an N x N fine-cell domain (one grain per
~200 x 200 fine cells, the density of the 64-grain test runs), steps it with the f models
(one 50 tau0 step, then 100 tau0 steps) and saves a picture of the solid fraction coloured by
grain orientation, plus the coarse fields (fs, c, cos 4theta, sin 4theta) as .npz.

  --n      fine cells per side, a multiple of 8 (coarse grid = n/4)
  --omega  supersaturation, trained/tested range 0.10-0.45 (Al-7wt% Si: about 5-32 K)
  --tend   end time in tau0 (tested to 15000)
  --tile   run the network in tiles of this many coarse cells (for domains that do not fit
           the GPU whole; same result to ~1e-6)

usage (from cg/): uv run python demo.py --n 2400 --omega 0.40 --tend 3000
"""
import argparse, time
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scale import seeds_coarse, n50, n100, OUT

P = argparse.ArgumentParser()
P.add_argument('--n', type=int, default=2400)
P.add_argument('--omega', type=float, default=0.40)
P.add_argument('--tend', type=float, default=3000.0)
P.add_argument('--tile', type=int, default=0)
P.add_argument('--seed', type=int, default=0)
A = P.parse_args()
assert A.n % 8 == 0, '--n must be a multiple of 8'
x, ng = seeds_coarse(A.n//4, A.omega, np.random.default_rng(A.seed))
nsteps = 1 + int((A.tend - 50)//100)     # 50 tau0, then 100 tau0 steps, not past --tend
n50.tile = n100.tile = A.tile or None
fs, c, oc, os = x[None].unbind(1)
torch.cuda.synchronize(); t0 = time.perf_counter()
with torch.no_grad():
    for s in range(nsteps):
        fs, c, oc, os = (n50 if s == 0 else n100)(fs, c, oc, os)
torch.cuda.synchronize()
t = 50 + 100*(nsteps - 1)
print(f"{A.n} x {A.n} fine cells, {ng} grains, Omega {A.omega:.2f}: {t} tau0 in {time.perf_counter() - t0:.1f} s, "
      f"solid fraction {float(fs.mean()):.4f}")
fs, c, oc, os = (v[0].cpu().numpy() for v in (fs, c, oc, os))
tag = f"demo_n{A.n}_om{A.omega:.2f}_t{t}".replace('.', 'p')
np.savez_compressed(OUT/f'{tag}.npz', fs=fs, c=c, oc=oc, os=os, omega=A.omega, t=t)
rgb = plt.cm.hsv((np.degrees(np.arctan2(os, oc))/4 % 90)/90)[..., :3]*fs[..., None]
plt.figure(figsize=(8, 8)); plt.imshow(rgb); plt.axis('off')
plt.title(f'surrogate: {ng} grains, Omega {A.omega:.2f}, {t} tau0 (colour = orientation)')
plt.savefig(OUT/f'{tag}.png', dpi=100, bbox_inches='tight')
print('saved', OUT/f'{tag}.png')
