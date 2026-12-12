"""Phase-field runs (data_pf32, data_pf_multi32) -> coarse runs in data_cg<r>/.

One npz per run: x [T, 4, n/r, n/r] = fs, c, oc, os (common.py), frames every 10 tau0.
fs, oc, os are float16; c is float32, because its far-field changes are small.
CHUNK frames go to the GPU at a time so it fits a 4 GB card (coarsen() works frame by frame,
so the numbers do not depend on CHUNK). Runs already on disk are skipped.

usage (from cg/): uv run python coarsen.py
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT/'cg'))
from common import coarsen

CHUNK = 32
P = argparse.ArgumentParser()
P.add_argument('--r', type=int, default=4)
P.add_argument('--src', nargs='+', default=['data_pf32', 'data_pf_multi32'])
A = P.parse_args()
out = ROOT/f'data_cg{A.r}'
out.mkdir(exist_ok=True)
t0 = time.time()
for src in A.src:
    for f in sorted((ROOT/src).glob('*.npz')):
        dst = out/f.name
        if dst.exists():
            continue
        d = np.load(f)
        phi_all, U_all = d['phi'], d['U']
        multi = 'c4' in d.files
        if multi:
            c4_all, s4_all = d['c4'], d['s4']
            th = -1.0
        else:
            th = float(d['theta0'])
        parts = []
        for a in range(0, len(phi_all), CHUNK):
            phi = torch.tensor(phi_all[a:a+CHUNK].astype(np.float32), device='cuda')
            U = torch.tensor(U_all[a:a+CHUNK], device='cuda')
            if multi:
                c4 = torch.tensor(c4_all[a:a+CHUNK].astype(np.float32), device='cuda')
                s4 = torch.tensor(s4_all[a:a+CHUNK].astype(np.float32), device='cuda')
            else:
                c4 = torch.full_like(phi, float(np.cos(4*np.radians(th))))
                s4 = torch.full_like(phi, float(np.sin(4*np.radians(th))))
            parts.append(coarsen(phi, U, c4, s4, A.r).cpu().numpy())
            del phi, U, c4, s4
        x = np.concatenate(parts)
        np.savez(dst, fso=x[:, [0, 2, 3]].astype(np.float16), c=x[:, 1].astype(np.float32),
                 omega=float(d['omega']), theta0=th, every=float(d['every']), r=A.r,
                 multi=multi)
        print(f"{f.name:18s} {x.shape}  fs end {x[-1, 0].mean():.4f}  {time.time()-t0:5.0f}s", flush=True)
(out/'meta.json').write_text(json.dumps(dict(r=A.r, every=10.0, dx=0.8, k=0.113, src=A.src)))
