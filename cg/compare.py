"""Accuracy against the solver on runs no model was trained on.

Rollouts from the seeds, limit on,
fp32, recipes mixed (one u50 step, then u100) and u50 (u50 throughout). At the end, against the
solver:
  solute    rms error of c in true liquid (fs < 0.02), in units of (1 - k) Omega
  dfs       solid fraction error, mean fs / true mean fs - 1
  mismatch  sum |fs - fs_true| / sum fs_true
  merges    grains of the solver that the surrogate joins into one (metrics.py)
Run sets:
  in range   data_cg4_test (15: g16, g64, g144 at Omega 0.35, 0.40, 0.45)
  low        data_cg4_ood Omega 0.20-0.30 (9)
  high       data_cg4_ood Omega 0.50-0.60 (9)
  very low   data_cg4_vlow Omega 0.05-0.15 (9; testset.py --omegas 0.05 0.10 0.15 --seeds 1 --dir data_cg4_vlow)
Sets whose folder is missing are skipped.

usage (from cg/): uv run python compare.py [tags, default f] > ../output/compare.log
(tag x means cg4_u50x.pt and cg4_u100x.pt)
"""
import sys
from pathlib import Path
import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO/'cg'))
from model import load
from metrics import frames, errors, merges

MODELS = {}
for tag in (sys.argv[1:] or ['f']):
    a, _ = load(REPO/'cg'/f'cg4_u50{tag}.pt'); b, _ = load(REPO/'cg'/f'cg4_u100{tag}.pt')
    a.limit = b.limit = True
    MODELS[tag] = (a, b)
SETS = {'in range': sorted((REPO/'data_cg4_test').glob('g*.npz')),
        'low': sorted(f for f in (REPO/'data_cg4_ood').glob('g*.npz') if float(f.stem.split('om')[1][:4].replace('p', '.')) < 0.35),
        'high': sorted(f for f in (REPO/'data_cg4_ood').glob('g*.npz') if float(f.stem.split('om')[1][:4].replace('p', '.')) >= 0.5),
        'very low': sorted((REPO/'data_cg4_vlow').glob('g*.npz'))}
SETS = {k: v for k, v in SETS.items() if v}


def roll(x, recipe, n50, n100):
    plan = [n50] + [n100]*((len(x) - 2)//2) if recipe == 'mixed' else [n50]*(len(x) - 1)
    fs, c, oc, os = x[0:1].unbind(1)
    k = 0
    with torch.no_grad():
        for net in plan:
            fs, c, oc, os = net(fs, c, oc, os)
            k += 1 if net is n50 else 2
    return k, fs[0], c[0]


print(f"{'set':>10} {'run':>22} {'recipe':>6}   " +
      '   '.join(f"{'solute '+t:>9} {'dfs '+t:>8} {'mism '+t:>7} {'mrg '+t:>5}" for t in MODELS))
agg = {}
for sname, files in SETS.items():
    for f in files:
        d = np.load(f)
        x = frames(d).cuda()
        for rc in ('mixed', 'u50'):
            cells = []
            for tag, (n50, n100) in MODELS.items():
                k, fs, c = roll(x, rc, n50, n100)
                T, Ct = x[k, 0], x[k, 1]
                r = (*errors(fs, c, T, Ct, float(d['omega'])), merges(T, fs))
                agg.setdefault((sname, rc, tag), []).append(r)
                cells.append(f"{r[0]:9.2%} {r[1]:+8.2%} {r[2]:7.3f} {r[3]:5d}")
            print(f"{sname:>10} {f.stem:>22} {rc:>6}   " + '   '.join(cells), flush=True)
        del x
        torch.cuda.empty_cache()

print("\nper set: mean solute error, worst |dfs|, mean mismatch, total merges")
for sname in SETS:
    for rc in ('mixed', 'u50'):
        s = []
        for tag in MODELS:
            a = np.array(agg[(sname, rc, tag)])
            s.append(f"{tag}: {a[:, 0].mean():7.2%} {np.abs(a[:, 1]).max():6.2%} {a[:, 2].mean():6.3f} {int(a[:, 3].sum()):4d}")
        print(f"{sname:>10} {rc:>6}   " + '   '.join(s))
