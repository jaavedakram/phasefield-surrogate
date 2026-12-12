"""Train the coarse step on whole domains, unrolled.

Every sample is a whole coarse domain (150 x 150 for the 600 grid at r = 4), so the
walls are real and there is no crop edge to mask. The model is run --unroll steps
from a true frame with gradients through all of them and scored against the true
frame after each: what is trained is the rollout, not the single step.

--ckpt wraps each model step in torch.utils.checkpoint: the step's insides are recomputed
in the backward pass instead of stored. Same gradients, more time, far less memory
(unroll 12, batch 8: 0.6 GB instead of > 4 GB). Used for rounds d, e and f.
--init fine-tunes from a checkpoint (its network and scales).

usage (from cg/): uv run python train.py [options]   (build_all.sh has every round's options)
"""
import argparse, time
from pathlib import Path
import numpy as np
import torch
import torch.utils.checkpoint
from model import CGStep, build

HERE = Path(__file__).resolve().parent
P = argparse.ArgumentParser()
P.add_argument('--data', default='../data_cg4')
P.add_argument('--out', default='cg4_d50.pt')
P.add_argument('--stride', type=int, default=5, help='stored frames per step: Dt = stride x 10 tau0')
P.add_argument('--iters', type=int, default=20000)
P.add_argument('--batch', type=int, default=8)
P.add_argument('--unroll', type=int, default=4)
P.add_argument('--warmup', type=int, default=2000, help='iterations of one-step training first')
P.add_argument('--lr', type=float, default=5e-4)
P.add_argument('--width', type=int, default=32)
P.add_argument('--depth', type=int, default=6)
P.add_argument('--reach', type=int, default=3)
P.add_argument('--p0', type=float, default=0.1, help='share of samples that start at the seed frame')
P.add_argument('--holdout', type=float, default=15.0)
P.add_argument('--multi-holdout', type=int, nargs='*', default=[9, 19])
P.add_argument('--init', default='', help='start from this checkpoint (its network and scales): fine-tuning')
P.add_argument('--gapw', type=float, default=0.0,
               help='extra fs-loss weight on cells in a gap between solid (solid within 2 cells both sides)')
P.add_argument('--ckpt', action='store_true', help='gradient checkpointing, for long unrolls on a small GPU')
A = P.parse_args()
dev = 'cuda'
rng = np.random.default_rng(0)
torch.manual_seed(0)

DT = A.stride*10.0
tr, te = [], []
for f in sorted((HERE/A.data).glob('*.npz')):
    d = np.load(f)
    n = f.stem
    if n.startswith(('sparse', 'dense')):
        held = int(n[-2:]) == 19
    elif n.startswith('crowd'):
        held = int(n[-2:]) == 11
    elif n.startswith('rows'):
        held = int(n[-2:]) == 7
    elif bool(d['multi']):
        held = int(n[5:]) in A.multi_holdout
    else:
        held = abs(float(d['theta0']) - A.holdout) < 1e-6
    # fso (fs, oc, os) stays float16 in memory; c is float32
    (te if held else tr).append(dict(fso=torch.tensor(d['fso']), c=torch.tensor(d['c']),
                                     st=int(round(DT/float(d['every'])))))
print(f"{len(tr)} train, {len(te)} held-out runs, {sum(len(r['c']) for r in tr)} frames", flush=True)


def sample(runs, B, K, aug=True):
    """A batch of whole domains of one size; B is for 150 x 150 and shrinks with area."""
    r0 = runs[rng.integers(len(runs))]
    shape = r0['c'].shape[1:]
    same = [r for r in runs if r['c'].shape[1:] == shape]
    out = []
    for _ in range(max(2, round(B*150*150/(shape[0]*shape[1])))):
        r = same[rng.integers(len(same))]
        st = r['st']
        # the first step from the seed is one frame in hundreds: draw it more often
        t = 0 if aug and rng.random() < A.p0 else rng.integers(len(r['c']) - K*st)
        sl = slice(t, t + K*st + 1, st)
        f = r['fso'][sl].float()
        s = torch.stack([f[:, 0], r['c'][sl], f[:, 1], f[:, 2]], 1)     # [K+1, 4, h, w]: fs, c, oc, os
        if aug:
            # rot90 leaves 4*theta unchanged; a mirror negates theta, so os
            s = torch.rot90(s, int(rng.integers(4)), (2, 3))
            if rng.random() < 0.5:
                s = s.flip(3); s = torch.cat([s[:, :3], -s[:, 3:]], 1)
        out.append(s)
    return torch.stack(out).to(dev)


x = sample([r for r in tr if r['c'].shape[1] == 150], 64, 1, False)
s_f = float((x[:, 1, 0] - x[:, 0, 0]).std()); s_c = float((x[:, 1, 1] - x[:, 0, 1]).std())
near = torch.nn.functional.max_pool2d((x[:, 0, 0] > 0.02).float()[:, None], 2*A.reach+1, 1, A.reach)[:, 0]
esc = float(((x[:, 1, 0] > 0.02) & (near == 0)).float().sum()/(x[:, 1, 0] > 0.02).float().sum())
print(f"Dt {A.stride*10} tau0: increment scales fs {s_f:.3e}, c {s_c:.3e}; "
      f"new solid beyond reach {A.reach}: {esc:.2e} of solid cells")
if A.init:
    ck0 = torch.load(HERE/A.init, map_location=dev, weights_only=False)
    assert abs(ck0['Dt'] - DT) < 1e-6, 'checkpoint step differs from --stride'
    s_f, s_c = ck0['s_f'], ck0['s_c']                 # keep the scales the network was built with
    net = build(ck0['cfg'], s_f, s_c, limit=False).to(dev).to(memory_format=torch.channels_last)
    net.load_state_dict(ck0['state'])
    print(f"fine-tuning from {A.init}: {ck0['cfg']}")
else:
    net = CGStep(A.width, A.depth, s_f, s_c, A.reach, limit=False).to(dev).to(memory_format=torch.channels_last)
print(f"{sum(p.numel() for p in net.parameters())} parameters, receptive radius {net.rf} coarse cells")
opt = torch.optim.AdamW(net.parameters(), lr=A.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, A.lr, total_steps=A.iters, pct_start=0.05)
val = [sample(te, A.batch, 8, False) for _ in range(12)]


def gap(T):
    """Cells with fs < 0.5 and solid within 2 cells on both sides along x or y: [B, h, w]."""
    S = T > 0.5
    side = lambda dy, dx: torch.roll(S, (dy, dx), (1, 2)) | torch.roll(S, (2*dy, 2*dx), (1, 2))
    return ~S & ((side(0, 1) & side(0, -1)) | (side(1, 0) & side(-1, 0)))


def loss_of(x, K):
    fs, c, oc, os = x[:, 0].unbind(1)
    tot = 0.0
    for j in range(1, K + 1):
        if A.ckpt and torch.is_grad_enabled():
            fs, c, oc, os = torch.utils.checkpoint.checkpoint(net, fs, c, oc, os, use_reentrant=False)
        else:
            fs, c, oc, os = net(fs, c, oc, os)
        w = 1 + A.gapw*gap(x[:, j, 0]).float() if A.gapw else 1
        tot = tot + (w*((fs - x[:, j, 0])/s_f)**2).mean() + (((c - x[:, j, 1])/s_c)**2).mean()
    return tot/K


best, t0, run = 1e9, time.time(), 0.0
if A.init:                                            # the starting model sets the bar
    with torch.no_grad():
        best = float(np.mean([float(loss_of(b, 8)) for b in val]))
    print(f"start: held-out 8 steps {best:.4f}", flush=True)
for it in range(1, A.iters + 1):
    K = 1 if it <= A.warmup else int(rng.integers(1, A.unroll + 1))
    loss = loss_of(sample(tr, A.batch, K), K)
    if not torch.isfinite(loss):                      # skip a non-finite step
        print(f'iter {it}: non-finite loss, step skipped', flush=True); sched.step(); continue
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step(); sched.step()
    run += float(loss)
    if it % 1000 == 0:
        with torch.no_grad():
            v1 = float(np.mean([float(loss_of(b, 1)) for b in val]))
            v8 = float(np.mean([float(loss_of(b, 8)) for b in val]))
        flag = ''
        ck = dict(state=net.state_dict(), cfg=net.cfg, s_f=s_f, s_c=s_c, Dt=DT,
                  stride=A.stride, data=A.data, holdout=A.holdout, multi_holdout=A.multi_holdout)
        if v8 < best:
            best, flag = v8, '  *'
            torch.save(ck, HERE/A.out)
        print(f"iter {it:6d}  train {run/1000:.4f}  held-out 1 step {v1:.4f}  8 steps {v8:.4f}  "
              f"{time.time()-t0:6.0f}s{flag}", flush=True)
        run = 0.0
torch.save(ck, HERE/A.out.replace('.pt', '_last.pt'))
print(f"best held-out 8-step {best:.4f}, saved {HERE/A.out}")
