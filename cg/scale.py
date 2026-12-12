"""Surrogate on larger domains: time and GPU memory against domain size.

f models, mixed recipe (one u50f step, then u100f), fp32, limit on, from seeds to 3000 tau0.
Domains of N x N coarse cells (4N x 4N fine), grain density of the g64 test runs (one grain per
~200 x 200 fine cells, i.e. 64 grains per 600 x 600 coarse). The starting state is made the way
testset.py seeds the solver (radius 6 W0 discs, random orientation), coarsened with common.coarsen,
one seed at a time (the whole fine field would not fit for the big domains).

The network is run whole when it fits, else in tiles with a halo (CGStep.tile); tiled and whole
are checked against each other on 600 and 1200 below.

usage (from cg/): uv run python scale.py
"""
import math, sys, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import load
from common import coarsen

HERE = Path(__file__).resolve().parent
OUT = Path(__file__).resolve().parent.parent/'output'; OUT.mkdir(exist_ok=True)
n50, _ = load(HERE/'cg4_u50f.pt'); n100, _ = load(HERE/'cg4_u100f.pt')
n50.limit = n100.limit = True
DX, OM = 0.8, 0.40


def seeds_coarse(Nc, om, rng):
    """Coarse start: liquid at -om, ~64 grains per 600^2 coarse, min spacing 200 fine cells."""
    Nf = 4*Nc
    ng = int(round(64*(Nc/600)**2))
    # jittered grid, one grain per cell of a ng-cell grid: spacing >= ~200 fine like testset's g64
    m = int(round(math.sqrt(ng))); cell = Nf/m
    pos = [(int((a + 0.5)*cell + rng.uniform(-0.25, 0.25)*cell), int((b + 0.5)*cell + rng.uniform(-0.25, 0.25)*cell))
           for a in range(m) for b in range(m)]
    liq = coarsen(*[torch.tensor(v, device='cuda') for v in
                    (np.full((4, 4), -1.0, np.float32), np.full((4, 4), -om, np.float32),
                     np.zeros((4, 4), np.float32), np.zeros((4, 4), np.float32))], 4)[:, 0, 0]
    x = liq[:, None, None].repeat(1, Nc, Nc)
    yy, xx = np.meshgrid(np.arange(48), np.arange(48), indexing='ij')
    for ci, cj in pos:
        a = rng.uniform(0, 90)
        i0, j0 = (ci - 24)//4*4, (cj - 24)//4*4
        r = np.hypot((yy + i0 - ci)*DX, (xx + j0 - cj)*DX)
        phi = np.maximum(-1.0, np.tanh((6.0 - r)/np.sqrt(2.0))).astype(np.float32)
        got = r < 6.0 + 2.0*DX
        c4 = np.where(got, math.cos(4*math.radians(a)), 0).astype(np.float32)
        s4 = np.where(got, math.sin(4*math.radians(a)), 0).astype(np.float32)
        p = coarsen(*[torch.tensor(v, device='cuda') for v in (phi, np.full_like(phi, -om), c4, s4)], 4)
        x[:, i0//4:i0//4 + 12, j0//4:j0//4 + 12] = p
    return x, len(pos)


def rollout(x, tile, nsteps=30):
    """Mixed recipe from x [4, N, N]: one u50f step, then u100f."""
    n50.tile = n100.tile = tile
    fs, c, oc, os = x[None].unbind(1)
    with torch.no_grad():
        for s in range(nsteps):
            fs, c, oc, os = (n50 if s == 0 else n100)(fs, c, oc, os)
    return fs[0], c[0], oc[0], os[0]


if __name__ == '__main__':
    rng = np.random.default_rng(7)
    # 1. tiled = whole, on sizes where the whole field fits
    for Nc in (600, 1200):
        x, ng = seeds_coarse(Nc, OM, rng)
        inp = torch.stack([2*x[0] - 1, 2*(1 - x[1]), x[2], x[3]])[None]
        with torch.no_grad():
            n100.tile = None; whole = n100.run_net(inp)
            n100.tile = 256; til = n100.run_net(inp)
        a = rollout(x, None, 10); b = rollout(x, 256, 10)
        print(f"check {Nc}: one net call max |whole - tiled| {float((whole - til).abs().max()):.2e}; "
              f"after 10 steps fs {float((a[0] - b[0]).abs().max()):.2e}, c {float((a[1] - b[1]).abs().max()):.2e}", flush=True)
        del x, a, b, inp, whole, til; torch.cuda.empty_cache()
    print()
    print(f"{'coarse N':>8} {'fine N':>7} {'grains':>6} {'mode':>10} {'to 3000 tau0':>12} {'per u100 step':>13} {'peak GPU':>9} {'fs end':>7}")
    for Nc, tile in ((600, None), (1200, None), (1200, 512), (2400, 512), (3600, 512), (4800, 512)):
        try:
            x, ng = seeds_coarse(Nc, OM, rng)
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            rollout(x[:, :min(Nc, 600), :min(Nc, 600)].contiguous(), tile, 2)    # warm-up
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t0 = time.perf_counter()
            fs, c, oc, os = rollout(x, tile)
            torch.cuda.synchronize(); w = time.perf_counter() - t0
            mem = torch.cuda.max_memory_allocated()/2**30
            print(f"{Nc:8d} {4*Nc:7d} {ng:6d} {('tiles '+str(tile)) if tile else 'whole':>10} {w:10.1f} s "
                  f"{w/30*1000:10.0f} ms {mem:7.2f} GB {float(fs.mean()):7.4f}", flush=True)
            if Nc == 4800:
                np.savez_compressed(OUT/'scale_4800.npz', fs=fs.half().cpu().numpy(), c=c.cpu().numpy(),
                                    oc=oc.half().cpu().numpy(), os=os.half().cpu().numpy(), omega=OM)
            del x, fs, c, oc, os; torch.cuda.empty_cache()
        except torch.OutOfMemoryError:
            print(f"{Nc:8d} {4*Nc:7d} {'':6} {('tiles '+str(tile)) if tile else 'whole':>10}   out of GPU memory", flush=True)
            torch.cuda.empty_cache()
