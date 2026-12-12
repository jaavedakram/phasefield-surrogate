"""Coarse-grid step: (fs, c, orientation) on cells of r fine cells, Dt of 50-100 tau0.

What is learned is a small U-Net. What is not learned is built in:

  no nucleation   fs may change only within `reach` cells of existing solid, so noise
                  in bulk liquid cannot grow a grain
  bounds          fs stays in [0, 1]
  conservation    solute moves by face fluxes, zero at the walls and between two fully
                  solid cells: the total is conserved to rounding, whatever the net says
  positivity      (limit=True) no cell gives away more solute than it holds, so c >= 0
  orientation     inherited from oriented neighbours when a cell solidifies (common.py)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from common import inherit, FS_MIN


class Res(nn.Module):
    """Two plain 3x3 convolutions, no norm, zero padding."""
    def __init__(self, c):
        super().__init__()
        self.a, self.b = nn.Conv2d(c, c, 3, padding=1), nn.Conv2d(c, c, 3, padding=1)
        nn.init.zeros_(self.b.weight); nn.init.zeros_(self.b.bias)

    def forward(self, x):
        return x + self.b(F.gelu(self.a(x)))


class UNet(nn.Module):
    """One Res block at full resolution, `depth` at half resolution and twice the
    width, one more at full. The walls are replicate-padded once, PAD cells deep,
    instead of in every convolution. Grid sides must be even."""
    PAD = 8

    def __init__(self, width, depth):
        super().__init__()
        self.stem = nn.Conv2d(4, width, 3, padding=1)
        self.e = Res(width)
        self.down = nn.Conv2d(width, 2*width, 2, stride=2)
        self.mid = nn.Sequential(*[Res(2*width) for _ in range(depth)])
        self.up = nn.ConvTranspose2d(2*width, width, 2, stride=2)
        self.d = Res(width)
        self.head = nn.Conv2d(width, 3, 1)
        self.rf = 1 + 2 + 2*(1 + 2*depth) + 2

    def forward(self, x):
        p = self.PAD
        x = self.e(self.stem(F.pad(x, (p, p, p, p), mode='replicate')))
        x = self.d(x + self.up(self.mid(self.down(x))))
        return self.head(x)[:, :, p:-p, p:-p]


class CGStep(nn.Module):
    """tile: run the network in tiles of this many coarse cells (None: whole field). The
    network sees rf = 31 cells at most, so a halo of HALO = 48 cells (> rf/2 + PAD) gives
    the whole-field answer to rounding. Only the network is tiled; the rules run on the
    whole field."""
    HALO = 48

    def __init__(self, width=32, depth=6, s_f=1.0, s_c=1.0, reach=3, limit=False, tile=None):
        super().__init__()
        self.net = UNet(width, depth)
        self.rf = self.net.rf
        self.register_buffer('s', torch.tensor([s_f, s_c]))
        self.reach, self.limit, self.tile = reach, limit, tile
        self.cfg = dict(width=width, depth=depth, reach=reach, limit=limit)

    def run_net(self, x):
        H, W, t, h = *x.shape[-2:], self.tile, self.HALO
        if t is None or (H <= t and W <= t):
            return self.net(x).float()
        out = torch.empty(x.shape[0], 3, H, W, device=x.device)
        for i in range(0, H, t):
            for j in range(0, W, t):
                a, b, c, d = max(0, i - h), min(H, i + t + h), max(0, j - h), min(W, j + t + h)
                y = self.net(x[..., a:b, c:d]).float()
                out[..., i:min(H, i + t), j:min(W, j + t)] = y[..., i - a:i - a + min(t, H - i), j - c:j - c + min(t, W - j)]
        return out

    def forward(self, fs, c, oc, os):
        """One step. Returns fs, c, oc, os at t + Dt."""
        y = self.run_net(torch.stack([2*fs - 1, 2*(1 - c), oc, os], 1))
        fs, c = fs.float(), c.float()
        near = F.max_pool2d((fs > FS_MIN).float()[:, None], 2*self.reach + 1, 1, self.reach)[:, 0]
        fs1 = (fs + self.s[0]*y[:, 0]*near).clamp(0, 1)
        liq = (10*(1 - fs)).clamp(0, 1)                    # 0 only where the cell is all solid
        fx = self.s[1]*y[:, 1, :, :-1]*liq[:, :, :-1]*liq[:, :, 1:]     # face j | j+1, + is towards j+1
        fy = self.s[1]*y[:, 2, :-1, :]*liq[:, :-1, :]*liq[:, 1:, :]     # face i | i+1
        c1 = c - F.pad(fx, (0, 1)) + F.pad(fx, (1, 0)) - F.pad(fy, (0, 0, 0, 1)) + F.pad(fy, (0, 0, 1, 0))
        if self.limit and bool((c1 < 0).any()):      # skipped when no cell goes negative
            # Only where a cell would end below zero: scale its outgoing fluxes so that
            # what it gives is no more than what it holds plus what it receives. A step
            # spans several cells, so solute passing through a cell is left alone.
            # Three passes because cutting one cell's outflow cuts a neighbour's inflow.
            for _ in range(3):
                give = (F.pad(fx.clamp_min(0), (0, 1)) + F.pad((-fx).clamp_min(0), (1, 0))
                        + F.pad(fy.clamp_min(0), (0, 0, 0, 1)) + F.pad((-fy).clamp_min(0), (0, 0, 1, 0)))
                take = (F.pad(fx.clamp_min(0), (1, 0)) + F.pad((-fx).clamp_min(0), (0, 1))
                        + F.pad(fy.clamp_min(0), (0, 0, 1, 0)) + F.pad((-fy).clamp_min(0), (0, 0, 0, 1)))
                a = ((c.clamp_min(0) + take)/(give + 1e-8)).clamp(max=1).detach()
                fx = fx*torch.where(fx > 0, a[:, :, :-1], a[:, :, 1:])
                fy = fy*torch.where(fy > 0, a[:, :-1, :], a[:, 1:, :])
            c1 = c - F.pad(fx, (0, 1)) + F.pad(fx, (1, 0)) - F.pad(fy, (0, 0, 0, 1)) + F.pad(fy, (0, 0, 1, 0))
        oc, os = inherit(fs1.detach(), oc.float(), os.float())
        return fs1, c1, oc, os


def build(cfg, s_f, s_c, **kw):
    """CGStep from a checkpoint's cfg. Checkpoints made before the ConvNeXt option was
    removed also carry arch ('unet') and k (unused by the U-Net)."""
    cfg = dict(cfg)
    assert cfg.pop('arch', 'unet') == 'unet'
    cfg.pop('k', None)
    return CGStep(**{**cfg, **kw}, s_f=s_f, s_c=s_c)


def load(path, dev='cuda'):
    ck = torch.load(path, map_location=dev, weights_only=False)
    net = build(ck['cfg'], ck['s_f'], ck['s_c']).to(dev)
    net.load_state_dict(ck['state'])
    return net.eval(), ck
