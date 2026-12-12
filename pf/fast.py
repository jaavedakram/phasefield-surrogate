"""The MultiGrain solver (phasefield-dendrite) as fused GPU kernels.

FastPF: same equations, same stencils, same explicit Euler step as multigrain.MultiGrain,
but one step is three passes over the grid instead of many separate tensor operations:

  pass 1   a^2 and the anisotropy cross-term vectors from grad(phi)
  pass 2   dphi/dt
  pass 3   dU/dt and both updates
  inherit  orientation for cells that start to solidify (touches few cells)

Out-of-range neighbours read the clamped cell, which is the reference's replicate pad.
The one numerical difference: cos/sin(4 theta) come from the unit normal by the
polynomial identities instead of atan2, so results agree to rounding, not bit for bit.

Precision is fixed per process: init(real='f64' or 'f32') before any solver is made.
"""
import math
import numpy as np
import taichi as ti

A2 = 0.6267
A_T = 1.0/(2.0*math.sqrt(2.0))
_real = None


def init(real='f64'):
    global _real
    _real = real
    ti.init(arch=ti.cuda, default_fp=ti.f64 if real == 'f64' else ti.f32, log_level=ti.WARN)


@ti.data_oriented
class FastPF:
    def __init__(self, n=600, dx=0.8, k=0.113, eps4=0.05, Dtilde=2.0, dt=0.064,
                 assign_phi=-0.90):
        if _real is None:
            init()
        self.n, self.dx, self.k, self.eps4, self.D, self.dt = n, dx, k, eps4, Dtilde, dt
        self.lam = Dtilde/A2
        self.assign_phi = assign_phi
        self.ft = ti.f64 if _real == 'f64' else ti.f32
        f = lambda: ti.field(self.ft, shape=(n, n))
        self.phi, self.U, self.phi_b, self.U_b = f(), f(), f(), f()
        self.a2, self.P, self.Q, self.dphi = f(), f(), f(), f()
        self.c4, self.s4, self.tc, self.ts = f(), f(), f(), f()
        self.got = ti.field(ti.i8, shape=(n, n))
        self.new = ti.field(ti.i8, shape=(n, n))
        self.t, self.steps = 0.0, 0

    # ---- state in and out (numpy, float64) ----------------------------------
    def set(self, phi, U, c4, s4, got):
        np_t = np.float64 if _real == 'f64' else np.float32
        for fld, a in ((self.phi, phi), (self.U, U), (self.c4, c4), (self.s4, s4)):
            fld.from_numpy(np.ascontiguousarray(a, dtype=np_t))
        self.got.from_numpy(np.ascontiguousarray(got, dtype=np.int8))

    def get(self):
        return (self.phi.to_numpy().astype(np.float64), self.U.to_numpy().astype(np.float64),
                self.c4.to_numpy().astype(np.float64), self.s4.to_numpy().astype(np.float64),
                self.got.to_numpy().astype(bool))

    # ---- one cell of each pass ----------------------------------------------
    @ti.func
    def _c1(self, phi: ti.template(), i: ti.i32, j: ti.i32):
        n, eps4 = self.n, self.eps4
        h = 1.0/(2.0*self.dx)
        gx = (phi[i, ti.min(j+1, n-1)] - phi[i, ti.max(j-1, 0)])*h
        gy = (phi[ti.min(i+1, n-1), j] - phi[ti.max(i-1, 0), j])*h
        g2 = gx*gx + gy*gy
        c, s = 1.0, 0.0
        if g2 > 1e-30:
            inv = 1.0/ti.sqrt(g2)
            nx, ny = gx*inv, gy*inv
            c = 1.0 - 8.0*nx*nx*ny*ny
            s = 4.0*nx*ny*(nx*nx - ny*ny)
        a = 1.0 + eps4*(c*self.c4[i, j] + s*self.s4[i, j])
        B = a*(-4.0*eps4*(s*self.c4[i, j] - c*self.s4[i, j]))
        self.a2[i, j] = a*a
        self.P[i, j] = B*gy
        self.Q[i, j] = B*gx

    @ti.func
    def _c2(self, phi: ti.template(), U: ti.template(), i: ti.i32, j: ti.i32):
        n, lam = self.n, self.lam
        h, h2 = 1.0/(2.0*self.dx), 1.0/(self.dx*self.dx)
        im, ip, jm, jp = ti.max(i-1, 0), ti.min(i+1, n-1), ti.max(j-1, 0), ti.min(j+1, n-1)
        p, a = phi[i, j], self.a2[i, j]
        ax = ((a + self.a2[i, jp])*(phi[i, jp] - p) + (a + self.a2[i, jm])*(phi[i, jm] - p)
              + (a + self.a2[ip, j])*(phi[ip, j] - p) + (a + self.a2[im, j])*(phi[im, j] - p))
        dg = ((a + self.a2[ip, jp])*(phi[ip, jp] - p) + (a + self.a2[ip, jm])*(phi[ip, jm] - p)
              + (a + self.a2[im, jp])*(phi[im, jp] - p) + (a + self.a2[im, jm])*(phi[im, jm] - p))
        lap = (ax/3.0 + dg/12.0)*h2          # weights 2/3 and 1/6, times the 1/2 face average
        cross = (-(self.P[i, jp] - self.P[i, jm]) + (self.Q[ip, j] - self.Q[im, j]))*h
        om = 1.0 - p*p
        self.dphi[i, j] = (lap + cross + p*om - lam*om*om*U[i, j])/a

    @ti.func
    def _flux(self, phi: ti.template(), U: ti.template(), i: ti.i32, j: ti.i32):
        """Anti-trapping vector amp*grad(phi)/|grad(phi)| at the (clamped) cell."""
        n = self.n
        h = 1.0/(2.0*self.dx)
        a, b = ti.max(ti.min(i, n-1), 0), ti.max(ti.min(j, n-1), 0)
        gx = (phi[a, ti.min(b+1, n-1)] - phi[a, ti.max(b-1, 0)])*h
        gy = (phi[ti.min(a+1, n-1), b] - phi[ti.max(a-1, 0), b])*h
        amp = A_T*(1.0 + (1.0 - self.k)*U[a, b])*self.dphi[a, b]/(ti.sqrt(gx*gx + gy*gy) + 1e-12)
        return amp*gx, amp*gy

    @ti.func
    def _c3(self, phi: ti.template(), U: ti.template(), i: ti.i32, j: ti.i32):
        """dU/dt at the cell."""
        n, k, D = self.n, self.k, self.D
        h, h2 = 1.0/(2.0*self.dx), 1.0/(self.dx*self.dx)
        im, ip, jm, jp = ti.max(i-1, 0), ti.min(i+1, n-1), ti.max(j-1, 0), ti.min(j+1, n-1)
        p, u, d = phi[i, j], U[i, j], self.dphi[i, j]
        # q = (1-phi)/2, face-averaged: (q + q_nb)/2 = (2 - p - p_nb)/4
        ax = ((2.0 - p - phi[i, jp])*(U[i, jp] - u) + (2.0 - p - phi[i, jm])*(U[i, jm] - u)
              + (2.0 - p - phi[ip, j])*(U[ip, j] - u) + (2.0 - p - phi[im, j])*(U[im, j] - u))
        dg = ((2.0 - p - phi[ip, jp])*(U[ip, jp] - u) + (2.0 - p - phi[ip, jm])*(U[ip, jm] - u)
              + (2.0 - p - phi[im, jp])*(U[im, jp] - u) + (2.0 - p - phi[im, jm])*(U[im, jm] - u))
        diff = D*(ax/6.0 + dg/24.0)*h2
        xr, _a = self._flux(phi, U, i, j+1)
        xl, _b = self._flux(phi, U, i, j-1)
        _c, yd = self._flux(phi, U, i+1, j)
        _d, yu = self._flux(phi, U, i-1, j)
        jat = (xr - xl + yd - yu)*h
        src = (1.0 + (1.0 - k)*u)*0.5*d
        return (diff + jat + src)/((1.0 + k)*0.5 - (1.0 - k)*p*0.5)

    @ti.func
    def _ci(self, phi: ti.template(), i: ti.i32, j: ti.i32):
        n, thr = self.n, self.assign_phi
        ok = 0
        if self.got[i, j] == 0 and phi[i, j] > thr:
            ws, cs, ss = 0.0, 0.0, 0.0
            for di, dj in ti.static(((0, 1), (0, -1), (1, 0), (-1, 0),
                                     (1, 1), (1, -1), (-1, 1), (-1, -1))):
                a, b = ti.max(ti.min(i+di, n-1), 0), ti.max(ti.min(j+dj, n-1), 0)
                if self.got[a, b] != 0:
                    w = (phi[a, b] + 1.0)*0.5
                    ws += w; cs += self.c4[a, b]*w; ss += self.s4[a, b]*w
            if ws > 1e-12:
                c, s = cs/ws, ss/ws
                mag = ti.sqrt(c*c + s*s)
                if mag > 1e-9:
                    c, s = c/mag, s/mag
                self.tc[i, j], self.ts[i, j] = c, s
                ok = 1
        self.new[i, j] = ti.cast(ok, ti.i8)

    @ti.func
    def _cj(self, i: ti.i32, j: ti.i32):
        if self.new[i, j] != 0:
            self.c4[i, j], self.s4[i, j] = self.tc[i, j], self.ts[i, j]
            self.got[i, j] = ti.cast(1, ti.i8)

    # ---- whole-grid kernels ---------------------------------------------------
    @ti.kernel
    def _pass1(self, phi: ti.template()):
        for i, j in phi:
            self._c1(phi, i, j)

    @ti.kernel
    def _pass2(self, phi: ti.template(), U: ti.template()):
        for i, j in phi:
            self._c2(phi, U, i, j)

    @ti.kernel
    def _pass3(self, phi: ti.template(), U: ti.template(), phi_o: ti.template(), U_o: ti.template()):
        dt = self.dt
        for i, j in phi:
            dU = self._c3(phi, U, i, j)
            phi_o[i, j] = phi[i, j] + dt*self.dphi[i, j]
            U_o[i, j] = U[i, j] + dt*dU

    @ti.kernel
    def _inherit_a(self, phi: ti.template()):
        for i, j in phi:
            self._ci(phi, i, j)

    @ti.kernel
    def _inherit_b(self):
        for i, j in self.new:
            self._cj(i, j)

    def step(self, nsub=1):
        for s in range(nsub):
            self._pass1(self.phi)
            self._pass2(self.phi, self.U)
            self._pass3(self.phi, self.U, self.phi_b, self.U_b)
            self.phi, self.phi_b = self.phi_b, self.phi
            self.U, self.U_b = self.U_b, self.U
            self.steps += 1
            self._inherit_a(self.phi)
            self._inherit_b()
        self.t += nsub*self.dt
