"""Time integration of the sharp-interface method, shared by the drivers.

`SharpSolver` holds one body in one box and advances it with either scheme:

    "euler"   the first-order step: move the solid with u^n, build the jump conditions, then one
              semi-implicit solve (sharprmt.iim.sharp_step_per) over dt.
    "ars222"  the second-order implicit-explicit Runge-Kutta scheme ARS(2,2,2) of Ascher, Ruuth &
              Spiteri (1997). It consists of two such steps, each with an implicit solve over gamma dt,
              gamma = 1 - 1/sqrt(2), delta = 1 - 1/(2 gamma):

        stage 1   xi_1 = move(xi^n, w^n, gamma dt)
                  r_1  = u^n + gamma dt A(u^n)
                  u_1  = solve(r_1; geometry of xi_1, gamma dt),     I_1 = (u_1 - r_1) / (gamma dt)
        stage 2   xi^{n+1} = move(xi^n, delta w^n + (1 - delta) w_1, dt)
                  r_2  = u^n + dt [delta A(u^n) + (1 - delta) A(u_1) + (1 - gamma) I_1]
                  u^{n+1} = solve(r_2; geometry of xi^{n+1}, gamma dt)

A is the momentum advection, w the velocity that moves the solid (sharprmt.iim.solid_side_velocity) and
I_1 everything the solve adds: viscosity, pressure gradient, solid force and jump corrections. The
solid is moved twice from its position at t^n, so its fields are interpolated once per step. psi moves
and relaxes along with xi. The implicit part is L-stable. The elastic force is explicit, so the
elastic-wave limit on dt remains. The cost is two solves and two solid updates per step.

The pressure of the last solve is only first-order accurate; `SharpSolver.pressure` recovers a
better one from the velocity history when it is needed for output.
"""
from collections import namedtuple
import numpy as np

from sharprmt import refconf as RC
from sharprmt.functions import _cubic_backtrace_rk4, extrapolate_fields, solid_cauchy_stress
from sharprmt.iim import sharp_step_per, solid_side_velocity
from sharprmt.interpolators import bicubic_interpolate
from sharprmt.sharp import NL, interior_mask, interface_jumps
from sharprmt.viscoelastic import sym_exp, sym_log

GAMMA = 1.0 - 1.0 / np.sqrt(2.0)
DELTA = 1.0 - 1.0 / (2.0 * GAMMA)
SCHEMES = ("euler", "ars222")
PAD = 6                                  # periodic padding of the band extension (solid spanning x)

Geometry = namedtuple("Geometry", "phi J force J2")
# u (Ny, Nx+1), v (Ny+1, Nx): face velocities. xi, psi: reference map and log G. grad_p: stored pressure
# gradient. geo: level set and jump conditions of this state. moving: False until the first solve.
State = namedtuple("State", "t u v xi psi p grad_p geo moving")


class SharpSolver:
    """One (visco)elastic body, sigma_s = mu_s dev(F F^T) + G dev(b_e), in a box of Ny x Nx square cells.

    phi0(X, Y): level set of the body in the reference configuration (negative inside).
    bc: "freeslip", "lid" (top wall at U_wall), "channel" (periodic in x, walls at +-U_wall) or "periodic"
    (the band extension does not wrap: the body must stay clear of the box edges).
    U_wall: number, or function of time. advect=False drops the momentum advection.
    spans_x: the solid crosses the periodic x-boundary; its map then grows by Nx h over the period.
    kink_free: move the solid with the solid-side velocity instead of the grid velocity.
    guarded_stress: equilibrium stress from sharprmt.functions.solid_cauchy_stress, which divides F F^T by J and
    limits a degenerate map gradient. Needed at low viscosity on coarse grids."""

    def __init__(self, Nx, Ny, h, phi0, mu_f, rho=1.0, mu_s=0.0, G=0.0, tau=np.inf, bc="freeslip",
                 U_wall=0.0, advect=True, spans_x=False, kink_free=True,
                 guarded_stress=False):
        if bc not in ("freeslip", "lid", "channel", "periodic"):
            raise ValueError(f"unknown bc {bc!r}")
        if bc == "channel" and advect:
            raise NotImplementedError("momentum advection is not available for bc='channel'")
        self.Nx, self.Ny, self.h, self.phi0 = Nx, Ny, h, phi0
        self.mu_f, self.rho, self.mu_s, self.G, self.tau = mu_f, rho, mu_s, G, tau
        self.bc, self.advect, self.spans_x, self.kink_free = bc, advect, spans_x, kink_free
        self.guarded_stress = guarded_stress
        self.U_wall = U_wall if callable(U_wall) else (lambda t: U_wall)
        self.Xc, self.Yc = np.meshgrid((np.arange(Nx) + 0.5) * h, (np.arange(Ny) + 0.5) * h)
        self.Xg, self.Yg = np.meshgrid(np.arange(Nx) * h, np.arange(Ny) * h)
        self.eig = self.lap = None
        if bc == "periodic":
            from sharprmt.mac import poisson_eigs_periodic, lap_eigs_periodic
            self.eig = poisson_eigs_periodic(Nx, Ny, h, h); self.lap = lap_eigs_periodic(Nx, Ny, h, h)
        elif bc != "channel":
            from sharprmt.mac import poisson_eigs_neumann
            self.eig = poisson_eigs_neumann(Nx, Ny, h, h)

    # --- solid ------------------------------------------------------------------------------------
    def _pad(self, q, shift=0.0):
        return np.concatenate([q[:, -PAD:] - shift, q, q[:, :PAD] + shift], axis=1)

    def _extend(self, F, keep):
        """Quadratic band extension of the stacked fields F (n, Ny, Nx) from the cells in `keep`, all
        fields in one pass and only in the box around them (same fit as sharprmt.sharp.extend)."""
        rows = np.flatnonzero(keep.any(1)); cols = np.flatnonzero(keep.any(0)); F = F * keep
        if rows.size == 0:
            return F
        m = NL + 5                                  # band and data window of the fit
        box = (slice(max(rows[0] - m, 0), rows[-1] + m + 1), slice(max(cols[0] - m, 0), cols[-1] + m + 1))
        F[(slice(None),) + box] = extrapolate_fields(np.ascontiguousarray(F[(slice(None),) + box]),
                                                     np.where(keep[box], -1.0, 1.0), NL, 2, 4, 3.0)
        return F

    def extend_map(self, xi, phi):
        # the extension takes the cells phi < 0 as data and sets the others
        keep = phi < 0
        if not self.spans_x:
            return tuple(self._extend(np.stack(xi), keep))
        F = np.stack([self._pad(xi[0], self.Nx * self.h), self._pad(xi[1])])
        return tuple(self._extend(F, self._pad(keep))[:, :, PAD:-PAD])

    def extend_fields(self, fields, keep):
        if not self.spans_x:
            return list(self._extend(np.stack(fields), keep))
        return list(self._extend(np.stack([self._pad(f) for f in fields]), self._pad(keep))[:, :, PAD:-PAD])

    def _advect(self, fields, w, dt, cells):
        """Fields carried for dt by the velocity w (semi-Lagrangian, bicubic), at `cells` only, 0 elsewhere.
        One departure point per cell serves all fields."""
        if not (np.isfinite(w[0]).all() and np.isfinite(w[1]).all()):
            raise FloatingPointError("SharpSolver: non-finite velocity (the simulation diverged)")
        h = self.h
        xb, yb = _cubic_backtrace_rk4(w[0], w[1], self.Xg[cells][None], self.Yg[cells][None], dt, h, h)
        out = []
        for q in fields:                            # two linear ghost layers, as in advect_semilagrangian_cubic_rk4
            qp = np.pad(q, 2, mode="reflect", reflect_type="odd"); a = np.zeros_like(q)
            a[cells] = bicubic_interpolate(qp, xb + 2 * h, yb + 2 * h, h, h, self.Nx + 4, self.Ny + 4)[0]
            out.append(a)
        return out

    def move(self, xi, psi, w, dt):
        """Reference map and psi = log G after moving for dt with the velocity w; psi also relaxes."""
        phi = self.phi0(*xi)
        new = self.extend_map(self._advect(xi, w, dt, phi <= 0), phi)
        if self.G > 0 and np.isfinite(self.tau):
            keep = interior_mask(self.phi0(*new) <= 0)
            c0 = RC.cinv(*xi, self.h)
            if not self.spans_x:                    # the spanning layer is uniform along its motion
                moved = self._advect([*psi, *sym_log(*c0)], w, dt, keep)
                psi, c0 = moved[:3], sym_exp(*moved[3:])
            psi = tuple(self.extend_fields(RC.relax(*psi, c0, RC.cinv(*new, self.h), self.tau, dt), keep))
        return new, psi

    def stress(self, xi, psi, phi):
        """Deviatoric solid stress (sxx, sxy, syy), extended smoothly beyond the solid."""
        z = np.zeros((self.Ny, self.Nx)); S = [z, z, z]
        for modulus, p in ((self.mu_s, (z, z, z)), (self.G, psi)):
            if modulus > 0:
                if self.guarded_stress and p is not psi:
                    b11, b12, b22, _ = solid_cauchy_stress(*xi, self.h, self.h, 1.0, 0.0, phi, isochoric=True, detg_clamp=3.0)
                else:
                    b11, b12, b22 = RC.finger(*p, *xi, self.h)
                m = 0.5 * (b11 + b22)
                S = [S[0] + modulus * (b11 - m), S[1] + modulus * b12, S[2] + modulus * (b22 - m)]
        near = phi < (NL - 1) * self.h
        return [np.where(near, a, 0.0) for a in self.extend_fields(S, interior_mask(phi <= 0))]

    def geometry(self, xi, psi):
        """Level set and everything the solve needs from the solid."""
        phi = self.phi0(*xi)
        J, (fu, fv), J2 = interface_jumps(phi, *self.stress(xi, psi, phi), self.mu_f, self.h)
        if self.bc == "lid":
            fu = fu.copy(); fv = fv.copy(); fu[:, 0] = 0.0; fv[0, :] = 0.0
        return Geometry(phi, J, (fu, fv), J2)

    def transport_velocity(self, u, v, geo=None):
        """Cell velocity that moves the solid; geo = None uses the plain grid velocity."""
        if geo is not None and self.kink_free:
            if self.bc == "periodic":
                return solid_side_velocity(u[:, :-1], v[:-1], geo.phi, geo.J, self.h, J2=geo.J2, periodic=True)
            return solid_side_velocity(u, v, geo.phi, geo.J, self.h, J2=geo.J2)
        return 0.5 * (u[:, :-1] + u[:, 1:]), 0.5 * (v[:-1] + v[1:])

    # --- fluid ------------------------------------------------------------------------------------
    def advection(self, u, v, t, dt):
        """Momentum advection tendency -(u . grad) u on the faces, central differences."""
        if not self.advect:
            return 0.0, 0.0
        from sharprmt.mac import (momentum_predictor_freeslip, momentum_predictor_lid_imex,
                               momentum_predictor_periodic_imex)
        if self.bc == "periodic":
            a, b = momentum_predictor_periodic_imex(u[:, :-1], v[:-1], 0.0, self.h, self.h, dt, self.lap)
            a, b = self._wrap(a, b); return (a - u) / dt, (b - v) / dt
        if self.bc == "lid":
            a, b = momentum_predictor_lid_imex(u, v, 0.0, self.h, self.h, dt, self.U_wall(t))
        else:
            a, b = momentum_predictor_freeslip(u, v, 0.0, self.h, self.h, dt)
        return (a - u) / dt, (b - v) / dt

    @staticmethod
    def _wrap(a, b):
        return np.hstack([a, a[:, :1]]), np.vstack([b, b[:1]])

    def solve(self, ru, rv, geo, grad_p, dt, t):
        """Implicit viscosity and pressure over dt, with the jump conditions; t: time of the wall velocity."""
        a, b, p, grad_p = sharp_step_per(
            ru[:, :-1], rv[:-1], self.h, self.h, dt, self.mu_f / self.rho, self.rho, self.lap, self.eig,
            geo.phi, geo.J, f_u=geo.force[0], f_v=geo.force[1], J2=geo.J2, G_old=grad_p, bc=self.bc,
            U_lid=self.U_wall(t), conserve=self.bc in ("freeslip", "periodic"))
        if self.bc == "periodic":
            return (*self._wrap(a, b), p, grad_p)
        u = np.zeros((self.Ny, self.Nx + 1)); v = np.zeros((self.Ny + 1, self.Nx))
        u[:, :-1] = a; v[:-1] = b; v[0] = 0.0
        if self.bc == "channel":
            u[:, -1] = u[:, 0]
        else:
            u[:, 0] = 0.0
        return u, v, p, grad_p

    # --- time stepping ----------------------------------------------------------------------------
    def start(self, u, v, xi=None, psi=None, t=0.0):
        """Initial state. u, v: face velocities (Ny, Nx+1), (Ny+1, Nx); xi: reference map (default: undeformed)."""
        z = np.zeros((self.Ny, self.Nx)); xi = (self.Xc, self.Yc) if xi is None else xi
        xi = self.extend_map(xi, self.phi0(*xi)); psi = (z, z, z) if psi is None else tuple(psi)
        return State(t, u, v, xi, psi, z, (z, z), self.geometry(xi, psi), False)

    def _initial_pressure(self, s, geo, dt, its=3):
        """Stored pressure gradient of the first step, by repeating the solve."""
        a = self.advection(s.u, s.v, s.t, dt); gp = s.grad_p
        for _ in range(its):
            gp = self.solve(s.u + dt * a[0], s.v + dt * a[1], geo, gp, dt, s.t + dt)[3]
        return gp

    def step(self, s, dt, scheme="ars222"):
        """Advance the state by dt."""
        if scheme == "euler":
            return self._euler(s, dt)
        if scheme == "ars222":
            return self._ars222(s, dt)
        raise ValueError(f"unknown scheme {scheme!r}, expected one of {SCHEMES}")

    def _euler(self, s, dt):
        w = self.transport_velocity(s.u, s.v, s.geo if s.moving else None)
        xi, psi = self.move(s.xi, s.psi, w, dt); geo = self.geometry(xi, psi)
        gp = s.grad_p if s.moving else self._initial_pressure(s, geo, dt)
        a = self.advection(s.u, s.v, s.t, dt)
        u, v, p, gp = self.solve(s.u + dt * a[0], s.v + dt * a[1], geo, gp, dt, s.t + dt)
        return State(s.t + dt, u, v, xi, psi, p, gp, geo, True)

    def _ars222(self, s, dt):
        g, d = GAMMA, DELTA; gdt = g * dt
        gp = s.grad_p if s.moving else self._initial_pressure(s, s.geo, gdt)
        w0 = self.transport_velocity(s.u, s.v, s.geo if s.moving else None)
        a0 = self.advection(s.u, s.v, s.t, dt)
        # stage 1, at t + gamma dt
        geo = self.geometry(*self.move(s.xi, s.psi, w0, gdt))
        ru, rv = s.u + gdt * a0[0], s.v + gdt * a0[1]
        u1, v1, _, gp = self.solve(ru, rv, geo, gp, gdt, s.t + gdt)
        iu, iv = (u1 - ru) / gdt, (v1 - rv) / gdt
        w1 = self.transport_velocity(u1, v1, geo); a1 = self.advection(u1, v1, s.t + gdt, dt)
        # stage 2, at t + dt, from the solid at t
        w = tuple(d * a + (1.0 - d) * b for a, b in zip(w0, w1))
        xi, psi = self.move(s.xi, s.psi, w, dt); geo = self.geometry(xi, psi)
        ru = s.u + dt * (d * a0[0] + (1.0 - d) * a1[0] + (1.0 - g) * iu)
        rv = s.v + dt * (d * a0[1] + (1.0 - d) * a1[1] + (1.0 - g) * iv)
        u, v, p, gp = self.solve(ru, rv, geo, gp, gdt, s.t + dt)
        return State(s.t + dt, u, v, xi, psi, p, gp, geo, True)

    def pressure(self, s, u_back, v_back, interval):
        """Pressure of the state s for output, from the velocity `interval` earlier (several steps).

        One solve over `interval` from (u_back, v_back) with the advection and geometry of s. The
        splitting error of the stored pressure is replaced by the difference of two velocities that
        are both second-order accurate. Defined up to a constant."""
        a = self.advection(s.u, s.v, s.t, interval)
        return self.solve(u_back + interval * a[0], v_back + interval * a[1], s.geo, s.grad_p, interval, s.t)[2]
