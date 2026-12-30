"""A stretched disc carried across the periodic grid by a uniform flow.

Tests that the pressure stays smooth in time as the sharp interface crosses grid cells. The disc has a
uniform internal stretch, so the traction has normal and tangential parts. History columns: t, pressure at
a probe that the interface sweeps over, perturbation kinetic energy, max |u - U|, phi at the probe, elastic
energy. "Noise" is the RMS second time difference of a series relative to its range.
Usage: python benchmarks/iim_moving_disc.py
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sharprmt.mac import poisson_eigs_periodic, lap_eigs_periodic, momentum_predictor_periodic_imex
from sharprmt.functions import (extrapolate_reference_map, advect_reference_map, solid_cauchy_stress,
                             smoothed_heaviside)
from sharprmt.iim import sharp_step_per, solid_side_velocity
from sharprmt.sharp import extend, interior_mask, interface_jumps

U = (0.2, 0.08); NU, RHO, MU_S, STRETCH, R, C0, T_END = 0.05, 1.0, 0.5, 1.15, 0.15, (0.35, 0.45), 1.2
DT_FACTOR = 1.0                     # multiplies the step 0.25 h / |U|
# transport velocity of xi: "grid" or "kink" (sharprmt.iim.solid_side_velocity, as in the other drivers)
XI_VELOCITY = os.environ.get("SHARPRMT_XI_VELOCITY", "kink")
# time scheme: "euler" (first order) or "ars222" (second order, sharprmt.timestep)
TIME_SCHEME = os.environ.get("SHARPRMT_TIME_SCHEME", "euler")


def run(N, fields=False, snap_times=()):
    h = 1.0 / N; xc = (np.arange(N) + 0.5) * h; X, Y = np.meshgrid(xc, xc)
    Xg, Yg = np.meshgrid(np.arange(N) * h, np.arange(N) * h)
    phi0 = lambda a, b: np.hypot(a - C0[0], b - C0[1]) - R
    # affine reference map: the disc is already stretched by STRETCH along x (area preserved)
    X1 = C0[0] + (X - C0[0]) / STRETCH; X2 = C0[1] + (Y - C0[1]) * STRETCH
    phi = phi0(X1, X2); m = (phi <= 0).astype(float)
    X1, X2 = extrapolate_reference_map(X1 * m, X2 * m, phi, h, h, 4)
    u = np.full((N, N), U[0]); v = np.full((N, N), U[1])
    leig = lap_eigs_periodic(N, N, h, h); peig = poisson_eigs_periodic(N, N, h, h)
    dt = DT_FACTOR * 0.25 * h / max(np.hypot(*U), 0.215); nstep = int(round(T_END / dt)); dt = T_END / nstep
    jp_, ip_ = int((C0[1]) / h), int((C0[0] + STRETCH * R + 0.03) / h)       # probe ahead of the disc
    hist = []; snaps = []; sq = list(snap_times)
    G = (np.zeros((N, N)), np.zeros((N, N)))       # jump-corrected pressure gradient (incremental form)
    Jm = J2 = None
    S = None
    if TIME_SCHEME != "euler":
        from sharprmt.timestep import SharpSolver
        assert XI_VELOCITY == "kink", "the shared stepper has the default options only"
        S = SharpSolver(N, N, h, phi0, RHO * NU, RHO, MU_S, bc="periodic", guarded_stress=True)
        st = S.start(np.hstack([u, u[:, :1]]), np.vstack([v, v[:1]]), xi=(X1, X2)); past = [st]
    for k in range(nstep):
        if S is not None:
            st = S.step(st, dt, TIME_SCHEME); past = (past + [st])[-9:]
            u, v, (X1, X2), phi = st.u[:, :-1], st.v[:-1], st.xi, st.geo.phi
            p = S.pressure(st, past[0].u, past[0].v, st.t - past[0].t)      # needed every step: probe signal
        else:
            uc = 0.5 * (u + np.roll(u, -1, 1)); vc = 0.5 * (v + np.roll(v, -1, 0))
            if XI_VELOCITY == "kink" and Jm is not None:
                uc, vc = solid_side_velocity(u, v, phi, Jm, h, J2=J2, periodic=True)
            phi = phi0(X1, X2); m = (phi <= 0).astype(float)
            X1 = advect_reference_map(X1, uc, vc, Xg, Yg, dt, h, h) * m
            X2 = advect_reference_map(X2, uc, vc, Xg, Yg, dt, h, h) * m
            X1, X2 = extrapolate_reference_map(X1, X2, phi, h, h, 4)
            phi = phi0(X1, X2)
            sxx, sxy, syy, J = solid_cauchy_stress(X1, X2, h, h, MU_S, 0.0, phi, isochoric=True, detg_clamp=3.0)
            ua, va = momentum_predictor_periodic_imex(u, v, 0.0, h, h, dt, leig)     # explicit advection only
            # stress of the cells whose 5-point stencil is solid, extended so that it is known at the interface
            S1, S2, S3 = extend([sxx, sxy, syy], interior_mask(phi <= 0), h)
            Jm, fb, J2 = interface_jumps(phi, S1, S2, S3, RHO * NU, h)
            kw = dict(f_u=fb[0], f_v=fb[1], J2=J2)
            if k == 0:      # initialise the stored pressure gradient
                for _ in range(3):
                    _, _, _, G = sharp_step_per(ua, va, h, h, dt, NU, RHO, leig, peig, phi, Jm, G_old=G, **kw)
            u, v, p, G = sharp_step_per(ua, va, h, h, dt, NU, RHO, leig, peig, phi, Jm, G_old=G, **kw)
        hist.append(((k + 1) * dt, p[jp_, ip_] - p.mean(), 0.5 * np.mean((u - U[0]) ** 2 + (v - U[1]) ** 2),
                     max(np.abs(u - U[0]).max(), np.abs(v - U[1]).max()), float(phi[jp_, ip_]),
                     elastic_energy(X1, X2, phi, h)))
        while sq and (k + 1) * dt >= sq[0] - 1e-12:
            ucs = 0.5 * (u + np.roll(u, -1, 1)); vcs = 0.5 * (v + np.roll(v, -1, 0))
            snaps.append(dict(t=sq.pop(0), uc=ucs - U[0], vc=vcs - U[1], p=p - p.mean(), phi=phi0(X1, X2)))
        if not np.all(np.isfinite(u)):
            break
    if snap_times:
        return np.array(hist), snaps
    if not fields:
        return np.array(hist)
    # end-of-run fields for convergence studies (cell-centred speed components, pressure, level set,
    # disc centroid with the smooth weight, stored elastic energy of the disc)
    uc = 0.5 * (u + np.roll(u, -1, 1)); vc = 0.5 * (v + np.roll(v, -1, 0))
    phi = phi0(X1, X2); w = 1 - smoothed_heaviside(phi, 2 * h)
    g11 = (np.roll(X1, -1, 1) - np.roll(X1, 1, 1)) / (2 * h); g12 = (np.roll(X1, -1, 0) - np.roll(X1, 1, 0)) / (2 * h)
    g21 = (np.roll(X2, -1, 1) - np.roll(X2, 1, 1)) / (2 * h); g22 = (np.roll(X2, -1, 0) - np.roll(X2, 1, 0)) / (2 * h)
    dG = g11 * g22 - g12 * g21; ins = (phi <= 0) & (dG > 0)
    Wsm = elastic_energy(X1, X2, phi, h)
    return np.array(hist), dict(uc=uc - U[0], vc=vc - U[1], p=p - p.mean(), phi=phi,
                                cx=float((w * X).sum() / w.sum()), cy=float((w * Y).sum() / w.sum()), W=Wsm)


def elastic_energy(X1, X2, phi, h):
    """Stored elastic energy of the disc, W = (mu_s/2) int (tr b - 2 - ln det b), b = F F^T from
    the reference map, with the smooth solid weight 1 - H. The ln det b term makes the integrand non-negative and second order in the error of
    det F; without it a 1e-4 error in det F is a first-order, sign-indefinite contribution that
    swamps the energy once the disc has relaxed."""
    g11 = (np.roll(X1, -1, 1) - np.roll(X1, 1, 1)) / (2 * h); g12 = (np.roll(X1, -1, 0) - np.roll(X1, 1, 0)) / (2 * h)
    g21 = (np.roll(X2, -1, 1) - np.roll(X2, 1, 1)) / (2 * h); g22 = (np.roll(X2, -1, 0) - np.roll(X2, 1, 0)) / (2 * h)
    dG = g11 * g22 - g12 * g21; ok = (phi < 2 * h) & (dG > 0)
    trb = np.where(ok, (g11 ** 2 + g12 ** 2 + g21 ** 2 + g22 ** 2) / np.where(ok, dG, 1.0) ** 2, 2.0)
    w = 1 - smoothed_heaviside(phi, 2 * h)
    lndetb = np.where(ok, -2.0 * np.log(np.where(ok, dG, 1.0)), 0.0)
    return float(0.5 * MU_S * np.sum(w * (trb - 2.0 - lndetb)) * h * h)


def noise(y):
    d2 = np.diff(y, 2); return float(np.sqrt(np.mean(d2 ** 2)) / (np.ptp(y) + 1e-300))


def main():
    for N in (64, 128):
        hh = run(N)
        print(f"N={N:4d} t_end {hh[-1,0]:.2f}  probe p: range {np.ptp(hh[:,1]):.3f} noise {noise(hh[:,1]):.2e}"
              f" | perturbation KE: final {hh[-1,2]:.2e} noise {noise(hh[:,2]):.2e} | max|u-U| {hh[:,3].max():.2e}", flush=True)


if __name__ == "__main__":
    main()
