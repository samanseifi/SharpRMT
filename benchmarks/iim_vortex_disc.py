"""Convergence case: a soft disc in a Taylor-Green vortex, free-slip box, sharp interface.

R = 0.15 at (0.5, 0.7), mu_f = 0.01, U0 = 0.3, G = 0.1, relaxation time tau (inf: elastic), t_end = 0.6.
The relaxing branch is written in the reference configuration (sharprmt.sharp.gform_update).

Convergence is measured without a reference solution, from differences between N and 2N (fields
restricted by 2x2 averaging), at t_end (`cached`) or over 15 output times (`sampled`). Runs are cached
in outputs/iim_vortex/.
Usage: python benchmarks/iim_vortex_disc.py [N_max=128] [dt_power=1] [tau=inf]
  dt_power 1: dt ~ h; 2: dt ~ h^2 (equal to the default step at N = 32)
"""
import os, sys
import numpy as np
from scipy import ndimage as ndi
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sharprmt.mac import momentum_predictor_freeslip, poisson_eigs_neumann
from sharprmt import refconf as RC
from sharprmt.functions import extrapolate_reference_map, advect_reference_map, smoothed_heaviside
from sharprmt.iim import sharp_step_per
from sharprmt.sharp import NL, gform_update, interface_jumps

P = dict(R=0.15, x0=0.5, y0=0.7, mu_f=0.01, U0=0.3, G=0.1, rho=1.0)
OUT = os.path.join(ROOT, "outputs", "iim_vortex")
# transport velocity of xi, psi: "grid" or "kink" (sharprmt.iim.solid_side_velocity); cached under separate names
XI_VELOCITY = os.environ.get("SHARPRMT_XI_VELOCITY", "kink")
# time scheme: "euler" (first order) or "ars222" (second order, sharprmt.timestep); cached under separate names
TIME_SCHEME = os.environ.get("SHARPRMT_TIME_SCHEME", "euler")


def run_sharp(N, t_end, tau=np.inf, dt_scale=1.0, history=False):
    R, x0, y0, mu_f, U0, G, rho = (P[k] for k in ("R", "x0", "y0", "mu_f", "U0", "G", "rho"))
    h = 1.0 / N; xc = (np.arange(N) + 0.5) * h; Xc, Yc = np.meshgrid(xc, xc)
    Xg, Yg = np.meshgrid(np.arange(N) * h, np.arange(N) * h)
    xf = np.arange(N + 1) * h; Xu, Yu = np.meshgrid(xf, xc); Xv, Yv = np.meshgrid(xc, xf)
    k = np.pi
    u = U0 * k * np.sin(k * Xu) * np.cos(k * Yu); v = -U0 * k * np.cos(k * Xv) * np.sin(k * Yv)
    u[:, 0] = u[:, -1] = 0.0; v[0, :] = v[-1, :] = 0.0
    phi0 = lambda a, b: np.hypot(a - x0, b - y0) - R
    phi = phi0(Xc, Yc); sm = (phi <= 0).astype(float)
    X1, X2 = extrapolate_reference_map(Xc * sm, Yc * sm, phi, h, h, NL)
    p11 = np.zeros((N, N)); p12 = np.zeros((N, N)); p22 = np.zeros((N, N))
    nu = mu_f / rho; eig = poisson_eigs_neumann(N, N, h, h)
    dt0 = min(0.25 * h / (U0 * k), 0.25 * h / np.sqrt(G / rho)) * dt_scale
    nstep = int(np.ceil(t_end / dt0 - 1e-9)); dt = t_end / nstep
    Gp = (np.zeros((N, N)), np.zeros((N, N)))
    hist = []
    S = None
    if TIME_SCHEME != "euler":
        from sharprmt.timestep import SharpSolver
        S = SharpSolver(N, N, h, phi0, mu_f, rho, 0.0, G, tau, bc="freeslip", kink_free=XI_VELOCITY == "kink"); st = S.start(u, v); past = [st]
    for n in range(nstep):
        if S is not None:
            st = S.step(st, dt, TIME_SCHEME); past = (past + [st])[-9:]
            u, v, (X1, X2), (p11, p12, p22), phi, p = st.u, st.v, st.xi, st.psi, st.geo.phi, st.p; un = u
        else:
            uc = 0.5 * (u[:, :-1] + u[:, 1:]); vc = 0.5 * (v[:-1, :] + v[1:, :])
            phi = phi0(X1, X2); sm = (phi <= 0).astype(float); X1o, X2o = X1.copy(), X2.copy()
            if XI_VELOCITY == "kink" and n > 0:        # transport the solid fields with the kink-free velocity
                from sharprmt.iim import solid_side_velocity
                uc, vc = solid_side_velocity(u, v, phi, Jm, h, J2=J2)
            X1 = advect_reference_map(X1, uc, vc, Xg, Yg, dt, h, h) * sm
            X2 = advect_reference_map(X2, uc, vc, Xg, Yg, dt, h, h) * sm
            X1, X2 = extrapolate_reference_map(X1, X2, phi, h, h, NL)
            phi = phi0(X1, X2)
            p11, p12, p22, (b11, b12, b22), _ = gform_update(p11, p12, p22, X1o, X2o, X1, X2, uc, vc, Xg, Yg, dt, h, phi, tau)
            tr = 0.5 * (b11 + b22); near = phi < (NL - 1) * h
            S1 = np.where(near, G * (b11 - tr), 0.0); S2 = np.where(near, G * b12, 0.0); S3 = np.where(near, G * (b22 - tr), 0.0)
            Jm, fb, J2 = interface_jumps(phi, S1, S2, S3, mu_f, h)
            ua, va = momentum_predictor_freeslip(u, v, 0.0, h, h, dt)             # explicit advection only
            kw = dict(f_u=fb[0], f_v=fb[1], J2=J2, bc="freeslip")
            if n == 0:                      # initialise the stored pressure gradient
                for _ in range(3):
                    _, _, _, Gp = sharp_step_per(ua[:, :-1], va[:-1, :], h, h, dt, nu, rho, None, eig, phi, Jm, G_old=Gp, **kw)
            un, vn, p, Gp = sharp_step_per(ua[:, :-1], va[:-1, :], h, h, dt, nu, rho, None, eig, phi, Jm, G_old=Gp, **kw)
            u[:, :-1] = un; v[:-1, :] = vn
        if not np.all(np.isfinite(un)):
            raise FloatingPointError(f"sharp run diverged at step {n}")
        if history:
            hist.append(((n + 1) * dt,) + _energies(u, v, phi, X1, X2, p11, p12, p22, G, h))
    if S is not None:                              # output pressure from the velocity 8 steps back
        p = S.pressure(st, past[0].u, past[0].v, st.t - past[0].t)
    out = _pack(u, v, p, phi, X1, X2, p11, p12, p22, G, h, Xc, Yc)
    if history:
        out["hist"] = np.array(hist)
    return out


def _energies(u, v, phi, X1, X2, p11, p12, p22, G, h):
    uc = 0.5 * (u[:, :-1] + u[:, 1:]); vc = 0.5 * (v[:-1, :] + v[1:, :])
    KE = 0.5 * np.sum(uc ** 2 + vc ** 2) * h * h
    w = 1.0 - smoothed_heaviside(phi, 2 * h)
    b11, b12, b22 = RC.finger(p11, p12, p22, X1, X2, h)
    W = 0.5 * G * np.sum(w * RC.energy_density(b11, b12, b22, w > 0)) * h * h
    return float(KE), float(W)


def _pack(u, v, p, phi, X1, X2, p11, p12, p22, G, h, Xc, Yc):
    uc = 0.5 * (u[:, :-1] + u[:, 1:]); vc = 0.5 * (v[:-1, :] + v[1:, :])
    KE, W = _energies(u, v, phi, X1, X2, p11, p12, p22, G, h)
    w = 1.0 - smoothed_heaviside(phi, 2 * h)
    return dict(speed=np.hypot(uc, vc), uc=uc, vc=vc, p=p - p.mean(), phi=phi, KE=KE, W=W,
                cx=float((w * Xc).sum() / w.sum()), cy=float((w * Yc).sum() / w.sum()))


def cached(N, t_end=0.6, dt_power=1, tau=np.inf):
    os.makedirs(OUT, exist_ok=True)
    tg = "" if np.isinf(tau) else f"_tau{tau:g}"
    xv = "" if XI_VELOCITY == "grid" else f"_{XI_VELOCITY}"
    xv += f"_{TIME_SCHEME}" if TIME_SCHEME != "euler" else ""
    fn = os.path.join(OUT, f"sharp_gform{tg}{xv}_dt{dt_power}_t{t_end:g}_N{N}.npz")
    if os.path.isfile(fn):
        return dict(np.load(fn))
    r = run_sharp(N, t_end, tau=tau, dt_scale=1.0 if dt_power == 1 else 32.0 / N, history=True)
    np.savez(fn, **r); return r


SAMPLES, RECOVERY = np.arange(6, 21) * 0.03, 0.03      # output times; interval of the pressure recovery (fixed in time)


def sampled(N, tau=np.inf, scheme="ars222"):
    """Velocity and output pressure at the times SAMPLES, for time-averaged grid differences: at a single instant
    they depend on where the interface lies in its cells. 80 N/32 steps to t = 0.6, so all grids share the times.
    The recovery interval is the same on every grid; one that shrinks with dt amplifies the velocity's irregularities."""
    from sharprmt.timestep import SharpSolver
    os.makedirs(OUT, exist_ok=True); tg = "" if np.isinf(tau) else f"_tau{tau:g}"
    fn = os.path.join(OUT, f"sampled_{scheme}{tg}_N{N}.npz")
    if os.path.isfile(fn):
        return np.load(fn)
    h = 1.0 / N; k = np.pi; U0 = P["U0"]; xf = np.arange(N + 1) * h; n = 80 * N // 32; dt = 0.6 / n; m = int(round(RECOVERY / dt))
    S = SharpSolver(N, N, h, lambda a, b: np.hypot(a - P["x0"], b - P["y0"]) - P["R"], P["mu_f"], G=P["G"], tau=tau, bc="freeslip")
    x = S.Xc[0]; u = U0 * k * np.outer(np.cos(k * x), np.sin(k * xf)); v = -U0 * k * np.outer(np.sin(k * xf), np.cos(k * x))
    u[:, [0, -1]] = 0.0; v[[0, -1]] = 0.0; s = S.start(u, v); past = [(0.0, u, v)]; out = {}
    for i in range(1, n + 1):
        s = S.step(s, dt, scheme); past = (past + [(s.t, s.u, s.v)])[-(m + 1):]
        j = i // (n // 20)
        if i % (n // 20) == 0 and j >= 6:
            t, a, b = past[0]
            out.update({f"phi_{j}": s.geo.phi, f"uc_{j}": 0.5 * (s.u[:, 1:] + s.u[:, :-1]), f"vc_{j}": 0.5 * (s.v[1:] + s.v[:-1]),
                        f"p_{j}": S.pressure(s, a, b, s.t - t)})
    np.savez(fn, **out); return np.load(fn)


def sampled_differences(NS, tau=np.inf, scheme="ars222"):
    """Successive-grid differences of the sampled fields, root-mean-square over the output times (maximum for
    vel_max). vel_smooth: without the coarse cells whose four fine cells lie on both sides of the interface."""
    F = {N: sampled(N, tau, scheme) for N in NS}; out = {}
    for a, b in zip(NS, NS[1:]):
        R = {}
        for j in range(6, 21):
            fa, fb = ({q: F[N][f"{q}_{j}"] for q in ("phi", "uc", "vc", "p")} for N in (a, b))
            z = dict(KE=0, W=0, cx=0, cy=0); d = differences({**fa, **z}, {**fb, **z}, a)
            dv = np.hypot(fa["uc"] - restrict(fb["uc"]), fa["vc"] - restrict(fb["vc"])); c = restrict((fb["phi"] <= 0) * 1.0)
            one = (c == 0) | (c == 1); d["vel_smooth"] = rms(dv[one]); d["vel_smooth_max"] = float(dv[one].max())
            for q, x in d.items():
                R.setdefault(q, []).append(x)
        for q, x in R.items():
            out.setdefault(q, []).append(max(x) if q.endswith("max") else float(np.sqrt(np.mean(np.square(x)))))
    return {q: np.array(x) for q, x in out.items()}


restrict = lambda f: 0.25 * (f[0::2, 0::2] + f[1::2, 0::2] + f[0::2, 1::2] + f[1::2, 1::2])
rms = lambda a: float(np.sqrt(np.mean(a ** 2)))


def differences(fa, fb, N):
    s = fa["phi"] <= 0
    dist = np.where(s, ndi.distance_transform_edt(s), ndi.distance_transform_edt(~s)) / N
    mb = dist > 0.06; off = dist > 1.5 / N          # bulk; everything except the cells cut by the interface
    # velocity COMPONENTS, not the speed: |u| has a cone point at every stagnation point, where
    # comparing magnitudes between grids gives an O(h) difference that is not an error of the flow
    dv = np.hypot(fa["uc"] - restrict(fb["uc"]), fa["vc"] - restrict(fb["vc"])); pa, pb = fa["p"], restrict(fb["p"])
    dp = (pa - pa[mb].mean()) - (pb - pb[mb].mean())
    # p_off: the pressure away from the cut cells. Over the whole domain two grids' pressures differ at
    # O(h^1/2) in L2 for ANY method with a sharp jump (the jump sits in different cells), so p_L2 says
    # nothing about the accuracy of a sharp scheme.
    return dict(vel_L2=rms(dv), vel_max=float(np.abs(dv).max()), vel_bulk=rms(dv[mb]), p_L2=rms(dp), p_off=rms(dp[off]),
                p_bulk=rms(dp[mb]),
                KE=abs(float(fa["KE"]) - float(fb["KE"])), W=abs(float(fa["W"]) - float(fb["W"])),
                centroid=float(np.hypot(fa["cx"] - fb["cx"], fa["cy"] - fb["cy"])))


def main():
    nmax = int(sys.argv[1]) if len(sys.argv) > 1 else 128
    dtp = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    tau = float(sys.argv[3]) if len(sys.argv) > 3 else np.inf
    NS = [n for n in (32, 64, 128, 256) if n <= nmax]
    F = {N: cached(N, dt_power=dtp, tau=tau) for N in NS}
    D = [differences(F[a], F[2 * a], a) for a in NS[:-1]]
    print(f"dt ~ h^{dtp}: differences " + ", ".join(f"{a}/{2*a}" for a in NS[:-1]))
    for q in D[0]:
        d = [x[q] for x in D]
        print(f"   {q:9s} " + "  ".join(f"{x:.2e}" for x in d) + "   orders "
              + " ".join(f"{np.log2(d[i] / d[i + 1]):.2f}" for i in range(len(d) - 1)), flush=True)


if __name__ == "__main__":
    main()
