"""sharprmt.timestep: the first-order mode reproduces the validated drivers, and ARS(2,2,2) is second order."""
import sharp_regression_cases as R                      # sets the paths, clears the SHARPRMT_ switches
import numpy as np
import pytest

from sharprmt.functions import smoothed_heaviside
from sharprmt.timestep import SharpSolver


def layer(N, case, scheme, n, t_end):
    """Oscillating Couette flow of a fluid-solid-fluid layer; returns the x-mean velocity and the exact one."""
    import iim_layer_shear as L
    from sharprmt.sharp import interior_mask
    from sharprmt.viscoelastic import sym_log
    c = L.CASES[case]; mu_s, G, tau = c["mu_s"], c["G"], c["tau"]; om = L.OMEGA
    U, dU = L.exact(mu_s, G, tau); h = 1.0 / N
    phi0 = lambda a, b: np.abs(b - 0.5 * (L.A + L.B)) - 0.5 * (L.B - L.A)
    S = SharpSolver(L.NX, N, h, phi0, L.MU_F, mu_s=mu_s, G=G, tau=tau, bc="channel", advect=False,
                    U_wall=lambda t: L.U0 * np.cos(om * t), spans_x=True, kink_free=False)
    y = S.Yc[:, :1]; col = lambda q: np.tile(q, (1, L.NX)); ins = phi0(0, y) <= 0
    u = np.tile(np.real(U(y)), (1, L.NX + 1)); d0 = np.real(U(y) / (1j * om)); psi = None
    if G > 0:
        gam = dU(y) / (1j * om); q = 1j * om * tau
        g11 = 1.0 + 0.5 * np.abs(gam) ** 2 + np.real(gam ** 2 / (2.0 * (1.0 + 2 * q))); g12 = np.real(-gam / (1.0 + q))
        psi = sym_log(col(np.where(ins, g11, 1.0)), col(np.where(ins, g12, 0.0)), np.ones((N, L.NX)))
        psi = S.extend_fields(list(psi), interior_mask(phi0(S.Xc, S.Yc) <= 0))
    s = S.start(u, np.zeros((N + 1, L.NX)), xi=(S.Xc - d0, S.Yc), psi=psi)
    for _ in range(n):
        s = S.step(s, t_end / n, scheme)
    return s.u[:, :-1].mean(1), np.real(U(y[:, 0]) * np.exp(1j * om * t_end))


def lid(N, fac, t_end, scheme):
    """Centroid of the soft disc in the lid-driven cavity."""
    import iim_lid_disc as L
    h = 1.0 / N; dt = fac * min(0.3 * h, 0.2 * h * h / L.MU_F); n = int(np.ceil(t_end / dt - 1e-9))
    S = SharpSolver(N, N, h, lambda a, b: np.hypot(a - L.X0, b - L.Y0) - L.R, L.MU_F, G=0.1, bc="lid", U_wall=1.0)
    s = S.start(np.zeros((N, N + 1)), np.zeros((N + 1, N)))
    for _ in range(n):
        s = S.step(s, t_end / n, scheme)
    w = 1 - smoothed_heaviside(s.geo.phi, 2 * h)
    return np.array([(w * S.Xc).sum(), (w * S.Yc).sum()]) / w.sum()


@pytest.mark.parametrize("case", ["elastic", "sls"])
def test_euler_reproduces_layer_driver(case):
    import iim_layer_shear as L
    r = R._quiet(L.run, 32, case, periods=0.1)
    assert np.allclose(layer(32, case, "euler", r["steps"], 0.1)[0], r["u"], rtol=0, atol=1e-11)


def test_euler_reproduces_lid_driver():
    import iim_lid_disc as L
    tr = R._quiet(L.run_sharp, 32, 4, t_end=0.2, log_every=1e9)
    assert np.allclose(lid(32, 4, 0.2, "euler"), tr[-1][1:3], rtol=0, atol=1e-11)


def test_euler_reproduces_sls_disc_in_shear():
    import iim_disc_shear as D
    h = R._quiet(D.run, 32, 0.5, G=0.5, tau=1.0, t_end=0.1)
    S = SharpSolver(64, 32, 1 / 32, lambda a, b: np.hypot(a - D.XC, b - D.YC) - D.R, D.MU, mu_s=0.5, G=0.5, tau=1.0,
                    bc="channel", advect=False, U_wall=D.U)
    s = S.start(np.tile(D.GDOT * (S.Yc[:, :1] - 0.5), (1, 65)), np.zeros((33, 64)))
    dt = min(0.25 / 32, 0.4 / 32 / D.U); n = int(np.ceil(0.1 / dt - 1e-9))
    for _ in range(n):
        s = S.step(s, 0.1 / n, "euler")
    assert np.allclose(D.shape(1.0 - smoothed_heaviside(s.geo.phi, 1.5 / 32), S.Xc, S.Yc), h[-1][[1, 2, 4, 5]], rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize("case", ["elastic", "sls"])
def test_ars222_second_order_against_exact_layer(case):
    """Grid and time step refined together, error against the exact solution after a quarter period."""
    e = {}
    for scheme in ("euler", "ars222"):
        e[scheme] = []
        for N in (32, 64, 128):
            u, ue = layer(N, case, scheme, N, 0.25); e[scheme].append(np.sqrt(np.mean((u - ue) ** 2)))
    order = np.log2(e["ars222"][0] / e["ars222"][2]) / 2
    print(case, e, order)
    assert order > 1.8
    assert e["ars222"][2] < 0.5 * e["euler"][2]


def test_ars222_second_order_in_time_on_the_lid_case():
    c = [lid(32, f, 0.4, "ars222") for f in (4, 2, 1)]; b = [lid(32, f, 0.4, "euler") for f in (4, 2)]
    d = [np.hypot(*(a - q)) for a, q in zip(c, c[1:])]
    print(d, np.hypot(*(b[0] - b[1])))
    assert d[0] < 0.2 * np.hypot(*(b[0] - b[1])) and d[0] > 2.5 * d[1]


def test_unknown_scheme_is_refused():
    S = SharpSolver(16, 16, 1 / 16, lambda a, b: np.hypot(a - 0.5, b - 0.5) - 0.2, 0.1, mu_s=1.0)
    with pytest.raises(ValueError):
        S.step(S.start(np.zeros((16, 17)), np.zeros((17, 16))), 1e-3, "rk4")


@pytest.mark.parametrize("scheme", ["euler", "ars222"])
def test_moving_disc_periodic(scheme, monkeypatch):
    """Stretched disc carried across the periodic grid: the shared stepper agrees with the driver."""
    import iim_moving_disc as M
    monkeypatch.setattr(M, "T_END", 0.2)
    ref, fr = R._quiet(M.run, 32, fields=True)
    S = SharpSolver(32, 32, 1 / 32, lambda a, b: np.hypot(a - M.C0[0], b - M.C0[1]) - M.R, M.NU, mu_s=M.MU_S, bc="periodic", guarded_stress=True)
    X1 = M.C0[0] + (S.Xc - M.C0[0]) / M.STRETCH; X2 = M.C0[1] + (S.Yc - M.C0[1]) * M.STRETCH
    s = S.start(np.full((32, 33), M.U[0]), np.full((33, 32), M.U[1]), xi=(X1, X2))
    for _ in range(len(ref)):
        s = S.step(s, 0.2 / len(ref), scheme)
    uc = 0.5 * (s.u[:, :-1] + s.u[:, 1:]) - M.U[0]
    err = np.sqrt(np.mean((uc - fr["uc"]) ** 2)) / np.sqrt(np.mean(fr["uc"] ** 2))
    print(scheme, err)
    assert err < (0.02 if scheme == "euler" else 0.1)


def test_euler_reproduces_low_viscosity_disc():
    """Four-cell vortex disc with the guarded stress, against the driver."""
    import iim_tg_cases as T
    T.CASES["low"] = dict(T.CASES["jain_rm"], t_end=0.05)
    h, _ = R._quiet(T.run, "low", 32); N = 32; k = 2 * np.pi; xf = np.arange(N + 1) / N
    S = SharpSolver(N, N, 1 / N, lambda a, b: np.hypot(a - 0.5, b - 0.5) - 0.2, 1e-3, mu_s=1.0, guarded_stress=True)
    x = S.Xc[0]; u = 0.05 * k * np.outer(np.cos(k * x), np.sin(k * xf)); v = -0.05 * k * np.outer(np.sin(k * xf), np.cos(k * x))
    u[:, [0, -1]] = 0; v[[0, -1]] = 0; s = S.start(u, v)
    for _ in range(len(h)):
        s = S.step(s, 0.05 / len(h), "euler")
    uc = 0.5 * (s.u[:, 1:] + s.u[:, :-1]); vc = 0.5 * (s.v[1:] + s.v[:-1])
    assert np.isclose(0.5 * np.sum(uc ** 2 + vc ** 2) / N ** 2, h[-1][1], rtol=1e-10)
