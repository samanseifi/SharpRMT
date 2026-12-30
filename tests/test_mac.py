"""MAC staggered operators + projection: consistency and exactness.

The headline property: the discrete
divergence, pressure gradient and Laplacian are consistent, so the projection
makes the velocity divergence-free to machine precision.
"""
import numpy as np
import pytest

from sharprmt.mac import (
    divergence, gradient_p_u, gradient_p_v,
    poisson_eigs_neumann, solve_poisson_neumann, project,
)

from helpers import mac_grid


def _centres(Nx, Ny, dx, dy):
    xc = (np.arange(Nx) + 0.5) * dx
    yc = (np.arange(Ny) + 0.5) * dy
    return np.meshgrid(xc, yc)            # (Ny, Nx)


def _u_faces(Nx, Ny, dx, dy):
    xf = np.arange(Nx + 1) * dx
    yc = (np.arange(Ny) + 0.5) * dy
    return np.meshgrid(xf, yc)            # (Ny, Nx+1)


def _v_faces(Nx, Ny, dx, dy):
    xc = (np.arange(Nx) + 0.5) * dx
    yf = np.arange(Ny + 1) * dy
    return np.meshgrid(xc, yf)            # (Ny+1, Nx)


def test_divergence_exact_on_linear():
    Nx, Ny = 16, 20
    dx, dy = mac_grid(Nx, Ny)
    Xu, Yu = _u_faces(Nx, Ny, dx, dy)
    Xv, Yv = _v_faces(Nx, Ny, dx, dy)
    u = 3.0 * Xu + 2.0 * Yu          # du/dx = 3
    v = -1.5 * Xv + 4.0 * Yv         # dv/dy = 4
    div = divergence(u, v, dx, dy)
    assert np.allclose(div, 3.0 + 4.0, atol=1e-10)


def test_divergence_second_order():
    """divergence of a smooth field converges at 2nd order."""
    errs = []
    for N in (24, 48):
        dx, dy = mac_grid(N, N)
        Xu, Yu = _u_faces(N, N, dx, dy)
        Xv, Yv = _v_faces(N, N, dx, dy)
        k = 2 * np.pi
        u = np.sin(k * Xu) * np.cos(k * Yu)
        v = np.cos(k * Xv) * np.sin(k * Yv)
        Xc, Yc = _centres(N, N, dx, dy)
        exact = k * np.cos(k * Xc) * np.cos(k * Yc) + k * np.cos(k * Xc) * np.cos(k * Yc)
        errs.append(np.max(np.abs(divergence(u, v, dx, dy) - exact)))
    order = np.log(errs[0] / errs[1]) / np.log(2)
    assert order > 1.8


def test_div_grad_equals_laplacian_consistency():
    """THE consistency property: div(grad p) computed with the MAC operators
    equals the DCT Neumann Laplacian applied to p (to machine precision). This
    is what makes the projection exact."""
    Nx, Ny = 24, 32
    dx, dy = mac_grid(Nx, Ny)
    rng_x = (np.arange(Nx) + 0.5) / Nx
    rng_y = (np.arange(Ny) + 0.5) / Ny
    Xc, Yc = np.meshgrid(rng_x, rng_y)
    # a Neumann-compatible field (cosines -> zero normal gradient at walls)
    p = np.cos(2 * np.pi * Xc) * np.cos(3 * np.pi * Yc)
    lap_mac = divergence(gradient_p_u(p, dx), gradient_p_v(p, dy), dx, dy)
    # apply the DCT Laplacian: idct( eig * dct(p) )
    from scipy.fft import dctn, idctn
    eig = poisson_eigs_neumann(Nx, Ny, dx, dy)
    eig_true = eig.copy(); eig_true[0, 0] = 0.0
    lap_dct = idctn(eig_true * dctn(p, type=2, norm='ortho'), type=2, norm='ortho')
    assert np.max(np.abs(lap_mac - lap_dct)) < 1e-9


def test_poisson_roundtrip():
    """solve(lap(p)) == p (mean-removed) to machine precision."""
    Nx, Ny = 32, 40
    dx, dy = mac_grid(Nx, Ny)
    rng_x = (np.arange(Nx) + 0.5) / Nx
    rng_y = (np.arange(Ny) + 0.5) / Ny
    Xc, Yc = np.meshgrid(rng_x, rng_y)
    p_true = np.cos(2 * np.pi * Xc) * np.cos(np.pi * Yc) + 0.3 * np.cos(4 * np.pi * Xc)
    lap = divergence(gradient_p_u(p_true, dx), gradient_p_v(p_true, dy), dx, dy)
    eig = poisson_eigs_neumann(Nx, Ny, dx, dy)
    p = solve_poisson_neumann(lap, eig)
    pt = p_true - p_true.mean()
    assert np.max(np.abs(p - pt)) < 1e-10


def test_projection_makes_divergence_machine_zero():
    """THE headline: projecting any (wall-BC) velocity yields machine-zero
    divergence -- exact, unlike the collocated approximate projection."""
    Nx, Ny = 48, 48
    dx, dy = mac_grid(Nx, Ny)
    Xu, Yu = _u_faces(Nx, Ny, dx, dy)
    Xv, Yv = _v_faces(Nx, Ny, dx, dy)
    rng = np.random.default_rng(0)
    u = np.sin(2 * np.pi * Xu) * np.cos(2 * np.pi * Yu) + 0.2 * rng.standard_normal((Ny, Nx + 1))
    v = np.cos(2 * np.pi * Xv) * np.sin(2 * np.pi * Yv) + 0.2 * rng.standard_normal((Ny + 1, Nx))
    # enforce no-penetration at walls
    u[:, 0] = 0.0; u[:, -1] = 0.0
    v[0, :] = 0.0; v[-1, :] = 0.0
    eig = poisson_eigs_neumann(Nx, Ny, dx, dy)
    un, vn, p = project(u, v, dx, dy, dt=0.01, rho=1.0, eig=eig)
    assert np.max(np.abs(divergence(un, vn, dx, dy))) < 1e-11


def test_reference_map_advect_identity_on_index_grid():
    """Reference map advected with zero velocity on the 0-based index grid is the
    identity (machine zero) -- the grid convention the MAC FSI driver relies on."""
    from sharprmt.functions import advect_reference_map
    N = 48
    dx = dy = 1.0 / N
    xc = (np.arange(N) + 0.5) * dx
    Xc, Yc = np.meshgrid(xc, xc)
    Xg, Yg = np.meshgrid(np.arange(N) * dx, np.arange(N) * dy)
    phi = np.sqrt((Xc - 0.5)**2 + (Yc - 0.5)**2) - 0.2
    X1 = Xc.copy()
    z = np.zeros((N, N))
    X1a = advect_reference_map(X1, z, z, Xg, Yg, 1e-3, dx, dy)
    assert np.max(np.abs(X1a - X1)) < 1e-12


def test_faces_to_centres_interpolation_exact_on_linear():
    """0.5*(u[:, :-1]+u[:, 1:]) recovers a linear field at cell centres exactly."""
    N = 32
    dx = 1.0 / N
    xf = np.arange(N + 1) * dx
    u = 2.0 + 3.0 * xf[np.newaxis, :] * np.ones((N, 1))   # linear in x at u-faces
    u_c = 0.5 * (u[:, :-1] + u[:, 1:])
    xc = (np.arange(N) + 0.5) * dx
    assert np.allclose(u_c, 2.0 + 3.0 * xc[np.newaxis, :], atol=1e-12)


def test_helmholtz_periodic_roundtrip():
    """(I - c*L) applied to the FFT Helmholtz solve recovers the rhs to machine
    precision -- the operator that makes implicit viscosity exact."""
    from sharprmt.mac import lap_eigs_periodic, solve_helmholtz_periodic
    N = 32; dx = 2 * np.pi / N
    rng = np.random.default_rng(1)
    rhs = rng.standard_normal((N, N))
    lap_eig = lap_eigs_periodic(N, N, dx, dx)
    c = 0.7
    x = solve_helmholtz_periodic(rhs, lap_eig, c)
    # apply (I - c*L) with the same roll stencil the eigenvalues diagonalise
    lapx = ((np.roll(x, -1, 1) - 2 * x + np.roll(x, 1, 1)) / dx**2
            + (np.roll(x, -1, 0) - 2 * x + np.roll(x, 1, 0)) / dx**2)
    assert np.max(np.abs((x - c * lapx) - rhs)) < 1e-10


def _taylor_green_error(N, nu, T, dt):
    """Maximum error of the decaying periodic Taylor-Green vortex (implicit viscosity), and max |div u|."""
    from sharprmt.mac import (divergence_per, lap_eigs_periodic, momentum_predictor_periodic_imex,
                           poisson_eigs_periodic, project_per)
    h = 2 * np.pi / N; xf = np.arange(N) * h; xc = xf + 0.5 * h
    U = np.outer(np.cos(xc), np.sin(xf)); V = -np.outer(np.sin(xf), np.cos(xc)); u, v = U.copy(), V.copy()
    le, pe = lap_eigs_periodic(N, N, h, h), poisson_eigs_periodic(N, N, h, h)
    n = int(round(T / dt))
    for _ in range(n):
        us, vs = momentum_predictor_periodic_imex(u, v, nu, h, h, dt, le)
        u, v, _ = project_per(us, vs, h, h, dt, 1.0, pe)
    decay = np.exp(-2 * nu * n * dt)
    return max(np.abs(u - U * decay).max(), np.abs(v - V * decay).max()), np.abs(divergence_per(u, v, h, h)).max()


def test_taylor_green_second_order_convergence():
    e32, _ = _taylor_green_error(32, 0.05, 0.1, 2e-4)
    e64, d64 = _taylor_green_error(64, 0.05, 0.1, 2e-4)
    assert np.log2(e32 / e64) > 1.8
    assert d64 < 1e-12


def test_implicit_viscosity_has_no_viscous_step_limit():
    nu = 0.2; dt = 6.0 * (2 * np.pi / 64) ** 2 / (4 * nu)          # six times the explicit limit
    e, d = _taylor_green_error(64, nu, 2.0, dt)
    assert e < 1e-2 and d < 1e-12          # backward Euler: about 5e-3


@pytest.mark.parametrize("periodic", [False, True])
def test_isotropic_stress_is_absorbed_by_the_projection(periodic):
    """The face force of a stress s I is the discrete pressure gradient of s, even where s jumps."""
    from sharprmt.mac import poisson_eigs_periodic, project_per, solid_force_faces
    N = 48; h = 1.0 / N; X, Y = _centres(N, N, h, h); dt = 1e-2
    s = np.where(np.hypot(X - 0.5, Y - 0.45) < 0.2, 1.0 + np.cos(3 * X) * np.sin(2 * Y), 0.0)
    fu, fv = solid_force_faces(s, np.zeros_like(s), s, h, h, periodic=periodic)
    pr, eig = (project_per, poisson_eigs_periodic) if periodic else (project, poisson_eigs_neumann)
    u, v, _ = pr(dt * fu, dt * fv, h, h, dt, 1.0, eig(N, N, h, h))
    assert max(np.abs(u).max(), np.abs(v).max()) < 1e-10


def test_stress_divergence_is_second_order():
    from sharprmt.mac import solid_force_faces
    e = []; k = 2 * np.pi
    for N in (32, 64):
        h = 1.0 / N; X, Y = _centres(N, N, h, h); XU, YU = _u_faces(N, N, h, h)
        fu, _ = solid_force_faces(np.sin(k * X) * np.cos(np.pi * Y), np.cos(k * X) * np.sin(k * Y), X * Y ** 2, h, h)
        exact = k * np.cos(k * XU) * (np.cos(np.pi * YU) + np.cos(k * YU))
        e.append(np.abs(fu - exact)[2:-2, 2:-2].max())
    assert e[0] / e[1] > 3.5
