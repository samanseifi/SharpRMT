"""Staggered (Marker-and-Cell) operators and projection.

Layout for Nx x Ny cells on [0,Lx] x [0,Ly], dx=Lx/Nx, dy=Ly/Ny:

    p : (Ny, Nx)      cell centres,  xc_i=(i+0.5)dx,  yc_j=(j+0.5)dy
    u : (Ny, Nx+1)    x-faces,       x_i = i dx,      yc_j
    v : (Ny+1, Nx)    y-faces,       xc_i,            y_j = j dy

u[:,0]/u[:,Nx] and v[0,:]/v[Ny,:] are the domain-boundary (wall) faces.

The discrete divergence (cell centres), pressure gradient (to faces) and Laplacian
(div of grad) are consistent by construction, so the projection is exact: the
projected velocity is divergence-free to machine precision (no checkerboard, no
Rhie-Chow needed).
"""

import numpy as np
from scipy.fft import dctn, idctn


def divergence(u, v, dx, dy):
    """Cell-centred divergence of a staggered velocity. u:(Ny,Nx+1), v:(Ny+1,Nx)
    -> (Ny, Nx)."""
    return (u[:, 1:] - u[:, :-1]) / dx + (v[1:, :] - v[:-1, :]) / dy


def cell_velocity_gradient(u, v, dx, dy, periodic=False):
    """Velocity gradient L = grad(u) at the cell centres, for the log-conformation stretch.

    The diagonal entries are the compact MAC differences (u[i+1/2]-u[i-1/2])/dx and
    (v[j+1/2]-v[j-1/2])/dy, so tr(L) equals the discrete MAC divergence exactly -- zero to
    round-off after the projection. This matters because d(ln det b_e)/dt = 2 tr(L): central
    differences of cell-averaged velocities have a trace that is O(1) where the velocity gradient
    jumps, and det(b_e) would drift. The off-diagonal entries are central differences of the cell-averaged
    velocities.

    walled  : u (Ny, Nx+1), v (Ny+1, Nx)   periodic : u, v (Ny, Nx), face i left/below cell i.
    Returns L11 = du/dx, L12 = du/dy, L21 = dv/dx, L22 = dv/dy, each (Ny, Nx)."""
    if periodic:
        L11 = (np.roll(u, -1, 1) - u) / dx
        L22 = (np.roll(v, -1, 0) - v) / dy
        u_c = 0.5 * (u + np.roll(u, -1, 1)); v_c = 0.5 * (v + np.roll(v, -1, 0))
        L12 = (np.roll(u_c, -1, 0) - np.roll(u_c, 1, 0)) / (2 * dy)
        L21 = (np.roll(v_c, -1, 1) - np.roll(v_c, 1, 1)) / (2 * dx)
        return L11, L12, L21, L22
    from sharprmt.utils import grad_central_x_2nd, grad_central_y_2nd
    L11 = (u[:, 1:] - u[:, :-1]) / dx
    L22 = (v[1:, :] - v[:-1, :]) / dy
    u_c = 0.5 * (u[:, :-1] + u[:, 1:]); v_c = 0.5 * (v[:-1, :] + v[1:, :])
    return L11, grad_central_y_2nd(u_c, dy), grad_central_x_2nd(v_c, dx), L22


def solid_force_faces(Sxx, Sxy, Syy, dx, dy, periodic=False):
    """Divergence of a cell-centred stress, evaluated compactly on the MAC faces.

      f_u at x-face (j, i-1/2) = (Sxx[j,i] - Sxx[j,i-1])/dx + (Sxy_n[j+1,i] - Sxy_n[j,i])/dy
      f_v at y-face (j-1/2, i) = (Syy[j,i] - Syy[j-1,i])/dy + (Sxy_n[j,i+1] - Sxy_n[j,i])/dx

    with Sxy_n the shear stress averaged to the cell corners. For an isotropic stress s*I this is
    exactly the MAC pressure gradient of s, so the projection absorbs it to round-off; the former
    construction (2dx central differences at the centres, averaged to the faces) is not, and left a
    spurious solenoidal force. Second-order accurate for smooth stress.

    walled  : returns fu (Ny, Nx+1), fv (Ny+1, Nx), zero on the boundary faces.
    periodic: returns fu, fv (Ny, Nx), face i left of / face j below cell (j, i)."""
    if periodic:
        Sn = 0.25 * (Sxy + np.roll(Sxy, 1, 0) + np.roll(Sxy, 1, 1) + np.roll(np.roll(Sxy, 1, 0), 1, 1))
        fu = (Sxx - np.roll(Sxx, 1, 1)) / dx + (np.roll(Sn, -1, 0) - Sn) / dy
        fv = (Syy - np.roll(Syy, 1, 0)) / dy + (np.roll(Sn, -1, 1) - Sn) / dx
        return fu, fv
    Ny, Nx = Sxx.shape
    P = np.pad(Sxy, 1, mode="edge")                        # zero-gradient at the walls
    Sn = 0.25 * (P[:-1, :-1] + P[1:, :-1] + P[:-1, 1:] + P[1:, 1:])   # corners (Ny+1, Nx+1)
    fu = np.zeros((Ny, Nx + 1)); fv = np.zeros((Ny + 1, Nx))
    fu[:, 1:-1] = (Sxx[:, 1:] - Sxx[:, :-1]) / dx + (Sn[1:, 1:-1] - Sn[:-1, 1:-1]) / dy
    fv[1:-1, :] = (Syy[1:, :] - Syy[:-1, :]) / dy + (Sn[1:-1, 1:] - Sn[1:-1, :-1]) / dx
    return fu, fv


def gradient_p_u(p, dx):
    """d p/dx at u-faces. p:(Ny,Nx) -> (Ny,Nx+1). Wall faces (i=0,Nx) are 0
    (no pressure correction of the zero wall-normal velocity)."""
    Ny, Nx = p.shape
    g = np.zeros((Ny, Nx + 1))
    g[:, 1:-1] = (p[:, 1:] - p[:, :-1]) / dx
    return g


def gradient_p_v(p, dy):
    """d p/dy at v-faces. p:(Ny,Nx) -> (Ny+1,Nx). Wall faces (j=0,Ny) are 0."""
    Ny, Nx = p.shape
    g = np.zeros((Ny + 1, Nx))
    g[1:-1, :] = (p[1:, :] - p[:-1, :]) / dy
    return g


def poisson_eigs_neumann(Nx, Ny, dx, dy):
    """Eigenvalues of the cell-centred Neumann Laplacian (dp/dn=0 at the walls),
    diagonalised by DCT-II.  lambda_k = -2(1-cos(pi k/N))/h^2.  The (0,0) constant
    mode is pinned to 1 (handled in the solve)."""
    kx = np.arange(Nx)
    ky = np.arange(Ny)
    lx = -2.0 * (1.0 - np.cos(np.pi * kx / Nx)) / dx**2
    ly = -2.0 * (1.0 - np.cos(np.pi * ky / Ny)) / dy**2
    eig = lx[np.newaxis, :] + ly[:, np.newaxis]
    eig = eig.copy()
    eig[0, 0] = 1.0
    return eig


def solve_poisson_neumann(rhs, eig):
    """Solve lap(p) = rhs with homogeneous-Neumann BC via DCT-II (mean removed)."""
    rhat = dctn(rhs, type=2, norm='ortho')
    phat = rhat / eig
    phat[0, 0] = 0.0
    return idctn(phat, type=2, norm='ortho')


def project(u_star, v_star, dx, dy, dt, rho, eig):
    """Project a staggered velocity onto the divergence-free space.

    Solves lap(phi) = (rho/dt) div(u*) and returns
    (u, v, p) with u = u* - (dt/rho) grad(phi), divergence-free to machine
    precision.  `rho` is a scalar (constant density).
    """
    div = divergence(u_star, v_star, dx, dy)
    rhs = (rho / dt) * div
    rhs = rhs - rhs.mean()                      # enforce solvability (zero mean)
    phi = solve_poisson_neumann(rhs, eig)
    u = u_star - (dt / rho) * gradient_p_u(phi, dx)
    v = v_star - (dt / rho) * gradient_p_v(phi, dy)
    return u, v, phi


# ── Lid-driven cavity: momentum (advection + diffusion) with ghost-cell BCs ───
# Walls: no-slip. Top lid moves at U_lid (tangential to the x-walls... at the top
# y-wall). Normal velocity at every wall is zero (u[:,0]=u[:,-1]=0, v[0,:]=v[-1,:]=0);
# tangential no-slip / lid is imposed via reflected ghost rows/cols.

def _u_ghost_y(u, U_lid, U_bot=0.0):
    """Pad u (Ny,Nx+1) with one ghost row top & bottom enforcing tangential BC:
    bottom wall u=U_bot -> ghost=2*U_bot-u[0]; top wall u=U_lid -> ghost=2*U_lid-u[-1].
    U_bot=0 is the lid-driven cavity; U_bot=-U_lid gives plane counter-shear."""
    Ny, Nxp1 = u.shape
    up = np.empty((Ny + 2, Nxp1))
    up[1:-1, :] = u
    up[0, :] = 2.0 * U_bot - u[0, :]    # bottom wall (u=U_bot)
    up[-1, :] = 2.0 * U_lid - u[-1, :]  # top wall  (u=U_lid)
    return up


def _v_ghost_x(v):
    """Pad v (Ny+1,Nx) with one ghost col left & right enforcing no-slip (v=0)."""
    Nyp1, Nx = v.shape
    vp = np.empty((Nyp1, Nx + 2))
    vp[:, 1:-1] = v
    vp[:, 0] = -v[:, 0]
    vp[:, -1] = -v[:, -1]
    return vp


def _v_at_u(v):
    """Interpolate v (Ny+1,Nx) to the interior u-faces (Ny, Nx-1)."""
    # u-face (i, j) sits between v[j,i-1],v[j,i],v[j+1,i-1],v[j+1,i]
    return 0.25 * (v[:-1, :-1] + v[:-1, 1:] + v[1:, :-1] + v[1:, 1:])


def _u_at_v(u):
    """Interpolate u (Ny,Nx+1) to the interior v-faces (Ny-1, Nx)."""
    return 0.25 * (u[:-1, :-1] + u[:-1, 1:] + u[1:, :-1] + u[1:, 1:])


def _lap_u_lid_hom(u, dx, dy):
    """Homogeneous-BC Laplacian of u (Ny,Nx+1) on the interior faces (Ny,Nx-1):
    no-slip walls u=0 at i=0,Nx and reflect ghosts (U_lid=0) top & bottom."""
    Ny, Nxp1 = u.shape
    up = np.empty((Ny + 2, Nxp1)); up[1:-1] = u; up[0] = -u[0]; up[-1] = -u[-1]
    uc = u[:, 1:-1]
    return ((u[:, 2:] - 2 * uc + u[:, :-2]) / dx**2
            + (up[2:, 1:-1] - 2 * up[1:-1, 1:-1] + up[:-2, 1:-1]) / dy**2)


def _lap_v_lid_hom(v, dx, dy):
    """Homogeneous-BC Laplacian of v (Ny+1,Nx) on the interior faces (Ny-1,Nx):
    no-slip v=0 at j=0,Ny and reflect ghosts left & right."""
    Nyp1, Nx = v.shape
    vp = np.empty((Nyp1, Nx + 2)); vp[:, 1:-1] = v; vp[:, 0] = -v[:, 0]; vp[:, -1] = -v[:, -1]
    vc = v[1:-1, :]
    return ((vp[1:-1, 2:] - 2 * vp[1:-1, 1:-1] + vp[1:-1, :-2]) / dx**2
            + (v[2:, :] - 2 * vc + v[:-2, :]) / dy**2)


# ── Direct Helmholtz solve with no-slip walls ──
# The operator (I - coef Lap) on the staggered grid is diagonal under sine transforms: DST-I in the
# direction where the unknown lies on the walls (u in x, v in y), DST-II where it is cell-centred
# (u in y, v in x). One forward and one inverse transform solve it exactly.
from functools import lru_cache


@lru_cache(maxsize=64)
def _dst_eigs_u(Ny, Nx, dx, dy):
    lx = -2.0 * (1.0 - np.cos(np.pi * (np.arange(Nx - 1) + 1) / Nx)) / dx**2  # DST-I x-faces
    ly = -2.0 * (1.0 - np.cos(np.pi * (np.arange(Ny) + 1) / Ny)) / dy**2      # DST-II y-cells
    return ly[:, None] + lx[None, :]


@lru_cache(maxsize=64)
def _dst_eigs_v(Ny, Nx, dx, dy):
    ly = -2.0 * (1.0 - np.cos(np.pi * (np.arange(Ny - 1) + 1) / Ny)) / dy**2  # DST-I y-faces
    lx = -2.0 * (1.0 - np.cos(np.pi * (np.arange(Nx) + 1) / Nx)) / dx**2      # DST-II x-cells
    return ly[:, None] + lx[None, :]


def _dst_solve_u(rhs, coef, dx, dy):
    """Direct exact solve of (I - coef*Lap_u_hom) x = rhs on interior u-DOFs (Ny,Nx-1)."""
    from scipy.fft import dst, idst
    Ny, Nxm1 = rhs.shape
    eig = _dst_eigs_u(Ny, Nxm1 + 1, dx, dy)
    rhat = dst(dst(rhs, type=2, axis=0, norm='ortho'), type=1, axis=1, norm='ortho')
    xhat = rhat / (1.0 - coef * eig)
    return idst(idst(xhat, type=1, axis=1, norm='ortho'), type=2, axis=0, norm='ortho')


def _dst_solve_v(rhs, coef, dx, dy):
    """Direct exact solve of (I - coef*Lap_v_hom) x = rhs on interior v-DOFs (Ny-1,Nx)."""
    from scipy.fft import dst, idst
    Nym1, Nx = rhs.shape
    eig = _dst_eigs_v(Nym1 + 1, Nx, dx, dy)
    rhat = dst(dst(rhs, type=1, axis=0, norm='ortho'), type=2, axis=1, norm='ortho')
    xhat = rhat / (1.0 - coef * eig)
    return idst(idst(xhat, type=2, axis=1, norm='ortho'), type=1, axis=0, norm='ortho')


def momentum_predictor_lid_imex(u, v, nu, dx, dy, dt, U_lid, U_bot=0.0):
    """Predictor for the box with a moving lid: explicit central advection and implicit (backward-Euler)
    viscosity, solved directly by sine transforms. nu = 0 gives the advection alone. Returns u*, v*."""
    Ny, Nxp1 = u.shape; Nx = Nxp1 - 1
    up = _u_ghost_y(u, U_lid, U_bot); vp = _v_ghost_x(v)
    coef = dt * nu

    uc = u[:, 1:-1]
    dudx = (u[:, 2:] - u[:, :-2]) / (2 * dx)
    dudy = (up[2:, 1:-1] - up[:-2, 1:-1]) / (2 * dy)
    v_u = _v_at_u(v)
    rhs_u = uc + dt * (-(uc * dudx + v_u * dudy))
    rhs_u[-1, :] += coef * (2.0 * U_lid / dy**2)           # top-wall inhomogeneity -> RHS
    rhs_u[0, :]  += coef * (2.0 * U_bot / dy**2)           # bottom-wall (counter-shear) -> RHS
    sol_u = _dst_solve_u(rhs_u, coef, dx, dy)
    ustar = u.copy(); ustar[:, 1:-1] = sol_u; ustar[:, 0] = 0.0; ustar[:, -1] = 0.0

    vc = v[1:-1, :]
    dvdy = (v[2:, :] - v[:-2, :]) / (2 * dy)
    dvdx = (vp[1:-1, 2:] - vp[1:-1, :-2]) / (2 * dx)
    u_v = _u_at_v(u)
    rhs_v = vc + dt * (-(u_v * dvdx + vc * dvdy))
    sol_v = _dst_solve_v(rhs_v, coef, dx, dy)
    vstar = v.copy(); vstar[1:-1, :] = sol_v; vstar[0, :] = 0.0; vstar[-1, :] = 0.0
    return ustar, vstar


# ── Semi-Lagrangian momentum advection for the lid cavity ──

def _interp_clamp(f, iq, jq):
    """Cubic interpolation of f at fractional indices (iq,jq), clamping out-of-range
    queries to the edge (mode='nearest'). f[j,i] at index (i,j)."""
    from scipy.ndimage import map_coordinates
    return map_coordinates(f, [jq, iq], order=3, mode="nearest")


def momentum_predictor_lid_semilag(u, v, nu, dx, dy, dt, U_lid, cfl_switch=0.9):
    """Unconditionally-stable lid-cavity predictor with implicit viscosity,
    solved directly by sine transforms. Advection is ADAPTIVE: central
    differencing while BOTH the advective CFL and the forward-Euler/central cell-Reynolds bound
    dt <= 2 nu / |u|^2 are satisfied (accurate), semi-Lagrangian (cubic) backtrace beyond either
    (unconditionally stable, mildly diffusive). The cell-Reynolds guard matters at low viscosity
    / coarse grids, where the advective CFL alone would admit an unstable central branch (central
    FE advection is stabilized by diffusion, not by the CFL). Returns u*, v*."""
    vmax = max(np.max(np.abs(u)), np.max(np.abs(v)))
    cfl = dt * vmax / min(dx, dy)
    cell_re = dt * vmax * vmax / (2.0 * nu) if nu > 0.0 else np.inf
    if cfl <= cfl_switch and cell_re <= 1.0:
        return momentum_predictor_lid_imex(u, v, nu, dx, dy, dt, U_lid)
    Ny, Nxp1 = u.shape; Nx = Nxp1 - 1
    up = _u_ghost_y(u, U_lid)                   # (Ny+2, Nx+1): rows at y=(r-0.5)dy
    vp = _v_ghost_x(v)                          # (Ny+1, Nx+2): cols at x=(c-0.5)dx

    # --- SL backtrace of interior u-faces (i=1..Nx-1) ---
    Ii, Jj = np.meshgrid(np.arange(1, Nx), np.arange(Ny))     # (Ny, Nx-1)
    xf = Ii * dx; yf = (Jj + 0.5) * dy
    velx = u[:, 1:-1]; vely = _v_at_u(v)
    xm = xf - 0.5 * dt * velx; ym = yf - 0.5 * dt * vely
    vxm = _interp_clamp(u, xm / dx, ym / dy)                  # u grid: x=i dx, y=(j+.5)dy
    vym = _interp_clamp(vp, xm / dx + 0.5, ym / dy - 0.0)     # v grid via padded cols
    xd = xf - dt * vxm; yd = yf - dt * vym
    u_adv = np.zeros_like(u)
    u_adv[:, 1:-1] = _interp_clamp(up, xd / dx, yd / dy + 0.5)  # up rows at y=(r-.5)dy
    u_adv[:, 0] = 0.0; u_adv[:, -1] = 0.0

    # --- SL backtrace of interior v-faces (j=1..Ny-1) ---
    Iv, Jv = np.meshgrid(np.arange(Nx), np.arange(1, Ny))     # (Ny-1, Nx)
    xfv = (Iv + 0.5) * dx; yfv = Jv * dy
    velxv = _u_at_v(u); velyv = v[1:-1, :]
    xmv = xfv - 0.5 * dt * velxv; ymv = yfv - 0.5 * dt * velyv
    vxmv = _interp_clamp(up, xmv / dx, ymv / dy + 0.5)
    vymv = _interp_clamp(v, xmv / dx - 0.5, ymv / dy)          # v grid: x=(i+.5)dx, y=j dy
    xdv = xfv - dt * vxmv; ydv = yfv - dt * vymv
    v_adv = np.zeros_like(v)
    v_adv[1:-1, :] = _interp_clamp(vp, xdv / dx + 0.5, ydv / dy)
    v_adv[0, :] = 0.0; v_adv[-1, :] = 0.0

    # --- implicit viscosity on the advected field ---
    coef = dt * nu
    uc = u_adv[:, 1:-1]
    rhs_u = uc.copy()
    rhs_u[-1, :] += coef * (2.0 * U_lid / dy**2)
    sol_u = _dst_solve_u(rhs_u, coef, dx, dy)
    ustar = u.copy(); ustar[:, 1:-1] = sol_u; ustar[:, 0] = 0.0; ustar[:, -1] = 0.0

    vc = v_adv[1:-1, :]
    rhs_v = vc.copy()
    sol_v = _dst_solve_v(rhs_v, coef, dx, dy)
    vstar = v.copy(); vstar[1:-1, :] = sol_v; vstar[0, :] = 0.0; vstar[-1, :] = 0.0
    return ustar, vstar


# ── Periodic grid ──
# u, v both (Ny, Nx): u at x-faces (i dx, (j+.5) dy), v at y-faces ((i+.5) dx, j dy), p at centres.

def divergence_per(u, v, dx, dy):
    return (np.roll(u, -1, 1) - u) / dx + (np.roll(v, -1, 0) - v) / dy


def grad_p_u_per(p, dx):
    return (p - np.roll(p, 1, 1)) / dx           # d/dx to x-face


def grad_p_v_per(p, dy):
    return (p - np.roll(p, 1, 0)) / dy           # d/dy to y-face


def poisson_eigs_periodic(Nx, Ny, dx, dy):
    kx = np.arange(Nx); ky = np.arange(Ny)
    lx = -4.0 * np.sin(np.pi * kx / Nx) ** 2 / dx**2
    ly = -4.0 * np.sin(np.pi * ky / Ny) ** 2 / dy**2
    eig = lx[np.newaxis, :] + ly[:, np.newaxis]
    eig = eig.copy(); eig[0, 0] = 1.0
    return eig


def solve_poisson_periodic(rhs, eig):
    rhat = np.fft.fft2(rhs)
    phat = rhat / eig; phat[0, 0] = 0.0
    return np.real(np.fft.ifft2(phat))


def project_per(u_star, v_star, dx, dy, dt, rho, eig):
    div = divergence_per(u_star, v_star, dx, dy)
    phi = solve_poisson_periodic((rho / dt) * div, eig)
    return (u_star - (dt / rho) * grad_p_u_per(phi, dx),
            v_star - (dt / rho) * grad_p_v_per(phi, dy), phi)


def _v_at_u_per(v):
    return 0.25 * (v + np.roll(v, 1, 1) + np.roll(v, -1, 0)
                   + np.roll(np.roll(v, -1, 0), 1, 1))


def _u_at_v_per(u):
    return 0.25 * (u + np.roll(u, -1, 1) + np.roll(u, 1, 0)
                   + np.roll(np.roll(u, 1, 0), -1, 1))


# ── Implicit viscosity, periodic ──
# (I - dt nu Lap) is diagonal under the FFT of the pressure solve, so implicit viscosity costs one more
# transform solve per velocity component and removes the viscous limit on dt.

def lap_eigs_periodic(Nx, Ny, dx, dy):
    """Eigenvalues of the periodic discrete Laplacian (the np.roll 3-point stencil),
    diagonalised by the FFT.  lambda_k = -4 sin^2(pi k/N)/h^2 <= 0.  NOT pinned: the
    k=0 mode is the true eigenvalue 0, and the Helmholtz symbol (1 - coef*lambda) = 1
    there, so it is invertible without a pin (unlike the pure-Poisson solve)."""
    kx = np.arange(Nx); ky = np.arange(Ny)
    lx = -4.0 * np.sin(np.pi * kx / Nx) ** 2 / dx**2
    ly = -4.0 * np.sin(np.pi * ky / Ny) ** 2 / dy**2
    return lx[np.newaxis, :] + ly[:, np.newaxis]


def solve_helmholtz_periodic(rhs, lap_eig, coef):
    """Solve (I - coef*Laplacian) x = rhs on the periodic grid via FFT.
    coef = dt*nu >= 0, so the symbol (1 - coef*lap_eig) >= 1 -> unconditionally
    invertible and unconditionally stable (backward Euler on the diffusion term)."""
    rhat = np.fft.fft2(rhs)
    xhat = rhat / (1.0 - coef * lap_eig)
    return np.real(np.fft.ifft2(xhat))


def momentum_predictor_periodic_imex(u, v, nu, dx, dy, dt, lap_eig):
    """IMEX predictor on the periodic staggered grid: explicit central advection,
    implicit (backward-Euler) viscous diffusion.  Solves

        (I - dt*nu*Laplacian) u* = u - dt*(u.grad)u

    per velocity component, removing the viscous CFL (dt < dx^2/4nu).  dt is then
    limited only by advection.  `lap_eig` from lap_eigs_periodic(Nx,Ny,dx,dy)."""
    # explicit advection (same central stencil as the explicit predictor)
    dudx = (np.roll(u, -1, 1) - np.roll(u, 1, 1)) / (2 * dx)
    dudy = (np.roll(u, -1, 0) - np.roll(u, 1, 0)) / (2 * dy)
    adv_u = u * dudx + _v_at_u_per(v) * dudy

    dvdx = (np.roll(v, -1, 1) - np.roll(v, 1, 1)) / (2 * dx)
    dvdy = (np.roll(v, -1, 0) - np.roll(v, 1, 0)) / (2 * dy)
    adv_v = _u_at_v_per(u) * dvdx + v * dvdy

    ustar = solve_helmholtz_periodic(u - dt * adv_u, lap_eig, dt * nu)
    vstar = solve_helmholtz_periodic(v - dt * adv_v, lap_eig, dt * nu)
    return ustar, vstar


# ── Free-slip box momentum (for the disc-in-Taylor-Green benchmark) ──────────
# Normal velocity zero at walls; tangential free (zero normal-gradient ghosts).

def momentum_predictor_freeslip(u, v, nu, dx, dy, dt):
    """Explicit predictor (central advection + diffusion) on a free-slip box. Returns u*, v* with the
    normal wall faces zeroed."""
    Ny, Nxp1 = u.shape
    # free-slip tangential ghosts: mirror (+interior)
    up = np.empty((Ny + 2, Nxp1)); up[1:-1] = u; up[0] = u[0]; up[-1] = u[-1]
    Nyp1, Nx = v.shape
    vp = np.empty((Nyp1, Nx + 2)); vp[:, 1:-1] = v; vp[:, 0] = v[:, 0]; vp[:, -1] = v[:, -1]

    uc = u[:, 1:-1]
    dudx = (u[:, 2:] - u[:, :-2]) / (2 * dx)
    dudy = (up[2:, 1:-1] - up[:-2, 1:-1]) / (2 * dy)
    lapu = ((u[:, 2:] - 2 * uc + u[:, :-2]) / dx**2
            + (up[2:, 1:-1] - 2 * up[1:-1, 1:-1] + up[:-2, 1:-1]) / dy**2)
    v_u = _v_at_u(v)
    rhs_u = -(uc * dudx + v_u * dudy) + nu * lapu
    ustar = u.copy(); ustar[:, 1:-1] = uc + dt * rhs_u
    ustar[:, 0] = 0.0; ustar[:, -1] = 0.0

    vc = v[1:-1, :]
    dvdy = (v[2:, :] - v[:-2, :]) / (2 * dy)
    dvdx = (vp[1:-1, 2:] - vp[1:-1, :-2]) / (2 * dx)
    lapv = ((vp[1:-1, 2:] - 2 * vp[1:-1, 1:-1] + vp[1:-1, :-2]) / dx**2
            + (v[2:, :] - 2 * vc + v[:-2, :]) / dy**2)
    u_v = _u_at_v(u)
    rhs_v = -(u_v * dvdx + vc * dvdy) + nu * lapv
    vstar = v.copy(); vstar[1:-1, :] = vc + dt * rhs_v
    vstar[0, :] = 0.0; vstar[-1, :] = 0.0
    return ustar, vstar
