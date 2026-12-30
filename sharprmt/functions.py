"""Transport and extension of the solid fields, solid stress, smoothed Heaviside function."""
import numpy as np
from numba import njit, prange

from sharprmt.interpolators import bicubic_interpolate
from sharprmt.utils import fast_solve_3x3


@njit(cache=True)
def extrapolate_fields(F, phi, max_layers, order, rad, wr):
    """Layer-by-layer weighted least-squares extension of the fields F (nf, Ny, Nx) from the cells
    phi < 0. order 1: plane; order 2: quadratic (6 terms) when enough data, else plane.
    rad: half-width of the data window in cells; wr: Gaussian weight radius in cells."""
    nf, Ny, Nx = F.shape
    E = F.copy(); known = phi < 0
    for layer in range(max_layers):
        tgt = np.zeros((Ny, Nx), dtype=np.bool_)
        for j in range(1, Ny - 1):
            for i in range(1, Nx - 1):
                if not known[j, i]:
                    for dj in range(-1, 2):
                        for di in range(-1, 2):
                            if known[j + dj, i + di]:
                                tgt[j, i] = True
        new = np.zeros((nf, Ny, Nx)); any_t = False
        for j in range(1, Ny - 1):
            for i in range(1, Nx - 1):
                if not tgt[j, i]:
                    continue
                any_t = True
                cnt = 0
                for jj in range(max(0, j - rad), min(Ny, j + rad + 1)):
                    for ii in range(max(0, i - rad), min(Nx, i + rad + 1)):
                        if known[jj, ii]:
                            cnt += 1
                nb = 6 if (order == 2 and cnt >= 15) else 3
                A = np.zeros((nb, nb)); B = np.zeros((nb, nf)); b = np.zeros(nb)
                for jj in range(max(0, j - rad), min(Ny, j + rad + 1)):
                    for ii in range(max(0, i - rad), min(Nx, i + rad + 1)):
                        if known[jj, ii]:
                            x = float(ii - i); y = float(jj - j)
                            w = np.exp(-(x * x + y * y) / (wr * wr))
                            b[0] = 1.0; b[1] = x; b[2] = y
                            if nb == 6:
                                b[3] = x * x; b[4] = x * y; b[5] = y * y
                            for p in range(nb):
                                for q in range(nb):
                                    A[p, q] += w * b[p] * b[q]
                                for f in range(nf):
                                    B[p, f] += w * b[p] * E[f, jj, ii]
                ok = True
                if cnt < 3:
                    ok = False
                if ok:
                    for p in range(nb):
                        A[p, p] += 1e-12
                    C = np.linalg.solve(A, B)
                    for f in range(nf):
                        new[f, j, i] = C[0, f]
                else:
                    tgt[j, i] = False
        if not any_t:
            break
        for j in range(1, Ny - 1):
            for i in range(1, Nx - 1):
                if tgt[j, i]:
                    for f in range(nf):
                        E[f, j, i] = new[f, j, i]
                    known[j, i] = True
    return E


EXTRAP_ORDER = 2     # order of the least-squares extension: 2 = quadratic, 1 = plane (first-order lag, for comparison)


def extrapolate_reference_map(X1, X2, phi, dx, dy, max_layers, order=None):
    """Extend two cell fields (the reference map, or components of psi) from the solid cells
    (phi < 0) into `max_layers` layers of cells outside it.

    order 2 (default): weighted least-squares QUADRATIC fit (extrapolate_fields). order 1: a
    plane fit (_extrapolate_plane). The order matters for the transport as a whole, not
    just for the band: every cell the solid moves into receives its value from this extension,
    and from then on carries it as material data. A plane fit leaves an O(dx^2 * curvature)
    error in each newly covered layer of cells; the layers add up to an O(dx) error in the
    labels at the advancing edge, i.e. a first-order lag of the interface (about half a cell
    for the disc in the vortex at t = 0.6, independent of the time step). The quadratic fit makes
    the per-layer error O(dx^3) and the transport second order: in a frozen vortex the centroid
    error of a transported disc drops from 0.19 cells to 0.01 cells (N = 64, 128, t = 0.6), the
    same as transporting the map everywhere without cutting."""
    order = EXTRAP_ORDER if order is None else order
    if order == 1:
        return _extrapolate_plane(X1, X2, phi, dx, dy, max_layers)
    E = extrapolate_fields(np.stack((X1, X2)).astype(np.float64), phi, max_layers, 2, 4, 3.0)
    return E[0], E[1]


@njit(cache=True)
def _extrapolate_plane(X1, X2, phi, dx, dy, max_layers):
    """
    Extrapolate solid reference maps (X1, X2) into fluid region.
    Iteratively extrapolates layer-by-layer near the interface; the band width is
    set by `max_layers` (number of cell layers grown beyond the interface).
    
    Seed known values:
        1.  Copy solid data (phi < 0) into X_ext and mark those cells as “known.”
    Identify frontier cells:
        2.  Find unknown cells adjacent (3×3 neighborhood) to any known cell—these form the next “layer.”
    Weighted local fit:
        3.  For each frontier cell, gather known neighbors within a radius, weight them by distance,
            and fit a plane f(x,y) = a + b*x + c*y. Assign f at the cell’s (x, y).
    Iterate layers:
        4.  Repeat “identify → fit → mark known” up to max_layers, stopping early if no new cells appear.
    
    Result:
        A smooth extension of your solid’s reference map into the fluid region.
    
    """
    Ny, Nx = X1.shape
    X1_ext = X1.copy()
    X2_ext = X2.copy()

    solid_flag = phi < 0
    known_flag = solid_flag.copy()

    stencil_radius_sq = (4 * np.sqrt(dx**2 + dy**2))**2

    for layer in range(max_layers):
        target_flag = np.zeros((Ny, Nx), dtype=np.bool_)

        for j in range(1, Ny - 1):
            for i in range(1, Nx - 1):
                if not known_flag[j, i]:
                    for dj in range(-1, 2):
                        for di in range(-1, 2):
                            if known_flag[j + dj, i + di]:
                                target_flag[j, i] = True
                                break
                        if target_flag[j, i]:
                            break

        if not np.any(target_flag):
            break

        for j in prange(1, Ny - 1):
            for i in range(1, Nx - 1):
                if target_flag[j, i]:
                    x0 = dx * i
                    y0 = dy * j

                    A = np.zeros((100, 3))
                    b1 = np.zeros(100)
                    b2 = np.zeros(100)
                    w = np.zeros(100)
                    count = 0

                    for jj in range(max(0, j - 4), min(Ny, j + 5)):
                        for ii in range(max(0, i - 4), min(Nx, i + 5)):
                            if known_flag[jj, ii]:
                                xi = dx * ii
                                yi = dy * jj
                                dist_sq = (xi - x0)**2 + (yi - y0)**2

                                if dist_sq <= stencil_radius_sq:
                                    A[count, 0] = 1.0
                                    A[count, 1] = xi
                                    A[count, 2] = yi
                                    b1[count] = X1_ext[jj, ii]
                                    b2[count] = X2_ext[jj, ii]
                                    w[count] = np.exp(-dist_sq / stencil_radius_sq)
                                    count += 1

                    if count >= 3:
                        Aw = np.zeros((3, 3))
                        Bw1 = np.zeros(3)
                        Bw2 = np.zeros(3)

                        for n in range(count):
                            a0 = A[n, 0]
                            a1 = A[n, 1]
                            a2 = A[n, 2]
                            wgt = w[n]
                            Bw1[0] += wgt * a0 * b1[n]
                            Bw1[1] += wgt * a1 * b1[n]
                            Bw1[2] += wgt * a2 * b1[n]
                            Bw2[0] += wgt * a0 * b2[n]
                            Bw2[1] += wgt * a1 * b2[n]
                            Bw2[2] += wgt * a2 * b2[n]

                            Aw[0, 0] += wgt * a0 * a0
                            Aw[0, 1] += wgt * a0 * a1
                            Aw[0, 2] += wgt * a0 * a2
                            Aw[1, 1] += wgt * a1 * a1
                            Aw[1, 2] += wgt * a1 * a2
                            Aw[2, 2] += wgt * a2 * a2

                        Aw[1, 0] = Aw[0, 1]
                        Aw[2, 0] = Aw[0, 2]
                        Aw[2, 1] = Aw[1, 2]

                        det = (Aw[0,0]*(Aw[1,1]*Aw[2,2] - Aw[1,2]*Aw[2,1])
                             - Aw[0,1]*(Aw[1,0]*Aw[2,2] - Aw[1,2]*Aw[2,0])
                             + Aw[0,2]*(Aw[1,0]*Aw[2,1] - Aw[1,1]*Aw[2,0]))

                        if np.abs(det) > 1e-10:
                            coeffs1 = fast_solve_3x3(Aw, Bw1)
                            coeffs2 = fast_solve_3x3(Aw, Bw2)

                            X1_ext[j, i] = coeffs1[0] + coeffs1[1] * x0 + coeffs1[2] * y0
                            X2_ext[j, i] = coeffs2[0] + coeffs2[1] * x0 + coeffs2[2] * y0
                            known_flag[j, i] = True

    return X1_ext, X2_ext


SL_EDGE_LINEAR = True        # linear (odd-reflection) ghost layers at the domain edges, see below


@njit(cache=True)
def _cubic_backtrace_rk4(a, b, X, Y, dt, dx, dy):
    """RK4 departure points through the velocity (a, b), interpolated by monotone bicubic."""
    Ny, Nx = a.shape
    k1x = bicubic_interpolate(a, X, Y, dx, dy, Nx, Ny); k1y = bicubic_interpolate(b, X, Y, dx, dy, Nx, Ny)
    X2 = X - 0.5 * dt * k1x; Y2 = Y - 0.5 * dt * k1y
    k2x = bicubic_interpolate(a, X2, Y2, dx, dy, Nx, Ny); k2y = bicubic_interpolate(b, X2, Y2, dx, dy, Nx, Ny)
    X3 = X - 0.5 * dt * k2x; Y3 = Y - 0.5 * dt * k2y
    k3x = bicubic_interpolate(a, X3, Y3, dx, dy, Nx, Ny); k3y = bicubic_interpolate(b, X3, Y3, dx, dy, Nx, Ny)
    X4 = X - dt * k3x; Y4 = Y - dt * k3y
    k4x = bicubic_interpolate(a, X4, Y4, dx, dy, Nx, Ny); k4y = bicubic_interpolate(b, X4, Y4, dx, dy, Nx, Ny)
    return (X - (dt / 6.0) * (k1x + 2 * k2x + 2 * k3x + k4x), Y - (dt / 6.0) * (k1y + 2 * k2y + 2 * k3y + k4y))


def advect_semilagrangian_cubic_rk4(q, a, b, X, Y, dt, dx, dy):
    """Semi-Lagrangian RK4 backtrace with monotone bicubic (Catmull-Rom) interpolation.

    Departure points within two cells of the domain edge need stencil values beyond it. Clamping the
    stencil (constant extrapolation) is wrong for the reference map, which is linear across the
    edge: within two cells of a wall it corrupted xi, hence F and the stress, every step once a solid
    came near the wall. With SL_EDGE_LINEAR the field gets two ghost layers by odd reflection (linear
    extrapolation, exact for a linear field)."""
    Ny, Nx = q.shape
    Xb, Yb = _cubic_backtrace_rk4(a, b, X, Y, dt, dx, dy)
    if SL_EDGE_LINEAR:
        qp = np.pad(q, 2, mode="reflect", reflect_type="odd")
        return bicubic_interpolate(qp, Xb + 2 * dx, Yb + 2 * dy, dx, dy, Nx + 4, Ny + 4)
    return bicubic_interpolate(q, Xb, Yb, dx, dy, Nx, Ny)


def advect_reference_map(q, a, b, X, Y, dt, dx, dy):
    """Advect a cell field q (a component of the reference map or of psi) with the velocity (a, b) by a
    semi-Lagrangian step: RK4 departure points and bicubic interpolation. Values outside the solid are
    not meaningful until the caller extends the field again."""
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):       # would index out of bounds below
        raise FloatingPointError("advect_reference_map: non-finite velocity (the simulation diverged)")
    return advect_semilagrangian_cubic_rk4(q, a, b, X, Y, dt, dx, dy)

def solid_cauchy_stress(X1, X2, dx, dy, mu_s, kappa, phi, detg_clamp=0.0,
                        isochoric=False):
    """Neo-Hookean Cauchy stress sigma = mu_s*b + kappa*(J-1)*I from the
    reference map.

    Computed where phi <= 0, with one-sided differences next to the interface; zero elsewhere.
    detg_clamp = C > 0 bounds J = 1/det(grad xi) to [1/C, C].
    """
    Ny, Nx = X1.shape
    sxx = np.zeros((Ny, Nx))
    sxy = np.zeros((Ny, Nx))
    syy = np.zeros((Ny, Nx))
    J = np.ones((Ny, Nx))

    inv_2dx = 1.0 / (2.0 * dx)
    inv_2dy = 1.0 / (2.0 * dy)

    for j in prange(1, Ny - 1):
        for i in range(1, Nx - 1):
            if phi[j, i] <= 0.0:
                # 1. Gradients of Reference Map X (G = grad_x X).
                # one-sided where a neighbour is fluid: do not mix solid and extrapolated values
                left_fluid  = phi[j, i-1] > 0.0
                right_fluid = phi[j, i+1] > 0.0
                if left_fluid and not right_fluid:
                    g11 = (X1[j, i+1] - X1[j, i]) / dx
                    g21 = (X2[j, i+1] - X2[j, i]) / dx
                elif right_fluid and not left_fluid:
                    g11 = (X1[j, i] - X1[j, i-1]) / dx
                    g21 = (X2[j, i] - X2[j, i-1]) / dx
                else:
                    g11 = (X1[j, i+1] - X1[j, i-1]) * inv_2dx
                    g21 = (X2[j, i+1] - X2[j, i-1]) * inv_2dx

                bot_fluid = phi[j-1, i] > 0.0
                top_fluid = phi[j+1, i] > 0.0
                if bot_fluid and not top_fluid:
                    g12 = (X1[j+1, i] - X1[j, i]) / dy
                    g22 = (X2[j+1, i] - X2[j, i]) / dy
                elif top_fluid and not bot_fluid:
                    g12 = (X1[j, i] - X1[j-1, i]) / dy
                    g22 = (X2[j, i] - X2[j-1, i]) / dy
                else:
                    g12 = (X1[j+1, i] - X1[j-1, i]) * inv_2dy
                    g22 = (X2[j+1, i] - X2[j-1, i]) * inv_2dy

                # 2. Deformation Gradient F = inv(G)
                detG = g11 * g22 - g12 * g21
                if abs(detG) < 1e-10:
                    continue
                # Localized detG clamp: bounds J = 1/detG to [1/C, C] so a single
                # corrupt/folded cell (common in the extrapolated band on coarse
                # grids) cannot drive a stress blow-up. Off when detg_clamp <= 0.
                if detg_clamp > 0.0:
                    lo = 1.0 / detg_clamp
                    if detG < lo:
                        detG = lo
                    elif detG > detg_clamp:
                        detG = detg_clamp

                # F components
                f11, f12 =  g22 / detG, -g12 / detG
                f21, f22 = -g21 / detG,  g11 / detG

                # 3. Left Cauchy-Green B = F * F.T
                b11 = f11*f11 + f12*f12
                b12 = f11*f21 + f12*f22
                b22 = f21*f21 + f22*f22

                # 4. Jacobian J = det(F) = 1/det(G)
                j_val = 1.0 / detG
                J[j, i] = j_val

                # 5. Neo-Hookean Cauchy stress.
                vol_term = kappa * (j_val - 1.0)
                if isochoric:
                    # 2D isochoric (volume-corrected) neo-Hookean, matching the
                    # compressible RMT (Kamrin-Rycroft-Nave 2015, Rycroft
                    # FSI): sigma_dev = mu_s J^{-2}(b - 1/2 tr(b) I). The J^{-2}
                    # damps the stress when the map spuriously inflates (J>1),
                    # self-correcting numerical J-drift (no clamp needed).
                    tr_half = 0.5 * (b11 + b22)
                    jm2 = 1.0 / (j_val * j_val)
                    sxx[j, i] = mu_s * jm2 * (b11 - tr_half) + vol_term
                    sxy[j, i] = mu_s * jm2 * b12
                    syy[j, i] = mu_s * jm2 * (b22 - tr_half) + vol_term
                else:
                    # incompressible form (Rycroft 2018 convention):
                    # sigma = mu_s b (+ kappa(J-1)I); pressure handles the rest.
                    sxx[j, i] = mu_s * b11 + vol_term
                    sxy[j, i] = mu_s * b12
                    syy[j, i] = mu_s * b22 + vol_term

    return sxx, sxy, syy, J

def smoothed_heaviside(x, w_t):
    inv_wt = 1.0 / w_t
    inv_pi = 1.0 / np.pi

    # Compute transition formula for all points (will be masked later)
    H = 0.5 * (1.0 + x * inv_wt + inv_pi * np.sin(np.pi * x * inv_wt))

    # Apply masks using np.where (more efficient than boolean indexing)
    H = np.where(x > w_t, 1.0, H)
    H = np.where(x < -w_t, 0.0, H)

    return H


def advance_conformation(p11, p12, p22, uc, vc, Xg, Yg, dt, dx, dy, phi_new, n_layers):
    """Transport psi = log(b_e): advect, keep the solid values, extrapolate into the band.

    The solid mask and the extrapolation use the SAME level set, the one rebuilt from the
    already-advected reference map (phi_new); with the level set of the start of the step, the cells
    the interface has just moved into would count as known while holding psi = 0 (unstrained)."""
    m = (phi_new <= 0).astype(float)
    p11 = advect_reference_map(p11, uc, vc, Xg, Yg, dt, dx, dy) * m
    p12 = advect_reference_map(p12, uc, vc, Xg, Yg, dt, dx, dy) * m
    p22 = advect_reference_map(p22, uc, vc, Xg, Yg, dt, dx, dy) * m
    p11, p12 = extrapolate_reference_map(p11, p12, phi_new, dx, dy, n_layers)
    p22, _ = extrapolate_reference_map(p22, np.zeros_like(p22), phi_new, dx, dy, n_layers)
    return p11, p12, p22
