"""Transport of psi = log(b_e): the solid mask and the extension must use the same level set.

If psi is cut with the level set of the start of the step but extended with the new one, cells the
interface has just moved into count as known while holding psi = 0, and a strip of zero strain appears at
the advancing edge. Test: a disc with a uniform strain translates in a uniform flow; the strain must stay
uniform.
"""
import numpy as np

from sharprmt.functions import advect_reference_map, extrapolate_reference_map, advance_conformation

from helpers import mac_grid

N, R, PSI0 = 64, 0.2, 0.3


def _setup():
    dx, dy = mac_grid(N, N); xc = (np.arange(N) + 0.5) * dx; X, Y = np.meshgrid(xc, xc)
    Xg, Yg = np.meshgrid(np.arange(N) * dx, np.arange(N) * dy)
    phi0 = lambda a, b: np.hypot(a - 0.4, b - 0.5) - R
    phi = phi0(X, Y); m = (phi <= 0).astype(float)
    X1, X2 = extrapolate_reference_map(X * m, Y * m, phi, dx, dy, 3)
    p = PSI0 * m
    p, _ = extrapolate_reference_map(p, np.zeros_like(p), phi, dx, dy, 3)
    u_c = np.full((N, N), 0.7); v_c = np.full((N, N), 0.3)
    return dx, dy, Xg, Yg, phi0, X1, X2, p, u_c, v_c


def _run(fixed, steps=20):
    dx, dy, Xg, Yg, phi0, X1, X2, p, u_c, v_c = _setup()
    dt = 0.3 * dx / 0.7; worst = 0.0
    for _ in range(steps):
        phi = phi0(X1, X2); sm = (phi <= 0).astype(float)
        X1 = advect_reference_map(X1, u_c, v_c, Xg, Yg, dt, dx, dy) * sm
        X2 = advect_reference_map(X2, u_c, v_c, Xg, Yg, dt, dx, dy) * sm
        X1, X2 = extrapolate_reference_map(X1, X2, phi, dx, dy, 3)
        phi_new = phi0(X1, X2)
        if fixed:
            p, _, _ = advance_conformation(p, np.zeros_like(p), np.zeros_like(p), u_c, v_c, Xg, Yg,
                                           dt, dx, dy, phi_new, 3)
        else:   # the former driver sequence: old mask, new level set
            p = advect_reference_map(p, u_c, v_c, Xg, Yg, dt, dx, dy) * sm
            p, _ = extrapolate_reference_map(p, np.zeros_like(p), phi_new, dx, dy, 3)
        inside = phi_new <= 0
        worst = max(worst, np.abs(p[inside] - PSI0).max())
    return worst


def test_uniform_strain_survives_translation():
    assert _run(fixed=True) < 1e-6


def test_former_sequence_leaves_unstrained_cells():
    assert _run(fixed=False) > 0.5 * PSI0          # whole cells drop to psi = 0
