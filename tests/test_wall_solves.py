"""Direct sine-transform solves of the implicit viscous step with no-slip walls."""
import numpy as np

from sharprmt.mac import _dst_solve_u, _dst_solve_v, _lap_u_lid_hom, _lap_v_lid_hom


def test_dst_solve_inverts_the_wall_operator():
    """(I - c Lap) applied to the solution returns the right-hand side to round-off. The rectangular grid
    guards against a mix-up of the axes or transform types (u: DST-I in x, DST-II in y; v: swapped)."""
    rng = np.random.default_rng(7); c = 3.7e-2
    for Ny, Nx in ((32, 32), (48, 64)):
        dx, dy = 1.0 / Nx, 1.0 / Ny
        r = rng.standard_normal((Ny, Nx - 1)); x = _dst_solve_u(r, c, dx, dy)
        assert np.abs(x - c * _lap_u_lid_hom(np.pad(x, ((0, 0), (1, 1))), dx, dy) - r).max() < 1e-10 * np.abs(r).max()
        r = rng.standard_normal((Ny - 1, Nx)); x = _dst_solve_v(r, c, dx, dy)
        assert np.abs(x - c * _lap_v_lid_hom(np.pad(x, ((1, 1), (0, 0))), dx, dy) - r).max() < 1e-10 * np.abs(r).max()
