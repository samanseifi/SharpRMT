"""Interpolators and reference-map extension."""
import numpy as np
from sharprmt.functions import extrapolate_reference_map
from sharprmt.interpolators import bicubic_interpolate

from helpers import create_grid


def test_bicubic_exact_on_linear_field():
    N = 33
    X, Y, dx, dy = create_grid(N, N, 1.0, 1.0)
    u = 2.0 * X - 1.5 * Y
    xq = X[2:-2, 2:-2] + 0.4 * dx
    yq = Y[2:-2, 2:-2] - 0.1 * dy
    out = bicubic_interpolate(u, xq, yq, dx, dy, N, N)
    exact = 2.0 * xq - 1.5 * yq
    assert np.allclose(out, exact, atol=1e-9)


def test_extrapolation_exact_on_linear_reference_map():
    """A linear reference map should be extrapolated exactly into the band."""
    N = 65
    X, Y, dx, dy = create_grid(N, N, 1.0, 1.0)
    phi = np.sqrt((X - 0.5) ** 2 + (Y - 0.5) ** 2) - 0.25
    solid = (phi < 0).astype(float)
    # linear maps a*x+b*y+c, zeroed outside, then extrapolated
    X1 = (1.3 * X + 0.2 * Y) * solid
    X2 = (-0.4 * X + 0.9 * Y) * solid
    X1e, X2e = extrapolate_reference_map(X1, X2, phi, dx, dy, max_layers=3)
    band = (phi >= 0) & (phi < 3 * dx)
    err1 = np.abs(X1e[band] - (1.3 * X[band] + 0.2 * Y[band]))
    err2 = np.abs(X2e[band] - (-0.4 * X[band] + 0.9 * Y[band]))
    # least-squares plane fit reproduces a linear field to ~machine precision
    assert err1.max() < 1e-8
    assert err2.max() < 1e-8


def test_interpolators_handle_nonfinite_coords():
    """Non-finite query coordinates must yield NaN, not a segfault
    (int(floor(NaN)) would index out of bounds)."""
    N = 33
    X, Y, dx, dy = create_grid(N, N, 1.0, 1.0)
    u = (2.0 * X + 3.0 * Y).copy()
    xq = X.copy(); yq = Y.copy()
    xq[0, 0] = np.nan; yq[1, 1] = np.inf; xq[2, 2] = -np.inf
    # huge finite values must not overflow the float->int cast (segfault)
    xq[3, 3] = 1e200; yq[4, 4] = -1e200
    for interp in (bicubic_interpolate,):
        out = interp(u, xq, yq, dx, dy, N, N)
        assert np.isnan(out[0, 0]) and np.isnan(out[1, 1]) and np.isnan(out[2, 2])
        assert np.all(np.isfinite(out[5:, 5:]))   # finite queries still fine
        assert np.isfinite(out[3, 3]) and np.isfinite(out[4, 4])  # huge -> clamped
