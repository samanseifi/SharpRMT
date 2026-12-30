"""Central differences and a 3x3 solve, compiled."""
from numba import njit
import numpy as np

@njit(cache=True)
def grad_central_x_2nd(f, dx):
    df_dx = np.zeros_like(f)
    # Interior 2nd order central
    df_dx[:, 1:-1] = (f[:, 2:] - f[:, 0:-2]) / (2 * dx)

    # Left boundary (i=0)
    df_dx[:, 0] = (-3*f[:, 0] + 4*f[:, 1] - f[:, 2]) / (2*dx)
    # Right boundary (i=Nx-1)
    df_dx[:, -1] = (3*f[:, -1] - 4*f[:, -2] + f[:, -3]) / (2*dx)
    return df_dx

@njit(cache=True)
def grad_central_y_2nd(f, dy):
    df_dy = np.zeros_like(f)
    df_dy[1:-1, :] = (f[2:, :] - f[0:-2, :]) / (2 * dy)

    # Bottom boundary (j=0)
    df_dy[0, :] = (-3*f[0, :] + 4*f[1, :] - f[2, :]) / (2*dy)
    # Top boundary (j=Ny-1)
    df_dy[-1, :] = (3*f[-1, :] - 4*f[-2, :] + f[-3, :]) / (2*dy)
    return df_dy


@njit(inline='always', cache=True)
def fast_solve_3x3(A, b):
    """
    Explicitly solves Ax = b for a 3x3 matrix using Cramer's Rule.
    Designed for high-performance inlining within Numba loops.
    """
    # Compute the determinant of A
    detA = (A[0, 0] * (A[1, 1] * A[2, 2] - A[1, 2] * A[2, 1]) -
            A[0, 1] * (A[1, 0] * A[2, 2] - A[1, 2] * A[2, 0]) +
            A[0, 2] * (A[1, 0] * A[2, 1] - A[1, 1] * A[2, 0]))

    # Check for singularity (using a small epsilon)
    if abs(detA) < 1e-15:
        return np.zeros(3)

    inv_det = 1.0 / detA

    # Solve for x, y, z using Cramer's Rule
    # x = det(A with col 0 replaced by b) / detA
    x = (b[0] * (A[1, 1] * A[2, 2] - A[1, 2] * A[2, 1]) -
         A[0, 1] * (b[1] * A[2, 2] - A[1, 2] * b[2]) +
         A[0, 2] * (b[1] * A[2, 1] - A[1, 1] * b[2])) * inv_det

    # y = det(A with col 1 replaced by b) / detA
    y = (A[0, 0] * (b[1] * A[2, 2] - A[1, 2] * b[2]) -
         b[0] * (A[1, 0] * A[2, 2] - A[1, 2] * A[2, 0]) +
         A[0, 2] * (A[1, 0] * b[2] - b[1] * A[2, 0])) * inv_det

    # z = det(A with col 2 replaced by b) / detA
    z = (A[0, 0] * (A[1, 1] * b[2] - b[1] * A[2, 1]) -
         A[0, 1] * (A[1, 0] * b[2] - b[1] * A[2, 0]) +
         b[0] * (A[1, 0] * A[2, 1] - A[1, 1] * A[2, 0])) * inv_det

    return np.array([x, y, z])
