"""Grids used by the tests."""
import numpy as np


def create_grid(Nx, Ny, Lx, Ly):
    """Nodal grid: X, Y, dx, dy."""
    X, Y = np.meshgrid(np.linspace(0, Lx, Nx), np.linspace(0, Ly, Ny))
    return X, Y, Lx / (Nx - 1), Ly / (Ny - 1)


def mac_grid(Nx, Ny, Lx=1.0, Ly=1.0):
    """Cell sizes of the staggered grid."""
    return Lx / Nx, Ly / Ny
