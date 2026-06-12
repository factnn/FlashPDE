"""Crank-Nicolson solver for 1D viscous Burgers equation.

PDE: u_t + u*u_x = nu*u_xx
BC: u(-1,t) = u(1,t) = 0
IC: u(x,0) = -sin(pi*x)
"""
import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve


def solve(Nx=1024, Nt=100, nu=0.01/np.pi, x_range=(-1, 1), t_range=(0, 1)):
    """Crank-Nicolson implicit solver for 1D Burgers.

    Args:
        Nx: number of spatial points
        Nt: number of time steps
        nu: viscosity
        x_range: (xmin, xmax)
        t_range: (tmin, tmax)

    Returns:
        u: (Nt, Nx) solution array
        x: (Nx,) spatial grid
        t: (Nt,) temporal grid
    """
    xmin, xmax = x_range
    tmin, tmax = t_range

    x = np.linspace(xmin, xmax, Nx)
    t = np.linspace(tmin, tmax, Nt)
    dx = (xmax - xmin) / (Nx - 1)
    dt = (tmax - tmin) / (Nt - 1)

    # Interior points (BC are fixed at 0)
    Nx_int = Nx - 2
    x_int = x[1:-1]

    # Initialize solution
    u = np.zeros((Nt, Nx))
    u[0, :] = -np.sin(np.pi * x)  # IC
    u[0, 0] = 0.0
    u[0, -1] = 0.0

    # Build tridiagonal matrices for implicit diffusion
    # LHS: (I - 0.5*dt*nu/dx^2 * D2)
    # where D2 is the 1D Laplacian [1, -2, 1]
    coeff = 0.5 * dt * nu / (dx**2)

    A_diag = np.ones(Nx_int) * (1 + 2 * coeff)
    A_upper = np.ones(Nx_int - 1) * (-coeff)
    A_lower = np.ones(Nx_int - 1) * (-coeff)
    A = diags([A_lower, A_diag, A_upper], [-1, 0, 1], format='csr')

    # Time march
    for n in range(Nt - 1):
        u_n = u[n, :]
        u_int = u_n[1:-1]

        # u_x central difference on interior
        u_x_int = (u_n[2:] - u_n[:-2]) / (2 * dx)

        # Nonlinear: -u * u_x
        nonlinear = -u_int * u_x_int

        # Explicit diffusion: D2*u = (u_{i-1} - 2*u_i + u_{i+1})/dx^2
        d2u = (u_n[2:] - 2*u_n[1:-1] + u_n[:-2]) / dx**2

        # Crank-Nicolson RHS: u_int + 0.5*dt*nu*D2u + dt*nonlinear
        rhs = u_int + 0.5 * dt * nu * d2u + dt * nonlinear

        # Solve: (I - 0.5*dt*nu*D2)*u^{n+1} = rhs
        u[n+1, 1:-1] = spsolve(A, rhs)
        u[n+1, 0] = 0.0
        u[n+1, -1] = 0.0

    return u, x, t
