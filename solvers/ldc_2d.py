"""Stream-function vorticity solver for 2D Lid-Driven Cavity.

PDE: Steady incompressible NS (2D) in vorticity-streamfunction form
  omega_t + u*omega_x + v*omega_y = nu*(omega_xx + omega_yy)
  psi_xx + psi_yy = -omega
  u = psi_y, v = -psi_x
BC: Lid-driven cavity, top wall u=1, all others u=v=0
Domain: [0, 1]^2, Re=100, nu=0.01
"""
import numpy as np
from scipy.sparse import diags, kron, eye
from scipy.sparse.linalg import spsolve


def solve(Nx=128, Ny=128, nu=0.01, max_iter=200000, tol=1e-6):
    """Stream-function vorticity solver for 2D LDC.

    Iterates pseudo-transient vorticity equation to steady state.
    Poisson equation for psi solved with sparse direct solver.

    Returns:
        U: (Nx, Ny) u-velocity
        V: (Nx, Ny) v-velocity
        P: (Nx, Ny) pressure (set to zero, not computed)
        x: (Nx,) spatial grid
        y: (Ny,) spatial grid
    """
    x = np.linspace(0, 1, Nx)
    y = np.linspace(0, 1, Ny)
    dx = 1.0 / (Nx - 1)
    dy = 1.0 / (Ny - 1)

    # Initialize
    psi = np.zeros((Nx, Ny))    # stream function
    omega = np.zeros((Nx, Ny))  # vorticity

    # Build Poisson solver for interior: psi_xx + psi_yy = -omega
    Nxi = Nx - 2
    Nyi = Ny - 2

    Lx = diags([1, -2, 1], [-1, 0, 1], shape=(Nxi, Nxi)) / dx**2
    Ly = diags([1, -2, 1], [-1, 0, 1], shape=(Nyi, Nyi)) / dy**2
    Ix = eye(Nxi)
    Iy = eye(Nyi)
    A_poisson = (kron(Iy, Lx) + kron(Ly, Ix)).tocsr()

    # Pseudo-time step
    dt = min(0.25 * dx**2 / nu, 0.5 * dx)  # stability

    for iteration in range(max_iter):
        # Solve Poisson: psi_xx + psi_yy = -omega (interior)
        rhs = -omega[1:-1, 1:-1].ravel(order='F')  # Fortran order for kron(Iy, Lx)
        psi_int = spsolve(A_poisson, rhs)
        psi[1:-1, 1:-1] = psi_int.reshape((Nxi, Nyi), order='F')
        # psi = 0 on all boundaries (no-slip, no penetration)

        # Compute velocity from psi
        # u = d(psi)/dy, v = -d(psi)/dx
        U = np.zeros((Nx, Ny))
        V = np.zeros((Nx, Ny))
        U[1:-1, 1:-1] = (psi[1:-1, 2:] - psi[1:-1, :-2]) / (2*dy)
        V[1:-1, 1:-1] = -(psi[2:, 1:-1] - psi[:-2, 1:-1]) / (2*dx)
        # Lid BC
        U[:, -1] = 1.0

        # Vorticity BC (Thom's formula)
        # bottom (y=0): omega = -2*psi[i,1]/dy^2
        omega[1:-1, 0] = -2 * psi[1:-1, 1] / dy**2
        # top (y=1): omega = -2*psi[i,-2]/dy^2 - 2*1.0/dy (lid speed)
        omega[1:-1, -1] = -2 * psi[1:-1, -2] / dy**2 - 2.0 / dy
        # left (x=0): omega = -2*psi[1,:]/dx^2
        omega[0, 1:-1] = -2 * psi[1, 1:-1] / dx**2
        # right (x=1): omega = -2*psi[-2,:]/dx^2
        omega[-1, 1:-1] = -2 * psi[-2, 1:-1] / dx**2

        # Vorticity transport (interior): upwind advection + central diffusion
        omega_old = omega.copy()

        # Advection (upwind)
        u_int = U[1:-1, 1:-1]
        v_int = V[1:-1, 1:-1]

        # omega_x upwind
        dox_back = (omega[1:-1, 1:-1] - omega[:-2, 1:-1]) / dx
        dox_fwd = (omega[2:, 1:-1] - omega[1:-1, 1:-1]) / dx
        advx = np.where(u_int > 0, u_int * dox_back, u_int * dox_fwd)

        # omega_y upwind
        doy_back = (omega[1:-1, 1:-1] - omega[1:-1, :-2]) / dy
        doy_fwd = (omega[1:-1, 2:] - omega[1:-1, 1:-1]) / dy
        advy = np.where(v_int > 0, v_int * doy_back, v_int * doy_fwd)

        # Diffusion (central)
        diff_x = (omega[2:, 1:-1] - 2*omega[1:-1, 1:-1] + omega[:-2, 1:-1]) / dx**2
        diff_y = (omega[1:-1, 2:] - 2*omega[1:-1, 1:-1] + omega[1:-1, :-2]) / dy**2

        # Update vorticity
        omega[1:-1, 1:-1] += dt * (-advx - advy + nu * (diff_x + diff_y))

        # Check convergence
        if iteration % 5000 == 0 and iteration > 0:
            change = np.max(np.abs(omega - omega_old))
            if change < tol:
                print(f"  LDC 2D solver converged at iter {iteration}, change={change:.2e}")
                break

    # Final velocity field
    U = np.zeros((Nx, Ny))
    V = np.zeros((Nx, Ny))
    U[1:-1, 1:-1] = (psi[1:-1, 2:] - psi[1:-1, :-2]) / (2*dy)
    V[1:-1, 1:-1] = -(psi[2:, 1:-1] - psi[:-2, 1:-1]) / (2*dx)
    U[:, -1] = 1.0

    P = np.zeros((Nx, Ny))  # not computed in this formulation
    return U, V, P, x, y
