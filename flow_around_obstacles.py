import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm # matplotlib's bult in colormaps

from init import init

"""
channel flow: math and variables highlighted in documentation 
under Phase 2 (12/08/2026)
"""

# UDF that implements the discretized pressure poisson equation with 
# periodic boundary conditions at the edges
def pressure_poisson_boundaries(p, dx, dy, rho, u, v, dt, nit = 50):
    # uses nit instead of nt because the pressure-Poisson equation is solved within
    # one time step
    for n in range(nit):
        p_new = p.copy() # a new array to store the results of p
        p[1:-1, 1:-1] = (((p_new[1:-1, 2:] + p_new[1:-1, 0:-2]) * dy**2 + 
                          (p_new[2:, 1:-1] + p_new[0:-2, 1:-1]) * dx**2) / 
                          (2 * (dx**2 + dy**2)) - 
                          (rho * dx**2 * dy**2) / (2 * (dx**2 + dy**2)) * 
                          ((1 / dt) * 
                           ((u[1:-1, 2:] - u[1:-1, 0:-2]) / (2 * dx) + 
                            (v[2:, 1:-1] - v[0:-2, 1:-1]) / (2 * dy)) - 
                            ((u[1:-1, 2:] - u[1:-1, 0:-2]) / (2 * dx)) * 
                            ((u[1:-1, 2:] - u[1:-1, 0:-2]) / (2 * dx)) - 
                            2 * ((u[2:, 1:-1] - u[0:-2, 1:-1]) / (2 * dy)) * 
                            ((v[1:-1, 2:] - v[1:-1, 0:-2]) / (2 * dx)) - 
                            ((v[2:, 1:-1] - v[0:-2, 1:-1]) / (2 * dy)) * 
                            ((v[2:, 1:-1] - v[0:-2, 1:-1]) / (2 * dy))))

        # applying boundary conditions
        # at x = 2
        p[1:-1, -1] = (((p_new[1:-1, 0] + p_new[1:-1, -2]) * dy**2 + 
                        (p_new[2:, -1] + p_new[0:-2, -1]) * dx**2) / 
                        (2 * (dx**2 + dy**2)) - 
                        (rho * dx**2 * dy**2) / (2 * (dx**2 + dy**2)) * 
                        ((1/dt) * ((u[1:-1, 0] - u[1:-1, -2]) / (2 * dx) +
                         (v[2:, -1] - v[0:-2, -1]) / (2 * dy))) -
                         (u[1:-1, 0] - u[1:-1, -2]) / (2 * dx) *
                         (u[1:-1, 0] - u[1:-1, -2]) / (2 * dx) - 
                         2 * ((u[2:, 0] - u[0:-2, 0]) / (2 * dy)) * 
                         ((v[1:-1, 0] - v[1:-1, -2]) / (2 * dx)) - 
                         ((v[2:, -1] - v[0:-2, -1]) / (2 * dy)) * 
                         ((v[2:, -1] - v[0:-2, -1]) / (2 * dy)))
        
        # at x = 0
        p[1:-1, 0] = (((p_new[1:-1, 1] + p_new[1:-1, -1]) * dy**2 + 
                        (p_new[2:, 0] + p_new[0:-2, 0]) * dx**2) / 
                        (2 * (dx**2 + dy**2)) - 
                        (rho * dx**2 * dy**2) / (2 * (dx**2 + dy**2)) * 
                        ((1/dt) * ((u[1:-1, 1] - u[1:-1, -1]) / (2 * dx) +
                         (v[2:, 0] - v[0:-2, 0]) / (2 * dy)) -
                         ((u[1:-1, 1] - u[1:-1, -1]) / (2 * dx) *
                         (u[1:-1, 1] - u[1:-1, -1]) / (2 * dx)) - 
                         2 * ((u[2:, 0] - u[0:-2, 0]) / (2 * dy)) * 
                         ((v[1:-1, 1] - v[1:-1, -1]) / (2 * dx)) - 
                         ((v[2:, 0] - v[0:-2, 0]) / (2 * dy)) * 
                         ((v[2:, 0] - v[0:-2, 0]) / (2 * dy))))

        # at y = 2 and y = 0
        p[-1, :] = p[-2, :] # dp/dy = 0
        p[0, :] = p[1, :] # dp/dy = 0
    
    return p

def channel_flow(udiff, target, p, dx, dy, rho, u, v, dt, nu, surr):
    while udiff > target:
        u_new = u.copy()
        v_new = v.copy()

        p = pressure_poisson_boundaries(p, dx, dy, rho, u, v, dt)

        # implementing equations for momentum (u, v)
        u[1:-1, 1:-1] = (u_new[1:-1, 1:-1] - 
                        u_new[1:-1, 1:-1] * (dt / dx) * 
                        (u_new[1:-1, 1:-1] - u_new[1:-1, 0:-2]) - 
                        v_new[1:-1, 1:-1] * (dt / dy) * 
                        (u_new[1:-1, 1:-1] - u_new[0:-2, 1:-1]) - 
                        (dt / (rho * 2 * dx)) * 
                        (p[1:-1, 2:] - p[1:-1, 0:-2]) + 
                        nu * ((dt / dx**2) * 
                        (u_new[1:-1, 2:] - 2 * u_new[1:-1, 1:-1] + u_new[1:-1, 0:-2]) + 
                        (dt / dy**2) * 
                        (u_new[2:, 1:-1] - 2 * u_new[1:-1, 1:-1] + u_new[0:-2, 1:-1])) + 
                        dt * F)
        v[1:-1, 1:-1] = (v_new[1:-1, 1:-1] - 
                        u_new[1:-1, 1:-1] * (dt / dx) * 
                        (v_new[1:-1, 1:-1] - v_new[1:-1, 0:-2]) - 
                        v_new[1:-1, 1:-1] * (dt / dy) * 
                        (v_new[1:-1, 1:-1] - v_new[0:-2, 1:-1]) - 
                        (dt / (rho * 2 * dy)) * 
                        (p[1:-1, 2:] - p[1:-1, 0:-2]) + 
                        nu * ((dt / dx**2) * 
                        (v_new[1:-1, 2:] - 2 * v_new[1:-1, 1:-1] + v_new[1:-1, 0:-2]) + 
                        (dt / dy**2) * 
                        (v_new[2:, 1:-1] - 2 * v_new[1:-1, 1:-1] + v_new[0:-2, 1:-1])))

        # applying boundary conditions
        # u at x = 2
        u[1:-1, -1] = (u_new[1:-1, -1] - 
                        u_new[1:-1, -1] * (dt / dx) * 
                        (u_new[1:-1, -1] - u_new[1:-1, -2]) - 
                        v_new[1:-1, -1] * (dt / dy) * 
                        (u_new[1:-1, -1] - u_new[0:-2, -1]) - 
                        (dt / (rho * 2 * dx)) * 
                        (p[1:-1, 0] - p[1:-1, -2]) + 
                        nu * ((dt / dx**2) * 
                        (u_new[1:-1, 0] - 2 * u_new[1:-1, -1] + u_new[1:-1, -2]) + 
                        (dt / dy**2) * 
                        (u_new[2:, -1] - 2 * u_new[1:-1, -1] + u_new[0:-2, -1])) + 
                        dt * F)

        # u at x = 0
        u[1:-1, 0] = (u_new[1:-1, 0] - 
                        u_new[1:-1, 0] * (dt / dx) * 
                        (u_new[1:-1, 0] - u_new[1:-1, -1]) - 
                        v_new[1:-1, 0] * (dt / dy) * 
                        (u_new[1:-1, 0] - u_new[0:-2, 0]) - 
                        (dt / (rho * 2 * dx)) * 
                        (p[1:-1, 1] - p[1:-1, -1]) + 
                        nu * ((dt / dx**2) * 
                        (u_new[1:-1, 1] - 2 * u_new[1:-1, 0] + u_new[1:-1, -1]) + 
                        (dt / dy**2) * 
                        (u_new[2:, 0] - 2 * u_new[1:-1, 0] + u_new[0:-2, 0])) + 
                        dt * F)

        # v at x = 2
        v[1:-1, -1] = (v_new[1:-1, -1] - 
                        u_new[1:-1, -1] * (dt / dx) * 
                        (v_new[1:-1, -1] - v_new[1:-1, -2]) - 
                        v_new[1:-1, -1] * (dt / dy) * 
                        (v_new[1:-1, -1] - v_new[0:-2, -1]) - 
                        (dt / (rho * 2 * dy)) * 
                        (p[1:-1, 0] - p[1:-1, -2]) + 
                        nu * ((dt / dx**2) * 
                        (v_new[1:-1, 0] - 2 * v_new[1:-1, -1] + v_new[1:-1, -2]) + 
                        (dt / dy**2) * 
                        (v_new[2:, -1] - 2 * v_new[1:-1, -1] + v_new[0:-2, -1])))  

        # v at x = 0
        v[1:-1, 0] = (v_new[1:-1, 0] - 
                        u_new[1:-1, 0] * (dt / dx) * 
                        (v_new[1:-1, 0] - v_new[1:-1, -1]) - 
                        v_new[1:-1, 0] * (dt / dy) * 
                        (v_new[1:-1, 0] - v_new[0:-2, 0]) - 
                        (dt / (rho * 2 * dy)) * 
                        (p[2:, 0] - p[0:-2, 0]) + 
                        nu * ((dt / dx**2) * 
                        (v_new[1:-1, 1] - 2 * v_new[1:-1, 0] + v_new[1:-1, -1]) + 
                        (dt / dy**2) * 
                        (v_new[2:, 0] - 2 * v_new[1:-1, 0] + v_new[0:-2, 0])))

        # u, v at y = 0, 2
        u[0, :] = 0
        u[-1, :] = 0
        v[0, :] = 0
        v[-1, :] = 0

        solid = surr.astype(bool) # turns surr array into an array of booleans

        # set velocity to zero when surr array is true
        u[solid] = 0
        v[solid] = 0

        # calculating udiff
        udiff = (np.sum(u) - np.sum(u_new)) / np.sum(u)

    return u, v

## declaring variables
# initializing the grid
Lx, Ly, nx, ny, dx, dy, X, Y, u, v, p = init(nx = 41, ny = 41)
# dx is the spatial step
nt = 10 # total number of timesteps
rho = 1 # fluid density
nu = 0.1 # viscosity
F = 1 # source term
dt = 0.01 # amount of time between each timestep

# array of zeros for momentum (u, v), and ones for pressure (p)
u = np.zeros((ny, nx))
v = np.zeros((ny, nx))
p = np.ones((ny, nx))


solid = np.zeros((ny, nx))

# update surroundings array to include object
# test object: square of side length 20
for rows in range(1, ny):
    for cols in range(1, nx):
        if (int)((nx // 2) - 10) <= cols < (int)((nx // 2) + 10) and \
            (int)((ny // 2) - 10) <= rows < (int)((ny // 2) + 10):
            solid[rows, cols] = 1


"""
udiff = 1 # difference between actual momentum u and calculated momentum u
target = 0.001 # target difference between actual and calculated momentum u

u, v = channel_flow(udiff, target, p, dx, dy, rho, u, v, dt, nu)

# plotting channel flow
fig = plt.figure(figsize = (15, 10)) # making a figure to plot graphs

# plotting arrows at every 3rd point
ax1 = fig.add_subplot(2, 2, 1)
ax1.quiver(X[::3, ::3], Y[::3, ::3], u[::3, ::3], v[::3, ::3])
ax1.set_title('every 3rd point plotted')

# plotting arrows at every point
ax2 = fig.add_subplot(2, 2, 4)
ax2.quiver(X, Y, u, v)
ax2.set_title('every point plotted')

plt.show()
"""