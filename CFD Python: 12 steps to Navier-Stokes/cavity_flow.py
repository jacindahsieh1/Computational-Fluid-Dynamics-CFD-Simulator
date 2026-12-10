import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm # matplotlib's bult in colormaps

from init_tutorial import init

"""
cavity flow: math and variables highlighted in documentation 
under Phase 2 (12/08/2026)
"""

# initializing the grid
Lx, Ly, nx, ny, dx, dy, X, Y, u, v, p = init()
# dx is the spatial step

# declaring variables
nt = 500 # total number of timesteps
nit = 50 # pseudo-time variable, used when implementing the pressure poisson eqn
rho = 1 # fluid density
nu = 0.1 # viscosity
dt = 0.001 # amount of time between each timestep

# array of zeros for momentum (u, v) and pressure p
u = np.zeros((ny, nx))
v = np.zeros((ny, nx))
p = np.zeros((ny, nx))

# UDF that implements the discretized pressure poisson equation
def pressure_poisson(p, dx, dy, rho, u, v, dt, nit = 50):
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
        p[:, -1] = p[:, -2] # dp/dx = 0 at x = 2
        p[0, :] = p[1, :] # dp/dy = 0 at y = 0
        p[:, 0] = p[:, 1] # dp/dx = 0 at x = 0
        p[-1, :] = 0 # p = 0 at y = 2
    
    return p

# UDF that implements the discretized momentum equations for u and v and uses
# the pressure_poisson UDF for calculating pressure to create a cavity flow solver
def cavity_flow(nt, u, v, dt, dx, dy, p, rho, nu, nit = 50):
    for n in range(nt):
        # new arrays to store the results of u and v
        u_new = u.copy()
        v_new = v.copy()

        # calculating pressure poisson for each time step
        p = pressure_poisson(p, dx, dy, rho, u, v, dt, nit)

        # implementing the discretized momentum equations for u and v
        u[1:-1, 1:-1] = (u_new[1:-1, 1:-1] - 
                         u_new[1:-1, 1:-1] * (dt / dx) * 
                         (u_new[1:-1, 1:-1] - u_new[1:-1, 0:-2]) - 
                         v_new[1:-1, 1:-1] * (dt / dy) * 
                         (u_new[1:-1, 1:-1] - u_new[0:-2, 1:-1]) - 
                         (dt / (rho * 2 * dx)) * 
                         (p[1:-1, 2:] - p[1:-1, 0:-2]) + 
                         nu * ((dt / dx**2) * 
                               (u_new[1:-1, 2:] - 
                                2 * u_new[1:-1, 1:-1] + u_new[1:-1, 0:-2]) + 
                                (dt / dy**2) * 
                                (u_new[2:, 1:-1] - 
                                 2 * u_new[1:-1, 1:-1] + u_new[0:-2, 1:-1])))
        
        v[1:-1, 1:-1] = (v_new[1:-1, 1:-1] - 
                         u_new[1:-1, 1:-1] * (dt / dx) * 
                         (v_new[1:-1, 1:-1] - v_new[1:-1, 0:-2]) - 
                         v_new[1:-1, 1:-1] * (dt / dy) * 
                         (v_new[1:-1, 1:-1] - v_new[0:-2, 1:-1]) - 
                         (dt / (rho * 2 * dy)) * 
                         (p[2:, 1:-1] - p[0:-2, 1:-1]) + 
                         nu * ((dt / dx**2) * 
                               (v_new[1:-1, 2:] - 
                                2 * v_new[1:-1, 1:-1] + v_new[1:-1, 0:-2]) + 
                                (dt / dy**2) * 
                                (v_new[2:, 1:-1] - 
                                 2 * v_new[1:-1, 1:-1] + v_new[0:-2, 1:-1])))

        # applying boundary conditions
        u[0, :] = 0
        u[:, 0] = 0
        u[:, -1] = 0
        u[-1, :] = 1 # velocity on cavity lid is set to 1
        v[0, :] = 0
        v[-1, :] = 0
        v[:, 0] = 0
        v[:, -1] = 0

    return u, v, p

# plotting cavity flow
fig = plt.figure(figsize = (15, 10)) # figure to plot graphs
title_height = 1.05 # to set the y-coordinate of each subplot title

# plotting the cavity flow with 100 timesteps using a quiver plot
nt = 100
u, v, p = cavity_flow(nt, u, v, dt, dx, dy, p, rho, nu)

ax1 = fig.add_subplot(3, 3, 1)
cf1 = ax1.contourf(X, Y, p, alpha = 0.5, cmap = cm.viridis) # pressure field as a contour
fig.colorbar(cf1)
ax1.contour(X, Y, p, cmap = cm.viridis) # pressure field outlines
# calling quiver with parameters X[::2, ::2], Y[::2, ::2], u[::2, ::2], v[::2, ::2]
# plots the arrows at every other point in each array
ax1.quiver(X[::2, ::2], Y[::2, ::2], u[::2, ::2], v[::2, ::2])
ax1.set_xlabel('X')
ax1.set_ylabel('Y')
ax1.set_title(f"cavity flow with {nt} timesteps (quiver plot)", y = title_height)

# plotting the cavity flow with 700 timesteps using a quiver plot
nt = 700
u, v, p = cavity_flow(nt, u, v, dt, dx, dy, p, rho, nu)

ax2 = fig.add_subplot(3, 3, 5)
cf2 = ax2.contourf(X, Y, p, alpha = 0.5, cmap = cm.viridis) # pressure field as a contour
fig.colorbar(cf2)
ax2.contour(X, Y, p, cmap = cm.viridis) # pressure field outlines
# calling quiver with parameters X[::2, ::2], Y[::2, ::2], u[::2, ::2], v[::2, ::2]
# plots the arrows at every other point in each array
ax2.quiver(X[::2, ::2], Y[::2, ::2], u[::2, ::2], v[::2, ::2])
ax2.set_xlabel('X')
ax2.set_ylabel('Y')
ax2.set_title(f"cavity flow with {nt} timesteps (quiver plot)", y = title_height)

# plotting the cavity flow using a streamplot
u, v, p = cavity_flow(nt, u, v, dt, dx, dy, p, rho, nu)

ax3 = fig.add_subplot(3, 3, 9)
cf3 = ax3.contourf(X, Y, p, alpha = 0.5, cmap = cm.viridis) # pressure field as a contour
fig.colorbar(cf3)
ax3.contour(X, Y, p, cmap = cm.viridis) # pressure field outlines
plt.streamplot(X, Y, u, v)
ax3.set_xlabel('X')
ax3.set_ylabel('Y')
ax3.set_title(f"cavity flow using a streamplot", y = title_height)
ax3.set_xlim(0, 2)
ax3.set_ylim(0, 2)

plt.show()