import numpy as np
import matplotlib.pyplot as plt

from init import init

## initializing the grid
Lx, Ly, nx, ny, dx, dy, X, Y, u, v, p = init()
# dx is the spatial step

"""
1d diffusion: math and variables highlighted in documentation 
under Phase 2 (11/27/2026)
"""
## declaring variables
## nu, sigma, and dt values provided by "CFD Python: 12 steps to Navier-Stokes"
nt = 20 # total number of timesteps
nu = 0.3 # value of viscosity
sigma = 0.2 # parameter, used for defining dt
dt = sigma * dx**2 / nu # amount of time between each timestep

# creating an array of ones for velocity u
u = np.ones(nx)

# setting the velocities in the range x = 0.5 to x = 1 to 2
# 0.5/dx and 1/dx uses the correct spatial steps for the range
u[int(0.5/dx): int((1/dx) + 1)] = 2

# implementing diffusion equation 
for n in range(nt):
    u_new = u.copy() # a new array for u to store results of the equation
    for i in range (1, nx - 1):
        u[i] = u_new[i] + (nu * dt)/(dx**2) * (u_new[i + 1] - 2 * u_new[i] + u_new[i - 1])

# plotting velocity function
plt.plot(np.linspace(0, 2, nx), u)
plt.show()