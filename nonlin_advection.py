import numpy as np
import matplotlib.pyplot as plt

from init import init

## initializing the grid
Lx, Ly, nx, ny, dx, dy, X, Y, u, v, p = init()
# dx is the spatial step

"""
1d nonlinear advection/convection: math and variables highlighted
in documentation under Phase 2 (11/27/2026)

same code as in lin_advection.py but with a different equation
"""
## declaring variables
nt = 25 # total number of timesteps
dt = 0.025 # amount of time between each timestep

# creating an array of ones for velocity u
u = np.ones(nx)

# setting the velocities in the range x = 0.5 to x = 1 to 2
# 0.5/dx and 1/dx uses the correct spatial steps for the range
u[int(0.5/dx): int((1/dx) + 1)] = 2

# plotting velocity function -- produces a "hat function"
fig, (ax1, ax2) = plt.subplots(2, 1)
ax1.plot(np.linspace(0, 2, nx), u)
ax1.set_title('"hat function"')

# implementing convection equation 
for n in range(nt):
    u_new = u.copy() # a new array for u to store results of the equation
    for i in range (1, nx):
        u[i] = u_new[i] - u_new[i] * dt / dx * (u_new[i] - u_new[i - 1])

# plotting velocity function
ax2.plot(np.linspace(0, 2, nx), u)
ax2.set_title('convection equation approx')
plt.show()

"""
2d nonlinear advection/convection: math and variables highlighted
in documentation under Phase 2 (12/05/2026)
"""
## re-initializing the grid -- nx and ny are different from 1d
Lx, Ly, nx, ny, dx, dy, X, Y, u, v, p = init(nx = 101, ny = 101)
# dx is the spatial step

## declaring variables
nt = 80 # number of timesteps
c = 1 # wave speed
sigma = 0.2 # parameter, used for defining dt
dt = sigma * dx # amount of time between each timestep

u = np.ones((ny ,nx))
v = np.ones((ny, nx))

# using the same logic and initial conditions as 1d, set the velocities in 
# the range x = 0.5 to x = 1 and y = 0.5 to y = 1 to u = 2
# 0.5/dx, 1/dx, 0.5/dy, 1/dy uses the correct spatial steps for the ranges
u[int(0.5/dy): int((1/dy) + 1), int(0.5/dx): int((1/dx) + 1)] = 2
v[int(0.5/dy): int((1/dy) + 1), int(0.5/dx): int((1/dx) + 1)] = 2