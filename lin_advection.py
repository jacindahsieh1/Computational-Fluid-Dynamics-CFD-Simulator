import numpy as np
import matplotlib.pyplot as plt

from init import init

# initializing the grid
Lx, Ly, nx, ny, dx, dy, X, Y, u, v, p = init()
# dx is the spatial step

"""
1d linear advection/convection: math and variables highlighted
in documentation under Phase 2 (11/26/2026)
"""
nt = 25 # total number of timesteps
dt = 0.025 # amount of time between each timestep
c =  1 # wave speed (the speed at which info travels)

# creating an array of ones for the velocity u
u = np.ones(nx)

# setting the velocities in the range x = 0.5 to x = 1 to u = 2
# 0.5/dx and 1/dx uses the correct spatial steps for the range
# *initial values are not concrete values and are used to make
# *changes in the graph visible
u[int(0.5/dx): int((1/dx) + 1)] = 2

# plotting velocity function -- produces a "hat function"
fig, (ax1, ax2) = plt.subplots(2, 1)
ax1.plot(np.linspace(0, 2, nx), u)
ax1.set_title('"hat function"')

# implementing convection equation 
for n in range(nt):
    u_new = u.copy() # a new array for u to store results of the equation
    for i in range (1, nx):
        u[i] = u_new[i] - c * dt / dx * (u_new[i] - u_new[i - 1])

# plotting velocity function
ax2.plot(np.linspace(0, 2, nx), u)
ax2.set_title('convection equation approx')
plt.show()