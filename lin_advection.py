import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm # matplotlib's bult in colormaps

from init import init

# initializing the grid
Lx, Ly, nx, ny, dx, dy, X, Y, u, v, p = init()
# dx is the spatial step

"""
1d linear advection/convection: math and variables highlighted
in documentation under Phase 2 (11/26/2026)
"""
# declaring variables
nt = 25 # total number of timesteps
dt = 0.025 # amount of time between each timestep
c =  1 # wave speed (the speed at which info travels)
C = c * dt / dx # CFL condition

# creating an array of ones for the velocity u
u = np.ones(nx)

# setting the velocities in the range x = 0.5 to x = 1 to u = 2
# 0.5/dx and 1/dx uses the correct spatial steps for the range
# *initial values are not concrete values and are used to make
# *changes in the graph visible
u[int(0.5/dx): int((1/dx) + 1)] = 2

fig = plt.figure(figsize = (10, 10)) # creating a new figure to plot graphs

# plotting velocity function -- produces a "hat function"
ax1 = fig.add_subplot(2, 2, 1)
ax1.plot(np.linspace(0, 2, nx), u)
ax1.set_title('1D "hat function"')
ax1.set_xlabel('x')
ax1.set_ylabel('y')

# implementing convection equation 
for n in range(nt):
    u_new = u.copy() # a new array for u to store results of the equation
    for i in range (1, nx):
        u[i] = u_new[i] - C * (u_new[i] - u_new[i - 1])

# plotting velocity convection function
ax2 = fig.add_subplot(2, 2, 2)
ax2.plot(np.linspace(0, 2, nx), u)
ax2.set_title('1D convection equation approx')
ax2.set_xlabel('x')
ax2.set_ylabel('y')

"""
2d linear advection/convection: math and variables highlighted
in documentation under Phase 2 (12/01/2026), uses 3d plotting
"""
# re-initializing the grid -- the nx and ny values are different from 1d
Lx, Ly, nx, ny, dx, dy, X, Y, u, v, p = init(nx = 81, ny = 81)

# declaring variables
nt = 100 # total number of timesteps
c = 1 # wave speed
sigma = 0.2 # parameter, used for defining dt
dt = sigma * dx # amount of time between each timestep
Cx = c * dt / dx # CFL condition for x-direction
Cy = c * dt / dy # CFL condition for y-direction

# creating a 2d array of ones for the velocity u
u = np.ones((ny, nx)) # y-axis represents the rows, x-axis represents the columns

# using the same logic and initial conditions as 1d, set the velocities in 
# the range x = 0.5 to x = 1 and y = 0.5 to y = 1 to u = 2
# 0.5/dx, 1/dx, 0.5/dy, 1/dy uses the correct spatial steps for the ranges
u[int(0.5/dy): int((1/dy) + 1), int(0.5/dx): int((1/dx) + 1)] = 2

# plotting the "hat function" in 3d
ax3 = fig.add_subplot(2, 2, 3, projection = '3d')
ax3.plot_surface(X, Y, u, cmap = cm.viridis)
ax3.set_title('2D "hat function"', y = -0.15) # sets title on bottom of graph
ax3.set_xlabel('x')
ax3.set_ylabel('y')
ax3.set_zlabel('z')

# implementing convection equation in 3d
for n in range(nt + 1):
    u_new = u.copy() # a new array for u to store the results of the equation
    rows, cols = u.shape # getting the number of rows and columns in velocity array
    for j in range(1, rows):
        for i in range(1, cols):
            u[j, i] = (u_new[j, i] - 
                       (Cx * (u_new[j, i] - u_new[j, i - 1])) - 
                       (Cy * (u_new[j, i] - u_new[j - 1, i])))

            # applying boundary conditions
            u[0, :] = 1
            u[-1, :] = 1
            u[:, 0] = 1
            u[:, -1] = 1

# plotting velocity convection function in 3d
ax4 = fig.add_subplot(2, 2, 4, projection = '3d')
ax4.plot_surface(X, Y, u, cmap = cm.viridis)
ax4.set_title("2D convection equation approx", y = -0.15) # sets title on bottom of graph
ax4.set_xlabel('x')
ax4.set_ylabel('y')
ax4.set_zlabel('z')

plt.show()