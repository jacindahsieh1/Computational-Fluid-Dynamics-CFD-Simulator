import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm # matplotlib's bult in colormaps

from init_tutorial import init

# initializing the grid
Lx, Ly, nx, ny, dx, dy, X, Y, u, v, p = init()
# dx is the spatial step

"""
1d nonlinear advection/convection: math and variables highlighted
in documentation under Phase 2 (11/27/2026)

same code as in lin_advection.py but with a different equation
"""
# declaring variables
nt = 25 # total number of timesteps
dt = 0.025 # amount of time between each timestep

# creating an array of ones for velocity u
u = np.ones(nx)

# setting the velocities in the range x = 0.5 to x = 1 to 2
# 0.5/dx and 1/dx uses the correct spatial steps for the range
u[int(0.5/dx): int((1/dx) + 1)] = 2

fig = plt.figure(figsize = (15, 10)) # creating a figure to plot graphs

# plotting velocity function -- produces a "hat function"
ax1 = fig.add_subplot(2, 3, 1)
ax1.plot(np.linspace(0, 2, nx), u)
ax1.set_title('1D "hat function"')
ax1.set_xlabel('x')
ax1.set_ylabel('y')

# implementing convection equation 
for n in range(nt):
    u_new = u.copy() # a new array for u to store results of the equation
    for i in range (1, nx):
        u[i] = u_new[i] - u_new[i] * dt / dx * (u_new[i] - u_new[i - 1])

# plotting velocity convection function
ax2 = fig.add_subplot(2, 3, 2)
ax2.plot(np.linspace(0, 2, nx), u)
ax2.set_title('1D convection equation approx')
ax2.set_xlabel('x')
ax2.set_ylabel('y')

"""
2d nonlinear advection/convection: math and variables highlighted
in documentation under Phase 2 (12/05/2026)
"""
## re-initializing the grid -- nx and ny are different from 1d
Lx, Ly, nx, ny, dx, dy, X, Y, u, v, p = init(nx = 101, ny = 101)
# dx is the spatial step

# declaring variables
nt = 80 # total number of timesteps
c = 1 # wave speed
sigma = 0.2 # parameter, used for defining dt
dt = sigma * dx # amount of time between each timestep

# creating arrays of ones for velocity u, v
u = np.ones((ny, nx))
v = np.ones((ny, nx))

# using the same logic and initial conditions as 1d, set the velocities in 
# the range x = 0.5 to x = 1 and y = 0.5 to y = 1 to u, v = 2
# 0.5/dx, 1/dx, 0.5/dy, 1/dy uses the correct spatial steps for the ranges
u[int(0.5/dy): int((1/dy) + 1), int(0.5/dx): int((1/dx) + 1)] = 2
v[int(0.5/dy): int((1/dy) + 1), int(0.5/dx): int((1/dx) + 1)] = 2

# plotting the 2d "hat function"
ax3 = fig.add_subplot(2, 3, 4, projection = '3d')
ax3.plot_surface(X, Y, u, cmap = cm.viridis)
ax3.set_title('2D "hat function"', y = -0.15) # sets title on bottom of graph
ax3.set_xlabel('x')
ax3.set_ylabel('y')
ax3.set_zlabel('z')

# implementing 2d convection equation
for n in range(nt + 1):
    # new arrays for u and v to store the results of the equations
    u_new = u.copy()
    v_new = v.copy()

    rows, cols = u.shape # getting number of rows and columns in velocity array
    for j in range(1, rows):
        for i in range(1, cols):
            u[j, i] = (u_new[j, i] - 
                       ((u_new[j, i] * dt / dx) * (u_new[j, i] - u_new[j, i - 1])) - 
                       ((v_new[j, i] * dt / dy) * (u_new[j, i] - u_new[j - 1, i])))
            v[j, i] = (v_new[j, i] - 
                        ((u_new[j, i] * dt / dx) * (v_new[j, i] - v_new[j, i - 1])) - 
                        ((v_new[j, i] * dt / dy) * (v_new[j, i] - v_new[j - 1, i])))

    # applying boundary conditions
    u[0, :] = 1
    u[-1, :] = 1
    u[:, 0] = 1
    u[:, -1] = 1

    v[0, :] = 1
    v[-1, :] = 1
    v[:, 0] = 1
    v[:, -1] = 1

# plotting 2d velocity convection equation: u
ax4 = fig.add_subplot(2, 3, 5, projection = '3d')
ax4.plot_surface(X, Y, u, cmap = cm.viridis)
ax4.set_title("2D convection equation approx for u", y = -0.15) # sets title on bottom of graph
ax4.set_xlabel('x')
ax4.set_ylabel('y')
ax4.set_zlabel('z')

# plotting 2d velocity convection equation: v
ax5 = fig.add_subplot(2, 3, 6, projection = '3d')
ax5.plot_surface(X, Y, v, cmap = cm.viridis)
ax5.set_title("2D convection equation approx for v", y = -0.15) # sets title on bottom of graph
ax5.set_xlabel('x')
ax5.set_ylabel('y')
ax5.set_zlabel('z')

plt.show()