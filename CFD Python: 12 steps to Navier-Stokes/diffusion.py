import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm # matplotlib's bult in colormaps

from init_tutorial import init

# initializing the grid
Lx, Ly, nx, ny, dx, dy, X, Y, u, v, p = init()
# dx is the spatial step

"""
1d diffusion: math and variables highlighted in documentation 
under Phase 2 (11/27/2026)
"""
# declaring variables
# nu, sigma, and dt values provided by "CFD Python: 12 steps to Navier-Stokes"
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

fig = plt.figure(figsize = (15, 10)) # creating a figure to plot graphs

# plotting velocity function
ax1 = fig.add_subplot(3, 3, 1)
ax1.plot(np.linspace(0, 2, nx), u)
ax1.set_title('1D diffusion equation')
ax1.set_xlabel('x')
ax1.set_ylabel('y')

"""
2d diffusion: math and variables highlighted in documentation 
under Phase 2 (12/05/2026)
"""
# re-initializing the grid
Lx, Ly, nx, ny, dx, dy, X, Y, u, v, p = init(nx = 31, ny = 31)
# dx is the spatial step

# declaring variables
nt = 17 # total number of timesteps
nu = 0.05 # value of viscosity
sigma = 0.25 # parameter, used for defining dt
dt = sigma * dx * dy / nu # amount of time between each timestep

# creating an array of ones for velocity u
u = np.ones((ny, nx))

# using the same logic and initial conditions as 1d, set the 
# velocities in the range x = 0.5 to x = 1 and y = 0.5 to y = 1 to u = 2
# 0.5/dx and 1/dx, 0.5/dy and 1/dy uses the correct spatial steps for the range
u[int(0.5/dy): int((1/dy) + 1), int(0.5/dx): int((1/dx) + 1)] = 2

# "hat function" in 3d to verify initial conditions
ax2 = fig.add_subplot(3, 3, 4, projection = '3d')
ax2.plot_surface(X, Y, u, cmap = cm.viridis)
ax2.set_xlim(0, 2)
ax2.set_ylim(0, 2)
ax2.set_zlim(1, 2.5)
ax2.set_xlabel('x')
ax2.set_ylabel('y')
ax2.set_zlabel('z')

# set plot title location to the right and middle of the plot assuming 1x2 dimensions
# dimensions
ax2.set_title('2D initial condition "hat function"', x = 2, y = 0.5)

# implementing 2d diffusion equation
# UDF to control varying timesteps
def diffuse(nt, fig, pos):
    # creating a new array of ones for velocity with corresponding initial conditions
    # for every call of this UDF
    u = np.ones((ny, nx))
    u[int(0.5/dy): int((1/dy) + 1), int(0.5/dx): int((1/dx) + 1)] = 2

    for n in range(nt + 1):
        u_new = u.copy() # a new array for u to store the results of the equation
        rows, cols = u.shape # getting number of rows and columns in velocity array
        for j in range(1, rows - 1):
            for i in range(1, cols - 1):
                u[j, i] = (u_new[j, i] + 
                ((nu * dt / dx**2) * (u_new[j, i + 1] - 
                                    2 * u_new[j, i] + 
                                    u_new[j, i - 1])) +
                ((nu * dt / dy**2) * (u_new[j + 1, i] - 
                                    2 * u_new[j, i] + 
                                    u_new[j - 1, i])))

        # applying boundary conditions
        u[0, :] = 1
        u[-1, :] = 1
        u[:, 0] = 1
        u[:, -1] = 1

    # add the parameter ax as a subplot in the inputted position of an existing figure
    if isinstance(pos, tuple):
        ax = fig.add_subplot(*pos, projection = '3d') # asterisk unpacks the pos tuple
    else:
        ax = fig.add_subplot(pos, projection = '3d')

    # plotting 2d diffusion function
    ax.plot_surface(X, Y, u, cmap = cm.viridis)
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.set_zlim(1, 2.5)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_zlabel('z')
    ax.set_title(f'2D diffusion equation with {nt} timesteps', y = -0.3)

# implemented 2d diffusion equation with 10 total timesteps
diffuse(10, fig, (3, 3, 7))

# implemented 2d diffusion equation with 14 total timesteps
diffuse(14, fig, (3, 3, 8))

# implemented 2d diffusion equation with 50 total timesteps
diffuse(50, fig, (3, 3, 9))

#plt.tight_layout()  
plt.show()