import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm # matplotlib's bult in colormaps

from init_tutorial import init

# initializing the grid
Lx, Ly, nx, ny, dx, dy, X, Y, u, v, p = init(nx = 31, ny = 31)
# dx is the spatial step

"""
2d Laplace equation: math and variables highlighted in documentation 
under Phase 2 (12/07/2026)
"""

# variable declarations
c = 1 # wave speed
x = np.linspace(0, 2, nx) # different value than what is calculated in init
y = np.linspace(0, 1, ny) # different value than what is calculated in init

# initial condition
p = np.zeros((ny, nx)) # array of zeros for p value

# boundary conditions for the initial conditions
p[:, 0] = 0 # p = 0 when x = 0
p[:, -1] = y # p = y when x = 2 to produce a linear shape
p[0, :] = p[1, :] # dp/dy = 0 when y = 0
p[-1, :] = p[-2, :] # dp/dy = 0 when y = 1

# creating a figure to plot graphs
fig = plt.figure(figsize=(15, 10))

# plotting initial condition
ax1 = fig.add_subplot(1, 2, 1, projection = '3d')
X, Y = np.meshgrid(x, y)
ax1.plot_surface(X, Y, p, cmap = cm.viridis)
ax1.set_xlim(0, 2)
ax1.set_ylim(0, 1)
ax1.set_zlim(0, 1)
ax1.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
ax1.set_xlabel('x')
ax1.set_ylabel('y')
ax1.set_zlabel('z')
ax1.set_title('2D Laplace equation initial conditions')

# setting the lowest value the p matrix can have between 2
# consecutive iterations before finalizing the value p
target_diff = 1e-4
current_diff = 1 # current value between 2 consec. iterations

# implementing discretized equation for p
while current_diff > target_diff:
    p_new = p.copy() # new array for p to store the result of the equation

    p[1:-1, 1:-1] = ((dy**2 * (p_new[1:-1, 2:] + p_new[1:-1, 0:-2]) + 
                      dx**2 * (p_new[2:, 1:-1] + p_new[0:-2, 1:-1])) / 
                    (2 * (dx**2 + dy**2)))

    # boundary conditions
    p[:, 0] = 0 # p = 0 when x = 0
    p[:, -1] = y # p = y when x = 2 to produce a linear shape
    p[0, :] = p[1, :] # dp/dy = 0 when y = 0
    p[-1, :] = p[-2, :] # dp/dy = 0 when y = 1

    current_diff = (np.sum(np.abs(p) - np.abs(p_new)) / np.sum(np.abs(p_new)))

# plotting implemented Laplace equation
ax2 = fig.add_subplot(1, 2, 2, projection = '3d')
ax2.plot_surface(X, Y, p, cmap = cm.viridis)
ax2.set_xlim(0, 2)
ax2.set_ylim(0, 1)
ax2.set_zlim(0, 1)
ax2.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
ax2.set_xlabel('x')
ax2.set_ylabel('y')
ax2.set_zlabel('z')
ax2.set_title('2D Laplace equation approx')

plt.show()