import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm # matplotlib's bult in colormaps

from init_tutorial import init

"""
2d Poisson equation: math and variables highlighted in documentation 
under Phase 2 (12/07/2026)
"""

# variable declarations
nx = 50 # total number of points in the x-direction
ny = 50 # total number of points in the y-direction
nt = 100 # total number of timesteps to smooth out iniital spikes in source term

# minimum and maximum x and y values
xmin = 0
xmax = 2
ymin = 0
ymax = 1

# grid spacing
dx = (xmax - xmin) / (nx - 1)
dy = (ymax - ymin) / (ny - 1)

# initialization
p = np.zeros((ny, nx)) # pressure
b = np.zeros((ny, nx)) # source term
x = np.linspace(xmin, xmax, nx) # x coordinates
y = np.linspace(ymin, ymax, ny) # y coordinates
X, Y = np.meshgrid(x, y) # combining coordinates into a grid

# initial conditions for source term
b[int(ny / 4), int(nx / 4)] = 100
b[int(ny * 3 / 4), int(nx * 3 / 4)] = -100

# implementing Poisson equation
for n in range(nt):
    p_new = p.copy() # new array for p to store the result of the equation

    p[1:-1, 1:-1] = (((dy**2 * (p_new[1:-1, 2:] + p[1:-1, 0:-2])) + 
                      ((dx**2 * (p[2:, 1:-1] + p[0:-2, 1:-1])) - 
                       (b[1:-1, 1:-1] * dx**2 * dy**2))) / 
                       (2 * (dx**2 + dy**2)))

    # boundary conditions
    p[0, :] = 0 # p is 0 at the bottom edge of the graph
    p[ny - 1, :] = 0 # p is 0 at the top edge of the graph
    p[:, 0] = 0 # p is 0 at the left edge of the graph
    p[:, nx - 1] = 0 # p is 0 at the right edge of the graph

# graphing implemented equation
fig = plt.figure(figsize = (10, 6))
ax = fig.add_subplot(projection = '3d')
ax.plot_surface(X, Y, p, cmap = cm.viridis)
ax.set_xlim(0, 2)
ax.set_ylim(0, 2)
ax.set_zlim(-0.06, 0.06)
ax.set_xticks([0.0, 0.5, 1.0, 1.5, 2.0])
ax.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0])

ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_zlabel('z')
ax.set_title('2D Poisson equation')

plt.show()