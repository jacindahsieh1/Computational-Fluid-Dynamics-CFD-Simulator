"""
This file contains one (1) UDF, called init, to initialize the base grid of size
2x2 and 41 points in both the x- and y-directions.
"""

import numpy as np

# initialization of grid
# default values: a domain size of 2.0x2.0 and 41 points in the x- and
# y directions
def init(Lx = 2.0, Ly = 2.0, nx = 41, ny = 41):
    if Lx != Ly:
        raise ValueError("Error: the grid must be a square")

    ## defining the grid
    # grid spacing
    dx = Lx / (nx - 1)
    dy = Ly / (ny - 1)

    # creating xy grid
    x = np.linspace(0, Lx, nx) # x-coordinates
    y = np.linspace(0, Ly, ny) # y-coordinates
    X, Y = np.meshgrid(x, y) # combining coordinates into a grid

    ## creating data layout
    # velocity
    u = np.zeros((ny, nx), dtype = float) # x component
    v = np.zeros((ny, nx), dtype = float) # y component

    # pressure
    p = np.zeros((ny, nx), dtype = float)

    return Lx, dx, dy, X, Y, u, v, p