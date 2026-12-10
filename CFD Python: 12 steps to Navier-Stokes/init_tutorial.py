# initialization of grid code used in "CFD Python: 12 steps to Navier-Stokes" tutorial
import numpy as np

# initialization of grid
# default values: a domain size of 2.0x2.0 and 41 points in the x and
# y directions
def init(Lx = 2.0, Ly = 2.0, nx = 41, ny = 41):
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

    return Lx, Ly, nx, ny, dx, dy, X, Y, u, v, p