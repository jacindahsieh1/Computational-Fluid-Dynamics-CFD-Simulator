import matplotlib.pyplot as plt
import numpy as np

def data_visualization(u, v, X, Y, p = None):
    fig, ax = plt.subplots()

    speed = np.sqrt(u**2 + v**2) # magnitude of velocity

    # create a filled contour map of the magnitude of velocity (speed)
    # the colormap 'viridis' colors the contour map with the spectrum of 
    # colors in the color map 'viridis'
    contour = ax.contourf(X, Y, speed, cmap = 'viridis')

    # adding a colorbar for the filled contour map of the magnitude of
    # velocity, plotted on the same axes
    fig.colorbar(contour, ax = ax, label = '|velocity|')

    # if pressure is an array that varies in values, draw a contour map
    # of just the pressure lines (this way it does not cover the contour map
    # of the velocity)
    # np.ptp(p) > 0 checks that the difference in max and min values in 
    # array p is greater than 0
    if p is not None and np.ptp(p) > 0:
        # no need for the contour map to be assigned to a variable because it
        # will not be referenced later in the code
        ax.contour(X, Y, p)

    # plotting the streamlines of velocity
    ax.streamplot(X, Y, u, v)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    plt.show()