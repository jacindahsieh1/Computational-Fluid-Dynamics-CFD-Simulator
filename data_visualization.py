"""
Course Number: ENGR 13300
Semester: Fall 2026

Description:
    This program implements a UDF that displays the filled contour map
    of speed, the contour lines of pressure, and the streamlines of velocity

Assignment Information:
    Assignment:     10.2 Individual Project Code
    Team ID:        SC3 - 19 (e.g. LC1 - 01; for section LC1, team 01)
    Author:         Jacinda Hsieh, hsieh153@purdue.edu
    Date:           12/10/2026

Contributors:
    Claude.ai -- used for helping with creating an outline and debugging

    Name, login@purdue [repeat for each]

    My contributor(s) helped me:
    [ ] understand the assignment expectations without
        telling me how they will approach it.
    [ ] understand different ways to think about a solution
        without helping me plan my solution.
    [x] think through the meaning of a specific error or
        bug present in my code without looking at my code.
    Note that if you helped somebody else with their code, you
    have to list that person as a contributor here as well.

Academic Integrity Statement:
    I have not used source code obtained from any unauthorized
    source, either modified or unmodified; nor have I provided
    another student access to my code.  The project I am
    submitting is my own original work.
"""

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