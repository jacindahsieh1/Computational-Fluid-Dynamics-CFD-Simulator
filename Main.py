"""
Course Number: ENGR 13300
Semester: Fall 2026

Description:
    Replace this line with a description of your program.

Assignment Information:
    Assignment:     10.2 Individual Project Code
    Team ID:        SC3 - 19 (e.g. LC1 - 01; for section LC1, team 01)
    Author:         Jacinda Hsieh, hsieh153@purdue.edu
    Date:           12/10/2026

Contributors:
    Claude.ai -- used for helping with creating an outline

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

# libraries covered in course: NumPy, Matplotlib (pyplot)
# modules NOT covered in course: Matplotlib Animation
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

""" consider putting this function in a separate file """
#def data_visualization(u, v, X, Y, px, py):
def data_visualization(u, v, X, Y):
    fig, ax = plt.subplots()
    ax.streamplot(X, Y, u, v)
    #ax.streamplot(X, Y, u, v, (px, py))
    plt.show()

def main():
    ## defining the grid
    # domain size (x and y components)
    Lx, Ly = 1.0, 1.0

    # number of points in x and y
    nx, ny = 41, 41

    # grid spacing
    dx = Lx / (nx - 1)
    dy = Ly / (ny - 1)

    # creating xy grid
    x = np.linspace(0, Lx, nx) # x-coordinates
    y = np.linspace(0, Ly, ny) # y-coordinates
    X, Y = np.meshgrid(x, y) # combining coordinates into a grid

    ## creating data layout
    # velocity
    u = np.zeros(Lx, dtype = float) # x component
    v = np.zeros(Ly, dtype = float) # y component
    U, V = np.meshgrid(u, v) # combining components into a grid

    # pressure
    p = np.zeros((nx, ny), dtype = float)
    #print(p[1])
    data_visualization(U, V, X, Y)
    #data_visualization(u, v, X, Y, (p[1], p[0]))

if __name__ == "__main__":
    main()