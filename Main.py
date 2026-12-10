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
    Claude.ai -- used for helping with creating an outline and debugging
    Lorena A. Barba -- online blog article titled "CFD Python: 12 steps to
                        Navier-Stokes" used as reference 
                        (https://lorenabarba.com/blog/cfd-python-12-steps-to-navier-stokes/)
    * documentation found at https://docs.google.com/document/d/1W1JeR6b1kEkTl3R43A3dR9jcDNqIuvganvVVKDu76h4/edit?usp=sharing
    * GitHub repository found at https://github.com/jacindahsieh1/Computational-Fluid-Dynamics-CFD-Simulator 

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
from matplotlib import cm
from matplotlib.animation import FuncAnimation

from init import init
from layer_builder import solid_layer, neighboring_solid_layer
from flow_around_obstacles import channel_flow
# from data_visualization import data_visualization # --> used for debugging

def main():
    # printing introduction to program
    print("Welcome to the 2d CFD simulator!")
    print("Here is a list of objects you can place inside the simulation to test " \
            "airflow:")

    # printing available shapes and getting user input
    shapes = ["Cube", "Sphere", "None"]
    for index, object in enumerate(shapes):
        print(f"{index + 1}: {object}")
    shape_num = 0

    # error check #1
    while shape_num > len(shapes) or shape_num < 1:
        shape_num = input("Enter the number corresponding to the object"
                " you would like to test: ")
        if shape_num.isdigit():
            shape_num = int(shape_num)
            if shape_num > len(shapes) or shape_num < 1: 
                print(f"Please enter a number between 1 and {len(shapes)}.")
        else:
            shape_num = 0
            print(f"Please enter a number between 1 and {len(shapes)}.")

    # getting user selected shape
    shape = shapes[shape_num - 1].lower()
  
    ## declaring variables
    # initializing the grid
    Lx, Ly, nx, ny, dx, dy, X, Y, u, v, p = init(nx = 41, ny = 41)
    # dx is the spatial step
    nt = 10 # total number of timesteps
    rho = 1 # fluid density
    nu = 0.1 # viscosity
    f = 1 # source term
    dt = 0.001 # amount of time between each timestep

    udiff = 1 # difference between no momentum u and calculated momentum u
    target = 0.00002 # target difference between actual and calculated momentum u

    # a lower size for the shape causes the sphere to look jagged and not like a 
    # circle -- I believe this is because a smaller size results in a smaller
    # diameter, which means there are less pixels/blocks to form a smooth curve
    solid = solid_layer(X, Y, shape = shape, size = 0.5)
    neighbor = neighboring_solid_layer(solid) # updated cells next to solid
    u, v, p = channel_flow(udiff, target, p, dx, dy, rho, u, v, dt, f, nu, solid, neighbor)

    # plotting channel flow
    fig = plt.figure(figsize = (15, 6)) # making a figure to plot graphs
    fig.suptitle(f"airflow velocity (u, v) for the selected {shape}")

    # plotting arrows at every 3rd point
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.quiver(X[::3, ::3], Y[::3, ::3], u[::3, ::3], v[::3, ::3]) # arrows
    ax1.contourf(X, Y, solid.astype(float), levels = [0.5, 1.5], colors = 'gray') # object
    ax1.set_title('every 3rd point plotted')

    # plotting arrows at every point
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.quiver(X, Y, u, v) # arrows
    ax2.contourf(X, Y, solid.astype(float), levels = [0.5, 1.5], colors = 'gray') # object
    ax2.set_title('every point plotted')

    plt.show()

if __name__ == "__main__":
    main()