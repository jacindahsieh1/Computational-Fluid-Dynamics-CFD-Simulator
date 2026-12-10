"""
Course Number: ENGR 13300
Semester: Fall 2026

Description:
    This program calculates and displays the velocity vector field of a fluid's flow
    within a square grid.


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
    * documentation at https://docs.google.com/document/d/1W1JeR6b1kEkTl3R43A3dR9jcDNqIuvganvVVKDu76h4/edit?usp=sharing
    * GitHub repository at https://github.com/jacindahsieh1/Computational-Fluid-Dynamics-CFD-Simulator 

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
# concepts not covered in course: quiver and contour plots
import matplotlib.pyplot as plt

# UDF imports
from ip_ind_init_hsieh153 import init
from ip_ind_layer_builder_hsieh153 import solid_layer, neighboring_solid_layer
from ip_ind_flow_around_obstacles_hsieh153 import channel_flow

# uses a try except block to return true if a string can be passed as a float
# and return false if a string cannot be passed as a float
def is_valid_num(str):
    try:
        float(str)
        return True
    except ValueError:
        return False

def main():
    # initializing the grid (UDF 1)
    Lx, dx, dy, X, Y, u, v, p = init() # dx is the spatial step

    # printing introduction to program
    print("\nWelcome to the 2D Computational Fluid Dynamics (CFD) simulator! \n")
    print("Here is a list of objects you can place inside the simulation to test " \
            "airflow:")

    # printing available shapes and getting user input
    shapes = ["None", "Cube", "Sphere"]
    for index, object in enumerate(shapes):
        print(f"{index + 1}: {object}")
    print() # blank line to separate list of objects and input questions

    # initializing input number corresponding to shape
    shape_num = -1

    # error check #1: presence of an object
    while shape_num > len(shapes) or shape_num < 1:
        shape_num = input("Enter the number corresponding to the object"
                " you would like to test: ")
        if shape_num.isdigit():
            shape_num = int(shape_num)
            if shape_num > len(shapes) or shape_num < 1: 
                print(f"Please enter a number between 1 and {len(shapes)}.")
        else:
            shape_num = -1
            print(f"Please enter a number between 1 and {len(shapes)}.")

    # getting user selected shape
    shape = shapes[shape_num - 1].lower()

    # initializing size and location of object
    size = None
    x_center = None
    y_center = None

    if shape != "none":
        # error check #2: size of object
        # initializing unset size to enter while loop
        size = -1

        # size restraints arbitrarily set to be 0.5 within the walls of the grid
        # to ensure visibility of the airflow arrows
        while size > (Lx - 0.5) or size < 0.5:
            if shape == "sphere":
                size = input(f"Enter a number between 0.5 and {Lx - 0.5} for" \
                             " the length of your sphere's diameter: ")
            else:
                size = input(f"Enter a number between 0.5 and {Lx - 0.5} for" \
                             " the length of your cube's sides: ")

            if is_valid_num(size): # UDF 2
                size = (float)(size)
                if size > (Lx - 0.5) or size < 0.5:
                    print(f"Please enter a number between 0.5 and {Lx - 0.5}.")
            else:
                size = 0
                print(f"Please enter a number between 0.5 and {Lx - 0.5}.")

        # error check #3: location of object
        # create a dictionary to hold each location with values stored as 
        # [x_center, y_center]
        locs = {
            "top left": [Lx / 4, Lx - Lx / 4],
            "top middle": [Lx / 2, Lx - Lx / 4],
            "top right": [Lx - Lx / 4, Lx - Lx / 4],
            "left": [Lx / 4, Lx / 2],
            "middle": [Lx / 2, Lx / 2],
            "right": [Lx - Lx / 4, Lx / 2],
            "bottom left": [Lx / 4, Lx / 4],
            "bottom middle": [Lx / 2, Lx / 4],
            "bottom right": [Lx - Lx / 4, Lx / 4]
            }

        print("\nHere is a list of locations you can choose to have your object at: ")
        for key in locs:
            print(key)
        print() # blank line to separate list of locations and input questions

        # initializing unset center values to enter while loop
        x_center = -1
        y_center = -1

        # limits set to Lx / 4 because it's the lowest value the centers can have for the 
        # object to be set an equal distance away from two sides of the grid at once
        while x_center < Lx / 4 or y_center < Lx / 4:
            loc = input("Enter the location you would like your object to be at: ").lower()
            if loc in locs:
                x_center = locs[loc][0]
                y_center = locs[loc][1]
            else:
                print("Please enter a valid location.")

        if size / 2 > Lx / 4 and loc != "middle":
            print("WARNING: your object will be sticking out of frame!")

    print("\ncalculating and plotting airflow now, this will take a minute... \n")

    ## declaring variables
    rho = 1 # fluid density
    nu = 0.1 # viscosity
    f = 1 # source term
    dt = 0.001 # amount of time between each timestep
    udiff = 1 # difference between no momentum u and calculated momentum u
    target = 0.00002 # target difference between actual and calculated momentum u

    # a lower size for the shape causes the sphere to look jagged and not like a 
    # circle -- I believe this is because a smaller size results in a smaller
    # diameter, which means there are less pixels/blocks to form a smooth curve
    solid = solid_layer(X, Y, 
                        shape = shape, 
                        size = size, 
                        x_center = x_center, 
                        y_center = y_center) # UDF 3
    neighbor = neighboring_solid_layer(solid) # updated cells next to solid, UDF 4
    u, v, p = channel_flow(udiff, 
                           target, 
                           p, 
                           dx, dy, 
                           rho, 
                           u, v, 
                           dt, 
                           f, 
                           nu, 
                           solid, 
                           neighbor) # velocity and pressure, UDF 5

    # plotting channel flow
    fig = plt.figure(figsize = (15, 6)) # making a figure to plot graphs

    if shape == "none":
        fig.suptitle("airflow velocity (u, v) for no obstacles")
    else:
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