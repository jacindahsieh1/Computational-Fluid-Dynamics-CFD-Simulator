"""
This file contains three (3) UDFs, called solid_layer, neighboring_solid_layer, and
field_neighbors, to create three separate layers adjusting the grid and (pressure)
field to accomodate for objects. The UDF solid_layer creates a 2D array of boolean
values where True corresponds to the exact coordinates an inputted object occupy on
the grid. The UDF neighboring_solid_layer creates a 2D array of boolean values where 
True corresponds to the immediate coordinates surrounding the object on the grid. The
UDF field_neighbors adjusts the field so that the two outward extending adjacent
coordinates for each point along the object's perimeter have the same value.
"""

import numpy as np

# create a layer containing the solid object, where the solid object is marked as
# the boolean value True (1)
# - (X, Y) represents the whole grid
# - shape is the string containing the shape name
#   - current shapes are cube (square), sphere (circle), or none
#   - default none
# - (x_center, y_center) represents the center of the shape in the grid
# - size is the size of the shape, default 0.25 times the length of the grid
#   - square: side length
#   - circle: diameter
def solid_layer(X, Y, shape = None, x_center = None, y_center = None, size = None):
    # setting default values
    if x_center is None:
        x_center = (X.min() + X.max()) / 2
    if y_center is None:
        y_center = (Y.min() + Y.max()) / 2
    if size is None:
        size = 0.25 * (X.max() - X.min())

    # returning arrays of True or False based on shape
    if shape == "none":
        return np.zeros(X.shape, dtype = bool)
    elif shape == "cube":
        return (np.abs(X - x_center) <= size / 2) & (np.abs(Y - y_center) <= size / 2)
    elif shape == "sphere":
        # equation of a circle: x^2 + y^2 = r^2
        return (X - x_center)**2 + (Y - y_center)**2 <= (size / 2)**2
    else:
        raise ValueError("This shape has not been added yet.")

# create a layer that displays the boolean value True (1) in the cells immediately 
# surrounding the solid
def neighboring_solid_layer(solid):
    # creating arrays of zeros with the same shape as the solid array for each 
    # direction
    solid_left = np.zeros(solid.shape, dtype = bool)
    solid_right = np.zeros(solid.shape, dtype = bool)
    solid_top = np.zeros(solid.shape, dtype = bool)
    solid_bottom = np.zeros(solid.shape, dtype = bool)

    # setting each cell in the new arrays as the corresponding cell in the solid 
    # array shifted one cell right/left/up/down --> this means that wherever the
    # new arrays display 1, there is a solid to the right/left/top/bottom, e.g.
    # wherever solid_right displays 1, there must be a solid one spot to the right
    solid_right[:, 0:-1] = solid[:, 1:]
    solid_left[:, 1:] = solid[:, 0:-1]
    solid_top[0:-1, :] = solid[1:, :]
    solid_bottom[1:, :] = solid[0:-1, :]

    # applying boundary conditions: arrays loop around from the end to the beginning
    solid_right[:, -1] = solid[:, 0]
    solid_left[:, 0] = solid[:, -1]
    solid_top[-1, :] = solid[0, :]
    solid_bottom[0, :] = solid[-1, :]

    # returning solid_right, solid_left, solid_top, and solid_bottom as a dictionary
    # to reference them individually in the UDF field_neighbors
    return {"right": solid_right, "left": solid_left, "top": solid_top, 
            "bottom": solid_bottom}

# applies the same logic as neighboring_solid_layer but in a varying field 
# (eg pressure) --> the two cells to the immediate side of the solid will have the 
# same pressure for the fluid to stay more consistent 
def field_neighbors(field, neighbors = None):
    # creating arrays of zeros with the same shape as the field array
    field_left = np.zeros(field.shape)
    field_right = np.zeros(field.shape)
    field_top = np.zeros(field.shape)
    field_bottom = np.zeros(field.shape)

    # shifting the new arrays to have a one column/row difference from the field
    field_right[:, 0:-1] = field[:, 1:]
    field_left[:, 1:] = field[:, 0:-1]
    field_top[0:-1, :] = field[1:, :]
    field_bottom[1:, :] = field[0:-1, :]

    # setting boundary conditions (same as in neighboring_solid_layer)
    field_right[:, -1] = field[:, 0]
    field_left[:, 0] = field[:, -1]
    field_top[-1, :] = field[0, :]
    field_bottom[0, :] = field[-1, :]

    # setting the cell immediately next to the solid to have the same pressure
    # as the previous cell
    if neighbors is not None:
        field_right[neighbors["right"]] = field[neighbors["right"]]
        field_left[neighbors["left"]] = field[neighbors["left"]]
        field_top[neighbors["top"]] = field[neighbors["top"]]
        field_bottom[neighbors["bottom"]] = field[neighbors["bottom"]]

    return field_right, field_left, field_top, field_bottom
