"""
This file contains two (2) UDFs, called pressure_poisson_boundaries and channel_flow,
to calculate the pressure and velocity of the fluid. The UDF 
pressure_poisson_boundaries implements the pressure-Poisson equation, which is
provided in Lorena Barba's guide "CFD Python: 12 steps to Navier-Stokes", but with
adjusted pressure field values calculated in layer_builder to account for objects.
Similarly, the UDF channel_flow implements the momentum equations for the fluid's
velocity in both u- and v- (x- and y-) directions, provided in Barba's guide, with
adjusted pressure field values and boundary conditions to account for objects.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm # matplotlib's bult in colormaps

# importing UDFs from other files
from ip_ind_layer_builder_hsieh153 import field_neighbors

"""
channel flow logic: math and variables highlighted in documentation 
under Phase 2 (12/08/2026), pressure variables replaced with adjusted
values to account for obstacles
"""

# UDF that implements the discretized pressure poisson equation with 
# periodic boundary conditions at the edges, includes adjusted pressure for obstacles
def pressure_poisson_boundaries(p, dx, dy, rho, u, v, dt, neighbors, nit = 50):
    # uses nit instead of nt because the pressure-Poisson equation is solved within
    # one time step
    for n in range(nit):
        p_new = p.copy() # a new array to store the results of p

        # new arrays to store the results of p with a solid in the field
        # p_right is p_new shifted left, p_left is p_new shifted right, p_top is p_new
        # shifted down, p_bottom is p_new shifted up
        p_right, p_left, p_top, p_bottom = field_neighbors(p_new, neighbors)

        p[1:-1, 1:-1] = (((p_right[1:-1, 1:-1] + p_left[1:-1, 1:-1]) * dy**2 + 
                          (p_top[1:-1, 1:-1] + p_bottom[1:-1, 1:-1]) * dx**2) / 
                          (2 * (dx**2 + dy**2)) - 
                          (rho * dx**2 * dy**2) / (2 * (dx**2 + dy**2)) * 
                          ((1 / dt) * 
                           ((u[1:-1, 2:] - u[1:-1, 0:-2]) / (2 * dx) + 
                            (v[2:, 1:-1] - v[0:-2, 1:-1]) / (2 * dy)) - 
                            ((u[1:-1, 2:] - u[1:-1, 0:-2]) / (2 * dx)) * 
                            ((u[1:-1, 2:] - u[1:-1, 0:-2]) / (2 * dx)) - 
                            2 * ((u[2:, 1:-1] - u[0:-2, 1:-1]) / (2 * dy)) * 
                            ((v[1:-1, 2:] - v[1:-1, 0:-2]) / (2 * dx)) - 
                            ((v[2:, 1:-1] - v[0:-2, 1:-1]) / (2 * dy)) * 
                            ((v[2:, 1:-1] - v[0:-2, 1:-1]) / (2 * dy))))

        # applying boundary conditions
        # at x = 2
        p[1:-1, -1] = (((p_right[1:-1, -1] + p_left[1:-1, -1]) * dy**2 + 
                        (p_top[1:-1, -1] + p_bottom[1:-1, -1]) * dx**2) / 
                        (2 * (dx**2 + dy**2)) - 
                        (rho * dx**2 * dy**2) / (2 * (dx**2 + dy**2)) * 
                        ((1/dt) * 
                         ((u[1:-1, 0] - u[1:-1, -2]) / (2 * dx) +
                         (v[2:, -1] - v[0:-2, -1]) / (2 * dy)) -
                         ((u[1:-1, 0] - u[1:-1, -2]) / (2 * dx) *
                         (u[1:-1, 0] - u[1:-1, -2]) / (2 * dx)) - 
                         2 * ((u[2:, -1] - u[0:-2, -1]) / (2 * dy)) * 
                         ((v[1:-1, 0] - v[1:-1, -2]) / (2 * dx)) - 
                         ((v[2:, -1] - v[0:-2, -1]) / (2 * dy)) * 
                         ((v[2:, -1] - v[0:-2, -1]) / (2 * dy))))
        
        # at x = 0
        p[1:-1, 0] = (((p_right[1:-1, 0] + p_left[1:-1, 0]) * dy**2 + 
                        (p_top[1:-1, 0] + p_bottom[1:-1, 0]) * dx**2) / 
                        (2 * (dx**2 + dy**2)) - 
                        (rho * dx**2 * dy**2) / (2 * (dx**2 + dy**2)) * 
                        ((1/dt) * 
                         ((u[1:-1, 1] - u[1:-1, -1]) / (2 * dx) +
                         (v[2:, 0] - v[0:-2, 0]) / (2 * dy)) -
                         ((u[1:-1, 1] - u[1:-1, -1]) / (2 * dx) *
                         (u[1:-1, 1] - u[1:-1, -1]) / (2 * dx)) - 
                         2 * ((u[2:, 0] - u[0:-2, 0]) / (2 * dy)) * 
                         ((v[1:-1, 1] - v[1:-1, -1]) / (2 * dx)) - 
                         ((v[2:, 0] - v[0:-2, 0]) / (2 * dy)) * 
                         ((v[2:, 0] - v[0:-2, 0]) / (2 * dy))))

        # at y = 2 and y = 0
        p[-1, :] = p[-2, :] # dp/dy = 0
        p[0, :] = p[1, :] # dp/dy = 0
    
    return p

# UDF that calculates the momentum updates for channel flow and stops when momentum 
# is stable (close to 0)
def channel_flow(udiff, target, p, dx, dy, rho, u, v, dt, F, nu, solid, neighbors, max_steps = 5000):
    fluid = ~solid # where there is no solid object, there is fluid
    stepcount = 0
    while udiff > target and stepcount < max_steps:
        u_new = u.copy()
        v_new = v.copy()

        # pressure field with an obstacle
        # p_right is p_new shifted left, p_left is p_new shifted right, p_top is p_new
        # shifted down, p_bottom is p_new shifted up
        p = pressure_poisson_boundaries(p, dx, dy, rho, u, v, dt, neighbors)
        p_right, p_left, p_top, p_bottom = field_neighbors(p, neighbors)

        # implementing equations for momentum (u, v)
        u[1:-1, 1:-1] = (u_new[1:-1, 1:-1] - 
                        u_new[1:-1, 1:-1] * (dt / dx) * 
                        (u_new[1:-1, 1:-1] - u_new[1:-1, 0:-2]) - 
                        v_new[1:-1, 1:-1] * (dt / dy) * 
                        (u_new[1:-1, 1:-1] - u_new[0:-2, 1:-1]) - 
                        (dt / (rho * 2 * dx)) * 
                        (p_right[1:-1, 1:-1] - p_left[1:-1, 1:-1]) + 
                        nu * ((dt / dx**2) * 
                        (u_new[1:-1, 2:] - 2 * u_new[1:-1, 1:-1] + u_new[1:-1, 0:-2]) + 
                        (dt / dy**2) * 
                        (u_new[2:, 1:-1] - 2 * u_new[1:-1, 1:-1] + u_new[0:-2, 1:-1])) + 
                        dt * F)
        v[1:-1, 1:-1] = (v_new[1:-1, 1:-1] - 
                        u_new[1:-1, 1:-1] * (dt / dx) * 
                        (v_new[1:-1, 1:-1] - v_new[1:-1, 0:-2]) - 
                        v_new[1:-1, 1:-1] * (dt / dy) * 
                        (v_new[1:-1, 1:-1] - v_new[0:-2, 1:-1]) - 
                        (dt / (rho * 2 * dy)) * 
                        (p_top[1:-1, 1:-1] - p_bottom[1:-1, 1:-1]) + 
                        nu * ((dt / dx**2) * 
                        (v_new[1:-1, 2:] - 2 * v_new[1:-1, 1:-1] + v_new[1:-1, 0:-2]) + 
                        (dt / dy**2) * 
                        (v_new[2:, 1:-1] - 2 * v_new[1:-1, 1:-1] + v_new[0:-2, 1:-1])))

        # applying boundary conditions
        # u at x = 2
        u[1:-1, -1] = (u_new[1:-1, -1] - 
                        u_new[1:-1, -1] * (dt / dx) * 
                        (u_new[1:-1, -1] - u_new[1:-1, -2]) - 
                        v_new[1:-1, -1] * (dt / dy) * 
                        (u_new[1:-1, -1] - u_new[0:-2, -1]) - 
                        (dt / (rho * 2 * dx)) * 
                        (p_right[1:-1, -1] - p_left[1:-1, -1]) + 
                        nu * ((dt / dx**2) * 
                        (u_new[1:-1, 0] - 2 * u_new[1:-1, -1] + u_new[1:-1, -2]) + 
                        (dt / dy**2) * 
                        (u_new[2:, -1] - 2 * u_new[1:-1, -1] + u_new[0:-2, -1])) + 
                        dt * F)

        # u at x = 0
        u[1:-1, 0] = (u_new[1:-1, 0] - 
                        u_new[1:-1, 0] * (dt / dx) * 
                        (u_new[1:-1, 0] - u_new[1:-1, -1]) - 
                        v_new[1:-1, 0] * (dt / dy) * 
                        (u_new[1:-1, 0] - u_new[0:-2, 0]) - 
                        (dt / (rho * 2 * dx)) * 
                        (p_right[1:-1, 0] - p_left[1:-1, 0]) + 
                        nu * ((dt / dx**2) * 
                        (u_new[1:-1, 1] - 2 * u_new[1:-1, 0] + u_new[1:-1, -1]) + 
                        (dt / dy**2) * 
                        (u_new[2:, 0] - 2 * u_new[1:-1, 0] + u_new[0:-2, 0])) + 
                        dt * F)

        # v at x = 2
        v[1:-1, -1] = (v_new[1:-1, -1] - 
                        u_new[1:-1, -1] * (dt / dx) * 
                        (v_new[1:-1, -1] - v_new[1:-1, -2]) - 
                        v_new[1:-1, -1] * (dt / dy) * 
                        (v_new[1:-1, -1] - v_new[0:-2, -1]) - 
                        (dt / (rho * 2 * dy)) * 
                        (p_top[1:-1, -1] - p_bottom[1:-1, -1]) + 
                        nu * ((dt / dx**2) * 
                        (v_new[1:-1, 0] - 2 * v_new[1:-1, -1] + v_new[1:-1, -2]) + 
                        (dt / dy**2) * 
                        (v_new[2:, -1] - 2 * v_new[1:-1, -1] + v_new[0:-2, -1])))  

        # v at x = 0
        v[1:-1, 0] = (v_new[1:-1, 0] - 
                        u_new[1:-1, 0] * (dt / dx) * 
                        (v_new[1:-1, 0] - v_new[1:-1, -1]) - 
                        v_new[1:-1, 0] * (dt / dy) * 
                        (v_new[1:-1, 0] - v_new[0:-2, 0]) - 
                        (dt / (rho * 2 * dy)) * 
                        (p_top[1:-1, 0] - p_bottom[1:-1, 0]) + 
                        nu * ((dt / dx**2) * 
                        (v_new[1:-1, 1] - 2 * v_new[1:-1, 0] + v_new[1:-1, -1]) + 
                        (dt / dy**2) * 
                        (v_new[2:, 0] - 2 * v_new[1:-1, 0] + v_new[0:-2, 0])))

        # <u, v> at y = 0, 2
        u[0, :] = 0
        u[-1, :] = 0
        v[0, :] = 0
        v[-1, :] = 0

        # setting <u, v> to 0 where there is a solid in the field
        u[solid] = 0
        v[solid] = 0

        # calculating udiff for only the fluid parts
        udiff = abs(np.sum(u[fluid]) - np.sum(u_new[fluid])) / abs(np.sum(u[fluid]))
        stepcount += 1

    return u, v, p