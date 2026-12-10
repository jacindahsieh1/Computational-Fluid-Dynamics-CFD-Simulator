import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm # matplotlib's bult in colormaps

from init_tutorial import init

## "CFD Python: 12 steps to Navier-Stokes" imports sympy to calculate these
## functions. However, I am unable to import sympy onto my computer, so these
## UDFs calculate the specific given functions in the article.

# this UDF calculates the value of the provided phi function given t, x, and nu
def calc_phi(t, x, nu):
    # first power of e
    e_power_1 = -(((-4 * t) + x - (2 * np.pi))**2 / (4 * nu * (t + 1)))

    # second power of e
    e_power_2 = -(((-4 * t) + x)**2 / (4 * nu * (t + 1)))

    phi = np.exp(e_power_1) + np.exp(e_power_2)
    return phi

# this UDF calculates the partial derivative of the provided phi function given
# t, x, and nu
def calc_phi_prime(t, x, nu):
    # first power of e
    e_power_1 = -((-4 * t + x)**2 / (4 * nu * (t + 1)))

    # second power of e
    e_power_2 = -(((-4 * t) + x - (2 * np.pi))**2 / (4 * nu * (t + 1)))

    # first fraction
    frac_1 = -((np.exp(e_power_1) * ((-8 * t) + (2 * x))) / (4 * nu * (t + 1)))

    # second fraction
    frac_2 = -((((-8 * t) + (2 * x) - (4 * np.pi)) * np.exp(e_power_2)) / (4 * nu * (t + 1)))

    phi_prime = frac_1 + frac_2

    return phi_prime

# this UDF calculates the velocity v using the provided function given t, x, and nu
def calc_u(t, x, nu):
    phi = calc_phi(t, x, nu)
    phi_prime = calc_phi_prime(t, x, nu)

    u = -((2 * nu * phi_prime) / phi) + 4

    return u

# initializing the grid
Lx, Ly, nx, ny, dx, dy, X, Y, u, v, p = init(Lx = 2 * np.pi, nx = 101)
# dx is the spatial step

"""
1d Burgers' equation: math and variables highlighted in documentation 
under Phase 2 (11/27/2026)
"""
# variable declarations from "CFD Python: 12 steps to Navier-Stokes"
nt = 100 # total number of timesteps
nu = 0.07 # value of viscosity
dt = dx * nu # amount of time between each timestep

x = np.linspace(0, 2 * np.pi, nx) # x-axis for plotting
u_new = np.empty(nx) # empty array 
t = 0

# calculate velocity u for every value in x and store in a numpy array
# produces a "saw-tooth function", is a computational function
# the computational function is a numerical approximation of the velocity given the
# time and position
u = np.zeros(len(x))
index = 0
for x0 in x:
    u[index] = calc_u(t, x0, nu)
    index += 1

# implementing discretization equation
for n in range(nt):
    u_new = u.copy() # a new array for u to store results of the equation
    for i in range (1, nx-1):
        u[i] = u_new[i] - (u_new[i] * dt / dx) * (u_new[i] - u_new[i - 1]) + \
              (nu * dt / dx**2) * (u_new[i + 1] - 2 * u_new[i] + u_new[i - 1])

    # accounting for edge cases: the first and last points must be of the same value
    # u[0] is the initial point, u[-1] is the last point
    # u_new[-2] is used instead of u_new[-1] in order to avoid having the previous
    # point in the array be mixed up with the last point of the array
    u[0] = u_new[0] - (u_new[0] * dt / dx) * (u_new[0] - u_new[-2] + \
            (nu * dt / dx**2) * (u_new[i + 1] - 2 * u_new[0] + u_new[-2]))
    u[-1] = u[0]

# calculates the analytical values for velocity, using every value in x and
# incrementing the timestep, stores results in a numpy array
# the analytical function gives exact values for a given time and position 
u_analytical = np.zeros(len(x))
index = 0
for xi in x:
    u_analytical[index] = calc_u(nt * dt, xi, nu)
    index += 1

# creating a figure to plot graphs
fig = plt.figure(figsize = (15, 10))

# plotting velocity
ax1 = fig.add_subplot(2, 2, 1)
ax1.plot(x, u, marker = "o", label = "Computational") # computational, "saw-tooth"
ax1.plot(x, u_analytical, label = "Analytical") # analytical
ax1.set_xlim([0, 2 * np.pi])
ax1.set_ylim([0, 10])
ax1.set_title('1D "saw-tooth" function')
ax1.set_xlabel('x')
ax1.set_ylabel('y')

"""
2d Burgers' equation: math and variables highlighted in documentation 
under Phase 2 (12/07/2026)
"""
# re-initializing the grid
Lx, Ly, nx, ny, dx, dy, X, Y, u, v, p = init()

# variable declarations
nt = 120 # total number of timesteps
c = 1 # wave speed
sigma = 0.0009 # parameter, used to calculate dt
nu = 0.01 # value of viscosity
dt = sigma * dx * dy / nu # amount of time between each timestep

# creating arrays of ones for u and v components of velocity
u = np.ones((ny, nx))
v = np.ones((ny, nx))
 
# set the velocities in the range x = 0.5 to x = 1, y = 0.5 to y = 1 to 2
# 0.5/dx and 1/dx, 0.5/dy and 1/dy uses the correct spatial steps for the range
u[int(0.5/dy): int((1/dy) + 1), int(0.5/dx): int((1/dx) + 1)] = 2
v[int(0.5/dy): int((1/dy) + 1), int(0.5/dx): int((1/dx) + 1)] = 2

# "hat function" in 3d to verify initial conditions
ax2 = fig.add_subplot(2, 2, 3, projection = '3d')
ax2.plot_surface(X, Y, u, cmap = cm.viridis)
ax2.plot_surface(X, Y, v, cmap = cm.viridis)
ax2.set_xlim(0, 2)
ax2.set_ylim(0, 2)
ax2.set_zlim(0.8, 2)
ax2.set_xlabel('x')
ax2.set_ylabel('y')
ax2.set_zlabel('z')
ax2.set_title('2D initial condition "hat function', y = -0.2)

# implementing discretization equation
# new arrays for u and v to store the results of the equations
u_new = u.copy()
v_new = v.copy()
for n in range(nt + 1):
    u[1:-1, 1:-1] = (u_new[1:-1, 1:-1] - 
                    u_new[1:-1, 1:-1] * (dt / dx) * 
                    (u_new[1:-1, 1:-1] - u_new[1:-1, 0:-2]) - 
                    v_new[1:-1, 1:-1] * (dt / dy) * 
                    (u_new[1:-1, 1:-1] - u_new[0:-2, 1:-1]) + 
                    nu * (dt / dx**2) * 
                    (u_new[1:-1, 2:] - 2 * u_new[1:-1, 1:-1] + u_new[1:-1, 0:-2]) + 
                    nu * (dt / dy**2) * 
                    (u_new[2:, 1:-1] - 2 * u_new[1:-1, 1:-1] + u_new[0:-2, 1:-1]))
    v[1:-1, 1:-1] = (v_new[1:-1, 1:-1] - 
                    u_new[1:-1, 1:-1] * (dt / dx) * 
                    (v_new[1:-1, 1:-1] - v_new[1:-1, 0:-2]) - 
                    v_new[1:-1, 1:-1] * (dt / dy) * 
                    (v_new[1:-1, 1:-1] - v_new[0:-2, 1:-1]) + 
                    nu * (dt / dx**2) * 
                    (v_new[1:-1, 2:] - 2 * v_new[1:-1, 1:-1] + v_new[1:-1, 0:-2]) + 
                    nu * (dt / dy**2) * 
                    (v_new[2:, 1:-1] - 2 * v_new[1:-1, 1:-1] + v_new[0:-2, 1:-1]))


# applying boundary conditions
u[0, :] = 1
u[-1, :] = 1
u[:, 0] = 1
u[:, -1] = 1

v[0, :] = 1
v[-1, :] = 1
v[:, 0] = 1
v[:, -1] = 1

# plotting 2d burgers' equation function
ax3 = fig.add_subplot(2, 2, 4, projection = '3d')
ax3.plot_surface(X, Y, u, cmap = cm.viridis)
ax3.plot_surface(X, Y, v, cmap = cm.viridis)
ax3.set_xlabel('x')
ax3.set_ylabel('y')
ax3.set_zlabel('z')
ax3.set_title("2d burgers' equation", y = -0.2)
ax3.set_xlim(0, 2)
ax3.set_ylim(0, 2)
ax3.set_zlim(0.8, 2)

plt.show()
