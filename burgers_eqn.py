import numpy as np
import matplotlib.pyplot as plt

from init import init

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


## initializing the grid
Lx, Ly, nx, ny, dx, dy, X, Y, u, v, p = init(Lx = 2 * np.pi, nx = 101)
# dx is the spatial step

## variable declarations from "CFD Python: 12 steps to Navier-Stokes"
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
    u_new = u.copy()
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

# plotting velocity
plt.plot(x, u, marker = "o", label = "Computational") # computational, "saw-tooth"
plt.plot(x, u_analytical, label = "Analytical") # analytical
plt.xlim([0, 2 * np.pi])
plt.ylim([0, 10])
plt.show()