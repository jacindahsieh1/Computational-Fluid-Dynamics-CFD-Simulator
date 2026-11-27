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


# initializing the grid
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
u = np.zeros(len(x))
index = 0
for x0 in x:
    u[index] = calc_u(t, x0, nu)
    index += 1

# plot velocity
plt.plot(x, u, marker = "o")
plt.xlim([0, 2 * np.pi])
plt.show()