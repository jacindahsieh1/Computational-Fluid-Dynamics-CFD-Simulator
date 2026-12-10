import matplotlib.pyplot as plt

def plot(shape, X, Y, u, v, solid):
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