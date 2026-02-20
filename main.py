import numpy as np
from matplotlib import pyplot as plt
import numpy.typing as npt # For type hints


class Spline:
    def __init__(self, x, y):
        """
        Create a spline, with two arrays of x and y samples.

        :param x: positions of the knots
        :param y: values of the knots
        """
        self.x = x
        self.y = y
        self.m = self.__init_gradient()

    def __call__(self, x):
        """Sample the spline at a given position, x"""
        assert x >= self.x[0] and x <= self.x[-1]
        if x == self.x[0]:
            return self.y[0]
        if x == self.x[-1]:
            return self.y[-1]
        for i in range(0, np.size(self.x)):
            if x < self.x[i + 1]:
                break
        return self.__sample(x, self.x[i : i + 2], self.y[i : i + 2], self.m[i : i + 2])

    def __init_gradient(self):
        """
        Generate the gradients, m, to be assigned to each knot on the spline
        """
        m = []
        m.append((self.y[1] - self.y[0]) / (self.x[1] - self.x[0]))
        for k in range(1, np.size(self.x) - 1):
            m.append(
                0.5
                * (
                    ((self.y[k + 1] - self.y[k]) / (self.x[k + 1] - self.x[k]))
                    + ((self.y[k] - self.y[k - 1]) / (self.x[k] - self.x[k - 1]))
                )
            )
        m.append((self.y[-1] - self.y[-2]) / (self.x[-1] - self.x[-2]))
        return m

    def __sample(self, x0, x, p, m):
        t = (x0 - x[0]) / (x[1] - x[0])
        t3 = np.power(t, 3)
        t2 = np.power(t, 2)
        h00 = 2 * t3 - 3 * t2 + 1
        h01 = t3 - 2 * t2 + t
        h10 = -2 * t3 + 3 * t2
        h11 = t3 - t2
        return (
            h00 * p[0]
            + h01 * m[0] * (x[1] - x[0])
            + h10 * p[1]
            + h11 * m[1] * (x[1] - x[0])
        )


def j_par_prime(r):
    """
    Radial gradient of the parallel current density
    An example function, doesn't really matter.
    """
    qa = 8
    q0 = 2
    a = 1
    q_delta = qa - q0
    b = r * np.power(a, 4) * q0 * q_delta
    c = np.power(a * a * q0 + r * r * q_delta, 3)
    return -8 * b / c


def linterp(t, x, y):
    assert t >= x[0] and t <= x[-1]
    if t == x[0]:
        return y[0]
    if t == x[-1]:
        return y[-1]
    for i in range(0, np.size(x)):
        if t < x[i + 1]:
            break
    return y[i] + (t - x[i]) * (y[i + 1] - y[i]) / (x[i + 1] - x[i])


def nearest_neighbour(t, x, y):
    assert t >= x[0] and t <= x[-1]
    if t == x[0]:
        return y[0]
    if t == x[-1]:
        return y[-1]
    for i in range(0, np.size(x)):
        if t < x[i + 1]:
            break
    if (t - x[i]) > (x[i + 1] - t):
        return y[i + 1]
    else:
        return y[i]


def plot_interpolation(t, test_func, spl_interp, lin_interp, nrn_interp):
    fig, axes = plt.subplots(3)
    axes[0].set_title("Spline Interpolation")
    axes[0].plot(t, test_func(t), label="dataset", color="black", lw=0.5)
    axes[0].plot(t, spl_interp, lw=0.5, ls="dashed")
    axes[1].set_title("Linear Interpolation")
    axes[1].plot(t, test_func(t), label="dataset", color="black", lw=0.5)
    axes[1].plot(t, lin_interp, lw=0.5, ls="dashed")
    axes[2].set_title("Nearest Neighbour Interpolation")
    axes[2].plot(t, test_func(t), label="dataset", color="black", lw=0.5)
    axes[2].plot(t, nrn_interp, lw=0.5, ls="dashed")
    plt.tight_layout()
    plt.savefig("interpolation.png", dpi=600)


def plot_errors(t, spl_error, lin_error, nrn_error, extents):
    plt.plot(t, spl_error, lw=0.5, label="Spline")
    plt.plot(t, lin_error, lw=0.5, label="Linear")
    plt.plot(t, nrn_error, lw=0.5, label="NN")
    plt.suptitle("Error")
    plt.legend(title="Method")
    plt.scatter(extents, np.zeros_like(extents), s=5)
    plt.tight_layout()
    plt.savefig("error.png", dpi=600)


def main():
    # Generate our "data"
    n_samples = 10
    range = [0, 1]
    t = np.linspace(range[0], range[1], 1000)
    extents = np.linspace(range[0], range[1], n_samples)
    points = j_par_prime(extents)

    spline = Spline(extents, points)
    full_data = []
    spl_interp = []
    lin_interp = []
    nrn_interp = []
    spl_error = []
    lin_error = []
    nrn_error = []
    for i in t:
        spl_interp.append(spline(i))
        lin_interp.append(linterp(i, extents, points))
        nrn_interp.append(nearest_neighbour(i, extents, points))
        full_data.append(j_par_prime(i))
    spl_error = np.asarray(full_data) - np.asarray(spl_interp)
    lin_error = np.asarray(full_data) - np.asarray(lin_interp)
    nrn_error = np.asarray(full_data) - np.asarray(nrn_interp)
    plot_errors(t, spl_error, lin_error, nrn_error, extents)
    plot_interpolation(t, j_par_prime, spl_interp, lin_interp, nrn_interp)


if __name__ == "__main__":
    main()
