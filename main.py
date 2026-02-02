import numpy as np
from matplotlib import pyplot as plt
from scipy.optimize import curve_fit


class Spline:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.m = self.init_gradient()

    def __call__(self, x):
        """Sample the spline interpolation at the point x, does a bounds check."""
        assert x >= self.x[0] and x <= self.x[-1]
        if x == self.x[0]:
            return self.y[0]
        if x == self.x[-1]:
            return self.y[-1]
        for i in range(0, np.size(self.x)):
            if x < self.x[i + 1]:
                break
        return self.sample(x, self.x[i : i + 2], self.y[i : i + 2], self.m[i : i + 2])

    def init_gradient(self):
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

    def sample(self, x0, x, p, m):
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


def expensive_function(r):
    # j_par_prime, probably not that expensive
    qa = 8
    q0 = 2
    a = 1
    q_delta = qa - q0
    b = r * np.power(a, 4) * q0 * q_delta
    c = np.power(a * a * q0 + r * r * q_delta, 3)
    return -8 * b / c


def main():
    n_samples = 15
    t = np.linspace(0, 1, 500)

    extents = np.linspace(0, 1, n_samples)
    points = expensive_function(extents)
    spline = Spline(extents, points)
    error = []
    interp_data = []
    for i in t:
        interp_data.append(spline(i))
        error.append(expensive_function(i) - spline(i))
    fig, axes = plt.subplots(2)
    axes[0].set_title("Spline Interpolation")
    axes[0].plot(t, expensive_function(t), label="dataset", color="black", lw=0.5)
    axes[0].plot(t, interp_data, lw=0.5, ls="dashed")
    axes[0].scatter(extents, points, s=5)
    axes[1].set_title("Error")
    axes[1].plot(t, error, lw=0.5)
    axes[1].scatter(extents, np.zeros_like(extents), s=5)
    plt.tight_layout()
    plt.savefig("output.png", dpi=600)


if __name__ == "__main__":
    main()
