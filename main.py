import numpy as np
from matplotlib import pyplot as plt


def expensive_function(r):
    # j_par_prime, probably not that expensive
    qa = 4
    q0 = 1
    a = 1
    q_delta = qa - q0
    b = r * np.power(a, 4) * q0 * q_delta
    c = np.power(a * a * q0 + r * r * q_delta, 3)
    return -8 * b / c


def main():
    r_vals = np.linspace(0, 1)
    plt.plot(r_vals, expensive_function(r_vals))
    plt.tight_layout()
    plt.savefig("output.png", dpi=300)


if __name__ == "__main__":
    main()
