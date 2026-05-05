import numpy as np
import matplotlib.pyplot as plt
import cvxpy as cp
from programs.tools import *

def app_in_quantum_magnetometry_N1():

    # Set the real values of parameters
    theta = 1.3
    phi = 1.0
    t = 1.0
    B = 2.5
    alpha = B*t

    # Set the range and interval in time point
    t_values = np.linspace(0.1, 10, 500)
    holevo_bounds = []

    # Calculate the Holevo bound


    # Calculate the QCRB
    for t in t_values:
        J = 4 * np.diag([
            1.0,
            np.sin(B*t)**2,
            (np.sin(B*t)**2) * (np.sin(theta)**2)
        ])

        J_inv = np.linalg.inv(J)

        bound = np.trace(J_inv)
        holevo_bounds.append(bound)

    plt.figure(figsize=(8, 6))
    plt.plot(t_values, holevo_bounds, 'b-', label='Analytical bound')
    plt.yscale('log')
    plt.xlabel('t')
    plt.ylabel('$C^H$')
    plt.title('Holevo bound for simultaneous field sensing (N=1)')
    plt.legend()
    plt.show()

def get_holevo_bound(rho, drho_list):

    p = len(drho_list)
    d = rho.shape[0]

    V = cp.Variable((p,p), symmetric=True)
    X = [cp.Variable((d, d), hermitian=True) for _ in range(p)]

    objective = cp.Minimize(cp.trace(V))

    M = cp.bmat([[cp.trace(rho @ (X[i] @ X[j])) for j in range(p)] for i in range(p)])
    constraints = [V >> M]   

    for i in range(p):
        for j in range(p):
            if i == j:
                constraints.append(cp.trace(drho_list[i] @ X[j]) == 1.0)
            else:
                constraints.append(cp.trace(drho_list[i] @ X[j]) == 0.0)

    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.MOSEK, verbose=False) 

    return prob.value, V.value, [x.value for x in X]

def solve_multiparameter_bcd(max_iters=50, tolerance=1e-4):

    return

