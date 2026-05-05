'''
This program provides a set of constants and functions to do basic calculations and operations
'''

import numpy as np
import scipy.linalg as la
import cvxpy as cp


# Pauli matrices
Pauli_X = np.array([[0,1], [1,0]], dtype=complex)
Pauli_Y = np.array([[0,-1j], [1j,0]], dtype=complex)
Pauli_Z = np.array([[1, 0], [0, -1]], dtype=complex)


# Function tools
def get_unitary(a, theta, phi, t):
    '''
    To calculate the unitary matrix corresponding to a rotation operation

    Parameters: 
        a, theta, phi: spherical coordinate describing the rotation axis
        t: evolution time
        
    Output: a unitary matrix equivalent to the rotation operation
    '''

    nx = np.sin(theta) * np.cos(phi)
    ny = np.sin(theta) * np.sin(phi)
    nz = np.cos(theta)

    n_dot_sigma = nx * Pauli_X + ny * Pauli_Y + nz * Pauli_Z
    return la.expm(-1j * a * n_dot_sigma * t)

def get_Choi_Matrix(a, theta, phi, t):
    '''
    To calculate the Choi matrix of a given channel

    Parameters: 
        a, theta, phi: spherical coordinate describing the rotation axis
        t: evolution time

    Output: 
        choi: Choi operator
    '''
    U = get_unitary(a, theta, phi, t)
    Choi_vec = np.reshape(U, (4,1))
    choi = Choi_vec @ Choi_vec.conj().T

    return choi

def get_Choi_Matrix_N(a, theta, phi, t, N):
    '''
    To calculate the Choi matrix of N same and parallel channels

    Parameters: 
        a, theta, phi: spherical coordinate describing the rotation axis
        t: evolution time
        N: number of channels

    Output: 
        new_choi: Choi operator    
    '''
    choi = get_Choi_Matrix(a, theta, phi, t)
    new_choi = choi
    for i in range (N-1):
        new_choi = np.kron(new_choi, choi)

    return new_choi

def get_partial_trace(rho, keep, dims):
    '''
    To calculate the partial trace of a given matrix

    Parameters:
        rho: matrix to be taken partial trace
        keep: the list of kept positions in the tensor product, e.g [0,2]
        dims: the list of dimension of the each subsystems, e.g. [2,2,2]

    Output:
        rho_prime: matrix that has been taken partial trace 
    '''

    N = len(dims)
    keep = np.atleast_1d(keep)
    trace = np.setdiff1d(np.arange(N), keep)

    rho = rho.reshape(*dims, *dims)
    rho_prime = np.trace(rho, axis1=trace, axis2= trace+N)

    return rho_prime


def get_output_state(choi, rho):
    '''
    To calculate the output state given a Choi operator and an input state

    Parameters:
        choi: Choi operator of a quantum channel
        rho: input state

    Output:
        rho_prime: output state
    '''
    d = rho.shape[0]
    I_B = np.eye(d)
    M = choi * np.kron(I_B, rho.T())
    rho_prime = get_partial_trace(M, keep=[0], dims=[d,d])

    return rho_prime

def get_partial_transpose(rho, transpose, dims):
    '''
    To calculate the partial transpose of a given matrix and space

    Parameters:
        rho: matrix to be taken partial transpose
        transpose: list of position of system to be taken transpose
        dims: the list of dimension of the each subsystems, e.g. [2,2,2]
    
    Output:
        rho_prime: matrix that has been taken partial transpose
    '''

    N = len(dims)
    transpose = np.atleast_1d(transpose)
    keep = np.setdiff1d(np.arange(N), transpose)
    order_in = np.concatenate([keep, transpose])
    order_out = np.concatenate([keep + N, transpose + N])
    perm = np.concatenate([order_in, order_out])
    rho = rho.reshape(*dims, *dims)
    rho = np.transpose(rho, axes=perm)
    rho_prime = rho.reshape(np.prod(dims), np.prod(dims))

    return rho_prime

def get_link_product(A, B, dims):
    '''
    To calculate the link product of two given matrices

    Parameters:
        A,B: two quantum combs
        dims: list of dimensions of three Hilbert space

    Output:
        result: the result of link product
    '''

    d1, d2, d3 = dims
    A_T2 = get_partial_transpose(A, transpose=1, dims=[d1,d2])

    I3 = np.eye(d3)
    I1 = np.eye(d1)
    term1 = np.kron(A_T2, I3)
    term2 = np.kron(I1, B)

    product = term1 @ term2
    result = get_partial_trace(product, keep=[0,2], dims=[d1,d2,d3])

    return result


