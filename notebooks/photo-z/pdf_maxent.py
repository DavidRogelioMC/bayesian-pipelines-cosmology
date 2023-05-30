import sys

#from pymaxent import *
from pymaxent_jax import *


def reconstruct_from_moments(p, x, N):
    
    bnd_low = min(x)
    bnd_high = max(x)

    moments = jnp.zeros(N)

    for i in range(N):
        moments = moments.at[i].set(jnp.sum(x**i*p)/((bnd_high-bnd_low)/len(x))**(-1))
    
    sol, lambdas = reconstruct(moments, bnds=[bnd_low, bnd_high])

    return x, sol(x)


def run(nzs, zs):
    sol, xs = [], []
    N_moments = [9, 9, 6, 5, 8]

    for i in range(len(nzs)):
        x_0, sol_0 = reconstruct_from_moments(nzs[i](zs), zs, N_moments[i])
        sol0 = lambda x: jnp.interp(x, x_0, sol_0)
        xs.append(xs)
        sol.append(sol_0)
    return xs, sol

