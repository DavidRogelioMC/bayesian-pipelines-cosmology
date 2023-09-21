import sys

from scipy.interpolate import interp1d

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


def run(nzs, zs, N_moments):
    sol, xs = [], []

    for i in range(len(nzs)):
        x_0, sol_0 = reconstruct_from_moments(nzs[i](zs), zs, N_moments[i])
        #sol0 = lambda x: jnp.interp(x, x_0, sol_0)
      
        # We use scipy such that the interpolation behaves better with the forward model.
        sol_0 = interp1d(x_0, sol_0, fill_value = "extrapolate")

        xs.append(xs)
        sol.append(sol_0)
    return xs, sol

