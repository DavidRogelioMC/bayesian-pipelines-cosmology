import sys

from scipy.interpolate import interp1d

#from pymaxent import *
from pymaxent_jax import *


def reconstruct_from_moments(p, x, N_moments, shifts):
    
    bnd_low = min(x)
    bnd_high = max(x)

    moments = jnp.zeros(N_moments)
    shifts = jnp.array(shifts)

    # moments of the original distribution
    for i in range(N_moments):
        moments = moments.at[i].set(jnp.sum(x**i*p)/((bnd_high-bnd_low)/len(x))**(-1) + shifts[i])
    
    sol, lambdas = reconstruct(moments, bnds=[bnd_low, bnd_high])

    return x, sol(x)


def run(nzs, zs, N, N_moments, shifts):
    sol, xs = [], []

    for i in range(N):
        x_0, sol_0 = reconstruct_from_moments(nzs[i], zs, N_moments[i], shifts)
        #sol0 = lambda x: jnp.interp(x, x_0, sol_0)
      
        # We use scipy such that the interpolation behaves better with the forward model.
        sol_0 = interp1d(x_0, sol_0, fill_value = "extrapolate")

        xs.append(xs)
        sol.append(sol_0)
    return xs, sol

