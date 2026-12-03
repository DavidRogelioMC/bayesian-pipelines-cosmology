import numpy
import h5py

import jax.numpy as jnp
import jax_cosmo as jc
from jax_cosmo.scipy.integrate import simps
import astropy.units as u

from bpcosmo.pm import get_density_planes
from jaxpm.lensing import convergence_Born
from lenstools import ConvergenceMap

import numpyro
import numpyro.distributions as dist

import pdf_maxent as pme
import Gaussian_with_outliers as go
import quantiles as qn

def forward_model(box_size=[400., 400., 4000.], # In Mpc/h
                  nc = [4, 4, 40],         # Number of pixels
                  field_size = 20,            # Size of the lensing field in degrees
                  field_npix = 128,           # Number of pixels in the lensing field
                  sigma_e = 0.25,             # Standard deviation of galaxy ellipticities
                  galaxy_density = 10.,       # Galaxy density per arcmin^2, per redshift bin
                  photoz='quantiles'): # Changing the model: 'mean_shift', 'pme', 'quantiles', 'gaussian_outliers'
    """This function defines the top-level forward model for our observations"""
    # Sampling cosmological parameters and defines cosmology
    Omega_c = numpyro.sample('Omega_c', dist.Uniform(0.1, 0.9))
    sigma8 = numpyro.sample('sigma8', dist.Uniform(0.4, 1.0))
    Omega_b = numpyro.sample('Omega_b', dist.Uniform(0.03, 0.07))
    h = numpyro.sample('h', dist.Uniform(0.55, 0.91))
    n_s = numpyro.sample('n_s', dist.Uniform(0.87, 1.07)) 
    w0 = numpyro.sample('w0', dist.Uniform(-2.0, -0.33))
    #print(Omega_c, h, sigma8, Omega_b, h)
    cosmo = jc.Cosmology(Omega_c=Omega_c, sigma8=sigma8, Omega_b=Omega_b,
                        h=h, n_s=n_s, w0=w0, Omega_k=0., wa=0.)
    # Generate lightcone density planes through an nbody
    density_planes = get_density_planes(cosmology=cosmo, box_size=box_size, nc=nc, neural_spline_params=params)

    nz_shear = nz_shear_gt

    #Create photoz systematics parameters, and create derived nz 
    if photoz == 'mean_shift':
        nz_shears = [jc.redshift.kde_nz(z_shear,  
                                    nz_shear[i,:], 
                                   bw=0.01, zmax=2.5) for i in range(nz_shear.shape[0])] 
        nzs_s_sys = [jc.redshift.systematic_shift(nzi, 
                                            numpyro.sample('dz%d'%i, dist.Normal(0, 0.01)), 
                                            zmax=2.5) 
                for i, nzi in enumerate(nz_shears)]
    elif photoz == 'pme':
        N_moments = [7, 8, 4, 4, 4]
        shifts = [0.001, 0.001, 0.001, 0.001, 0.001]
        _, nzs_s_sys = pme.run(nz_shear, z_shear, len(nz_shear), N_moments, shifts)   
    elif photoz == 'quantiles':
        _, nzs_s_sys = qn.run(nz_shear, z_shear, len(nz_shear), 0.001)
    elif photoz == 'gaussian_outliers':
        N_bins = len(nz_shear)
        c = np.zeros((N_bins, N_bins))

        for i in range(N_bins):
            for j in range(N_bins):
                if i != j:
                    c[i][j] = 0.01 / (N_bins - 1) # 1% outliers
        
        _, nzs_s_sys = go.run(nz_shear, z_shear, N_bins, 0.001, 1, c)
    
    # Defining the coordinate grid for lensing map
    xgrid, ygrid = np.meshgrid(np.linspace(0, field_size, field_npix, endpoint=False), # range of X coordinates
                             np.linspace(0, field_size, field_npix, endpoint=False)) # range of Y coordinates
    coords = jnp.array((np.stack([xgrid, ygrid], axis=0)*u.deg).to(u.rad))
    
    # Generate convergence maps by integrating over nz and source planes
    # CORTAR AQUI Y METER NUESTROS NZ
    convergence_maps = [simps(lambda z: nz(z).reshape([-1,1,1]) * 
                              convergence_Born(cosmo, density_planes, coords, z), 0., 2.5, N=64)
                      for nz in nzs_s_sys]

    # Apply noise to the maps (this defines the likelihood)
    observed_maps = [numpyro.sample('kappa_%d'%i, 
                                  dist.Normal(k, sigma_e/jnp.sqrt(10**2*galaxy_density))) # assumes pixel size of 10 arcmin
                   for i,k in enumerate(convergence_maps)]

    return observed_maps