 
import sys
sys.path.append("/Users/eleni/Desktop/desc/bayesian-pipelines-cosmology/bayesian-pipelines-cosmology/build/lib")
sys.path.append("/Users/eleni/Desktop/desc/bayesian-pipelines-cosmology/photo-z/LensTools")

import jax
import jax.numpy as jnp
import jax_cosmo as jc
from jax_cosmo.scipy.integrate import simps
import astropy.units as u
from functools import partial
import numpyro
import numpyro.distributions as dist
import pickle

from bpcosmo.pm import get_density_planes
from jaxpm.lensing import convergence_Born
from lenstools import ConvergenceMap

import pdf_maxent as pme
import Gaussian_with_outliers as go
import quantiles as qn

# Loads some correction factors to improve the resolution of the simulation
params = pickle.load(open( "camels_25_64_pkloss.params", "rb" ) )


f = jnp.load("mock_observations.npz")
z_shear = f['z_shear']
nz_shear_obs = f['nz_shear']
nz_shear_gt = f['nz_truth']
nz_shear = nz_shear_gt

method = sys.argv[1]


def meanshift(z_shear, nz_shear, args):
    # args = [0.01, 2.5, 0, 0.1]
    bw, zmax, mean, std = args
    # args here will be bw, zmax, mean and std
    nz_shears = [jc.redshift.kde_nz(z_shear,  nz_shear[i,:], bw=bw, zmax=zmax) for i in range(nz_shear.shape[0])] 
    nzs_s_sys = [jc.redshift.systematic_shift(nzi, numpyro.sample('dz%d'%i, dist.Normal(mean, std)), zmax=zmax) for i, nzi in enumerate(nz_shears)]
    return nzs_s_sys


def rec_moments(z_shear, nz_shear, args):
    # args here will be N_moments equal in length to the number of bins
    # and shifts to each moment
    # args = [[7,8,4,4,4], [0.1, 0.1, 0.1, 0.1, 0.1]]
    N_moments, shifts = args
    _, nzs_s_sys = pme.run(nz_shear, z_shear, len(nz_shear), N_moments, shifts)   
    return nzs_s_sys


def rec_qp(z_shear, nz_shear, args):
    # args here will be dz, not yet implemented, dz=0.01
    dz = args
    _, nzs_s_sys = qn.run(nz_shear, z_shear, len(nz_shear), dz)
    return nzs_s_sys


def outliers(z_shear, nz_shear, args):
    # args here will be the mean, std and outliers matrix
    # args = [0, 0.01, jnp.zeros((len(nz_shear), len(nz_shear)))]
    dz, std_b, c = args
    _, nzs_s_sys = go.run(nz_shear, z_shear, len(nz_shear), dz, std_b, c)
    return nzs_s_sys


def forward_model(box_size, # In Mpc/h
                  nc,         # Number of pixels
                  field_size,            # Size of the lensing field in degrees
                  field_npix,           # Number of pixels in the lensing field
                  sigma_e,             # Standard deviation of galaxy ellipticities
                  galaxy_density,       # Galaxy density per arcmin^2, per redshift bin
                  photoz,			# Method of n(z) parameterization
                  z_shear,			# redshift grid on which n(z) is computed
                  nz_shear,			# n(z) to parameterize
                  args):              # arguments for each parameterization method):
    """This function defines the top-level forward model for our observations"""
    # Sampling cosmological parameters and defines cosmology
    Omega_c = numpyro.sample('Omega_c', dist.Uniform(0.1, 0.9))
    sigma8 = numpyro.sample('sigma8', dist.Uniform(0.4, 1.0))
    Omega_b = numpyro.sample('Omega_b', dist.Uniform(0.03, 0.07))
    h = numpyro.sample('h', dist.Uniform(0.55, 0.91))
    n_s = numpyro.sample('n_s', dist.Uniform(0.87, 1.07)) 
    w0 = numpyro.sample('w0', dist.Uniform(-2.0, -0.33))
    cosmo = jc.Cosmology(Omega_c=Omega_c, sigma8=sigma8, Omega_b=Omega_b,
                        h=h, n_s=n_s, w0=w0, Omega_k=0., wa=0.)
    # Generate lightcone density planes through an nbody
    density_planes = get_density_planes(cosmo, box_size=box_size, nc=nc, neural_spline_params=params)
    jnp.savez("density_planes.npz", density_planes=density_planes)
    #Create photoz systematics parameters, and create derived nz 
    if photoz == 'mean_shift': nzs_s_sys = meanshift(z_shear, nz_shear, args)
    elif photoz == 'pme': nzs_s_sys = rec_moments(z_shear, nz_shear,args)
    elif photoz == 'quantiles': nzs_s_sys = rec_qp(z_shear, nz_shear,args)
    elif photoz == 'gaussian_outliers': nzs_s_sys = outliers(z_shear, nz_shear,args)
    
    # Defining the coordinate grid for lensing map
    xgrid, ygrid = jnp.meshgrid(jnp.linspace(0, field_size, field_npix, endpoint=False), # range of X coordinates
                             jnp.linspace(0, field_size, field_npix, endpoint=False)) # range of Y coordinates
    coords = jnp.array((jnp.stack([xgrid, ygrid], axis=0)*u.deg).to(u.rad))
    
    # Generate convergence maps by integrating over nz and source planes
    convergence_maps = [simps(lambda z: nz(z).reshape([-1,1,1]) * 
                              convergence_Born(cosmo, density_planes, coords, z), 0., 2.5, N=64)
                      for nz in nzs_s_sys]

    # Apply noise to the maps (this defines the likelihood)
    observed_maps = [numpyro.sample('kappa_%d'%i, 
                                  dist.Normal(k, sigma_e/jnp.sqrt(10**2*galaxy_density))) # assumes pixel size of 10 arcmin
                   for i,k in enumerate(convergence_maps)]

    return observed_maps


def run(box_size, nc, field_size, field_npix, sigma_e, galaxy_density, photoz, z_shear, nz_shear, fname, args):
	"""
	Some reasonable values are:
	box_size=[400., 400., 4000.], # In Mpc/h
    nc = [64, 64, 640],         # Number of pixels
    field_size = 20,            # Size of the lensing field in degrees
    field_npix = 128,           # Number of pixels in the lensing field
    sigma_e = 0.25,             # Standard deviation of galaxy ellipticities
    galaxy_density = 10.,       # Galaxy density per arcmin^2, per redshift bin
    photoz='gaussian_outliers'
	"""
	PRNGKey = jax.random.PRNGKey(0)

	wrapped_model = partial(forward_model, box_size=box_size, nc = nc, field_size = field_size, field_npix = field_npix, sigma_e = sigma_e, galaxy_density = galaxy_density, photoz=photoz, z_shear=z_shear, nz_shear=nz_shear, args=args)

	# Fixes the random seed for the model
	seeded_model = numpyro.handlers.seed(wrapped_model, PRNGKey)

	# Can be fully traces 
	trace = numpyro.handlers.trace(seeded_model).get_trace()

	traces = []
	for i in range(len(nz_shear)):
		traces.append(trace['kappa_%d'%i]['value'])
	jnp.savez(fname, traces=traces)   
	return traces

run([400., 400., 4000.], [64,64,640], 20, 128, 0.25, 10, str(method), z_shear, nz_shear, 'tracers_'+str(method), 1)

