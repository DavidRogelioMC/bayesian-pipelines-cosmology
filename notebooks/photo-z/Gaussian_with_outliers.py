import jax.numpy as jnp
import jax


seed = jax.random.PRNGKey(0)  # Initialize a random key


def get_moments(nzs, zs, Nbins):
    mean = jnp.sum(nzs * zs, axis=1) / np.sum(nzs, axis=1)
    std = jnp.sqrt(jnp.sum(nzs * (zs - mean[:, None])**2, axis=1)/ np.sum(nzs, axis=1)) 
    return mean, std


def get_dnGdz(nzs, zs, Nbins, binn):
    zgrid = jnp.linspace(jnp.min(zs), jnp.max(zs), len(zs))
    mean, std = get_moments(nzs, zs, Nbins)

    dnGdz = jnp.empty((Nbins, len(zgrid)))

    for i in range(len(zgrid)):
    	dnGdz = dnGdz.at[binn, i].set(gaussian_int(zgrid[i], std[binn], binn, zs, nzs[binn]))
    return dnGdz, zgrid


def reconstructed_pdf(dnGdz, c, binn, Nbins):
    n_rows, n_cols = c.shape
    unmasked = ~jnp.eye(n_rows, n_cols, dtype=bool)
    sumc1 = jnp.sum(c, where = unmasked)

    sumc2 = 0
    for i in range(Nbins):
        for j in range(Nbins):
            if i != j:
                sumc2 += c[i, j] * dnGdz[j, :]
    
    return dnGdz[binn, :] * (1 - sumc1) + sumc2


def outlier_fraction(c):
	n_rows, n_cols = c.shape
	unmasked = ~jnp.eye(n_rows, n_cols, dtype=bool)
	sumc2 = jnp.sum(c, where = unmasked)
	print("Outlier fraction per bin:", sumc2)
	return sumc2


def mixing_matrix(Nbins):
	c = jax.random.uniform(key = seed, shape = (Nbins, Nbins), minval = 0, maxval = 1)
	c /= jnp.sum(c)
	#outlier_fraction(c) # Reactivate if you want outlier fraction to be computed and printed.
	return c


def gaussian_int(z, std_b, binn, zs, nzs_b):
	dz = 0 # no shift to the mean for that bin
	g = (1 / jnp.sqrt(2 * np.pi * std_b)) * jnp.exp(-0.5 * (z - zs - dz)**2 / std_b**2)
	prod = g * nzs_b
	return jnp.sum(prod)


def run(nzs, zs):
	"""
	This code follows: https://ui.adsabs.harvard.edu/abs/2020JCAP...12..001S/abstract
	binn: the tomographic bin you want to reconstruct the PDF for (typical values: 0,...,4)
	mixing matrix: this is how you define the outlier distribution, default set to random
	"""
	sol, xs = [], []
	Nbins = len(nzs)
	for binn in range(Nbins):
		dnGdz, zgrid = get_dnGdz(nzs, zs, Nbins, binn)
		c = mixing_matrix(Nbins)
		sol_0 = reconstructed_pdf(dnGdz, c, binn, Nbins)
		sol.append(sol_0)
	return zgrid, sol
