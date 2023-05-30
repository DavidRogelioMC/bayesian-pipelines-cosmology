import numpy as np


def get_dnGdz(nzs, zs, Nbins):
    meanz = []

	for i in range(Nbins):
    	meanz.append(np.sum(nzs[i]*z_shear))
  
	meanz = np.array(meanz)
	sigma = 0.05 * (1 + meanz)

	dz = np.zeros(Nbins)

	dnGdz = np.zeros((Nbins, len(zgrid)))

	for binn in range(Nbins):
    	for i in range(len(zgrid)):
        	dnGdz[binn][i] = gaussian_int(zgrid[i], dz, sigma, binn, z_shear, nz_shear)

    return dnGdz


def reconstructed_pdf(dnGdz, c, binn, Nbins):
    
    sumc1 = 0
    for i in range(Nbins):
        for j in range(Nbins):
            if i!=j:
                sumc1 += c[i][j]
                
    sumc2 = 0
    for i in range(Nbins):
        for j in range(Nbins):
            if i!=j:
                sumc2 += c[i][j] * dnGdz[j, :]
                
    return dnGdz[binn, :] * (1 - sumc1) + sumc2


def outlier_fraction(c):
    sumc2 = 0
    for i in range(Nbins):
        for j in range(Nbins):
            if i!=j:
                sumc2 += c[i][j]
    print("Outlier fraction:", sumc2)
    return sumc2


def mixing_matrix(Nbins):
    c = np.zeros((Nbins, Nbins))

	for i in range(Nbins):
    	for j in range(Nbins):
        	if i!=j:
            	c[i,j] = np.random.uniform(0, 0.05) # outliers
        	else:
            	c[i,j] = np.random.uniform(0.7, 1)

	c /= np.sum(c)
	#outlier_fraction(c) # Reactivate if you want outlier fraction to be computed and printed.
    return sumc2


def gaussian_int(z, dz, sigma, i, zph, nz_shear):
    g = (1 / np.sqrt(2 * np.pi * sigma[i])) * np.exp(-0.5 * (z - zph - dz[i])**2 / sigma[i]**2)
    prod = g * nz_shear[i]
    return np.sum(prod)


def run(nzs, zs, binn):
	"""
	This code follows: https://arxiv.org/pdf/2007.12795.pdf
	binn: the tomographic bin you want to reconstruct the PDF for (typical values: 0,...,4)
	mixing matrix: this is how you define the outlier distribution, default set to random
	"""
	Nbins = len(nzs)
	dnGdz = get_dnGdz(nzs, zs, Nbins)
	c = mixing_matrix(Nbins)
    sol = reconstructed_pdf(dnGdz, c, binn)
    return xs, sol