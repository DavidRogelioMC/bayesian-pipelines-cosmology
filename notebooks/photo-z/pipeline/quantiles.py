import numpy as np

import sys

from scipy.interpolate import interp1d

import qp

"""
Based on https://github.com/LSSTDESC/qp/blob/main/nb/quantile_parameterization_demo.ipynb
"""


def quantile(nzs, zs, dz):
	E0 = qp.Ensemble(qp.interp, dict(xvals=zs, yvals=nzs))
	
	epsilon = 1e-15
	quants = np.linspace(epsilon, 1-epsilon, 10)
    
	ens_q = E0.convert_to(qp.quant_gen, quants=quants, pdf_constructor_name='piecewise_constant')
	sol_0 = ens_q.pdf(zs)
	return zs, sol_0


def run(nzs, zs, N, dz):	
 	sol, xs = [], []

 	for i in range(N):
 		x_0, sol_0 = quantile(nzs[i], zs, dz)

 		# We use scipy such that the interpolation behaves better with the forward model.
 		sol_0 = interp1d(x_0, sol_0, fill_value = "extrapolate")

 		xs.append(xs)
 		sol.append(sol_0)
 	return xs, sol
