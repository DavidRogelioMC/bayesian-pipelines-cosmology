import numpy as np

import sys

from scipy.interpolate import interp1d

import qp

"""
Based on https://github.com/LSSTDESC/qp/blob/main/nb/quantile_parameterization_demo.ipynb
"""


def quantile(nzs, zs):
	n_pdfs = len(nzs)
	E0 = qp.Ensemble(qp.interp, dict(xvals=zs, yvals=nzs))
	samples = E0.rvs(1000)
	
	P = E0.pdf(zs)
	quants = np.linspace(0, 1, 1000)
	ens_q = E0.convert_to(qp.quant_gen, quants=quants, pdf_constructor_name='piecewise_constant')
	sol_0 = ens_q.pdf(zs)
	return zs, sol_0


def run(nzs, zs, placeholder=0):	
	sol, xs = [], []

	for i in range(len(nzs)):
		x_0, sol_0 = quantile(nzs[i](zs), zs)
      
		# We use scipy such that the interpolation behaves better with the forward model.
		sol_0 = interp1d(x_0, sol_0, fill_value = "extrapolate")

		xs.append(xs)
		sol.append(sol_0)

	return xs, sol
