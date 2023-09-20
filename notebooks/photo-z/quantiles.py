import numpy as np

import sys

from scipy.interpolate import interp1d

import qp

"""
Based on: https://github.com/aimalz/qp/blob/ac1fdaa6cdd6da5f168db1d097ee92379939b87d/docs/notebooks/demo.ipynb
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
	xs, sol_f = quantile(nzs, zs)
	return xs, sol_f
