import uncertainties
import numpy as np
from uncertainties import unumpy,ufloat,umath
import math
from matplotlib import pyplot as plt
from matplotlib.patches import Ellipse
from scipy.stats import chi2
from sympy import sin, cos, Matrix
from sympy.abc import o,p,k,x,y,z,a,b,c

def euler_to_rotation(omega, phi, kappa):
	#XYZ order
	#https://en.wikipedia.org/wiki/Rotation_matrix
	Rx=np.array([[1,0,0],[0,umath.cos(omega),-umath.sin(omega)],[0,umath.sin(omega),umath.cos(omega)]])
	Ry=np.array([[umath.cos(phi),0,umath.sin(phi)],[0,1,0],[-umath.sin(phi),0,umath.cos(phi)]])
	Rz=np.array([[umath.cos(kappa),-umath.sin(kappa),0],[umath.sin(kappa),umath.cos(kappa),0],[0,0,1]])
	return Rz@Ry@Rx
	

def world_to_cam(omega, phi, kappa,x_p,y_p,z_p,x_c,y_c,z_c,K):
	#XYZ order
	#https://en.wikipedia.org/wiki/Rotation_matrix
	P=np.array([x_p,y_p,z_p])
	T=np.array([x_c,y_c,z_c])
	Rx=np.array([[1,0,0],[0,cos(omega),-sin(omega)],[0,sin(omega),cos(omega)]])
	Ry=np.array([[cos(phi),0,sin(phi)],[0,1,0],[-sin(phi),0,cos(phi)]])
	Rz=np.array([[cos(kappa),-sin(kappa),0],[sin(kappa),cos(kappa),0],[0,0,1]])
	P_c= Matrix(K@Rz@Ry@Rx@(P-T))
	P_c[:,:2]=P_c[:,:2]/P_c[2]
	return P_c

def std_to_diagonal(input):
	return np.diagflat(input)

def covariance_matrix(omega,phi,kappa,T,P):
	R_euler=unumpy.matrix([[omega],[phi],[kappa]])
	Q=np.r_[unumpy.std_devs(R_euler),unumpy.std_devs(P),unumpy.std_devs(T)]
	Q=np.diagflat(np.power(Q,2))
	return Q

def world_to_cam_propagation(o,p,k,x,y,z,K,omega,phi,kappa,P,T,Q):
	J_w2c=world_to_cam(o,p,k,x,y,z,a,b,c,unumpy.nominal_values(K))
	MU=np.array(J_w2c.subs([(o,omega.nominal_value),(p,phi.nominal_value),(k,kappa.nominal_value),
			(x,unumpy.nominal_values(P)[0,0]),(y,unumpy.nominal_values(P)[1,0]),(z,unumpy.nominal_values(P)[2,0]),
			(a,unumpy.nominal_values(T)[0,0]),(b,unumpy.nominal_values(T)[1,0]),(c,unumpy.nominal_values(T)[2,0])]),dtype=float)
	J_w2c=J_w2c.jacobian(Matrix([o,p,k,x,y,z,a,b,c]))
	COV=J_w2c@Q@J_w2c.T
	COV=np.array(COV.subs([(o,omega.nominal_value),(p,phi.nominal_value),(k,kappa.nominal_value),
			(x,unumpy.nominal_values(P)[0,0]),(y,unumpy.nominal_values(P)[1,0]),(z,unumpy.nominal_values(P)[2,0]),
			(a,unumpy.nominal_values(T)[0,0]),(b,unumpy.nominal_values(T)[1,0]),(c,unumpy.nominal_values(T)[2,0])]),dtype=float)
	return MU,COV

def cov_ellipse(cov, mean, ax, n_std=None, conf=None, **kwargs):
    """
    Draw the ellipse for a 2x2 covariance matrix.
    Give either n_std (e.g. 2 for "2 sigma") or conf (e.g. 0.95).
    """
    cov = np.asarray(cov)
    vals, vecs = np.linalg.eigh(cov)          # eigenvalues ascending
    vals, vecs = vals[::-1], vecs[:, ::-1]    # largest first

    if conf is not None:
        scale = np.sqrt(chi2.ppf(conf, df=2)) # e.g. 0.95 -> 2.448
    else:
        scale = n_std if n_std is not None else 1.0

    width, height = 2 * scale * np.sqrt(vals)           # full axis lengths
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))

    ell = Ellipse(xy=mean, width=width, height=height, angle=angle,
                  fill=False, **kwargs)
    ax.add_patch(ell)
    return ell


