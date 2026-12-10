import uncertainties
import numpy as np
from uncertainties import unumpy,ufloat,umath
import math
from matplotlib import pyplot as plt
from matplotlib.patches import Ellipse
from scipy.stats import chi2
from sympy import sin, cos, Matrix
from sympy.abc import o,p,k,x,y,z,t,u,v,a,b,c,d,e,f,l,m,n
"""
o,p,k:omega, phi, kappa
l,m,n:sigma of omega, phi, kappa
x,y,z: coordinate of 3d points
t,u,v: sigma of 3d points
a,b,c: coordinate of camera
d,e,f: sigma of camera position
"""
from pyproj import Transformer

def convert_projection(_coord_in,_epsg_in:str,_epsg_out:str):
    #_coord_in: (latitude,longitude)
    #_epsg_in: input projection (e.g. "EPSG:xxxx")
    #_epsg_out: output projection (e.g. "EPSG:xxxx")
    _t=Transformer.from_crs(_epsg_in,_epsg_out)
    _coord_out=_t.transform(_coord_in[0],_coord_in[1])
    return _coord_out

def euler_to_rotation(omega, phi, kappa):
	#XYZ order
	#https://en.wikipedia.org/wiki/Rotation_matrix
	Rx=np.array([[1,0,0],[0,umath.cos(omega),-umath.sin(omega)],[0,umath.sin(omega),umath.cos(omega)]])
	Ry=np.array([[umath.cos(phi),0,umath.sin(phi)],[0,1,0],[-umath.sin(phi),0,umath.cos(phi)]])
	Rz=np.array([[umath.cos(kappa),-umath.sin(kappa),0],[umath.sin(kappa),umath.cos(kappa),0],[0,0,1]])
	return Rz@Ry@Rx
	

def world_to_cam(o,p,k,x,y,z,a,b,c,K):
	#XYZ order
	#https://en.wikipedia.org/wiki/Rotation_matrix
	_Point=np.array([x,y,z])
	_Cam=np.array([a,b,c])
	Rx=np.array([[1,0,0],[0,cos(o),-sin(o)],[0,sin(o),cos(o)]])
	Ry=np.array([[cos(p),0,sin(p)],[0,1,0],[-sin(p),0,cos(p)]])
	Rz=np.array([[cos(k),-sin(k),0],[sin(k),cos(k),0],[0,0,1]])
	P_c= Matrix(K@Rz@Ry@Rx@(_Point-_Cam))
	P_c[:,:2]=P_c[:,:2]/P_c[2]
	return P_c

def std_to_diagonal(input):
	return np.diagflat(input)

def covariance_matrix(l,m,n,t,u,v,d,e,f):
	Q=np.r_[l,m,n,t,u,v,d,e,f]
	Q=np.diagflat(np.power(Q,2))
	return Q 

def world_to_cam_propagation(o,p,k,x,y,z,a,b,c,K,Q):
	"""
	omega, phi, kappa: ufloat
	P,T: unumpy matrix (3,1)
	Q: matrix(9,9)
	"""
	J_w2c=world_to_cam(o,p,k,x,y,z,a,b,c,unumpy.nominal_values(K))
	MU=J_w2c 
	J_w2c=J_w2c.jacobian(Matrix([o,p,k,x,y,z,a,b,c]))
	COV=J_w2c@Q@J_w2c.T
	return MU,COV

def substitute_variable(_var,o,p,k,l,m,n,x,y,z,t,u,v,a,b,c,d,e,f,omega,phi,kappa,P,T):
	#return np.array(Matrix(_var).subs([(o,omega.nominal_value),(p,phi.nominal_value),(k,kappa.nominal_value),
			#(l,omega.std_dev),(m,phi.std_dev),(n,kappa.std_dev),
			#(x,unumpy.nominal_values(P)[0,0]),(y,unumpy.nominal_values(P)[1,0]),(z,unumpy.nominal_values(P)[2,0]),
			#(t,unumpy.std_devs(P)[0,0]),(u,unumpy.std_devs(P)[1,0]),(v,unumpy.std_devs(P)[2,0]),
			#(a,unumpy.nominal_values(T)[0,0]),(b,unumpy.nominal_values(T)[1,0]),(c,unumpy.nominal_values(T)[2,0]),
			#(d,unumpy.std_devs(T)[0,0]),(e,unumpy.std_devs(T)[1,0]),(f,unumpy.std_devs(T)[2,0]),
#]),dtype=float)
	return np.array(Matrix(_var).xreplace({o:omega.nominal_value,p:phi.nominal_value,k:kappa.nominal_value,
			l:omega.std_dev,m:phi.std_dev,n:kappa.std_dev,
			x:unumpy.nominal_values(P)[0,0],y:unumpy.nominal_values(P)[1,0],z:unumpy.nominal_values(P)[2,0],
			t:unumpy.std_devs(P)[0,0],u:unumpy.std_devs(P)[1,0],v:unumpy.std_devs(P)[2,0],
			a:unumpy.nominal_values(T)[0,0],b:unumpy.nominal_values(T)[1,0],c:unumpy.nominal_values(T)[2,0],
			d:unumpy.std_devs(T)[0,0],e:unumpy.std_devs(T)[1,0],f:unumpy.std_devs(T)[2,0],
}),dtype=float)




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
                  fill=True,edgecolor="None", **kwargs)
    ax.add_patch(ell)
    return ell


