import numpy as np
from uncertainties import unumpy,ufloat,umath
import math
from matplotlib import pyplot as plt
from matplotlib.patches import Ellipse
from scipy.stats import chi2
from lib.photogrammetry_world_to_cam import *
### Pc=K[R@P+T]

"""  --lat 45.963455361111116 --lon 7.917383638888889 --omega -0.0001474591
126878891 --phi 0.07188948967356248 --kappa 0.11738322173593 --w 8192 --h 5460 --fx 5460 --fy 5460 --height_abs 2142.469 --dem LC3D/gem_export_ellipsoid_32.t
if --output LC3D/true0080.umath. --sample_size 15 --z_scale -1 --y_scale -1
"""

#omega=-0.0001474591 
#phi=-0.07188948967356248
#kappa=0.11738322173593 

omega,phi,kappa=[1,180,0]

lat=45.963455361111116#in degrees
lon=7.917383638888889
sigma_x=0.02792
sigma_y=0.02792
sigma_z=0.05152
sigma_angle=0.01
height=2142.469

photo_width=8192
photo_height=5460
photo_fx=5476.54596100279
photo_fy=5460

omega=umath.radians(ufloat(omega,sigma_angle))
phi=umath.radians(ufloat(phi,sigma_angle))
kappa=umath.radians(ufloat(kappa,sigma_angle))



# Define T R P
T= unumpy.umatrix([10,10,1000],[sigma_x,sigma_y,sigma_z]).T#3x1
P= unumpy.umatrix([500,500,0],[0.4,0.4,0.4]).T#3x1
R=unumpy.matrix(euler_to_rotation(omega,phi,kappa))
K=unumpy.umatrix([[photo_fx,0,photo_width/2],[0,photo_fy,photo_height/2],[0,0,1]],[[0,0,0],[0,0,0],[0,0,0]])

P_photo=R@(P-T)
P_photo=P_photo/P_photo[2,0]
P_photo=K@P_photo
print(unumpy.nominal_values(R))
print(np.power(unumpy.std_devs(P_photo),2))

#-----Covariance matrix--------------------------------
import numdifftools
from sympy import sin, cos, Matrix
from sympy.abc import o,p,k,x,y,z,a,b,c


#-----Step-1-"covariance"-------------------------------------
# Q order omega,phi,kappa,Point(x,y,z), Camera(x,y,z)

Q=covariance_matrix(omega,phi,kappa,T,P)

MU,COV=world_to_cam_propagation(o,p,k,x,y,z,K,omega,phi,kappa,P,T,Q)


fig, axs = plt.subplots(3)
order=[[0,1],[0,2],[1,2]]
for i in range(len(order)):
	_o=order[i]
	mean = MU[0,_o] 
	cov = [[COV[_o[0],_o[0]],COV[_o[0],_o[1]]],[COV[_o[1],_o[0]],COV[_o[1],_o[1]]]]
	print(cov)
	axs[i].scatter(mean[0],mean[1])
	cov_ellipse(cov, mean, axs[i], n_std=1, color="red", label="1σ")
	cov_ellipse(cov, mean, axs[i], conf=0.95, color="blue", label="95%")
	axs[i].set_aspect("equal")
	axs[i].legend()
plt.show()
