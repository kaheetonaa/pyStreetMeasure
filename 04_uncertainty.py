import uncertainties
import numpy as np
from uncertainties import unumpy,ufloat,umath
import math
### Pc=K[R@P+T]

"""  --lat 45.963455361111116 --lon 7.917383638888889 --omega -0.0001474591
126878891 --phi 0.07188948967356248 --kappa 0.11738322173593 --w 8192 --h 5460 --fx 5460 --fy 5460 --height_abs 2142.469 --dem LC3D/gem_export_ellipsoid_32.t
if --output LC3D/true0080.umath. --sample_size 15 --z_scale -1 --y_scale -1
"""

#omega=-0.0001474591 
#phi=-0.07188948967356248
#kappa=0.11738322173593 

def euler_to_rotation(omega, phi, kappa):
	#XYZ order
	#https://en.wikipedia.org/wiki/Rotation_matrix
	Rx=np.array([[1,0,0],[0,umath.cos(omega),-umath.sin(omega)],[0,umath.sin(omega),umath.cos(omega)]])
	Ry=np.array([[umath.cos(phi),0,umath.sin(phi)],[0,1,0],[-umath.sin(phi),0,umath.cos(phi)]])
	Rz=np.array([[umath.cos(kappa),-umath.sin(kappa),0],[umath.sin(kappa),umath.cos(kappa),0],[0,0,1]])
	return Rz@Ry@Rx
	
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
P= unumpy.umatrix([10,10,0],[0.4,0.4,0.4]).T#3x1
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

#-----Step-0-define function---------------------------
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
#-----Step-1-"P-T"-------------------------------------
# Q order omega,phi,kappa,Point(x,y,z), Camera(x,y,z)
def std_to_diagonal(input):
	return np.diagflat(input)
R_euler=unumpy.matrix([[omega],[phi],[kappa]])
Q=np.r_[unumpy.std_devs(R_euler),unumpy.std_devs(P),unumpy.std_devs(T)]
Q=np.diagflat(np.power(Q,2))

print(Q.shape)
#jacobian matrix
J_w2c=world_to_cam(o,p,k,x,y,z,a,b,c,unumpy.nominal_values(K))
print(J_w2c.subs([(o,omega.nominal_value),(p,phi.nominal_value),(k,kappa.nominal_value),
		(x,unumpy.nominal_values(P)[0,0]),(y,unumpy.nominal_values(P)[1,0]),(z,unumpy.nominal_values(P)[2,0]),
		(a,unumpy.nominal_values(T)[0,0]),(b,unumpy.nominal_values(T)[1,0]),(c,unumpy.nominal_values(T)[2,0])]))
J_w2c=J_w2c.jacobian(Matrix([o,p,k,x,y,z,a,b,c]))
COV=J_w2c@Q@J_w2c.T
print(COV.subs([(o,omega.nominal_value),(p,phi.nominal_value),(k,kappa.nominal_value),
		(x,unumpy.nominal_values(P)[0,0]),(y,unumpy.nominal_values(P)[1,0]),(z,unumpy.nominal_values(P)[2,0]),
		(a,unumpy.nominal_values(T)[0,0]),(b,unumpy.nominal_values(T)[1,0]),(c,unumpy.nominal_values(T)[2,0])]))
#TODO diagonal covariance --> propagation J@cov@J.T
