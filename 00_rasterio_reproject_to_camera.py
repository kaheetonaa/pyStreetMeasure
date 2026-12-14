#K=3x3 matrix
#extrinsic=[R|t] 4x3 matrix
#cam_coord in ecef-->enu raster local
#raster=wxh
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor,as_completed
from uncertainties import unumpy,ufloat,umath
import rasterio
import matplotlib.pyplot as plt
from pyproj import Transformer
import numpy as np
import math
import argparse
from lib.photogrammetry_world_to_cam import *
from sympy.abc import o,p,k,x,y,z,a,b,c,l,m,n,t,u,v,d,e,f
import concurrent
#---parse parameters--------------------------------

parser=argparse.ArgumentParser(
                    prog='reproject DEM data to camera',
                    description='this piece of code would reproject ellipsoidal DEM data to known camera position. The inputs are image and raster DEM with camera position and rotation. The output is a single npy file. Developed for UAV cases',
                    add_help=True)
parser.add_argument("--dem",help="ellipsodal dem file path",type=str,default=0,required=True)
parser.add_argument("--ortho",help="ellipsodal orthophoto file path",type=str,default=0,required=True)
parser.add_argument("--lat",help="Latitude of camera pose",type=float,default=0,required=True)
parser.add_argument("--lon",help="Longitude of camera pose",type=float,default=0,required=True)
parser.add_argument("--omega",help="Yaw angle of camera pose in degree",type=float,default=0,required=True)
parser.add_argument("--phi",help="Pitch angle of camera pose in degree",type=float,default=0,required=True)
parser.add_argument("--kappa",help="Roll angle of camera pose in degree",type=float,default=0,required=True)
parser.add_argument("--w",help="Image width in pixel",type=float,default=0,required=True)
parser.add_argument("--h",help="Image height in pixel",type=float,default=0,required=True)
parser.add_argument("--fx",help="Focal length x",type=float,default=0,required=True)
parser.add_argument("--fy",help="Focal length y",type=float,default=0,required=True)
parser.add_argument("--height_abs",help="Absolute height of camera pose",type=float,default=-9999)
parser.add_argument("--z_scale",help="inverse z scale by put -1",type=int,default=1)
parser.add_argument("--y_scale",help="inverse y scale by put -1",type=int,default=1)
parser.add_argument("--sample_size",help="sample_size",type=int,default=10)
parser.add_argument("--output",help="output npy path",type=str,required=True)
parser.add_argument("--sig_omega",help="std devs of omega",type=float,default=0)
parser.add_argument("--sig_kappa",help="std devs of omega",type=float,default=0)
parser.add_argument("--sig_phi",help="std devs of omega",type=float,default=0)
parser.add_argument("--sig_x_cam",help="std devs of camera x position",type=float,default=0)
parser.add_argument("--sig_y_cam",help="std devs of camera y position",type=float,default=0)
parser.add_argument("--sig_z_cam",help="std devs of camera z position",type=float,default=0)
parser.add_argument("--sig_x_point",help="std devs of 3D point position",type=float,default=0)
parser.add_argument("--sig_y_point",help="std devs of 3D point position",type=float,default=0)
parser.add_argument("--sig_z_point",help="std devs of 3D point position",type=float,default=0)
#TODO add algorithm to calculate from relative height of camera pose
args = parser.parse_args()

#----------------------------------------------------
#step 1: check camera coord, raster coord, plot them

img_lat=args.lat
img_lon=args.lon
omega=umath.radians(ufloat(args.omega,args.sig_omega))
phi=umath.radians(ufloat(args.phi,args.sig_phi))
kappa=umath.radians(ufloat(args.kappa,args.sig_phi))
img_w=args.w
img_h=args.h
img_fx=args.fx
img_fy=args.fy
dataset = rasterio.open(args.dem)
dataset_height=dataset.read(1)
dataset_ortho = rasterio.open(args.ortho).read()
print(dataset_ortho.shape)
sigma_p=[args.sig_x_point,args.sig_y_point,args.sig_z_point]
T=convert_projection((img_lat,img_lon),"EPSG:4326",dataset.crs)
T=unumpy.umatrix([T[0],T[1],args.height_abs],[args.sig_x_cam,args.sig_y_cam,args.sig_z_cam]).T
#----------------------------------------------------

#step 2: define initial matrix

inv_z=np.array([[1,0,0],[0,args.y_scale,0],[0,0,args.z_scale]])
K_intr = unumpy.umatrix([[img_fx,0,img_w/2],
		[0,img_fy,img_h/2],
		[0,0,1]],
		[[0,0,0],
		[0,0,0],
		[0,0,0]])
Q_sym=covariance_matrix(l,m,n,t,u,v,d,e,f)
MU_sym,COV_sym=world_to_cam_propagation(o,p,k,x,y,z,a,b,c,K_intr,Q_sym)

print("Q",Q_sym)
print("MU",MU_sym.shape)
print("COV",COV_sym.shape)
#----------------------------------------------------

#step 3: calculate depth
#filter pixel in +-125m with 10m step
depth_reference=np.array([[-9999 for i in range(16)]])
def reproject_point(_x,_y):        
	_row,_col=dataset.index(_x,_y)
	if (dataset_height[_row,_col]>0):
		if (dataset_height[_row,_col]<3000):
			P=unumpy.umatrix([_x,_y,dataset_height[_row,_col]],sigma_p).T
			Q=substitute_variable(Q_sym,o,p,k,l,m,n,x,y,z,t,u,v,a,b,c,d,e,f,omega,phi,kappa,P,T)
			MU=substitute_variable(MU_sym,o,p,k,l,m,n,x,y,z,t,u,v,a,b,c,d,e,f,omega,phi,kappa,P,T)
			COV=substitute_variable(COV_sym,o,p,k,l,m,n,x,y,z,t,u,v,a,b,c,d,e,f,omega,phi,kappa,P,T)
			uv=np.r_[MU.reshape(-1),dataset_ortho[:,_row,_col].T/256,COV.reshape(-1)].reshape(1,-1)#x,y,z,r,g,b,alpha,cov_00,cov_01,cov_02,cov_10,cov_11,cov_12,cov_20,cov_21,cov_22
			return uv

_x_points=np.arange(T[0,0].nominal_value-125,T[0,0].nominal_value+125,args.sample_size).tolist()
_y_points=np.arange(T[1,0].nominal_value-125,T[1,0].nominal_value+125,args.sample_size).tolist()
pbar = tqdm(total=(len(_x_points)*len(_y_points)))
with ThreadPoolExecutor(max_workers=7) as executor:
		result=[executor.submit(reproject_point,_i,_j)
			for _i in _x_points
			for _j in _y_points]
		for fut in as_completed(result):
			pbar.update(1)

for uv in tqdm(result):
	if uv.result() is None:
		print("data error")
		continue
	if len(uv.result().shape)<2:
		print("data error")
		continue
	depth_reference=np.append(depth_reference,uv.result(),axis=0)
	#TODO rewrite reproject
depth_reference=depth_reference[1:]
depth_reference=depth_reference[depth_reference[:,0]>0]
depth_reference=depth_reference[depth_reference[:,0]<img_w]
depth_reference=depth_reference[depth_reference[:,1]>0]
depth_reference=depth_reference[depth_reference[:,1]<img_h]

#----------------------------------------------------
#step 4: export
np.save(args.output+".npy",depth_reference)
fig, ax = plt.subplots(3,figsize=(8.27, 11.69))
depth=ax[0].scatter(depth_reference[:,0],depth_reference[:,1],c=depth_reference[:,2],cmap="Greys")
cbar = fig.colorbar(depth)
rgb=ax[1].scatter(depth_reference[:,0],depth_reference[:,1],c=depth_reference[:,3:6])
error=ax[2].scatter(depth_reference[:,0],depth_reference[:,1],c="white")
for _i in tqdm(range(depth_reference.shape[0])):
	_cov=depth_reference[_i,[7,8,10,11]].reshape(2,2)
	_mean=depth_reference[_i,:2]
	cov_ellipse(_cov, _mean, ax[2], n_std=3,alpha=0.5, facecolor="red",label="20σ")
for _j in range(3):
	ax[_j].invert_yaxis()
	ax[_j].axis("scaled")
plt.savefig(args.output+"-preview.pdf")
