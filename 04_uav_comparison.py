#TODO 
import argparse
import numpy as np
import cv2
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm
from lib.photogrammetry_world_to_cam import *
from lib.statistic import *
from scipy.stats import pearsonr,kendalltau
from skimage.measure import shannon_entropy
from sklearn.decomposition import PCA
#------Step 0

parser=argparse.ArgumentParser(
                    prog='comparing photogrammetric depth with MDE depth',
                    description='this piece of code would compare photogrammetric depth with MDE depth.',
                    add_help=True)
parser.add_argument("--photogrammetry",help="Reprojected photogrammetric data in npy format",type=str,default=0,required=True)
parser.add_argument("--mde",help="MDE depth data in npy format",type=str,default=0,required=True)
parser.add_argument("--rgb",help="RGB image",type=str,default=0,required=True)
parser.add_argument("--w",help="Image width in pixel",type=int,default=0,required=True)
parser.add_argument("--h",help="Image height in pixel",type=int,default=0,required=True)
parser.add_argument("--output",help="output npy path",type=str,required=True)
args = parser.parse_args()

#------Step 1- import MDE and Photogrammetry reprojection-----
rgb = cv2.imread(args.rgb,cv2.IMREAD_GRAYSCALE)
photogrammetry=np.load(args.photogrammetry)
mde=np.load(args.mde)
mde=cv2.resize(mde,(args.w,args.h),interpolation=cv2.INTER_CUBIC)
SAMPLE_SIZE=30


#------Step 1B -normalize photogrammetric data
photogrammetry[:,2]=(photogrammetry[:,2]-photogrammetry[:,2].min())/(photogrammetry[:,2].max()-photogrammetry[:,2].min())

#------Step 2- sample 
#x,y,z,r,g,b,cov_00,cov_01,cov_02,cov_10,cov_11,cov_12,cov_20,cov_21,cov_22
sample=[] #u,v,real_z,depth
for _index in tqdm(range(photogrammetry.shape[0])):#(photogrammetry.shape[0])):
	rng = np.random.default_rng()
	_mean=photogrammetry[_index,:2]
	_cov=photogrammetry[_index,[7,8,10,11]].reshape(2,2)
	_xy = np.unique(rng.multivariate_normal(_mean, _cov, size=SAMPLE_SIZE).astype(int),axis=0)
	_xy = _xy[_xy[:,0]>0]
	_xy=_xy[_xy[:,0]<8192]
	_xy=_xy[_xy[:,1]>0]
	_xy=_xy[_xy[:,1]<5460]
	_mean_mde=np.mean(np.array([mde[_xy[_i][1],_xy[_i][0]] for _i in range(_xy.shape[0])])).astype(float)
	_s=photogrammetry[_index,:3].tolist()
	_s.append(_mean_mde)
	sample.append(_s)

sample=pd.DataFrame(sample,columns=["u","v","photogrammetric depth","MDE infer depth"])

#------Step 3- analysis
pear_corr = pearsonr(sample["photogrammetric depth"],sample["MDE infer depth"]).statistic
tau=kendalltau(sample["photogrammetric depth"],sample["MDE infer depth"]).statistic
shannon=shannon_entropy(rgb)
pca=PCA_analysis(sample["MDE infer depth"],sample["photogrammetric depth"])
np.save(args.output,np.array([args.rgb,pear_corr,tau,shannon,pca]))


#------Step 4- plot
heatmap, xedges, yedges = np.histogram2d(sample["MDE infer depth"],sample["photogrammetric depth"], bins=50)
plt.imshow(heatmap.T, origin='lower', cmap='viridis', aspect='auto')
plt.colorbar(label='Density')
plt.title('Correlation between Photogrammetric Depth and MDE inference Depth')
plt.ylabel('Photogrammetric Depth')
plt.xlabel('MDE Inference Depth')
plt.savefig(args.output)

#--TEMPORARY---RE-EXPORT--------------
#def export_depth(depth_reference):#,output):
#	fig, ax = plt.subplots(3,figsize=(8.27, 11.69))
#	depth=ax[0].scatter(depth_reference[:,0],depth_reference[:,1],c=depth_reference[:,2],cmap="Greys")
#	cbar = fig.colorbar(depth)
#	rgb=ax[1].scatter(depth_reference[:,0],depth_reference[:,1],c=depth_reference[:,3:6])
#	error=ax[2].scatter(depth_reference[:,0],depth_reference[:,1],c="white")
#	for _i in tqdm(range(depth_reference.shape[0])):
#		_cov=depth_reference[_i,[7,8]],depth_reference[_i,[10,11]]
#		_mean=depth_reference[_i,:2]
#		cov_ellipse(_cov, _mean, ax[2], n_std=3,alpha=0.5, facecolor="red",label="10σ")
#	for _j in range(3):
#		ax[_j].invert_yaxis()
#		ax[_j].axis("scaled")
#	plt.show()
#export_depth(photogrammetry)
