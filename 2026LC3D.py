from PIL import Image
import os
import subprocess
import pandas as pd
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
#mde_list=pd.DataFrame(pd.read_csv("LC3D/img/split-MDE.csv"))

path="LC3D/scenario02/"
metadata=pd.DataFrame(pd.read_csv(path+"/metadata.csv"))
#-----RUN MDE-----------------------------------------------
def run_mde():
	subprocess.run(["python","00_da_v2.py","--path","LC3D/scenario02","--mde_list_name","split-MDE.csv","--device","cpu","--model","LC3D/depth_anything_v2_vitl.pth","--encoder","vitl","--resize","0.1"])

#run_mde()

#-----REPROJECT PHOTOGRAMMETRY-------------------------------
#reproject DSM/DTM data to camera [-h] --dem DEM --ortho ORTHO --lat LAT --lon LON --omega OMEGA --phi PHI --kappa KAPPA --w W --h H --fx FX --fy FY [--height_abs HEIGHT_ABS] [--height_rel HEIGHT_REL] [--z_scale Z_SCALE] [--y_scale Y_SCALE] [--sample_size SAMPLE_SIZE] --output OUTPUT

#print(metadata.columns)#Index(['Unnamed: 0', 'filename', 'lat', 'std_lat', 'lng', 'std_lng', 'h','std_h', 'yaw', 'roll', 'pitch', 'f', 'w', 's_w', 's_h', 'fx', 'fy'],dtype='str')

def reproject_photogrammetry():
	for _id in tqdm(range(len(metadata["filename"]))):
		#img=Image.open(path+"/img/MDE/"+str(metadata["filename"][_id])) #Open image
		#img.show()
		subprocess.run(["python","00_rasterio_reproject_to_camera.py",
				"--dem",path+"/DEM/odm_dem/dsm.tif",
				"--ortho",path+"/DEM/odm_orthophoto/odm_orthophoto.tif",
				"--lat",str(metadata["lat"][_id]),
				"--lon",str(metadata["lng"][_id]),
				"--omega",str(metadata["roll"][_id]),
				"--phi",str(metadata["pitch"][_id]-90),
				"--kappa",str(metadata["yaw"][_id]),
				"--w",str(metadata["w"][_id]),
				"--h",str(metadata["h"][_id]),
				"--fx",str(metadata["fx"][_id]),
				"--fy",str(metadata["fx"][_id]),
				"--height_abs",str(metadata["_alt"][_id]),
				"--sig_x_cam",str(metadata["std_lng"][_id]),
				"--sig_y_cam",str(metadata["std_lat"][_id]),
				"--sig_z_cam",str(metadata["std_alt"][_id]),
				"--sig_x_point",str(metadata["std_3d"][_id]),
				"--sig_y_point",str(metadata["std_3d"][_id]),
				"--sig_z_point",str(metadata["std_3d"][_id]),
				"--sig_omega",str(metadata["std_ang"][_id]),
				"--sig_phi",str(metadata["std_ang"][_id]),
				"--sig_kappa",str(metadata["std_ang"][_id]),
				"--sample_size",str(5),
				"--output",path+"/METASHAPE-REPROJECT/"+metadata["filename"][_id]])
#reproject_photogrammetry()

#-----DATA COMPARISON-------------------------------
def mde_photogrammetry_comparison():
	for _id in tqdm(range(len(metadata["filename"]))):
		subprocess.run(["python","04_uav_comparison.py",
				"--rgb",path+"/MDE/"+metadata["filename"][_id],
				"--photogrammetry",path+"/METASHAPE-REPROJECT/"+metadata["filename"][_id]+".npy",
				"--mde",path+"/MDE_INFER/vitl"+metadata["filename"][_id]+".npy",
				"--w",str(metadata["w"][_id]),
				"--h",str(metadata["h"][_id]),
				"--output",path+"/COMPARISON/"+metadata["filename"][_id],])

#mde_photogrammetry_comparison()

#-----STATS REPORT-------------------------------
def stat_report():
	_report=[]
	for _id in tqdm(range(len(metadata["filename"]))):
		_stat=np.load(path+"/COMPARISON/"+metadata["filename"][_id]+".npy").tolist()
		_report=_report+[_stat]
	_report=pd.DataFrame(_report,columns=["filename","pearson_corr","kendall_tau","shannon","PC2/PC1"])
	_report.to_csv(path+"report.csv")
	fig,axs=plt.subplots(2,2)
	axs[0,0].hist(_report["pearson_corr"].astype(float))
	axs[0,0].set_title("Pearson correlation")
	mean=np.mean(_report["pearson_corr"].astype(float))
	variance=np.var(_report["pearson_corr"].astype(float))
	axs[0,0].axvline(mean, color="red", linestyle="--",label=f"Mean: {mean:.2f} | Variance: {variance:.2f}")
	axs[0,0].legend()
	axs[0,1].hist(_report["kendall_tau"].astype(float))
	axs[0,1].set_title("Kendall correlation")
	mean=np.mean(_report["kendall_tau"].astype(float))
	variance=np.var(_report["kendall_tau"].astype(float))
	axs[0,1].axvline(mean, color="red", linestyle="--",label=f"Mean: {mean:.2f} | Variance: {variance:.2f}")
	axs[0,1].legend()
	axs[1,0].hist(_report["PC2/PC1"].astype(float))
	axs[1,0].set_title("PC2/PC1 distribution")
	mean=np.mean(_report["PC2/PC1"].astype(float))
	variance=np.var(_report["PC2/PC1"].astype(float))
	axs[1,0].axvline(mean, color="red", linestyle="--",label=f"Mean: {mean:.2f} | Variance: {variance:.2f}")
	axs[1,0].legend()
	axs[1,1].scatter(_report["shannon"].astype(float),_report["PC2/PC1"].astype(float))
	axs[1,1].set_xlabel("Shannon entropy")
	axs[1,1].set_ylabel("PC2/PC1")
	axs[1,1].set_title("Correlation between \n PC2/PC1 ratio \n and Shannon entropy")
	fig.tight_layout()
	fig.set_figwidth(10)
	fig.set_figheight(10)
	plt.savefig(path+"report.jpg",dpi=300)
	
	
stat_report()
