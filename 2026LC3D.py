from PIL import Image
import os
import subprocess
import pandas as pd
from tqdm import tqdm
#mde_list=pd.DataFrame(pd.read_csv("LC3D/img/split-MDE.csv"))

metadata=pd.DataFrame(pd.read_csv("LC3D/img/metadata.csv"))
path="LC3D/"
#-----RUN MDE-----------------------------------------------
def run_mde():
	subprocess.run(["python","00_da_v2.py","--path","LC3D/img","--mde_list_name","split-MDE.csv","--device","cpu","--model","LC3D/img/depth_anything_v2_vitl.pth","--encoder","vitl","--resize","0.1"])

#run_mde()

#-----REPROJECT PHOTOGRAMMETRY-------------------------------
#reproject DSM/DTM data to camera [-h] --dem DEM --ortho ORTHO --lat LAT --lon LON --omega OMEGA --phi PHI --kappa KAPPA --w W --h H --fx FX --fy FY [--height_abs HEIGHT_ABS] [--height_rel HEIGHT_REL] [--z_scale Z_SCALE] [--y_scale Y_SCALE] [--sample_size SAMPLE_SIZE] --output OUTPUT

#print(metadata.columns)#Index(['Unnamed: 0', 'filename', 'lat', 'std_lat', 'lng', 'std_lng', 'h','std_h', 'yaw', 'roll', 'pitch', 'f', 'w', 's_w', 's_h', 'fx', 'fy'],dtype='str')

def reproject_photogrammetry():
	for _id in tqdm(range(len(metadata["filename"]))):
		#img=Image.open(path+"/img/MDE/"+str(metadata["filename"][_id])) #Open image
		#img.show()
		subprocess.run(["python","00_rasterio_reproject_to_camera.py",
				"--dem",path+"/dem.tif",
				"--ortho",path+"/orthophoto.tif",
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
				"--sample_size",str(10),
				"--output",path+"img/METASHAPE-REPROJECT/"+metadata["filename"][_id]])
reproject_photogrammetry()
#TODO count time, progress bar
