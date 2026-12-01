from PIL import Image
import os
import subprocess
import pandas as pd
metadata=pd.DataFrame(pd.read_csv("LC3D/img/metadata.csv"))
#mde_list=pd.DataFrame(pd.read_csv("LC3D/img/split-MDE.csv"))

#-----RUN MDE-----------------------------------------------

path="LC3D/"
subprocess.run(["python","00_da_v2.py","--path","LC3D/img","--mde_list_name","split-MDE.csv","--device","cpu","--model","LC3D/img/depth_anything_v2_vits.pth","--encoder","vits","--resize","0.1"])

quit()

#-----REPROJECT PHOTOGRAMMETRY-------------------------------
#reproject DSM/DTM data to camera [-h] --dem DEM --ortho ORTHO --lat LAT --lon LON --omega OMEGA --phi PHI --kappa KAPPA --w W --h H --fx FX --fy FY [--height_abs HEIGHT_ABS] [--height_rel HEIGHT_REL] [--z_scale Z_SCALE] [--y_scale Y_SCALE] [--sample_size SAMPLE_SIZE] --output OUTPUT

#print(metadata.columns)#Index(['Unnamed: 0', 'filename', 'lat', 'std_lat', 'lng', 'std_lng', 'h','std_h', 'yaw', 'roll', 'pitch', 'f', 'w', 's_w', 's_h', 'fx', 'fy'],dtype='str')

for _id in range(len(metadata["filename"])):
	#img=Image.open(path+"/img/MDE/"+str(metadata["filename"][_id])) #Open image
	#img.show()
	subprocess.run(["python","00_rasterio_reproject_to_camera.py","--dem",path+"/dem.tif","--ortho",path+"/orthophoto.tif","--lat",str(metadata["lat"][_id]),"--lon",str(metadata["lng"][_id]),"--omega",str(metadata["roll"][_id]),"--phi",str(metadata["pitch"][_id]-90),"--kappa",str(metadata["yaw"][_id]),"--w",str(metadata["w"][_id]),"--h",str(metadata["h"][_id]),"--fx",str(metadata["fx"][_id]),"--fy",str(metadata["fx"][_id]),"--height_abs",str(metadata["_alt"][_id]),"--sample_size",str(5),"--output",path+"img/METASHAPE-REPROJECT/"+metadata["filename"][_id]])

#TODO count time, progress bar
