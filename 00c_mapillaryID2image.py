import pandas as pd
import os
from tqdm import tqdm
import subprocess
import json,urllib.request,requests
from exif import Image
from Equirec2Perspec import Equirec2Perspec as E2P
from lib.photogrammetry_world_to_cam import *
from lib.statistic import remove_outliers
import cv2
import numpy as np

offset_dist_limit=40

equirect_to_perspective=True
df=pd.DataFrame(pd.read_csv("LC3D/mapillary_4.csv"))
df=df.set_index('id').sort_values(by=['id']).reset_index()
_coord=[]
offset=[]
for _i in range(len(df['x'])):
    _coord=_coord+[convert_projection((df['y'][_i],df['x'][_i]),"EPSG:4326","EPSG:32648")]
    if(_i>0):
        _dist=[_coord[_i][0]-_coord[_i-1][0],_coord[_i][1]-_coord[_i-1][1]]
        if (math.sqrt(_dist[0]**2+_dist[1]**2)<offset_dist_limit):
            _kappa=math.degrees(math.atan2(_dist[0],_dist[1]))
            offset+=[[_kappa,df['angle'][_i],_kappa-df['angle'][_i],df['id'][_i],_coord[_i][0],_coord[_i][1]]]
offset=np.array(offset)
print(offset)
offset=remove_outliers(offset[:,2],2)
plt.hist(offset)
plt.show()
offset=np.mean(offset).astype(float)
print(offset)
path="LC3D/mapillary/"
subprocess.run(["mkdir",path])
angle=[45,-45,135,-135]
for _k in angle:
	subprocess.run(["mkdir",path+'/'+str(_k)])
pre_url="https://graph.mapillary.com/"
suff_url="?access_token=MLY|4463150933761310|5995ca3757fc4f9a9c8f5e96b2efaa03&fields=thumb_original_url"
list_id=list(df["id_mapillary"])
list_angle=list(df["angle"])
list_lat=list(df["y"])
list_lng=list(df["x"])
list_url=list(df["url"])

def decdeg2dms(dd):
    mult = -1 if dd < 0 else 1
    mnt,sec = divmod(abs(dd)*3600, 60)
    deg,mnt = divmod(mnt, 60)
    return (mult*deg, mult*mnt, mult*sec)


for i in tqdm(range(len(list_id))):
	_id=list_id[i]
	img_url=list_url[i]
	for j in angle:
		_path=path+'/'+str(j)+'/{}.jpg'.format(str(i)+"-"+str(_id))
		if os.path.exists(_path):
			continue
		else:
			with open(_path, 'wb') as handler:
				image_data = requests.get(img_url, stream=True).raw
				if equirect_to_perspective==True:
					equ=np.asarray(bytearray(image_data.read()), dtype="uint8")
					equ=cv2.imdecode(equ, cv2.IMREAD_COLOR)
					equ=E2P.Equirectangular(equ)
					image_data= equ.GetPerspective(90, j+offset, 0, 1000, 1000)
				_, encoded_image = cv2.imencode('.jpg', image_data)
				image_data=encoded_image.tobytes()
				img_exif=Image(image_data)
				img_exif.gps_latitude=decdeg2dms(list_lat[i])
				img_exif.gps_longitude=decdeg2dms(list_lng[i])
				img_exif.gps_altitude=float(0)
				img_exif.gps_img_direction=list_angle[i]
				handler.write(img_exif.get_file())


