import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np
import math
image = cv.imread("LC3D/aruco-test.jpg")
image = cv.cvtColor(image,cv.COLOR_BGR2GRAY)
mes = cv.imread("LC3D/aruco-test-measure.jpg")
mes = cv.cvtColor(mes,cv.COLOR_BGR2GRAY)
cy=710.973
cx=1304.426
fx,fy=[1911.019,1913.364]
dist_coeffs = np.array([0.2611358765575997, -1.0110330426277012, -0.0002093886108206015, 0.0024962050059223312, 1.276624056731004])
marker_length = 0.165 # meters
camera_matrix = np.array([[fx,0,cx],[0,fy,cy],[0,0,1]]) 
print("cam_matrix",camera_matrix)
half = marker_length / 2.0
aruco_origin = np.array([
    [-half,  half, 0.0],
    [ half,  half, 0.0],
    [ half, -half, 0.0],
    [-half, -half, 0.0],
], dtype=np.float64)

aruco_dict = cv.aruco.getPredefinedDictionary(
    cv.aruco.DICT_4X4_100
)
parameters = cv.aruco.DetectorParameters()
detector = cv.aruco.ArucoDetector(aruco_dict, parameters)
corners, ids, rejected = detector.detectMarkers(image)
corners=np.array(corners).reshape(4,2).astype(np.float64)
methods = ("SOLVEPNP_ITERATIVE", "SOLVEPNP_EPNP", "SOLVEPNP_P3P","SOLVEPNP_IPPE")
_ok, _rvec, _tvec = cv.solvePnP(aruco_origin, corners, camera_matrix, dist_coeffs,flags=getattr(cv,methods[0]))
dist=math.sqrt(_tvec[0]**2+_tvec[1]**2+_tvec[2]**2)
print("tvec:",_tvec)
print(corners)
fig,axs=plt.subplots(2)
axs[0].imshow(image,cmap='Greys')
axs[0].plot(corners[:,0],corners[:,1],color='red')
axs[0].text(100,100,str(dist),backgroundcolor='red',color='white')
axs[1].imshow(mes,cmap='Greys')
plt.show()
