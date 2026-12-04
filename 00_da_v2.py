import pandas as pd
import cv2
import torch
from DA2.depth_anything_v2.dpt import DepthAnythingV2
import matplotlib.pyplot as plt
import numpy as np
import argparse
from tqdm import tqdm

#---parameters---------------------------------------------------
parser = argparse.ArgumentParser(prog="DepthAnythinV2 inference",description ='Running DepthAnythingV2 model on photo, output as npy data. In the working-path there should have MDE folder containing images and a csv image list to be infered and MDE_INFER output',add_help=True)
parser.add_argument("--path",help="working folder path",type=str,required=True)
parser.add_argument("--mde_list_name",help="input photo csv",type=str,required=True)
parser.add_argument("--device",help="device for the inference:cuda, cpu,etc.",type=str,default="cpu")
parser.add_argument("--model",help="model path",type=str,default="'DA2/depth_anything_v2_vitl.pth",required=True)
parser.add_argument("--encoder",help="model encoder vitl,vits,vitb or vitg corresponding to small,big,large,giant",type=str,default="'DA2/depth_anything_v2_vitl.pth",required=True)
parser.add_argument("--resize",help="resize scale image. e.g. 0.1 for rescale 10 times smaller",type=float,default=0.1)

#input, output, device, model, resize

args = parser.parse_args()

#---variables----------------------------------------------------
DEVICE = 'cpu'

model_configs = {
    'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
    'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
}

encoder = args.encoder

#---load model---------------------------------------------------
model = DepthAnythingV2(**model_configs[encoder])
model.load_state_dict(torch.load(args.model, map_location='cpu'))
model = model.to(DEVICE).eval()

#---load image---------------------------------------------------
mde_list=pd.DataFrame(pd.read_csv(args.path+"/"+args.mde_list_name))

for i in tqdm(range(len(mde_list["filename"]))):
	i=mde_list["filename"][i]
	raw_img = cv2.imread(args.path+"/MDE/"+i)
	_scale=args.resize
	_h,_w=int(raw_img.shape[0]*_scale),int(raw_img.shape[1]*_scale)
	raw_img=cv2.resize(raw_img,(_w,_h),interpolation=cv2.INTER_LINEAR)
	#----------------------------------------------------------------
	# HxW raw depth map in numpy
	depth = model.infer_image(raw_img) 
	depth = 1/depth
	depth = (depth-depth.min())/(depth.max()-depth.min()) 
	fig,ax=plt.subplots()
	depth_plot=ax.imshow(depth,cmap="Greys")
	cbar = fig.colorbar(depth_plot)
	plt.savefig(args.path+"/MDE_INFER/"+encoder+i+"-preview.jpg")

	np.save(args.path+"/MDE_INFER/"+encoder+i,depth)
