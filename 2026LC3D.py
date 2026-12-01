import os
import subprocess
import pandas as pd
metadata=pd.DataFrame(pd.read_csv("LC3D/img/metadata.csv"))
mde_list=pd.DataFrame(pd.read_csv("LC3D/img/split-MDE.csv"))

#-----RUN MDE-----------------------------------------------

print(mde_list.columns)
path="LC3D/img"
try:
    os.mkdir(path+"MDE_INFER")
except:
    print("folder MDE_INFER exists")

subprocess.run(["python","00_da_v2.py"])
#------


