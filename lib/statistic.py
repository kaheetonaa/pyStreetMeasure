import numpy as np
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
def absrel(predict,true):
	# numpy array
	predict=np.array(predict)
	true=np.array(true)
	N=true.shape[0]
	absrel=0
	for i in range(N):
		if true[i]==0:
			N=N-1
			continue
		else:
			absrel+=abs(true[i]-predict[i])/true[i]
	absrel=absrel/N
	print(absrel)
	return absrel
	
def PCA_analysis(predict,true):
	_pca = PCA(n_components=2)
	_dataset=np.array([predict,true]).T
	_pca.fit(_dataset)
	PCn=_pca.explained_variance_
	return PCn[1]/PCn[0]

def remove_outliers(array,threshold_z):
    z = np.abs(stats.zscore(array))
    return array[np.where(z< threshold_z)]
