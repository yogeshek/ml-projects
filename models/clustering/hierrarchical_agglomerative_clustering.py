# there are two appraoches in HAC - BOTTOM UP and TOP DOWN
# BOTTOM UP - consider each data point as cluster and combine closest cluster to form the larger ones.
# TOP DOWN - entire data is considered as single cluster and then divided to form smaller ones

# Metrica considered for calculating the distance

# a. non-negative
# b. symetric
# c. follows triangle inequality (summ of the two sides should be greater than the third side)

# popular distance functions are 

# 1 . Euclidean - Direct diagonal line - sqrt[(x2-x1)**2 + (y2-y1)**2]
# 2.  Manhatten -Grid-like (L-shaped blocks) - ||x2-x1||+||y2-y1||
# 3.  Cosine distance - based on the agnle between the points - 1-cos@, cos@ = x1*x2 /||x1||||x2||

# Linkage is the strategry to aggregating the clusters

# 1. Single Linkage - Merges clusters based on the shortest distance betwwen two closest point between clusters
# 2. Average Linkage - Merges clusters based on thea average distance between all the points among the clusters
# 3. complete Linkage - Merges clusters based on the distance between farthest point between clusters(which is min)
# 4. wards linkage - Sum of squared distance within each cluster. Add the sse of every pair to get total SSE. 
    # then calculates SSE for pair and merge the cluster which had minimum jump from total SSE to Combined SSE
    
################
# Algorithm HAC
# 1. Calcualte the distnace between alll the data point 
# 2. Merge the two with the min distance
# 3. Repeat the process

# Dendrograms are the graphical representation of the agglomerative process

import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import normalize

X = np.array([(8,3),(5,3),(6,4),(1,6),(2,8)])
scaled_x = normalize(X)
print(scaled_x)
plt.scatter(scaled_x[:,0],scaled_x[:,1])
plt.show()

import  scipy.cluster.hierarchy as shc
plt.figure(figsize=(8,12))
plt.title("Dendrogram")
den = shc.dendrogram(shc.linkage(scaled_x, method = 'ward'))
plt.show()

