from sklearn.datasets import load_digits
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.pipeline import Pipeline

digits = load_digits()


#some of the important patameretes
#init (kmeans++, random)
#n_init - numer of time the algorithm runs
#max_iter- maximum iteration per single run 

kmeans_kwargs = {
    "init":"random",
    "n_init":50,
    "max_iter":20,
    "random_state":42,
}  

pipeline = Pipeline(steps=[
    ("scaler",MinMaxScaler()),
    ("clustering",KMeans(n_clusters=10,**kmeans_kwargs))
])

pipeline.fit(digits.data)
cluster_centers = pipeline.named_steps['clustering'].cluster_centers_
print(cluster_centers)

#display the cluster centers
import matplotlib.pyplot as plt
fig, ax = plt.subplots(5,2, figsize=(8,12))
for i, j in zip(ax.flat, cluster_centers.reshape(10,8,8)):
    i.imshow(j)
plt.show()  

###### Elbow method
scaled_digits = MinMaxScaler().fit_transform(digits.data)

sse_digit = []
for k in range(1,12):
    kmeans = KMeans(n_clusters=k, **kmeans_kwargs)
    kmeans.fit(scaled_digits)
    sse_digit.append(kmeans.inertia_)
   

print(sse_digit)
plt.plot(range(1,12),sse_digit)
plt.show()

## silhouette_score
from sklearn.metrics import silhouette_score
import numpy as np

sil_coef_digit = []
for k in range(2,12):
    kmeans = KMeans(n_clusters=k, **kmeans_kwargs)
    kmeans.fit(scaled_digits)
    score = silhouette_score(digits.data,kmeans.labels_)
    sil_coef_digit.append(score)
print(sil_coef_digit)
plt.plot(range(2,12),sil_coef_digit)
plt.show()

print(np.argmax(sil_coef_digit)) ## +2 , range start from 2

    
    