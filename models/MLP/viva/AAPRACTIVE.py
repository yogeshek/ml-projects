from sklearn.datasets import load_iris
import matplotlib.pyplot as plt

X, y = load_iris(as_frame=True, return_X_y=True)   # X = DataFrame, y = Series
print(type(X))

print(type(X))

print(X.head())

# X['sepal length (cm)'].hist(bins=20)
# plt.show()

cols = X.columns
print(cols)

fig, axes = plt.subplots(2,2,figsize=(8,6))

for ax, col in zip(axes.flat, cols):
    X[col].hist(ax=ax, bins=20)
    ax.set_title(col)

plt.tight_layout()
plt.show()