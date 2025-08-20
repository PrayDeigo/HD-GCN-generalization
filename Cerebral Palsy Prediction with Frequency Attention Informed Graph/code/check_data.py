import numpy as np
X = np.load('X_rvi38.npy', allow_pickle=True)
y = np.load('y_rvi38.npy')
print(X.shape, y.shape)
print(X[0].shape)  # 第一个样本的[帧数, 25, 2]
print(y) 