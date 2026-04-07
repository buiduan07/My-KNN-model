import numpy as np

def train_test_split(X,y,test_size=0.2):
    indices=np.random.permutation(len(X))
    test_samples=int(len(X)*test_size)
    test_idx, train_idx=indices[:test_samples], indices[test_samples:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]

def accuracy(y_true, y_pred):
    return np.sum(y_true==y_pred)/len(y_true)