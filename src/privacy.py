import numpy as np

def privatize(X,epsilon=2):
    return X+np.random.laplace(0,1/epsilon,X.shape)
