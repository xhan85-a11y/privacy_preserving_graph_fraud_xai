import numpy as np

class PrivacyGraphModel:
    def fit(self,X,y):
        self.center=X.mean(axis=0)
        return self
    def predict_score(self,X):
        z=((X-self.center).sum(axis=1))/100
        return 1/(1+np.exp(-z))
