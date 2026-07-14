import numpy as np

def graph_features(df):
    history={}
    X=[]
    for _,r in df.iterrows():
        k=(r.account,r.merchant)
        history[k]=history.get(k,0)+1
        X.append([r.amount,r.merchant,history[k]])
    return np.array(X),df.label.values
