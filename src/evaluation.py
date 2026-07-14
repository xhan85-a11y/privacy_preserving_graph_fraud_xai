from sklearn.metrics import roc_auc_score

def evaluate(y,s):
    return {'roc_auc':float(roc_auc_score(y,s))}
