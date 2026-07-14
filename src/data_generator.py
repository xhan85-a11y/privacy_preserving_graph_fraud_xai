import numpy as np
import pandas as pd

def generate_transactions(n=3000, seed=42):
    np.random.seed(seed)
    rows=[]
    for i in range(n):
        account=np.random.randint(500)
        merchant=np.random.randint(80)
        amount=np.random.gamma(2,60)
        label=int(amount>150 and np.random.rand()>0.65)
        rows.append([account,merchant,amount,label])
    return pd.DataFrame(rows,columns=['account','merchant','amount','label'])
