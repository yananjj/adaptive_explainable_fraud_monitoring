import numpy as np, pandas as pd
def generate_transactions(n=10000,seed=42):
    r=np.random.default_rng(seed)
    a=r.integers(0,1000,n); m=r.integers(0,300,n)
    amount=r.lognormal(3,0.9,n); hour=r.integers(0,24,n)
    device=(r.random(n)<0.08).astype(int)
    risk=(amount>80)+(hour<5)+device
    y=r.binomial(1,1/(1+np.exp(-(risk-1.2))))
    return pd.DataFrame({'account':a,'merchant':m,'amount':amount,'hour':hour,'device':device,'fraud':y})
