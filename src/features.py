import numpy as np
def create_features(df):
    x=df.copy()
    x['log_amount']=np.log1p(x.amount)
    x['night']=(x.hour<5).astype(int)
    x['account_freq']=x.groupby('account').amount.transform('count')
    x['merchant_freq']=x.groupby('merchant').amount.transform('count')
    x['behavior_score']=x.device+x.night*0.5
    return x
