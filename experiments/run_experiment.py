from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from sklearn.model_selection import train_test_split
from src.data_generator import generate_transactions
from src.features import create_features
from src.baseline import build
from src.model import anomaly,model
from src.evaluation import evaluate
from src.visualization import plot
import pandas as pd

df=create_features(generate_transactions())
cols=['amount','log_amount','night','device','account_freq','merchant_freq','behavior_score']
X=df[cols]; y=df.fraud
X1,X2,y1,y2=train_test_split(X,y,test_size=.3,random_state=42)
b=build(); b.fit(X1,y1)
iso=anomaly(); iso.fit(X1)
X1=X1.copy(); X2=X2.copy()
X1['anomaly']= -iso.decision_function(X1)
X2['anomaly']= -iso.decision_function(X2)
h=model(); h.fit(X1,y1)
res={'baseline':evaluate(y2,b.predict_proba(X2.drop(columns=['anomaly']))[:,1]),
'hybrid':evaluate(y2,h.predict_proba(X2)[:,1])}
Path('outputs').mkdir(exist_ok=True)
pd.Series(res).to_json('outputs/metrics.json')
plot(h.predict_proba(X2)[:,1],'outputs/risk.png')
print(res)
