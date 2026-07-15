from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
def build():
    return Pipeline([('s',StandardScaler()),('m',LogisticRegression(max_iter=1000))])
