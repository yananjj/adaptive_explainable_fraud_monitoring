from sklearn.ensemble import IsolationForest,RandomForestClassifier
def anomaly():
    return IsolationForest(n_estimators=100,random_state=42)
def model():
    return RandomForestClassifier(n_estimators=120,random_state=42)
