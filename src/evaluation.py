from sklearn.metrics import roc_auc_score,average_precision_score
def evaluate(y,s):
    return {'roc_auc':float(roc_auc_score(y,s)),'pr_auc':float(average_precision_score(y,s))}
