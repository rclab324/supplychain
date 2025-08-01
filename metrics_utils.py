from permetrics import RegressionMetric

def evaluate_model(model, X, y_true):
    preds = model.predict(X)
    return RegressionMetric(y_true, preds, decimal=6)
