from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error

from config import RANDOM_STATE

def objective_function(params, X_train, y_train):
    lr, md, ne, ss, cs, gm = params
    model = XGBRegressor(
        learning_rate=float(lr), max_depth=int(md), n_estimators=int(ne),
        subsample=float(ss), colsample_bytree=float(cs), gamma=float(gm),
        objective="reg:squarederror", random_state=RANDOM_STATE, n_jobs=-1
    )
    model.fit(X_train, y_train.ravel())
    preds = model.predict(X_train)
    return mean_squared_error(y_train, preds)
