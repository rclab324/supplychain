import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

from config import DATA_PATH, FEATURES, TARGET, TEST_SIZE, RANDOM_STATE


def load_and_clean_data():
    df = pd.read_csv(DATA_PATH)
    # parse date columns
    date_cols = ['ProcuredDate', 'OrderDate', 'ShipDate', 'DeliveryDate']
    for c in date_cols:
        df[c] = pd.to_datetime(df[c], dayfirst=True, errors='coerce')
    # feature engineering
    df["Delivery_time"] = (df["DeliveryDate"] - df["OrderDate"]).dt.days
    # parse cost/price
    for c in ["Unit Cost", "Unit Price"]:
        df[c] = pd.to_numeric(
            df[c].str.replace("$", "").str.replace(",", ""), errors='coerce'
        )
    # profit
    df[TARGET] = ((df["Unit Price"] - df["Unit Cost"]) *
                  df["Order Quantity"] * (1 - df["Discount Applied"]))
    # drop unused
    drop_cols = ["OrderNumber", *date_cols, "CurrencyCode"]
    df = df.drop(columns=[c for c in drop_cols if c in df])
    # outlier trimming
    def remove_outliers_iqr(frame, col):
        q1, q3 = frame[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lb, ub = q1 - 1.5*iqr, q3 + 1.5*iqr
        return frame[(frame[col] >= lb) & (frame[col] <= ub)]
    for col in ["Delivery_time", "Order Quantity", "Unit Cost", "Unit Price", TARGET]:
        df = remove_outliers_iqr(df, col)
    return df


def preprocess_data(df):
    # encode categoricals
    for col in ["Sales Channel", "WarehouseCode"]:
        df[col] = LabelEncoder().fit_transform(df[col])
    # split
    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=True
    )
    # scale
    x_scaler = StandardScaler().fit(X_train)
    y_scaler = StandardScaler().fit(y_train.values.reshape(-1,1))
    X_train_scaled = x_scaler.transform(X_train)
    X_test_scaled  = x_scaler.transform(X_test)
    y_train_scaled = y_scaler.transform(y_train.values.reshape(-1,1))
    y_test_scaled  = y_scaler.transform(y_test.values.reshape(-1,1))
    return X_train_scaled, X_test_scaled, y_train_scaled, y_test_scaled, x_scaler, y_scaler
