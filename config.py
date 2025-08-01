import os
from pathlib import Path

# Paths
DATA_PATH = Path("US_Regional_Sales_Data.csv")
RESULTS_DIR = Path(os.getcwd())

# Features and target
FEATURES = [
    "Sales Channel", "WarehouseCode",       # categorical (encoded)
    "Order Quantity", "Discount Applied",   # numeric
    "Unit Cost", "Unit Price", "Delivery_time"
]
TARGET = "Profit"

LB = [0.01, 3, 10, 0.5, 0.5, 0.0]   # learning_rate, max_depth, n_estimators, subsample, colsample_bytree, gamma
UB = [0.3,  10, 150, 1.0, 1.0, 5.0]



DIM = len(LB)

# Optimizer settings
POP_SIZE = 30
MAX_ITERS = 50

# Model and training settings
RANDOM_STATE = 42
TEST_SIZE = 0.20

# Plotting defaults
NAME = "SSALEO-XGBOOST"
COLOR = "#003366"
