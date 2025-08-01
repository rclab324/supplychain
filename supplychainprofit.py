import numpy as np
from config import LB, UB, DIM, POP_SIZE, MAX_ITERS
from data_utils import load_and_clean_data, preprocess_data
from optimizer import ssaleo
from objective import objective_function
from metrics_utils import evaluate_model
from store_data import store_data
from xgboost import XGBRegressor


def main():
    # Load and prepare data
    df = load_and_clean_data()
    X_train, X_test, y_train, y_test, x_scaler, y_scaler = preprocess_data(df)

    best_r2 = -np.inf
    best_train_metrics = None
    best_test_metrics = None

    print("Run Metrics:")
    print("Run	R2_train	R2_test	RMSE_train	RMSE_test	MSE_train	MSE_test	ME_train	ME_test	MBE_train	MBE_test	RAE_train	RAE_test")

    # Multiple runs of SSALEO
    for run in range(1, 2):
        sol = ssaleo(lambda p: objective_function(p, X_train, y_train), LB, UB, DIM, POP_SIZE, MAX_ITERS)
        store_data(sol)

        # Train final model with found hyperparameters
        lr, md, ne, ss, cs, gm = sol.bestIndividual
        model = XGBRegressor(
            learning_rate=float(lr),
            max_depth=int(md),
            n_estimators=int(ne),
            subsample=float(ss),
            colsample_bytree=float(cs),
            gamma=float(gm),
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train, y_train.ravel())

        # Evaluate metrics
        train_metrics = evaluate_model(model, X_train, y_train)
        test_metrics = evaluate_model(model, X_test, y_test)

        # Print metrics for this run
        print(f"{run}	"
              f"{train_metrics.R2():.6f}	{test_metrics.R2():.6f}	"
              f"{train_metrics.RMSE():.6f}	{test_metrics.RMSE():.6f}	"
              f"{train_metrics.MSE():.6f}	{test_metrics.MSE():.6f}	"
              f"{train_metrics.ME():.6f}	{test_metrics.ME():.6f}	"
              f"{train_metrics.MBE():.6f}	{test_metrics.MBE():.6f}	"
              f"{train_metrics.RAE():.6f}	{test_metrics.RAE():.6f}")

        # Track best model
        if test_metrics.R2() > best_r2:
            best_r2 = test_metrics.R2()
            best_train_metrics = train_metrics
            best_test_metrics = test_metrics

    # Summary of best model
    print("=== Best Model Summary ===")
    print("Phase	R2	RMSE	MSE	ME	MBE	RAE")
    print(f"Train	{best_train_metrics.R2():.6f}	{best_train_metrics.RMSE():.6f}	"
          f"{best_train_metrics.MSE():.6f}	{best_train_metrics.ME():.6f}	"
          f"{best_train_metrics.MBE():.6f}	{best_train_metrics.RAE():.6f}")
    print(f"Test 	{best_test_metrics.R2():.6f}	{best_test_metrics.RMSE():.6f}	"
          f"{best_test_metrics.MSE():.6f}	{best_test_metrics.ME():.6f}	"
          f"{best_test_metrics.MBE():.6f}	{best_test_metrics.RAE():.6f}")

if __name__ == "__main__":
    main()
