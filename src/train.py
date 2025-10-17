import argparse
import os
import joblib
import numpy as np
from sklearn.ensemble import RandomForestRegressor
import yaml

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--model_out", type=str, default="model.pkl")
    args = parser.parse_args()

    with open("params.yaml") as f:
        params = yaml.safe_load(f)["train"]

    X_train = np.load(os.path.join(args.data_dir, "X_train.npy"))
    y_train = np.load(os.path.join(args.data_dir, "y_train.npy"))

    # Use RandomForestRegressor for house price prediction
    regressor = RandomForestRegressor(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        random_state=params["random_state"]
    )
    
    print(f"Training model with {X_train.shape[0]} samples and {X_train.shape[1]} features")
    regressor.fit(X_train, y_train)
    
    # Save the model
    joblib.dump(regressor, args.model_out)
    print("Model saved to", args.model_out)
    
    # Print some basic statistics
    print(f"Training R² score: {regressor.score(X_train, y_train):.4f}")
    print(f"Feature importance (top 5):")
    feature_names = joblib.load(os.path.join(args.data_dir, "feature_list.pkl"))
    importances = regressor.feature_importances_
    top_features = sorted(zip(feature_names, importances), key=lambda x: x[1], reverse=True)[:5]
    for feature, importance in top_features:
        print(f"  {feature}: {importance:.4f}")
