import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib
import os

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--in_csv", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default="data")
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(args.in_csv)
    print(f"Original dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    # Handle missing values
    df = df.dropna()
    print(f"Dataset shape after removing missing values: {df.shape}")
    
    # Identify target column (price)
    price_columns = [col for col in df.columns if 'price' in col.lower()]
    if not price_columns:
        # If no price column found, assume the last column is the target
        target_col = df.columns[-1]
    else:
        target_col = price_columns[0]
    
    print(f"Using '{target_col}' as target variable")
    
    # Separate features and target
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Identify categorical and numerical columns
    categorical_columns = X.select_dtypes(include=['object']).columns.tolist()
    numerical_columns = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    
    print(f"Categorical columns: {categorical_columns}")
    print(f"Numerical columns: {numerical_columns}")
    
    # Encode categorical variables
    label_encoders = {}
    X_encoded = X.copy()
    
    for col in categorical_columns:
        le = LabelEncoder()
        X_encoded[col] = le.fit_transform(X_encoded[col].astype(str))
        label_encoders[col] = le
    
    # Create feature mapping for Flask app
    feature_field_map = {}
    for i, col in enumerate(X_encoded.columns):
        feature_field_map[f"feature_{i}"] = col
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded.values, y.values, test_size=args.test_size, random_state=args.random_state
    )

    os.makedirs(args.out_dir, exist_ok=True)
    
    # Save processed data
    np.save(os.path.join(args.out_dir, "X_train.npy"), X_train)
    np.save(os.path.join(args.out_dir, "X_test.npy"), X_test)
    np.save(os.path.join(args.out_dir, "y_train.npy"), y_train)
    np.save(os.path.join(args.out_dir, "y_test.npy"), y_test)
    
    # Save encoders and feature information for Flask app
    joblib.dump(label_encoders, os.path.join(args.out_dir, "label_encoders.pkl"))
    joblib.dump(feature_field_map, os.path.join(args.out_dir, "feature_field_map.pkl"))
    joblib.dump(list(X_encoded.columns), os.path.join(args.out_dir, "feature_list.pkl"))
    
    print("Train/test data saved in", args.out_dir)
    print(f"Training set shape: X_train={X_train.shape}, y_train={y_train.shape}")
    print(f"Test set shape: X_test={X_test.shape}, y_test={y_test.shape}")
