import argparse
import pandas as pd
import kagglehub
import os

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="data")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    
    # Download Pakistan House Price Dataset from Kaggle
    print("Downloading Pakistan House Price Dataset from Kaggle...")
    path = kagglehub.dataset_download("jillanisofttech/pakistan-house-price-dataset")
    print("Path to dataset files:", path)
    
    # Find the CSV file in the downloaded directory
    csv_files = []
    for root, dirs, files in os.walk(path):
        for file in files:
            if file.endswith('.csv'):
                csv_files.append(os.path.join(root, file))
    
    if not csv_files:
        raise FileNotFoundError("No CSV file found in the downloaded dataset")
    
    # Use the first CSV file found
    source_csv = csv_files[0]
    print(f"Using CSV file: {source_csv}")
    
    # Read and save the dataset
    df = pd.read_csv(source_csv)
    output_path = os.path.join(args.out_dir, "pakistan_house_prices.csv")
    df.to_csv(output_path, index=False)
    print(f"Saved pakistan_house_prices.csv in {args.out_dir}")
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
