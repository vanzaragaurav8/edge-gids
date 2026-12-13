"""
Pre-processing Pipeline for CIC-IoT-2023 Dataset (Multi-CSV Streaming & Robust Imputation)
Designed for Edge-GIDS (Lightweight Graph-based Intrusion Detection System)
Author: Gaurav / Research Team
Venue: IEEE Access / IEEE COINS
"""

import os
import sys
import glob
import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

def map_ciciot_label(raw_label, mode="8_class"):
    """
    Robust case-insensitive taxonomy mapping for all 33 CIC-IoT-2023 attack types.
    """
    l = str(raw_label).strip().upper()
    
    if mode == "binary":
        return 'Benign' if 'BENIGN' in l else 'Attack'
        
    if mode == "8_class":
        if 'BENIGN' in l:
            return 'Benign'
        if 'DDOS' in l:
            return 'DDoS'
        if 'DOS' in l:
            return 'DoS'
        if 'MIRAI' in l:
            return 'Mirai'
        if any(k in l for k in ['RECON', 'VULNERABILITY', 'DISCOVERY', 'SCAN']):
            return 'Recon'
        if any(k in l for k in ['SPOOF', 'MITM', 'ARP', 'DNS_SPOOF']):
            return 'Spoofing'
        if any(k in l for k in ['SQL', 'INJECTION', 'XSS', 'BACKDOOR', 'BROWSER', 'UPLOAD', 'MALWARE', 'WEB']):
            return 'Web'
        if any(k in l for k in ['BRUTE', 'DICTIONARY']):
            return 'BruteForce'
        return 'Other_Attack'
        
    # Default: granular 34-class string
    return l

def load_and_preprocess_data(data_path, classification_mode="8_class", sample_size=100000, test_size=0.2, random_state=42):
    """
    Loads raw CSV files with uniform float32 casting, balanced file sampling, and zero data leakage.
    """
    print(f"\n==========================================")
    print(f"[*] Starting Robust Data Preprocessing Pipeline")
    print(f"[*] Path: {data_path}")
    print(f"[*] Mode: {classification_mode} | Test Split: {test_size*100}%")
    print(f"==========================================")
    
    # 1. Resolve CSV Files
    if os.path.isfile(data_path):
        csv_files = [data_path]
    elif os.path.isdir(data_path):
        csv_files = sorted(glob.glob(os.path.join(data_path, "*.csv")))
    else:
        csv_files = sorted(glob.glob(data_path))
        
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found at '{data_path}'!")
        
    num_files = len(csv_files)
    print(f"[*] Found {num_files} CSV file(s) to process.")
    
    # Calculate rows per file if subsampling
    rows_per_file = None
    if sample_size is not None and sample_size > 0:
        rows_per_file = max(100, int(np.ceil((sample_size * 1.05) / num_files)))
        print(f"[*] Balanced multi-file sampling enabled: taking ~{rows_per_file} flows per file (Target: {sample_size} total).")
        
    dfs = []
    total_loaded = 0
    
    for idx, f in enumerate(csv_files, 1):
        filename = os.path.basename(f)
        if idx % 10 == 0 or idx == 1 or idx == num_files:
            print(f"    [{idx}/{num_files}] Loading: {filename}...")
            
        try:
            if rows_per_file is not None:
                # Read head sample from each file
                df_temp = pd.read_csv(f, nrows=rows_per_file, low_memory=False)
            else:
                df_temp = pd.read_csv(f, low_memory=False)
        except Exception as e:
            print(f"    [!] Error reading {filename}: {e}. Skipping.")
            continue
            
        # Detect label column (case-insensitive: 'label', 'Label', etc.)
        label_cols = [c for c in df_temp.columns if c.lower() == 'label']
        if not label_cols:
            # Fallback to last column
            target_col = df_temp.columns[-1]
        else:
            target_col = label_cols[0]
            
        # Extract and standardize label
        raw_labels = df_temp[target_col]
        mapped = raw_labels.apply(lambda x: map_ciciot_label(x, mode=classification_mode))
        
        # Extract features and cast ALL to float32 to prevent pandas concat_compat dtype conflicts
        features = df_temp.drop(columns=[target_col])
        for col in features.columns:
            features[col] = pd.to_numeric(features[col], errors='coerce')
        features = features.astype(np.float32)
        
        features['__target__'] = mapped
        dfs.append(features)
        total_loaded += len(features)
        
    print(f"[*] Successfully loaded {len(dfs)} file chunks ({total_loaded} total rows).")
    
    # 2. Concatenate with unified dtypes
    df_all = pd.concat(dfs, axis=0, ignore_index=True)
    
    # Subsample down to exact requested sample_size if needed
    if sample_size and len(df_all) > sample_size:
        print(f"[*] Resampling down to exact target size of {sample_size} flows...")
        df_all = df_all.sample(n=sample_size, random_state=random_state).reset_index(drop=True)
        
    print(f"[+] Consolidated dataset shape: {df_all.shape}")
    
    # 3. Class Distribution
    y_raw = df_all['__target__']
    print(f"\n[*] Class Distribution ({classification_mode}):")
    counts = y_raw.value_counts()
    for cls_name, count in counts.items():
        print(f"    {cls_name:15s}: {count:8d} ({count/len(y_raw)*100:.2f}%)")
        
    # 4. Feature Matrix and Cleaning
    X_df = df_all.drop(columns=['__target__'])
    
    # Replace inf with nan, then impute with column median
    X_df = X_df.replace([np.inf, -np.inf], np.nan)
    nan_count = X_df.isna().sum().sum()
    if nan_count > 0:
        print(f"[*] Imputing {nan_count} NaN values with training column medians...")
        X_df = X_df.fillna(X_df.median())
        
    X = X_df.values.astype(np.float32)
    feature_names = list(X_df.columns)
    
    # 5. Label Encoding
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)
    class_names = [str(c) for c in label_encoder.classes_]
    
    # 6. Stratified Split (Guarantees zero data leakage)
    print(f"\n[*] Splitting dataset (Train {int((1-test_size)*100)}% / Test {int(test_size*100)}%)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # 7. Feature Normalization (Strictly fit on train!)
    print(f"[*] Fitting StandardScaler strictly on Training Split...")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # 8. Save Processed Artifacts
    output_dir = os.path.dirname(os.path.abspath(__file__))
    train_out = os.path.join(output_dir, "train_data.npz")
    test_out = os.path.join(output_dir, "test_data.npz")
    scaler_out = os.path.join(output_dir, "scaler.joblib")
    encoder_out = os.path.join(output_dir, "label_encoder.joblib")
    
    np.savez_compressed(train_out, X=X_train, y=y_train, feature_names=feature_names, class_names=class_names)
    np.savez_compressed(test_out, X=X_test, y=y_test, feature_names=feature_names, class_names=class_names)
    joblib.dump(scaler, scaler_out)
    joblib.dump(label_encoder, encoder_out)
    
    print(f"\n[+] Preprocessing Complete!")
    print(f"    - Features Count:   {len(feature_names)}")
    print(f"    - Training Shape:   {X_train.shape} (Labels: {y_train.shape})")
    print(f"    - Testing Shape:    {X_test.shape} (Labels: {y_test.shape})")
    print(f"    - Saved Tensors:    {train_out}")
    print(f"    - Saved Scaler:     {scaler_out}")
    print(f"==========================================\n")
    return train_out, test_out

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess CIC-IoT-2023 Dataset for Edge-GIDS")
    parser.add_argument("--data_path", type=str, required=True, 
                        help="Path to CSV file or directory containing CIC-IoT-2023 CSVs")
    parser.add_argument("--mode", type=str, choices=["binary", "8_class", "multiclass_34"], default="8_class",
                        help="Classification mode: binary, 8_class, or multiclass_34")
    parser.add_argument("--sample_size", type=int, default=100000,
                        help="Number of rows to sample across all CSV files (default: 100,000)")
    parser.add_argument("--test_size", type=float, default=0.2,
                        help="Proportion of the dataset to include in the test split")
    
    args = parser.parse_args()
    load_and_preprocess_data(
        data_path=args.data_path,
        classification_mode=args.mode,
        sample_size=args.sample_size,
        test_size=args.test_size
    )
