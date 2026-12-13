"""
High-Speed Stratified Multi-CSV Dataset Sampler for CIC-IoT-2023
Ensures robust minority-class support (>200 test samples per class) while capping majority floods.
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

def map_ciciot_label(raw_label):
    l = str(raw_label).strip().upper()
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

def build_stratified_dataset(
    csv_dir=r"C:\Users\gaura\Downloads\MERGED_CSV\MERGED_CSV",
    output_dir=".",
    test_size=0.20,
    random_state=42
):
    print("=================================================================", flush=True)
    print("[*] STEP 1: Building Stratified Evaluation Subset across 63 Files", flush=True)
    print("=================================================================", flush=True)
    
    csv_files = sorted(glob.glob(os.path.join(csv_dir, "*.csv")))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {csv_dir}")
        
    print(f"[*] Total files found: {len(csv_files)}", flush=True)
    
    # Class quotas to prevent DDoS/DoS flood domination and guarantee minority representation
    class_quotas = {
        'Web': 1200,         # Target >= 200 test samples
        'BruteForce': 1200,  # Target >= 200 test samples
        'Spoofing': 2500,
        'Recon': 2500,
        'Benign': 4000,
        'Mirai': 4000,
        'DoS': 6000,
        'DDoS': 8000
    }
    
    collected_records = {cls: [] for cls in class_quotas.keys()}
    
    print("[*] Target class capacities (balanced for edge benchmark):", flush=True)
    for k, v in class_quotas.items():
        print(f"    - {k:15s}: target {v} flows", flush=True)
        
    # Stream across files until quotas are satisfied
    for idx, f in enumerate(csv_files, 1):
        all_full = all(sum(len(c) for c in collected_records[c]) >= class_quotas[c] for c in class_quotas.keys())
        if all_full:
            print("[+] All target class quotas fulfilled!", flush=True)
            break
            
        print(f"    [{idx:2d}/{len(csv_files)}] Scanning: {os.path.basename(f)}...", flush=True)
        
        # Read file with low memory
        for chunk in pd.read_csv(f, chunksize=50000, low_memory=False):
            label_col = [c for c in chunk.columns if c.lower() == 'label'][0]
            mapped_labels = chunk[label_col].apply(map_ciciot_label)
            
            # For each needed class, extract rows before converting types
            for cls_name, quota in class_quotas.items():
                current_cnt = sum(len(c) for c in collected_records[cls_name])
                needed = quota - current_cnt
                if needed > 0:
                    cls_mask = (mapped_labels == cls_name)
                    if cls_mask.any():
                        cls_rows = chunk.loc[cls_mask].head(needed)
                        collected_records[cls_name].append(cls_rows)
                        
    # Combine collected chunks
    dfs = []
    y_all = []
    print("\n[*] Final Collected Counts Across Entire Corpus:", flush=True)
    for cls_name in class_quotas.keys():
        if collected_records[cls_name]:
            cls_df = pd.concat(collected_records[cls_name], axis=0, ignore_index=True)
            label_col = [c for c in cls_df.columns if c.lower() == 'label'][0]
            feat_df = cls_df.drop(columns=[label_col])
            
            # Fast numeric coercion only on the kept rows
            for c in feat_df.columns:
                feat_df[c] = pd.to_numeric(feat_df[c], errors='coerce')
            feat_df = feat_df.astype(np.float32)
            
            dfs.append(feat_df)
            y_all.extend([cls_name] * len(feat_df))
            print(f"    {cls_name:15s}: {len(feat_df):6d} flows", flush=True)
        else:
            print(f"    {cls_name:15s}: 0 flows (Warning)", flush=True)
            
    df_features = pd.concat(dfs, axis=0, ignore_index=True)
    y_raw = np.array(y_all)
    
    # Impute any NaN with column median
    df_features = df_features.replace([np.inf, -np.inf], np.nan)
    df_features = df_features.fillna(df_features.median())
    
    X = df_features.values.astype(np.float32)
    feature_names = list(df_features.columns)
    
    # Encode labels
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)
    class_names = [str(c) for c in label_encoder.classes_]
    
    print(f"\n[*] Total Consolidated Samples: {len(y)} | Features: {len(feature_names)}", flush=True)
    
    # Stratified Train/Test Split (ensuring every class is split 80/20)
    print(f"[*] Performing Stratified Split (80% Train, 20% Test)...", flush=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Check test support
    print("[*] Test Set Support Per Class (Target: >= 100 for all classes):", flush=True)
    test_counts = np.bincount(y_test, minlength=len(class_names))
    for i, cls_name in enumerate(class_names):
        print(f"    - {cls_name:15s}: {test_counts[i]:5d} test flows", flush=True)
        assert test_counts[i] >= 100, f"Class {cls_name} has insufficient test support ({test_counts[i]} < 100)!"
        
    # Feature Normalization (Strictly fit on train!)
    print("[*] Normalizing features: fitting StandardScaler on training split only...", flush=True)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    # Save artifacts
    train_out = os.path.join(output_dir, "train_stratified.npz")
    test_out = os.path.join(output_dir, "test_stratified.npz")
    scaler_out = os.path.join(output_dir, "scaler_stratified.joblib")
    encoder_out = os.path.join(output_dir, "encoder_stratified.joblib")
    
    np.savez_compressed(train_out, X=X_train, y=y_train, feature_names=feature_names, class_names=class_names)
    np.savez_compressed(test_out, X=X_test, y=y_test, feature_names=feature_names, class_names=class_names)
    joblib.dump(scaler, scaler_out)
    joblib.dump(label_encoder, encoder_out)
    
    print(f"\n[+] Stratified Data Ready:", flush=True)
    print(f"    - Train Samples: {len(y_train)}", flush=True)
    print(f"    - Test Samples:  {len(y_test)}", flush=True)
    print(f"    - Saved to: {train_out} and {test_out}", flush=True)
    print("=================================================================\n", flush=True)
    return train_out, test_out

if __name__ == "__main__":
    build_stratified_dataset()
