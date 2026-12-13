"""
Baseline Benchmarking Suite for Edge-GIDS (IoT Intrusion Detection)
Evaluates Random Forest, XGBoost, Deep MLP, and 1D-CNN on both ML and System Metrics.
Author: Gaurav / Research Team
Venue: IEEE Access / IEEE COINS
"""

import os
import sys
import time
import argparse
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier

# Optional imports with fallbacks
try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    from sklearn.ensemble import HistGradientBoostingClassifier
    HAS_XGBOOST = False

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# ==========================================
# 1. PyTorch Deep Learning Baseline Models
# ==========================================

class EdgeMLP(nn.Module):
    """
    Lightweight 3-layer Multi-Layer Perceptron optimized for low inference latency.
    """
    def __init__(self, input_dim, num_classes, hidden_dim=128):
        super(EdgeMLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, num_classes)
        )

    def forward(self, x):
        return self.net(x)

class EdgeCNN1D(nn.Module):
    """
    1D-Convolutional Neural Network for local pattern correlation across flow metrics.
    """
    def __init__(self, input_dim, num_classes):
        super(EdgeCNN1D, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(4)
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * 4, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        # x: (batch_size, input_dim) -> (batch_size, 1, input_dim)
        x = x.unsqueeze(1)
        feat = self.conv(x)
        feat = feat.view(feat.size(0), -1)
        return self.fc(feat)

# ==========================================
# 2. Benchmarking Evaluation Engine
# ==========================================

def calculate_metrics(y_true, y_pred):
    """Calculates comprehensive classification metrics for IEEE reporting."""
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='macro', zero_division=0)
    rec = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    
    # Calculate False Alarm Rate (FAR / FPR)
    cm = confusion_matrix(y_true, y_pred)
    # Sum over non-benign false positives if class 0 is Benign
    fp = cm.sum(axis=0) - np.diag(cm)
    fn = cm.sum(axis=1) - np.diag(cm)
    tp = np.diag(cm)
    tn = cm.sum() - (fp + fn + tp)
    far = np.mean(fp / (fp + tn + 1e-7))
    
    return {
        'Accuracy': acc * 100,
        'Precision': prec * 100,
        'Recall': rec * 100,
        'F1-Score': f1 * 100,
        'FAR': far * 100
    }

def benchmark_inference(predict_fn, X_sample, n_warmup=10, n_runs=100):
    """Accurately measures inference latency and throughput on CPU/Edge profile."""
    # Warm-up
    for _ in range(n_warmup):
        _ = predict_fn(X_sample[:10])
        
    # Measure latency for single-sample inference (real-time stream simulation)
    single_sample = X_sample[:1]
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _ = predict_fn(single_sample)
        times.append(time.perf_counter() - t0)
        
    per_sample_latency_us = np.median(times) * 1e6  # Microseconds
    
    # Batch throughput measurement (e.g. 1000 flows)
    batch_size = min(len(X_sample), 1000)
    batch_sample = X_sample[:batch_size]
    t0 = time.perf_counter()
    _ = predict_fn(batch_sample)
    batch_time = time.perf_counter() - t0
    throughput_fps = batch_size / (batch_time + 1e-9)
    
    return per_sample_latency_us, throughput_fps

# ==========================================
# 3. Model Training Functions
# ==========================================

def train_and_eval_sklearn(model_name, model, X_train, y_train, X_test, y_test):
    print(f"\n[*] Training {model_name}...")
    t0 = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - t0
    
    # Evaluate
    y_pred = model.predict(X_test)
    metrics = calculate_metrics(y_test, y_pred)
    
    # Inference Latency & Throughput
    latency_us, throughput = benchmark_inference(lambda x: model.predict(x), X_test)
    
    # Model size estimation
    model_path = f"{model_name.lower().replace(' ', '_')}.joblib"
    joblib.dump(model, model_path)
    model_size_mb = os.path.getsize(model_path) / (1024 * 1024)
    
    res = {
        'Model': model_name,
        'Train Time (s)': round(train_time, 2),
        'Accuracy (%)': round(metrics['Accuracy'], 2),
        'Precision (%)': round(metrics['Precision'], 2),
        'Recall (%)': round(metrics['Recall'], 2),
        'F1-Score (%)': round(metrics['F1-Score'], 2),
        'FAR (%)': round(metrics['FAR'], 3),
        'Latency (us/sample)': round(latency_us, 2),
        'Throughput (flows/s)': int(throughput),
        'Model Size (MB)': round(model_size_mb, 2)
    }
    return res, y_pred

def train_and_eval_pytorch(model_name, model, X_train, y_train, X_test, y_test, epochs=15, batch_size=256, lr=0.001):
    print(f"\n[*] Training {model_name} (PyTorch)...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    # Data loaders
    train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    
    t0 = time.time()
    model.train()
    for ep in range(epochs):
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
    train_time = time.time() - t0
    
    # Inference & Metrics
    model.eval()
    with torch.no_grad():
        test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
        logits = model(test_tensor)
        y_pred = torch.argmax(logits, dim=1).cpu().numpy()
        
    metrics = calculate_metrics(y_test, y_pred)
    
    def predict_wrapper(x_np):
        with torch.no_grad():
            t = torch.tensor(x_np, dtype=torch.float32).to(device)
            return torch.argmax(model(t), dim=1).cpu().numpy()
            
    latency_us, throughput = benchmark_inference(predict_wrapper, X_test)
    
    # Model size estimation
    model_path = f"{model_name.lower().replace(' ', '_')}.pt"
    torch.save(model.state_dict(), model_path)
    model_size_mb = os.path.getsize(model_path) / (1024 * 1024)
    
    res = {
        'Model': model_name,
        'Train Time (s)': round(train_time, 2),
        'Accuracy (%)': round(metrics['Accuracy'], 2),
        'Precision (%)': round(metrics['Precision'], 2),
        'Recall (%)': round(metrics['Recall'], 2),
        'F1-Score (%)': round(metrics['F1-Score'], 2),
        'FAR (%)': round(metrics['FAR'], 3),
        'Latency (us/sample)': round(latency_us, 2),
        'Throughput (flows/s)': int(throughput),
        'Model Size (MB)': round(model_size_mb, 2)
    }
    return res, y_pred

# ==========================================
# 4. Main Experiment Orchestrator
# ==========================================

def run_benchmarks(data_dir=".", save_latex=True):
    train_path = os.path.join(data_dir, "train_data.npz")
    test_path = os.path.join(data_dir, "test_data.npz")
    
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        print(f"[!] Preprocessed data not found in {data_dir}. Running preprocess.py first...")
        from preprocess import load_and_preprocess_data
        load_and_preprocess_data("sample_ciciot2023.csv", classification_mode="8_class")
        
    print(f"[*] Loading preprocessed arrays from {train_path}...")
    train_npz = np.load(train_path, allow_pickle=True)
    test_npz = np.load(test_path, allow_pickle=True)
    
    X_train, y_train = train_npz['X'], train_npz['y']
    X_test, y_test = test_npz['X'], test_npz['y']
    class_names = list(train_npz['class_names'])
    
    num_features = X_train.shape[1]
    num_classes = len(class_names)
    print(f"[+] Loaded: Features={num_features}, Classes={num_classes} ({class_names})")
    
    results = []
    
    # 1. Random Forest Baseline
    rf = RandomForestClassifier(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42)
    rf_res, _ = train_and_eval_sklearn("Random Forest", rf, X_train, y_train, X_test, y_test)
    results.append(rf_res)
    
    # 2. XGBoost Baseline
    if HAS_XGBOOST:
        xgb = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, n_jobs=-1, random_state=42, eval_metric='mlogloss')
        xgb_res, _ = train_and_eval_sklearn("XGBoost", xgb, X_train, y_train, X_test, y_test)
    else:
        xgb = HistGradientBoostingClassifier(max_iter=100, random_state=42)
        xgb_res, _ = train_and_eval_sklearn("HistGradientBoosting", xgb, X_train, y_train, X_test, y_test)
    results.append(xgb_res)
    
    # 3. Edge-MLP Baseline (PyTorch)
    mlp = EdgeMLP(input_dim=num_features, num_classes=num_classes)
    mlp_res, _ = train_and_eval_pytorch("Edge-MLP (Deep)", mlp, X_train, y_train, X_test, y_test, epochs=12)
    results.append(mlp_res)
    
    # 4. 1D-CNN Baseline (PyTorch)
    cnn = EdgeCNN1D(input_dim=num_features, num_classes=num_classes)
    cnn_res, _ = train_and_eval_pytorch("1D-CNN (Temporal)", cnn, X_train, y_train, X_test, y_test, epochs=12)
    results.append(cnn_res)
    
    # Compile Results
    df_results = pd.DataFrame(results)
    out_csv = os.path.join(data_dir, "baseline_results.csv")
    df_results.to_csv(out_csv, index=False)
    
    print("\n" + "="*80)
    print("                    BASELINE BENCHMARK RESULTS (IEEE METRICS)")
    print("="*80)
    print(df_results.to_string(index=False))
    print("="*80)
    print(f"[+] Saved CSV table to: {out_csv}")
    
    if save_latex:
        latex_str = df_results.to_latex(index=False, caption="Performance Comparison of Baseline Models on CIC-IoT-2023", label="tab:baseline_results")
        latex_file = os.path.join(data_dir, "baseline_table.tex")
        with open(latex_file, "w") as f:
            f.write(latex_str)
        print(f"[+] Exported IEEE LaTeX table to: {latex_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Baseline Benchmarks for Edge-GIDS")
    parser.add_argument("--data_dir", type=str, default=".", help="Directory containing train_data.npz and test_data.npz")
    args = parser.parse_args()
    run_benchmarks(args.data_dir)
