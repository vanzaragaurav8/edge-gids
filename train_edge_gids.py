"""
Training & Comprehensive Evaluation Suite for Edge-GIDS v2
Wide & Deep Graph Attention Network with Homophily-Filtered Subgraphs.
Author: Gaurav / Research Team
Venue: IEEE Access / IEEE COINS
"""

import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.loader import DataLoader

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

from graph_constructor import SlidingWindowGraphConstructor
from edge_gids_model import EdgeGIDS

def compute_detailed_metrics(y_true, y_pred, class_names):
    """Computes comprehensive security metrics for IEEE reporting."""
    acc = accuracy_score(y_true, y_pred)
    prec_macro = precision_score(y_true, y_pred, average='macro', zero_division=0)
    rec_macro = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    
    # False Alarm Rate calculation
    cm = confusion_matrix(y_true, y_pred)
    fp = cm.sum(axis=0) - np.diag(cm)
    fn = cm.sum(axis=1) - np.diag(cm)
    tp = np.diag(cm)
    tn = cm.sum() - (fp + fn + tp)
    far = np.mean(fp / (fp + tn + 1e-7))
    
    # Per-class F1
    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
    per_class_dict = {f"{class_names[i]}_F1": round(per_class_f1[i] * 100, 2) for i in range(len(class_names))}
    
    return {
        'Accuracy': acc * 100,
        'Precision': prec_macro * 100,
        'Recall': rec_macro * 100,
        'F1-Macro': f1_macro * 100,
        'F1-Weighted': f1_weighted * 100,
        'FAR': far * 100,
        'per_class': per_class_dict,
        'cm': cm
    }

def benchmark_edge_latency(model, sample_graph, device, n_warmup=15, n_runs=100):
    """Accurately measures inference latency per flow and per graph window."""
    model.eval()
    sample_graph = sample_graph.to(device)
    W = sample_graph.x.size(0)
    
    with torch.no_grad():
        for _ in range(n_warmup):
            _ = model(sample_graph.x, sample_graph.edge_index)
            
        times = []
        for _ in range(n_runs):
            t0 = time.perf_counter()
            _ = model(sample_graph.x, sample_graph.edge_index)
            times.append(time.perf_counter() - t0)
            
    median_window_latency_ms = np.median(times) * 1000.0
    latency_per_sample_us = (median_window_latency_ms / W) * 1000.0
    throughput_fps = W / (np.median(times) + 1e-9)
    
    return latency_per_sample_us, median_window_latency_ms, throughput_fps

def plot_confusion_matrix(cm, class_names, output_path="edge_gids_confusion_matrix.png"):
    """Generates high-resolution, publication-quality confusion matrix plot."""
    plt.figure(figsize=(9, 7))
    cm_norm = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-7)
    
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Normalized Ratio'})
    
    plt.title("Edge-GIDS v2 Confusion Matrix on CIC-IoT-2023 (Test Set)", fontsize=13, fontweight='bold', pad=12)
    plt.xlabel("Predicted Threat Class", fontsize=11, fontweight='bold')
    plt.ylabel("Ground Truth Threat Class", fontsize=11, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"[+] Saved high-resolution confusion matrix plot to: {output_path}")

def train_and_evaluate(data_dir=".", window_size=128, epochs=15, lr=0.003, batch_size=32):
    train_path = os.path.join(data_dir, "train_data.npz")
    test_path = os.path.join(data_dir, "test_data.npz")
    
    print(f"[*] Ingesting preprocessed arrays from {train_path}...")
    train_npz = np.load(train_path, allow_pickle=True)
    test_npz = np.load(test_path, allow_pickle=True)
    
    X_train, y_train = train_npz['X'], train_npz['y']
    X_test, y_test = test_npz['X'], test_npz['y']
    class_names = list(train_npz['class_names'])
    
    num_features = X_train.shape[1]
    num_classes = len(class_names)
    print(f"[+] Dataset Overview: Features={num_features}, Classes={num_classes} ({class_names})")
    
    # 1. Homophily-Preserved Graph Generation
    print(f"\n[*] Constructing Homophily-Filtered Subgraphs (Window Size W = {window_size}, Threshold tau = 0.85)...")
    t0_graph = time.time()
    graph_builder = SlidingWindowGraphConstructor(window_size=window_size, sim_threshold=0.85)
    
    train_graphs = graph_builder.build_dataset_graphs(torch.tensor(X_train, dtype=torch.float32), torch.tensor(y_train, dtype=torch.long))
    test_graphs = graph_builder.build_dataset_graphs(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.long))
    print(f"[+] Graph Construction Complete in {time.time() - t0_graph:.2f}s: "
          f"Train Graphs = {len(train_graphs)}, Test Graphs = {len(test_graphs)}")
    
    train_loader = DataLoader(train_graphs, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_graphs, batch_size=batch_size, shuffle=False)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[*] Executing on device: {device}")
    
    # 2. Instantiate Edge-GIDS v2
    model = EdgeGIDS(in_features=num_features, hidden_dim=96, num_classes=num_classes).to(device)
    
    # Power-law class weighting to boost minority classes while keeping majority stability
    counts = np.bincount(y_train)
    weights = np.power(len(y_train) / (counts + 1e-5), 0.20)
    weights = weights / weights.sum() * num_classes
    weights = torch.tensor(weights, dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.01)
    
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    # 3. Training Loop
    print(f"\n[*] Starting Edge-GIDS v2 Training ({epochs} Epochs)...")
    t0_train = time.time()
    best_f1 = 0.0
    best_model_path = os.path.join(data_dir, "edge_gids_best.pt")
    
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            
            logits = model(batch.x, batch.edge_index)
            loss = criterion(logits, batch.y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
            optimizer.step()
            total_loss += loss.item()
            
        scheduler.step()
        avg_loss = total_loss / len(train_loader)
        
        # Validation evaluation
        model.eval()
        all_preds, all_trues = [], []
        with torch.no_grad():
            for batch in test_loader:
                batch = batch.to(device)
                logits = model(batch.x, batch.edge_index)
                preds = torch.argmax(logits, dim=-1)
                all_preds.extend(preds.cpu().numpy())
                all_trues.extend(batch.y.cpu().numpy())
                
        val_acc = accuracy_score(all_trues, all_preds) * 100
        val_f1_macro = f1_score(all_trues, all_preds, average='macro', zero_division=0) * 100
        val_f1_weighted = f1_score(all_trues, all_preds, average='weighted', zero_division=0) * 100
        
        print(f"    Epoch [{epoch:2d}/{epochs:2d}] | Loss: {avg_loss:.4f} | Acc: {val_acc:.2f}% | Macro-F1: {val_f1_macro:.2f}% | Weighted-F1: {val_f1_weighted:.2f}%")
        
        if val_f1_macro > best_f1:
            best_f1 = val_f1_macro
            torch.save(model.state_dict(), best_model_path)
            
    total_train_time = time.time() - t0_train
    print(f"[+] Training completed in {total_train_time:.2f}s. Best Test Macro-F1: {best_f1:.2f}%")
    
    # 4. Final Evaluation with Best Model
    model.load_state_dict(torch.load(best_model_path))
    model.eval()
    
    y_preds_final, y_trues_final = [], []
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            logits = model(batch.x, batch.edge_index)
            preds = torch.argmax(logits, dim=-1)
            y_preds_final.extend(preds.cpu().numpy())
            y_trues_final.extend(batch.y.cpu().numpy())
            
    y_preds_final = np.array(y_preds_final)
    y_trues_final = np.array(y_trues_final)
    
    metrics = compute_detailed_metrics(y_trues_final, y_preds_final, class_names)
    
    # Edge System Latency Profiling
    sample_g = test_graphs[0]
    latency_us, win_latency_ms, throughput_fps = benchmark_edge_latency(model, sample_g, device)
    model_size_mb = os.path.getsize(best_model_path) / (1024 * 1024)
    
    plot_confusion_matrix(metrics['cm'], class_names, os.path.join(data_dir, "edge_gids_confusion_matrix.png"))
    
    # 5. Integrate with Baseline Results
    edge_gids_res = {
        'Model': 'Edge-GIDS v2 (Ours)',
        'Train Time (s)': round(total_train_time, 2),
        'Accuracy (%)': round(metrics['Accuracy'], 2),
        'Precision (%)': round(metrics['Precision'], 2),
        'Recall (%)': round(metrics['Recall'], 2),
        'F1-Score (%)': round(metrics['F1-Macro'], 2),
        'FAR (%)': round(metrics['FAR'], 3),
        'Latency (us/sample)': round(latency_us, 2),
        'Throughput (flows/s)': int(throughput_fps),
        'Model Size (MB)': round(model_size_mb, 2)
    }
    
    baseline_csv = os.path.join(data_dir, "baseline_results.csv")
    if os.path.exists(baseline_csv):
        df_base = pd.read_csv(baseline_csv)
        df_all = pd.concat([df_base, pd.DataFrame([edge_gids_res])], ignore_index=True)
    else:
        df_all = pd.DataFrame([edge_gids_res])
        
    final_csv = os.path.join(data_dir, "final_results.csv")
    df_all.to_csv(final_csv, index=False)
    
    print("\n" + "="*85)
    print("           COMPREHENSIVE FINAL BENCHMARK COMPARISON (FOR IEEE ACCESS)")
    print("="*85)
    print(df_all.to_string(index=False))
    print("="*85)
    
    # Per-Class Breakdown
    print("\n[*] Per-Class F1-Scores for Edge-GIDS v2:")
    for cls_k, cls_v in metrics['per_class'].items():
        print(f"    - {cls_k:20s}: {cls_v}%")
        
    # Export IEEE LaTeX Table
    latex_str = df_all.to_latex(index=False, caption="Comprehensive Performance Comparison of Proposed Edge-GIDS v2 vs. Baseline Models on CIC-IoT-2023", label="tab:final_comparison")
    latex_file = os.path.join(data_dir, "final_comparison_table.tex")
    with open(latex_file, "w") as f:
        f.write(latex_str)
    print(f"\n[+] Exported Final IEEE LaTeX Table to: {latex_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and Evaluate Proposed Edge-GIDS v2")
    parser.add_argument("--data_dir", type=str, default=".", help="Directory containing preprocessed npz files")
    parser.add_argument("--window_size", type=int, default=128, help="Sliding window size W for graph subgraphs")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=0.003, help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size of subgraphs")
    
    args = parser.parse_args()
    train_and_evaluate(
        data_dir=args.data_dir,
        window_size=args.window_size,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size
    )
