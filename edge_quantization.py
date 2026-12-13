"""
Edge Quantization & Hardware Deployment Profiler for Edge-GIDS
Applies INT8 Dynamic Quantization and measures latency, memory savings, and accuracy retention.
Author: Gaurav / Research Team
Venue: IEEE Access / IEEE COINS
"""

import os
import time
import argparse
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

from graph_constructor import SlidingWindowGraphConstructor
from edge_gids_model import EdgeGIDS

def profile_quantized_edge_gids(data_dir=".", window_size=128):
    print("\n========================================================")
    print("[*] Edge-GIDS Quantization & Hardware Deployment Profiling")
    print("========================================================")
    
    test_path = os.path.join(data_dir, "test_data.npz")
    model_path = os.path.join(data_dir, "edge_gids_best.pt")
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Trained model not found at {model_path}. Run train_edge_gids.py first!")
        
    test_npz = np.load(test_path, allow_pickle=True)
    X_test, y_test = test_npz['X'], test_npz['y']
    class_names = list(test_npz['class_names'])
    num_features = X_test.shape[1]
    num_classes = len(class_names)
    
    # 1. Build test graph subgraphs
    graph_builder = SlidingWindowGraphConstructor(window_size=window_size)
    test_graphs = graph_builder.build_dataset_graphs(torch.tensor(X_test, dtype=torch.float32), torch.tensor(y_test, dtype=torch.long))
    
    # 2. Load Base FP32 Model
    model_fp32 = EdgeGIDS(in_features=num_features, hidden_dim=64, num_classes=num_classes)
    model_fp32.load_state_dict(torch.load(model_path, map_location='cpu'))
    model_fp32.eval()
    
    fp32_size_mb = os.path.getsize(model_path) / (1024 * 1024)
    
    # 3. Apply INT8 Dynamic Quantization on CPU
    print("[*] Applying INT8 Dynamic Quantization (Linear/Attention Weights)...")
    try:
        model_int8 = torch.ao.quantization.quantize_dynamic(
            model_fp32, {torch.nn.Linear}, dtype=torch.qint8
        )
    except AttributeError:
        model_int8 = torch.quantization.quantize_dynamic(
            model_fp32, {torch.nn.Linear}, dtype=torch.qint8
        )
        
    int8_model_path = os.path.join(data_dir, "edge_gids_int8.pt")
    torch.save(model_int8.state_dict(), int8_model_path)
    int8_size_mb = os.path.getsize(int8_model_path) / (1024 * 1024)
    
    # 4. Accuracy & F1 Retention Benchmarking
    def evaluate_model(m):
        m.eval()
        preds, trues = [], []
        with torch.no_grad():
            for g in test_graphs:
                logits = m(g.x, g.edge_index)
                preds.extend(torch.argmax(logits, dim=-1).numpy())
                trues.extend(g.y.numpy())
        acc = accuracy_score(trues, preds) * 100
        f1 = f1_score(trues, preds, average='macro', zero_division=0) * 100
        return acc, f1

    print("[*] Benchmarking FP32 Accuracy & F1-Score...")
    acc_fp32, f1_fp32 = evaluate_model(model_fp32)
    
    print("[*] Benchmarking Quantized INT8 Accuracy & F1-Score...")
    acc_int8, f1_int8 = evaluate_model(model_int8)
    
    # 5. Inference Latency & Throughput Benchmarking (CPU Profile)
    sample_g = test_graphs[0]
    W = sample_g.x.size(0)
    
    def measure_cpu_latency(m, n_runs=100):
        with torch.no_grad():
            # Warmup
            for _ in range(10):
                _ = m(sample_g.x, sample_g.edge_index)
            times = []
            for _ in range(n_runs):
                t0 = time.perf_counter()
                _ = m(sample_g.x, sample_g.edge_index)
                times.append(time.perf_counter() - t0)
        median_ms = np.median(times) * 1000.0
        sample_us = (median_ms / W) * 1000.0
        fps = W / (np.median(times) + 1e-9)
        return sample_us, median_ms, int(fps)

    lat_fp32_us, win_fp32_ms, fps_fp32 = measure_cpu_latency(model_fp32)
    lat_int8_us, win_int8_ms, fps_int8 = measure_cpu_latency(model_int8)
    
    memory_reduction = ((fp32_size_mb - int8_size_mb) / fp32_size_mb) * 100.0
    speedup = lat_fp32_us / lat_int8_us if lat_int8_us > 0 else 1.0
    
    ablation_data = [
        {
            'Precision Format': 'Edge-GIDS (FP32 Full)',
            'Model Size (MB)': round(fp32_size_mb, 2),
            'Accuracy (%)': round(acc_fp32, 2),
            'Macro F1 (%)': round(f1_fp32, 2),
            'Window Latency (ms)': round(win_fp32_ms, 2),
            'Per-Flow Latency (us)': round(lat_fp32_us, 2),
            'Throughput (flows/s)': fps_fp32
        },
        {
            'Precision Format': 'Edge-GIDS (INT8 Quantized)',
            'Model Size (MB)': round(int8_size_mb, 2),
            'Accuracy (%)': round(acc_int8, 2),
            'Macro F1 (%)': round(f1_int8, 2),
            'Window Latency (ms)': round(win_int8_ms, 2),
            'Per-Flow Latency (us)': round(lat_int8_us, 2),
            'Throughput (flows/s)': fps_int8
        }
    ]
    
    df_ablation = pd.DataFrame(ablation_data)
    out_csv = os.path.join(data_dir, "quantization_ablation.csv")
    df_ablation.to_csv(out_csv, index=False)
    
    print("\n" + "="*80)
    print("      EDGE-GIDS HARDWARE QUANTIZATION PROFILING (TABLE 3 FOR IEEE ACCESS)")
    print("="*80)
    print(df_ablation.to_string(index=False))
    print("="*80)
    print(f"[+] Memory Footprint Reduction: {memory_reduction:.1f}%")
    print(f"[+] Quantization Speedup Factor: {speedup:.2f}x")
    print(f"[+] Macro F1 Retention: {f1_int8 / f1_fp32 * 100:.2f}% of FP32 baseline")
    
    latex_str = df_ablation.to_latex(index=False, caption="Impact of INT8 Quantization on Edge-GIDS Hardware Efficiency and Detection Accuracy", label="tab:quantization_ablation")
    latex_file = os.path.join(data_dir, "quantization_table.tex")
    with open(latex_file, "w") as f:
        f.write(latex_str)
    print(f"[+] Exported IEEE LaTeX Table to: {latex_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quantization profiler for Edge-GIDS")
    parser.add_argument("--data_dir", type=str, default=".", help="Directory containing preprocessed arrays")
    args = parser.parse_args()
    profile_quantized_edge_gids(args.data_dir)
