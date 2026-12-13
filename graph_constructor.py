"""
Homophily-Preserving Sliding-Window Dynamic Graph Constructor for Edge-GIDS
Constructs sparse, homophily-filtered interaction subgraphs to prevent inter-class over-smoothing.
Author: Gaurav / Research Team
Venue: IEEE Access / IEEE COINS
"""

import torch
import torch.nn.functional as F
import numpy as np
from torch_geometric.data import Data

class SlidingWindowGraphConstructor:
    """
    Transforms sequential batches of network flows into dynamic subgraphs G = (V, E).
    
    Uses Homophily Thresholding (tau) to eliminate cross-class contamination 
    (e.g., preventing DoS nodes from being blended with neighboring DDoS nodes).
    """
    def __init__(self, window_size=128, sim_threshold=0.85, include_temporal_chain=True):
        self.window_size = window_size
        self.sim_threshold = sim_threshold
        self.include_temporal_chain = include_temporal_chain

    def construct_window_graph(self, x_window, y_window=None):
        """
        Constructs a single PyTorch Geometric Data object with homophily filtering.
        x_window: Tensor of shape (W, num_features)
        y_window: Tensor of shape (W,) or None
        """
        W = x_window.size(0)
        
        # 1. Normalized feature cosine similarity
        x_norm = F.normalize(x_window, p=2, dim=1)
        sim_matrix = torch.mm(x_norm, x_norm.t())  # (W, W)
        
        # 2. Homophily-filtered connectivity: only connect if similarity > threshold
        mask = (sim_matrix >= self.sim_threshold)
        
        # 3. Add temporal chronological sequence chain (flow i <-> flow i+1)
        if self.include_temporal_chain and W > 1:
            chain_idx = torch.arange(W - 1, device=x_window.device)
            mask[chain_idx, chain_idx + 1] = True
            mask[chain_idx + 1, chain_idx] = True
            
        # 4. Ensure self-loops (identity preservation)
        mask.fill_diagonal_(True)
        
        edge_index = mask.nonzero().t()
        edge_weight = sim_matrix[edge_index[0], edge_index[1]]
        
        data = Data(
            x=x_window,
            edge_index=edge_index,
            edge_attr=edge_weight.unsqueeze(-1),
            y=y_window
        )
        return data

    def build_dataset_graphs(self, X_tensor, y_tensor=None):
        """
        Converts full dataset tensors into a list of PyG Data window subgraphs.
        """
        total_samples = X_tensor.size(0)
        num_windows = total_samples // self.window_size
        
        graphs = []
        for i in range(num_windows):
            start = i * self.window_size
            end = start + self.window_size
            x_win = X_tensor[start:end]
            y_win = y_tensor[start:end] if y_tensor is not None else None
            graphs.append(self.construct_window_graph(x_win, y_win))
            
        if total_samples % self.window_size != 0:
            start = num_windows * self.window_size
            x_win = X_tensor[start:]
            y_win = y_tensor[start:] if y_tensor is not None else None
            if x_win.size(0) > 1:
                graphs.append(self.construct_window_graph(x_win, y_win))
                
        return graphs
