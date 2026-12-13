"""
Edge-GIDS v2: Wide & Deep Graph Attention Network with Homophily-Preserved Message Passing
Combines Raw Tabular Flow Invariance, Multi-Head GATv2 Topologies, and Class-Balanced Regularization.
Author: Gaurav / Research Team
Venue: IEEE Access / IEEE COINS
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv

class EdgeGIDS(nn.Module):
    """
    Wide & Deep Graph Attention Network for Real-Time IoT Intrusion Detection.
    Preserves raw point-flow statistics (Wide branch) while leveraging topological 
    relational context from GATv2 (Deep branch).
    """
    def __init__(self, in_features=39, hidden_dim=96, num_classes=8, num_heads=2, dropout=0.15):
        super(EdgeGIDS, self).__init__()
        
        # 1. Point Feature Projection
        self.node_proj = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # 2. Graph Attention Layer 1 (GATv2: Dynamic Attention)
        self.gat1 = GATv2Conv(hidden_dim, hidden_dim, heads=num_heads, concat=False, dropout=dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)
        
        # 3. Graph Attention Layer 2 with Residual Skip
        self.gat2 = GATv2Conv(hidden_dim, hidden_dim, heads=num_heads, concat=False, dropout=dropout)
        self.norm2 = nn.LayerNorm(hidden_dim)
        
        # 4. Wide & Deep Classification Head
        # Concatenates: [Raw Flow Features (in_features) + Graph Topological Embedding (hidden_dim)]
        self.classifier = nn.Sequential(
            nn.Linear(in_features + hidden_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x, edge_index, edge_attr=None, batch=None):
        """
        x: (N, in_features)
        edge_index: (2, E)
        """
        # Node projection
        h0 = self.node_proj(x)
        
        # GATv2 Layer 1 with Residual Skip
        h_g1 = self.norm1(h0 + F.gelu(self.gat1(h0, edge_index)))
        
        # GATv2 Layer 2 with Residual Skip
        h_g2 = self.norm2(h_g1 + F.gelu(self.gat2(h_g1, edge_index)))
        
        # Wide & Deep Fusion
        fused = torch.cat([x, h_g2], dim=-1)
        
        # Classification logits
        logits = self.classifier(fused)
        return logits
