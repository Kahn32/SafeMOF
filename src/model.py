import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, global_mean_pool

class SafeMOFModel(nn.Module):
    def __init__(self, node_dim=100, edge_dim=1, seq_dim=384, global_dim=3, hidden_dim=256):
        super(SafeMOFModel, self).__init__()
        
        # Branch 1: Graph Branch (Modified GINE for edge support)
        self.node_embedding = nn.Embedding(118, node_dim) # For periodic table
        self.conv1 = GINEConv(nn.Linear(node_dim, hidden_dim), edge_dim=edge_dim)
        self.conv2 = GINEConv(nn.Linear(hidden_dim, hidden_dim), edge_dim=hidden_dim)
        self.conv3 = GINEConv(nn.Linear(hidden_dim, hidden_dim), edge_dim=hidden_dim)
        
        
        self.edge_proj = nn.Linear(edge_dim, hidden_dim)
        
        # Branch 2: Fusion MLP
        # Fusing: Graph (hidden_dim) + MOFormer/Sequence (seq_dim) + Global (global_dim)
        fusion_input_dim = hidden_dim + seq_dim + global_dim
        
        self.fusion_mlp = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU()
        )
        
        # Output Heads
        self.regression_head = nn.Linear(hidden_dim // 2, 1) # Band gap
        self.ood_head = nn.Linear(hidden_dim // 2, 1)      # Logic for internal confidence
        
    def forward(self, x, edge_index, edge_attr, batch, seq_emb=None, global_x=None):
        # 1. Graph Branch
        h = self.node_embedding(x)
        
        # Simple edge mapping
        edge_attr = edge_attr.float() # Ensure float
        
        h = F.relu(self.conv1(h, edge_index, edge_attr))
        edge_attr_hidden = self.edge_proj(edge_attr)
        h = F.relu(self.conv2(h, edge_index, edge_attr_hidden))
        h = F.relu(self.conv3(h, edge_index, edge_attr_hidden))
        
        graph_emb = global_mean_pool(h, batch) # [Batch, hidden_dim]
        
        # 2. Preparation for Fusion
        if seq_emb is None:
            seq_emb = torch.zeros(graph_emb.size(0), 384).to(graph_emb.device)
        if global_x is None:
            global_x = torch.zeros(graph_emb.size(0), 3).to(graph_emb.device)
            
        # 3. Fusion
        fused = torch.cat([graph_emb, seq_emb, global_x], dim=-1)
        latent = self.fusion_mlp(fused)
        
        # 4. Heads
        band_gap = self.regression_head(latent)
        confidence = torch.sigmoid(self.ood_head(latent))
        
        return band_gap, confidence, latent

if __name__ == "__main__":
    
    model = SafeMOFModel()
    x = torch.randint(0, 100, (10,))
    edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
    edge_attr = torch.tensor([[1.0], [1.0]], dtype=torch.float)
    batch = torch.zeros(10, dtype=torch.long)
    
    bg, conf, lat = model(x, edge_index, edge_attr, batch)
    print(f"Pred BG: {bg.item():.4f}, Conf: {conf.item():.4f}, Latent Shape: {lat.shape}")
