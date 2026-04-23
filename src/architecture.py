import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINEConv, global_add_pool

class RBFExpansion(nn.Module):
    def __init__(self, v_min=0, v_max=8, num_gaussians=50):
        super(RBFExpansion, self).__init__()
        offset = torch.linspace(v_min, v_max, num_gaussians)
        self.register_buffer('offset', offset)
        self.inv_width = 1 / (offset[1] - offset[0])

    def forward(self, distances):
        return torch.exp(-self.inv_width * (distances - self.offset)**2)

class SafeMOFNet(nn.Module):
    def __init__(self, node_dim=64, edge_dim=50, hidden_dim=256, seq_dim=384, global_dim=3):
        super(SafeMOFNet, self).__init__()
        # Step 1: Structural Layers
        self.node_embed = nn.Embedding(118, node_dim)
        self.rbf = RBFExpansion(num_gaussians=edge_dim)
        self.conv1 = GINEConv(nn.Sequential(nn.Linear(node_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim)), edge_dim=edge_dim)
        self.conv2 = GINEConv(nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim)), edge_dim=hidden_dim)
        self.conv3 = GINEConv(nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim)), edge_dim=hidden_dim)
        self.edge_proj = nn.Linear(edge_dim, hidden_dim)
        
        # Step 2: Fusion Bottleneck (RESTORED TO MATCH TRAINING)
        fusion_dim = hidden_dim + seq_dim + global_dim
        self.fusion_mlp = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.LayerNorm(hidden_dim), # This was the missing index 1!
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2)
        )
        
        # Step 3: Diagnostic Head
        self.regressor = nn.Linear(hidden_dim // 2, 1)
        self.uncertainty_head = nn.Linear(hidden_dim // 2, 1)

    def forward(self, x, edge_index, edge_attr, batch, seq_emb=None, global_x=None):
        h, e = self.node_embed(x), self.rbf(edge_attr)
        h = F.relu(self.conv1(h, edge_index, e))
        e_hid = self.edge_proj(e)
        h = F.relu(self.conv2(h, edge_index, e_hid))
        h = F.relu(self.conv3(h, edge_index, e_hid))
        struct_emb = global_add_pool(h, batch)
        
        if seq_emb is None: seq_emb = torch.zeros(struct_emb.size(0), 384).to(struct_emb.device)
        if global_x is None: global_x = torch.zeros(struct_emb.size(0), 3).to(struct_emb.device)
        
        fused = torch.cat([struct_emb, seq_emb, global_x], dim=-1)
        
        # Step 4: Apply Sequential logic with MC-Dropout safety
        # We apply dropout manually here to keep the architecture indexes for weight-loading identical.
        x_fuse = self.fusion_mlp[0](fused)
        x_fuse = self.fusion_mlp[1](x_fuse)
        x_fuse = self.fusion_mlp[2](x_fuse)
        x_fuse = F.dropout(x_fuse, p=0.2, training=self.training)
        latent = self.fusion_mlp[3](x_fuse)
        
        return self.regressor(latent), self.uncertainty_head(latent), latent
