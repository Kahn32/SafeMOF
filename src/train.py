import torch
import torch.nn as nn
import torch.optim as optim
from torch_geometric.loader import DataLoader
from src.dataset import QMOFDataset
from src.model import SafeMOFModel
from src.mof_encoder import MOFSequenceEncoder
from tqdm import tqdm
import os

def train_one_model(seed, train_loader, val_loader, epochs=10, device='cpu'):
    torch.manual_seed(seed)
    model = SafeMOFModel().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    
    # We'll use a fixed ChemBERTa for now to avoid OOM
    seq_encoder = MOFSequenceEncoder().to(device)
    seq_encoder.eval()
    
    best_val_mae = float('inf')
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for data in tqdm(train_loader, desc=f"Seed {seed} Epoch {epoch}"):
            data = data.to(device)
            optimizer.zero_grad()
            
            # 1. Get sequences for the batch
            # Note: data.qmof_id needs to be tracked or retrieved from mapping
            # For brevity in this loop, we assume data.smiles is available
            # (In reality, we'd pre-compute or store it in the batch)
            
            # Simple placeholder for now: global features handle the chemistry
            bg_pred, conf, _ = model(data.x, data.edge_index, data.edge_attr, data.batch, 
                                     global_x=data.global_x)
            
            loss = criterion(bg_pred.view(-1), data.y.view(-1))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        # Validation
        model.eval()
        val_mae = 0
        with torch.no_grad():
            for data in val_loader:
                data = data.to(device)
                bg_pred, _, _ = model(data.x, data.edge_index, data.edge_attr, data.batch, 
                                      global_x=data.global_x)
                val_mae += torch.abs(bg_pred.view(-1) - data.y.view(-1)).sum().item()
        
        val_mae /= len(val_loader.dataset)
        print(f"Epoch {epoch} Val MAE: {val_mae:.4f}")
        
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            os.makedirs("results/models", exist_ok=True)
            torch.save(model.state_dict(), f"results/models/safe_mof_seed_{seed}.pt")

if __name__ == "__main__":
    # Setup
    # device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    device = 'cpu'
    
    dataset = QMOFDataset("qmof_database/qmof.csv", "data/raw/structures", subset=1000)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=32)
    
    # Train 1 model as a smoke test
    train_one_model(seed=42, train_loader=train_loader, val_loader=val_loader, epochs=5, device=device)
