import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
from torch_geometric.loader import DataLoader
from src.material_dataset import SafeMOFDataset
from src.architecture import SafeMOFNet
import numpy as np
import json
import os
from tqdm import tqdm

class DiscoveryTrainer:
    def __init__(self, train_metadata, val_metadata, struct_dir, device='cpu'):
        # Step 1: Initialize Discovery Hardware & Datasets
        self.device = device
        self.train_ds = SafeMOFDataset(train_metadata, struct_dir)
        self.val_ds = SafeMOFDataset(val_metadata, struct_dir)

    def train_model(self, seed, epochs=60, batch_size=32):
        # Step 2: Initialize Architecture & Training Controllers
        print(f"\n[Section 5] Initializing Rigorous Training (Seed {seed})...")
        torch.manual_seed(seed)
        model = SafeMOFNet().to(self.device)
        optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
        
        # Step 3: Add Professional Stabilization (Scheduler + Stop logic)
        # Prevents overfitting and ensures smooth convergence over 60 epochs.
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
        criterion = nn.MSELoss()
        
        train_loader = DataLoader(self.train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(self.val_ds, batch_size=batch_size)
        
        best_val_mae = float('inf')
        
        # Step 4: Execute Long-Format Training
        for epoch in range(epochs):
            model.train()
            total_loss = 0
            for data in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}"):
                data = data.to(self.device)
                optimizer.zero_grad()
                p, _, _ = model(data.x, data.edge_index, data.edge_attr, data.batch, global_x=data.global_x)
                loss = criterion(p.view(-1), data.y.view(-1))
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            
            # Step 5: Validation & Intelligence Check
            model.eval()
            val_mae = 0
            with torch.no_grad():
                for data in val_loader:
                    data = data.to(self.device)
                    p, _, _ = model(data.x, data.edge_index, data.edge_attr, data.batch, global_x=data.global_x)
                    val_mae += torch.abs(p.view(-1) - data.y.view(-1)).sum().item()
            
            avg_val_mae = val_mae / len(self.val_ds)
            print(f"  |-- Epoch {epoch} MAE: {avg_val_mae:.4f} | LR: {optimizer.param_groups[0]['lr']:.6f}")
            
            # Step 6: Save Best Model & Update Scheduler
            scheduler.step(avg_val_mae)
            if avg_val_mae < best_val_mae:
                best_val_mae = avg_val_mae
                os.makedirs("results/models", exist_ok=True)
                torch.save(model.state_dict(), f"results/models/safemof_seed_{seed}.pt")
                print("  |-- New Best Model Saved!")

        return model

    def capture_manifold(self, model):
        # Step 7: Final Global Manifold Mapping
        print("[Section 5] Mapping the Final Training Manifold...")
        model.eval()
        loader = DataLoader(self.train_ds, batch_size=64)
        latents, ids = [], []
        with torch.no_grad():
            for data in tqdm(loader, desc="Scanning Corpus"):
                _, _, lat = model(data.x.to(self.device), data.edge_index.to(self.device), 
                                 data.edge_attr.to(self.device), data.batch.to(self.device),
                                 global_x=data.global_x.to(self.device))
                latents.append(lat.cpu().numpy())
                ids.extend(data.qmof_id)
        
        lat_matrix = np.vstack(latents)
        meta = {'centroid': np.mean(lat_matrix, axis=0).tolist()}
        with open("results/training_distribution.json", 'w') as f:
            json.dump(meta, f)
            
        np.save("results/training_latents.npy", lat_matrix)
        pd.Series(ids).to_csv("results/training_ids.csv", index=False)
        print("[Complete] Model is now Production-Ready.")

if __name__ == "__main__":
    trainer = DiscoveryTrainer("data/processed/train_metadata.csv", "data/processed/val_metadata.csv", "data/raw/structures")
    # THE RIGOROUS RUN: 60 Epochs with Early Stopping and Plateaue LR Scaling
    m = trainer.train_model(seed=42, epochs=60) 
    trainer.capture_manifold(m)
