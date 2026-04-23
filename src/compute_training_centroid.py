import torch
import pandas as pd
import numpy as np
import os
from torch_geometric.loader import DataLoader
from src.dataset import QMOFDataset
from src.model import SafeMOFModel
from tqdm import tqdm

def compute_centroid(model_path, csv_path, structures_dir, output_path):
    device = 'cpu'
    
    # Load model
    model = SafeMOFModel().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    # Load dataset
    dataset = QMOFDataset(csv_path, structures_dir, subset=500) # Use 500 for centroid estimation
    loader = DataLoader(dataset, batch_size=32)
    
    all_latents = []
    
    with torch.no_grad():
        for data in tqdm(loader, desc="Extracting training latents"):
            # Ensure batch exists
            batch = getattr(data, 'batch', torch.zeros(data.x.size(0), dtype=torch.long, device=device))
            
            _, _, lat = model(data.x.to(device), 
                             data.edge_index.to(device), 
                             data.edge_attr.to(device), 
                             batch,
                             global_x=data.global_x.to(device))
            all_latents.append(lat.cpu().numpy())
            
    latents_matrix = np.vstack(all_latents)
    
    # Save the mean and covariance for Mahalanobis
    centroid_data = {
        'mean': np.mean(latents_matrix, axis=0).tolist(),
        'cov': np.cov(latents_matrix.T).tolist()
    }
    
    import json
    with open(output_path, 'w') as f:
        json.dump(centroid_data, f)
    print(f"Training distribution metadata saved to {output_path}")

if __name__ == "__main__":
    compute_centroid(
        "results/models/safe_mof_seed_42.pt",
        "qmof_database/qmof.csv",
        "data/raw/structures",
        "results/training_distribution.json"
    )
