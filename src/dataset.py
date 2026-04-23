import os
import torch
import pandas as pd
import numpy as np
from torch_geometric.data import Data, Dataset
from pymatgen.io.cif import CifParser
from tqdm import tqdm

class QMOFDataset(Dataset):
    def __init__(self, csv_path, structures_dir, transform=None, pre_transform=None, subset=None):
        super(QMOFDataset, self).__init__(None, transform, pre_transform)
        self.df = pd.read_csv(csv_path)
        self.structures_dir = structures_dir
        
        # Filter rows without structures
        self.df = self.df[self.df['qmof_id'].apply(lambda x: os.path.exists(os.path.join(structures_dir, f"{x}.cif")))]
        
        if subset:
            self.df = self.df.sample(n=min(subset, len(self.df)), random_state=42).reset_index(drop=True)
        
        self.ids = self.df['qmof_id'].values
        self.target = self.df['outputs.pbe.bandgap'].values
        
        # Prepare SMILES for MOFormer branch (optional later)
        self.smiles = self.df['info.mofid.smiles'].fillna("").values
        
        # Global descriptors (Example: density, volume)
        self.global_feats = self.df[['info.density', 'info.volume', 'info.natoms']].values

    def len(self):
        return len(self.ids)

    def get(self, idx):
        mid = self.ids[idx]
        target = self.target[idx]
        global_feat = self.global_feats[idx]
        
        cif_path = os.path.join(self.structures_dir, f"{mid}.cif")
        
        # Very simple graph building logic (Distance-based)
        # In a real CGCNN, we'd use a fixed radius or k-NN
        try:
            parser = CifParser(cif_path)
            struct = parser.get_structures()[0]
            
            # Node features (Atomic numbers)
            atomic_numbers = torch.tensor([site.specie.number for site in struct], dtype=torch.long)
            
            # Simple edges based on a 4A cutoff for this example
            # We will specialize this later with periodic matching
            all_neighbors = struct.get_all_neighbors(4.0)
            
            edge_index = []
            edge_attr = []
            
            for i, neighbors in enumerate(all_neighbors):
                for nb in neighbors:
                    edge_index.append([i, nb.index])
                    edge_attr.append(nb.nn_distance)
            
            edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_attr, dtype=torch.float).view(-1, 1)
            
            data = Data(x=atomic_numbers, 
                        edge_index=edge_index, 
                        edge_attr=edge_attr, 
                        y=torch.tensor([target], dtype=torch.float))
            
            # Add global features to the data object
            data.global_x = torch.tensor(global_feat, dtype=torch.float).view(1, -1)
            data.qmof_id = mid
            
            return data
        except Exception as e:
            # Fallback for broken CIFs
            print(f"Error parsing {mid}: {e}")
            return self.get((idx + 1) % self.len())

if __name__ == "__main__":
    # Test loading
    ds = QMOFDataset("qmof_database/qmof.csv", "data/raw/structures", subset=10)
    print(f"Dataset length: {len(ds)}")
    sample = ds[0]
    print(f"Sample Graph: {sample}")
