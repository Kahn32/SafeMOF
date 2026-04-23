import torch
import pandas as pd
import os
from torch_geometric.data import Dataset
from src.graph_builder import PeriodicGraphBuilder

class SafeMOFDataset(Dataset):
    """
    Unified Multi-Modal Dataset: Graph Structure + SMILES Sequence + Bulk Physics.
    """
    def __init__(self, metadata_path, structures_dir):
        super(SafeMOFDataset, self).__init__()
        # Step 1: Initialize Metadata Entry points
        self.df = pd.read_csv(metadata_path)
        self.structures_dir = structures_dir
        self.builder = PeriodicGraphBuilder(radius=4.5)
        
        # Step 2: Prepare Tensors and Identifiers
        self.ids = self.df['qmof_id'].values
        self.target = self.df['bandgap'].values
        self.smiles = self.df['info.mofid.smiles'].fillna("C").values
        self.global_feats = self.df[['info.density', 'info.volume', 'info.natoms']].values

    def len(self):
        return len(self.ids)

    def get(self, idx):
        # Step 3: Retrieve and Build the Periodic Graph
        mid, target = self.ids[idx], self.target[idx]
        smiles, g_feats = self.smiles[idx], self.global_feats[idx]
        
        cif_path = os.path.join(self.structures_dir, f"{mid}.cif")
        data = self.builder.build_graph(cif_path, target_val=target, global_feats=g_feats)
        
        # Step 4: Final Metadata Injection
        if data is None: return self.get((idx + 1) % self.len())
        data.qmof_id, data.smiles = mid, smiles
        return data
