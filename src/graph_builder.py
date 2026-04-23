import torch
import numpy as np
from pymatgen.io.cif import CifParser
from torch_geometric.data import Data
import os

class PeriodicGraphBuilder:
    """
    Constructs a crystal graph from a CIF file with Periodic Boundary Conditions (PBC).
    """
    def __init__(self, radius=4.5, max_neighbors=12):
        self.radius = radius
        self.max_neighbors = max_neighbors

    def build_graph(self, cif_path, target_val=None, global_feats=None):
        # Step 1: Parse CIF and Handle Crystal Lattice
        try:
            parser = CifParser(cif_path)
            struct = parser.get_structures()[0]
            
            # Step 2: Extract Node Features (Atomic Number)
            atomic_numbers = torch.tensor([site.specie.number for site in struct], dtype=torch.long)
            
            # Step 3: Compute Periodic Neighbor Connectivity
            # Ensures atoms are connected across cell boundaries for true physics.
            all_neighbors = struct.get_all_neighbors(self.radius, include_index=True)
            
            edge_index, edge_attr = [], []
            for i, neighbors in enumerate(all_neighbors):
                neighbors = sorted(neighbors, key=lambda x: x.nn_distance)
                for nb in neighbors[:self.max_neighbors]:
                    edge_index.append([i, nb.index])
                    edge_attr.append(nb.nn_distance)
            
            # Step 4: Finalize Graph Data Packet
            edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
            edge_attr = torch.tensor(edge_attr, dtype=torch.float).view(-1, 1)
            y = torch.tensor([target_val], dtype=torch.float) if target_val is not None else None
            
            data = Data(x=atomic_numbers, edge_index=edge_index, edge_attr=edge_attr, y=y)
            if global_feats is not None:
                data.global_x = torch.tensor(global_feats, dtype=torch.float).view(1, -1)
                
            return data
        except Exception:
            return None
