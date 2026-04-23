import torch
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
import os

class SafeMOFExplorer:
    """
    Explainability Engine: Retrieves historical archetypes from the training manifold.
    """
    def __init__(self, latent_path="results/training_latents.npy", 
                 ids_path="results/training_ids.csv",
                 metadata_path="data/processed/train_metadata.csv"):
        # Step 1: Initialize Manifold Index
        if not os.path.exists(latent_path): return
        self.latents = np.load(latent_path)
        self.ids = pd.read_csv(ids_path).iloc[:, 0].values
        self.metadata = pd.read_csv(metadata_path)
        
        # Step 2: Build Neighborhood Index (Cosine Similarity)
        self.nn = NearestNeighbors(n_neighbors=5, metric='cosine')
        self.nn.fit(self.latents)

    def explain_candidate(self, candidate_latent):
        # Step 3: Find Archetypal Neighbors in Latent Space
        if not hasattr(self, 'nn'): return []
        distances, indices = self.nn.kneighbors(candidate_latent.reshape(1, -1))
        
        supports = []
        for i in range(3):
            idx = indices[0][i]
            info = self.metadata[self.metadata['qmof_id'] == self.ids[idx]].iloc[0]
            supports.append({'qmof_id': self.ids[idx], 'formula': info['info.formula'], 
                             'bandgap': info['bandgap'], 'similarity': 1.0 - distances[0][i]})
        return supports
