import torch
import numpy as np
from sklearn.neighbors import NearestNeighbors
from src.model import SafeMOFModel

class SafeMOFRouter:
    """
    The neural triage engine for autonomous MOF workflows.
    Decides between FAST_SCREEN (surrogate) and ESC_DFT (escalation).
    """
    def __init__(self, model_paths, training_latents=None, training_ids=None):
        self.device = 'cpu'
        self.models = []
        for path in model_paths:
            m = SafeMOFModel().to(self.device)
            m.load_state_dict(torch.load(path, map_location=self.device))
            m.eval()
            self.models.append(m)
            
            print(f"[System] Initializing OOD detector with {len(training_latents)} instances...")
            self.training_latents = training_latents
            self.training_ids = training_ids # Store refcodes/ids
            
            self.nn_detector = NearestNeighbors(n_neighbors=5, metric='cosine')
            self.nn_detector.fit(training_latents)

    def route(self, data, threshold_std=0.5, threshold_dist=10.0):
        """
        data: PyG Data object for a single MOF
        returns: {
            'predicted_bg': float,
            'uncertainty': float,
            'decision': str [FAST_SCREEN | ESC_DFT],
            'reason': str
        }
        """
        preds = []
        latents = []
        
        with torch.no_grad():
            for m in self.models:
                batch = getattr(data, 'batch', torch.zeros(data.x.size(0), dtype=torch.long, device=self.device))
                
                bg, _, lat = m(data.x.to(self.device), 
                               data.edge_index.to(self.device), 
                               data.edge_attr.to(self.device), 
                               batch,
                               global_x=data.global_x.to(self.device))
                preds.append(bg.item())
                latents.append(lat.cpu().numpy())
        
        mean_bg = np.mean(preds)
        std_bg = np.std(preds)
        
        # Novelty check (taking the mean latent across ensemble)
        mean_lat = np.mean(latents, axis=0)
        ood_dist = 0.0
        if self.nn_detector:
            dist, _ = self.nn_detector.kneighbors(mean_lat.reshape(1, -1))
            ood_dist = np.mean(dist)
            
        # Decision Logic
        decision = "FAST_SCREEN"
        reason = "Trusted prediction"
        
        if std_bg > threshold_std:
            decision = "ESC_DFT"
            reason = f"High Ensemble Disagreement (std={std_bg:.2f})"
        elif ood_dist > threshold_dist:
            decision = "ESC_DFT"
            reason = f"Out-of-Distribution Structure (dist={ood_dist:.2f})"
        elif mean_bg < 1.0: # Scientific heuristic: always verify low-gap candidates
            decision = "ESC_DFT"
            reason = "High-priority candidate (Low Band Gap verification)"
            
        # Get neighbors
        neighbors = []
        if self.nn_detector is not None:
            _, idxs = self.nn_detector.kneighbors(mean_lat.reshape(1, -1), n_neighbors=3)
            neighbors = [self.training_ids[i] for i in idxs[0]]

        return {
            'predicted_bg': mean_bg,
            'uncertainty': std_bg,
            'decision': decision,
            'reason': reason,
            'ood_score': ood_dist,
            'nearest_neighbors': neighbors
        }
