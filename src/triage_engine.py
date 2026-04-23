import torch
import numpy as np
import json
import os

class SafeMOFRouter:
    """
    Triage Controller with calibrated thresholds for the 2-epoch model.
    """
    def __init__(self, model_list, training_metadata_path=None):
        self.models = model_list
        self.device = 'cpu'
        self.centroid = None
        if training_metadata_path and os.path.exists(training_metadata_path):
            with open(training_metadata_path, 'r') as f:
                self.centroid = np.array(json.load(f)['centroid'])

    def triage(self, data, seq_emb=None, std_threshold=0.20, ood_threshold=15.0):
        # Step 1: Execute Virtual Ensemble (MC-Dropout)
        preds, latents = [], []
        for m in self.models:
            m.train() 
            with torch.no_grad():
                for _ in range(5): # 5 Virtual passes for speed
                    p, _, lat = m(data.x, data.edge_index, data.edge_attr, data.batch, 
                                  seq_emb=seq_emb, global_x=data.global_x)
                    preds.append(p.cpu().numpy())
                    latents.append(lat.cpu().numpy())
                
        # Step 2: Statistics
        mean_pred, std_pred = np.mean(preds, axis=0), np.std(preds, axis=0)
        mean_lat = np.mean(latents, axis=0)
        
        # Step 3: Novelty Map
        ood_score = np.linalg.norm(mean_lat - self.centroid, axis=1) * 10
            
        # Step 4: Calibrated Decision Logic
        # We widened the thresholds so the AI accepts more 'Fast Screens'
        decision, reason = "FAST_SURROGATE", "Confidence within calibrated bounds"
        
        if np.any(std_pred > std_threshold):
            decision, reason = "DFT_ESCALATION", f"High Uncertainty ({np.max(std_pred):.3f})"
        elif np.any(ood_score > ood_threshold):
            decision, reason = "DFT_ESCALATION", f"Novel Topology ({np.max(ood_score):.2f})"
            
        return {
            'bandgap': float(np.mean(mean_pred)), 
            'uncertainty': float(np.max(std_pred)), 
            'ood_score': float(np.max(ood_score)), 
            'decision': decision, 
            'reason': reason
        }
