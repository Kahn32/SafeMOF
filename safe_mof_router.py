import torch
import os
import pandas as pd
import numpy as np
from src.graph_builder import PeriodicGraphBuilder
from src.triage_engine import SafeMOFRouter
from src.architecture import SafeMOFNet
from src.discovery_retrieval import SafeMOFExplorer
from tqdm import tqdm

def run_drop_in_discovery(target_folder):
    # Step 1: Initialize Discovery Engine
    device = 'cpu'
    model = SafeMOFNet().to(device)
    model_path = "results/models/safemof_seed_42.pt"
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
    
    router = SafeMOFRouter([model], training_metadata_path="results/training_distribution.json")
    explorer = SafeMOFExplorer()
    builder = PeriodicGraphBuilder(radius=4.5)
    
    # Step 2: Scan for NEW structures
    cif_files = [f for f in os.listdir(target_folder) if f.endswith('.cif')]
    print(f"\n[System] Found {len(cif_files)} candidates in {target_folder}")
    
    results = []
    
    # Step 3: Iterate through unknown materials
    for cif_file in tqdm(cif_files[:20], desc="Routing Candidates"): # We process a subset for demo
        cif_path = os.path.join(target_folder, cif_file)
        
        # Build graph WITHOUT needing a target label (this is discovery!)
        data = builder.build_graph(cif_path)
        if data is None: continue
        
        # Artificial batching for single structure
        data.batch = torch.zeros(data.x.size(0), dtype=torch.long)
        data.global_x = torch.zeros(1, 3) # Placeholder for unknown globals
        
        # Step 4: Triage Decision
        triage = router.triage(data)
        
        # Step 5: Log Results
        res = {
            'qmof_id': cif_file.replace('.cif', ''),
            'predicted_bg': triage['bandgap'],
            'uncertainty': triage['uncertainty'],
            'ood_score': triage['ood_score'],
            'decision': triage['decision'],
            'reason': triage['reason']
        }
        results.append(res)

    # Step 6: Export Discovery Log for Dashboard
    os.makedirs("results", exist_ok=True)
    results_df = pd.DataFrame(results)
    results_df.to_csv("results/triage_results.csv", index=False)
    print(f"\n[Complete] Triage log saved to results/triage_results.csv")

if __name__ == "__main__":
    run_drop_in_discovery("data/raw/structures")
