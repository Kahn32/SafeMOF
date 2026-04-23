import pandas as pd
import numpy as np
import json
import os
from sklearn.model_selection import train_test_split

def load_json(path):
    with open(path, 'r') as f:
        return json.load(f)

def run_pipeline():
    print("[Section 1] Initializing Unified Metadata Pipeline...")
    
    # 1. Load Core Labels
    df = pd.read_csv("qmof_database/qmof.csv", low_memory=False)
    
    
    cols = [
        'qmof_id', 'info.formula', 'info.density', 'info.volume', 'info.natoms',
        'info.mofid.smiles', 'outputs.pbe.bandgap'
    ]
    df = df[cols].copy()
    df.rename(columns={'outputs.pbe.bandgap': 'bandgap'}, inplace=True)
    
    # 2. Merge with Thermo Data (Auxiliary Task)
   
    if os.path.exists("qmof_thermo_database/qmof_thermo.json"):
        thermo_data = load_json("qmof_thermo_database/qmof_thermo.json")
        thermo_df = pd.DataFrame(thermo_data)
        
        if 'outputs.pbe.energy_total' in thermo_df.columns:
            df = df.merge(thermo_df[['qmof_id', 'outputs.pbe.energy_total']], on='qmof_id', how='left')
    
    # 3. Clean and Filter
    
    struct_dir = "data/raw/structures"
    df = df[df['qmof_id'].apply(lambda x: os.path.exists(os.path.join(struct_dir, f"{x}.cif")))]
    
    
    df = df.dropna(subset=['bandgap'])
    
    # 4. Stratified Split for Training Stability
    
    df['gap_bin'] = pd.cut(df['bandgap'], bins=[0, 1, 2, 4, 10], labels=False)
    
    train_df, test_df = train_test_split(df, test_size=0.1, stratify=df['gap_bin'], random_state=42)
    train_df, val_df = train_test_split(train_df, test_size=0.111, stratify=train_df['gap_bin'], random_state=42) # 0.111 * 0.9 approx 0.1
    
    # 5. Save splits
    os.makedirs("data/processed", exist_ok=True)
    train_df.to_csv("data/processed/train_metadata.csv", index=False)
    val_df.to_csv("data/processed/val_metadata.csv", index=False)
    test_df.to_csv("data/processed/test_metadata.csv", index=False)
    
    print(f"Pipeline Complete: {len(train_df)} train, {len(val_df)} val, {len(test_df)} test.")

if __name__ == "__main__":
    run_pipeline()
