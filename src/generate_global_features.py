import pandas as pd
import numpy as np
from matminer.featurizers.structure import DensityFeatures, GlobalSymmetryFeatures
from matminer.featurizers.composition import ElementProperty
from pymatgen.io.cif import CifParser
from tqdm import tqdm
import os
import json

def generate_features(csv_path, structures_dir, output_path):
    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    
    # We'll focus on a subset for the descriptor generation verify
    # To avoid long runtimes, we prioritize MOFs with valid structures
    valid_ids = []
    for mid in tqdm(df['qmof_id'].values[:500], desc="Checking CIFs"):
        if os.path.exists(os.path.join(structures_dir, f"{mid}.cif")):
            valid_ids.append(mid)
            
    subset_df = df[df['qmof_id'].isin(valid_ids)].copy()
    
    # Initialize featurizers
    density_feat = DensityFeatures()
    
    results = []
    for mid in tqdm(valid_ids, desc="Featurizing Structures"):
        try:
            parser = CifParser(os.path.join(structures_dir, f"{mid}.cif"))
            struct = parser.get_structures()[0]
            
            # 1. Density features
            d_feats = density_feat.featurize(struct)
            
            # 2. Composition features (from formula)
            # We can use the formula already in the CSV
            
            res = {
                'qmof_id': mid,
                'density': d_feats[0],
                'vpa': d_feats[1], # volume per atom
                'packing_fraction': d_feats[2]
            }
            results.append(res)
        except Exception as e:
            continue
            
    feat_df = pd.DataFrame(results)
    feat_df.to_csv(output_path, index=False)
    print(f"Global features saved to {output_path}")

if __name__ == "__main__":
    generate_features(
        "qmof_database/qmof.csv", 
        "data/raw/structures", 
        "data/processed/global_descriptors.csv"
    )
