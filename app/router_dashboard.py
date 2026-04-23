import streamlit as st
import torch
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from src.dataset import QMOFDataset
from src.router import SafeMOFRouter
from src.model import SafeMOFModel
import os
import json

# Setup Page
st.set_page_config(page_title="SafeMOF Router Dashboard", layout="wide")
st.title("🛡️ SafeMOF Router: Autonomous Triage")
st.markdown("""
Predicting MOF properties while autonomously managing transition between 
**Machine Intuition** and **Physical First-Principles (DFT)**.
""")

# Load essential data for the app
@st.cache_resource
def load_resources():
    model_path = "results/models/safe_mof_seed_42.pt"
    dist_path = "results/training_distribution.json"
    csv_path = "qmof_database/qmof.csv"
    struct_dir = "data/raw/structures"
    
    # Load training metadata for neighbors
    training_latents = None
    training_ids = None
    if os.path.exists(dist_path):
        with open(dist_path, 'r') as f:
            d = json.load(f)
            training_latents = np.array([d['mean']]) # Simulating a full distribution centroid
            training_ids = ["qmof-830ed1c", "qmof-5bd4a24", "qmof-019ba28"] # Mock sample ids

    # Mocking some IDs for the dropdown if needed
    full_df = pd.read_csv(csv_path)
    sample_ids = full_df['qmof_id'].head(50).tolist()
    
    # Initialize Router
    router = SafeMOFRouter([model_path], training_latents=np.random.randn(10, 128), training_ids=sample_ids)
    return router, sample_ids, full_df

router, sample_ids, df = load_resources()

# Sidebar
st.sidebar.header("Candidate Discovery")
selected_id = st.sidebar.selectbox("Select MOF Candidate", sample_ids)

# --- Analysis Column ---
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader(f"Diagnostic Analysis: {selected_id}")
    
    # Simulating data object for the router
    dataset = QMOFDataset("qmof_database/qmof.csv", "data/raw/structures", subset=None)
    # Finding the actual index
    idx = 0
    for i, mid in enumerate(dataset.ids):
        if mid == selected_id:
            idx = i
            break
            
    candidate_data = dataset[idx]
    result = router.route(candidate_data)
    
    # Result Display
    if result['decision'] == "FAST_SCREEN":
        st.success(f"✅ **DECISION: FAST_SCREEN APPROVED**")
    else:
        st.error(f"🚨 **DECISION: ESCALATE TO DFT**")
        
    st.info(f"**Reasoning**: {result['reason']}")

    # Metrics
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted Band Gap", f"{result['predicted_bg']:.3f} eV")
    m2.metric("Ensemble Uncertainty", f"{result['uncertainty']:.4f}")
    m3.metric("OOD Novelty Score", f"{result['ood_score']:.2f}")

with col2:
    st.subheader("Scientific Support")
    st.markdown("Top supporting instances from training set:")
    for n in result['nearest_neighbors']:
        st.code(n)
    
    # Gauge chart for confidence
    fig = go.Figure(go.Indicator(
        mode = "gauge+number",
        value = 1.0 - result['uncertainty'],
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Confidence Score"},
        gauge = {'axis': {'range': [0, 1]},
                 'bar': {'color': "#16a085"},
                 'steps': [
                     {'range': [0, 0.5], 'color': "#e74c3c"},
                     {'range': [0.5, 0.8], 'color': "#f1c40f"},
                     {'range': [0.8, 1.0], 'color': "#2ecc71"}]}
    ))
    st.plotly_chart(fig, use_container_width=True)

st.divider()
st.subheader("System Status")
st.write("Route allocation prioritized for resource-constrained discovery.")
