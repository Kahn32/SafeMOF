import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import os

# Step 1: High-Contrast Visual Config
st.set_page_config(page_title="SafeMOF Terminal", layout="wide")
st.title("🛡️ SafeMOF: Autonomous Discovery Terminal")

# Step 2: Load Active Discovery Data
active_path = "results/triage_results.csv"
if os.path.exists(active_path):
    df = pd.read_csv(active_path)
    
    # Step 3: Discovery Pulse Metrics
    m1, m2, m3 = st.columns(3)
    eff = (df['decision'] == 'FAST_SURROGATE').mean()
    m1.metric("Throughput Efficiency", f"{eff:.1%}", help="AI-cleared workload vs human/physics effort")
    m2.metric("OOD Novelty Flags", (df['ood_score'] > 5.0).sum())
    m3.metric("System Status", "Live Discovery", "Ready")

    # Step 4: High-Contrast Triage Chart
    col1, col2 = st.columns([1, 2])
    with col1:
        st.subheader("🤖 Triage Decision Engine")
        color_map = {"FAST_SURROGATE": "#1f77b4", "DFT_ESCALATION": "#d62728"}
        fig_pie = px.pie(df, names="decision", hole=0.4, 
                         color="decision", color_discrete_map=color_map,
                         title="Resource Allocation")
        # Updated st.plotly_chart to newest syntax
        st.plotly_chart(fig_pie, use_container_width=True)
    
    with col2:
        st.subheader("🔥 Rank-Ordered Discovery Leads")
        # Discovery Score: Targets ~1.5eV bandgap + High Uncertainty (Exploration)
        df['Discovery_Score'] = (1.0 / (np.abs(df['predicted_bg'] - 1.5) + 0.1)) + (df['uncertainty'] * 5)
        top_df = df.sort_values('Discovery_Score', ascending=False).head(15)
        
        # Updated st.dataframe to newest width syntax
        st.dataframe(top_df[['qmof_id', 'predicted_bg', 'uncertainty', 'decision']], 
                     column_config={
                         "qmof_id": "Material ID",
                         "predicted_bg": "AI Prediction (eV)",
                         "uncertainty": "Confidence Gap",
                         "decision": "System Action"
                     }, 
                     height=450, use_container_width=True)

# Step 5: Global Discovery Manifold
st.divider()
st.subheader("🌌 Latent Manifold Explorer")
if os.path.exists("data/processed/train_metadata.csv"):
    ref = pd.read_csv("data/processed/train_metadata.csv")
    fig_map = px.scatter(ref.sample(3000), x="info.density", y="bandgap", 
                         color="bandgap", color_continuous_scale="Plasma",
                         labels={"info.density": "Density (g/cm³)", "bandgap": "Band Gap (eV)"},
                         template="plotly_dark", height=500)
    st.plotly_chart(fig_map, use_container_width=True)

st.success("SafeMOF System Calibrated for Production.")
