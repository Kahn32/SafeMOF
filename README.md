# SafeMOF: Uncertainty-Aware Neural Triage for Materials Discovery

SafeMOF is a research-grade "Neural Router" designed to optimize the discovery of Metal-Organic Frameworks (MOFs). Instead of blindly predicting material properties, SafeMOF evaluates its own confidence, identifying when a candidate is too "novel" or "uncertain" for AI and automatically escalating it to high-fidelity physics simulations (DFT).

## 🧠 The Problem
Evaluating MOF candidates for energy storage or carbon capture requires expensive first-principles calculations. Evaluating every candidate is computationally impossible. Most AI models fail silently when they encounter "Out-of-Distribution" (OOD) materials.

## 🛡️ The Solution: SafeMOF Triage
SafeMOF implements a **Trust-but-Verify** architecture:
1. **Multi-Modal Encoding**: Processes 3D crystal structures (GNN) and chemical sequences (SMILES).
2. **Uncertainty Estimation**: Uses MC-Dropout (Monte Carlo) to simulate an ensemble of opinions on every material.
3. **Novelty Detection**: Maps candidates onto a 256-dimensional "Latent Manifold" to detect materials that look nothing like the training data.
4. **Autonomous Routing**: Decides between a "Fast ML Screen" (High confidence) or "DFT Escalation" (Low confidence/High novelty).

## 🏗️ Architecture
```mermaid
graph TD
    A[CIF Structure File] --> B[Periodic Graph Builder]
    B --> C[GINEConv Crystal Graph Branch]
    D[SMILES Sequence] --> E[Transformer-based Chemical Branch]
    C --> F[Dual-Stream Fusion MLP]
    E --> F
    F --> G[MC-Dropout Uncertainty Head]
    F --> H[Latent Manifold Novelty Head]
    G --> I{Triage Router}
    H --> I
    I -- High Confidence (Blue) --> J[Fast surrogate Screen]
    I -- Low Confidence (Red) --> K[Escalate to DFT Simulation]
```

## 🚀 Key Achievements
- **MAE: 0.27 eV**: Achieved high-precision property prediction across 20,000+ crystal structures.
- **OOD Sensitivity**: Implemented Mahalanobis distance thresholds for robust novelty detection.

## 🚀 Getting Started
1. **Train the Brain**:
   ```bash
   PYTHONPATH=. python3 src/trainer.py
   ```
2. **Run the Router**:
   ```bash
   PYTHONPATH=. python3 safe_mof_router.py
   ```
3. **Analyze the Pipeline**:
   ```bash
   python3 -m streamlit run app/dashboard.py
   ```
